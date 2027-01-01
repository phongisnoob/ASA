"""Speed-perturbation audit: is the slow-speaker excess of error reports a duration bias? (WS3)

    python scripts/multidataset/audit_speed_bias.py prepare WORK [--rates 0.8,1.0,1.2]
    python scripts/multidataset/audit_speed_bias.py pipeline WORK --xlsr XLSR_DIR [--device cuda]
    python scripts/multidataset/audit_speed_bias.py score WORK
    python scripts/multidataset/audit_speed_bias.py report WORK OUT_DIR
    python scripts/multidataset/audit_speed_bias.py --synthetic-smoke-test OUT_DIR

paper1_robustness.py found more error reports for slow readers (0.317 vs 0.261, uncertain 0.339
vs 0.231), which proficiency (slow readers are weaker) or an algorithmic duration effect (longer
phone segments -> different log-margin evidence) could explain. Here the *same* labelled
utterances are played at three tempos, so proficiency is held fixed and only duration changes.

Data: the verified manual annotation of the 4 Vietnamese L2-ARCTIC speakers (466 utterances,
training/joint_full_split.csv), transcript from vn600_manifest.csv.
prepare   Pitch-preserving time stretch with ffmpeg `atempo` (WSOLA; rate 0.8 = 25% longer, slower)
          to 16 kHz mono PCM16, rate 1.0 included (same resampling path). Writes
          WORK/rate_<r>/{wav_in/, m2_input_manifest.csv}.
pipeline  Per rate: M2 prepare-corpus -> validate -> align-mfa (legacy, english_us_arpa), then
          XLS-R 300M layer-18 features of M2's canonical WAV (asa_m3 extract_frozen_features).
score     Per rate, each VN speaker is scored only by the 3 7c19bf8 LOSO checkpoints that held it
          out, with their own OP1/OP2 artifacts (eval_vn_textgrid_set.py `heldout` protocol):
          WORK/rate_<r>/rescore/{phones,per_counts,gaps}.csv.
report    Rows are paired across rates by (seed, OP, utterance, phone index); gold is identical by
          construction (same transcript, same perceived phones). For each rate vs 1.0, paired
          bootstrap over utterances stratified by speaker (B = 1000, shared draws): error-report
          rate and uncertain rate of evaluated phones, mean log_margin and mean peak_log_margin by
          gold class (correct / substitution / deletion), ROC-AUC (log_margin and peak), forced
          and selective F1, OP2 forced and selective FRR (is the 5% commitment kept at 0.8x?).
          Experimental mode: peak_log_margin, a per-segment maximum, does not average over the
          stretched frames; if the mean-margin shift of correct phones is significant while the
          peak shift is not, the bias is in frame averaging (fix: peak or length-normalised
          evidence), otherwise it is acoustic.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src")]
import tier2_metrics as tm  # noqa: E402
import tier2_report as tr  # noqa: E402

VN = {1: "HQTV", 2: "PNV", 3: "THV", 4: "TLV"}
JOINT = REPO / "data/manifests/multi_dataset/training/joint_full_split.csv"
VN600 = REPO / ".tmp/v3/vn600/vn600_manifest.csv"
LOSO_RUNS = REPO / ".tmp/m3_loso_layernorm_20261210/runs"
LOSO_ARTIFACTS = REPO / ".tmp/m4_loso_layernorm_results/artifacts"
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
CLASSES = ("correct", "substitution", "deletion")


def rate_dir(work: Path, r: float) -> Path:
    return work / f"rate_{r:.2f}"


def rates_of(work: Path) -> list[float]:
    return sorted(float(p.name[5:]) for p in work.glob("rate_*") if p.is_dir())


def stretch(src: Path, dst: Path, rate: float, ffmpeg: str = "ffmpeg") -> None:
    subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", str(src), "-filter:a",
                    f"atempo={rate}", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(dst)],
                   check=True)  # fmt: skip


def prepare(work: Path, rates: list[float], limit: int | None) -> None:
    with JOINT.open(encoding="utf-8") as s:
        rows = [r for r in csv.DictReader(s) if r["speaker_id"] in VN.values()]
    with VN600.open(encoding="utf-8") as s:
        text = {r["sample_id"]: r["reference_text"] for r in csv.DictReader(s)}
    rows = [r for r in rows if r["sample_id"] in text][:limit]
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    for rate in rates:
        d = rate_dir(work, rate)
        (d / "wav_in").mkdir(parents=True, exist_ok=True)
        out = []
        for r in rows:
            dst = d / "wav_in" / f"{r['sample_id']}.wav"
            if not dst.is_file():
                stretch(Path(r["audio_path"]), dst, rate, ffmpeg)
            out.append({"sample_id": r["sample_id"], "audio_path": str(dst.resolve()),
                        "reference_text": text[r["sample_id"]],
                        "speaker_id": r["speaker_id"]})  # fmt: skip
        tr.write_csv(d / "m2_input_manifest.csv", out)
        print(f"rate {rate}: {len(out)} utterances", flush=True)
    labels = {r["sample_id"]: {"speaker_id": r["speaker_id"], "phone_labels": r["phone_labels"]}
              for r in rows}  # fmt: skip
    tr.dump(work / "labels.json", {"tool": "ffmpeg atempo (WSOLA, pitch-preserving)",
                                   "rates": rates, "utterances": labels})  # fmt: skip


def pipeline(work: Path, xlsr: Path, device: str, acoustic: str) -> None:
    from asa_m3.audio import AUDIO_PREPROCESSING_FINGERPRINT
    from asa_m3.audio_dataset import sha256_file
    from asa_m3.feature_cache import extract_frozen_features

    m2 = [sys.executable, "-m", "asa_m2.cli"]
    env = {"PYTHONPATH": str(REPO / "modules/m2/src")}
    import os

    env = {**os.environ, **env}
    for rate in rates_of(work):
        d = rate_dir(work, rate)
        if not (d / "m2_corpus/corpus_manifest.json").is_file():
            subprocess.run([*m2, "prepare-corpus", "--manifest", str(d / "m2_input_manifest.csv"),
                            "--output", str(d / "m2_corpus"), "--text-field", "reference_text",
                            "--target-sample-rate", "16000"], check=True, env=env)  # fmt: skip
        if not (d / "m2_alignment/json").is_dir():
            # MFA's own beams, as in the recorded runs (asa-m2's default is wider since 2027-01-01)
            subprocess.run([*m2, "align-mfa", "--config",
                            str(REPO / "modules/m2/configs/mfa_default_beam.yaml"),
                            "--corpus", str(d / "m2_corpus"), "--output",
                            str(d / "m2_alignment"), "--mode", "legacy", "--acoustic-model",
                            acoustic], check=True, env=env)  # fmt: skip
        cm = json.loads((d / "m2_corpus/corpus_manifest.json").read_text(encoding="utf-8"))
        rows = []
        for s in cm["samples"]:
            wav = (d / "m2_corpus" / s["audio"]["output_wav"]).resolve()
            rows.append({"sample_id": s["sample_id"], "speaker_id": s["speaker_id"],
                         "l1": "Vietnamese", "audio_path": str(wav),
                         "audio_sha256": sha256_file(wav)})  # fmt: skip
        tr.write_csv(d / "canonical_audio_manifest.csv", rows)
        if not (d / "features_layer_18").is_dir():
            extract_frozen_features(d / "canonical_audio_manifest.csv", xlsr, REVISION,
                                    d / "features_layer_18", AUDIO_PREPROCESSING_FINGERPRINT,
                                    device, hidden_state_layer=18)  # fmt: skip
        print(f"rate {rate}: M2 + features done", flush=True)


def feature_file(cache: Path, sid: str) -> Path:
    hits = list(cache.rglob(f"{sid}.npz"))
    assert len(hits) == 1, (sid, hits)
    return hits[0]


def score(work: Path) -> None:
    import eval_l2arctic_6spk as six
    import tier2_produce as tp

    from asa_m4.adapters.m2_adapter import load_m2

    labels = json.loads((work / "labels.json").read_text(encoding="utf-8"))["utterances"]
    for rate in rates_of(work):
        d = rate_dir(work, rate)
        canon = {r["sample_id"]: r for r in tr.read_csv(d / "canonical_audio_manifest.csv")}
        rows: dict[str, list[dict]] = {"phones": [], "per_counts": [], "gaps": []}
        for fold, spk in VN.items():
            utts = []
            for sid, lab in sorted(labels.items()):
                path = d / "m2_alignment/json" / f"{sid}.json"
                if lab["speaker_id"] != spk or sid not in canon or not path.is_file():
                    continue
                m2 = load_m2(path)
                if m2.alignment_status != "success":
                    continue
                utts.append(tp.Utterance(sid, spk, "Vietnamese", m2,
                                         json.loads(lab["phone_labels"]),
                                         canon[sid]["audio_path"], canon[sid]["audio_sha256"],
                                         feature_file(d / "features_layer_18", sid)))  # fmt: skip
            specs = [f"{sd}={LOSO_RUNS / f'fold_{fold}' / f'seed_{sd}' / 'best.pt'}"
                     for sd in (42, 52, 62)]  # fmt: skip
            arts = [f"{sd}={LOSO_ARTIFACTS / spk / f'seed_{sd}'}" for sd in (42, 52, 62)]
            heads = six.load_heads(specs, arts, None, test_speakers={spk})
            for h in heads:
                assert spk not in h["training_speakers"], (spk, h["sha"])
                h["provenance"].update(checkpoint_fold=fold, held_out_speaker=spk)
            for k, v in tp.score_heads(utts, heads, d / "work").items():
                rows[k] += v
        for k, v in rows.items():
            tr.write_csv(d / "rescore" / f"{k}.csv", v)
        print(f"rate {rate}: scored {len({r['sample_id'] for r in rows['per_counts']})}",
              flush=True)


# ---- paired analysis ---------------------------------------------------------------------------


def _num(x: str) -> float:
    return float(x) if x not in ("", None) else np.nan


def stats(rows: list[dict], weights: np.ndarray, unit: dict[str, int]) -> dict[str, np.ndarray]:
    """Per-draw statistics of one (seed, OP) slice of phones.csv rows."""
    u = np.array([unit[r["sample_id"]] for r in rows])
    dec = [r["decision"] for r in rows]
    evald = np.array([d in (*tm.DECIDED, "uncertain") for d in dec], float)
    flag = np.array([d in tm.ERROR_DECISIONS for d in dec], float)
    unc = np.array([d == "uncertain" for d in dec], float)
    cols = [evald * flag, evald * unc, evald]
    names = []
    for feat in ("log_margin", "peak_log_margin"):
        v = np.array([_num(r.get(feat, "")) for r in rows])
        for c in CLASSES:
            ok = np.array([r["label"] == c for r in rows]) & np.isfinite(v)
            cols += [np.where(ok, v, 0.0), ok.astype(float)]
            names.append(f"mean_{feat}_{c}")
    k = np.zeros((weights.shape[1], len(cols)))
    np.add.at(k, u, np.column_stack(cols))
    t = weights @ k
    out: dict[str, np.ndarray] = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        out["error_report_rate"] = t[:, 0] / t[:, 2]
        out["uncertain_rate"] = t[:, 1] / t[:, 2]
        for i, n in enumerate(names):
            out[n] = t[:, 3 + 2 * i] / t[:, 4 + 2 * i]
    out.update(tm.phone_metrics(rows, weights, unit))
    err = np.array([r["label"] != "correct" for r in rows], float)
    pk = np.array([_num(r.get("peak_log_margin", "")) for r in rows])
    ok = np.isfinite(pk)
    if ok.any():
        out["roc_auc_peak"] = np.array([tm.weighted_auc(err[ok], -pk[ok], w[u[ok]])[0]
                                        for w in weights])  # fmt: skip
    return out


METRICS = ("error_report_rate", "uncertain_rate", "mean_log_margin_correct",
           "mean_log_margin_substitution", "mean_log_margin_deletion",
           "mean_peak_log_margin_correct", "mean_peak_log_margin_substitution",
           "mean_peak_log_margin_deletion", "roc_auc", "roc_auc_peak", "forced_f1",
           "selective_f1", "forced_frr", "selective_frr", "coverage")  # fmt: skip


def paired_report(folders: dict[float, Path], n_boot: int = 1000) -> dict:
    data = {r: tr.read_csv(f / "phones.csv") for r, f in folders.items()}
    key = lambda x: (x["seed"], x["op"], x["sample_id"], x["phone_index"])  # noqa: E731
    common = set.intersection(*({key(x) for x in rows} for rows in data.values()))
    # MFA may pick another pronunciation variant at another tempo, which moves the perceived
    # gold of a few phones; pairing keeps only phones whose gold label agrees at every rate.
    labels = [{key(x): x["label"] for x in rows} for rows in data.values()]
    n_aligned = len(common)
    common = {k for k in common if len({lab[k] for lab in labels}) == 1}
    sids = sorted({k[2] for k in common})
    unit = {s: i for i, s in enumerate(sids)}
    w = tm.bootstrap_weights([s.split("_")[0] for s in sids], n_boot, 20261215, "stratified")
    out: dict = {"n_utterances": len(sids), "n_rows_paired": len(common),
                 "n_rows_gold_differs_excluded": n_aligned - len(common), "rates": {}}
    per_rate: dict[float, dict[str, dict]] = {}
    for rate, rows in data.items():
        rows = [x for x in rows if key(x) in common]
        per_rate[rate] = {}
        for op in sorted({x["op"] for x in rows}):
            seed_ids = sorted({x["seed"] for x in rows})
            per_rate[rate][op] = {sd: stats([x for x in rows if x["op"] == op and x["seed"] == sd],
                                            w, unit) for sd in seed_ids}  # fmt: skip
    base = per_rate.get(1.0)
    for rate, ops in per_rate.items():
        cell: dict = {}
        for op, seeds in ops.items():
            cell[op] = {}
            for m in METRICS:
                if not all(m in v for v in seeds.values()):
                    continue
                val = np.nanmean(np.vstack([v[m] for v in seeds.values()]), 0)
                c = {"value": tm.summarise_draws(val)}
                if base is not None and rate != 1.0:
                    ref = np.nanmean(np.vstack([v[m] for v in base[op].values()]), 0)
                    delta = tm.summarise_draws(val - ref)
                    lo, hi = delta["ci95"]
                    c["delta_vs_1.0"] = {**delta, "significant": bool(lo > 0 or hi < 0)}
                cell[op][m] = c
        out["rates"][f"{rate:.2f}"] = cell
    slow = out["rates"].get("0.80", {}).get("OP2", {})
    if slow:
        lm = slow.get("mean_log_margin_correct", {}).get("delta_vs_1.0", {})
        pk = slow.get("mean_peak_log_margin_correct", {}).get("delta_vs_1.0", {})
        frr = slow.get("forced_frr", {}).get("value", {}).get("point")
        out["verdict_0.8x"] = {
            "error_report_rate_shift_significant": slow.get("error_report_rate", {})
            .get("delta_vs_1.0", {}).get("significant"),
            "mean_margin_correct_shift_significant": lm.get("significant"),
            "peak_margin_correct_shift_significant": pk.get("significant"),
            "op2_forced_frr": frr,
            "op2_frr_commitment_kept": None if frr is None else frr <= 0.05,
            "frame_averaging_bias": bool(lm.get("significant") and not pk.get("significant")),
        }  # fmt: skip
    return out


def report_markdown(r: dict) -> str:
    lines = [f"Paired utterances {r['n_utterances']}, paired phone rows {r['n_rows_paired']}.", ""]
    for op in ("OP1", "OP2"):
        lines += [f"### {op}", "", "| Metric | " + " | ".join(f"{k}x" for k in r["rates"]) + " |",
                  "|---|" + "---|" * len(r["rates"])]  # fmt: skip
        for m in METRICS:
            cells = []
            for cell in r["rates"].values():
                c = cell.get(op, {}).get(m)
                if not c:
                    cells.append("—")
                    continue
                v = c["value"]["point"]
                d = c.get("delta_vs_1.0")
                cells.append(f"{v:.3f}" if not d else
                             f"{v:.3f} (Δ {d['point']:+.3f} [{d['ci95'][0]:+.3f}; "
                             f"{d['ci95'][1]:+.3f}]{'*' if d['significant'] else ''})")  # fmt: skip
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Δ = rate minus 1.0x, paired bootstrap 95% CI (utterances within speaker); "
              "* = CI excludes 0.", "", "Verdict at 0.8x: " + json.dumps(r.get("verdict_0.8x"))]
    return "\n".join(lines) + "\n"


def smoke(out: Path) -> None:
    """Synthetic rows: 0.8x lowers every correct phone's mean margin, not its peak margin."""
    rng = np.random.default_rng(0)
    folders = {}
    for rate, shift in ((0.8, -0.6), (1.0, 0.0), (1.2, 0.0)):
        rows = []
        for spk in ("HQTV", "PNV", "THV", "TLV"):
            for u in range(15):
                for k in range(30):
                    lab = CLASSES[min(2, int(rng.random() * 5) // 2)]
                    base = 1.5 if lab == "correct" else -0.5
                    m = base + shift * (lab == "correct") + rng.normal(0, 0.2)
                    for op in ("OP1", "OP2"):
                        dec = "correct" if m > 0.3 else "uncertain" if m > 0 else "substitution"
                        rows.append({"seed": 42, "op": op, "sample_id": f"{spk}_arctic_{u:04d}",
                                     "phone_index": k, "label": lab, "log_margin": m,
                                     "peak_log_margin": base + 1.0, "decision": dec,
                                     "speaker_id": spk})  # fmt: skip
            rng = np.random.default_rng(0)  # same labels at every rate
        folders[rate] = out / f"rate_{rate:.2f}"
        tr.write_csv(folders[rate] / "phones.csv", rows)
    r = paired_report(folders, 200)
    v = r["verdict_0.8x"]
    assert v["mean_margin_correct_shift_significant"] and v["frame_averaging_bias"], v
    assert r["rates"]["1.20"]["OP1"]["mean_log_margin_correct"]["delta_vs_1.0"]["significant"] is (
        False)  # fmt: skip
    (out / "speed_bias.md").write_text(report_markdown(r), encoding="utf-8")
    print("synthetic smoke test passed:", json.dumps(v))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--synthetic-smoke-test", type=Path, metavar="OUT_DIR")
    sub = p.add_subparsers(dest="cmd")
    a = sub.add_parser("prepare")
    a.add_argument("work", type=Path)
    a.add_argument("--rates", default="0.8,1.0,1.2")
    a.add_argument("--limit", type=int)
    b = sub.add_parser("pipeline")
    b.add_argument("work", type=Path)
    b.add_argument("--xlsr", type=Path, required=True)
    b.add_argument("--device", default="cuda")
    b.add_argument("--acoustic-model", default="english_us_arpa")
    c = sub.add_parser("score")
    c.add_argument("work", type=Path)
    d = sub.add_parser("report")
    d.add_argument("work", type=Path)
    d.add_argument("out", type=Path)
    d.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    if args.synthetic_smoke_test:
        smoke(args.synthetic_smoke_test)
    elif args.cmd == "prepare":
        prepare(args.work, [float(x) for x in args.rates.split(",")], args.limit)
    elif args.cmd == "pipeline":
        pipeline(args.work, args.xlsr, args.device, args.acoustic_model)
    elif args.cmd == "score":
        score(args.work)
    elif args.cmd == "report":
        r = paired_report({rt: rate_dir(args.work, rt) / "rescore"
                           for rt in rates_of(args.work)}, args.n_boot)  # fmt: skip
        tr.dump(args.out / "speed_bias.json", r)
        (args.out / "speed_bias.md").write_text(report_markdown(r), encoding="utf-8")
        print(report_markdown(r))
    else:
        p.error("choose a subcommand or --synthetic-smoke-test")


if __name__ == "__main__":
    main()
