"""Phase 3: M4 calibrated on M3-unseen speakers, scored on benchmarks A-D.

Calibration dev set: EpaDB dev speakers (perceived-phone gold) + speechocean762 train
(expert-score gold, error = mean phone score < --cal-cutoff). Each M3 checkpoint gets its own
OP1/OP2 `auto` artifacts, fitted with asa_m4.evaluation.disjoint_calibration, which refuses any dev
speaker the checkpoint trained on or that appears in a test set.

  A  Vietnamese L2-ARCTIC LOSO: the 12 joint or Stage-2 fold checkpoints (A_joint, A_stage2), or
     the 12 7c19bf8 checkpoints (A_baseline_7c19bf8) on their held-out speaker, gold as in the
     7c19bf8 LOSO run.
  B  GMU Vietnamese paragraphs, C  speechocean762 test (cutoffs 2.0 and 1.5, PCC/Spearman, adults vs
     children), D  EpaDB test speakers: the 3 joint-full checkpoints (external), or the 12 7c19bf8
     checkpoints with their own Vietnamese-dev artifacts (external_baseline_7c19bf8).

Gold is built the way the external L2-ARCTIC check built it: a minimum-edit alignment of M2's
target phones to the reference phones (EpaDB perceived phones, GMU IPA mapped to CMU-39 with
<oov:x> kept). For speechocean762, M2 targets are aligned to the dataset's own canonical phones and
only exact matches keep an expert score; the rest are counted as excluded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "modules/m3/src"), str(REPO / "modules/m4/src")]
from asa_m3.audio_dataset import sha256_file  # noqa: E402
from asa_m3.checkpoint_io import load_checkpoint_safely  # noqa: E402
from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.export import export_m4  # noqa: E402
from asa_m3.inventory import PhoneInventory as M3Inventory  # noqa: E402
from asa_m3.metrics import align_counts  # noqa: E402
from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.config import EvaluationSettings, load_config  # noqa: E402
from asa_m4.diagnosis.sequence_aligner import (  # noqa: E402
    DecodedToken,
    TargetToken,
    align_sequences,
)
from asa_m4.evaluation.disjoint_calibration import fit_disjoint_calibration  # noqa: E402
from asa_m4.evaluation.evaluator import evaluate  # noqa: E402
from asa_m4.evaluation.gold import GoldRow, GoldTable, load_gold  # noqa: E402
from asa_m4.evaluation.loso_runner import (  # noqa: E402
    CHECKPOINT_SHA256,
    JOINT_CHECKPOINT_SHA256,
    JOINT_FULL_CHECKPOINT_SHA256,
    L2ARCTIC_ALL_CHECKPOINT_SHA256,
    STAGE2_CHECKPOINT_SHA256,
    V2_JOINT_W3_CHECKPOINT_SHA256,
    V2_STAGE2_ANCHORED_CHECKPOINT_SHA256,
    _flatten_result,
    _score_exclusions,
)
from asa_m4.pipeline import analyze_loaded, resolve_inventory  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

SEEDS = (42, 52, 62)
BALANCE_SALT = "asa-m4-balanced-dev-v1"
FOLD_SPEAKER = {1: "HQTV", 2: "PNV", 3: "THV", 4: "TLV"}
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
KEYS = (
    "roc_auc",
    "pr_auc",
    "selective_f1",
    "forced_f1",
    "aurc",
    "coverage",
    "far",
    "frr",
    "ece",
    "brier",
)

CFG = load_config(REPO / "modules/m4/configs/real_m2.yaml")
INVENTORY = resolve_inventory(CFG, REPO / "modules/m2/configs/phone_to_id.json")
M3_INVENTORY = M3Inventory.load(
    *(
        REPO / p
        for p in (
            "modules/m2/configs/phone_to_id.json",
            "modules/m2/configs/id_to_phone.json",
            "modules/m2/configs/phoneme_inventory.json",
            "modules/m4/src/asa_m4/resources/default_phone_inventory.json",
        )
    )
)
SEQ_CFG = replace(
    load_config(REPO / "modules/m4/configs/default.yaml").sequence, time_tiebreak=False
)
SETTINGS = EvaluationSettings(min_group_size=1, ece_bins=10)


def targets_of(m2) -> list[TargetToken]:
    by_index = defaultdict(list)
    for interval in m2.phone_intervals:
        if interval.canonical_phone_index is not None:
            by_index[interval.canonical_phone_index].append(interval)
    out = []
    for k, phone in enumerate(sorted(m2.canonical_phones or [], key=lambda p: p.index)):
        (iv,) = by_index[phone.index]
        out.append(
            TargetToken(
                seq_index=k,
                phone_id=phone.phone_id,
                phone=phone.phone,
                phone_index=iv.phone_index,
                canonical_phone_index=phone.index,
                word_index=phone.word_index,
                start=iv.start_time,
                end=iv.end_time,
            )
        )
    return out


def decoded_of(phones: list[str]) -> list[DecodedToken]:
    # Out-of-inventory GMU symbols (<oov:x>) get id -1, so they can never match a target phone.
    return [
        DecodedToken(
            seq_index=i,
            phone_id=int(INVENTORY.phone_to_id.get(p, -1)),
            phone=p,
            start=None,
            end=None,
            confidence=None,
        )
        for i, p in enumerate(phones)
    ]


def perceived_gold(sid: str, speaker: str, m2, phones: list[str], counts: Counter) -> list[GoldRow]:
    rows = []
    for op in align_sequences(targets_of(m2), decoded_of(phones), SEQ_CFG):
        if op.op == "insertion":
            counts["insertion"] += 1
            continue
        label = "correct" if op.op == "match" else op.op
        counts[label] += 1
        rows.append(
            GoldRow(
                sid,
                speaker,
                label,
                op.target.phone_index,
                op.target.phone,
                op.decoded.phone if op.decoded else None,
                None,
                None,
                None,
            )
        )
    return rows


def speechocean_gold(
    sid: str, speaker: str, m2, entries: list[dict], cutoff: float, counts: Counter, scores: dict
) -> list[GoldRow]:
    rows = []
    phones = [e["phone"] for e in entries]
    for op in align_sequences(targets_of(m2), decoded_of(phones), SEQ_CFG):
        if op.op != "match":
            counts[f"excluded_{op.op}"] += 1
            continue
        entry = entries[op.decoded.seq_index]
        error = entry["mean_score"] < cutoff
        counts["error" if error else "correct"] += 1
        scores[(sid, op.target.phone_index)] = entry["mean_score"]
        rows.append(
            GoldRow(
                sid,
                speaker,
                "substitution" if error else "correct",
                op.target.phone_index,
                op.target.phone,
                None,
                None,
                None,
                None,
            )
        )
    return rows


def table(rows: list[GoldRow], name: str) -> GoldTable:
    return GoldTable(rows, f"built:{name}", name, split_filter=name)


class Data:
    """Unified manifest, M2 records and gold, loaded once."""

    def __init__(self, args):
        self.args = args
        with (REPO / "data/manifests/multi_dataset/unified_manifest.csv").open(
            encoding="utf-8"
        ) as stream:
            self.rows = {r["utterance_id"]: r for r in csv.DictReader(stream)}
        self.speaker_key = {
            sid: f"{r['dataset']}:{r['speaker_id']}" for sid, r in self.rows.items()
        }
        self.cache = {
            "epadb": args.features / "epadb_gmu",
            "gmu": args.gmu_cache or args.features / "epadb_gmu",
            "speechocean762": args.features / "so762",
        }
        m2_files = {p.stem: p for p in args.m2_json.glob("*.json")}
        self.m2: dict = {}
        self.exclusions: Counter[str] = Counter()
        for sid, r in self.rows.items():
            if r["dataset"] not in self.cache:
                continue
            if sid not in m2_files:
                self.exclusions[f"{r['dataset']}:no_m2_alignment"] += 1
                continue
            m2 = load_m2(m2_files[sid])
            assert m2.audio_sha256 == r["audio_sha256"], sid
            self.m2[sid] = m2
        self.gold_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
        self.so_scores: dict = {}
        self.gold: defaultdict[str, list[GoldRow]] = defaultdict(list)
        for sid, m2 in self.m2.items():
            r, spk = self.rows[sid], self.speaker_key[sid]
            if r["dataset"] == "epadb":
                self.gold[r["split_role"]] += perceived_gold(
                    sid, spk, m2, json.loads(r["actual_phones"]), self.gold_counts[r["split_role"]]
                )
            elif r["dataset"] == "gmu":
                self.gold["test_gmu_vietnamese"] += perceived_gold(
                    sid,
                    spk,
                    m2,
                    json.loads(r["actual_phones"]),
                    self.gold_counts["test_gmu_vietnamese"],
                )
            else:
                entries = json.loads(r["phone_scores_json"])
                for cutoff in (2.0, 1.5):
                    key = f"{r['split_role']}@{cutoff}"
                    self.gold[key] += speechocean_gold(
                        sid, spk, m2, entries, cutoff, self.gold_counts[key], self.so_scores
                    )
        self.dev_rows, self.dev_sets = self.calibration_dev(args.cal_profile, args.cal_cutoff)
        self.calibration_failures: list[dict] = []
        self.dev_ids = sorted({r.sample_id for r in self.dev_rows})
        # Vietnamese LOSO gold and M2 records exactly as the 7c19bf8 M4 run used them.
        self.vn_gold = load_gold(
            args.vn_m4_inputs / "gold.csv", split_column="split", use_split=None
        )
        manifest = json.loads((args.vn_m4_inputs / "manifest.json").read_text(encoding="utf-8"))
        self.vn_m2 = {
            s["sample_id"]: load_m2(Path(s["m2_json"])) for s in manifest["runs"][0]["samples"]
        }
        self.vn_audio = {}
        with (args.vn_canonical).open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream):
                self.vn_audio[r["sample_id"]] = r

    def calibration_dev(self, profile: str, cutoff: float) -> tuple[list[GoldRow], list[str]]:
        """Development rows of one calibration profile; all of them are M3-unseen speakers.

        The balanced profiles give speechocean762 as many phone rows as EpaDB dev by taking whole
        utterances in a fixed hash order, instead of weighting 43,954 phones against 5,426.
        """
        epadb = self.gold["m4_calibration_dev"]
        so762 = self.gold[f"m4_calibration_dev@{cutoff}"]
        so_set = f"speechocean762:train@mean_score<{cutoff}"
        if profile == "mixed":
            return epadb + so762, ["epadb:m4_calibration_dev", so_set]
        if profile == "epadb_only":
            return list(epadb), ["epadb:m4_calibration_dev"]
        if profile == "so762_only":
            return list(so762), [so_set]
        adult_only = profile == "balanced_adult"
        by_utt: defaultdict[str, list[GoldRow]] = defaultdict(list)
        for row in so762:
            age = json.loads(self.rows[row.sample_id]["meta_json"]).get("age_group")
            if not adult_only or age == "adult":
                by_utt[row.sample_id].append(row)
        order = sorted(
            by_utt, key=lambda u: hashlib.sha256(f"{BALANCE_SALT}:{u}".encode()).hexdigest()
        )
        chosen: list[GoldRow] = []
        for utt in order:
            if len(chosen) >= len(epadb):
                break
            chosen += by_utt[utt]
        label = (
            f"{so_set}{'@adult' if adult_only else ''}@first_{len(chosen)}_phones_by_{BALANCE_SALT}"
        )
        return epadb + chosen, ["epadb:m4_calibration_dev", label]

    def training_speakers(self, state: dict) -> set[str]:
        ids = set(state["train_sample_ids"]) | set(state["validation_sample_ids"])
        return {self.speaker_key.get(i, "l2arctic:" + i.split("_")[0]) for i in ids}


def posteriors(
    ckpt: Path, sids: list[str], data: Data, out: Path, vn: bool = False, scope: dict | None = None
) -> tuple[dict, dict, str]:
    sha = sha256_file(ckpt)
    state = load_checkpoint_safely(ckpt)
    assert (
        state["config"]["model"].get("normalize_hidden_states") is True
        and state["hidden_state_layer"] == 18
    )
    w, b = state["head"]["weight"].float(), state["head"]["bias"].float()
    records, decoded = {}, {}
    for sid in sids:
        if vn:
            cache, speaker, audio, audio_sha = (
                data.args.vn_cache,
                data.vn_audio[sid]["speaker_id"],
                Path(data.vn_audio[sid]["audio_path"]),
                data.vn_audio[sid]["audio_sha256"],
            )
        else:
            r = data.rows[sid]
            cache, speaker, audio, audio_sha = (
                data.cache[r["dataset"]],
                r["speaker_id"],
                Path(r["audio_path"]),
                r["audio_sha256"],
            )
        meta = json.loads((cache / f"{sid}.json").read_text(encoding="utf-8"))
        assert (
            meta["audio_sha256"] == audio_sha
            and meta["checkpoint_fingerprint"] == state["encoder_checkpoint_fingerprint"]
        ), sid
        with np.load(cache / f"{sid}.npz", allow_pickle=False) as v:
            x = torch.from_numpy(np.ascontiguousarray(v["features"], dtype=np.float32))
            starts, ends = np.asarray(v["frame_start_seconds"]), np.asarray(v["frame_end_seconds"])
        with torch.inference_mode():
            probs = torch.softmax(F.linear(F.layer_norm(x, x.shape[-1:]), w, b), dim=-1).numpy()
        decoded[sid] = greedy_decode(probs, M3_INVENTORY.blank_id)[0]
        paths = export_m4(
            sid,
            speaker,
            audio,
            16000,
            probs,
            starts,
            ends,
            M3_INVENTORY,
            out,
            "asa-m3-xls-r-ctc",
            REVISION,
            {
                "canonical_audio_sha256": audio_sha,
                "canonical_audio_path": str(audio),
                "m2_sample_id": sid,
                "frame_centers_seconds": ((starts + ends) / 2).tolist(),
            },
            {
                "checkpoint_sha256": sha,
                "hidden_state_layer": 18,
                "resolved_model_revision": REVISION,
                **(scope or {}),
            },
        )
        records[sid] = load_m3(paths[0], paths[1], CFG, INVENTORY)
    return records, decoded, sha


def _m3_scope(fold_scope: dict | None) -> dict:
    """M3 provenance fields that a fold-scoped calibration artifact is checked against."""
    if not fold_scope:
        return {}
    return {
        "held_out_speaker": fold_scope["outer_fold_speaker"],
        "checkpoint_seed": fold_scope["outer_seed"],
    }


def calibrate(
    ckpt: Path,
    data: Data,
    out: Path,
    test_speakers: set[str],
    seed: int,
    fold_scope: dict | None = None,
) -> tuple[dict, str]:
    state = load_checkpoint_safely(ckpt)
    records, _, sha = posteriors(
        ckpt, data.dev_ids, data, out / "m3_dev", scope=_m3_scope(fold_scope)
    )
    raw = {sid: analyze_loaded(data.m2[sid], records[sid], CFG, INVENTORY) for sid in data.dev_ids}
    failures: dict[str, str] = {}
    artifacts = fit_disjoint_calibration(
        data.dev_rows,
        raw,
        m3_training_speakers=data.training_speakers(state),
        test_speakers=test_speakers,
        inventory_info=INVENTORY.describe(),
        seed=seed,
        artifact_dir=out / "artifacts",
        dev_info={
            "m3_checkpoint_sha256": sha,
            "m3_hidden_state_layer": 18,
            "m3_encoder_revision": REVISION,
            "calibration_profile": data.args.cal_profile,
            "dev_sets": data.dev_sets,
            **(fold_scope or {}),
        },
        failures=failures,
    )
    for op, error in failures.items():
        data.calibration_failures.append(
            {
                "checkpoint_sha256": sha,
                "seed": seed,
                **(fold_scope or {}),
                "operating_point": op,
                "status": "calibration_failed",
                "error": error,
            }
        )
    return artifacts, sha


def score(
    name: str, preds: dict, gold: list[GoldRow], artifact, op: str, run: str, seed: int
) -> dict:
    keep = {r.sample_id for r in gold}
    sub = {s: p for s, p in preds.items() if s in keep}
    report = evaluate(sub, table(gold, name), SETTINGS, calibration=artifact)
    row = _flatten_result(
        run,
        seed,
        "auto",
        op,
        report,
        artifact,
        _score_exclusions([r for r in gold if r.label != "insertion"], sub, CFG),
    )
    row["benchmark"] = name
    return row


def margin_correlation(preds: dict, data: Data, sids: set[str]) -> dict:
    from scipy.stats import pearsonr, spearmanr

    x, y = [], []
    for sid in sids:
        for pr in preds[sid]["phone_results"]:
            key = (sid, pr["phone_index"])
            if key in data.so_scores and pr.get("log_margin") is not None:
                x.append(pr["log_margin"])
                y.append(data.so_scores[key])
    if len(x) < 3:
        return {"n": len(x)}
    return {"n": len(x), "pearson": float(pearsonr(x, y)[0]), "spearman": float(spearmanr(x, y)[0])}


def phone_error_rate(decoded: dict, refs: dict) -> float:
    counts = np.zeros(4)
    for sid, ref_phones in refs.items():
        ref = [M3_INVENTORY.phone_to_id.get(p, -1) for p in ref_phones]
        s, d, i = align_counts(ref, decoded[sid])
        counts += (s, d, i, len(ref))
    return float(100 * counts[:3].sum() / counts[3])


def external_runs(data: Data, out: Path, variant: str, test_speakers: set[str]):
    """Yield (label, seed, checkpoint, sha, OP artifacts, M3 scope) for one model variant."""
    pins = {
        "joint_full": JOINT_FULL_CHECKPOINT_SHA256,
        "l2arctic_all": L2ARCTIC_ALL_CHECKPOINT_SHA256,
    }
    if variant in pins:
        for seed in SEEDS:
            ckpt = data.args.m3_root / variant / f"seed_{seed}" / "best.pt"
            artifacts, sha = calibrate(
                ckpt, data, out / variant / f"seed_{seed}", test_speakers, seed
            )
            assert sha == pins[variant][seed], ckpt
            yield variant, seed, ckpt, sha, artifacts, None
        return
    # 7c19bf8: each LOSO checkpoint with the OP1/OP2 artifacts it was calibrated with
    # (3 Vietnamese dev speakers).
    for fold, speaker in FOLD_SPEAKER.items():
        for seed in SEEDS:
            ckpt = data.args.baseline_runs / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            sha = sha256_file(ckpt)
            assert sha == CHECKPOINT_SHA256[(speaker, seed)], ckpt
            artifacts = {
                op: CalibrationArtifact.load(
                    data.args.baseline_artifacts / speaker / f"seed_{seed}" / f"{op}_auto.json"
                )
                for op in ("OP1", "OP2")
            }
            assert all(
                a.development_data["m3_checkpoint_sha256"] == sha for a in artifacts.values()
            )
            yield (
                speaker,
                seed,
                ckpt,
                sha,
                artifacts,
                {"held_out_speaker": speaker, "checkpoint_seed": seed},
            )


def external(data: Data, out: Path, variant: str = "joint_full") -> list[dict]:
    rows, extra = [], []
    tests = {
        "B_gmu": data.gold["test_gmu_vietnamese"],
        "D_epadb": data.gold["test_epadb"],
        "C_so762@2.0": data.gold["test_speechocean762@2.0"],
        "C_so762@1.5": data.gold["test_speechocean762@1.5"],
    }
    tests = {k: v for k, v in tests.items() if k in data.args.external_sets.split(",")}
    test_speakers = {r.speaker_id for g in tests.values() for r in g}
    test_ids = sorted({r.sample_id for g in tests.values() for r in g})
    age = {
        sid: json.loads(data.rows[sid]["meta_json"]).get("age_group")
        for sid in test_ids
        if data.rows[sid]["dataset"] == "speechocean762"
    }
    for label, seed, ckpt, sha, artifacts, scope in external_runs(
        data, out, variant, test_speakers
    ):
        records, decoded, _ = posteriors(
            ckpt, test_ids, data, out / f"external_{variant}" / label / f"seed_{seed}", scope=scope
        )
        raw = {sid: analyze_loaded(data.m2[sid], records[sid], CFG, INVENTORY) for sid in test_ids}
        info = {"run": label, "seed": seed, "checkpoint_sha256": sha}
        for group in ("adult", "child", None):
            sids = {s for s, g in age.items() if group in (None, g)}
            info[f"C_correlation_{group or 'all'}"] = margin_correlation(raw, data, sids)
        for name, ds in (("B_gmu", "gmu"), ("D_epadb", "epadb")):
            refs = {
                sid: json.loads(data.rows[sid]["actual_phones"])
                for sid in data.rows
                if data.rows[sid]["split_role"] in ("test_gmu_vietnamese", "test_epadb")
                and data.rows[sid]["dataset"] == ds
            }
            refs = {s: p for s, p in refs.items() if s in decoded}
            if refs:
                info[f"{name}_m3_per"] = phone_error_rate(decoded, refs)
        extra.append(info)
        for op, artifact in artifacts.items():
            preds = {
                sid: analyze_loaded(data.m2[sid], records[sid], CFG, INVENTORY, artifact)
                for sid in test_ids
            }
            for name, gold in tests.items():
                rows.append({**score(name, preds, gold, artifact, op, label, seed), "group": "all"})
                if name.startswith("C_"):
                    for group in ("adult", "child"):
                        sub = [r for r in gold if age.get(r.sample_id) == group]
                        rows.append(
                            {**score(name, preds, sub, artifact, op, label, seed), "group": group}
                        )
        print(json.dumps(info), flush=True)
    (
        out
        / ("external_extra.json" if variant == "joint_full" else f"external_{variant}_extra.json")
    ).write_text(json.dumps(extra, indent=2), encoding="utf-8")
    return rows


def loso(data: Data, out: Path, variant: str) -> list[dict]:
    rows = []
    roots = {
        "joint": data.args.m3_root / "joint",
        "stage2": data.args.m3_root / "stage2",
        "baseline_7c19bf8": data.args.baseline_runs,
    }
    pins = {
        "joint": JOINT_CHECKPOINT_SHA256,
        "stage2": STAGE2_CHECKPOINT_SHA256,
        "baseline_7c19bf8": CHECKPOINT_SHA256,
        "s2a_lr2e-4_l0": V2_STAGE2_ANCHORED_CHECKPOINT_SHA256,
        "joint_w3": V2_JOINT_W3_CHECKPOINT_SHA256,
    }
    for fold, speaker in FOLD_SPEAKER.items():
        test = [r for r in data.vn_gold.rows if r.speaker_id == speaker]
        test_ids = sorted({r.sample_id for r in test})
        for seed in SEEDS:
            # Other v2 runs (A_<run folder>) are not pinned; their SHAs go into the artifacts.
            root = roots.get(variant, data.args.m3_root / variant)
            ckpt = root / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            run_out = out / f"A_{variant}" / speaker / f"seed_{seed}"
            fold_scope = {"outer_fold_speaker": speaker, "outer_seed": seed}
            artifacts, sha = calibrate(
                ckpt, data, run_out, {f"l2arctic:{speaker}"}, seed, fold_scope
            )
            assert variant not in pins or sha == pins[variant][(speaker, seed)], ckpt
            records, _, _ = posteriors(
                ckpt, test_ids, data, run_out / "m3_test", vn=True, scope=_m3_scope(fold_scope)
            )
            for op, artifact in artifacts.items():
                preds = {
                    sid: analyze_loaded(data.vn_m2[sid], records[sid], CFG, INVENTORY, artifact)
                    for sid in test_ids
                }
                rows.append(
                    {
                        **score(f"A_{variant}", preds, test, artifact, op, speaker, seed),
                        "group": speaker,
                    }
                )
            print(f"A {variant} {speaker} seed {seed} done", flush=True)
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for key in sorted({(r["benchmark"], r["group"], r["operating_point"]) for r in rows}):
        rs = [r for r in rows if (r["benchmark"], r["group"], r["operating_point"]) == key]
        cell: dict[str, float] = {"runs": len(rs)}
        for k in KEYS:
            v = [float(r[k]) for r in rs if r.get(k) not in (None, "")]
            if v:
                cell[k] = st.mean(v)
                cell[f"{k}_sd"] = st.pstdev(v)
        out["|".join(key)] = cell
    return out


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--m2-json", type=Path, required=True)
    p.add_argument(
        "--features", type=Path, required=True, help="Directory with epadb_gmu/ and so762/ caches"
    )
    p.add_argument("--vn-cache", type=Path, required=True)
    p.add_argument("--vn-canonical", type=Path, required=True)
    p.add_argument(
        "--vn-m4-inputs",
        type=Path,
        required=True,
        help="gold.csv + manifest.json of the 7c19bf8 M4 LOSO run",
    )
    p.add_argument("--baseline-runs", type=Path, required=True)
    p.add_argument(
        "--baseline-artifacts",
        type=Path,
        help="7c19bf8 LOSO calibration artifacts (for external_baseline_7c19bf8)",
    )
    p.add_argument("--m3-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cal-cutoff", type=float, default=2.0, choices=(2.0, 1.5))
    p.add_argument(
        "--gmu-cache",
        type=Path,
        help="GMU feature cache to score instead of the paragraph one (segment_gmu_sentences.py)",
    )
    p.add_argument(
        "--external-sets",
        default="B_gmu,D_epadb,C_so762@2.0,C_so762@1.5",
        help="Comma list of the external test sets to score",
    )
    p.add_argument(
        "--cal-profile",
        default="mixed",
        choices=("mixed", "epadb_only", "balanced", "balanced_adult", "so762_only"),
        help="Calibration dev set: mixed = EpaDB dev + all speechocean762 train (v1); "
        "balanced* give speechocean762 as many phones as EpaDB dev",
    )
    p.add_argument(
        "--benchmarks",
        default="external,A_joint",
        help="Comma list of external, external_baseline_7c19bf8, external_l2arctic_all, A_joint, "
        "A_stage2, A_baseline_7c19bf8",
    )
    args = p.parse_args()
    if (
        "external_baseline_7c19bf8" in args.benchmarks.split(",")
        and args.baseline_artifacts is None
    ):
        p.error("external_baseline_7c19bf8 needs --baseline-artifacts")
    data = Data(args)
    args.out.mkdir(parents=True, exist_ok=True)
    gold_info = {
        "exclusions": dict(data.exclusions),
        "gold_counts": {k: dict(v) for k, v in data.gold_counts.items()},
        "dev_utterances": len(data.dev_ids),
        "dev_phone_rows": len(data.dev_rows),
        "calibration_profile": args.cal_profile,
        "dev_sets": data.dev_sets,
    }
    (args.out / "gold_summary.json").write_text(json.dumps(gold_info, indent=2), encoding="utf-8")
    print(json.dumps(gold_info), flush=True)
    for bench in args.benchmarks.split(","):
        data.calibration_failures.clear()
        if bench.startswith("external"):
            rows = external(
                data,
                args.out,
                bench.removeprefix("external_") if bench != "external" else "joint_full",
            )
        else:
            rows = loso(data, args.out, bench.removeprefix("A_"))
        with (args.out / f"{bench}_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        summary = summarise(rows)
        (args.out / f"{bench}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, indent=1), flush=True)
        # Operating points whose calibration could not be fitted have no metrics row; list them.
        (args.out / f"{bench}_calibration_failures.json").write_text(
            json.dumps(data.calibration_failures, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
