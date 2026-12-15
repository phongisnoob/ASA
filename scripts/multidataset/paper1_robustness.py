"""Label-free robustness check of the demo pipeline on paper1 (158 new Vietnamese speakers).

    python scripts/multidataset/paper1_robustness.py PAPER1_DIR WORK --checkpoint BEST.pt \\
        --calibration CAL.json --xlsr-dir XLSR_DIR

Pre-registered subset: every qc_flag == ok recording of tasks W1-T1 (A1 passage) and W1-T3
(E1, 10 CMU ARCTIC prompts). WORK must hold the asa-m2 corpus (m2_corpus/) and alignment
(m2_alignment/) of the paper1 recordings, sample ids "P1_<attempt_id>". M3 runs exactly as in
the demo (asa_m3.inference.predict_many on M2's canonical WAV, demo checkpoint,
CPU) and M4 analyses each
recording with the demo calibration artifact.

paper1 has no pronunciation labels, so nothing here measures accuracy: the output describes
whether the pipeline runs (alignment and analysis failures), how much it abstains, and how often
it reports errors, by recording format, task and reading speed. Writes WORK/robustness/
per_recording.csv (pseudonymous ids only) and summary.json. paper1 is research-only: commit only
aggregates.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "modules/m3/src"), str(REPO / "modules/m4/src")]
from asa_m3.cli import inventory as m3_inventory  # noqa: E402
from asa_m3.inference import predict_many  # noqa: E402
from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.config import load_config  # noqa: E402
from asa_m4.pipeline import analyze_loaded, resolve_inventory  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

TASKS = ("W1-T1", "W1-T3")
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"


def summarise(rows: list[dict], key: str) -> dict:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r[key])].append(r)
    out = {}
    for g, rs in sorted(groups.items()):
        ok = [r for r in rs if r["status"] == "analysed"]
        cell: dict = {"recordings": len(rs), "analysed": len(ok)}
        for m in ("evaluated_fraction", "error_rate_of_evaluated", "uncertain_rate_of_evaluated"):
            v = [r[m] for r in ok]
            if v:
                cell[m] = {"mean": st.mean(v), "median": st.median(v),
                           "p10": sorted(v)[len(v) // 10], "p90": sorted(v)[9 * len(v) // 10]}
        out[g] = cell
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paper1", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--calibration", type=Path, required=True)
    p.add_argument("--xlsr-dir", type=Path, required=True)
    a = p.parse_args()
    out = a.work / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    with open(a.paper1 / "metadata.csv", encoding="utf-8") as f:
        meta = [r for r in csv.DictReader(f) if r["task_id"] in TASKS and r["qc_flag"] == "ok"]
    speed = sorted(float(r["words_per_sec"]) for r in meta)
    cuts = (speed[len(speed) // 3], speed[2 * len(speed) // 3])

    cfg = load_config(REPO / "modules/m4/configs/real_m2.yaml")
    inv = resolve_inventory(cfg, str(REPO / "modules/m2/configs/phone_to_id.json"))
    artifact = CalibrationArtifact.load(a.calibration)
    m2_dir = a.work / "m2_alignment/json"
    corpus_manifest = a.work / "m2_corpus" / "corpus_manifest.json"
    m2_wav = {r["sample_id"]: (corpus_manifest.parent / r["audio"]["output_wav"]).resolve()
              for r in json.loads(corpus_manifest.read_text(encoding="utf-8"))["samples"]}
    rows, by_speaker = [], defaultdict(list)
    for r in meta:
        sid = f"P1_{r['attempt_id']}"
        row: dict = {"sample_id": sid, "speaker": r["speaker_id"][:8], "task_id": r["task_id"],
               "format": r["orig_format"], "duration_s": float(r["duration_s"]),
               "speed_tertile": 0 if float(r["words_per_sec"]) < cuts[0]
               else 1 if float(r["words_per_sec"]) < cuts[1] else 2}
        m2_path = m2_dir / f"{sid}.json"
        if not m2_path.is_file():
            row["status"] = "no_m2_alignment"
        elif json.loads(m2_path.read_text(encoding="utf-8"))["alignment_metadata"][
                "status"] != "success":
            row["status"] = "m2_alignment_failed"
        else:
            row["status"] = "pending"
            by_speaker[f"P1S{r['speaker_id']}"].append((sid, m2_wav[sid]))
        rows.append(row)
    m3_out = out / "m3"
    for k, (speaker, items) in enumerate(sorted(by_speaker.items()), 1):
        todo = [(wav, sid) for sid, wav in items if not (m3_out / f"{sid}.m3.json").is_file()]
        if todo:
            predict_many(todo, speaker, a.checkpoint, m3_inventory(), m3_out,
                         "facebook/wav2vec2-xls-r-300m", corpus_manifest, revision=REVISION,
                         xlsr_dir=a.xlsr_dir, device="cpu")
        print(f"M3 {k}/{len(by_speaker)}", flush=True)
    for row in rows:
        if row["status"] != "pending":
            continue
        sid = row["sample_id"]
        try:
            m2 = load_m2(m2_dir / f"{sid}.json")
            m3 = load_m3(m3_out / f"{sid}.m3.json", m3_out / f"{sid}.m3.npz", cfg, inv)
            res = analyze_loaded(m2, m3, cfg, inv, artifact)
        except Exception as exc:  # a failure is a finding here, not a crash
            row["status"] = f"analysis_error:{type(exc).__name__}"
            continue
        s = res["summary"]
        dc = s["decision_counts"]
        n_eval = s["n_phones_evaluated"]
        n_err = dc.get("substitution", 0) + dc.get("deletion", 0)
        row.update(status="analysed" if res["analysis_status"] == "scored_calibrated"
                   else res["analysis_status"],
                   scope=res["calibration"]["scope"].get("status"),
                   calibration_id=res["calibration"]["calibration_version"],
                   n_phones=s["n_phone_intervals"], evaluated_fraction=s["evaluated_fraction"],
                   error_rate_of_evaluated=n_err / n_eval if n_eval else 0.0,
                   uncertain_rate_of_evaluated=dc.get("uncertain", 0) / n_eval if n_eval else 0.0,
                   m2_alignment_usable=res["m2_source"]["alignment_usable_for_diagnosis"])
    with open(out / "per_recording.csv", "w", encoding="utf-8", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = {
        "subset": {"tasks": TASKS, "qc_flag": "ok", "recordings": len(rows),
                   "speakers": len({r["speaker"] for r in rows}), "speed_tertile_cuts": cuts},
        "checkpoint_name": a.checkpoint.parent.parent.name + "/" + a.checkpoint.parent.name,
        "calibration_id": sorted({r["calibration_id"] for r in rows if "calibration_id" in r}),
        "status": {k: sum(r["status"] == k for r in rows)
                   for k in sorted({r["status"] for r in rows})},
        "scope_status": sorted({str(r.get("scope")) for r in rows if r["status"] == "analysed"}),
        "all": summarise(rows, "status").get("analysed"),
        "by_format": summarise(rows, "format"),
        "by_task": summarise(rows, "task_id"),
        "by_speed_tertile": summarise(rows, "speed_tertile"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary["status"]), json.dumps(summary["all"]))


if __name__ == "__main__":
    main()
