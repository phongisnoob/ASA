"""v3 Phase 2 gate: PER of fine-tuned encoder runs from their exported log-probabilities.

    python scripts/multidataset/eval_finetuned_per.py .tmp/v3_finetune/runs/espeak_seed_42 \\
        --out docs/reports/.../phase2/espeak_seed_42_per.json

For each kept epoch (<run>/export/epoch_XX/<set>.npz, written by colab_finetune_encoder.py) the
greedy CTC decode is scored against:
  eval600 / eval466  the annotated realised phones of the VN TextGrids (as score_eval600.py; err
                     phones are not in the reference), eval466 = the in_eval_466_clean subset
  epadb_dev / _test  the verified actual phones of the unified manifest
PER is pooled over utterances, overall and per VN speaker (`*_by_speaker`; a VN-Adapted fold is
read on its held-out speaker only). Dev PER (used for checkpoint ranking: non-VN dev for
Zero-VN-Train, the training speakers' validation rows for VN-Adapted) comes from the run's
history.jsonl; held-out VN numbers are reported, never used to pick a checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src")]
from build_eval600 import events  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.metrics import align_counts  # noqa: E402

SPEAKERS = ("HQTV", "PNV", "THV", "TLV")


def references(vn600: Path) -> tuple[dict[str, list[str]], set[str]]:
    refs: dict[str, list[str]] = {}
    clean = set()
    with (vn600 / "vn600_manifest.csv").open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            ev = events(Path(r["annotation_path"]).read_text(encoding="utf-8-sig"))
            refs[r["sample_id"]] = [e["ppl"] for e in ev if e["ppl"] and e["ppl"] != "ERR"]
            if r["in_eval_466_clean"] == "1":
                clean.add(r["sample_id"])
    with (REPO / "data/manifests/multi_dataset/unified_manifest.csv").open(
        encoding="utf-8"
    ) as stream:
        for r in csv.DictReader(stream):
            if r["dataset"] == "epadb":
                refs[r["utterance_id"]] = json.loads(r["actual_phones"])
    return refs, clean


def per(arrays, sids, refs, phone_to_id) -> dict:
    s = d = i = n = 0
    for sid in sids:
        ref = [phone_to_id.get(p, -1) for p in refs[sid]]
        hyp = greedy_decode(np.exp(arrays[sid].astype(np.float32)), 0)[0]
        a, b, c = align_counts(ref, hyp)
        s, d, i, n = s + a, d + b, i + c, n + len(ref)
    return {"per": 100 * (s + d + i) / n, "S": s, "D": d, "I": i, "N": n, "utterances": len(sids)}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("run", type=Path)
    p.add_argument("--vn600", type=Path, default=REPO / ".tmp/v3/vn600")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    p2i = json.loads((REPO / "modules/m2/configs/phone_to_id.json").read_text(encoding="utf-8"))
    p2i = p2i.get("phone_to_id", p2i)
    refs, clean = references(args.vn600)
    history = {
        json.loads(line)["epoch"]: json.loads(line)
        for line in (args.run / "history.jsonl").read_text(encoding="utf-8").splitlines()
    }
    result: dict = {"run": args.run.name, "epochs": {}}
    for folder in sorted((args.run / "export").glob("epoch_*")):
        epoch = int(folder.name.split("_")[1])
        row = {"dev_per": history[epoch]["dev"]["per"]}
        for name in ("eval600", "epadb_dev", "epadb_test"):
            with np.load(folder / f"{name}.npz") as arrays:
                data = {k: arrays[k] for k in arrays.files}
            row[name] = per(data, sorted(data), refs, p2i)
            if name == "eval600":
                row["eval466"] = per(data, sorted(clean), refs, p2i)
                for key, pool in (("eval600", sorted(data)), ("eval466", sorted(clean))):
                    row[f"{key}_by_speaker"] = {
                        spk: per(data, [x for x in pool if x.split("_")[0] == spk], refs, p2i)
                        for spk in SPEAKERS
                    }
        result["epochs"][epoch] = row
        print(
            epoch,
            {
                k: round(v, 2)
                if not isinstance(v, dict)
                else round(v["per"], 2)
                if "per" in v
                else {s: round(x["per"], 2) for s, x in v.items()}
                for k, v in row.items()
            },
        )
    result["history"] = list(history.values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
