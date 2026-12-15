"""Split for the v3 "l2arctic_all" M3 head: every verified L2-ARCTIC utterance, all 24 speakers.

    python scripts/multidataset/make_l2arctic_all_split.py SUITCASE_WORK

Rows: the L2-ARCTIC rows of training/joint_full_split.csv (scripted sentences of the 24 speakers,
manually annotated, uncertain labels rejected) plus the verified suitcase narratives of the 22
speakers who recorded one (SUITCASE_WORK = textgrid_to_archives.py output with
canonical_audio_manifest.csv and features_layer_18/). Validation = LXC and YDCK, the speakers
joint_full already validated on, so model selection and M4 calibration never use a Vietnamese
speaker. No speaker is held out for testing: the Vietnamese test set is the annotated paper1
recordings (new speakers). Writes training_v3/l2arctic_all_split.csv.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFESTS = REPO / "data/manifests/multi_dataset"
VALIDATION = {"LXC", "YDCK"}


def main() -> None:
    work = Path(sys.argv[1])
    with (MANIFESTS / "training/joint_full_split.csv").open(encoding="utf-8") as f:
        base = [r for r in csv.DictReader(f) if r["dataset"] == "l2arctic"]
    assert len({r["speaker_id"] for r in base}) == 24
    cache = str(work / "features_layer_18")
    with (work / "canonical_audio_manifest.csv").open(encoding="utf-8-sig") as f:
        suitcase = [{"sample_id": r["sample_id"], "dataset": "l2arctic",
                     "speaker_id": r["speaker_id"],
                     "l1": r["l1"], "split": "", "audio_path": r["audio_path"],
                     "audio_sha256": r["audio_sha256"], "phone_ids": r["phone_ids"],
                     "phone_labels": r["phone_labels"], "verified_actual_phones": "true",
                     "label_provenance": "l2arctic_manual_annotation", "feature_cache_dir": cache}
                    for r in csv.DictReader(f)]
    rows = base + suitcase
    for r in rows:
        r["split"] = "validation" if r["speaker_id"] in VALIDATION else "train"
    assert len({r["sample_id"] for r in rows}) == len(rows)
    out = MANIFESTS / "training_v3" / "l2arctic_all_split.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(base[0]))
        w.writeheader()
        w.writerows(rows)
    print(out, len(rows), dict(Counter((r["l1"], r["split"]) for r in rows)))


if __name__ == "__main__":
    main()
