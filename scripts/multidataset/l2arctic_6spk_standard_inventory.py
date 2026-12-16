"""Where the standard 900-utterance L2-ARCTIC 6-speaker test stands (Paper 1, WS1).

    python scripts/multidataset/l2arctic_6spk_standard_inventory.py L2ARCTIC_DIR OUT_DIR

The standard test is the 150 manually annotated utterances of each of NJS, TLV, TNI, TXHC, YKWK
and ZHAA (900). Every annotation TextGrid of the six archives is read with M3's own archive audit
(asa_m3.dataset.audit_archive, the parser that built the verified manifests) and each utterance
gets one status:

  scored               verified labels, an M2 alignment with the same audio: in the WS1 tables
  verified_no_m2       verified labels, but no M2 alignment of that audio (needs asa-m2 only)
  excluded_by_labels   the audit drops the whole utterance (uncertain `err`, starred `X*`
                       deviations, unsupported or malformed labels): no M2 run can add it; it
                       needs a different label policy (for example: keep the utterance and leave
                       only the uncertain phones unscored)

Writes OUT_DIR/standard_900_inventory.csv (one row per utterance: status, audit reasons and the
rejected label text) and OUT_DIR/standard_900_inventory.json (counts per speaker and reason).
Reads the corpus archives only; nothing in the repository changes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip
import eval_l2arctic_6spk as six  # noqa: E402


def inventory(corpus: Path) -> tuple[list[dict], dict]:
    from asa_m3.cli import inventory as m3_inventory
    from asa_m3.dataset import audit_archive

    utts, _ = six.test_utterances()
    scored = {u.sample_id for u in utts}
    with six.JOINT.open(encoding="utf-8") as stream:
        verified = {r["sample_id"] for r in csv.DictReader(stream) if r["speaker_id"] in six.TEST}
    inv = m3_inventory()
    rows: list[dict] = []
    for speaker in six.TEST:
        report = audit_archive(corpus / f"{speaker}.zip", inv)
        excluded = {r["sample_id"]: r for r in report["excluded_manual_sample_records"]}
        labels: dict[str, list[str]] = {}
        for event in report["rejected_annotation_events"]:
            if event.get("original_label_text") is not None:
                labels.setdefault(event["sample_id"], []).append(event["original_label_text"])
        annotated = sorted({s["sample_id"] for s in report["verified_samples"]} | set(excluded))
        for sid in annotated:
            if sid in excluded:
                status = "excluded_by_labels"
            elif sid in scored:
                status = "scored"
            elif sid in verified:
                status = "verified_no_m2"
            else:  # verified by this audit but not in the training manifest
                status = "verified_not_in_manifest"
            rows.append({"sample_id": sid, "speaker_id": speaker, "l1": six.TEST[speaker],
                         "status": status,
                         "audit_reasons": "; ".join(excluded.get(sid, {}).get("exclusion_reasons",
                                                                               [])),
                         "rejected_labels": " | ".join(labels.get(sid, []))})  # fmt: skip
    by_speaker = {s: dict(Counter(r["status"] for r in rows if r["speaker_id"] == s))
                  for s in six.TEST}  # fmt: skip
    reasons = Counter(reason for r in rows if r["audit_reasons"]
                      for reason in r["audit_reasons"].split("; "))  # fmt: skip
    summary = {
        "standard_test_utterances": len(rows),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "by_speaker": by_speaker,
        "excluded_by_reason": dict(reasons),
        "note": ("excluded_by_labels utterances are dropped by the label audit, not by M2; "
                 "reaching 900 needs a label policy decision (and new layer-18 features plus "
                 "Zero-VN log-prob exports for those utterances)"),
    }  # fmt: skip
    return rows, summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("corpus", type=Path, help="l2arctic_release_v5.0 (the speaker .zip archives)")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows, summary = inventory(a.corpus)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "standard_900_inventory.csv").open("w", encoding="utf-8", newline="") as s:
        w = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (a.out / "standard_900_inventory.json").write_text(json.dumps(summary, indent=1) + "\n",
                                                       encoding="utf-8")  # fmt: skip
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
