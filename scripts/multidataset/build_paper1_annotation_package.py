"""Annotation package for the pre-registered paper1 recordings (select_paper1_annotation.py).

    python scripts/multidataset/build_paper1_annotation_package.py PAPER1_DIR SELECTION.json \\
        M2_ALIGNMENT_DIR PACKAGE_DIR

For each selected recording: the 16 kHz WAV and a starting TextGrid from the M2/MFA alignment of
the prompt text ("words" and "phones" tiers, stress digits removed). The annotator corrects only
the phones tier, following docs/paper1_annotation_guide.md, and saves the result under
PACKAGE_DIR/annotated/ with the same file name. Also writes PACKAGE_DIR/list.csv (work list) and
PACKAGE_DIR/ingest_list.csv (input of textgrid_to_archives.py once annotation is done).
The package contains research-only audio: keep it off the repository and do not share it.
"""

import csv
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "modules/m3/src"))
from textgrid_to_archives import _textgrid  # noqa: E402

from asa_m3.textgrid import parse_textgrid  # noqa: E402


def main() -> None:
    src, selection, align, pkg = (Path(a) for a in sys.argv[1:5])
    items = json.loads(selection.read_text(encoding="utf-8"))["items"]
    with open(src / "metadata.csv", encoding="utf-8") as f:
        meta = {r["attempt_id"]: r for r in csv.DictReader(f)}
    for sub in ("audio", "textgrids", "annotated", "annotated_first", "annotated_second"):
        (pkg / sub).mkdir(parents=True, exist_ok=True)
    work, ingest = [], []
    for it in items:
        sid = f"P1_{it['attempt_id']}"
        tg_path = next((align / "textgrids").rglob(f"{sid}.TextGrid"))
        tiers = parse_textgrid(tg_path.read_text(encoding="utf-8-sig"))
        xmax = max(iv.end for iv in tiers["phones"])
        words = [(iv.start, iv.end, iv.text.strip()) for iv in tiers["words"]]
        phones = [(iv.start, iv.end, re.sub(r"[012]$", "", iv.text.strip().upper()))
                  for iv in tiers["phones"]]
        name = f"{it['speaker_code']}_{it['task_id']}"
        (pkg / "textgrids" / f"{name}.TextGrid").write_text(
            _textgrid([("words", words), ("phones", phones)], xmax), encoding="utf-8")
        wav = src / meta[it["attempt_id"]]["audio_16k_path"]
        shutil.copyfile(wav, pkg / "audio" / f"{name}.wav")
        work.append({"file": name, "speaker_code": it["speaker_code"], "task_id": it["task_id"],
                     "annotator": "", "second_check": "", "done": ""})
        ingest.append({"speaker": it["speaker_code"], "l1": "Vietnamese", "stem": it["task_id"],
                       "wav": str((pkg / "audio" / f"{name}.wav").resolve()),
                       "textgrid": str((pkg / "annotated" / f"{name}.TextGrid").resolve())})
    for fname, rows in (("list.csv", work), ("ingest_list.csv", ingest)):
        with open(pkg / fname, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    shutil.copyfile(REPO / "docs/paper1_annotation_guide.md", pkg / "HUONG_DAN.md")
    print(len(work), "recordings ->", pkg)


if __name__ == "__main__":
    main()
