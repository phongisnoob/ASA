"""Pre-registered choice of the paper1 recordings to annotate, from metadata only (no model output).

    python scripts/multidataset/select_paper1_annotation.py PAPER1_DIR OUT_DIR

20 speakers x 2 tasks: W1-T3 (E1, 10 CMU ARCTIC prompts, comparable with L2-ARCTIC) and W1-T1
(A1, connected passage). Eligible: both tasks present with qc_flag ok and the same recording
format. Strata: format (4 M4A, 16 WebM: M4A oversampled to measure its effect) x reading-speed
tertile (mean words/s of the two tasks); within each cell speakers are drawn with
random.Random(20261215). Speakers get pseudonyms P1S01..P1S20 in draw order. Writes
OUT_DIR/selection.json. paper1 is research-only: keep the output out of the repository.
"""

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

TASKS, SEED, QUOTA = ("W1-T3", "W1-T1"), 20261215, (("m4a", 4), ("webm", 16))


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows = list(csv.DictReader(open(src / "metadata.csv", encoding="utf-8")))
    by: dict[str, dict] = defaultdict(dict)
    for r in rows:
        if r["task_id"] in TASKS and r["qc_flag"] == "ok":
            by[r["speaker_id"]][r["task_id"]] = r
    elig = {s: v for s, v in by.items()
            if len(v) == 2 and v["W1-T3"]["orig_format"] == v["W1-T1"]["orig_format"]}
    speed = {s: sum(float(v[t]["words_per_sec"]) for t in TASKS) / 2 for s, v in elig.items()}
    cuts = sorted(speed.values())
    t1, t2 = cuts[len(cuts) // 3], cuts[2 * len(cuts) // 3]
    tert = {s: 0 if x < t1 else 1 if x < t2 else 2 for s, x in speed.items()}
    rng = random.Random(SEED)
    chosen: list[str] = []
    for fmt, n in QUOTA:
        pool = sorted(s for s in elig if elig[s]["W1-T3"]["orig_format"] == fmt)
        for k in range(3):
            cell = sorted(s for s in pool if tert[s] == k)
            rng.shuffle(cell)
            want = n // 3 + (1 if k < n % 3 else 0)
            take = cell[:want]
            chosen += take
            if len(take) < want:  # top up from the other tertiles of the same format
                rest = sorted(s for s in pool if s not in chosen)
                rng.shuffle(rest)
                chosen += rest[:want - len(take)]
    code = {s: f"P1S{i:02d}" for i, s in enumerate(chosen, 1)}
    items = [{"speaker_id": s, "speaker_code": code[s], "task_id": t,
              "attempt_id": elig[s][t]["attempt_id"], "format": elig[s][t]["orig_format"],
              "speed_tertile": tert[s]} for s in chosen for t in TASKS]
    out.mkdir(parents=True, exist_ok=True)
    doc = {"seed": SEED, "tasks": TASKS, "eligible_speakers": len(elig),
           "speed_tertile_cuts": [t1, t2],
           "metadata_sha256": hashlib.sha256((src / "metadata.csv").read_bytes()).hexdigest(),
           "items": items}
    (out / "selection.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(len(elig), "eligible;", len(chosen), "speakers;", len(items), "recordings")


if __name__ == "__main__":
    main()
