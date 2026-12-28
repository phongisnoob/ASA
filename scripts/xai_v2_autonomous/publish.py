"""Short manifests of finished runs for the repository: hashes, no labels, no audio, no scores.

python -m scripts.xai_v2_autonomous.publish RUN [RUN ...]
"""

from __future__ import annotations

import json
import sys

from scripts.xai_v2_autonomous import provenance as pv

LONG = ("audio", "alignments", "labels", "samples", "split")  # one entry per utterance


def short(run: pv.Run) -> dict:
    old = json.loads((run.folder / "manifest.json").read_text(encoding="utf-8"))
    seal = json.loads((run.folder / "seal.json").read_text(encoding="utf-8"))
    content = {k: {"entries": len(v), "sha256": pv.digest(v)} if k in LONG else v
               for k, v in run.content.items()}  # fmt: skip
    return {"id": run.id, "content_sha256": run.content_sha256, "sessions": old["sessions"],
            "content": content,
            "seal": {k: seal[k] for k in ("records", "excluded", "notes", "finished")}
            | {"records_sha256": seal["files"]["records.jsonl"],
               "files": len(seal["files"])}}  # fmt: skip


def main() -> None:
    for name in sys.argv[1:]:
        run = pv.open_run(name)
        pv.write_once(pv.RESULTS / f"manifests/{run.id}.json", short(run))


if __name__ == "__main__":
    main()
