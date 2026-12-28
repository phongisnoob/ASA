"""Phase 4: what the training, calibration, test and noise material share, and how the conditions
were made.

python -m scripts.xai_v2.phase4_splits --data-root D:/Project/ASA-platform
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scripts.xai_v2 import phase4_conditions as pc
from scripts.xai_v2.phase0_baseline import write_json
from scripts.xai_v2.phase4_reverb import HIGH_PASS, impulse_response
from scripts.xai_v2.phase4_run import RESULTS, Inputs, fingerprint

Row = tuple[str, str, str]  # speaker, sentence, sha256 of the audio


def shared(a: list[Row], b: list[Row]) -> dict:
    who, text, audio = ({x[k] for x in a if x[k]} & {x[k] for x in b if x[k]} for k in range(3))
    return {
        "speakers": sorted(who),
        "identical_audio_files": len(audio),
        "sentences": len(text),
        "share_of_second_with_a_sentence_of_the_first": sum(x[1] in text for x in b) / len(b),
    }


def conditions() -> dict:
    noises = {"pink": "made here", "babble": "4 voices of m3_stage1_train of the same corpus, "
              "another sentence where the sentence is known", "room": "silence of other test "
              "speakers of the same corpus"}  # fmt: skip
    return {
        "records": fingerprint(), "seed": pc.SEED, "noises": noises, "scopes": pc.SCOPES,
        "snr_db": pc.SNRS,
        "reverberation": [{"wanted_s": s, "room_m": pc.ROOMS[k][0], "source_m": pc.ROOMS[k][1],
                           "microphone_m": pc.ROOMS[k][2], "measured_s":
                           pc.reverberation_time(impulse_response(k, s))}
                          for s in pc.REVERB for k in range(len(pc.ROOMS))],
        "reverberation_echoes": f"high-passed at {HIGH_PASS:.0f} Hz (phase4_reverb.py)",
        "telephone": "300-3400 Hz (Butterworth 4, zero phase), 8 kHz, 8-bit mu-law",
        "low_pass": "4 kHz (Butterworth 8, zero phase)",
        "all_simulated": True,
    }  # fmt: skip


def main() -> None:

    a = argparse.ArgumentParser()
    a.add_argument("--data-root", type=Path, required=True)
    root = a.parse_args().data_root
    csv.field_size_limit(min(sys.maxsize, 10**8))
    parts: dict[str, list[Row]] = defaultdict(list)
    path = root / "data/manifests/multi_dataset/unified_manifest.csv"
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] in ("epadb", "l2arctic") and r["split_role"] != "vn_loso":
                role = {"m3_stage1_train": "noise_voices", "m4_calibration_dev": "heads_and_dev",
                        "test_epadb": "test"}[r["split_role"]]  # fmt: skip
                sentence = " ".join(r["text"].lower().split())
                parts[f"{r['dataset']}/{role}"].append(
                    (r["speaker_id"], sentence, r["audio_sha256"]))  # fmt: skip
    x = Inputs(root, "cpu")
    for u in x.s.ctx["utts"]["l2arctic"]:  # each speaker is the test set of the head of the others
        sha = hashlib.sha256(Path(u.wav_path).read_bytes()).hexdigest()
        parts[f"l2arctic/{u.speaker}"].append((u.speaker, x.text.get(u.sid, ""), sha))
    out = {
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "parts": {k: {"utterances": len(v), "speakers": len({r[0] for r in v}),
                      "sentences": len({r[1] for r in v if r[1]}),
                      "utterances_without_a_known_sentence": sum(not r[1] for r in v)}
                  for k, v in parts.items()},
        "shared": {f"{p} & {q}": shared(parts[p], parts[q]) for p, q in combinations(parts, 2)},
        "device_or_room_labels_in_the_manifest": False,
    }  # fmt: skip
    write_json(RESULTS / "split_audit.json", out)
    write_json(RESULTS / "conditions.json", conditions())
    for k, v in (out["parts"] | out["shared"]).items():  # type: ignore[operator]
        print(k, v)


if __name__ == "__main__":
    main()
