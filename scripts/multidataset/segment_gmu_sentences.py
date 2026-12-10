"""WS4: sentence-level XLS-R features for the GMU paragraphs (Benchmark B), stitched back in place.

Each GMU recording reads one paragraph of four sentences. Paragraph-level features let XLS-R see
the whole 25-50 s recording; learners' apps score one sentence at a time. This script cuts every
recording into its sentences, extracts layer-18 features for each sentence clip on its own, and
writes them back on the paragraph's timeline as a cache with the paragraph's sample IDs. The M2
alignment and the gold rows stay exactly as they are, so Benchmark B scored with this cache differs
from the paragraph run only in the acoustic context the encoder saw.

Cuts fall in the middle of the pause between two sentences (from the M2 word alignment), rounded to
the 20 ms frame grid, so the clips tile the recording with no gap or overlap.

Usage:
  python scripts/multidataset/segment_gmu_sentences.py --m2-json .tmp/multidataset/m2/json_merged
      --xlsr D:/Project/asa-m3/models/pretrained/xls-r-300m --out .tmp/multidataset/gmu_sentences
Writes <out>/wav/, <out>/clip_features/, <out>/stitched/ (the cache for run_m4_benchmarks.py
--gmu-cache) and <out>/segmentation.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "modules/m3/src"))
from asa_m3.audio import AUDIO_PREPROCESSING_FINGERPRINT  # noqa: E402
from asa_m3.audio_dataset import sha256_file  # noqa: E402
from asa_m3.feature_cache import extract_frozen_features  # noqa: E402

REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
STRIDE = 320  # samples per XLS-R frame at 16 kHz
RATE = 16000


def sentence_cuts(m2: dict, n_samples: int) -> tuple[list[int], list[list[int]]]:
    """Clip boundaries in samples (0 ... n_samples) and the word indices of each sentence."""
    text = m2["reference_text"]
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s|$)", text)]
    sentence_of = {}
    for token in m2["tokens"]:
        start = token["original_span"]["start"]
        sentence_of[token["word_index"]] = sum(start >= e for e in ends)
    words: dict[int, list[int]] = {}
    for w, s in sentence_of.items():
        words.setdefault(s, []).append(w)
    timed = {
        a["word_index"]: (a["start_time"], a["end_time"])
        for a in m2["word_alignments"]
        if a["word_index"] is not None
    }
    cuts = [0]
    order = sorted(words)
    for left, right in zip(order, order[1:], strict=False):
        last_end = max(timed[w][1] for w in words[left] if w in timed)
        next_start = min(timed[w][0] for w in words[right] if w in timed)
        mid = (last_end + next_start) / 2
        cuts.append(int(round(mid * RATE / STRIDE)) * STRIDE)
    cuts.append(n_samples)
    if any(b <= a for a, b in zip(cuts, cuts[1:], strict=False)):
        raise ValueError(f"{m2['sample_id']}: sentence cuts are not increasing: {cuts}")
    return cuts, [sorted(words[s]) for s in order]


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--m2-json", type=Path, required=True)
    p.add_argument("--xlsr", type=Path, required=True, help="Pinned XLS-R snapshot")
    p.add_argument(
        "--manifest", type=Path, default=REPO / "data/manifests/multi_dataset/unified_manifest.csv"
    )
    p.add_argument(
        "--paragraph-cache", type=Path, default=REPO / ".tmp/multidataset/features/epadb_gmu"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["dataset"] == "gmu"]
    wav_dir, clip_dir, stitched = (
        args.out / "wav",
        args.out / "clip_features",
        args.out / "stitched",
    )
    for d in (wav_dir, clip_dir, stitched):
        d.mkdir(parents=True, exist_ok=True)
    plan: dict[str, dict] = {}
    clips: list[dict[str, str]] = []
    for row in rows:
        sid = row["utterance_id"]
        m2 = json.loads((args.m2_json / f"{sid}.json").read_text(encoding="utf-8"))
        samples, rate = sf.read(row["audio_path"], dtype="int16")
        assert (
            rate == RATE
            and samples.ndim == 1
            and sha256_file(Path(row["audio_path"])) == row["audio_sha256"]
        )
        cuts, words = sentence_cuts(m2, len(samples))
        plan[sid] = {"cuts_samples": cuts, "sentence_word_indices": words, "clips": []}
        for k, (a, b) in enumerate(zip(cuts, cuts[1:], strict=False)):
            clip = f"{sid}_s{k}"
            path = wav_dir / f"{clip}.wav"
            sf.write(str(path), samples[a:b], RATE, subtype="PCM_16")
            clips.append(
                {
                    "sample_id": clip,
                    "speaker_id": row["speaker_id"],
                    "l1": row["l1"],
                    "audio_path": str(path.resolve()),
                    "audio_sha256": sha256_file(path),
                }
            )
            plan[sid]["clips"].append({"clip": clip, "start_sample": a, "end_sample": b})
    extract_csv = args.out / "clips_extract.csv"
    with extract_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clips[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(clips)
    report = extract_frozen_features(
        extract_csv,
        args.xlsr,
        REVISION,
        clip_dir,
        AUDIO_PREPROCESSING_FINGERPRINT,
        args.device,
        hidden_state_layer=18,
    )
    if report["failed"]:
        raise SystemExit(f"Feature extraction failed: {report['failed'][:3]}")

    for row in rows:
        sid = row["utterance_id"]
        paragraph = json.loads((args.paragraph_cache / f"{sid}.json").read_text(encoding="utf-8"))
        feats, starts, ends = [], [], []
        for c in plan[sid]["clips"]:
            meta = json.loads((clip_dir / f"{c['clip']}.json").read_text(encoding="utf-8"))
            assert meta["checkpoint_fingerprint"] == paragraph["checkpoint_fingerprint"]
            assert meta["selected_hidden_state_layer"] == 18
            offset = c["start_sample"] / RATE
            with np.load(clip_dir / f"{c['clip']}.npz", allow_pickle=False) as v:
                feats.append(np.asarray(v["features"], dtype=np.float32))
                starts.append(np.asarray(v["frame_start_seconds"]) + offset)
                ends.append(np.asarray(v["frame_end_seconds"]) + offset)
        features = np.concatenate(feats)
        start, end = np.concatenate(starts), np.concatenate(ends)
        target = stitched / f"{sid}.npz"
        np.savez(target, features=features, frame_start_seconds=start, frame_end_seconds=end)
        meta = {
            **paragraph,
            "feature_shape": list(features.shape),
            "output_frame_count": len(features),
            "frame_centers_seconds": ((start + end) / 2).tolist(),
            "cache_file_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "segmentation": "sentence_clips_stitched",
            "stitched_from": [c["clip"] for c in plan[sid]["clips"]],
        }
        (stitched / f"{sid}.json").write_text(json.dumps(meta), encoding="utf-8")
        plan[sid]["frames"] = {
            "paragraph": paragraph["output_frame_count"],
            "stitched": len(features),
        }
    (args.out / "segmentation.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {s: {"sentences": len(v["clips"]), **v["frames"]} for s, v in plan.items()}, indent=1
        )
    )


if __name__ == "__main__":
    main()
