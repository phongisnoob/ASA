"""Synthetic end-to-end smoke test of the LOSO runner. Never experimental evidence."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..config import M4Config
from ..exceptions import EvaluationError
from ..inventory import PhoneInventory
from .loso_runner import EXPECTED_RUNS, METHODS, OPERATING_POINTS, SPEAKERS, run_loso


def _smoke_sample(
    directory: Path,
    sample_id: str,
    speaker_id: str,
    local_index: int,
    inventory: PhoneInventory,
) -> tuple[Path, Path, Path, list[dict[str, Any]]]:
    phones = ["TH", "IH", "NG", "K"]
    starts = np.arange(25, dtype=float) * 0.02
    ends = starts + 0.02
    scores = np.full(
        (25, inventory.num_classes), (1 - 95 / 100) / (inventory.num_classes - 1), dtype=np.float64
    )
    scores[:, inventory.blank_id] = 95 / 100
    outcomes: dict[int, str] = {}
    if local_index % 3 == 0:
        outcomes[0] = "S"
    elif local_index % 3 == 1:
        outcomes[1] = "deletion"
    phone_alignments: list[dict[str, Any]] = []
    canonical: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []
    for i, phone in enumerate(phones):
        start, end = 0.04 + i * 0.10, 0.14 + i * 0.10
        base_id = inventory.phone_id(phone)
        outcome = outcomes.get(i)
        produced = inventory.phone_id(outcome) if outcome and outcome != "deletion" else base_id
        canonical.append(
            {
                "index": i,
                "word_index": 0,
                "token": "think",
                "base_phone": phone,
                "phone_id": base_id,
                "stress": 1 if phone == "IH" else None,
            }
        )
        phone_alignments.append(
            {
                "phone_index": i,
                "interval_index": i,
                "word_index": 0,
                "aligned_label": phone,
                "label_role": "phone",
                "aligned_base_phone": phone,
                "aligned_phone_id": base_id,
                "canonical_phone_index": i,
                "canonical_target_phone": phone,
                "canonical_target_stress": 1 if phone == "IH" else None,
                "start_time": start,
                "end_time": end,
                "source_tier": "phones",
                "realized_phone": None,
                "realized_phone_status": "not_determined_by_forced_alignment",
            }
        )
        frame_lo, frame_hi = int(round(start / 0.02)), int(round(end / 0.02))
        strength = (78 + ((local_index + i) % 4) * 4) / 100
        for frame in range(frame_lo, frame_hi):
            if outcome == "deletion":
                main, mass = inventory.blank_id, strength
            else:
                main, mass = produced, strength
            row = np.full(inventory.num_classes, (1 - mass) / (inventory.num_classes - 1))
            row[main] = mass
            scores[frame] = row
        label = (
            "correct"
            if outcome is None
            else ("deletion" if outcome == "deletion" else "substitution")
        )
        gold_rows.append(
            {
                "sample_id": sample_id,
                "speaker_id": speaker_id,
                "label": label,
                "phone_index": i,
                "target_phone": phone,
                "realized_phone": (
                    None if label == "deletion" else (phone if label == "correct" else outcome)
                ),
                "l1": "vi",
            }
        )
    m2 = {
        "schema_version": "1.0",
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "reference_text": "think",
        "tokens": ["think"],
        "canonical_phones": canonical,
        "word_alignments": [
            {"word_index": 0, "word": "think", "start_time": 0.04, "end_time": 0.44}
        ],
        "phone_alignments": phone_alignments,
        "alignment_metadata": {"status": "success", "qc_summary": {"synthetic": True}},
        "quality_flags": [],
        "provenance": {"synthetic": True},
    }
    # Emit a timestamped greedy sequence directly from these synthetic posteriors.
    path = scores.argmax(axis=1)
    decoded_ids: list[int] = []
    decoded_starts: list[float] = []
    decoded_ends: list[float] = []
    i = 0
    while i < len(path):
        j = i + 1
        while j < len(path) and path[j] == path[i]:
            j += 1
        if path[i] != inventory.blank_id:
            decoded_ids.append(int(path[i]))
            decoded_starts.append(float(starts[i]))
            decoded_ends.append(float(ends[j - 1]))
        i = j
    m2_path = directory / f"{sample_id}.json"
    m3_path = directory / f"{sample_id}.m3.json"
    npz_path = directory / f"{sample_id}.m3.npz"
    m2_path.write_text(json.dumps(m2, ensure_ascii=False), encoding="utf-8")
    np.savez(
        npz_path,
        scores=scores,
        frame_start_seconds=starts,
        frame_end_seconds=ends,
        decoded_phone_ids=np.asarray(decoded_ids, dtype=np.int64),
        decoded_start_seconds=np.asarray(decoded_starts),
        decoded_end_seconds=np.asarray(decoded_ends),
    )
    metadata = {
        "schema_version": "1.0",
        "kind": "asa_m3_phone_posteriors",
        "sample_id": sample_id,
        "speaker_id": speaker_id,
        "phone_inventory_id": inventory.inventory_id,
        "phone_inventory_version": inventory.version,
        "ctc_blank_id": inventory.blank_id,
        "num_classes": inventory.num_classes,
        "num_frames": len(scores),
        "scores_type": "probabilities",
        "scores_file": npz_path.name,
        "scores_key": "scores",
        "audio_duration_seconds": 1 / 2,
        "audio_sample_rate_hz": 16000,
        "model_name": "SYNTHETIC-NOT-A-MODEL",
        "model_revision": "synthetic",
        "frame_timing_type": "intervals",
        "decoding_mode": "ctc_greedy",
        "synthetic": True,
    }
    m3_path.write_text(json.dumps(metadata), encoding="utf-8")
    return m2_path, m3_path, npz_path, gold_rows


def run_loso_smoke(
    output_dir: str | Path, cfg: M4Config, inventory: PhoneInventory
) -> dict[str, Any]:
    """Run the actual 4×3 LOSO path over small, generated fixtures in a temporary directory."""
    with tempfile.TemporaryDirectory(prefix="asa_m4_loso_smoke_") as temp:
        root = Path(temp)
        samples_dir = root / "samples"
        samples_dir.mkdir()
        gold_rows: list[dict[str, Any]] = []
        sample_pairs: list[dict[str, Any]] = []
        for speaker in SPEAKERS:
            for local_index in range(6):
                sid = f"SYN_{speaker}_{local_index:02d}"
                m2, m3, scores, labels = _smoke_sample(
                    samples_dir, sid, speaker, local_index, inventory
                )
                gold_rows.extend(labels)
                sample_pairs.append(
                    {
                        "sample_id": sid,
                        "speaker_id": speaker,
                        "m2_json": str(m2),
                        "m3_json": str(m3),
                        "m3_scores": str(scores),
                    }
                )
        gold_path = root / "gold.csv"
        with gold_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=[
                    "sample_id",
                    "speaker_id",
                    "label",
                    "phone_index",
                    "target_phone",
                    "realized_phone",
                    "l1",
                ],
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(gold_rows)
        runs = [
            {
                "fold_speaker": run.held_out_speaker,
                "seed": run.seed,
                "checkpoint_sha256": "synthetic",
                "samples": sample_pairs,
            }
            for run in sorted(EXPECTED_RUNS)
        ]
        manifest_path = root / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "kind": "asa_m4_loso_input",
                    "schema_version": "1.0",
                    "dataset": {
                        "eligible_utterance_count": len(sample_pairs),
                        "excluded_utterance_count": 0,
                        "speaker_ids": list(SPEAKERS),
                        "synthetic_only": True,
                    },
                    "calibration_minimums": {
                        "min_total_instances": 8,
                        "min_class_instances": 4,
                        "min_phone_instances": 4,
                        "min_phone_class_instances": 1,
                        "min_isotonic_instances": 8,
                    },
                    "runs": runs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        report = run_loso(manifest_path, gold_path, output_dir, cfg, inventory, smoke=True)
        expected = len(EXPECTED_RUNS) * len(METHODS) * len(OPERATING_POINTS)
        if len(report["per_run_metrics"]) != expected:
            raise EvaluationError(
                f"Synthetic smoke expected {expected} method evaluations, got "
                f"{len(report['per_run_metrics'])}"
            )
        return report
