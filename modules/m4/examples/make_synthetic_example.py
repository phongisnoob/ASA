"""Generate the SYNTHETIC example inputs in examples/m3_output_contract/.

WARNING - everything written by this script is synthetic:
  * the M2-shaped JSON follows the contract described in the M4 task prompt; it is NOT a real
    ASA M2 output (no real S001.json was available when M4 was written);
  * the "M3" posteriors are hand-constructed numbers, NOT the output of any acoustic model.
They exist so that the M4 CLI can be exercised end to end.  Never report results computed from
them as ASA performance.

Usage (from the repository root):  python examples/make_synthetic_example.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fixtures.synthetic import SYNTHETIC_BANNER, build_sample  # noqa: E402

OUT = ROOT / "examples" / "m3_output_contract"
WORDS = [("think", ["TH", "IH1", "NG", "K"]), ("sing", ["S", "IH1", "NG"])]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Expected (M2): TH IH NG K | S IH NG.   Synthetic acoustic evidence: S IH NG K | S IH NG.
    sample = build_sample(
        sample_id="S001",
        speaker_id="SYNTHETIC_SPK",
        words=WORDS,
        substitutions={0: "S"},  # TH -> S  (illustrative, not an experimental result)
    )
    m2, m3_json, m3_npz = sample.write(OUT)
    (OUT / "README.txt").write_text(
        SYNTHETIC_BANNER + "\n\n"
        "S001.json       synthetic M2-shaped alignment "
        "(contract from the task prompt, NOT real M2)\n"
        "S001.m3.json    M3 metadata in the proposed adapter contract v1.0 (synthetic)\n"
        "S001.m3.npz     arrays: scores [T,40] probabilities, "
        "frame_start_seconds, frame_end_seconds\n"
        "                (synthetic, hand-constructed; 20 ms frames)\n",
        encoding="utf-8",
    )
    # a deliberately fake calibration artifact, only to show the *format* of calibrated output
    (OUT.parent / "synthetic_calibration_artifact.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "kind": "asa_m4_calibration",
                "calibration_version": "cal-SYNTHETIC-DEMO-ONLY",
                "created_at": "2000-01-01T00:00:00+00:00",
                "method": "global_threshold",
                "feature": "log_margin",
                "objective": "f1",
                "uncertain_band_width": 0.0,
                "inventory": {"id": "asa-arpabet-cmu39", "version": "1.0.0"},
                "development_data": {"speaker_ids": ["SYNTHETIC_DEV"], "n_speakers": 1,
                                     "annotation_sha256": None},
                "global_model": {"type": "threshold", "threshold": 0.0},
                "phone_models": {},
                "metrics": {},
                "settings": {},
                "notes": [
                    SYNTHETIC_BANNER,
                    "HAND-WRITTEN threshold 0.0 (error iff a competitor is better supported). "
                    "It was "
                    "NOT fitted on any annotated data and has no scientific validity. Use only to "
                    "see the output format of calibrated mode.",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote", m2, m3_json, m3_npz, sep="\n  ")


if __name__ == "__main__":
    main()
