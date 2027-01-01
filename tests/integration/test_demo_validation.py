from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "apps/demo/app.py"
spec = importlib.util.spec_from_file_location("asa_demo_app", APP)
assert spec and spec.loader
demo_app = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = demo_app
spec.loader.exec_module(demo_app)


def test_wav_validation_accepts_small_synthetic_pcm(tmp_path: Path) -> None:
    audio = tmp_path / "tone.wav"
    sf.write(audio, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    ok, message = demo_app.validate_wav_file(audio)
    assert ok, message


def test_wav_validation_rejects_non_wav(tmp_path: Path) -> None:
    bad = tmp_path / "recording.mp3"
    bad.write_bytes(b"not audio")
    ok, message = demo_app.validate_wav_file(bad)
    assert not ok
    assert "WAV" in message


def test_missing_live_input_and_example_return_graceful_messages() -> None:
    live_result = demo_app.run_live(None, None)
    assert live_result[4]["status"] == "unavailable"
    assert "Choose a WAV" in live_result[4]["message"]
    example_result = demo_app.load_configured_example()
    assert example_result[5]["status"] == "unavailable"
    assert "No permission-cleared example" in example_result[5]["message"]


def _offsets(phones: int, words: int) -> dict[str, int]:
    return {"phone_index": phones, "canonical_phone_index": phones, "word_index": words}


def _sentence_m4(sample_id: str, word: str, decisions: list[str]) -> dict:
    phones = [
        {
            "phone_index": i,
            "canonical_phone_index": i,
            "word_index": 0,
            "word": word,
            "start_time": 0.1 * i,
            "end_time": 0.1 * (i + 1),
            "decision": decision,
            "evidence": {"interval_used": [0.1 * i, 0.1 * (i + 1)]},
        }
        for i, decision in enumerate(decisions)
    ]
    counts = {d: decisions.count(d) for d in set(decisions)}
    return {
        "kind": "asa_m4_mdd_result",
        "sample_id": sample_id,
        "analysis_status": "scored_calibrated",
        "phone_results": phones,
        "insertion_candidates": [
            {"after_phone_index": 0, "word_index": 0, "start_time": 0.05, "end_time": 0.08}
        ],
        "word_results": [{"word_index": 0, "word": word, "n_expected_phones": len(decisions)}],
        "summary": {
            "n_phone_intervals": len(decisions),
            "n_phones_evaluated": len(decisions),
            "decision_counts": counts,
            "sequence_evidence_available": True,
            "note": "No aggregate score.",
        },
        "calibration": {"calibration_version": "cal-x"},
        "quality_flags": [{"code": "variant_unselected"}],
    }


def test_sentence_results_are_joined_on_the_recording_time_axis() -> None:
    segments = [
        {"text": "Hi.", "offset_seconds": 0.0, "index_offsets": _offsets(0, 0)},
        {"text": "Bye.", "offset_seconds": 2.0, "index_offsets": _offsets(2, 1)},
    ]
    m3 = [
        {"metadata": {}, "frame_max_posteriors": [{"time_seconds": 0.5}], "decoded_phones": ["HH"]},
        {"metadata": {}, "frame_max_posteriors": [{"time_seconds": 0.5}], "decoded_phones": ["B"]},
    ]
    m4 = [
        _sentence_m4("s1", "hi", ["correct", "substitution"]),
        _sentence_m4("s2", "bye", ["deletion", "correct"]),
    ]
    m3_data, result = demo_app.merge_sentences({"sample_id": "demo_1"}, segments, m3, m4)

    second = result["phone_results"][2]
    assert (second["phone_index"], second["word_index"], second["sentence_index"]) == (2, 1, 1)
    assert second["start_time"] == 2.0 and second["evidence"]["interval_used"] == [2.0, 2.1]
    assert [w["word_index"] for w in result["word_results"]] == [0, 1]
    assert result["insertion_candidates"][1]["after_phone_index"] == 2
    assert result["insertion_candidates"][1]["start_time"] == 2.05
    assert result["summary"]["decision_counts"] == {"correct": 2, "substitution": 1, "deletion": 1}
    assert result["summary"]["n_phone_intervals"] == 4 and result["summary"]["n_sentences"] == 2
    assert result["analysis_status"] == "scored_calibrated"
    assert result["sample_id"] == "demo_1" and result["reference_text"] == "Hi. Bye."
    assert [f["time_seconds"] for f in m3_data["frame_max_posteriors"]] == [0.5, 2.5]
    assert m3_data["decoded_phones"] == ["HH", "B"]


def test_sentences_with_different_calibrations_are_not_joined() -> None:
    m4 = [_sentence_m4("s1", "hi", ["correct"]), _sentence_m4("s2", "bye", ["correct"])]
    m4[1]["calibration"] = {"calibration_version": "cal-y"}
    segments = [{"offset_seconds": k, "index_offsets": _offsets(k, k)} for k in (0, 1)]
    try:
        demo_app.merge_sentences({"sample_id": "demo_1"}, segments, [{}, {}], m4)
    except RuntimeError as error:
        assert "calibration" in str(error)
    else:
        raise AssertionError("different calibration artifacts must not be merged")
