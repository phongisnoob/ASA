from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from asa_m3.datasets.adapters import (
    BuckeyeSegment,
    adapt_buckeye,
    adapt_speechocean,
    adapt_timit,
    buckeye_word_rejects,
    read_xlabel,
    segment_buckeye,
)
from asa_m3.datasets.manifest import make_row, validate_manifest, validate_row
from asa_m3.datasets.phoneme_maps import (
    CMU39,
    TIMIT_61_TO_CMU39,
    TIMIT_CLOSURE_RELEASES,
    TIMIT_DROPPED,
    classify_buckeye_label,
    map_epadb,
    map_speechocean,
    map_timit,
    parse_speechocean_expert_phones,
    tokenize_gmu_word,
)
from asa_m3.datasets.splits import (
    assign_roles,
    buckeye_test_speakers,
    check_invariants,
    epadb_dev_speakers,
)

TIMIT_61 = (
    "aa ae ah ao aw ax ax-h axr ay b bcl ch d dcl dh dx eh el em en eng epi er ey f g gcl h# hh hv ih ix iy jh k "
    "kcl l m n ng nx ow oy p pau pcl q r s sh t tcl th uh uw ux v w y z zh"
).split()


# ------------------------------------------------------------------ phone maps
def test_every_timit_61_symbol_is_mapped_or_dropped_never_quarantined():
    assert len(TIMIT_61) == 61
    for symbol in TIMIT_61:
        assert symbol in TIMIT_61_TO_CMU39 or symbol in TIMIT_DROPPED or symbol in TIMIT_CLOSURE_RELEASES
    assert set(TIMIT_61_TO_CMU39.values()) <= CMU39


def test_timit_folds_and_closures():
    result = map_timit(["h#", "dcl", "d", "ax", "dx", "axr", "zh", "tcl", "pau", "en", "eng", "hv", "ux", "q", "h#"])
    assert result.phones == ["D", "AH", "T", "ER", "ZH", "T", "N", "NG", "HH", "UW"]
    assert result.dropped == {"h#": 2, "dcl": 1, "pau": 1, "q": 1}
    assert result.ok


def test_timit_unreleased_closure_stands_for_its_stop_and_unknown_is_quarantined():
    assert map_timit(["kcl", "s"]).phones == ["K", "S"]
    assert map_timit(["dcl", "jh"]).phones == ["JH"]
    assert map_timit(["xx"]).quarantined == {"xx": 1}


def test_epadb_case_sensitive_aspiration_and_deletions():
    result = map_epadb(["sil", "Th", "TH", "Sh", "SH", "Ph", "Kh", "0", "AA+R", "AX", "IY1", "AE1`", " N ", "sp", ""])
    assert result.phones == ["T", "TH", "S", "SH", "P", "K", "AA", "R", "AH", "IY", "AE", "N"]
    assert result.dropped == {"0 (deleted phone)": 1}
    assert result.ok


@pytest.mark.parametrize("label", ["T*", "ERR", "err", "BH", "GH", "X", "RR", "DX", "A", "E", "O", "OSH", "k"])
def test_epadb_uncertain_err_and_spanish_symbols_quarantine_the_utterance(label):
    assert not map_epadb(["S", label]).ok


def test_speechocean_stress_and_expert_notation():
    assert map_speechocean(["W", "IY0", "IH", "ER1"]).phones == ["W", "IY", "IH", "ER"]
    assert not map_speechocean(["AX"]).ok
    assert parse_speechocean_expert_phones("B {EH0} [L] (R)") == [("B", 2), ("EH0", 1), ("L", None), ("R", 0)]


def test_gmu_diphthongs_diacritics_and_logged_drops():
    segments, result = tokenize_gmu_word("t̪ʰaɪmː")
    assert [p for _, p in segments] == ["T", "AY", "M"]
    assert result.dropped == {"diacritic U+032A": 1, "aspiration": 1, "length": 1}
    segments, result = tokenize_gmu_word("ʔɓɑp˺")
    assert [p for _, p in segments] == ["B", "AA", "P"]
    assert result.dropped["glottal stop (no CMU-39 phone)"] == 1


def test_gmu_rhotic_and_quarantine_never_silently_drop():
    assert [p for _, p in tokenize_gmu_word("hɜ˞")[0]] == ["HH", "ER"]
    assert [p for _, p in tokenize_gmu_word("hɚ")[0]] == ["HH", "ER"]
    segments, result = tokenize_gmu_word("snex")
    assert segments[-1] == ("x", None) and result.quarantined == {"x": 1}
    segments, result = tokenize_gmu_word("aʘ")
    assert segments[-1] == ("ʘ", None) and not result.ok


# ------------------------------------------------------------------ manifest schema
def _row(tmp_path: Path, **overrides):
    wav = tmp_path / f"{overrides.get('utterance_id', 'u1')}.wav"
    sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
    from asa_m3.artifacts import sha256_file

    values = dict(
        utterance_id="u1", dataset="epadb", speaker_id="spkr1", l1="Spanish", audio_path=str(wav),
        duration_sec=1.0, text="hello", canonical_phones=[], actual_phones=["HH", "AH"], actual_phones_verified=True,
        phone_scores_json="null", split_role="m3_stage1_train", audio_sha256=sha256_file(wav), source="x",
        meta_json={"source_split": "train"},
    )
    values.update(overrides)
    return make_row(**values)


def test_valid_row_passes_with_audio_checks(tmp_path):
    validate_row(_row(tmp_path))


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"actual_phones_verified": False, "actual_phones": []}, "requires verified"),
        ({"actual_phones": ["HH", "<oov:x>"]}, "CMU-39"),
        ({"text": "nan"}, "NaN"),
        ({"duration_sec": 0.1}, "duration"),
        ({"duration_sec": 45.0}, "too long for CTC"),
    ],
)
def test_invalid_rows_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_row(_row(tmp_path, **overrides), check_audio=False)


def test_audio_must_be_16k_mono_and_hash_bound(tmp_path):
    row = _row(tmp_path)
    sf.write(row["audio_path"], np.zeros((8000, 2), dtype=np.float32), 8000, subtype="PCM_16")
    with pytest.raises(ValueError, match="16 kHz mono"):
        validate_row(row)


def test_duplicate_utterance_ids_are_rejected(tmp_path):
    row = _row(tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_manifest([row, row], check_audio=False)


# ------------------------------------------------------------------ splits
def _split_row(dataset, speaker, l1="X", source_split="train", uid=None):
    return {
        "utterance_id": uid or f"{dataset}_{speaker}_{source_split}", "dataset": dataset, "speaker_id": speaker,
        "l1": l1, "meta_json": json.dumps({"source_split": source_split}), "split_role": "",
    }


def _all_datasets():
    rows = [_split_row("l2arctic", s, "Vietnamese", uid=f"{s}_a1") for s in ("HQTV", "PNV", "THV", "TLV")]
    rows += [_split_row("l2arctic", "ABA", "Arabic")]
    rows += [_split_row("epadb", f"spkr{i}", "Spanish", "train") for i in range(3)]
    rows += [_split_row("epadb", f"spkr{i}", "Spanish", "test") for i in range(100, 120)]
    rows += [_split_row("speechocean762", "1", "Mandarin", "train"), _split_row("speechocean762", "2", "Mandarin", "test")]
    rows += [_split_row("gmu", "vietnamese1", "Vietnamese", "")]
    return rows


def _folds():
    speakers = ["HQTV", "PNV", "THV", "TLV"]
    return {
        "speakers": speakers,
        "folds": [
            {"fold": i + 1, "test_speaker": s, "train_speakers": [o for o in speakers if o != s],
             "validation_speakers": [o for o in speakers if o != s],
             "samples": [{"sample_id": f"{o}_a1"} for o in speakers]}
            for i, s in enumerate(speakers)
        ],
    }


def test_roles_follow_the_plan_and_invariants_hold():
    rows = assign_roles(_all_datasets())
    check_invariants(rows, _folds())
    role = {(r["dataset"], r["speaker_id"]): r["split_role"] for r in rows}
    assert role[("l2arctic", "HQTV")] == "vn_loso"
    assert role[("l2arctic", "ABA")] == "m3_stage1_train"
    assert role[("epadb", "spkr0")] == "m3_stage1_train"
    assert role[("speechocean762", "1")] == "m4_calibration_dev"
    assert role[("speechocean762", "2")] == "test_speechocean762"
    assert role[("gmu", "vietnamese1")] == "test_gmu_vietnamese"
    epadb_test = [r["split_role"] for r in rows if r["dataset"] == "epadb" and "test" in r["meta_json"]]
    assert epadb_test.count("m4_calibration_dev") == 10 and epadb_test.count("test_epadb") == 10


def test_epadb_dev_selection_is_deterministic_and_order_free():
    speakers = {f"spkr{i}" for i in range(100, 120)}
    assert epadb_dev_speakers(speakers) == epadb_dev_speakers(set(sorted(speakers, reverse=True)))


def test_leakage_between_m3_training_and_m4_calibration_is_caught():
    rows = assign_roles(_all_datasets())
    rows.append({**_split_row("epadb", "spkr0", "Spanish", "train", uid="extra"), "split_role": "m4_calibration_dev"})
    with pytest.raises(AssertionError, match="more than one role"):
        check_invariants(rows)
    rows = assign_roles(_all_datasets())
    rows = [{**r, "split_role": "m4_calibration_dev"} if r["speaker_id"] == "ABA" else r for r in rows]
    rows.append({**_split_row("speechocean762", "1", uid="x2"), "dataset": "l2arctic", "speaker_id": "ABA", "split_role": "m3_stage1_train"})
    with pytest.raises(AssertionError):
        check_invariants(rows)


def test_locked_benchmarks_cannot_be_reassigned():
    rows = [{**r, "split_role": "m4_calibration_dev"} if r["dataset"] == "gmu" else r for r in assign_roles(_all_datasets())]
    with pytest.raises(AssertionError, match="GMU"):
        check_invariants(rows)


def test_loso_folds_must_match_the_vietnamese_rows():
    rows = assign_roles(_all_datasets())
    folds = _folds()
    folds["folds"][0]["train_speakers"].append("HQTV")
    with pytest.raises(AssertionError, match="trains on its test speaker"):
        check_invariants(rows, folds)
    extra = {**_split_row("l2arctic", "PNV", "Vietnamese", uid="PNV_a2"), "split_role": "vn_loso"}
    with pytest.raises(AssertionError, match="differ from the frozen"):
        check_invariants([*rows, extra], _folds())


# ------------------------------------------------------------------ adapters on synthetic corpora
def test_timit_adapter_on_a_mock_ldc_tree(tmp_path):
    spk = tmp_path / "TIMIT" / "TRAIN" / "DR1" / "FCJF0"
    spk.mkdir(parents=True)
    for utt in ("SI1027", "SA1"):
        sf.write(str(spk / f"{utt}.WAV"), np.zeros(8000, dtype=np.float32), 16000, subtype="PCM_16", format="WAV")
        (spk / f"{utt}.PHN").write_text("0 100 h#\n100 200 sh\n200 300 iy\n300 400 tcl\n400 500 h#\n", encoding="ascii")
        (spk / f"{utt}.TXT").write_text("0 500 She.\n", encoding="ascii")
    out = adapt_timit(tmp_path / "TIMIT", tmp_path / "wav")
    assert [r["utterance_id"] for r in out.rows] == ["timit_fcjf0_si1027"]
    assert json.loads(out.rows[0]["actual_phones"]) == ["SH", "IY", "T"]
    assert out.exclusions == [{"dataset": "timit", "utterance_id": "timit_fcjf0_sa1", "reason": "timit_sa_dialect_sentence"}]
    validate_row({**out.rows[0], "split_role": "m3_stage1_train"})


def test_speechocean_adapter_marks_only_unanimously_correct_utterances_verified(tmp_path):
    root = tmp_path / "so"
    (root / "resource").mkdir(parents=True)
    for split, speaker in (("train", "1"), ("test", "2")):
        (root / split).mkdir()
        (root / split / "utt2spk").write_text(f"u{speaker} {speaker}\n")
        (root / split / "spk2age").write_text(f"{speaker} {'8' if speaker == '1' else '30'}\n")
        (root / split / "spk2gender").write_text(f"{speaker} f\n")
        wav = root / "WAVE" / f"SPEAKER{int(speaker):04d}" / f"u{speaker}.WAV"
        wav.parent.mkdir(parents=True)
        sf.write(str(wav), np.zeros(8000, dtype=np.float32), 16000, subtype="PCM_16", format="WAV")
    word = {"phones": ["B", "EH0", "R"], "phones-accuracy": [2.0, 1.4, 2.0], "text": "BEAR"}
    scores = {"u1": {"text": "BEAR", "words": [word]}, "u2": {"text": "BEAR", "words": [{**word, "phones-accuracy": [2.0, 2.0, 2.0]}]}}
    detail = {
        "u1": {"words": [{"phones": ["B {EH0} R"] * 5}]},
        "u2": {"words": [{"phones": ["B EH0 R"] * 5}]},
    }
    (root / "resource/scores.json").write_text(json.dumps(scores))
    (root / "resource/scores-detail.json").write_text(json.dumps(detail))
    out = adapt_speechocean(root)
    by_id = {r["utterance_id"]: r for r in out.rows}
    assert by_id["so762_u1"]["actual_phones_verified"] == "false"
    assert by_id["so762_u2"]["actual_phones_verified"] == "true"
    assert json.loads(by_id["so762_u2"]["actual_phones"]) == ["B", "EH", "R"]
    assert json.loads(by_id["so762_u1"]["meta_json"])["age_group"] == "child"
    assert json.loads(by_id["so762_u1"]["phone_scores_json"])[1]["expert_scores"] == [1] * 5


# ---------------------------------------------------------------- Buckeye
BUCKEYE_INVENTORY = (
    "aa ae ah ao aw ay b ch d dh dx eh el em en eng er ey f g h hh hv ih iy jh k l m n ng nx ow oy p r s sh t "
    "th uh uw v w y z zh aan aen ahn aon awn ayn ehn ern eyn ihn iyn own oyn uhn uwn"
).split()


def test_every_buckeye_phone_symbol_maps_into_cmu39():
    for label in BUCKEYE_INVENTORY:
        kind, phone = classify_buckeye_label(label)
        assert kind == "phone" and phone in CMU39, label
    assert classify_buckeye_label("ihn") == ("phone", "IH")
    assert classify_buckeye_label("nx") == ("phone", "N") and classify_buckeye_label("dx") == ("phone", "T")


@pytest.mark.parametrize("label", ["IVER", "LAUGH", "NOISE", "UNKNOWN", "<EXCLUDE-name>", "ih+1", "ah n", "x", "q"])
def test_buckeye_non_speech_and_unknown_symbols_are_rejected(label):
    assert classify_buckeye_label(label)[0] == "reject"


def test_buckeye_glottal_t_follows_the_policy():
    assert classify_buckeye_label("tq") == ("reject", "tq")
    assert classify_buckeye_label("tq", "map_t") == ("phone", "T")
    with pytest.raises(ValueError):
        classify_buckeye_label("tq", "drop")


def _xlabel(spec: list[tuple[float, str]]) -> list[tuple[float, float, str]]:
    """Build intervals from (duration, label) pairs."""
    out, t = [], 0.0
    for duration, label in spec:
        out.append((t, t + duration, label))
        t += duration
    return out


def _phones(n: int, seconds: float, label: str = "ah") -> list[tuple[float, str]]:
    return [(seconds / n, label)] * n


def test_buckeye_segmenter_joins_short_pause_bounded_runs():
    spec = [(0.5, "SIL"), *_phones(10, 1.5), (0.3, "VOCNOISE"), *_phones(10, 1.5, "s"), (0.6, "SIL")]
    segments, rejected = segment_buckeye(_xlabel(spec))
    assert rejected == [] and len(segments) == 1
    seg = segments[0]
    assert seg.phones == ["AH"] * 10 + ["S"] * 10
    assert seg.start == pytest.approx(0.45) and seg.end == pytest.approx(0.5 + 3.3 + 0.05)
    assert seg.dropped == {"inner pause VOCNOISE": 1}


def test_buckeye_segmenter_never_joins_across_long_pauses_or_rejects():
    spec = [
        (0.5, "SIL"), *_phones(10, 1.5), (1.5, "SIL"), *_phones(10, 1.5), (0.3, "SIL"),
        *_phones(5, 3.0), (0.2, "IVER"), (0.3, "SIL"), *_phones(10, 3.0), (0.4, "SIL"),
    ]
    segments, rejected = segment_buckeye(_xlabel(spec))
    reasons = [reason for _, reason in rejected]
    assert reasons == ["too_short", "too_short", "quarantined:{'IVER': 1}"]
    assert len(segments) == 1 and len(segments[0].phones) == 10


def test_buckeye_segmenter_splits_utterances_over_ten_seconds_and_respects_transcript_breaks():
    spec = [(0.5, "SIL")]
    for _ in range(4):
        spec += [*_phones(10, 3.0), (0.3, "SIL")]
    spec += [*_phones(10, 3.0), (0.3, "SIL"), (0.0, "{E_TRANS}"), *_phones(10, 3.0), (0.3, "SIL")]
    segments, rejected = segment_buckeye(_xlabel(spec))
    assert all(seg.end - seg.start <= 10.0 + 0.1 for seg in segments)
    assert [len(seg.phones) for seg in segments] == [30, 20]
    assert [reason for _, reason in rejected] == ["not_pause_bounded"]


def test_read_xlabel_skips_the_header():
    text = "signal s0101\nnfields 1\n#\n    0.5 121 SIL\n    0.8 121 k; *\n"
    assert read_xlabel(text) == [(0.0, 0.5, "SIL"), (0.5, 0.8, "k")]


def test_adapt_buckeye_reads_zips_and_caps_each_speaker(tmp_path):
    import io
    import zipfile

    rate = 16000
    spec = [(0.5, "SIL")]
    for _ in range(3):
        spec += [*_phones(10, 3.0, "ihn"), (1.5, "SIL")]
    intervals = _xlabel(spec)
    phones = "header\n#\n" + "".join(f"  {end:.4f} 121 {label}\n" for _, end, label in intervals)
    words = "header\n#\n" + "".join(f"  {end:.4f} 122 hello; h; h; NN\n" for _, end, label in intervals)
    wav = io.BytesIO()
    sf.write(wav, np.zeros(int(intervals[-1][1] * rate) + 10), rate, subtype="PCM_16", format="WAV")
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.writestr("s0101a.wav", wav.getvalue())
        z.writestr("s0101a.phones", phones)
        z.writestr("s0101a.words", words)
    root = tmp_path / "buckeye"
    root.mkdir()
    with zipfile.ZipFile(root / "s01.zip", "w") as z:
        z.writestr("s01/s0101a.zip", inner.getvalue())
    before = sorted(p.name for p in root.iterdir())
    result = adapt_buckeye(root, tmp_path / "wav", max_per_speaker=2)
    assert sorted(p.name for p in root.iterdir()) == before
    assert len(result.rows) == 2 and [e["reason"] for e in result.exclusions] == ["over_speaker_cap"]
    row = result.rows[0]
    assert row["dataset"] == "buckeye" and row["speaker_id"] == "s01" and json.loads(row["actual_phones"]) == ["IH"] * 10
    validate_row(row)
    assert 3.0 <= float(row["duration_sec"]) <= 3.2


def test_buckeye_words_tier_marks_reject_the_utterance_but_pauses_and_edges_do_not():
    seg = BuckeyeSegment(1.0, 5.0, ["AH"] * 5, Counter())
    words = [(0.0, 1.03, "<IVER>"), (1.03, 2.0, "hello"), (2.0, 2.3, "<VOCNOISE>"), (2.3, 4.97, "world"),
             (4.97, 6.0, "<LAUGH>")]
    assert buckeye_word_rejects(words, seg) == []
    words[3] = (2.3, 4.0, "<EXCLUDE-one_two_three>")
    words.insert(4, (4.0, 4.97, "<CUTOFF-wor=world>"))
    assert buckeye_word_rejects(words, seg) == ["EXCLUDE", "CUTOFF"]


def test_buckeye_test_speakers_are_fixed_and_disjoint_from_training():
    speakers = {f"s{i:02d}" for i in range(1, 41)}
    held = buckeye_test_speakers(speakers)
    assert len(held) == 4 and held == buckeye_test_speakers(set(sorted(speakers, reverse=True)))
    rows = [{"dataset": "buckeye", "speaker_id": s, "meta_json": "{}", "l1": "English"} for s in sorted(speakers)]
    roles = {r["speaker_id"]: r["split_role"] for r in assign_roles(rows)}
    assert {s for s, role in roles.items() if role == "test_buckeye_native"} == held
    assert {role for s, role in roles.items() if s not in held} == {"m3_stage1_train"}
