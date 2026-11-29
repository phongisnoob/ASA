"""Tolerant parsing of M2 sub-structures whose exact shape could NOT be verified against real M2.

The adapter must (a) accept the plausible shapes, (b) never guess silently: an unrecognised
shape yields a parse warning (surfaced as a quality flag) instead of invented content.
All inputs are SYNTHETIC.
"""

import pytest

from asa_m4.adapters.m2_adapter import parse_m2
from asa_m4.exceptions import M2SchemaError
from conftest import run
from fixtures.synthetic import build_sample

pytestmark = pytest.mark.synthetic


def _m2(**overrides):
    d = build_sample().m2
    d.update(overrides)
    return d


def test_word_text_falls_back_to_tokens_then_reports_unresolved():
    rec = parse_m2(_m2(word_alignments=[{"word_index": 0, "start_time": 0.0}]))
    assert rec.word_texts == {0: "think"}  # from `tokens`
    assert rec.parse_warnings == []
    rec = parse_m2(_m2(word_alignments=None, tokens=None))
    assert rec.word_texts == {}
    assert "word_text_unresolved_from_word_alignments_or_tokens" in rec.parse_warnings


@pytest.mark.parametrize("key", ["word", "text", "label", "token"])
def test_word_text_accepts_several_key_names(key):
    rec = parse_m2(_m2(word_alignments=[{"word_index": 0, key: "think"}]))
    assert rec.word_texts == {0: "think"}


def test_canonical_phones_as_plain_strings_and_dicts():
    rec = parse_m2(_m2(canonical_phones=["TH", "IH1", "NG", "K"]))
    assert [(c.index, c.phone, c.stress) for c in rec.canonical_phones] == [
        (0, "TH", None),
        (1, "IH", 1),
        (2, "NG", None),
        (3, "K", None),
    ]
    rec = parse_m2(_m2(canonical_phones=[{"phone": "AH0", "index": 5, "word_index": 2}]))
    assert (rec.canonical_phones[0].index, rec.canonical_phones[0].stress) == (5, 0)


@pytest.mark.parametrize("bad", [[{"nothing": 1}], [42], ["not a phone!!"]])
def test_unparseable_canonical_phones_are_reported_not_guessed(bad):
    rec = parse_m2(_m2(canonical_phones=bad))
    assert rec.canonical_phones is None and "canonical_phones_unparsed" in rec.parse_warnings


def test_quality_flag_shapes():
    rec = parse_m2(
        _m2(
            quality_flags=[
                "plain_string",
                {"code": "a", "severity": "ERROR"},
                {"flag": "b", "level": "info", "word_index": 3, "message": "m"},
                {"name": "c"},
                {"no_code": True},
                123,
            ]
        )
    )
    by = {f.code: f for f in rec.flags}
    assert by["plain_string"].severity is None
    assert by["a"].severity == "error"  # case-normalised
    assert (by["b"].severity, by["b"].word_index, by["b"].message) == ("info", 3, "m")
    assert by["c"].severity is None and by["unknown_flag"].severity is None
    assert any(w.startswith("quality_flags[4]") for w in rec.parse_warnings)
    assert any(w.startswith("quality_flags[5]") for w in rec.parse_warnings)
    with pytest.raises(M2SchemaError, match="quality_flags"):
        parse_m2(_m2(quality_flags="oops"))


def test_parse_warnings_surface_as_quality_flags(tmp_path, cfg):
    smp = build_sample()
    smp.m2["quality_flags"] = [{"no_code": True}]
    res = run(smp, tmp_path, cfg)
    assert any(f["code"].startswith("quality_flags[0]") for f in res["quality_flags"])


@pytest.mark.parametrize("section", ["provenance", "alignment_metadata"])
@pytest.mark.parametrize("key", ["audio_sha256", "audio_hash_sha256", "audio_hash"])
def test_audio_hash_discovery(section, key):
    digest = "AB" * 32  # upper-case on purpose: must be normalised
    d = _m2()
    d[section] = {**d[section], key: digest}
    assert parse_m2(d).audio_sha256 == digest.lower()
    assert parse_m2(_m2()).audio_sha256 is None


def test_non_object_and_bad_nested_types_rejected():
    with pytest.raises(M2SchemaError, match="root"):
        parse_m2([])
    for mutate in (
        lambda d: d.update(phone_alignments={}),
        lambda d: d.update(alignment_metadata={"status": 5}),
        lambda d: d.update(sample_id=7),
        lambda d: d["phone_alignments"].__setitem__(1, "not an object"),
        lambda d: d["phone_alignments"][1].update(label_role=5),
        lambda d: d["phone_alignments"][1].update(phone_index="0"),
        lambda d: d["phone_alignments"][1].update(start_time=True),
    ):
        d = _m2()
        mutate(d)
        with pytest.raises(M2SchemaError):
            parse_m2(d)


def test_unknown_label_role_is_not_a_phone():
    d = _m2()
    d["phone_alignments"][0]["label_role"] = "pause"  # any role other than "phone"
    rec = parse_m2(d)
    assert len(rec.phone_intervals) == 4 and rec.intervals[0].label_role == "pause"
