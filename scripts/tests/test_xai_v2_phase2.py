"""Phase 2 code on invented emissions and signals. No speech and no trained weights."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.xai_v2 import phase2_judges as ju  # noqa: E402


def _emission(symbols: list[str], strong: float = 0.9) -> torch.Tensor:
    """One frame of every symbol set, a blank between them."""
    n = 1 + len(ju.NAMES)
    e = torch.full((2 * len(symbols) + 1, n), (1 - strong) / (n - 1), dtype=torch.double)
    for t in range(len(e)):
        e[t, 0 if t % 2 == 0 else 1 + ju.NAMES.index(symbols[t // 2])] = strong
    return e.log()


def test_every_phone_has_symbols_and_the_cmu_set_is_complete():
    from scripts.xai.adapters import PHONE_TO_ID  # the inventory of the detectors

    assert set(ju.PHONES) == {p for p in PHONE_TO_ID if p.isalpha() and p.isupper()}
    for says in ju.SAYS.values():
        assert all(n in ju.SETS for s in says for n in s.split())


def test_scores_equal_a_sum_over_all_paths():
    e = _emission(["s", "ih"], 0.6)
    got = ju.sequence_scores(e, ["S", "IH"], 0)[ju.PHONES.index("Z")]
    z, i = 1 + ju.NAMES.index("z"), 1 + ju.NAMES.index("ih")
    total = 0.0
    for path in itertools.product((0, z, i), repeat=len(e)):
        squeezed = [k for n, k in enumerate(path) if k and (n == 0 or k != path[n - 1])]
        if squeezed == [z, i]:
            total += float(np.exp(sum(e[t, k].item() for t, k in enumerate(path))))
    assert got == pytest.approx(np.log(total), abs=1e-9)


def test_the_judge_hears_the_phone_that_is_there():
    e = _emission(["th", "ih", "s"])
    s = ju.sequence_scores(e, ["S", "IH", "S"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "TH"
    assert ju.PHONES[int(np.argmax(ju.sequence_scores(e, ["TH", "IH", "Z"], 2)))] == "S"
    # a diphthong heard as two symbols
    s = ju.sequence_scores(_emission(["a", "ih", "t"]), ["AA", "T"], 0)
    assert ju.PHONES[int(np.argmax(s))] == "AY"


def test_symbols_are_summed_and_missing_ones_get_the_floor():
    p = torch.tensor([[0.5, 0.2, 0.3]]).log()
    e = ju.group_symbols(p, {"_": 0, "s": 1, "sː": 2}, 0)
    assert e[0, 0].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("s")].exp().item() == pytest.approx(0.5)
    assert e[0, 1 + ju.NAMES.index("z")].item() == ju.FLOOR


def test_best_threshold():
    assert 1 < ju.best_threshold(np.array([2.0, 3, 4]), np.array([-1.0, 0, 1])) < 2


# ---- audio ---------------------------------------------------------------------------------------

T = (0.5, 0.62)


def _wave(seed: int = 0, seconds: float = 1.2) -> np.ndarray:
    t = np.arange(round(seconds * 16000)) / 16000
    noise = np.random.default_rng(seed).normal(0, 0.01, len(t))
    return (0.1 * np.sin(2 * np.pi * 140 * t) + noise).astype(np.float32)


def test_only_the_target_changes_and_level_and_length_are_kept():
    from scripts.xai_v2 import phase2_audio as au

    wav, donor = _wave(), 3 * _wave(1)[4000:5600]
    out = au.replace_phone(wav, T, donor)
    a, b = au.samples(*T, len(wav))
    assert np.array_equal(out[:a], wav[:a]) and np.array_equal(out[b:], wav[b:])
    assert len(out) == len(wav) and np.abs(out[a:b] - wav[a:b]).max() > 0.01
    assert au.rms(out[a:b]) == pytest.approx(au.rms(wav[a:b]), rel=0.05)
    with pytest.raises(ValueError, match="stretched"):
        au.replace_phone(wav, T, donor[:900])


def test_a_phone_put_back_in_its_own_place_changes_nothing():
    from scripts.xai_v2 import phase2_audio as au

    wav = _wave()
    a, b = au.samples(*T, len(wav))
    assert np.abs(au.replace_phone(wav, T, wav[a:b]) - wav).max() < 1e-6


@pytest.mark.parametrize("ratio", (0.67, 0.9, 1.2, 1.5))
def test_stretch_keeps_the_pitch(ratio):
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(1600) / 16000
    out = au.stretch(np.sin(2 * np.pi * 200 * t), round(1600 * ratio))
    assert len(out) == round(1600 * ratio)
    spectrum = np.abs(np.fft.rfft(out * np.hanning(len(out)), 16000))
    assert abs(int(np.argmax(spectrum)) - 200) <= 8
    assert 0.6 < au.rms(out) < 0.8


def test_bands_add_up_and_equal_energy_is_removed():
    from scripts.xai_v2 import phase2_audio as au

    wav = _wave()
    parts = [au.band_part(wav, [T], k, k) for k in range(8)]
    a, b = au.samples(*T, len(wav))
    fade = 100
    assert np.allclose(sum(parts)[a + fade : b - fade], wav[a + fade : b - fade], atol=1e-5)
    low, high = parts[0], parts[7]
    e = min(np.sum(low**2), np.sum(high**2)) / 2
    for part in (low, high):
        out = au.attenuate(wav, part, e)
        k = part == 0
        assert np.array_equal(out[k], wav[k])
        assert np.sum((wav.astype(float) - out) ** 2) == pytest.approx(e, rel=1e-3)
    assert np.array_equal(au.attenuate(wav, low, 0.0), wav)


@pytest.mark.parametrize("n", (6400, 8001, 16123, 19200))
def test_all_bands_together_give_back_the_audio(n):
    from scripts.xai_v2 import phase2_audio as au

    wav = np.random.default_rng(n).normal(0, 0.05, n).astype(np.float32)
    whole = au.band_part(wav, [(0.0, n / 16000)], 0, 7)
    assert np.abs(whole - wav).max() < 1e-6


def test_empty_bands_change_nothing():
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(19200) / 16000
    wav = (0.1 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    top = au.band_part(wav, [T], 7, 7)  # nothing up there
    assert np.abs(au.attenuate(wav, top) - wav).max() < 1e-3
    nowhere = au.band_part(wav, [(0.5, 0.5)], 0, 7)  # an interval without samples
    assert np.array_equal(au.attenuate(wav, nowhere), wav)
    assert au.EDGES[-1] == pytest.approx(8000)  # no band lies above Nyquist


def test_crossfades_leave_no_click():
    from scripts.xai_v2 import phase2_audio as au

    t = np.arange(19200) / 16000
    wav = (0.1 * np.sin(2 * np.pi * 140 * t)).astype(np.float32)
    out = au.replace_phone(wav, T, np.cos(2 * np.pi * 140 * t[:1920]))
    assert np.abs(np.diff(out)).max() < 1.5 * np.abs(np.diff(wav)).max()


def test_measures():
    from scripts.xai_v2 import phase2_audio as au

    pytest.importorskip("parselmouth")
    t = np.arange(16000) / 16000
    assert au.centroid(np.sin(2 * np.pi * 3000 * t), T) == pytest.approx(3000, abs=30)
    levels = au.band_levels(np.sin(2 * np.pi * 7000 * t), T)
    assert int(np.argmax(levels)) == 7
    # a 120 Hz pulse train through two resonances
    from scipy.signal import lfilter

    x = (np.arange(16000) % 133 == 0).astype(float)
    for f, bw in ((700, 80), (1200, 90), (2600, 150), (3500, 200)):
        r = np.exp(-np.pi * bw / 16000)
        x = lfilter([1], [1, -2 * r * np.cos(2 * np.pi * f / 16000), r * r], x)
    f1, f2 = au.formants(x / np.abs(x).max(), T)
    assert f1 == pytest.approx(700, rel=0.1) and f2 == pytest.approx(1200, rel=0.1)
    loud = np.concatenate([np.full(8000, 0.01), np.full(8000, 0.1)])
    assert au.join_jump(loud, (0.5, 0.7)) == pytest.approx(20, abs=0.1)


# ---- P3 ------------------------------------------------------------------------------------------


def test_characteristic_bands_and_matched_control():
    from scripts.xai_v2 import phase2_bands as pb

    rng = np.random.default_rng(0)
    flat = rng.normal(0, 1, (50, 8))
    high, low = flat + 9 * (np.arange(8) >= 6), flat + 9 * (np.arange(8) < 2)
    assert pb.characteristic({"high": high, "low": low}) == {"high": (6, 7), "low": (0, 1)}

    pairs = {(k, k + 1): e for k, e in enumerate((10.0, 9, 6, 40, 50, 9, 2))}
    assert pb.control(pairs, (0, 1)) == (5, 6)  # not (1, 2), which overlaps


def test_the_two_edits_take_out_the_same_energy_inside_the_target_only():
    from scripts.xai_v2 import phase2_audio as au
    from scripts.xai_v2 import phase2_bands as pb

    wav = np.random.default_rng(3).normal(0, 0.05, 19200).astype(np.float32)
    made = pb.edits(wav, T, (0, 1))
    a, b = au.samples(*T, len(wav))
    outside = np.r_[0:a, b : len(wav)]
    for name in ("characteristic", "control", *(f"target/{k}" for k in range(8))):
        assert np.array_equal(made["waves"][name][outside], wav[outside])
    for k in range(8):
        assert np.array_equal(made["waves"][f"near/{k}"][a:b], wav[a:b])
    sizes = [np.sum((made["waves"][k].astype(float) - wav) ** 2)
             for k in ("characteristic", "control")]  # fmt: skip
    assert sizes[0] == pytest.approx(sizes[1], rel=1e-3) and sizes[0] > 0


def test_p3_sign_and_close_energies():
    from scripts.xai_v2 import phase2_bands as pb

    row = {"logit": {"m": {"original": 1.0, "characteristic": -1.0, "control": 1.5}}}
    assert pb.p3(row, "m") == pytest.approx(1.5)
    assert pb.is_close({"info": {"energy_of_control_over_characteristic": 0.6}})
    assert not pb.is_close({"info": {"energy_of_control_over_characteristic": 2.1}})


def _records(design: dict) -> list[dict]:
    """10 + 4 speakers, two utterances each except the first. The characteristic edit moves the
    logit less than the control one if equal energy is removed, and more if all is removed."""
    from scripts.xai_v2 import phase1_sample as ps

    out: list[dict] = []
    bands = {f"{w}/{b}": 0.5 for w in ("target", "near", "far") for b in range(8)}
    for c, n in (("epadb", 10), ("l2arctic", 4)):
        sample = [(f"s{k}", f"{c}{k}{u}", 1, 2) for k in range(n) for u in range(1 + (k > 0))]
        design[c] = {"sample_sha256": ps.sample_hash(sample)}
        for n_row, (speaker, sid, *both) in enumerate(sample):
            for idx in both:
                small = 1.0 + (3.0 if speaker == "s0" else 0.1 * (n_row % 2))
                logit = {"original": 0.0, "characteristic": -small, "control": 5.0,
                         "whole_characteristic": 9.0, "whole_control": 5.0,
                         **bands}  # fmt: skip
                flags = {k: k != "control" for k in logit}  # flagged at first, too
                row = {"corpus": c, "speaker": speaker, "sid": sid, "idx": idx, "phone": "S",
                       "group": "fricative", "label": ("substitution", "correct")[idx - 1],
                       "published_logit_difference": 0.0, "decision": {}, "logit": {},
                       "info": {"control_bands": [0, 1],
                                "energy_of_control_over_characteristic": 0.1}}  # fmt: skip
                for kind in ("directmd", "linear_l18"):
                    row["logit"][kind], row["decision"][kind] = logit, flags  # type: ignore
                out.append(row)
    return out


def test_aggregate_from_records_to_holm(tmp_path, monkeypatch):
    import json

    from scripts.xai_v2 import phase2_bands as pb

    monkeypatch.setattr(pb, "WORK", tmp_path)
    monkeypatch.setattr(pb, "RESULTS", tmp_path)
    design: dict = {}
    rows = _records(design)
    (tmp_path / "bands_design.json").write_text(json.dumps({"corpora": design}))

    def run(some):
        (tmp_path / "bands.jsonl").write_text("\n".join(map(json.dumps, some)))
        pb.aggregate()

    run(rows)
    out = json.loads((tmp_path / "bands.json").read_text())
    m = out["corpora"]["epadb"]["models"]["directmd"]
    small = 0.05  # mean of 0 and 0.1 over the two utterances of nine speakers
    assert m["P3"]["mean"] == pytest.approx((-1 + 9 * (small - 4)) / 10)  # speakers weigh the same
    assert (m["P3"]["n_utterances"], m["P3"]["n_speakers"]) == (19, 10)
    assert m["whole_regions"]["mean"] == pytest.approx(4)
    assert m["share_of_decisions_changed"]["characteristic"] == 0
    assert m["share_of_decisions_changed"]["control"] == 1
    assert m["P3"]["p"] == 2 / 1024 and out["holm"]["P3_directmd"] == 12 / 1024
    assert out["holm"]["P1_directmd"] is None
    assert "p" not in out["corpora"]["l2arctic"]["models"]["directmd"]["P3"]
    for bad in (rows[2:], rows[:-1], rows + rows[-2:]):
        with pytest.raises(SystemExit, match="planned sample"):
            run(bad)


def test_utterances_without_a_value_are_left_out():
    from scripts.xai_v2 import phase2_bands as pb

    rows = [{"speaker": "a", "sid": s, "v": v} for s, v in (("u", 1.0), ("u", np.nan), ("w", 5.0))]
    assert pb.by_utterance(rows, lambda r: r["v"]) == [("a", 1.0), ("a", 5.0)]
    assert not pb.is_close({"info": {"energy_of_control_over_characteristic": 0.4}})


def test_far_edits_leave_the_target_and_its_surroundings():
    from scripts.xai_v2 import phase2_bands as pb

    wav = np.random.default_rng(3).normal(0, 0.05, 19200).astype(np.float32)
    made = pb.edits(wav, T, (0, 1))["waves"]["far/0"]
    a, b = round((T[0] - 0.1) * 16000), round((T[1] + 0.1) * 16000)
    assert np.array_equal(made[a:b], wav[a:b]) and not np.array_equal(made[:a], wav[:a])


# ---- entrance test of the judges -----------------------------------------------------------------


def test_rule_uses_the_threshold_of_the_pair_in_both_directions():
    from scripts.xai_v2 import phase2_entrance as en

    # this judge leans to S: LLR(S, Z) is 6 for S and 2 for Z
    said = np.array(["S", "Z"] * 12)
    s = np.full((24, 39), -50.0)
    s[:, ju.PHONES.index("S")] = np.where(said == "S", 6.0, 2.0)
    s[:, ju.PHONES.index("Z")] = 0.0
    rest = ["AA", "T", "M"]  # the other groups need one correct phone each
    rule = en.Rule(np.vstack([s, np.zeros((3, 39))]), np.array(["Z"] * 24 + rest),
                   np.array(["S"] * 27), np.array([*said, *rest]))  # fmt: skip
    assert rule.threshold("Z", "S") == 4 and rule.threshold("S", "Z") == -4
    for p, q in (("Z", "S"), ("S", "Z")):
        assert [rule.says(x, p, q) for x in s[:2]] == ["S", "Z"]


def test_balanced_accuracy_and_folds():
    from scripts.xai_v2 import phase2_entrance as en

    error = np.array([True] + [False] * 9)
    assert en.balanced(~error, error) == 0.5  # always answering "correct" is worth nothing
    speakers = np.repeat([f"s{k}" for k in range(20)], 7)
    fold = en.folds_of(speakers)
    assert all(len(set(fold[speakers == s])) == 1 for s in set(speakers))
    assert set(fold) == set(range(en.FOLDS))
    hit = np.repeat(np.arange(20) < 10, 7)
    r = en.with_interval(hit, np.arange(140) % 2 == 0, speakers)
    assert r["ci95"][0] < 0.35 and r["ci95"][1] > 0.65  # speakers are drawn, not tokens


def test_evaluate_fits_on_other_speakers_and_gates_on_the_lower_limit(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts.xai_v2 import phase2_entrance as en

    # one threshold serves 14 speakers and fails for 6
    items, rows = [], []
    for k in range(20):
        shift = 0 if k < 14 else 100
        for i in range(24):
            wrong = i % 2 == 0
            items.append((SimpleNamespace(corpus=("epadb", "l2arctic")[k % 2], speaker=f"s{k}",
                                          said="S" if wrong else "Z"), "Z", "S"))  # fmt: skip
            x = np.full(39, -500.0)
            x[ju.PHONES.index("S")], x[ju.PHONES.index("Z")] = shift + (1 if wrong else -1), 0
            rows.append(x)
    scores = np.array(rows)
    monkeypatch.setattr(en, "read", lambda root: None)
    monkeypatch.setattr(en, "pairs", lambda tokens: items)
    monkeypatch.setattr(en, "GROUPS", ("fricative",))
    monkeypatch.setattr(en, "RESULTS", tmp_path)
    monkeypatch.setattr(en, "load", lambda name, n: scores)
    monkeypatch.setattr(en, "Rule", _RuleOfOneGroup)
    monkeypatch.setattr(en, "PASS_SPEAKER", 0.0)
    en.evaluate(tmp_path)
    r = json.loads((tmp_path / "judges_natural.json").read_text())["judges"]["wav2vec2"]
    assert r["all/fricative"]["balanced_accuracy"] == pytest.approx(0.85)
    assert _RuleOfOneGroup.sizes == {16 * 24}  # 4 of 5 folds of 20 speakers
    lo, hi = r["all/fricative"]["ci95"]
    monkeypatch.setattr(en, "PASS_LOW", (lo + hi) / 2)
    en.evaluate(tmp_path)
    r = json.loads((tmp_path / "judges_natural.json").read_text())["judges"]["wav2vec2"]
    assert not r["all/fricative"]["passes"]


class _RuleOfOneGroup:
    sizes: set[int] = set()

    def __init__(self, scores, p, q, said):
        from scripts.xai_v2.phase2_entrance import llr_of

        self.sizes.add(len(scores))
        llr = llr_of(scores, q, p)
        self.cut = ju.best_threshold(llr[said == q], llr[said == p])

    def says(self, scores, p, q):
        from scripts.xai_v2.phase2_entrance import llr_of

        return q if llr_of(scores[None], [q], [p])[0] > self.cut else p


def test_load_refuses_missing_repeated_and_infinite_scores(tmp_path, monkeypatch):
    from scripts.xai_v2 import phase2_entrance as en

    monkeypatch.setattr(en, "WORK", tmp_path)
    part = tmp_path / "natural_x_0of2.npz"
    np.savez(part, ids=[0, 1], scores=np.zeros((2, 39)))
    assert en.load("x", 2).shape == (2, 39)
    with pytest.raises(SystemExit, match="finish"):
        en.load("x", 3)
    np.savez(tmp_path / "natural_x_0of1.npz", ids=[1], scores=np.zeros((1, 39)))
    with pytest.raises(SystemExit, match="same tokens"):
        en.load("x", 2)
    (tmp_path / "natural_x_0of1.npz").unlink()
    np.savez(part, ids=[0, 1], scores=np.full((2, 39), -np.inf))
    with pytest.raises(SystemExit, match="finish"):
        en.load("x", 2)


def test_pairs_use_a_correct_phone_once_and_balance_the_sides():
    from pathlib import Path

    from scripts.xai_v2 import phase2_tokens as tk

    def token(said: str, k: int) -> tk.Token:
        return tk.Token("c", "s", f"{said}{k}", 0, 1, "Z", said, (said,), 0, Path("x"))

    tokens = [token("S", k) for k in range(5)] + [token("D", k) for k in range(2)]
    tokens += [token("Z", k) for k in range(9)]
    got = tk.pairs(tokens)
    right = [(t.sid, q) for t, p, q in got if t.said == p]
    assert len({sid for sid, _ in right}) == len(right) == 7
    assert sum(q == "S" for _, q in right) == 5
    assert tk.usual_errors(tokens) == {"c": {"Z": "S"}}


# ---- P1, second gate -----------------------------------------------------------------------------


def _token(said: str, sid: str, start: float = 0.5, seconds: float = 0.1, speaker: str = "a"):
    from pathlib import Path

    from scripts.xai_v2 import phase2_tokens as tk

    return tk.Token("epadb", speaker, sid, start, start + seconds, "S", said, (said,), 0,
                    Path(f"{sid}.wav"))  # fmt: skip


def _right(phone: str, *args, **kw):
    from dataclasses import replace

    return replace(_token(phone, *args, **kw), target=phone)


@pytest.fixture
def audio(monkeypatch):
    from scripts.xai_v2 import phase2_splice as sp

    made = {}

    def wave(path):
        if path not in made:
            made[path] = _wave(len(made))
        return made[path]

    monkeypatch.setattr(sp, "wave", wave)
    return sp


def test_donors_same_speaker_other_utterance_correct_and_near(audio):
    t = _right("S", "u0")
    good = [_right("S", f"u{k}", seconds=0.1 + 0.01 * k) for k in range(1, 5)]
    bad = [_right("S", "u0", start=0.8), _right("S", "u9", speaker="b"), _token("Z", "u8"),
           _right("S", "u7", seconds=0.16), _right("Z", "u6")]  # fmt: skip
    pool = audio.Pool([t, *bad, *reversed(good)])
    got = pool.donors(t, "S", 9)
    assert set(got) == set(good)  # nothing of the same utterance, another speaker or a wrong label
    assert pool.donors(t, "S", 2) == got[:2]


def test_test_sample_one_phone_per_unseen_utterance_with_three_donors_each(audio):
    tokens = [_right(p, f"u{k}", start=s) for k in range(14) for p, s in (("Z", 0.3), ("S", 0.7))]
    pool, chosen = audio.Pool(tokens), {"epadb": {"Z": "S"}, "l2arctic": {}}
    seen = {"epadb": {"u0", "u1"}, "l2arctic": set()}
    specs = audio.plan_test(pool, chosen, seen)
    sids = [s["token"].sid for s in specs]
    assert len(sids) == len(set(sids)) == 10 and not {"u0", "u1"} & set(sids)
    for s in specs:
        assert (s["p"], s["q"]) == ("Z", "S") and len(s["donors"]) == 6
        for role, d in s["donors"].items():
            assert d.said == d.target == ("S" if role.startswith("changed") else "Z")
            assert d.sid != s["token"].sid
    few = audio.Pool(tokens[:6])
    assert audio.plan_test(few, chosen, {"epadb": set(), "l2arctic": set()}) == []


def test_edited_waves_keep_everything_outside_the_target(audio):
    t, d = _right("S", "u0"), _right("S", "u1", seconds=0.12)
    made = audio.waves_of(
        audio.spec(t, "Z", {"same_phone": d, "changed": d, "wrong_phone": d}), "controls", 0
    )
    a, b = round(0.5 * 16000), round(0.6 * 16000)
    for kind, w in made.items():
        assert np.array_equal(w[:a], made["original"][:a])
        assert np.array_equal(w[b:], made["original"][b:])
        assert (kind in ("original", "self")) == bool(np.abs(w - made["original"]).max() < 1e-6)


def test_rule_needs_the_right_phone_and_a_good_one():
    from scripts.xai_v2 import phase2_splice as sp

    s = np.full((40, 39), -20.0)
    phone = np.array(["S", "Z"] * 20)
    for i, p in enumerate(phone):
        s[i, ju.PHONES.index(p)] = 0.0
        s[i, ju.PHONES.index("Z" if p == "S" else "S")] = -4.0
    rule = sp.Rule(s, phone, [("S", "Z")])
    assert rule.accepts(s[0], "S", "S", "Z") and rule.accepts(s[1], "Z", "S", "Z")
    assert not rule.accepts(s[1], "S", "S", "Z")
    noise = s[0].copy()
    noise[ju.PHONES.index("AA")] = 50.0  # still nearer to S than to Z, but neither
    assert rule.hears(noise, "S", "Z") == "S" and not rule.accepts(noise, "S", "S", "Z")


def test_p1_uses_accepted_edits_only_and_needs_three_utterances():
    from scripts.xai_v2 import phase2_splice as sp

    def row(n, kind, ok, speaker="a", passes=True):
        return {"n": n, "kind": kind, "accepted": ok, "speaker": speaker, "corpus": "epadb",
                "group": "stop", "group_passes": passes}  # fmt: skip

    rows, scores = [], []
    for n in range(6):
        who = "a" if n < 4 else "b"  # b has two utterances only
        rows += [row(n, "original", True, who), row(n, "self", False, who),
                 row(n, "same0", True, who), row(n, "same1", False, who),
                 row(n, "changed0", n != 3, who), row(n, "changed1", n != 3, who)]  # fmt: skip
        scores.append({"n": n, "logit": {"m": {"original": 1.0, "self": 1.5, "same0": 2.0,
                                               "same1": 99.0, "changed0": 4.0,
                                               "changed1": 6.0}}})  # fmt: skip
    got = sp.values(rows, scores, "m", "accepted")
    assert [v["n"] for v in got] == [0, 1, 2]
    assert got[0]["P1"] == 3.0 and got[0]["same_minus_original"] == 1.0
    assert got[0]["self_minus_original"] == 0.5
    for r in rows:
        r["group_passes"] = False
    assert sp.values(rows, scores, "m", "accepted") == []
