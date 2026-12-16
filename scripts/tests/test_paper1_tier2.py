"""Paper 1 tier 2: metric formulas against hand computations, split audit, smoke runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset")]
import tier2_metrics as tm  # noqa: E402


def test_leung_canonical_only_counts_and_metrics():
    labels = ["correct", "correct", "correct", "substitution", "deletion", "substitution",
              "insertion"]  # fmt: skip
    decisions = ["correct", "substitution", "uncertain", "substitution", "correct", "deletion",
                 "substitution"]  # fmt: skip
    k = tm.leung_counts(labels, decisions)  # insertion row ignored, uncertain = accepted
    assert k == {"TA": 2, "FR": 1, "FA": 1, "TR": 2}
    m = tm.leung_metrics(k)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["frr"] == pytest.approx(1 / 3)
    assert m["far"] == pytest.approx(1 / 3)
    sel = tm.leung_counts(labels, decisions, forced=False)
    assert sel == {"TA": 1, "FR": 1, "FA": 1, "TR": 2}


def test_per_strips_artificial_silence():
    ref = ["sil", "HH", "AH", "L", "OW", "sil"]
    hyp = ["HH", "AH", "sp", "L", "UW", "Z"]
    assert tm.strip_sil(ref) == ["HH", "AH", "L", "OW"]
    assert tm.per_counts(ref, hyp) == (1, 0, 1, 4)  # OW->UW, +Z
    assert tm.per_counts(ref, hyp, strip=False)[3] == 6
    assert tm.edit_counts(list("abc"), list("ac")) == (0, 1, 0)


def test_cohen_kappa_matches_hand_computation():
    # 2x2 table [[20, 5], [10, 15]]: po = 0.7, pe = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4
    a = ["c"] * 25 + ["m"] * 25
    b = ["c"] * 20 + ["m"] * 5 + ["c"] * 10 + ["m"] * 15
    assert tm.cohen_kappa(a, b) == pytest.approx(0.4)
    assert tm.confusion(a, b, ["c", "m"]).tolist() == [[20, 5], [10, 15]]
    assert tm.cohen_kappa(a, a) == pytest.approx(1.0)


def test_auc_ece_and_bootstrap():
    y = np.array([0, 0, 1, 1])
    auc, ap = tm.weighted_auc(y, np.array([0.1, 0.4, 0.35, 0.8]))
    assert auc == pytest.approx(0.75)
    assert ap == pytest.approx((1 + 2 / 3) / 2)
    assert tm.ece(np.array([0.9, 0.9, 0.1, 0.1]), np.array([1, 1, 0, 0])) == pytest.approx(0.1)
    w = tm.bootstrap_weights(["a", "a", "b"], n_boot=50, mode="cluster")
    assert w.shape == (51, 3) and (w[0] == 1).all()
    assert (w[1:, 0] == w[1:, 1]).all()  # a speaker's utterances move together
    s = tm.bootstrap_weights(["a", "a", "b"], n_boot=50, mode="stratified")
    assert (s[1:, :2].sum(1) == 2).all() and (s[1:, 2] == 1).all()


def test_phone_metrics_point_estimates():
    rows = [{"sample_id": "u1", "label": "correct", "decision": "correct", "log_margin": 2},
            {"sample_id": "u1", "label": "correct", "decision": "uncertain", "log_margin": 0.1},
            {"sample_id": "u2", "label": "substitution", "decision": "substitution",
             "log_margin": -1},
            {"sample_id": "u2", "label": "deletion", "decision": "correct", "log_margin": 1}]
    w = tm.bootstrap_weights(["s1", "s2"], n_boot=10)
    m = tm.phone_metrics(rows, w, {"u1": 0, "u2": 1})
    assert m["forced_f1"][0] == pytest.approx(2 / 3)
    assert m["coverage"][0] == pytest.approx(0.75)
    assert m["forced_frr"][0] == 0.0 and m["forced_far"][0] == pytest.approx(0.5)


def test_6spk_split_has_no_overlap_and_audit_passes(tmp_path):
    split = json.loads((REPO / "data/splits/l2arctic_6spk_standard.json").read_text())
    assert set(split["test"]) == {"NJS", "TLV", "TNI", "TXHC", "YKWK", "ZHAA"}
    roles = [set(split[k]) for k in ("m3_train", "m3_validation", "m4_calibration")]
    roles.append(set(split["test"]))
    assert sum(len(r) for r in roles) == len(set().union(*roles)) == 24
    audit = [sys.executable, str(REPO / "scripts/multidataset/audit_leakage.py"), "--split-json"]
    assert subprocess.run([*audit, str(REPO / "data/splits/l2arctic_6spk_standard.json")],
                          capture_output=True).returncode == 0  # fmt: skip
    bad = dict(split, m3_train=split["m3_train"] + ["NJS"])
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    run = subprocess.run([*audit, str(path)], capture_output=True, text=True)
    assert run.returncode == 1 and "share ['NJS']" in run.stdout


@pytest.mark.parametrize("script", ["eval_paper1_annotations.py", "audit_speed_bias.py",
                                    "confirm_insertions_multil1.py",
                                    "ablate_single_encoder.py"])  # fmt: skip
def test_synthetic_smoke(script, tmp_path):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    run = subprocess.run([sys.executable, str(REPO / "scripts/multidataset" / script),
                          "--synthetic-smoke-test", str(tmp_path)],
                         capture_output=True, text=True, env=env)  # fmt: skip
    assert run.returncode == 0, run.stderr[-2000:]
    assert "synthetic smoke test passed" in run.stdout


def test_iaa_label_parser():
    import eval_paper1_annotations as ep

    assert ep.parse_label("") is None
    assert ep.parse_label("TH") == ("canon", "TH", "TH", "C")
    assert ep.parse_label("TH,T,s") == ("canon", "TH", "T", "S")
    assert ep.parse_label("AE,EH*,s")[3] == "U"
    assert ep.parse_label("Z,err,s")[3] == "U"
    assert ep.parse_label("D,sil,d") == ("canon", "D", "", "D")
    assert ep.parse_label("sil,AH,a") == ("insertion", "", "AH", "I")
    with pytest.raises(ValueError):
        ep.parse_label("TH,T")


def _textgrid(labels: list[str]) -> str:
    body = "".join(f'intervals [{i + 1}]:\nxmin = {i}\nxmax = {i + 1}\ntext = "{lab}"\n'
                   for i, lab in enumerate(labels))  # fmt: skip
    return f'item [1]:\n    name = "phones"\n{body}'


def test_masked_labels_keep_the_utterance_and_mark_uncertain_phones():
    import l2arctic_6spk_masked as lm

    known = {"DH", "AH", "K", "AE", "T", "S", "Z"}
    labels = ["sil", "DH", "AH0,err,s", "K", "AE1", "T,D*,s", "S,Z,s", "sil,AX,a", "T,sil,d", ""]
    phones, masked = lm.masked_labels(_textgrid(labels), known)
    assert phones == ["DH", "<unk>", "K", "AE", "<unk>", "Z", "<unk>"]
    assert masked == 3
    # a clean annotation parses exactly as the audit does: no mask
    assert lm.masked_labels(_textgrid(["DH", "AH0", "S,Z,s"]), known) == (["DH", "AH", "Z"], 0)


def test_drop_masked_leaves_unknown_phones_unscored():
    from types import SimpleNamespace

    import eval_l2arctic_6spk as six

    utts = [SimpleNamespace(sample_id="a", phones=["K", "<unk>"]),
            SimpleNamespace(sample_id="b", phones=["K", "AE"])]  # fmt: skip
    rows = {
        "phones": [{"sample_id": "a", "realized_phone": "K"},
                   {"sample_id": "a", "realized_phone": "<unk>"},
                   {"sample_id": "b", "realized_phone": ""}],
        "gaps": [{"sample_id": "a", "realized": "<unk>"}, {"sample_id": "a", "realized": ""},
                 {"sample_id": "b", "realized": "AH|<unk>"}],
        "per_counts": [{"sample_id": "a"}, {"sample_id": "b"}],
    }  # fmt: skip
    info = six.drop_masked(rows, utts)
    assert [r["realized_phone"] for r in rows["phones"]] == ["K", ""]
    assert [r["realized"] for r in rows["gaps"]] == [""]
    assert [r["sample_id"] for r in rows["per_counts"]] == ["b"]
    assert info == {"rows_dropped": {"phones": 1, "gaps": 2, "per_counts": 1},
                    "utterances_without_per": 1}  # fmt: skip
