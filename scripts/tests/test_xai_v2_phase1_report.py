"""Phase 1 figures and tables from invented maps that went through the real aggregate step."""

from __future__ import annotations

import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from scripts.tests.test_xai import SEGMENTS, TARGET  # noqa: E402
from scripts.xai_v2 import phase1_heads as ph  # noqa: E402
from scripts.xai_v2 import phase1_report as rp  # noqa: E402
from scripts.xai_v2 import phase1_run as run  # noqa: E402
from scripts.xai_v2 import phase1_stats as st  # noqa: E402

T = 70
FOLDS = {"epadb": "epadb", "l2arctic": "HQTV"}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Results of `aggregate` on random maps: 10 and 4 speakers, 6 utterances each. No speech."""
    tmp = tmp_path_factory.mktemp("report")
    rng = np.random.default_rng(3)
    phones = {0: {"label": "correct"}, TARGET: {"label": "substitution"}}
    targets, sample = [], {}
    for corpus, n in (("epadb", 10), ("l2arctic", 4)):
        sample[corpus] = []
        for s in range(n):
            for k in range(6):
                u = SimpleNamespace(corpus=corpus, sid=f"s{s}_{k}", speaker=f"s{s}", phones=phones,
                                    segments=SEGMENTS, silences=[(0.0, 0.2)])  # fmt: skip
                targets += [run.Target(u, i, corpus == "epadb" and k < 5) for i in (TARGET, 0)]
                sample[corpus].append((u.speaker, u.sid, TARGET, 0))
    session = SimpleNamespace(targets=targets, sample=sample, rd=SimpleNamespace(VN=("HQTV",)))
    maps = {f"weights/{v.name}": {"original": "x"} for v in run.VARIANTS}
    own = {t.key: rng.normal(size=T) for t in targets}
    for v in run.VARIANTS:
        for t, kind, name in run.jobs(targets, v):
            share = 0.8 if v.name == "trained" else 0.4
            attr = share * own[t.key] + (1 - share) * rng.normal(size=T)
            maps[run.map_key(t, kind, v.name, name)] = {
                "attr": attr.tolist(), "status": "ok", "low_delta": bool(rng.random() < 0.05),
                "not_converged": False, "op2": True}  # fmt: skip
    pair = lambda: {m: {"logit": rng.normal(), "p": rng.random()}  # noqa: E731
                    for m in ("comprehensiveness", "sufficiency")}  # fmt: skip
    faith = {f"{t.key}/{k}": {"status": "ok", "ig": pair(), "occlusion": pair(),
                              "shifted": [pair()]}
             for t in targets for k in run.KINDS}  # fmt: skip
    (tmp / "heads").mkdir()
    for fold in FOLDS.values():
        for h in (*ph.HEADS, *ph.AGAIN_HEADS):
            y = torch.tensor([0.0, 1] * 60)
            logits = torch.arange(120) // 2 + (0.0 if h.startswith("perm") else 0.4 * y)
            if h.startswith("perm"):  # ties: exactly at chance
                logits = torch.zeros(120)
            torch.save({"logits": logits, "y": y, "phone": ["S"] * 120, "speaker": ["a"] * 120},
                       tmp / f"heads/{fold}_{h}.pt")  # fmt: skip
    out = tmp / "out"
    out.mkdir()
    (out / "recheck.json").write_text('{"maps_fingerprint": "fp", "n_bad": 0}')
    st.aggregate(session, SimpleNamespace(data=maps, fp="fp"), SimpleNamespace(data=faith),
                 tmp / "heads", out)  # fmt: skip
    return out, tmp / "docs"


def _load(out, name):
    return json.loads((out / name).read_text(encoding="utf-8"))


def test_everything_is_written_and_hashed(made):
    out, docs = made
    rp.main(out, docs)
    names = {p.name for p in (docs / "figures").iterdir()}
    kinds = ("confirmatory", "stability", "baselines", "randomisation")
    assert names == {f"phase_1_{n}.png" for n in kinds}
    m = _load(out, "phase_1_manifest.json")
    assert set(m["sha256"]) == {*rp.FILES, "faithfulness.json", "phase_1_tables.md", *names}
    text = (docs / "phase_1_tables.md").read_text(encoding="utf-8")
    r = _load(out, "confirmatory.json")["corpora"]["epadb"]["all_maps"]["H3/linear_l18"]
    row = next(x for x in text.splitlines() if x.startswith("| H3/linear_l18 | mọi bản đồ"))
    assert f"{r['mean']:.3f}" in row and f"{r['p_holm']:.4f}" in row and r["result"] in row
    assert text.count("| H4/directmd |") == 4


def test_each_test_is_drawn_at_its_own_place(made):
    tests = _load(made[0], "confirmatory.json")
    r = tests["corpora"]["epadb"]["all_maps"]
    fig = rp.fig_confirmatory(tests)
    want = {("H1", 0, 0), ("H2", 0, 1), ("H4", 0, 2), ("H3", 1, 0)}
    for name, panel, y in want:
        for dy, (kind, (_, color)) in zip((-0.17, 0.17), rp.KIND.items(), strict=True):
            points = [(line.get_xdata()[0], line.get_ydata()[0]) for line in fig.axes[panel].lines
                      if line.get_markersize() == 8 and line.get_color() == color]  # fmt: skip
            here = [x for x, at in points if at == pytest.approx(y + dy)]
            one = r.get(f"{name}/{kind}")
            assert here == ([] if one is None else [one["mean"]])
    rp.plt.close(fig)


def test_withheld_and_undefined_values_are_never_drawn(made):
    tests = _load(made[0], "confirmatory.json")
    r = tests["corpora"]["epadb"]["all_maps"]
    r["H4/directmd"] = {"result": st.WITHHELD}
    r["H1/directmd"] = {"n_utterances": 2, "n_speakers": 1, "n_undefined": 9}
    fig = rp.fig_confirmatory(tests)
    texts = [t.get_text() for t in fig.axes[0].texts]
    assert texts == ["too few utterances", "withheld: label control failed"]
    assert sum(line.get_markersize() == 8 for line in fig.axes[0].lines) == 3
    rp.plt.close(fig)


def test_baseline_matrix(made):
    rows = [{"corpus": c, "model": k, "metric": "spearman_abs", "baseline_a": a, "baseline_b": b,
             "mean": "0.25" if (a, b) == ("pink", "context") else ""}
            for c in rp.CORPUS for k in rp.KIND
            for a, b in itertools.combinations(rp.BASELINES, 2)]  # fmt: skip
    fig = rp.fig_baselines(rows)
    assert [(t.get_position(), t.get_text()) for t in fig.axes[0].texts] == [((1, 3), "0.25")]
    rp.plt.close(fig)


def test_no_figures_before_the_results(tmp_path):
    with pytest.raises(SystemExit, match="aggregate step first"):
        rp.main(tmp_path, tmp_path / "docs")
