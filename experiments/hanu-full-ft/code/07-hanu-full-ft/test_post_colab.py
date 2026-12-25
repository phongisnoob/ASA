"""Kiểm thử bước hậu xử lý bằng dữ liệu giả, không đụng vào results/ và report/ của repo.

    pytest -q test_post_colab.py      (cần numpy, scipy, pyarrow, scikit-learn và ASA_DIR)
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import run_post_colab as rp  # noqa: E402

original = {}  # bản M4 gốc, giữ lại trước khi evaluate_full_ft_local thay bằng bản nhanh
sys.path.insert(0, str(rp.ASA / "modules/m4/src"))
from asa_m4.calibration import calibrator  # noqa: E402

original.update(predict=calibrator._predict, isotonic=calibrator._fit_isotonic)
import analyze_hanu_test_audit as au  # noqa: E402
import evaluate_full_ft_local as ev  # noqa: E402
import fullft_common as fc  # noqa: E402
import make_mock_outputs as mock  # noqa: E402
import verify_results as vr  # noqa: E402

B = 20


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("mock")
    mock.make(d / "mock.zip", scale=0.15)
    raw = d / "raw"
    with zipfile.ZipFile(d / "mock.zip") as z:
        z.extractall(raw)
    data = ev.load(raw)
    return {"dir": d, "raw": raw, "zip": d / "mock.zip", "data": data, "decided": ev.decide(data)}


def copy_report(out: Path) -> Path:
    """Báo cáo và hai file kiểm kê, chép vào `out` như `run_post_colab.py --out` làm."""
    for name in ("hanu_inventory.json", "splits.json"):
        shutil.copyfile(rp.RESULTS / name, out / name)
    return Path(shutil.copyfile(rp.REPORT, out / rp.REPORT.name))


@pytest.fixture
def filled(world, tmp_path):
    """Thư mục kết quả và bản sao báo cáo đã điền."""
    ev.run(world["raw"], tmp_path, B, world["data"], world["decided"])
    au.run(world["raw"], tmp_path, None, B, world["data"], world["decided"])
    report = copy_report(tmp_path)
    rp.fill_report(report, tmp_path)
    return tmp_path, report


def sample(n=400, ties=False):
    rng = np.random.default_rng(1)
    y = rng.random(n) < 0.3
    s = y + rng.normal(size=n)
    return np.sort(rng.integers(0, 25, n)), y, np.round(s, 1) if ties else s


def test_metrics_match_sklearn_and_tier2():
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    u, y, s = sample(ties=True)
    w = ev.tm.bootstrap_weights(["a"] * 10 + ["b"] * 15, 30, mode="stratified")
    verdict = np.where(s > 1, ev.ERR, np.where(s > 0.7, ev.UNC, ev.OK))
    p = 1 / (1 + np.exp(-s))
    roc, pr = ev.auc(u, y, s, w, chunk=7)
    m = ev.detection(u, y, verdict, w)
    assert roc[0] == pytest.approx(roc_auc_score(y, s)) and pr[0] == pytest.approx(average_precision_score(y, s))
    assert roc[5] == pytest.approx(roc_auc_score(y, s, sample_weight=w[5][u]))
    assert m["forced_f1"][0] == pytest.approx(f1_score(y, verdict == ev.ERR))
    done = verdict != ev.UNC
    assert m["selective_f1"][0] == pytest.approx(f1_score(y[done], verdict[done] == ev.ERR))
    # Cùng số với hàm Bước 1 trên mọi lượt bootstrap.
    rows = [{"sample_id": a, "label": "substitution" if b else "correct", "log_margin": -c, "p_error": q,
             "decision": {0: "correct", 1: "substitution", 2: "uncertain"}[d]}
            for a, b, c, q, d in zip(u, y, s, p, verdict)]  # fmt: skip
    ref = ev.tm.phone_metrics(rows, w, {i: i for i in range(25)})
    for k, v in {**m, "roc_auc": roc, "pr_auc": pr, "ece": ev.ece(u, y, p, w)}.items():
        np.testing.assert_allclose(v, ref[k], atol=1e-12, err_msg=k)


def test_edit_distance_matches_tier2():
    rng = np.random.default_rng(2)
    for _ in range(50):
        a, b = (list(rng.choice(list("ABCD"), rng.integers(1, 9))) for _ in range(2))
        assert ev.edit_distance(a, b) == sum(ev.tm.per_counts(a, b)[:3])


@pytest.mark.parametrize("op", ["OP1", "OP2"])
def test_fast_m4_equals_original(op, monkeypatch):
    _, y, s = sample(1200, ties=True)
    spk, phones = np.repeat(list("abcd"), 300), np.array(["T", "D", "AE"])[np.arange(1200) % 3]
    fast = ev.fit_op(op, spk, phones, -s, y, 42)[0]
    monkeypatch.setattr(calibrator, "_predict", original["predict"])
    monkeypatch.setattr(calibrator, "_fit_isotonic", original["isotonic"])
    slow = ev.fit_op(op, spk, phones, -s, y, 42)[0]
    a, b = fast.to_dict(), slow.to_dict()
    assert {k: a[k] for k in a if k != "created_at"} == {k: b[k] for k in b if k != "created_at"}
    verdict, p, _ = ev.apply(fast.global_model, fast.phone_models, fast.uncertain_band_width, phones, -s)
    for v, q, ph, x in zip(verdict, p, phones, -s):
        r = slow.verdict(ph, float(x))
        assert (r.verdict == ("correct", "error", "uncertain")[v]) and (r.p_error is None or r.p_error == pytest.approx(q))


def test_loso_never_fits_on_held_out_speaker(world):
    rows = [r for r in world["decided"][1] if r["fit_set"] == "eval_600"]
    held = [r for r in rows if r["held_out"]]
    assert len(held) == 4 * 4 * 3 * 2  # cấu hình, người nói, seed, OP
    for r in held:
        assert r["held_out"] not in r["fit_speakers"].split() and len(r["fit_speakers"].split()) == 3
    assert all(set(r["fit_speakers"].split()) == set(fc.VN) for r in rows if not r["held_out"])


def test_fallback_keeps_all_twelve_op2_cells(world, monkeypatch):
    def fail(*_, **__):
        raise ev.CalibrationError("ép lỗi")

    monkeypatch.setattr(ev.cal, "fit_calibration", fail)
    data = world["data"]
    decided, rows = ev.decide(data, ("eval_600",))
    s = ev.evaluate_set(data, "eval_600", decided, rows, B)
    for c in "ABCD":
        cell = s["cells"][c]["OP2"]
        assert cell["n_fits"] == len(cell["fallback"]) == 12 and "ece" not in cell["cluster"]
        assert cell["cluster"]["coverage"]["point"] == 1 and np.isfinite(cell["cluster"]["forced_f1"]["point"])


def test_paired_bootstrap(world, monkeypatch):
    data, (decided, rows) = world["data"], world["decided"]
    monkeypatch.setattr(ev, "PAIRS", (("C", "C"), ("C", "A")))
    s = ev.evaluate_set(data, "epadb_test", decided, rows, B)
    for op in ("OP1", "OP2"):
        for mode in ev.MODES:
            for v in s["paired"]["C-C"][op][mode].values():
                assert not np.isfinite(v["point"]) or (v["point"], *v["ci95"]) == (0, 0, 0)
            d, c, a = s["paired"]["C-A"][op][mode], s["cells"]["C"][op][mode], s["cells"]["A"][op][mode]
            for k in d.keys() - {"ece"}:
                assert d[k]["point"] == pytest.approx(c[k]["point"] - a[k]["point"])


def test_missing_config_and_seed(tmp_path):
    mock.make(tmp_path / "m.zip", configs="ACD", scale=0.05)
    out = tmp_path / "out"
    out.mkdir()
    rp.unpack(tmp_path / "m.zip", out, True)
    data = ev.load(out / "colab_raw")
    data["logits"] = {k: v for k, v in data["logits"].items() if k[:2] != ("D", 62)}
    decided = ev.decide(data)
    e = ev.run(out / "colab_raw", out, B, data, decided)
    au.run(out / "colab_raw", out, None, B, data, decided)
    assert list(e["sets"]["gmu"]["paired"]) == ["C-A", "C-D"]
    assert e["sets"]["gmu"]["paired"]["C-D"]["seeds"] == [42, 52] and e["sets"]["gmu"]["cells"]["D"]["missing_seeds"] == [62]
    report = copy_report(out)
    rp.fill_report(report, out)
    assert vr.full_ft(out, report)[1] == []


def test_report_fill_is_idempotent_and_verified(filled):
    out, report = filled
    first = report.read_bytes()
    rp.fill_report(report, out)
    assert report.read_bytes() == first
    n, bad = vr.full_ft(out, report)
    assert n > 500 and bad == []
    text = first.decode()
    assert "SYNTHETIC" in text and "[AWAITING_COLAB_RUN]" not in text.split("## 4.")[1]
    # Sửa một chữ số của một ô trong mỗi khối bảng: phải bị phát hiện.
    for block in ("inventory", "splits", "sets", "eval_600", "gmu", "calibration", "compute", "audit_flag", "teacher"):
        start = text.index(f"<!-- AUTO:{block} -->")
        row = text.index("\n", text.index("| ---", start)) + 1
        end = text.index("\n", row)
        line = text[row:end]
        cut = line.rindex("|", 0, -1)
        digit = next(i for i in range(cut, len(line)) if line[i].isdigit()) if any(
            ch.isdigit() for ch in line[cut:]) else next(i for i in range(len(line) - 1, 0, -1) if line[i].isdigit())
        changed = line[:digit] + str((int(line[digit]) + 1) % 10) + line[digit + 1 :]
        report.write_text(text[:row] + changed + text[end:], encoding="utf-8", newline="\n")
        assert vr.full_ft(out, report)[1], block


def test_awaiting_cells_must_stay_placeholders(tmp_path):
    report = copy_report(tmp_path)
    rp.fill_report(report, tmp_path)
    assert vr.full_ft(tmp_path, report)[1] == []
    text = report.read_text(encoding="utf-8")
    at = text.index("`[AWAITING_COLAB_RUN]`", text.index("AUTO:gmu"))
    report.write_text(text[:at] + "0.812" + text[at + len("`[AWAITING_COLAB_RUN]`") :], encoding="utf-8")
    assert len(vr.full_ft(tmp_path, report)[1]) == 1


def test_synthetic_is_refused(world, tmp_path):
    with pytest.raises(SystemExit, match="synthetic"):
        rp.unpack(world["zip"], tmp_path, False)
    with pytest.raises(SystemExit, match="repo"):
        rp.unpack(world["zip"], rp.RESULTS, True)


def grid(labels: list[str]) -> str:
    items = "".join(f'        intervals [{i + 1}]:\n            xmin = {i}\n            xmax = {i + 1}\n'
                    f'            text = "{t}"\n' for i, t in enumerate(labels))  # fmt: skip
    return f'File type = "ooTextFile"\nObject class = "TextGrid"\nitem []:\n    item [1]:\n        name = "phones"\n{items}'


@pytest.fixture
def package(world, tmp_path):
    """Gói gán nhãn giả: 4 bản thu gán đủ, 1 bản chưa gán; hai người gán độc lập 2 bản."""
    unit = world["data"]["units"]["hanu_test"]
    rec = np.array([u["recording"] for u in unit.utts])[unit.u]
    want = {}
    for d in ("textgrids", "annotated", "annotated_first", "annotated_second"):
        (tmp_path / d).mkdir()
    for n, name in enumerate(sorted(set(rec))[:5]):
        at = np.flatnonzero(rec == name)
        at = at[np.argsort(unit.index[at])]
        canon = unit.phone[at].tolist()
        said, labels = list(canon), []
        for k in range(0, len(canon), 4):
            other = "T" if canon[k] != "T" else "D"
            said[k] = (f"{canon[k]},{other},s", f"{canon[k]},sil,d", f"{canon[k]},{other}*,s")[k // 4 % 3]
            labels.append(("substitution", "deletion", "")[k // 4 % 3])
        said.insert(3, "sil,AH,a")
        (tmp_path / "textgrids" / f"{name}.TextGrid").write_text(grid(["", *canon]), encoding="utf-8")
        (tmp_path / "annotated" / f"{name}.TextGrid").write_text(grid(["", *(canon if n == 4 else said)]), encoding="utf-8")
        if n < 2:
            for i, d in enumerate(("annotated_first", "annotated_second")):
                (tmp_path / d / f"{name}.TextGrid").write_text(grid(["", *said[: len(said) - i], *canon[len(canon) - i :]]),
                                                               encoding="utf-8")  # fmt: skip
        want[name] = (at, labels)
    return tmp_path, want


def test_gold_labels(world, package, tmp_path):
    folder, want = package
    data, info, _ = au.apply_gold(world["data"], folder)
    unit = data["units"]["hanu_test"]
    names = list(want)
    assert info["files"] == names[:4] and info["identical_to_start"] == [names[4]]
    for name in names[:4]:
        at, labels = want[name]
        assert unit.label[at[::4]].tolist() == labels and (np.delete(unit.label[at], np.s_[::4]) == "correct").all()
    assert not unit.labelled[want[names[4]][0]].any()
    assert not world["data"]["units"]["hanu_test"].labelled.any()  # dữ liệu gốc không bị sửa
    first = unit.sids[unit.u[want[names[0]][0][0]]]
    assert data["refs"][first][3] == "AH" and "<unk>" in data["refs"][first]

    ev.run(world["raw"], tmp_path, B, world["data"], world["decided"])
    r = au.run(world["raw"], tmp_path, folder / "annotated", B, world["data"], world["decided"])
    g = r["gold"]
    assert g["metrics"]["n_errors"] == int(unit.err.sum()) and set(g["groups"]) <= set(au.GROUPS)
    assert 0.8 < g["iaa"]["agreement"]["detection"]["point"] <= 1
    report = copy_report(tmp_path)
    rp.fill_report(report, tmp_path)
    assert vr.full_ft(tmp_path, report)[1] == []


def test_gold_label_errors_are_reported(world, package):
    folder, want = package
    names = list(want)
    bad = folder / "annotated" / f"{names[0]}.TextGrid"
    bad.write_text(bad.read_text(encoding="utf-8").replace(",sil,d", ",sil,x", 1), encoding="utf-8")
    shift = folder / "annotated" / f"{names[1]}.TextGrid"
    lines = grid(["", *world["data"]["units"]["hanu_test"].phone[want[names[1]][0]][1:]])
    shift.write_text(lines, encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        au.apply_gold(world["data"], folder)
    assert names[0] in str(e.value) and names[1] in str(e.value)


def test_no_mock_number_in_repo():
    assert "SYNTHETIC" not in rp.REPORT.read_text(encoding="utf-8")
    path = rp.RESULTS / "evaluation.json"
    assert not path.is_file() or not json.loads(path.read_text(encoding="utf-8"))["synthetic"]
