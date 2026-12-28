"""Run manifests of the autonomous upgrade: what must change a fingerprint, and what is final."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.xai_v2_autonomous import provenance as pv

GIT = {"commit": "a" * 40, "dirty": False, "dirty_sha256": None}


def content(tmp: Path, **change) -> dict:
    """A small manifest made from real files, as a runner makes it."""
    f = {n: tmp / n for n in ("checkpoint.pt", "threshold.json", "encoder.bin", "a.wav", "a.json")}
    for p in f.values():
        if not p.exists():
            p.write_bytes(p.name.encode())
    code = tmp / "code/entry.py"
    if not code.exists():
        code.parent.mkdir()
        code.write_text("import helper\n")
        (tmp / "code/helper.py").write_text("X = 1\n")
    donor = np.arange(4, dtype=np.float32)
    base = {
        "code": pv.code_closure([code], tmp, [tmp / "code"]),
        "config": {"near": 0.1}, "seeds": [1], "device": "cpu", "precision": "float32",
        "packages": {"numpy": "2"}, "encoder": pv.files({"encoder": f["encoder.bin"]}),
        "detectors": pv.files({"head": f["checkpoint.pt"]}),
        "thresholds": pv.files({"op1": f["threshold.json"]}),
        "audio": pv.files({"a": f["a.wav"]}), "alignments": pv.files({"a": f["a.json"]}),
        "labels": {"a": ["correct"]}, "donors": {"s": hashlib.sha256(donor).hexdigest()},
        "samples": ["a/0"], "split": {"a": "fresh"}, "protocol": pv.PROTOCOL,
    }  # fmt: skip
    return base | change


def test_every_kind_of_input_changes_the_fingerprint(tmp_path):
    first = pv.digest(content(tmp_path))
    assert pv.digest(content(tmp_path)) == first
    seen = {first}
    for name in ("checkpoint.pt", "threshold.json", "encoder.bin", "a.wav", "a.json"):
        old = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(old + b"!")
        seen.add(pv.digest(content(tmp_path)))
        (tmp_path / name).write_bytes(old)
    helper = tmp_path / "code/helper.py"  # imported, not named by the runner
    helper.write_text("X = 2\n")
    seen.add(pv.digest(content(tmp_path)))
    helper.write_text("X = 1\n")
    changes = {"labels": {"a": ["deletion"]}, "config": {"near": 0.2}, "split": {"a": "dev"},
               "seeds": [2], "device": "cuda", "samples": ["a/1"], "protocol": "other",
               "donors": {"s": hashlib.sha256(np.ones(4, np.float32)).hexdigest()}}  # fmt: skip
    for k, v in changes.items():
        seen.add(pv.digest(content(tmp_path, **{k: v})))
    assert len(seen) == 1 + 5 + 1 + len(changes)
    assert pv.digest(content(tmp_path)) == first


def test_line_ends_and_key_order_do_not_count(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_bytes(b"x = 1\ny = 2\n")
    b.write_bytes(b"x = 1\r\ny = 2\r\n")
    assert pv.text_hash(a) == pv.text_hash(b)
    assert pv.digest({"a": 1, "b": Path("x/y")}) == pv.digest({"b": "x/y", "a": 1})


def test_machine_paths_and_nan_are_refused(tmp_path):
    with pytest.raises(ValueError, match="Absolute path"):
        pv.canonical({"p": tmp_path.resolve()})
    with pytest.raises(ValueError):
        pv.canonical({"x": float("nan")})


def test_code_closure_follows_imports_inside_functions_and_relative_ones(tmp_path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "a.py").write_text("def f():\n    from pkg import b\n    return b\n")
    (pkg / "b.py").write_text("from .c import z\nimport json\n")
    (pkg / "c.py").write_text("z = 1\n")
    got = pv.code_closure([pkg / "a.py"], tmp_path, [tmp_path])
    assert set(got) == {"pkg/__init__.py", "pkg/a.py", "pkg/b.py", "pkg/c.py"}


def test_a_missing_input_is_named_and_stops_the_run(tmp_path):
    c = content(tmp_path, audio=pv.files({"a": tmp_path / "gone.wav"}))
    assert pv.missing(c) == ["audio: a"]
    with pytest.raises(SystemExit, match="missing"):
        pv.Run("t", c, tmp_path / "runs", GIT).new()
    assert not (tmp_path / "runs").exists()
    c.pop("donors")
    with pytest.raises(ValueError, match="donors"):
        pv.Run("t", c, tmp_path / "runs", GIT)


def test_life_of_a_run(tmp_path):
    runs = tmp_path / "runs"

    def make(**change):
        return pv.Run("t", content(tmp_path, **change), runs, GIT)

    with pytest.raises(SystemExit, match="no run"):
        make().resume()
    r = make().new()
    r.add("a", {"x": 1})
    with pytest.raises(ValueError):
        r.add("a", {"x": 2})
    with pytest.raises(FileExistsError):
        make().new()
    with r.records.open("a") as f:
        f.write('{"key": "b", "x"')  # crash in the middle of a line
    again = make().resume()
    assert set(again.data) == {"a"}
    with pytest.raises(SystemExit, match="without a record"):
        again.seal(["a", "b"], {}, {})
    again.seal(["a", "b"], {"b": "no frame"}, {})
    assert len(json.loads((r.folder / "manifest.json").read_text())["sessions"]) == 2
    with pytest.raises(SystemExit, match="finished"):
        make().resume()
    with pytest.raises(RuntimeError):
        again.add("c", {})
    assert pv.open_run(r.id, runs).data["a"]["x"] == 1
    with r.records.open("a") as f:
        f.write('{"key": "c"}\n')
    with pytest.raises(SystemExit, match="changed after"):
        pv.open_run(r.id, runs)
    assert make(config={"near": 0.2}).id != r.id


def test_dry_run_and_validation_write_nothing(tmp_path, capsys):
    a = argparse.ArgumentParser()
    pv.add_arguments(a)
    r = pv.Run("t", content(tmp_path), tmp_path / "runs", GIT)
    for mode in ("--dry-run", "--validate-inputs"):
        assert pv.start(r, a.parse_args([mode]), 3) is None
    assert "3 records planned" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()
    bad = pv.Run("t", content(tmp_path, audio={"a": "MISSING"}), tmp_path / "runs", GIT)
    with pytest.raises(SystemExit):
        pv.start(bad, a.parse_args(["--validate-inputs"]), 3)


def test_a_result_is_never_replaced_by_another_one(tmp_path):
    p = tmp_path / "r/x.json"
    pv.write_once(p, {"a": 1})
    pv.write_once(p, {"a": 1})
    with pytest.raises(SystemExit, match="other content"):
        pv.write_once(p, {"a": 2})
