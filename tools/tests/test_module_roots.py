"""ASA_M2_ROOT / ASA_M3_ROOT / ASA_M4_ROOT overrides for repository scripts and tools."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest

from tools import module_roots
from tools.module_roots import REPO_ROOT, make_importable, module_root, pythonpath_with


@pytest.fixture(autouse=True)
def _no_root_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in module_roots.ROOT_ENV_VARS.values():
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("name", ["m2", "m3", "m4"])
def test_default_is_the_monorepo_module(name: str) -> None:
    assert module_root(name) == REPO_ROOT / "modules" / name  # type: ignore[arg-type]


@pytest.mark.parametrize("name", ["m2", "m3", "m4"])
def test_environment_override_wins(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(module_roots.ROOT_ENV_VARS[name], str(tmp_path / "elsewhere"))  # type: ignore[index]
    assert module_root(name) == (tmp_path / "elsewhere").resolve()  # type: ignore[arg-type]


def test_blank_override_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASA_M2_ROOT", "   ")
    assert module_root("m2") == REPO_ROOT / "modules" / "m2"


def test_explicit_root_is_put_first_on_sys_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASA_M2_ROOT", str(tmp_path))
    monkeypatch.setattr(sys, "path", list(sys.path))
    make_importable("m2")
    make_importable("m2")
    assert sys.path[0] == str(tmp_path / "src")
    assert sys.path.count(str(tmp_path / "src")) == 1


def test_installed_package_is_used_without_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(module_roots.importlib.util, "find_spec", lambda name: object())
    before = list(sys.path)
    make_importable("m3")
    assert sys.path == before


def test_child_pythonpath_prepends_module_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ASA_M2_ROOT", str(tmp_path))
    env = pythonpath_with("m2", {"PYTHONPATH": "existing"})
    assert env["PYTHONPATH"] == os.pathsep.join([str(tmp_path / "src"), "existing"])


def test_demo_cli_honours_root_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASA_M2_ROOT", str(tmp_path / "m2"))
    monkeypatch.setenv("ASA_M4_ROOT", str(tmp_path / "m4"))
    from scripts import demo_cli
    from scripts.demo_pipeline import core

    try:
        importlib.reload(core)
        reloaded = importlib.reload(demo_cli)
        assert reloaded.M2_ROOT == (tmp_path / "m2").resolve()
        assert reloaded.M2_PHONE_TO_ID.is_relative_to((tmp_path / "m2").resolve())
        assert reloaded.M4_ROOT == (tmp_path / "m4").resolve()
        assert reloaded.M3_ROOT == REPO_ROOT / "modules" / "m3"
    finally:
        monkeypatch.delenv("ASA_M2_ROOT")
        monkeypatch.delenv("ASA_M4_ROOT")
        importlib.reload(core)
        importlib.reload(demo_cli)


def test_paper1_inventory_honours_m2_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.paper1_text import common

    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "phoneme_inventory.json").write_text(
        '{"phones": [{"arpabet": "ZZ"}]}', encoding="utf-8"
    )
    monkeypatch.setenv("ASA_M2_ROOT", str(tmp_path))
    common.load_phone_inventory.cache_clear()
    try:
        assert set(common.load_phone_inventory()) == {"ZZ"}
    finally:
        common.load_phone_inventory.cache_clear()
