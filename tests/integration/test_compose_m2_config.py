"""The optional overlay that gives the M2 container an operator's own settings.

Only ``docker compose config`` runs here; ``test_m2_config_parity.py`` loads such a directory with
M2's own loader.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_compose_exposure import (
    COMPOSE,
    GPU_OVERLAY,
    ROOT,
    _compose,
    _published,
    _services,
    pytestmark,  # noqa: F401 -- the same rule for a missing Compose CLI
)

OVERLAY = ROOT / "docker-compose.m2-config.yml"
TARGET = "/config/m2"


def _config_mounts(service: dict[str, Any]) -> list[dict[str, Any]]:
    return [volume for volume in service["volumes"] if volume["target"] == TARGET]


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "m2 config"  # the space is part of the test
    directory.mkdir()
    return directory


def test_default_stack_has_no_config_mount_or_variable(tmp_path: Path) -> None:
    m2 = _services(tmp_path, ASA_M2_CONFIG="D:/host/config.yaml")["m2-api"]
    assert "ASA_M2_CONFIG" not in m2["environment"]
    assert not _config_mounts(m2)


def test_overlay_mounts_the_whole_directory_read_only(tmp_path: Path, config_dir: Path) -> None:
    plain = _services(tmp_path)
    services = _services(
        tmp_path, COMPOSE, OVERLAY, ASA_M2_CONFIG_HOST_DIR=config_dir.as_posix()
    )
    m2 = services["m2-api"]
    (mount,) = _config_mounts(m2)
    assert mount["type"] == "bind" and mount["read_only"] is True
    assert Path(mount["source"]) == config_dir
    # Docker must refuse a missing directory instead of creating an empty one.
    assert not mount.get("bind", {}).get("create_host_path")
    assert m2["environment"]["ASA_M2_CONFIG"] == f"{TARGET}/config.yaml"

    # Nothing else changes, in this service or any other.
    m2["volumes"].remove(mount)
    del m2["environment"]["ASA_M2_CONFIG"]
    assert services == plain


def test_the_container_never_gets_a_host_path(tmp_path: Path, config_dir: Path) -> None:
    services = _services(
        tmp_path,
        COMPOSE,
        OVERLAY,
        ASA_M2_CONFIG_HOST_DIR=config_dir.as_posix(),
        ASA_M2_CONFIG_FILE="profiles/clinic.yaml",
        ASA_M2_CONFIG="D:/host/config.yaml",  # as for a local asa-m2; not for the container
    )
    m2 = services["m2-api"]
    assert m2["environment"]["ASA_M2_CONFIG"] == f"{TARGET}/profiles/clinic.yaml"
    assert config_dir.as_posix() not in json.dumps(m2["environment"])


@pytest.mark.parametrize("variables", [{}, {"ASA_M2_CONFIG_HOST_DIR": ""}])
def test_overlay_without_a_directory_fails_and_names_the_variable(
    tmp_path: Path, variables: dict[str, str]
) -> None:
    result = _compose(tmp_path, COMPOSE, OVERLAY, **variables)
    assert result.returncode != 0 and "ASA_M2_CONFIG_HOST_DIR" in result.stderr


@pytest.mark.parametrize("gpu_first", [True, False])
def test_overlay_combines_with_the_gpu_overlay(
    tmp_path: Path, config_dir: Path, gpu_first: bool
) -> None:
    overlays = [GPU_OVERLAY, OVERLAY] if gpu_first else [OVERLAY, GPU_OVERLAY]
    services = _services(
        tmp_path,
        COMPOSE,
        *overlays,
        ASA_M2_CONFIG_HOST_DIR=config_dir.as_posix(),
        ASA_TORCH_INDEX_URL="https://example.invalid/whl",
    )
    assert len(_config_mounts(services["m2-api"])) == 1
    assert services["m3-api"]["deploy"]["resources"]["reservations"]["devices"]
    assert _published(services) == [("demo", "127.0.0.1", "7860", 7860)]


def test_env_template_names_the_variables_without_a_value(tmp_path: Path) -> None:
    template = ROOT / ".env.example"
    lines = template.read_text(encoding="utf-8").splitlines()
    assert "ASA_M2_CONFIG_HOST_DIR=" in lines and "ASA_M2_CONFIG_FILE=" in lines
    assert not [line for line in lines if line.startswith("ASA_M2_CONFIG=")]
    # Copied unchanged: the default stack is as before, the overlay still asks for a directory.
    assert not _config_mounts(_services(tmp_path, env_file=template)["m2-api"])
    assert _compose(tmp_path, COMPOSE, OVERLAY, env_file=template).returncode != 0


def test_compose_passes_the_retention_of_leftover_workspaces(tmp_path: Path) -> None:
    name = "ASA_WORKSPACE_RETENTION_HOURS"
    assert _services(tmp_path)["m2-api"]["environment"][name] == ""
    assert _services(tmp_path, **{name: "48"})["m2-api"]["environment"][name] == "48"
