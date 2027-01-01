"""Which host ports the Compose stack publishes, read from ``docker compose config``.

Only the rendered configuration is checked: no Docker Engine, image or container is needed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "docker-compose.yml"
GPU_OVERLAY = ROOT / "docker-compose.gpu.yml"


def _compose_available() -> bool:
    docker = shutil.which("docker")
    if docker is None:
        return False
    probe = subprocess.run([docker, "compose", "version"], capture_output=True, timeout=60)
    return probe.returncode == 0


# CI must run these tests: a missing Compose CLI is a failure there, not a skip.
pytestmark = pytest.mark.skipif(
    not os.environ.get("CI") and not _compose_available(),
    reason="Docker CLI with the Compose plugin is not installed",
)


def _compose(
    tmp_path: Path, *files: Path, env_file: Path | None = None, **variables: str
) -> subprocess.CompletedProcess[str]:
    """Render ``files`` with ``variables`` only: the developer's shell and .env are ignored."""
    if env_file is None:
        env_file = tmp_path / "empty.env"
        env_file.write_text("", encoding="utf-8")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("GRADIO_", "ASA_", "COMPOSE_"))
    }
    command = ["docker", "compose", "--env-file", str(env_file)]
    for file in files or (COMPOSE,):
        command += ["-f", str(file)]
    return subprocess.run(
        [*command, "config", "--format", "json"],
        cwd=ROOT,
        env={**env, **variables},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


def _services(tmp_path: Path, *files: Path, **kwargs: Any) -> dict[str, Any]:
    result = _compose(tmp_path, *files, **kwargs)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["services"]


def _published(services: dict[str, Any]) -> list[tuple[str, str | None, str, int]]:
    return [
        (name, port.get("host_ip"), port["published"], port["target"])
        for name, service in services.items()
        for port in service.get("ports", [])
    ]


def test_only_the_demo_is_published_and_on_loopback_by_default(tmp_path: Path) -> None:
    services = _services(tmp_path)
    assert set(services) == {"m2-api", "m3-api", "m4-api", "demo"}
    assert _published(services) == [("demo", "127.0.0.1", "7860", 7860)]
    assert not [name for name, service in services.items() if service.get("network_mode")]


def test_custom_port_keeps_the_loopback_binding(tmp_path: Path) -> None:
    services = _services(tmp_path, GRADIO_PORT="9000")
    assert _published(services) == [("demo", "127.0.0.1", "9000", 7860)]


def test_empty_variables_keep_the_loopback_default(tmp_path: Path) -> None:
    services = _services(tmp_path, GRADIO_BIND_IP="", GRADIO_PORT="")
    assert _published(services) == [("demo", "127.0.0.1", "7860", 7860)]


@pytest.mark.parametrize("bind_ip", ["192.0.2.10", "0.0.0.0", "::1"])
def test_explicit_bind_ip_is_used(tmp_path: Path, bind_ip: str) -> None:
    services = _services(tmp_path, GRADIO_BIND_IP=bind_ip)
    assert _published(services) == [("demo", bind_ip, "7860", 7860)]


@pytest.mark.parametrize(
    "variables",
    [
        {"GRADIO_BIND_IP": " "},
        {"GRADIO_BIND_IP": "*"},
        {"GRADIO_BIND_IP": "localhost"},
        {"GRADIO_BIND_IP": "0.0.0.0:9000"},
        {"GRADIO_PORT": "0.0.0.0:9000"},  # a port value cannot replace the bind address
        {"GRADIO_BIND_IP": ":", "GRADIO_PORT": ":9000"},  # must not combine into "::"
        {"GRADIO_BIND_IP": "[", "GRADIO_PORT": ":]:9000"},
    ],
)
def test_malformed_values_fail_instead_of_exposing_the_demo(
    tmp_path: Path, variables: dict[str, str]
) -> None:
    result = _compose(tmp_path, **variables)
    assert result.returncode != 0 and "invalid ip" in result.stderr.lower()


def test_container_listener_matches_the_published_target(tmp_path: Path) -> None:
    # The host address limits exposure. Inside the container Gradio must accept connections
    # from the Docker bridge, so it listens on all of the container's own interfaces.
    for variables in ({}, {"GRADIO_SERVER_NAME": "127.0.0.1", "GRADIO_SERVER_PORT": "1"}):
        demo = _services(tmp_path, **variables)["demo"]
        assert demo["environment"]["GRADIO_SERVER_NAME"] == "0.0.0.0"
        assert int(demo["environment"]["GRADIO_SERVER_PORT"]) == demo["ports"][0]["target"]


def test_gpu_overlay_does_not_change_published_ports(tmp_path: Path) -> None:
    services = _services(
        tmp_path, COMPOSE, GPU_OVERLAY, ASA_TORCH_INDEX_URL="https://example.invalid/whl"
    )
    assert _published(services) == [("demo", "127.0.0.1", "7860", 7860)]


def test_env_template_documents_and_keeps_the_loopback_default(tmp_path: Path) -> None:
    template = ROOT / ".env.example"
    lines = template.read_text(encoding="utf-8").splitlines()
    assert "GRADIO_BIND_IP=127.0.0.1" in lines and "GRADIO_PORT=7860" in lines
    services = _services(tmp_path, env_file=template)
    assert _published(services) == [("demo", "127.0.0.1", "7860", 7860)]
