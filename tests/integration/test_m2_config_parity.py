"""The M2 CLI, the M2 service and the demo pipeline must align with the same settings.

Each path runs its own production code down to the real ``asa-m2`` CLI. Only the aligner is fake,
so this says nothing about alignment quality or run time.
"""

from __future__ import annotations

import asyncio
import csv
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile
from synthetic_artifacts import ROOT, install_fake_mfa, m2_command, write_tone

sys.path.insert(0, str(ROOT))

from apps.services import m2_api  # noqa: E402
from apps.services.common import run_cli  # noqa: E402
from asa_m2.config import load_config  # noqa: E402
from scripts.demo_pipeline import stages  # noqa: E402

MODEL = "synthetic_model"
TEXT = "hello world"


@pytest.fixture
def m2(tmp_path, monkeypatch):
    """Fake ``mfa`` on PATH, a fake MFA worker, and the align commands that were run."""
    executable = install_fake_mfa(tmp_path / "bin")
    log = tmp_path / "mfa_argv.jsonl"
    monkeypatch.setenv("PATH", str(executable.parent), prepend=os.pathsep)
    monkeypatch.setenv("FAKE_MFA_ARGV_LOG", str(log))
    monkeypatch.delenv("ASA_M2_CONFIG", raising=False)
    requests: list[dict] = []

    class Worker(BaseHTTPRequestHandler):
        def _reply(self, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._reply({"ready": True, "mfa_version": "3.4.3", "acoustic_model": MODEL})

        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            output = Path(request["output_dir"])
            subprocess.run(
                [str(executable), "align", request["corpus_dir"], request["dictionary"], MODEL,
                 str(output)],
                check=True, capture_output=True,
                env={k: v for k, v in os.environ.items() if k != "FAKE_MFA_ARGV_LOG"},
            )  # fmt: skip
            textgrids = {path.stem: str(path) for path in output.rglob("*.TextGrid")}
            self._reply({"mfa_version": "3.4.3", "textgrids": textgrids, "failed": {}})

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Worker)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(m2_api, "MFA_WORKER_PORT", server.server_address[1])
    yield SimpleNamespace(log=log, requests=requests, audio=write_tone(tmp_path / "in.wav", 2))
    server.shutdown()


def _mfa_beams(m2) -> tuple[str | None, str | None]:
    argv = [json.loads(line)["argv"] for line in m2.log.read_text(encoding="utf-8").splitlines()]
    (align,) = [args for args in argv if args[0] == "align"]
    return tuple(
        align[align.index(flag) + 1] if flag in align else None
        for flag in ("--beam", "--retry_beam")
    )


def _config_files(command: list[str]) -> list[str]:
    return [command[i + 1] for i, arg in enumerate(command) if arg == "--config"]


def _settings(command: list[str]) -> dict:
    """Everything asa-m2 resolves for this command, except where the alignment runs."""
    data = load_config(_config_files(command) or None).model_dump()
    del data["alignment"]["mfa"]["worker_url"]
    return data


def run_cli_path(m2, tmp_path, *extra: str):
    """A user typing the two documented commands."""
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sample_id", "audio_path", "reference_text", "speaker_id"))
        writer.writerow(("S1", m2.audio, TEXT, "SPK"))
    corpus, aligned = tmp_path / "corpus", tmp_path / "aligned"
    align = ["align-mfa", "--corpus", str(corpus), "--output", str(aligned),
             "--acoustic-model", MODEL, *extra]  # fmt: skip
    for args in (["prepare-corpus", "--manifest", str(manifest), "--output", str(corpus)], align):
        result = subprocess.run(m2_command(args), cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    record = json.loads((aligned / "json/S1.json").read_text(encoding="utf-8"))
    return _mfa_beams(m2), [_settings(align)], record


def run_demo_path(m2, tmp_path):
    """The demo pipeline's own M2 stage."""
    settings: list[dict] = []

    def runner(command, **kwargs):
        settings.append(_settings(command))
        return subprocess.run(m2_command(command[1:]), **kwargs)

    inputs = SimpleNamespace(
        audio_path=m2.audio, script_text=TEXT, m2_command="asa-m2", mfa_acoustic_model=MODEL
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stages, "REPO_ROOT", tmp_path)
        workspace = stages._create_workspace(inputs, SimpleNamespace(runner=runner), keep=True)
    record = stages._run_m2(workspace, inputs).record
    return _mfa_beams(m2), settings, record


def run_service_path(m2, tmp_path, monkeypatch):
    """The M2 service's endpoint, with its worker replaced by the fake one."""
    settings: list[dict] = []

    def run(args, **kwargs):
        settings.append(_settings(args))
        return run_cli(m2_command(args[1:]), **kwargs)

    (tmp_path / "work").mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", tmp_path / "work")
    monkeypatch.setattr(m2_api, "MFA_MODEL", MODEL)
    monkeypatch.setattr(m2_api, "ensure_mfa_worker", lambda: None)
    monkeypatch.setattr(m2_api, "run_cli", run)
    upload = UploadFile(filename="in.wav", file=BytesIO(m2.audio.read_bytes()))
    response = asyncio.run(
        m2_api.align(request_id="5" * 32, transcript=TEXT, speaker_id="SPK", audio=upload)
    )
    assert not m2.log.exists() or '"align"' not in m2.log.read_text(encoding="utf-8")
    (request,) = m2.requests
    return (str(request["beam"]), str(request["retry_beam"])), settings, response["m2_record"]


def _run_all(m2, tmp_path, monkeypatch) -> dict[str, tuple]:
    results = {}
    for name in ("cli", "demo", "service"):
        m2.log.unlink(missing_ok=True)
        directory = tmp_path / name
        directory.mkdir()
        if name == "cli":
            results[name] = run_cli_path(m2, directory)
        elif name == "demo":
            results[name] = run_demo_path(m2, directory)
        else:
            results[name] = run_service_path(m2, directory, monkeypatch)
    return results


CUSTOM = "alignment:\n  mfa:\n    beam: 30\n    retry_beam: 90\n  qc:\n    gap_tolerance_s: 0.5\n"


@pytest.mark.parametrize(
    ("custom", "expected"), [(None, ("100", "400")), (CUSTOM, ("30", "90"))]
)
def test_all_paths_give_mfa_the_same_settings(m2, tmp_path, monkeypatch, custom, expected):
    if custom:
        (tmp_path / "custom.yaml").write_text(custom, encoding="utf-8")
        monkeypatch.setenv("ASA_M2_CONFIG", str(tmp_path / "custom.yaml"))
    results = _run_all(m2, tmp_path, monkeypatch)

    assert {name: beams for name, (beams, _, _) in results.items()} == {
        name: expected for name in ("cli", "demo", "service")
    }
    # Every asa-m2 command of every path, prepare-corpus included, resolves to the base file.
    for name, (_, settings, _) in results.items():
        assert settings and all(s == _settings([]) for s in settings), name
    phones = {
        name: [
            (p["aligned_label"], p["start_time"], p["end_time"])
            for p in record["phone_alignments"]
        ]
        for name, (_, _, record) in results.items()
    }
    assert phones["cli"] == phones["demo"] == phones["service"] != []


def test_config_option_replaces_the_environment_and_later_files_win(m2, tmp_path, monkeypatch):
    for name, beam in (("env", 30), ("first", 50), ("second", 60)):
        text = f"alignment:\n  mfa:\n    beam: {beam}\n"
        (tmp_path / f"{name}.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("ASA_M2_CONFIG", str(tmp_path / "env.yaml"))
    (tmp_path / "run").mkdir()
    files = [arg for n in ("first", "second") for arg in ("--config", str(tmp_path / f"{n}.yaml"))]
    beams, _, _ = run_cli_path(m2, tmp_path / "run", *files)
    assert beams == ("60", "400")


def test_profile_with_mfa_default_beams_passes_no_beam_option(m2, tmp_path):
    profile = ROOT / "modules/m2/configs/mfa_default_beam.yaml"
    beams, _, _ = run_cli_path(m2, tmp_path, "--config", str(profile))
    assert beams == (None, None)


def _operator_config(directory) -> str:
    """A configuration of several files; the relative paths hold wherever the directory is."""
    (directory / "profiles").mkdir(parents=True)
    (directory / "resources").mkdir()
    (directory / "base.yaml").write_text(
        "alignment:\n  mfa:\n    beam: 30\n    retry_beam: 90\n", encoding="utf-8"
    )
    packaged = ROOT / "modules/m2/src/asa_m2/resources/phoneme_inventory.json"
    (directory / "resources/phonemes.json").write_bytes(packaged.read_bytes())
    (directory / "profiles/clinic.yaml").write_text(
        "include: ../base.yaml\n"
        "phonemes:\n  inventory_path: ../resources/phonemes.json\n"
        # This one gives way to the service, whose worker is inside its own container.
        "alignment:\n  mfa:\n    worker_url: http://192.0.2.1:1\n",
        encoding="utf-8",
    )
    return "profiles/clinic.yaml"


def test_a_mounted_config_directory_keeps_its_includes_and_resources(m2, tmp_path, monkeypatch):
    name = _operator_config(tmp_path / "host")
    # Stands for the bind mount of docker-compose.m2-config.yml: same files, another place.
    mounted = tmp_path / "container/config/m2"
    mounted.parent.mkdir(parents=True)
    (tmp_path / "host").rename(mounted)
    monkeypatch.setenv("ASA_M2_CONFIG", str(mounted / name))
    (tmp_path / "run").mkdir()

    beams, settings, record = run_service_path(m2, tmp_path / "run", monkeypatch)
    assert beams == ("30", "90")
    assert all(
        Path(s["phonemes"]["inventory_path"]) == mounted / "resources/phonemes.json"
        for s in settings
    )
    assert record["phone_alignments"]


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (lambda d: (d / "profiles/clinic.yaml").unlink(), "clinic.yaml"),
        (lambda d: (d / "base.yaml").unlink(), "base.yaml"),
        (lambda d: (d / "resources/phonemes.json").unlink(), "phonemes.json"),
        (lambda d: (d / "base.yaml").write_text("alignmnt: {}\n"), "alignmnt"),
    ],
)
def test_a_broken_mounted_config_fails_the_first_request_and_says_why(
    m2, tmp_path, monkeypatch, damage, reason
):
    mounted = tmp_path / "config"
    name = _operator_config(mounted)
    damage(mounted)
    monkeypatch.setenv("ASA_M2_CONFIG", str(mounted / name))
    (tmp_path / "run").mkdir()
    # _settings() would load the file in this process; only asa-m2 itself must do that here.
    monkeypatch.setattr(sys.modules[__name__], "_settings", lambda command: {})
    with pytest.raises(HTTPException) as failure:
        run_service_path(m2, tmp_path / "run", monkeypatch)
    assert failure.value.status_code == 422 and reason in str(failure.value.detail)
    assert not m2.requests
