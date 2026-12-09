from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import check_mfa_env  # noqa: E402


def fake_mfa(monkeypatch, *, version="3.4.3", installed=None, executable=True):
    installed = set({("acoustic", "english_us_arpa")} if installed is None else installed)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        check_mfa_env.shutil,
        "which",
        lambda name: "fake-mfa" if executable and name == "mfa" else None,
    )

    def run(command, **kwargs):
        calls.append(command)
        if command[1:] == ["version"]:
            return subprocess.CompletedProcess(
                command, 0, f"Montreal Forced Aligner v{version}\n", ""
            )
        if command[1:3] == ["model", "inspect"]:
            model_type, name = command[3:5]
            if (model_type, name) in installed:
                return subprocess.CompletedProcess(command, 0, f"{name}\n", "")
            return subprocess.CompletedProcess(command, 1, "", f"{name} is not installed")
        if command[1:3] == ["model", "download"]:
            model_type, name = command[3:5]
            installed.add((model_type, name))
            return subprocess.CompletedProcess(command, 0, "downloaded\n", "")
        raise AssertionError(f"unexpected fake MFA command: {command}")

    monkeypatch.setattr(check_mfa_env.subprocess, "run", run)
    return calls


def prepare_root(monkeypatch, tmp_path: Path) -> Path:
    root = tmp_path / "mfa-root"
    monkeypatch.setenv("MFA_ROOT_DIR", str(root))
    monkeypatch.delenv("ASA_MFA_ACOUSTIC_MODEL", raising=False)
    return root


def test_correct_version_and_installed_model_pass_without_download(monkeypatch, tmp_path, capsys):
    root = prepare_root(monkeypatch, tmp_path)
    calls = fake_mfa(monkeypatch)

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert root.is_dir()
    assert list(root.iterdir()) == []
    assert "OK           | MFA version" in output
    assert "OK           | Acoustic model" in output
    assert "M2 tạo từ điển" in output
    assert "ASA_MFA_ACOUSTIC_MODEL=english_us_arpa" in output
    assert not any(command[1:3] == ["model", "download"] for command in calls)


def test_wrong_version_fails_with_expected_version(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    fake_mfa(monkeypatch, version="3.4.2")

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "LỖI" in output
    assert "đang có 3.4.2, cần đúng 3.4.3" in output


def test_prerelease_is_not_accepted_as_the_exact_version(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    fake_mfa(monkeypatch, version="3.4.3rc1")

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "đang có 3.4.3rc1, cần đúng 3.4.3" in output


def test_missing_mfa_fails_and_prints_install_fix(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    calls = fake_mfa(monkeypatch, executable=False)

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "THIẾU" in output
    assert "không tìm thấy `mfa`" in output
    assert "ASA_MFA_ACOUSTIC_MODEL=english_us_arpa" in output
    assert calls == []


def test_missing_model_fails_and_recommends_download(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    fake_mfa(monkeypatch, installed=set())

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "english_us_arpa" in output
    assert "mfa model download acoustic english_us_arpa" in output
    assert "THIẾU" in output


def test_custom_missing_dictionary_is_checked_as_an_mfa_model(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    fake_mfa(monkeypatch, installed={("acoustic", "english_us_arpa")})

    exit_code = check_mfa_env.main(["--dictionary", "english_us_arpa"])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "mfa model download dictionary english_us_arpa" in output


def test_missing_root_dir_fails(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("MFA_ROOT_DIR", raising=False)
    fake_mfa(monkeypatch)

    exit_code = check_mfa_env.main([])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "MFA_ROOT_DIR" in output
    assert "chưa đặt" in output


def test_download_flag_downloads_missing_model_only_after_network_check(
    monkeypatch, tmp_path, capsys
):
    prepare_root(monkeypatch, tmp_path)
    calls = fake_mfa(monkeypatch, installed=set())
    monkeypatch.setattr(check_mfa_env, "_network_available", lambda: True)

    exit_code = check_mfa_env.main(["--download"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "đã tải và xác nhận: english_us_arpa" in output
    assert any(command[1:3] == ["model", "download"] for command in calls)


def test_download_flag_does_not_call_mfa_download_without_network(monkeypatch, tmp_path, capsys):
    prepare_root(monkeypatch, tmp_path)
    calls = fake_mfa(monkeypatch, installed=set())
    monkeypatch.setattr(check_mfa_env, "_network_available", lambda: False)

    exit_code = check_mfa_env.main(["--download"])

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "không kết nối được GitHub" in output
    assert not any(command[1:3] == ["model", "download"] for command in calls)


def test_docker_uses_the_root_mfa_environment_file_as_the_source_of_truth():
    repo = Path(__file__).resolve().parents[2]
    environment = (repo / "environment-mfa.yml").read_text(encoding="utf-8")
    dockerfile = (repo / "docker" / "m2.Dockerfile").read_text(encoding="utf-8")

    assert "name: asa-mfa" in environment
    assert "conda-forge" in environment
    assert "python=3.12" in environment
    assert "montreal-forced-aligner=3.4.3" in environment
    assert "conda env create -f /tmp/environment-mfa.yml" in dockerfile
    assert "montreal-forced-aligner=3.4.3" not in dockerfile


def test_check_status_labels_and_blocking():
    from scripts.checks import CheckStatus

    assert [status.value for status in CheckStatus] == ["OK", "THIẾU", "LỖI"]
    assert not CheckStatus.OK.blocks_run
    assert CheckStatus.MISSING.blocks_run and CheckStatus.ERROR.blocks_run
    assert f"{CheckStatus.ERROR:<5}|" == "LỖI  |"
