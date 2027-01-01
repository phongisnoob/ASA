"""M2 says a workspace is gone only when it is, and never deletes one it is still writing.

Everything happens in pytest's temporary directories; asa-m2 is replaced.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.datastructures import UploadFile

from apps.services import common, m2_api, m3_api, m4_api

ID, OTHER = "a" * 32, "b" * 32


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    monkeypatch.setattr(m2_api, "WORK_ROOT", root)
    monkeypatch.setattr(m2_api, "MFA_MODEL", "synthetic")
    monkeypatch.setattr(m2_api, "ensure_mfa_worker", lambda: None)
    return root


def _workspace(root: Path, name: str = ID) -> Path:
    (root / name / "input").mkdir(parents=True)
    (root / name / "input" / "upload.wav").write_bytes(b"recording")
    (root / name / "notes.json").write_text("{}", encoding="utf-8")
    return root / name


def _delete(name: str = ID) -> tuple[int, dict]:
    response = TestClient(m2_api.app).delete(f"/v1/work/{name}")
    return response.status_code, response.json()


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch) -> None:
    """``upload.wav`` cannot be deleted, as when another process has it open on Windows."""
    unlink = os.unlink

    def refuse(path, *args, **kwargs):
        if str(path).endswith("upload.wav"):
            raise PermissionError(13, "synthetic: in use", str(path))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", refuse)


def _upload(seconds: float = 1.0) -> UploadFile:
    data = BytesIO()
    sf.write(data, np.zeros(round(16000 * seconds), dtype=np.int16), 16000, format="WAV")
    data.seek(0)
    return UploadFile(filename="in.wav", file=data)


def _align(audio: UploadFile | None = None):
    return m2_api.align(
        request_id=ID, transcript="hello", speaker_id="SPK", audio=audio or _upload()
    )


# ---- what DELETE answers -------------------------------------------------------------------


def test_a_removed_workspace_is_reported_as_removed(work: Path) -> None:
    _workspace(work)
    other = _workspace(work, OTHER)
    assert _delete() == (200, {"request_id": ID, "cleaned": True, "status": "removed"})
    assert not (work / ID).exists() and (other / "input/upload.wav").is_file()


def test_a_workspace_that_is_not_there_is_reported_as_absent(work: Path) -> None:
    _workspace(work)
    _delete()
    assert _delete() == (200, {"request_id": ID, "cleaned": True, "status": "absent"})


def test_a_workspace_that_stays_is_never_called_cleaned(work: Path, locked, caplog) -> None:
    run_dir = _workspace(work)
    with caplog.at_level(logging.WARNING):
        status, body = _delete()
    assert status == 500
    assert body == {"request_id": ID, "cleaned": False, "status": "failed"}
    left = work / (m2_api.SWEPT + ID)
    assert (left / "input/upload.wav").is_file() and not run_dir.exists()
    assert not (left / "notes.json").exists()  # the rest is removed all the same
    assert ID in caplog.text and "upload.wav" in caplog.text and "PermissionError" in caplog.text
    assert str(work) not in caplog.text and str(work) not in json.dumps(body)


def test_a_failed_deletion_can_be_repeated(work: Path, monkeypatch) -> None:
    _workspace(work)
    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", lambda *a, **k: (_ for _ in ()).throw(PermissionError("x")))
        assert _delete()[1]["cleaned"] is False
    assert _delete()[1] == {"request_id": ID, "cleaned": True, "status": "removed"}


@pytest.mark.parametrize("name", ["abc", "A" * 32, "..", "%2e%2e", "a" * 31 + "."])
def test_other_names_are_refused(work: Path, name: str) -> None:
    (work.parent / "keep.txt").write_text("keep", encoding="utf-8")
    assert _delete(name)[0] in (404, 405, 422)
    assert (work.parent / "keep.txt").is_file() and work.is_dir()


def test_a_link_in_place_of_a_workspace_is_not_followed(work: Path) -> None:
    other = _workspace(work, OTHER)
    if os.name == "nt":  # a junction needs no special right
        import _winapi

        _winapi.CreateJunction(str(other), str(work / ID))
    else:
        (work / ID).symlink_to(other, target_is_directory=True)
    assert _delete()[1]["cleaned"] is False
    assert (other / "input/upload.wav").is_file()


# ---- a workspace in use --------------------------------------------------------------------


@pytest.mark.parametrize("succeeds", [True, False])
def test_deletion_waits_for_the_alignment_that_owns_the_workspace(
    work: Path, monkeypatch, succeeds: bool
) -> None:
    started, go_on = threading.Event(), threading.Event()
    seen = {}

    def slow(args, **kwargs):
        started.set()
        assert go_on.wait(10)
        seen["upload kept"] = (work / ID / "input/upload.wav").is_file()
        raise HTTPException(status_code=422, detail="synthetic failure")

    async def finish(run_dir, samples, speaker_id):
        try:
            await m2_api.anyio.to_thread.run_sync(slow, [])
        except HTTPException:
            if not succeeds:
                raise
        return [{"audio_duration_seconds": 1.0, "m2_record": {}, "m2_corpus_manifest_path": "x"}]

    monkeypatch.setattr(m2_api, "_align_samples", finish)

    async def scenario():
        task = asyncio.create_task(_align())
        while not started.is_set():
            await asyncio.sleep(0.01)
        answer = await asyncio.to_thread(_delete)
        go_on.set()
        return answer, (await asyncio.gather(task, return_exceptions=True))[0]

    answer, result = asyncio.run(scenario())
    assert answer == (202, {"request_id": ID, "cleaned": False, "status": "scheduled"})
    assert seen == {"upload kept": True}
    assert isinstance(result, dict) is succeeds
    assert not (work / ID).exists()  # removed as soon as the alignment ended
    assert _delete()[1]["status"] == "absent"


def test_a_cancelled_request_keeps_its_workspace_until_asa_m2_has_stopped(
    work: Path, monkeypatch
) -> None:
    """The thread that runs asa-m2 cannot be cancelled and would write the files again."""
    started, go_on = threading.Event(), threading.Event()

    def cli(args, **kwargs):
        started.set()
        assert go_on.wait(10)
        late = work / ID / "m2_corpus" / "copy.wav"
        late.parent.mkdir(parents=True)
        late.write_bytes(b"recording")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m2_api, "run_cli", cli)

    async def scenario():
        task = asyncio.create_task(_align())
        while not started.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()  # a second cancellation must not cut the wait short
        await asyncio.sleep(0.05)
        answer = await asyncio.to_thread(_delete)
        go_on.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        return answer

    assert asyncio.run(scenario())[1]["status"] == "scheduled"
    assert not (work / ID).exists()


def test_a_finished_alignment_keeps_its_workspace_until_it_is_deleted(work: Path) -> None:
    with m2_api.claim_workspace(work / ID) as run_dir:
        (run_dir / "result.json").write_text("{}", encoding="utf-8")
    assert (work / ID / "result.json").is_file()  # M3 and M4 still have to read it
    assert _delete()[1]["status"] == "removed"


def test_old_workspaces_are_left_alone(work: Path) -> None:
    """Without ASA_WORKSPACE_RETENTION_HOURS nothing is deleted, whatever its age."""
    old = _workspace(work, OTHER)
    os.utime(old, (0, 0))
    _workspace(work)
    with TestClient(m2_api.app) as client:  # runs the service's start-up and shutdown
        assert client.delete(f"/v1/work/{ID}").json()["cleaned"] is True
    assert (old / "input/upload.wav").is_file()


# ---- errors --------------------------------------------------------------------------------


def test_a_cleanup_failure_does_not_hide_the_first_error(work: Path, locked, caplog) -> None:
    broken = UploadFile(filename="in.wav", file=BytesIO(b"not a wav"))
    with pytest.raises(HTTPException) as failure, caplog.at_level(logging.WARNING):
        asyncio.run(_align(broken))
    assert failure.value.status_code == 415
    assert (work / (m2_api.SWEPT + ID) / "input/upload.wav").is_file()
    assert ID in caplog.text and "PermissionError" in caplog.text
    # It no longer counts as in use, so the client can ask again.
    assert _delete()[1]["status"] == "failed"


def test_a_cleanup_failure_before_a_retry_reports_the_worker_error(
    work: Path, monkeypatch, locked, caplog
) -> None:
    """asa-m2 refuses an output directory that is still there; that would hide the real cause."""
    commands = []

    def run(args, **kwargs):
        commands.append(args[1])
        if args[1] == "align-mfa":
            output = Path(args[args.index("--output") + 1])
            output.mkdir()
            (output / "upload.wav").write_bytes(b"locked")
            raise HTTPException(
                status_code=422, detail="asa-m2 failed: MFA worker http://x is not reachable"
            )
        return subprocess.CompletedProcess(args, 0, '{"ok": true}', "")

    monkeypatch.setattr(m2_api, "run_cli", run)
    monkeypatch.setattr(m2_api, "restart_mfa_worker", lambda: commands.append("restart"))
    with pytest.raises(HTTPException, match="is not reachable"), caplog.at_level(logging.WARNING):
        asyncio.run(_align())
    assert commands.count("align-mfa") == 1
    # Before the retry and at the end of the request, both times with the request's name.
    assert caplog.text.count(f"{ID}/m2_alignment/upload.wav") == 2


# ---- leases --------------------------------------------------------------------------------

HOUR = 3600


def _lease_age(run_dir: Path, hours: float) -> None:
    lease = run_dir / common.LEASE_NAME
    lease.touch()
    then = time.time() - hours * HOUR
    os.utime(lease, (then, then))


def _hours_old(run_dir: Path) -> float:
    return (time.time() - (run_dir / common.LEASE_NAME).stat().st_mtime) / HOUR


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


@pytest.fixture
def services(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """M3 and M4 on the same work directory; what they write is set by each test."""
    monkeypatch.setattr(common, "WORK_ROOT", work)
    monkeypatch.setattr(common, "LEASE_SECONDS", 0.01)
    monkeypatch.setattr(m3_api, "readiness", lambda: [])
    return work


def _call(service: str, root: Path, monkeypatch, during, inputs: str = ID) -> dict:
    """One request to M3 or M4 whose module runs ``during(output_dir)``, as its writers do."""
    source = str(root / inputs / "input/upload.wav")
    if service == "m3":

        class Predictor:
            def predict_many(self, samples, speaker_id, output_dir, manifest):
                during(output_dir)

        monkeypatch.setattr(m3_api, "get_predictor", lambda: Predictor())
        monkeypatch.setattr(m3_api, "_prediction", lambda *args: {"ok": True})
        return m3_api.predict_batch(
            m3_api.PredictBatchRequest(
                request_id=ID,
                m2_corpus_manifest_path=source,
                samples=[m3_api.BatchSample(sample_id="s", canonical_audio_path=source)],
            )
        )

    def analysis(m2_json, m3_json, m3_scores, output, calibration):
        during(output.parent)
        return {"sample_id": "s", "kind": "asa_m4_mdd_result"}

    monkeypatch.setattr(m4_api, "_run_analysis", analysis)
    item = {
        "sample_id": "s",
        "m2_json_path": source,
        "m3_json_path": source,
        "m3_scores_path": source,
    }
    if service == "m4":
        return m4_api.analyze(m4_api.AnalyzeRequest(request_id=ID, **item))
    return m4_api.analyze_batch(
        m4_api.AnalyzeBatchRequest(request_id=ID, items=[m4_api.AnalyzeBatchItem(**item)])
    )


SERVICES = pytest.mark.parametrize("service", ["m3", "m4", "m4 batch"])


def test_an_alignment_renews_its_lease_while_it_runs(work: Path, monkeypatch) -> None:
    monkeypatch.setattr(common, "LEASE_SECONDS", 0.01)
    with m2_api.claim_workspace(work / ID) as run_dir:
        _lease_age(run_dir, 5)
        _wait_for(lambda: _hours_old(run_dir) < 1)
    _lease_age(run_dir, 5)
    time.sleep(0.05)
    assert _hours_old(run_dir) > 4  # nobody renews it after the request


@SERVICES
def test_m3_and_m4_renew_the_lease_while_they_run(services: Path, monkeypatch, service) -> None:
    run_dir = _workspace(services)

    def during(output_dir: Path) -> None:
        assert output_dir.is_dir()
        _lease_age(run_dir, 5)
        _wait_for(lambda: _hours_old(run_dir) < 1)

    _call(service, services, monkeypatch, during)
    _lease_age(run_dir, 5)
    time.sleep(0.05)
    assert _hours_old(run_dir) > 4


@SERVICES
def test_m3_and_m4_refuse_a_workspace_that_is_gone(services: Path, monkeypatch, service) -> None:
    _workspace(services, OTHER)
    with pytest.raises(HTTPException, match="workspace does not exist") as refused:
        _call(service, services, monkeypatch, lambda _: pytest.fail("ran"), inputs=OTHER)
    assert refused.value.status_code == 404
    assert not (services / ID).exists()


@SERVICES
@pytest.mark.parametrize("fails", [True, False])
def test_a_late_writer_does_not_bring_a_deleted_workspace_back(
    services: Path, monkeypatch, service, fails: bool, caplog
) -> None:
    _workspace(services)

    def during(output_dir: Path) -> None:
        assert _delete()[1]["status"] == "removed"
        output_dir.mkdir(parents=True)  # as asa_m3's and asa_m4's exporters do
        (output_dir / "s.json").write_text("{}", encoding="utf-8")
        time.sleep(0.05)  # several renewals, which must not create a lease
        if fails:
            raise HTTPException(status_code=422, detail="synthetic")

    with pytest.raises(HTTPException) as refused:
        _call(service, services, monkeypatch, during)
    assert refused.value.status_code == 410
    assert not (services / ID).exists()
    assert f"{ID} was deleted" in caplog.text
    assert ("synthetic" in caplog.text) is fails  # the module's own error is not lost


# ---- the sweep of leftovers ----------------------------------------------------------------


@pytest.fixture
def sweeping(work: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(m2_api, "RETENTION_HOURS", 3.0)
    return work


def test_by_default_leftovers_are_reported_once_and_kept(work: Path, caplog) -> None:
    assert m2_api.RETENTION_HOURS is None
    old = _workspace(work)
    _lease_age(old, 2.5)
    (work / (m2_api.SWEPT + OTHER)).mkdir()
    with caplog.at_level(logging.WARNING):
        seen = m2_api.sweep_workspaces({})
        assert ID in caplog.text and "ASA_WORKSPACE_RETENTION_HOURS" in caplog.text
        caplog.clear()
        m2_api.sweep_workspaces(seen)
    assert caplog.text == ""
    assert (old / "input/upload.wav").is_file() and (work / (m2_api.SWEPT + OTHER)).is_dir()


def test_a_leftover_is_deleted_when_two_passes_find_the_same_expired_lease(
    sweeping: Path, caplog
) -> None:
    _lease_age(_workspace(sweeping), 3.1)
    recent = _workspace(sweeping, OTHER)
    _lease_age(recent, 2.9)
    seen = m2_api.sweep_workspaces({})
    assert (sweeping / ID).is_dir()
    with caplog.at_level(logging.WARNING):
        m2_api.sweep_workspaces(seen)
    assert [path.name for path in sweeping.iterdir()] == [OTHER]
    assert ID in caplog.text and str(sweeping) not in caplog.text


def test_a_request_that_was_suspended_keeps_its_workspace(sweeping: Path) -> None:
    """After the computer slept, a lease can look expired until its service renews it."""
    run_dir = _workspace(sweeping)
    _lease_age(run_dir, 9)
    seen = m2_api.sweep_workspaces({})
    _lease_age(run_dir, 8)  # renewed since; another expired time is not the same one
    seen = m2_api.sweep_workspaces(seen)
    assert run_dir.is_dir()
    _lease_age(run_dir, 0)
    assert m2_api.sweep_workspaces(seen) == {} and run_dir.is_dir()


def test_an_alignment_of_this_service_is_never_swept(sweeping: Path) -> None:
    with m2_api.claim_workspace(sweeping / ID) as run_dir:
        _lease_age(run_dir, 9)
        m2_api.sweep_workspaces(m2_api.sweep_workspaces({}))
        assert run_dir.is_dir()


def test_a_workspace_taken_while_it_is_swept_is_given_back(sweeping: Path, monkeypatch) -> None:
    run_dir = _workspace(sweeping)
    _lease_age(run_dir, 9)
    seen = m2_api.sweep_workspaces({})
    rename = Path.rename

    def taken_first(self, target):
        if self == run_dir:
            os.utime(run_dir / common.LEASE_NAME)
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", taken_first)
    m2_api.sweep_workspaces(seen)
    assert (run_dir / "input/upload.wav").is_file()
    assert [path.name for path in sweeping.iterdir()] == [ID]


def test_only_workspaces_with_a_lease_are_swept(sweeping: Path, caplog) -> None:
    no_lease = _workspace(sweeping)
    os.utime(no_lease, (0, 0))
    for name in ("notes", "D" * 32, m2_api.SWEPT + "x"):
        _lease_age(_workspace(sweeping, name), 9)
    (sweeping / ("c" * 32)).write_text("a file", encoding="utf-8")
    outside = _workspace(sweeping.parent, "outside")
    _lease_age(outside, 9)
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(sweeping / OTHER))
    else:
        (sweeping / OTHER).symlink_to(outside, target_is_directory=True)
    before = sorted(path.name for path in sweeping.iterdir())
    with caplog.at_level(logging.WARNING):
        m2_api.sweep_workspaces(m2_api.sweep_workspaces({}))
    assert sorted(path.name for path in sweeping.iterdir()) == before
    assert (outside / "input/upload.wav").is_file()
    assert caplog.text.count(ID) == 1  # reported, once


def test_an_interrupted_sweep_is_finished_later(sweeping: Path) -> None:
    _workspace(sweeping, m2_api.SWEPT + ID)
    m2_api.sweep_workspaces({})
    assert list(sweeping.iterdir()) == []


def test_what_a_sweep_cannot_delete_is_not_called_a_workspace_without_a_lease(
    sweeping: Path, locked, caplog
) -> None:
    _workspace(sweeping, m2_api.SWEPT + ID)
    with caplog.at_level(logging.WARNING):
        m2_api.sweep_workspaces({})
    assert "could not delete" in caplog.text and "without a lease" not in caplog.text


def test_delete_also_covers_what_a_sweep_left(sweeping: Path) -> None:
    _workspace(sweeping, m2_api.SWEPT + ID)
    assert _delete()[1]["status"] == "removed"
    assert list(sweeping.iterdir()) == []


def test_a_failed_sweep_is_reported_and_repeated(sweeping: Path, monkeypatch, caplog) -> None:
    _lease_age(_workspace(sweeping), 9)
    _lease_age(_workspace(sweeping, OTHER), 9)
    seen = m2_api.sweep_workspaces({})
    with monkeypatch.context() as patch, caplog.at_level(logging.WARNING):

        def refuse(self, target):
            raise PermissionError(13, "synthetic", str(self))

        patch.setattr(Path, "rename", refuse)
        seen = m2_api.sweep_workspaces(seen)
    assert ID in caplog.text and OTHER in caplog.text  # one failure does not stop the pass
    assert str(sweeping) not in caplog.text
    m2_api.sweep_workspaces(seen)
    assert list(sweeping.iterdir()) == []


class Killed(BaseException):
    """The process ends here."""


@pytest.mark.parametrize("by", ["DELETE", "a failed alignment"])
def test_a_deletion_cut_short_by_a_kill_is_finished_by_the_sweep(
    sweeping: Path, monkeypatch, by: str
) -> None:
    def rmtree(path, **kwargs):  # on Linux the files of a directory go before its subdirectories
        (Path(path) / common.LEASE_NAME).unlink()
        raise Killed

    with monkeypatch.context() as patch, pytest.raises(Killed):
        patch.setattr(common.shutil, "rmtree", rmtree)
        if by == "DELETE":
            _lease_age(_workspace(sweeping), 0)
            m2_api.cleanup(ID)
        else:
            with m2_api.claim_workspace(sweeping / ID) as run_dir:
                (run_dir / "upload.wav").write_bytes(b"recording")
                raise ValueError
    assert list(sweeping.rglob("upload.wav"))
    m2_api.sweep_workspaces({})
    assert list(sweeping.iterdir()) == []


def test_what_cannot_be_moved_is_deleted_in_place(work: Path, monkeypatch) -> None:
    _workspace(work)

    def refuse(self, target):
        raise PermissionError(13, "synthetic", str(self))

    monkeypatch.setattr(Path, "rename", refuse)
    assert _delete()[1]["status"] == "removed"
    assert list(work.iterdir()) == []


def test_the_service_is_not_blocked_while_the_sweep_deletes(sweeping: Path, monkeypatch) -> None:
    """An alignment request takes the same lock on the event loop."""
    _lease_age(_workspace(sweeping), 9)
    _workspace(sweeping, m2_api.SWEPT + OTHER)
    rmtree, free = common.shutil.rmtree, []

    def watched(path, **kwargs):
        free.append(not m2_api._workspaces_lock.locked())
        rmtree(path, **kwargs)

    seen = m2_api.sweep_workspaces({})
    _workspace(sweeping, m2_api.SWEPT + OTHER)
    monkeypatch.setattr(common.shutil, "rmtree", watched)
    m2_api.sweep_workspaces(seen)
    assert free == [True, True]
    assert list(sweeping.iterdir()) == []


def test_the_service_sweeps_while_it_runs(sweeping: Path, monkeypatch) -> None:
    monkeypatch.setattr(m2_api, "SWEEP_SECONDS", 0.01)
    _lease_age(_workspace(sweeping), 9)
    with TestClient(m2_api.app):
        _wait_for(lambda: not (sweeping / ID).exists())


@pytest.mark.parametrize(("value", "hours"), [("", None), ("  ", None), ("2", 2.0), ("48", 48.0)])
def test_retention_setting(value: str, hours: float | None) -> None:
    assert m2_api.retention_hours(value) == hours


@pytest.mark.parametrize("value", ["0", "1.9", "-5", "nan", "inf", "two"])
def test_an_unusable_retention_is_refused(value: str) -> None:
    with pytest.raises(ValueError, match="ASA_WORKSPACE_RETENTION_HOURS"):
        m2_api.retention_hours(value)
