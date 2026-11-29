from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

from apps.services import common


def test_request_id_rejects_path_traversal() -> None:
    with pytest.raises(HTTPException) as error:
        common.checked_run_id("../../outside")
    assert error.value.status_code == 422


def test_work_path_rejects_files_outside_shared_volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(common, "WORK_ROOT", work.resolve())
    with pytest.raises(HTTPException) as error:
        common.work_path(outside)
    assert error.value.status_code == 422
