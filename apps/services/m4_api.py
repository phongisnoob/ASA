from __future__ import annotations

import importlib.util
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .common import checked_identifier, checked_run_id, use_workspace, work_path

app = FastAPI(title="ASA M4 service", docs_url=None, redoc_url=None)
M4_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m4"
PHONE_TO_ID = (
    Path(__file__).resolve().parents[2] / "modules/m2/src/asa_m2/resources/phone_to_id.json"
)
# L1 key used for any speaker whose L1 has no artifact of its own in ASA_M4_CALIBRATION_MAP.
OTHER_L1 = "non_vn_other"


def _calibration_path() -> Path | None:
    configured = os.environ.get("ASA_M4_CALIBRATION_PATH", "").strip()
    return Path(configured) if configured else None


def _calibration_map() -> dict[str, Path]:
    """``ASA_M4_CALIBRATION_MAP``: optional JSON object of L1 key -> calibration artifact path.

    Raises ``ValueError`` when the variable is set but is not such an object.
    """
    configured = os.environ.get("ASA_M4_CALIBRATION_MAP", "").strip()
    if not configured:
        return {}
    data = json.loads(configured)
    if not isinstance(data, dict) or not all(
        isinstance(key, str) and key.strip() and isinstance(value, str) and value.strip()
        for key, value in data.items()
    ):
        raise ValueError("expected a JSON object of L1 key -> artifact path")
    return {key.strip().lower(): Path(value.strip()) for key, value in data.items()}


def _m4_available() -> bool:
    return importlib.util.find_spec("asa_m4") is not None


@lru_cache(maxsize=4)
def _runtime(phone_to_id: str, config_path: str | None) -> tuple[Any, Any]:
    """M4 config and phone inventory, loaded once (``asa-m4 analyze`` loads them per call)."""
    from asa_m4.config import load_config
    from asa_m4.pipeline import resolve_inventory

    cfg = load_config(config_path)
    return cfg, resolve_inventory(cfg, phone_to_id)


def _current_runtime() -> tuple[Any, Any]:
    # ASA_M4_CONFIG: optional M4 YAML (asa-m4 --config), e.g. to enable insertion_scoring.
    return _runtime(str(PHONE_TO_ID), os.environ.get("ASA_M4_CONFIG", "").strip() or None)


def _m4_error(exc: Exception) -> str:
    # The message ``asa-m4`` prints for an expected failure.
    return f"ERROR [{type(exc).__name__}]: {exc}"


def _read_calibration(path: Path) -> tuple[dict[str, Any], Any]:
    """Load and validate one artifact in process: its inspection summary and the artifact."""
    from asa_m4.pipeline import load_calibration

    _, inventory = _current_runtime()
    art = load_calibration(path, inventory)
    inspection = {
        "calibration_version": art.calibration_version,
        "method": art.method,
        "feature": art.feature,
        "objective": art.objective,
        "scoped": art.scope.is_scoped,
        "scope": art.scope.to_dict(),
    }
    return json.loads(json.dumps(inspection)), art


_CACHE_LOCK = threading.Lock()
_INSPECTION_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_ARTIFACT_CACHE: dict[tuple[str, int, int], Any] = {}


def _inspect_calibration(path: Path) -> dict[str, Any]:
    """Validate an artifact once per file version and keep it in memory.

    File existence alone is not enough: an unreadable, wrong-inventory or wrong-kind file
    must make the service not ready instead of being passed to every request.
    """
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _CACHE_LOCK:
        cached = _INSPECTION_CACHE.get(key)
        if cached is not None:
            return cached
        artifact = None
        try:
            inspection, artifact = _read_calibration(path)
            result: dict[str, Any] = {"status": "loaded", **inspection}
        except Exception as exc:  # noqa: BLE001 - any failure makes the artifact unusable
            result = {"status": "invalid", "error": _m4_error(exc)}
        for stale in [k for k in _INSPECTION_CACHE if k[0] == key[0]]:  # older versions
            _INSPECTION_CACHE.pop(stale, None)
            _ARTIFACT_CACHE.pop(stale, None)
        _INSPECTION_CACHE[key] = result
        if artifact is not None:
            _ARTIFACT_CACHE[key] = artifact
        return result


def _artifact_status(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    return {"path": str(path), **_inspect_calibration(path)}


def calibration_status() -> dict[str, Any]:
    """Describe the default calibration without claiming more than was checked.

    ``loaded`` means the artifact parsed and matches the phone inventory. Whether it applies
    to a given M3 output is checked on every request from the M3 ``model_provenance``; a
    mismatch is refused, never applied.
    """
    path = _calibration_path()
    if path is None:
        return {"status": "not_configured"}
    return _artifact_status(path)


def calibration_map_status() -> dict[str, Any] | None:
    """Status of every ``ASA_M4_CALIBRATION_MAP`` artifact, or ``None`` when it is not set."""
    if not os.environ.get("ASA_M4_CALIBRATION_MAP", "").strip():
        return None
    try:
        mapping = _calibration_map()
    except ValueError as exc:
        return {"status": "invalid", "error": str(exc)}
    artifacts = {l1: _artifact_status(path) for l1, path in mapping.items()}
    return {"status": "configured", "artifacts": artifacts}


def select_calibration(speaker_l1: str | None) -> Path | None:
    """Artifact for a speaker's L1: its own map entry, else ``non_vn_other`` for a non-Vietnamese
    L1, else ``ASA_M4_CALIBRATION_PATH`` (also used when no L1 is given)."""
    if speaker_l1:
        try:
            mapping = _calibration_map()
        except ValueError as exc:
            raise HTTPException(
                status_code=503, detail=f"ASA_M4_CALIBRATION_MAP is invalid: {exc}"
            ) from exc
        l1 = speaker_l1.strip().lower()
        if l1 in mapping:
            return mapping[l1]
        if l1 != "vn" and OTHER_L1 in mapping:
            return mapping[OTHER_L1]
    return _calibration_path()


ARTIFACT_LOAD_ATTEMPTS = 3


def _loaded_artifact(path: Path) -> Any:
    for _ in range(ARTIFACT_LOAD_ATTEMPTS):
        if not path.is_file():
            raise HTTPException(status_code=503, detail=f"calibration artifact is missing: {path}")
        inspection = _inspect_calibration(path)
        if inspection["status"] != "loaded":
            raise HTTPException(
                status_code=422,
                detail=f"asa-m4 failed: {inspection.get('error', 'invalid artifact')}",
            )
        stat = path.stat()
        with _CACHE_LOCK:
            artifact = _ARTIFACT_CACHE.get((str(path), stat.st_mtime_ns, stat.st_size))
        if artifact is not None:
            return artifact
        # the file changed between the two reads; validate the new version
    raise HTTPException(
        status_code=503,
        detail=(
            f"calibration artifact kept changing while it was read ({ARTIFACT_LOAD_ATTEMPTS} "
            f"attempts): {path}; retry once it is fully written"
        ),
    )


def _run_analysis(
    m2_json: Path, m3_json: Path, m3_scores: Path, output: Path, calibration: Any
) -> dict[str, Any]:
    """What ``asa-m4 analyze`` does, in process: analyse, check the schema, write the JSON."""
    from asa_m4.exceptions import M4Error
    from asa_m4.pipeline import analyze_sample
    from asa_m4.reporting.json_exporter import write_json
    from asa_m4.schemas.m4_output import validate_output

    cfg, inventory = _current_runtime()
    try:
        result = analyze_sample(
            m2_json, m3_json, m3_scores, cfg, inventory=inventory, calibration=calibration
        )
        problems = validate_output(result)
        if problems:
            raise M4Error(
                "Internal error: output failed schema validation: " + "; ".join(problems[:5])
            )
        write_json(result, output, cfg.output.indent)
    except (M4Error, OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"asa-m4 failed: {_m4_error(exc)}") from exc
    return json.loads(output.read_text(encoding="utf-8"))


class AnalyzeRequest(BaseModel):
    request_id: str
    sample_id: str
    m2_json_path: str
    m3_json_path: str
    m3_scores_path: str
    # Optional speaker L1 (e.g. "vn"): picks the ASA_M4_CALIBRATION_MAP artifact.
    speaker_l1: str | None = None


class AnalyzeBatchItem(BaseModel):
    sample_id: str
    m2_json_path: str
    m3_json_path: str
    m3_scores_path: str
    speaker_l1: str | None = None


class AnalyzeBatchRequest(BaseModel):
    """Several samples of one request (e.g. the sentences of one recording) in one call."""

    request_id: str
    speaker_l1: str | None = None
    items: list[AnalyzeBatchItem]


@app.get("/health")
def health() -> dict:
    missing = []
    if not _m4_available():
        missing.append("asa_m4 Python package")
    if not PHONE_TO_ID.is_file():
        missing.append("M2 phone inventory")

    calibration = calibration_status()
    if calibration["status"] == "missing":
        missing.append(f"ASA_M4_CALIBRATION_PATH file is missing: {calibration['path']}")
    elif calibration["status"] == "invalid":
        missing.append(
            f"ASA_M4_CALIBRATION_PATH is not a valid calibration artifact: {calibration['error']}"
        )
    calibration_map = calibration_map_status()
    if calibration_map is not None:
        if calibration_map["status"] == "invalid":
            missing.append(f"ASA_M4_CALIBRATION_MAP is invalid: {calibration_map['error']}")
        for l1, status in calibration_map.get("artifacts", {}).items():
            if status["status"] != "loaded":
                missing.append(
                    f"ASA_M4_CALIBRATION_MAP[{l1}] is {status['status']}: "
                    f"{status.get('error', status.get('path'))}"
                )

    response: dict[str, Any] = {
        "service": "m4",
        "process": "ok",
        "ready": not missing,
        "missing": missing,
        "calibration": calibration,
    }
    if calibration["status"] != "not_configured":
        response["calibration_configured"] = calibration["status"] == "loaded"
    if calibration_map is not None:
        response["calibration_map"] = calibration_map
    return response


def _checked_item(run_dir: Path, item: AnalyzeBatchItem) -> tuple[Path, Path, Path, Path]:
    checked_identifier(item.sample_id, "sample_id")
    if item.speaker_l1:
        checked_identifier(item.speaker_l1, "speaker_l1")
    m2_json = work_path(item.m2_json_path)
    m3_json = work_path(item.m3_json_path)
    m3_scores = work_path(item.m3_scores_path)
    output = run_dir / "m4" / f"{item.sample_id}.m4.json"
    return m2_json, m3_json, m3_scores, output


def _analyze_checked(
    request_id: str, item: AnalyzeBatchItem, paths: tuple[Path, Path, Path, Path]
) -> dict:
    m2_json, m3_json, m3_scores, output = paths
    output.parent.mkdir(exist_ok=True)
    calibration_path = select_calibration(item.speaker_l1)
    calibration = _loaded_artifact(calibration_path) if calibration_path is not None else None
    result = _run_analysis(m2_json, m3_json, m3_scores, output, calibration)
    if result.get("sample_id") != item.sample_id or result.get("kind") != "asa_m4_mdd_result":
        raise HTTPException(
            status_code=422,
            detail="M4 output identity or schema kind did not match the requested sample",
        )
    return {
        "request_id": request_id,
        "sample_id": item.sample_id,
        "m4_json_path": str(output),
        "result": result,
    }


@app.post("/v1/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    request_id = checked_run_id(request.request_id)
    item = AnalyzeBatchItem(**request.model_dump(exclude={"request_id"}))
    with use_workspace(request_id) as run_dir:
        return _analyze_checked(request_id, item, _checked_item(run_dir, item))


@app.post("/v1/analyze_batch")
def analyze_batch(request: AnalyzeBatchRequest) -> dict:
    """``/v1/analyze`` for every item, in order; every item is checked before any is run."""
    request_id = checked_run_id(request.request_id)
    if not request.items:
        raise HTTPException(status_code=422, detail="items must not be empty")
    items = [
        item
        if item.speaker_l1 or not request.speaker_l1
        else item.model_copy(update={"speaker_l1": request.speaker_l1})
        for item in request.items
    ]
    with use_workspace(request_id) as run_dir:
        checked = [_checked_item(run_dir, item) for item in items]
        return {
            "request_id": request_id,
            "results": [
                _analyze_checked(request_id, item, paths)
                for item, paths in zip(items, checked, strict=True)
            ],
        }
