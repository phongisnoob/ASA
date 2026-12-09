from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .common import WORK_ROOT, checked_run_id, run_cli, work_path

app = FastAPI(title="ASA M4 service", docs_url=None, redoc_url=None)
M4_ROOT = Path(__file__).resolve().parents[2] / "modules" / "m4"
PHONE_TO_ID = Path(__file__).resolve().parents[2] / "modules/m2/src/asa_m2/resources/phone_to_id.json"


def _calibration_path() -> Path | None:
    configured = os.environ.get("ASA_M4_CALIBRATION_PATH", "").strip()
    return Path(configured) if configured else None


class AnalyzeRequest(BaseModel):
    request_id: str
    sample_id: str
    m2_json_path: str
    m3_json_path: str
    m3_scores_path: str


@app.get("/health")
def health() -> dict:
    cli_available = bool(shutil.which("asa-m4"))
    phone_inventory_available = PHONE_TO_ID.is_file()
    missing = []
    if not cli_available:
        missing.append("asa-m4 CLI")
    if not phone_inventory_available:
        missing.append("M2 phone inventory")

    calibration_path = _calibration_path()
    calibration_available = calibration_path is None or calibration_path.is_file()
    if calibration_path is not None and not calibration_available:
        missing.append(f"ASA_M4_CALIBRATION_PATH file is missing: {calibration_path}")

    response = {
        "service": "m4",
        "process": "ok",
        "ready": not missing,
        "missing": missing,
    }
    if calibration_path is not None:
        response["calibration_configured"] = calibration_available
    return response


@app.post("/v1/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    request_id = checked_run_id(request.request_id)
    m2_json = work_path(request.m2_json_path)
    m3_json = work_path(request.m3_json_path)
    m3_scores = work_path(request.m3_scores_path)
    output = WORK_ROOT / request_id / "m4" / f"{request.sample_id}.m4.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    args = [
        "asa-m4", "analyze", "--phone-to-id", str(PHONE_TO_ID), "--m2-json", str(m2_json),
        "--m3-json", str(m3_json), "--m3-scores", str(m3_scores), "--output", str(output), "--quiet",
    ]
    calibration_path = _calibration_path()
    if calibration_path is not None:
        args.extend(["--calibration", str(calibration_path)])
    run_cli(
        args,
        timeout=300,
        cwd=M4_ROOT,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    if result.get("sample_id") != request.sample_id or result.get("kind") != "asa_m4_mdd_result":
        raise HTTPException(status_code=422, detail="M4 output identity or schema kind did not match the requested sample")
    return {"request_id": request_id, "sample_id": request.sample_id, "m4_json_path": str(output), "result": result}
