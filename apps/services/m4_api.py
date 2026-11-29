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


class AnalyzeRequest(BaseModel):
    request_id: str
    sample_id: str
    m2_json_path: str
    m3_json_path: str
    m3_scores_path: str


@app.get("/health")
def health() -> dict:
    return {"service": "m4", "process": "ok", "ready": bool(shutil.which("asa-m4") and PHONE_TO_ID.is_file()), "missing": [] if shutil.which("asa-m4") and PHONE_TO_ID.is_file() else ["asa-m4 CLI or M2 phone inventory"]}


@app.post("/v1/analyze")
def analyze(request: AnalyzeRequest) -> dict:
    request_id = checked_run_id(request.request_id)
    m2_json = work_path(request.m2_json_path)
    m3_json = work_path(request.m3_json_path)
    m3_scores = work_path(request.m3_scores_path)
    output = WORK_ROOT / request_id / "m4" / f"{request.sample_id}.m4.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    run_cli(
        ["asa-m4", "analyze", "--phone-to-id", str(PHONE_TO_ID), "--m2-json", str(m2_json),
         "--m3-json", str(m3_json), "--m3-scores", str(m3_scores), "--output", str(output), "--quiet"],
        timeout=300,
        cwd=M4_ROOT,
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    if result.get("sample_id") != request.sample_id or result.get("kind") != "asa_m4_mdd_result":
        raise HTTPException(status_code=422, detail="M4 output identity or schema kind did not match the requested sample")
    return {"request_id": request_id, "sample_id": request.sample_id, "m4_json_path": str(output), "result": result}
