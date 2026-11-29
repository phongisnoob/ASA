"""Shared pytest helpers.  All sample data used by tests is SYNTHETIC (fixtures/synthetic.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from asa_m4.adapters.m2_adapter import load_m2
from asa_m4.adapters.m3_adapter import load_m3
from asa_m4.config import M4Config, load_config
from asa_m4.pipeline import analyze_loaded
from asa_m4.schemas.calibration import CalibrationArtifact
from fixtures.synthetic import INV, SyntheticSample


@pytest.fixture
def cfg() -> M4Config:
    return load_config(None)


@pytest.fixture
def inv():
    return INV


def make_artifact(
    threshold: float = 0.0,
    band: float = 0.0,
    *,
    feature: str = "log_margin",
    model: dict[str, Any] | None = None,
    phone_models: dict[str, dict[str, Any]] | None = None,
    speakers: list[str] | None = None,
) -> CalibrationArtifact:
    """A hand-made SYNTHETIC calibration artifact for unit tests (not a fitted result)."""
    return CalibrationArtifact(
        calibration_version="cal-synthetic-test",
        created_at="2000-01-01T00:00:00+00:00",
        method="global_threshold"
        if (model or {}).get("type", "threshold") == "threshold"
        else "platt",
        feature=feature,
        objective="f1",
        uncertain_band_width=band,
        inventory={**INV.describe()},
        development_data={"speaker_ids": speakers or ["DEV_SPK_1", "DEV_SPK_2"], "n_speakers": 2},
        global_model=model or {"type": "threshold", "threshold": threshold},
        phone_models=phone_models or {},
        metrics={},
        settings={},
        notes=["SYNTHETIC artifact for tests"],
    )


def run(
    smp: SyntheticSample,
    tmp_path: Path,
    cfg: M4Config,
    calibration=None,
    scores_type: str = "probabilities",
) -> dict[str, Any]:
    m2p, m3j, m3z = smp.write(tmp_path, scores_type=scores_type)
    return analyze_loaded(load_m2(m2p), load_m3(m3j, m3z, cfg, INV), cfg, INV, calibration)


def written(smp: SyntheticSample, tmp_path: Path, scores_type: str = "probabilities"):
    return smp.write(tmp_path, scores_type=scores_type)


def edit_json(path: Path, **changes: Any) -> None:
    d = json.loads(path.read_text(encoding="utf-8"))
    for k, v in changes.items():
        if v is _DELETE:
            d.pop(k, None)
        else:
            d[k] = v
    path.write_text(json.dumps(d), encoding="utf-8")


_DELETE = object()
DELETE = _DELETE


def edit_npz(path: Path, **arrays: np.ndarray) -> None:
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    for k, v in arrays.items():
        if v is _DELETE:
            data.pop(k, None)
        else:
            data[k] = v
    np.savez(path, **data)


def by_index(res: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {p["phone_index"]: p for p in res["phone_results"] if p["phone_index"] is not None}


def subdir(tmp_path: Path, name: str) -> Path:
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    return d
