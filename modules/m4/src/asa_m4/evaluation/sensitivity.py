"""Boundary-sensitivity analysis: how much do scores/decisions move when M2 boundaries move?"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

from ..config import M4Config
from ..inventory import PhoneInventory
from ..pipeline import analyze_loaded
from ..schemas.calibration import CalibrationArtifact
from ..schemas.m2_input import M2Record
from ..schemas.m3_input import M3Evidence


def perturbation_grid(deltas: tuple[float, ...]) -> list[tuple[str, float, float]]:
    grid: list[tuple[str, float, float]] = []
    for d in deltas:
        grid += [
            (f"shift_earlier_{d:g}s", -d, -d),
            (f"shift_later_{d:g}s", +d, +d),
            (f"shrink_{d:g}s", +d, -d),
            (f"expand_{d:g}s", -d, +d),
        ]
    return grid


def boundary_sensitivity(
    m2: M2Record,
    m3: M3Evidence,
    cfg: M4Config,
    inventory: PhoneInventory,
    calibration: CalibrationArtifact | None = None,
) -> dict[str, Any]:
    base_cfg = dataclasses.replace(
        cfg,
        frame_mapping=dataclasses.replace(
            cfg.frame_mapping, boundary_start_offset_seconds=0.0, boundary_end_offset_seconds=0.0
        ),
    )
    base = analyze_loaded(m2, m3, base_cfg, inventory, calibration)
    base_pr = {p["phone_index"]: p for p in base["phone_results"] if p["phone_index"] is not None}
    out: dict[str, Any] = {
        "kind": "asa_m4_boundary_sensitivity",
        "sample_id": base["sample_id"],
        "note": (
            "Exploration deltas are not claims about true alignment error. "
            "M4 is NOT boundary-independent."
        ),
        "baseline_analysis_status": base["analysis_status"],
        "perturbations": {},
    }
    for name, d_start, d_end in perturbation_grid(cfg.sensitivity.shift_seconds):
        pcfg = dataclasses.replace(
            cfg,
            frame_mapping=dataclasses.replace(
                cfg.frame_mapping,
                boundary_start_offset_seconds=d_start,
                boundary_end_offset_seconds=d_end,
            ),
        )
        res = analyze_loaded(m2, m3, pcfg, inventory, calibration)
        deltas, comp_changed, dec_changed, eval_changed, n_cmp = [], 0, 0, 0, 0
        per_phone: list[dict[str, Any]] = []
        for pr in res["phone_results"]:
            b = base_pr.get(pr["phone_index"])
            if b is None:
                continue
            n_cmp += 1
            same_eval = (b["log_margin"] is None) == (pr["log_margin"] is None)
            eval_changed += 0 if same_eval else 1
            dm = None
            if b["log_margin"] is not None and pr["log_margin"] is not None:
                dm = pr["log_margin"] - b["log_margin"]
                deltas.append(abs(dm))
            cc = b["best_competing_phone"] != pr["best_competing_phone"]
            dc = b["decision"] != pr["decision"]
            comp_changed += int(cc)
            dec_changed += int(dc)
            per_phone.append(
                {
                    "phone_index": pr["phone_index"],
                    "delta_log_margin": dm,
                    "best_competitor_changed": cc,
                    "decision_changed": dc,
                    "frames_used": pr["frames_used"],
                }
            )
        out["perturbations"][name] = {
            "start_offset_seconds": d_start,
            "end_offset_seconds": d_end,
            "n_phones_compared": n_cmp,
            "n_evaluation_status_changed": eval_changed,
            "n_best_competitor_changed": comp_changed,
            "n_decision_changed": dec_changed,
            "mean_abs_delta_log_margin": float(np.mean(deltas)) if deltas else None,
            "max_abs_delta_log_margin": float(np.max(deltas)) if deltas else None,
            "per_phone": per_phone,
        }
    return out
