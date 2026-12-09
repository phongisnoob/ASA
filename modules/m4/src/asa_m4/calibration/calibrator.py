"""Fit calibration artifacts from annotated *development* data.

The caller is responsible for passing development rows only (``cli calibrate`` and
``evaluation.gold`` enforce the ``split`` column and record the dev speakers in the
artifact so ``evaluate`` can refuse overlapping speakers).

Methods
-------
global_threshold          one score threshold (error if score < t)
phone_specific_threshold  per-phone thresholds where data suffices, else the global one
platt                     logistic p_error = sigmoid(a*score + b) + threshold on p_error
isotonic                  monotone non-parametric p_error (PAV) + threshold on p_error
auto                      speaker-grouped cross-validation picks among the above
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .. import __version__
from ..config import CalibrationSettings
from ..evaluation.metrics import (
    average_precision,
    brier_score,
    confusion_counts,
    prf_from_counts,
    roc_auc,
)
from ..exceptions import CalibrationError
from ..schemas.calibration import ARTIFACT_VERSION, CalibrationArtifact, apply_model, p_error_of
from .threshold_optimizer import best_risk_threshold

SIMPLICITY_ORDER = ("global_threshold", "platt", "isotonic", "phone_specific_threshold")


@dataclass
class CalibrationExamples:
    """Annotated phone instances: ``score`` is the chosen feature (higher = more correct)."""

    speaker_ids: list[str]
    phones: list[str]
    scores: np.ndarray
    is_error: np.ndarray  # 1 = annotated mispronounced (substitution / deletion)

    def __post_init__(self) -> None:
        n = len(self.speaker_ids)
        if not (len(self.phones) == n == len(self.scores) == len(self.is_error)):
            raise CalibrationError("CalibrationExamples fields must have equal length")

    def subset(self, mask: np.ndarray) -> CalibrationExamples:
        idx = np.flatnonzero(mask)
        return CalibrationExamples(
            [self.speaker_ids[i] for i in idx],
            [self.phones[i] for i in idx],
            self.scores[idx],
            self.is_error[idx],
        )

    @property
    def n(self) -> int:
        return len(self.speaker_ids)


@dataclass
class _Fitted:
    method: str
    global_model: dict[str, Any]
    phone_models: dict[str, dict[str, Any]] = field(default_factory=dict)


# --------------------------------------------------------------------------- model fitting
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def _fit_threshold(
    scores: np.ndarray, y: np.ndarray, settings: CalibrationSettings
) -> dict[str, Any]:
    thr_risk = best_risk_threshold(
        -scores, y, settings.objective, max_frr=settings.max_frr
    )
    return {"type": "threshold", "threshold": float(-thr_risk)}


def _fit_platt(
    scores: np.ndarray, y: np.ndarray, settings: CalibrationSettings
) -> dict[str, Any]:
    mu, sd = float(scores.mean()), float(scores.std())
    if sd == 0:
        raise CalibrationError("Score has zero variance on dev data; cannot fit Platt scaling.")
    z = (scores - mu) / sd
    X = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    reg = np.diag([settings.logistic_l2, 0.0])
    for _ in range(200):
        p = _sigmoid(X @ w)
        grad = X.T @ (p - y) + reg @ w
        hess = (X.T * (p * (1 - p))) @ X + reg + 1e-9 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    a = float(w[0] / sd)
    b = float(w[1] - w[0] * mu / sd)
    if not a < 0:
        raise CalibrationError(
            "Fitted slope is not negative: higher score does not indicate fewer errors on the "
            "dev data, so the score is not informative in the expected direction."
        )
    p_in = _sigmoid(a * scores + b)
    return {
        "type": "platt",
        "a": a,
        "b": b,
        "threshold_p_error": best_risk_threshold(
            p_in, y, settings.objective, max_frr=settings.max_frr
        ),
    }


def _pav_increasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    vals: list[float] = []
    wts: list[float] = []
    cnts: list[int] = []
    for yi, wi in zip(y, w, strict=True):
        vals.append(float(yi))
        wts.append(float(wi))
        cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            tw = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / tw
            wts[-2] = tw
            cnts[-2] += cnts[-1]
            del vals[-1], wts[-1], cnts[-1]
    return np.repeat(vals, cnts)


def _fit_isotonic(
    scores: np.ndarray, y: np.ndarray, settings: CalibrationSettings
) -> dict[str, Any]:
    ux = np.unique(scores)  # ascending score
    mean_y = np.array(
        [y[scores == v].mean() for v in ux[::-1]]
    )  # descending score = ascending risk
    wts = np.array([(scores == v).sum() for v in ux[::-1]], dtype=float)
    fitted_risk_order = _pav_increasing(mean_y, wts)
    fitted = fitted_risk_order[::-1]  # back to ascending score; non-increasing p_error
    keep = np.ones(ux.size, dtype=bool)  # compress plateaus: keep only plateau end points
    for i in range(1, ux.size - 1):
        if fitted[i] == fitted[i - 1] == fitted[i + 1]:
            keep[i] = False
    xs, ys = ux[keep], fitted[keep]
    p_in = np.interp(scores, xs, ys)
    return {
        "type": "isotonic",
        "x": [float(v) for v in xs],
        "y": [float(v) for v in ys],
        "threshold_p_error": best_risk_threshold(
            p_in, y, settings.objective, max_frr=settings.max_frr
        ),
    }


def _fit_method(method: str, ex: CalibrationExamples, s: CalibrationSettings) -> _Fitted:
    y = ex.is_error.astype(float)
    sc = ex.scores.astype(float)
    if method == "global_threshold":
        return _Fitted(method, _fit_threshold(sc, y, s))
    if method == "platt":
        return _Fitted(method, _fit_platt(sc, y, s))
    if method == "isotonic":
        return _Fitted(method, _fit_isotonic(sc, y, s))
    if method == "phone_specific_threshold":
        glob = _fit_threshold(sc, y, s)
        phone_models: dict[str, dict[str, Any]] = {}
        for ph in sorted(set(ex.phones)):
            m = np.array([p == ph for p in ex.phones])
            n_err = int(ex.is_error[m].sum())
            n_ok = int(m.sum() - n_err)
            if (
                m.sum() >= s.min_phone_instances
                and n_err >= s.min_phone_class_instances
                and n_ok >= s.min_phone_class_instances
            ):
                try:
                    phone_models[ph] = {
                        **_fit_threshold(sc[m], y[m], s),
                        "n_dev": int(m.sum()),
                    }
                except CalibrationError:
                    continue
        if not phone_models:
            raise CalibrationError("No phone has enough dev data for a phone-specific threshold.")
        return _Fitted(method, glob, phone_models)
    raise CalibrationError(f"Unknown method {method!r}")


def _predict(
    f: _Fitted, ex: CalibrationExamples
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    pred = np.zeros(ex.n, dtype=int)
    probs = np.full(ex.n, np.nan)
    margins = np.zeros(ex.n, dtype=float)
    for i, (ph, sc) in enumerate(zip(ex.phones, ex.scores, strict=True)):
        model = f.phone_models.get(ph, f.global_model)
        v = apply_model(model, float(sc), 0.0)
        pred[i] = 1 if v.verdict == "error" else 0
        if v.p_error is not None:
            probs[i] = v.p_error
            margins[i] = abs(v.p_error - v.threshold_used)
        else:
            margins[i] = abs(float(sc) - v.threshold_used)
    return pred, (None if np.isnan(probs).all() else probs), margins


def _select_band(
    y: np.ndarray,
    pred: np.ndarray,
    margins: np.ndarray,
    min_coverage: float,
) -> tuple[float, dict[str, float]]:
    """Select an abstention width using only speaker-grouped out-of-fold dev predictions."""
    candidates = sorted(
        {0.0, *(float(v) for v in np.quantile(margins, [1 / 10, 2 / 10, 3 / 10, 4 / 10, 1 / 2]))}
    )
    best: tuple[float, float, float] | None = None
    for width in candidates:
        decided = margins >= width
        coverage = float(decided.mean())
        if coverage < min_coverage or not decided.any():
            continue
        c = confusion_counts(y[decided], pred[decided])
        score = prf_from_counts(c)["f1"]
        f1 = 0.0 if score is None else float(score)
        candidate = (f1, coverage, -width)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return 0.0, {"selective_f1": 0.0, "coverage": 1.0}
    width = -best[2]
    return width, {"selective_f1": best[0], "coverage": best[1]}


def _grouped_folds(speakers: list[str], k: int, seed: int) -> list[set[str]]:
    uniq = sorted(set(speakers))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    return [set(chunk) for chunk in np.array_split(np.array(uniq, dtype=object), k)]


def _cv_compare(
    ex: CalibrationExamples, methods: list[str], s: CalibrationSettings
) -> dict[str, dict[str, Any]]:
    n_spk = len(set(ex.speaker_ids))
    k = min(s.cv_folds, n_spk)
    if k < 2:
        raise CalibrationError("Speaker-grouped cross-validation needs at least 2 dev speakers.")
    folds = _grouped_folds(ex.speaker_ids, k, s.seed)
    report: dict[str, dict[str, Any]] = {}
    for method in methods:
        oof_pred = np.full(ex.n, -1, dtype=int)
        oof_prob = np.full(ex.n, np.nan)
        oof_margin = np.full(ex.n, np.nan)
        failures = 0
        for held in folds:
            val_mask = np.array([sp in held for sp in ex.speaker_ids])
            try:
                fitted = _fit_method(method, ex.subset(~val_mask), s)
            except CalibrationError:
                failures += 1
                continue
            pred, probs, margins = _predict(fitted, ex.subset(val_mask))
            oof_pred[val_mask] = pred
            oof_margin[val_mask] = margins
            if probs is not None:
                oof_prob[val_mask] = probs
        ok = oof_pred >= 0
        if failures or not ok.any():
            report[method] = {"usable": False, "failed_folds": failures, "n_folds": k}
            continue
        c = confusion_counts(ex.is_error[ok], oof_pred[ok])
        entry: dict[str, Any] = {
            "usable": True,
            "n_folds": k,
            "n_oof": int(ok.sum()),
            **prf_from_counts(c),
        }
        has_p = ~np.isnan(oof_prob) & ok
        if has_p.any():
            entry["brier"] = brier_score(ex.is_error[has_p], oof_prob[has_p])
        if s.tune_uncertain_band:
            width, selective = _select_band(
                ex.is_error[ok], oof_pred[ok], oof_margin[ok], s.min_selective_coverage
            )
            entry["selected_uncertain_band_width"] = width
            entry["selective_cv"] = selective
        report[method] = entry
    return report


# --------------------------------------------------------------------------- public API
def fit_calibration(
    ex: CalibrationExamples,
    settings: CalibrationSettings,
    *,
    inventory_info: dict[str, Any],
    dev_info: dict[str, Any],
    created_at: str | None = None,
) -> CalibrationArtifact:
    """Fit a calibration artifact from development examples."""
    settings.validate()
    n_err = int(ex.is_error.sum())
    n_ok = ex.n - n_err
    if ex.n < settings.min_total_instances:
        raise CalibrationError(
            f"Only {ex.n} annotated dev phones; need >= {settings.min_total_instances} "
            "(calibration.yaml: min_total_instances)."
        )
    if min(n_err, n_ok) < settings.min_class_instances:
        raise CalibrationError(
            f"Class counts correct={n_ok}, error={n_err}; need >= {settings.min_class_instances} "
            "of each (min_class_instances)."
        )
    if not np.isfinite(ex.scores).all():
        raise CalibrationError("Non-finite scores in calibration examples.")

    notes: list[str] = []
    cv_report: dict[str, Any] | None = None
    method = settings.method
    if method == "auto":
        candidates = ["global_threshold", "platt"]
        if ex.n >= settings.min_isotonic_instances:
            candidates.append("isotonic")
        else:
            notes.append(f"isotonic not considered: n={ex.n} < min_isotonic_instances.")
        try:
            _fit_method("phone_specific_threshold", ex, settings)
            candidates.append("phone_specific_threshold")
        except CalibrationError as exc:
            notes.append(f"phone_specific_threshold not considered: {exc}")
        cv_report = _cv_compare(ex, candidates, settings)
        usable = [m for m in candidates if cv_report[m].get("usable")]
        if not usable:
            raise CalibrationError("No calibration method was usable in cross-validation.")
        if settings.objective == "recall_at_frr":
            feasible = [
                m
                for m in usable
                if cv_report[m].get("frr") is not None
                and cv_report[m]["frr"] <= settings.max_frr
            ]
            if not feasible:
                raise CalibrationError(
                    "No calibration method met the development FRR constraint in grouped CV."
                )
            best_score = max((cv_report[m].get("recall") or 0.0) for m in feasible)
            eligible = feasible
            metric = "recall"
        else:
            best_score = max((cv_report[m].get("f1") or 0.0) for m in usable)
            eligible = usable
            metric = "f1"
        method = next(
            m
            for m in SIMPLICITY_ORDER
            if m in eligible
            and (cv_report[m].get(metric) or 0.0)
            >= best_score - settings.cv_selection_tolerance
        )
        selection_metric = (
            "recall subject to the development FRR cap"
            if settings.objective == "recall_at_frr"
            else "F1 of the error class"
        )
        notes.append(
            f"method=auto chose {method!r} by speaker-grouped cross-validated {selection_metric}, "
            f"preferring the simplest method within {settings.cv_selection_tolerance} of the best. "
            "CV figures are on development speakers only."
        )
    else:
        n_spk = len(set(ex.speaker_ids))
        if n_spk >= 2:
            cv_report = _cv_compare(ex, [method], settings)

    fitted = _fit_method(method, ex, settings)
    pred, probs, _ = _predict(fitted, ex)
    in_sample = {
        "note": "in-sample on the development set (optimistic); do NOT report as test performance",
        "n": ex.n,
        "n_error": n_err,
        "n_correct": n_ok,
        **prf_from_counts(confusion_counts(ex.is_error, pred)),
        "roc_auc_of_score": roc_auc(ex.is_error, -ex.scores),
        "pr_auc_of_score": average_precision(ex.is_error, -ex.scores),
    }
    if probs is not None:
        in_sample["brier"] = brier_score(ex.is_error, probs)

    phone_counts: dict[str, dict[str, int]] = {}
    for ph in sorted(set(ex.phones)):
        m = np.array([p == ph for p in ex.phones])
        phone_counts[ph] = {"n": int(m.sum()), "n_error": int(ex.is_error[m].sum())}
    dev = {
        **dev_info,
        "n_phone_instances": ex.n,
        "n_error": n_err,
        "n_correct": n_ok,
        "n_speakers": len(set(ex.speaker_ids)),
        "speaker_ids": sorted(set(ex.speaker_ids)),
        "phone_counts": phone_counts,
    }
    stamp = created_at or _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()
    band_width = settings.uncertain_band_width
    if settings.tune_uncertain_band and cv_report and method in cv_report:
        band_width = float(cv_report[method].get("selected_uncertain_band_width", band_width))
        notes.append(
            "uncertain-band width selected on speaker-grouped OOF development predictions."
        )
    payload = json.dumps(
        {
            "m": method,
            "f": settings.feature,
            "g": fitted.global_model,
            "p": fitted.phone_models,
            "dev": dev_info,
            "band": band_width,
        },
        sort_keys=True,
    )
    version = "cal-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return CalibrationArtifact(
        calibration_version=version,
        created_at=stamp,
        method=method,
        feature=settings.feature,
        objective=settings.objective,
        uncertain_band_width=band_width,
        inventory=inventory_info,
        development_data=dev,
        global_model=fitted.global_model,
        phone_models=fitted.phone_models,
        metrics={"in_sample": in_sample, "cross_validation": cv_report},
        settings={
            k: getattr(settings, k) for k in settings.__dataclass_fields__ if hasattr(settings, k)
        },
        notes=notes + [f"asa_m4 {__version__}, calibration schema {ARTIFACT_VERSION}"],
    )


def calibrated_probability(artifact: CalibrationArtifact, phone: str, score: float) -> float | None:
    model, _ = artifact.model_for(phone)
    return p_error_of(model, score)
