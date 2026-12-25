"""Đánh giá kết quả Colab của 07-hanu-full-ft trên 4 tập có nhãn thật.

    python evaluate_full_ft_local.py COLAB_RAW_DIR --out DIR

Thường chạy qua `run_post_colab.py`. Công thức chỉ số giống Bước 1 (ASA `tier2_metrics.py`), viết lại
dạng vector để chạy nhanh; `test_post_colab.py` đối chiếu hai bản.

- Điểm calibration = -logit (cao = phát âm đúng). M4 `auto`, OP1 = F1 tối đa, OP2 = recall tối đa với
  FRR <= 5% trên tập fit.
- Tập fit: eval_600 theo LOSO (người bị chấm không bao giờ nằm trong tập fit); gmu và hanu_test: 4 người
  Việt của eval_600; l2arctic_6spk: l2arctic_6spk_cal; epadb_test: epadb_dev.
- Không ô nào bị bỏ. OP2 không fit được thì dùng `hanu_common.fallback_threshold` (luật Bước 1). OP1
  không fit được thì dùng ngưỡng F1 tối đa trên tập fit. Hai loại ô này không có dải uncertain và ECE.
- Forced: `uncertain` tính là chấp nhận. Selective: chỉ âm đã quyết định. FRR là của Forced.
- Gộp seed: trung bình chỉ số của các seed trong từng lượt bootstrap. Hiệu hai cấu hình dùng chung
  trọng số bootstrap, cùng seed, cùng âm vị.
- Kiểu bootstrap chính theo Bước 1: `cluster` cho GMU và HANU-Test; `stratified` cho eval_600 (4 người),
  l2arctic_6spk (6) và epadb_test (10), vì quá ít người nói để lấy lại cả người. `stratified` không tính
  dao động do chọn người nói. Cả hai kiểu đều được xuất.
- ECE chỉ có ở âm vị mà calibration cho ra xác suất lỗi. Hiệu ECE chỉ tính trên âm có ở cả hai bên.
"""

from __future__ import annotations

import argparse
import json
import sys
import types
import warnings
from collections import defaultdict
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path[:0] = [str(HERE), str(HERE.parent / "07-hanu-adaptation")]
import evaluate_hanu_local as old  # noqa: E402
import fullft_common as fc  # noqa: E402
import hanu_common as hc  # noqa: E402

try:
    import yaml  # noqa: F401
except ImportError:  # asa_m4.config import yaml nhưng phần dùng ở đây không gọi tới
    sys.modules["yaml"] = types.ModuleType("yaml")
sys.path.insert(0, str(old.DEFAULT_ASA / "modules/m4/src"))
from asa_m4.calibration import calibrator as cal  # noqa: E402
from asa_m4.calibration.threshold_optimizer import best_risk_threshold  # noqa: E402
from asa_m4.evaluation.loso_runner import OPERATING_POINTS, _calibration_settings  # noqa: E402
from asa_m4.exceptions import CalibrationError  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

tm = old.asa_module("tier2_metrics")

FIT_ON = {"gmu": "eval_600", "hanu_test": "eval_600", "l2arctic_6spk": "l2arctic_6spk_cal",
          "epadb_test": "epadb_dev"}  # fmt: skip
PRIMARY = {"eval_600": "stratified", "gmu": "cluster", "l2arctic_6spk": "stratified",
           "epadb_test": "stratified", "hanu_test": "cluster"}  # fmt: skip
PAIRS = (("C", "A"), ("C", "B"), ("C", "D"), ("C", "L"))
MODES = old.MODES
METRICS = (("per", "PER %"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("forced_f1", "Forced F1"),
           ("selective_f1", "Sel. F1"), ("coverage", "Coverage"), ("forced_frr", "FRR"), ("ece", "ECE"))  # fmt: skip
OK, ERR, UNC = 0, 1, 2  # quyết định


# ---- calibration M4, bản nhanh ------------------------------------------------------------------


def p_error(model: dict, score: np.ndarray) -> np.ndarray:
    """`asa_m4.schemas.calibration.p_error_of` cho cả mảng; NaN nếu mô hình chỉ có ngưỡng."""
    if model["type"] == "platt":
        z = model["a"] * score + model["b"]
        return np.where(z > -700, 1 / (1 + np.exp(-np.maximum(z, -700))), 0.0)
    if model["type"] == "isotonic":
        return np.interp(score, model["x"], model["y"])
    return np.full(len(score), np.nan)


def apply(global_model: dict, phone_models: dict, band: float, phones: np.ndarray, score: np.ndarray):
    """(quyết định, p_error, khoảng cách tới ngưỡng), khớp `CalibrationArtifact.verdict` từng âm."""
    if global_model["type"] != "threshold":
        p, t = p_error(global_model, score), global_model["threshold_p_error"]
        verdict = np.where(p >= t + band, ERR, np.where(p < t - band, OK, UNC))
        return verdict, p, np.abs(p - t)
    t = np.full(len(score), global_model["threshold"])
    for ph, m in phone_models.items():
        t[phones == ph] = m["threshold"]
    verdict = np.where(score < t - band, ERR, np.where(score >= t + band, OK, UNC))
    return verdict, np.full(len(score), np.nan), np.abs(score - t)


def _fast_predict(f, ex):
    verdict, p, margin = apply(f.global_model, f.phone_models, 0.0, np.asarray(ex.phones), ex.scores)
    return (verdict == ERR).astype(int), None if np.isnan(p).all() else p, margin


def _fast_isotonic(scores, y, settings):
    ux, inv, n = np.unique(scores, return_inverse=True, return_counts=True)
    mean = np.bincount(inv, weights=y) / n
    fit = cal._pav_increasing(mean[::-1], n[::-1].astype(float))[::-1]
    keep = np.ones(len(ux), bool)
    keep[1:-1] = ~((fit[1:-1] == fit[:-2]) & (fit[1:-1] == fit[2:]))
    model = {"type": "isotonic", "x": ux[keep].tolist(), "y": fit[keep].tolist()}
    p = np.interp(scores, ux[keep], fit[keep])
    return model | {"threshold_p_error": best_risk_threshold(p, y, settings.objective,
                                                             max_frr=settings.max_frr)}  # fmt: skip


# M4 gốc lặp theo từng âm vị, chậm hơn vài chục lần. Kết quả giống nhau (có test).
cal._predict, cal._fit_isotonic = _fast_predict, _fast_isotonic


def fit_op(op: str, speakers, phones, score, y, seed: int) -> tuple[CalibrationArtifact, str]:
    """(artifact, lý do dùng fallback hoặc "")."""
    objective = OPERATING_POINTS[op][0]
    ex = cal.CalibrationExamples(list(speakers), list(phones), np.asarray(score, float), np.asarray(y, int))
    settings = replace(_calibration_settings({}, smoke=False), method="auto", objective=objective, seed=seed)
    try:
        return cal.fit_calibration(ex, settings, inventory_info={}, dev_info={}), ""
    except CalibrationError as exc:
        if op == "OP2":
            t, branch = hc.fallback_threshold(ex.scores, ex.is_error)
        else:
            t, branch = -best_risk_threshold(-ex.scores, ex.is_error, "f1"), "f1_threshold"
        art = CalibrationArtifact("fallback", "", "global_threshold", "log_margin", objective, 0.0, {}, {},
                                  {"type": "threshold", "threshold": float(t)}, {}, {}, {}, [])  # fmt: skip
        return art, f"{branch}: {exc}"


# ---- đọc kết quả Colab --------------------------------------------------------------------------


class Unit:
    """Âm vị của một tập, xếp theo (câu, phone_index). Mọi cấu hình và seed dùng chung thứ tự này."""

    def __init__(self, utts: list[dict], phones: dict):
        self.utts = sorted(utts, key=lambda u: u["sample_id"])
        self.sids = [u["sample_id"] for u in self.utts]
        self.speakers = np.array([u["speaker_id"] for u in self.utts])
        rows = [phones[s] for s in self.sids]
        self.u = np.repeat(np.arange(len(rows)), [len(r["index"]) for r in rows])
        for k in ("index", "phone", "label", "word_index"):
            setattr(self, k, np.concatenate([r[k] for r in rows]) if rows else np.array([]))
        self.key = self.u * 100_000 + self.index
        self.labelled = self.label != ""
        self.err = np.isin(self.label, ("substitution", "deletion"))
        self.spk = self.speakers[self.u] if rows else np.array([])


def read_csv(path: Path) -> list[dict]:
    return hc.read_csv(path) if path.is_file() else []


def load(raw: Path) -> dict:
    """Đọc thư mục đã giải nén: {meta, units, logits, decodes, refs, ...}; dừng nếu dữ liệu lệch."""
    import pyarrow.csv as pc
    import pyarrow.parquet as pq

    meta = json.loads((raw / "run_meta.json").read_text(encoding="utf-8"))
    by_set = defaultdict(list)
    for u in hc.read_csv(raw / "utterances.csv"):
        by_set[u["set"]].append(u)
    tab = pc.read_csv(raw / "phones.csv", convert_options=pc.ConvertOptions(
        column_types=dict.fromkeys(fc.PHONE_FIELDS, "string"), strings_can_be_null=False))  # fmt: skip
    col = {k: tab.column(k).to_numpy() for k in ("sample_id", "phone_index", "phone", "label", "word_index")}
    order = np.lexsort((col["phone_index"].astype(int), col["sample_id"]))
    col = {k: v[order] for k, v in col.items()}
    sid = col.pop("sample_id")
    cut = np.r_[0, np.flatnonzero(sid[1:] != sid[:-1]) + 1, len(sid)]
    phones = {sid[a]: {"index": col["phone_index"][a:b].astype(int), "phone": col["phone"][a:b].astype(str),
                       "label": col["label"][a:b].astype(str), "word_index": col["word_index"][a:b].astype(str)}
              for a, b in zip(cut[:-1], cut[1:])}  # fmt: skip

    s = pq.read_table(raw / "scores.parquet", columns=[*fc.SCORE_FIELDS])
    codes = {}
    for k in ("config", "set", "sample_id", "phone"):
        arr = s.column(k).combine_chunks().dictionary_encode()
        codes[k] = (arr.indices.to_numpy(), np.array(arr.dictionary.to_pylist()))
    seed, index, logit = (s.column(k).to_numpy() for k in ("seed", "phone_index", "logit"))
    if not np.isfinite(logit).all():
        raise SystemExit(f"scores.parquet có {(~np.isfinite(logit)).sum()} logit NaN/inf")
    units, logits = {}, {}
    cell = codes["config"][0] * 1_000_000 + codes["set"][0] * 1000 + seed
    for c in np.unique(cell):
        at = np.flatnonzero(cell == c)
        config = str(codes["config"][1][c // 1_000_000])
        name = str(codes["set"][1][c // 1000 % 1000])
        used = codes["sample_id"][0][at]
        if name not in units:
            have = set(codes["sample_id"][1][np.unique(used)])
            missing = [u["sample_id"] for u in by_set[name] if u["sample_id"] not in have]
            if missing and not meta["synthetic"]:
                raise SystemExit(f"{config}/{name}: thiếu điểm của {len(missing)} câu, ví dụ {missing[0]}")
            units[name] = Unit([u for u in by_set[name] if u["sample_id"] in have], phones)
        unit = units[name]
        pos = {x: i for i, x in enumerate(unit.sids)}
        utt = np.array([pos.get(x, -1) for x in codes["sample_id"][1]])[used]
        key = utt * 100_000 + index[at]
        o = np.argsort(key, kind="stable")
        if not np.array_equal(key[o], unit.key) or (codes["phone"][1][codes["phone"][0][at[o]]] != unit.phone).any():
            raise SystemExit(f"{config}/seed {c % 1000}/{name}: tập âm vị khác phones.csv, không so theo cặp được")
        logits[config, int(c % 1000), name] = logit[at[o]].astype(float)

    decodes = defaultdict(dict)
    for r in pq.read_table(raw / "decodes.parquet", columns=[*fc.DECODE_FIELDS]).to_pylist():
        decodes[r["config"], int(r["seed"]), r["set"]][r["sample_id"]] = (r["phones"] or "").split()
    return {"meta": meta, "units": units, "logits": logits, "decodes": decodes,
            "refs": json.loads((raw / "refs.json").read_text(encoding="utf-8")),
            "utterances": by_set, "phones": phones}  # fmt: skip


# ---- quyết định M4 cho từng ô -------------------------------------------------------------------


def decide(data: dict, sets=(*fc.EVAL_SETS, "hanu_test")) -> tuple[dict, list[dict]]:
    """{(config, seed, set, op): (quyết định, p_error)} và bảng calibration (một hàng mỗi lần fit)."""
    out, rows = {}, []

    @cache
    def fitted(config, seed, fit_set, held, op):
        u, score = data["units"][fit_set], -data["logits"][config, seed, fit_set]
        m = u.labelled & (u.spk != held)
        assert held is None or held not in set(u.spk[m])
        art, why = fit_op(op, u.spk[m], u.phone[m], score[m], u.err[m], seed)
        t = art.global_model.get("threshold", art.global_model.get("threshold_p_error"))
        rows.append({"config": config, "seed": seed, "fit_set": fit_set, "held_out": held or "", "op": op,
                     "fit_speakers": " ".join(sorted(set(u.spk[m]))), "n_fit": int(m.sum()),
                     "method": art.method, "threshold": t, "band": art.uncertain_band_width,
                     "fallback": int(bool(why)), "reason": why})  # fmt: skip
        return art

    for (config, seed, name), logit in sorted(data["logits"].items()):
        if name not in sets:
            continue
        u, score = data["units"][name], -logit
        fit_set = FIT_ON.get(name, name)
        if (config, seed, fit_set) not in data["logits"]:
            raise SystemExit(f"{config}/seed {seed}: thiếu điểm của {fit_set} để fit calibration cho {name}")
        for op in hc.OPS:
            verdict, p = np.zeros(len(score), int), np.full(len(score), np.nan)
            groups = [(s, u.spk == s) for s in sorted(set(u.speakers))] if name == fit_set else \
                [(None, np.ones(len(score), bool))]  # fmt: skip
            for held, m in groups:
                art = fitted(config, seed, fit_set, held, op)
                verdict[m], p[m], _ = apply(art.global_model, art.phone_models, art.uncertain_band_width,
                                            u.phone[m], score[m])  # fmt: skip
            out[config, seed, name, op] = verdict, p
    return out, rows


# ---- chỉ số -------------------------------------------------------------------------------------


def per_unit(u: np.ndarray, n: int, cols: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([np.bincount(u, weights=c, minlength=n) for c in cols])


def detection(u, err, verdict, w) -> dict[str, np.ndarray]:
    """Chỉ số cần quyết định, cho mọi hàng trọng số `w` [lượt, câu]."""
    ok, flag, decided = ~err, verdict == ERR, verdict != UNC
    t = w @ per_unit(u, w.shape[1], [ok & ~flag, ok & flag, err & ~flag, err & flag, ok & ~flag & decided,
                                     err & ~flag & decided, decided, np.ones(len(u))])  # fmt: skip
    ta, fr, fa, tr, ta_s, fa_s, n_dec, n = t.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"forced_f1": 2 * tr / (2 * tr + fr + fa), "selective_f1": 2 * tr / (2 * tr + fr + fa_s),
                "forced_precision": tr / (tr + fr), "forced_recall": tr / (tr + fa),
                "forced_frr": fr / (ta + fr), "coverage": n_dec / n}  # fmt: skip


def auc(u, err, risk, w, chunk: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(ROC-AUC, PR-AUC) như `tier2_metrics.weighted_auc`, nhưng chỉ sắp xếp một lần."""
    o = np.argsort(-risk, kind="stable")
    r, y, uo = risk[o], err[o].astype(float), u[o]
    end = np.flatnonzero(np.r_[r[1:] != r[:-1], True])
    out = np.full((len(w), 2), np.nan)
    for i in range(0, len(w), chunk):
        ww = w[i : i + chunk][:, uo]
        tp, fp = np.cumsum(ww * y, 1)[:, end], np.cumsum(ww * (1 - y), 1)[:, end]
        pos, neg = np.diff(tp, axis=1, prepend=0), np.diff(fp, axis=1, prepend=0)
        p, n = tp[:, -1], fp[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i : i + chunk, 0] = (pos * (n[:, None] - fp + 0.5 * neg)).sum(1) / (p * n)
            seen = tp + fp
            prec = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
            out[i : i + chunk, 1] = np.where(n > 0, (pos * prec).sum(1) / p, np.nan)
    return out[:, 0], out[:, 1]


def ece(u, err, p, w, bins: int = 10) -> np.ndarray:
    ok = np.isfinite(p)
    b = np.minimum((p[ok] * bins).astype(int), bins - 1)
    n = w.shape[1]
    gap = np.bincount(u[ok] * bins + b, weights=p[ok] - err[ok], minlength=n * bins).reshape(n, bins)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(w @ gap).sum(1) / (w @ np.bincount(u[ok], minlength=n))


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(prev + (r != h), row[j] + 1, row[j - 1] + 1)
    return row[-1]


def per_counts(unit: Unit, refs: dict, hyp: dict) -> np.ndarray | None:
    """[câu, (lỗi, độ dài)]. Bỏ câu không có tham chiếu hoặc tham chiếu có `<unk>`."""
    k = np.zeros((len(unit.sids), 2))
    for i, s in enumerate(unit.sids):
        ref = tm.strip_sil(refs.get(s) or [])
        if ref and "<unk>" not in ref:
            k[i] = edit_distance(ref, tm.strip_sil(hyp[s])), len(ref)
    return k if k[:, 1].any() else None


def evaluate_set(data: dict, name: str, decisions: dict, calibration: list[dict], n_boot: int,
                 modes=MODES, mask: np.ndarray | None = None, with_per: bool = True) -> dict:  # fmt: skip
    """Chỉ số của mọi cấu hình trên một tập và hiệu theo cặp. `mask`: chỉ chấm một nhóm âm vị."""
    unit = data["units"][name]
    m = unit.labelled if mask is None else unit.labelled & mask
    keep = sorted(set(unit.u[m]))  # câu không có âm nào được chấm thì không vào bootstrap
    new = np.full(len(unit.sids), -1)
    new[keep] = np.arange(len(keep))
    u, err, spk = new[unit.u[m]], unit.err[m], unit.speakers[keep]
    runs = sorted((c, s) for c, s, n in data["logits"] if n == name)
    seeds = {c: [s for x, s in runs if x == c] for c in fc.CONFIGS if any(x == c for x, _ in runs)}
    pers = {}
    if with_per:
        for c, s in runs:
            k = per_counts(unit, data["refs"], data["decodes"][c, s, name])
            if k is not None:
                pers[c, s] = k[keep]
    out = {"n_utterances": len(keep), "n_speakers": len(set(spk)), "n_phones": int(m.sum()),
           "n_errors": int(err.sum()), "primary": PRIMARY[name], "calibrated_on": FIT_ON.get(name, "LOSO"),
           "n_utterances_per": int((next(iter(pers.values()))[:, 1] > 0).sum()) if pers else 0,
           "cells": {}, "paired": {}}  # fmt: skip
    for c, ss in seeds.items():
        fits = [r for r in calibration if r["config"] == c and r["fit_set"] == FIT_ON.get(name, name)
                and bool(r["held_out"]) == (name not in FIT_ON)]  # fmt: skip
        out["cells"][c] = {"seeds": ss, "missing_seeds": [s for s in fc.SEEDS if s not in ss]}
        for op in hc.OPS:
            rs = [r for r in fits if r["op"] == op]
            p = [np.isfinite(decisions[c, s, name, op][1][m]).mean() for s in ss]
            out["cells"][c][op] = {"n_fits": len(rs), "ece_phone_share": float(np.mean(p)),
                                   "fallback": [f"{r['held_out'] or r['fit_set']}/seed {r['seed']}"
                                                for r in rs if r["fallback"]]}  # fmt: skip
    for mode in modes:
        w = tm.bootstrap_weights(list(spk), n_boot, fc.BOOT_SEED, mode)
        draws = defaultdict(dict)
        for c, s in runs:
            roc, pr = auc(u, err, data["logits"][c, s, name][m], w)
            shared = {"roc_auc": roc, "pr_auc": pr}
            if (c, s) in pers:
                k = w @ pers[c, s]
                shared["per"] = 100 * k[:, 0] / k[:, 1]
            for op in hc.OPS:
                verdict, p = (x[m] for x in decisions[c, s, name, op])
                draws[c, op][s] = shared | detection(u, err, verdict, w)
                if np.isfinite(p).any():
                    draws[c, op][s]["ece"] = ece(u, err, p, w)
        for (c, op), by_seed in draws.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # lượt bootstrap không có âm nào có ECE
                out["cells"][c][op][mode] = tm.seed_pooled(list(by_seed.values()))
        for a, b in PAIRS:
            common = sorted(set(seeds.get(a, [])) & set(seeds.get(b, [])))
            if not common:
                continue
            row = out["paired"].setdefault(f"{a}-{b}", {"seeds": common})
            for op in hc.OPS:
                da, db = ({s: dict(draws[x, op][s]) for s in common} for x in (a, b))
                for s in common:
                    pa, pb = (decisions[x, s, name, op][1][m].copy() for x in (a, b))
                    both = np.isfinite(pa) & np.isfinite(pb)
                    for d, p in ((da, pa), (db, pb)):
                        p[~both] = np.nan
                        d[s]["ece"] = ece(u, err, p, w) if both.any() else np.full(len(w), np.nan)
                keys = set.intersection(*(set(d[s]) for d in (da, db) for s in common))
                row.setdefault(op, {})[mode] = {k: old.paired_difference(da, db, common, k, tm)
                                                for k in sorted(keys)}  # fmt: skip
    return out


# ---- chi phí, quá trình train -------------------------------------------------------------------


def compute_rows(raw: Path) -> list[dict]:
    """Một hàng cho mỗi cấu hình; nhiều hàng (seed) thì lấy trung bình."""
    by = defaultdict(list)
    for r in read_csv(raw / "compute_colab.csv"):
        by[r["config"]].append(r)
    out = []
    for c in [c for c in fc.CONFIGS if c in by]:
        row = {"config": c, "gpu": by[c][0]["gpu"]}
        for k in fc.COMPUTE_FIELDS[2:]:
            v = [float(r[k]) for r in by[c] if r.get(k) not in (None, "")]
            row[k] = float(np.mean(v)) if v else None
        out.append(row)
    return out


def training_rows(raw: Path) -> list[dict]:
    """Epoch được chọn của từng lần train. Epoch 0 = giữ nguyên cấu hình A."""
    out = []
    num = lambda x: float(x) if x not in (None, "") else None  # noqa: E731
    by = defaultdict(list)
    for r in read_csv(raw / "training_curves.csv"):
        by[r["config"], int(r["seed"])].append(r)
    for (c, s), rs in sorted(by.items()):
        picked = [r for r in rs if r["picked"] in ("1", "True", "true")]
        if len(picked) != 1:
            raise SystemExit(f"training_curves.csv: {c}/seed {s} có {len(picked)} epoch được chọn")
        p = picked[0]
        out.append({"config": c, "seed": s, "epochs": max(int(r["epoch"]) for r in rs), "picked": int(p["epoch"]),
                    **{k: num(p[k]) for k in ("cal_pseudo_loss", "val_real_roc_auc", "val_real_per")}})  # fmt: skip
    return out


# ---- xuất file ----------------------------------------------------------------------------------


def text(c: dict | None, digits: int = 3, star: bool = False) -> str:
    if not c or c["point"] is None or not np.isfinite(c["point"]):
        return "—"
    mark = "\\*" if star and None not in c["ci95"] and (c["ci95"][0] > 0 or c["ci95"][1] < 0) else ""
    return old.with_ci(c, digits) + mark


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def main_table(s: dict, mode: str) -> str:
    rows = [[c, op, *(text(cell[op][mode].get(k), 2 if k == "per" else 3) for k, _ in METRICS)]
            for c, cell in s["cells"].items() for op in hc.OPS]  # fmt: skip
    return table(["Cấu hình", "OP", *(t for _, t in METRICS)], rows)


def paired_table(s: dict, mode: str) -> str:
    rows = [[f"{pair.replace('-', ' − ')}", op,
             *(text(p[op][mode].get(k), 2 if k == "per" else 3, True) for k, _ in METRICS)]
            for pair, p in s["paired"].items() for op in hc.OPS]  # fmt: skip
    return table(["Hiệu", "OP", *(f"Δ {t}" for _, t in METRICS)], rows)


def latex(ev: dict) -> str:
    def tex(x: str) -> str:
        return x.replace("—", "--").replace("−", "$-$").replace("\\*", "$^*$").replace("%", r"\%").replace("_", r"\_")

    blocks = ["% SYNTHETIC"] if ev["synthetic"] else []
    for key, first, title in (("cells", "Config", "Results"), ("paired", "Difference", "Paired differences")):
        body = []
        for name, s in ev["sets"].items():
            body += [r"\midrule", rf"\multicolumn{{{len(METRICS) + 2}}}{{l}}{{{tex(name)} ({s['primary']})}} \\"]
            for c, cell in s[key].items():
                for op in hc.OPS:
                    vals = [text(cell[op][s["primary"]].get(k), 2 if k == "per" else 3, key == "paired")
                            if key == "paired" or k == "forced_frr" else
                            text(cell[op][s["primary"]].get(k), 2 if k == "per" else 3).split(" [")[0]
                            for k, _ in METRICS]  # fmt: skip
                    body.append(" & ".join([c.replace("-", " $-$ "), op, *map(tex, vals)]) + r" \\")
        cap = (f"{title} on the labelled test sets. " + ("SYNTHETIC, not a result. " if ev["synthetic"] else "")
               + rf"95\% CI: paired bootstrap, $B={ev['n_boot']}$, 3 seeds averaged.")  # fmt: skip
        blocks += [r"\begin{table*}[t]", r"\centering\scriptsize", rf"\caption{{{cap}}}",
                   rf"\begin{{tabular}}{{ll{'r' * len(METRICS)}}}", r"\toprule",
                   " & ".join([first, "OP", *(t.replace("%", r"\%") for _, t in METRICS)]) + r" \\",
                   *body, r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]  # fmt: skip
    return "\n".join(blocks)


def long_rows(ev: dict) -> list[dict]:
    out = []
    for name, s in ev["sets"].items():
        for kind in ("cells", "paired"):
            for c, cell in s[kind].items():
                for op in hc.OPS:
                    for mode in MODES:
                        for k, m in cell[op][mode].items():
                            out.append({"set": name, "kind": kind, "config": c, "op": op, "bootstrap": mode,
                                        "primary": int(mode == s["primary"]), "metric": k, "point": m["point"],
                                        "ci95_low": m["ci95"][0], "ci95_high": m["ci95"][1],
                                        "seeds": " ".join(map(str, cell["seeds"]))})  # fmt: skip
    return out


def clean(x):
    """NaN -> null, để JSON hợp lệ."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x.item() if isinstance(x, np.generic) else x


def set_note(name: str, s: dict) -> str:
    return (f"{s['n_utterances']} câu, {s['n_speakers']} người nói, {s['n_phones']} âm vị, {s['n_errors']} lỗi; "
            f"PER trên {s['n_utterances_per']} câu. Calibration: {s['calibrated_on']}.")  # fmt: skip


def run(raw: Path, out: Path, n_boot: int = fc.N_BOOT, data: dict | None = None,
        decided: tuple | None = None) -> dict:  # fmt: skip
    data = data or load(raw)
    decisions, calibration = decided or decide(data)
    sets = {n: evaluate_set(data, n, decisions, calibration, n_boot) for n in fc.EVAL_SETS if n in data["units"]}
    ev = {"synthetic": data["meta"]["synthetic"], "run_meta": data["meta"], "n_boot": n_boot,
          "bootstrap_seed": fc.BOOT_SEED, "sets": sets,
          "fallback": [{k: r[k] for k in ("config", "seed", "fit_set", "held_out", "op", "reason")}
                       for r in calibration if r["fallback"]],
          "compute": compute_rows(raw), "training": training_rows(raw)}  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    ev = clean(ev)
    hc.dump_json(out / "evaluation.json", ev)
    rows = long_rows(ev)
    hc.write_csv(out / "evaluation.csv", rows, tuple(rows[0]))
    hc.write_csv(out / "calibration.csv", calibration, tuple(calibration[0]))
    if ev["compute"]:
        hc.write_csv(out / "compute.csv", ev["compute"], fc.COMPUTE_FIELDS)
    md = ["# " + ("SYNTHETIC: chỉ thử pipeline, không phải kết quả" if ev["synthetic"] else
                  "07-hanu-full-ft: kết quả trên các tập có nhãn thật"), "",
          "File do `evaluate_full_ft_local.py` sinh. Không sửa tay. `*`: CI 95% của hiệu không chứa 0."]  # fmt: skip
    for name, s in sets.items():
        md += ["", f"## {name}", "", set_note(name, s)]
        for mode in sorted(MODES, key=lambda m: m != s["primary"]):
            tag = " (chính)" if mode == s["primary"] else ""
            md += ["", f"### CI `{mode}`{tag}", "", main_table(s, mode)]
            if s["paired"]:
                md += ["", paired_table(s, mode)]
    (out / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    (out / "evaluation.tex").write_text(latex(ev), encoding="utf-8", newline="\n")
    return ev


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if json.loads((a.raw / "run_meta.json").read_text(encoding="utf-8"))["synthetic"]:
        old.guard_out(a.out, True)
    run(a.raw, a.out)


if __name__ == "__main__":
    main()
