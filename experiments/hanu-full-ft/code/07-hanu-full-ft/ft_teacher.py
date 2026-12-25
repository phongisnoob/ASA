"""Nấc 1: teacher không rò rỉ sinh nhãn giả cho HANU-Train và HANU-Cal.

Hai teacher học trên labelled_train (L2-ARCTIC không có người Việt + EpaDB) bằng đặc trưng tầng 18 của
XLS-R 300M đóng băng, 3 seed:
  * Dual-Path: đầu CTC tuyến tính (kiến trúc 7c19bf8); điểm là log_margin của M4;
  * DirectMDHead: đúng/sai theo từng âm vị; điểm là -logit.
Điểm out-of-fold 5 phần theo người nói -> M4 platt/isotonic -> p_error và vùng uncertain.
zero_vn_6spk chỉ cho biết âm nghe được (`heard`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import ft_model as fm
import numpy as np
import torch
import torch.nn.functional as F
from fullft_common import P_CORRECT, P_ERROR, SEEDS

import run_m4_benchmarks as bench  # isort: skip (đường dẫn do ft_model thêm vào)
from asa_m3.ctc import greedy_decode
from asa_m4.acoustic.posterior_processor import process_scores
from asa_m4.calibration.calibrator import CalibrationExamples, fit_calibration
from asa_m4.evaluation.loso_runner import _calibration_settings
from asa_m4.exceptions import CalibrationError
from asa_m4.schemas.m2_input import M2CanonicalPhone, M2Interval, M2Record
from asa_m4.schemas.m3_input import DecodedSequence, FrameTiming, M3Evidence, M3Metadata

FOLDS = 5
DELETED = "<del>"  # `heard` khi Zero-VN không nghe thấy âm


def pseudo_labels(p_dual, p_md, unc_dual, unc_md) -> tuple[np.ndarray, np.ndarray]:
    """(naive, filtered). naive: mọi âm vị, trung bình >= 0,5 là lỗi. filtered: 0 nếu cả hai <= 0,05,
    1 nếu cả hai >= P_ERROR (0,50), và không teacher nào uncertain; còn lại nan. Dual-Path không chấm được âm vị
    (nan) thì naive chỉ dùng DirectMDHead và filtered bỏ âm đó."""
    p = np.stack([np.where(np.isnan(p_dual), p_md, p_dual), p_md])
    naive = (p.mean(0) >= 0.5).astype(np.float32)
    ok = ~(np.asarray(unc_dual, bool) | np.asarray(unc_md, bool) | np.isnan(p_dual))
    filtered = np.full(len(naive), np.nan, np.float32)
    filtered[ok & (p <= P_CORRECT).all(0)] = 0
    filtered[ok & (p >= P_ERROR).all(0)] = 1
    return naive, filtered


# ---- M4 trên câu của gói -----------------------------------------------------------------------


def m2_record(u: fm.Utt) -> M2Record:
    """Bản ghi M2 dựng từ phones.csv (alignment đã chạy ở local)."""
    ivs = [M2Interval(k, "phone", float(s), float(e), phone_index=int(i), word_index=w,
                      canonical_phone_index=int(i), canonical_target_phone=p)
           for k, (i, p, w, s, e) in enumerate(zip(u.index, u.phone, u.word, u.start, u.end,
                                                   strict=True))]  # fmt: skip
    canon = [M2CanonicalPhone(int(i), p, word_index=w, phone_id=fm.P2I[p])
             for i, p, w in zip(u.index, u.phone, u.word, strict=True)]  # fmt: skip
    return M2Record("1.0", u.sample_id, u.speaker_id, None, "success", None, [], {}, ivs, canon,
                    u.wav_sha256, "phones.csv")  # fmt: skip


def evidence(u: fm.Utt, probs: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> M3Evidence:
    """Bằng chứng M3 trong RAM, cùng nội dung với `export_m4` -> `load_m3` nhưng không ghi file."""
    inv = bench.INVENTORY
    done = process_scores(probs, "probabilities", bench.CFG.scores, expected_classes=inv.num_classes)
    ids, first = greedy_decode(probs, 0)
    path = probs.argmax(1)
    last = [next((t for t in range(f, len(path)) if path[t] != path[f]), len(path)) - 1 for f in first]
    decoded = DecodedSequence(np.asarray(ids, np.int64), starts[first], ends[last],
                              probs[first, ids].astype(float), "m3", "ctc_greedy")  # fmt: skip
    meta = M3Metadata("1.0", u.sample_id, u.speaker_id, inv.inventory_id, inv.version, 0,
                      inv.num_classes, len(probs), "probabilities", "", "scores", u.seconds, 16000,
                      u.wav_sha256, "asa-m3-hanu-full-ft", fm.XLSR_REVISION, "centers",
                      "frame_centers_seconds", "ctc_greedy", "memory")  # fmt: skip
    return M3Evidence(meta, done.probs, done.log_probs,
                      FrameTiming("centers", None, None, (starts + ends) / 2), decoded,
                      None, list(done.warnings))  # fmt: skip


def m4_scores(u: fm.Utt, m2: M2Record, h: torch.Tensor, head: torch.nn.Linear, times, art=None):
    """(log_margin, p_error, uncertain) theo thứ tự âm vị của `u`; nan nếu M4 không chấm được."""
    with torch.no_grad():
        probs = torch.softmax(head(h), -1).cpu().numpy()
    res = {p["phone_index"]: p for p in bench.analyze_loaded(
        m2, evidence(u, probs, *times), bench.CFG, bench.INVENTORY, art)["phone_results"]}  # fmt: skip
    rows = [res.get(int(i)) or {} for i in u.index]
    num = lambda k: np.array([np.nan if r.get(k) is None else r[k] for r in rows], float)  # noqa: E731
    return num("log_margin"), num("calibrated_error_probability"), np.array(
        [r.get("decision") == "uncertain" for r in rows])


def calibrate(utts: list[fm.Utt], scores: list[np.ndarray], seed: int, smoke: bool):
    """Artifact M4 cho p_error (platt hoặc isotonic, Brier out-of-fold thấp hơn); điểm cao = đúng."""
    keep = [np.isfinite(u.y) & np.isfinite(s) for u, s in zip(utts, scores, strict=True)]
    ex = CalibrationExamples(
        [u.speaker_id for u, m in zip(utts, keep, strict=True) for _ in range(int(m.sum()))],
        [p for u, m in zip(utts, keep, strict=True) for p, k in zip(u.phone, m, strict=True) if k],
        np.concatenate([s[m] for s, m in zip(scores, keep, strict=True)]).astype(np.float64),
        np.concatenate([u.y[m] for u, m in zip(utts, keep, strict=True)]).astype(int))  # fmt: skip
    best, errors = None, {}
    for method in ("platt", "isotonic"):
        settings = replace(_calibration_settings({}, smoke=smoke), method=method, objective="f1",
                           seed=seed)
        try:
            art = fit_calibration(ex, settings, inventory_info=bench.INVENTORY.describe(),
                                  dev_info={"score": "out-of-fold theo người nói, labelled_train"})
        except CalibrationError as exc:
            errors[method] = str(exc)
            continue
        brier = art.metrics["cross_validation"][method].get("brier", np.inf)
        if best is None or brier < best[0]:
            best = (brier, art)
    if best is None:
        raise RuntimeError(f"M4 không fit được platt lẫn isotonic cho teacher seed {seed}: {errors}")
    return best[1]


# ---- đầu CTC tuyến tính của Dual-Path ----------------------------------------------------------


def fit_ctc_head(train: list[fm.Utt], val: list[fm.Utt], h: dict[str, torch.Tensor], seed: int,
                 hp: dict, data: dict) -> torch.nn.Linear:  # fmt: skip
    """Như `eval_l2arctic_6spk.fit_linear`: Adam 1e-3, mỗi bước một câu, chọn epoch theo PER của
    labelled_val."""
    fm.guard(train, data)
    train, val = [u for u in train if u.ref], [u for u in val if u.ref]
    torch.manual_seed(seed)
    x0 = h[train[0].sample_id]
    head = torch.nn.Linear(x0.shape[1], fm.rt.NUM_CLASSES).to(x0.device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    best, state = np.inf, None
    for _ in range(hp["ctc_epochs"]):
        for i in rng.permutation(len(train)):
            x, y = h[train[i].sample_id], torch.tensor(train[i].ref)
            loss = F.ctc_loss(F.log_softmax(head(x), -1)[:, None], y[None].to(x.device),
                              torch.tensor([len(x)]), torch.tensor([len(y)]), blank=0,
                              zero_infinity=True)  # fmt: skip
            opt.zero_grad()
            loss.backward()
            opt.step()
        c = np.zeros(2)
        with torch.no_grad():
            for u in val:
                hyp = greedy_decode(head(h[u.sample_id]).cpu().numpy(), 0)[0]
                c += [sum(fm.align_counts(u.ref, hyp)), len(u.ref)]
        if c[0] / c[1] < best:
            best, state = c[0] / c[1], {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return head


# ---- toàn bộ nấc 1 -----------------------------------------------------------------------------


def frozen_encoder(xlsr: Path, layer: int, device: str) -> torch.nn.Module:
    """XLS-R gốc, bỏ các tầng trên `layer` và LayerNorm cuối."""
    from transformers import Wav2Vec2Model

    enc = Wav2Vec2Model.from_pretrained(str(xlsr), local_files_only=True).float()
    enc.encoder.layers = enc.encoder.layers[:layer]
    enc.encoder.layer_norm = torch.nn.Identity()
    return enc.requires_grad_(False).to(device).eval()


@torch.no_grad()
def layer18(enc, utts: list[fm.Utt], hp: dict, profile: dict):
    """(câu, h tầng 18 đã LayerNorm, vector gộp, (đầu khung, cuối khung))."""
    pool = fm.DirectMDHead(hidden=enc.config.hidden_size).to(next(enc.parameters()).device).pool
    for batch in fm.cut(utts, profile["micro_seconds"]):
        hs, _, _, samples = fm.encode(enc, batch, hp["layer"], profile["dtype"])
        for u, h, n in zip(batch, hs, samples, strict=True):
            seg = fm.segments(u, n, len(h), enc.config).to(h.device)
            yield u, F.layer_norm(h, h.shape[-1:]), pool(h, seg), fm.frame_times(n, len(h), enc.config)


def train_teachers(data: dict, enc, hp: dict, profile: dict, device: str, smoke: bool) -> dict:
    """seed -> {dual, directmd: mô hình; dual_art, directmd_art: calibration M4}."""
    train, val = data["labelled_train"], data["labelled_val"]
    h, z, times = {}, {}, {}
    for u, x, pooled, t in layer18(enc, train + val, hp, profile):
        h[u.sample_id], z[u.sample_id], times[u.sample_id] = x, pooled, t
    scored = [u for u in train if u.phone]  # câu không có alignment chỉ dùng cho CTC
    m2 = {u.sample_id: m2_record(u) for u in scored}
    folds = fm.abl.speaker_folds([{"speaker": u.speaker_id} for u in train], FOLDS)
    out = {}
    for seed in SEEDS:
        dual, md = {}, {}
        for held in folds:
            fit = [u for u in train if u.speaker_id not in held]
            ctc = fit_ctc_head(fit, val, h, seed, hp, data)
            mdd = fm.fit_mdd(fit, z, seed, hp, device, data)
            for u in (u for u in scored if u.speaker_id in held):
                s = u.sample_id
                dual[s] = m4_scores(u, m2[s], h[s], ctc, times[s])[0]
                md[s] = -fm.mdd_scores(mdd, u, z[s])
        out[seed] = {"dual": fit_ctc_head(train, val, h, seed, hp, data),
                     "directmd": fm.fit_mdd(train, z, seed, hp, device, data),
                     "dual_art": calibrate(scored, [dual[u.sample_id] for u in scored], seed, smoke),
                     "directmd_art": calibrate(scored, [md[u.sample_id] for u in scored], seed, smoke)}
        for k in ("dual_art", "directmd_art"):
            a = out[seed][k]
            print(f"teacher seed {seed} {k}: {a.method}, ROC-AUC out-of-fold "
                  f"{a.metrics['in_sample']['roc_auc_of_score']:.3f}", flush=True)  # fmt: skip
    return out


def run_teacher(data: dict, xlsr: Path, zero_vn, hp: dict, profile: dict, device: str,
                smoke: bool) -> tuple[list[dict], dict]:  # fmt: skip
    """(hàng TEACHER_FIELDS, nội dung teacher_calibration.json). `zero_vn(seed)` trả Wav2Vec2ForCTC."""
    enc = frozen_encoder(xlsr, hp["layer"], device)
    teachers = train_teachers(data, enc, hp, profile, device, smoke)
    utts = [u for u in data["hanu_train"] + data["hanu_cal"] if u.phone]  # HANU-Test không bao giờ được teacher chấm
    m2 = {u.sample_id: m2_record(u) for u in utts}
    heard: dict[str, list[list[str]]] = {u.sample_id: [] for u in utts}
    scored: dict[str, np.ndarray] = {}
    check = [u for u in data["labelled_val"] if u.phone]  # có nhãn người: đo độ đúng của nhãn giả
    m2 |= {u.sample_id: m2_record(u) for u in check}
    todo = utts + check
    for k, (u, x, z, times) in enumerate(layer18(enc, todo, hp, profile), 1):
        per_seed = []
        for t in teachers.values():
            _, p_dual, unc_dual = m4_scores(u, m2[u.sample_id], x, t["dual"], times, t["dual_art"])
            v = [t["directmd_art"].verdict(p, -float(s)) for p, s in
                 zip(u.phone, fm.mdd_scores(t["directmd"], u, z), strict=True)]  # fmt: skip
            per_seed.append([p_dual, [r.p_error for r in v], unc_dual,
                             [r.verdict == "uncertain" for r in v]])  # fmt: skip
        scored[u.sample_id] = np.asarray(per_seed, float)  # [seed, 4, âm vị]
        if k % 1000 == 0 or k == len(todo):
            print(f"teacher chấm: {k}/{len(todo)} câu", flush=True)
    del enc
    for seed in SEEDS:
        st = fm.Student(zero_vn(seed)).to(device)
        for u, _, hyp in fm.features(st, utts, hp, profile["dtype"], profile["micro_seconds"]):
            gold = {r.phone_index: DELETED if r.label == "deletion" else r.realized_phone
                    for r in bench.perceived_gold(u.sample_id, u.speaker_id, m2[u.sample_id],
                                                  [fm.I2P[i] for i in hyp], Counter())}  # fmt: skip
            heard[u.sample_id].append([gold[int(i)] for i in u.index])
        del st
    rows = []
    for u in utts:
        p_dual, p_md, unc, naive, filtered = combine(scored[u.sample_id])
        said = [Counter(c).most_common(1)[0][0] for c in zip(*heard[u.sample_id], strict=True)]
        for i, p in enumerate(u.phone):
            rows.append({
                "sample_id": u.sample_id, "set": u.set, "speaker_id": u.speaker_id,
                "phone_index": int(u.index[i]), "phone": p,
                "p_dual": None if np.isnan(p_dual[i]) else float(p_dual[i]),
                "p_directmd": float(p_md[i]), "dual_uncertain": int(unc[0][i]),
                "directmd_uncertain": int(unc[1][i]), "heard": said[i],
                "pseudo_naive": int(naive[i]),
                "pseudo_filtered": None if np.isnan(filtered[i]) else int(filtered[i]),
            })  # fmt: skip
    calib = {str(s): {k: t[k].to_dict() for k in ("dual_art", "directmd_art")}
             for s, t in teachers.items()}  # fmt: skip
    return rows, {"artifacts": calib, "stats": teacher_stats(rows),
                  "val_check": val_check(check, scored)}


def combine(a: np.ndarray) -> tuple:
    """[seed, 4, âm vị] -> (p_dual, p_directmd, uncertain [2, âm vị], naive, filtered)."""
    p_dual, p_md = a[:, 0].mean(0), a[:, 1].mean(0)
    unc = a[:, 2:].sum(0) * 2 > len(a)  # đa số seed; Dual-Path không chấm được cũng là uncertain
    unc[0] |= np.isnan(p_dual)
    return (p_dual, p_md, unc, *pseudo_labels(p_dual, p_md, *unc))


def val_check(utts: list[fm.Utt], scored: dict[str, np.ndarray]) -> dict:
    """Nhãn giả so với nhãn người trên labelled_val: số âm vị và tỷ lệ đúng của từng loại nhãn."""
    y = np.concatenate([u.y for u in utts])
    naive, filtered = (np.concatenate(c) for c in zip(*(combine(scored[u.sample_id])[3:] for u in utts),
                                                      strict=True))  # fmt: skip
    out = {}
    for name, label in (("naive", naive), ("filtered", filtered)):
        for v, kind in ((0, "correct"), (1, "error")):
            m = (label == v) & np.isfinite(y)
            out[f"{name}_{kind}"] = {"n": int(m.sum()), "precision": float((y[m] == v).mean()) if m.any() else None}
    return out


def teacher_stats(rows: list[dict]) -> dict:
    out = {}
    for s in ("hanu_train", "hanu_cal"):
        r = [x for x in rows if x["set"] == s]
        n = max(len(r), 1)
        both = [x for x in r if x["p_dual"] is not None]
        out[s] = {
            "phones": len(r),
            "uncertain_rate": sum(x["dual_uncertain"] or x["directmd_uncertain"] for x in r) / n,
            "teacher_agreement": sum((x["p_dual"] >= 0.5) == (x["p_directmd"] >= 0.5)
                                     for x in both) / max(len(both), 1),
            "naive_error": sum(x["pseudo_naive"] for x in r),
            "filtered_correct": sum(x["pseudo_filtered"] == 0 for x in r),
            "filtered_error": sum(x["pseudo_filtered"] == 1 for x in r),
        }  # fmt: skip
    return out
