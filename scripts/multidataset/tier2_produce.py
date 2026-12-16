"""Produce rescore-format rows (phones.csv, per_counts.csv, gaps.csv) from M3 posteriors (tier 2).

One `Utterance` = M2 record + annotated (perceived) phones + where its M3 posteriors come from:
a layer-18 feature cache scored by a frozen linear head (7c19bf8-style checkpoints), or a log-prob
array exported by a fine-tuned encoder (Colab). Gold is the minimum-edit alignment of M2's target
phones to the perceived phones (run_m4_benchmarks.perceived_gold, the external-benchmark rule).
Each head is analysed by M4 with its own OP1/OP2 calibration artifacts.

Rows written per (head seed, OP):
  phones.csv   score_eval600.py columns + p_error (calibrated error probability) and
               peak_log_margin (M4 evidence), for the speed-bias audit
  per_counts   greedy-CTC S/D/I/N against the perceived phones, silences stripped
  gaps.csv     every inter-phone gap: y (gold insertion), score = peak log-odds feature,
               flag = the aligned greedy decode has an extra phone there (reference scorer, nothing
               fitted), features x (for the insertion combiners of confirm_insertions_multil1.py)
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "scripts/multidataset"), str(REPO / "modules/m3/src"),
                str(REPO / "modules/m4/src")]  # fmt: skip
import run_m4_benchmarks as bench  # noqa: E402
import tier2_metrics as tm  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.export import export_m4  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.detection.insertion_scorer import (  # noqa: E402
    FEATURES,
    AlignedPhone,
    gap_features,
    gaps_of,
)

REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
FRAME_STEP, FRAME_WIN = 0.02, 0.025


@dataclass
class Utterance:
    sample_id: str
    speaker: str
    l1: str
    m2: object
    phones: list[str]  # perceived (annotated) phones
    audio_path: str
    audio_sha256: str
    features: Path | None = None  # layer-18 cache (.npz with features, frame_start/end_seconds)


def linear_head_probs(state: dict, features: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame posteriors of a frozen-encoder linear CTC head (normalize_hidden_states=True)."""
    import torch
    import torch.nn.functional as F

    assert state["config"]["model"].get("normalize_hidden_states") is True
    w, b = state["head"]["weight"].float(), state["head"]["bias"].float()
    with np.load(features, allow_pickle=False) as v:
        x = torch.from_numpy(np.ascontiguousarray(v["features"], dtype=np.float32))
        starts, ends = np.asarray(v["frame_start_seconds"]), np.asarray(v["frame_end_seconds"])
    with torch.inference_mode():
        probs = torch.softmax(F.linear(F.layer_norm(x, x.shape[-1:]), w, b), dim=-1).numpy()
    return probs, starts, ends


def training_speakers(state: dict) -> set[str]:
    """Speaker ids (prefix of the sample id) of every train/validation row of a checkpoint."""
    ids = set(state.get("train_sample_ids", [])) | set(state.get("validation_sample_ids", []))
    return {i.split("_")[0] for i in ids}


def aligned_phones(m2) -> list[AlignedPhone]:
    p2i = bench.M3_INVENTORY.phone_to_id
    return [AlignedPhone(iv.phone_index, p2i.get(iv.canonical_target_phone or ""), iv.start_time,
                         iv.end_time, iv.word_index)
            for iv in m2.phone_intervals
            if iv.phone_index is not None and iv.start_time is not None
            and iv.end_time is not None]  # fmt: skip


def gold_insertions(u: Utterance) -> dict[int, set[str]]:
    """Perceived insertions anchored after the last target phone (score_insertions_v3 rule)."""
    out: dict[int, set[str]] = defaultdict(set)
    last = -1
    for op in bench.align_sequences(bench.targets_of(u.m2), bench.decoded_of(u.phones),
                                    bench.SEQ_CFG):  # fmt: skip
        if op.target is not None:
            last = op.target.phone_index
        if op.op == "insertion" and op.decoded is not None:
            out[last].add(op.decoded.phone)
    return out


def aligned_decode_insertions(u: Utterance, probs: np.ndarray) -> dict[int, str]:
    ids = greedy_decode(np.log(np.clip(probs, 1e-12, 1)), bench.M3_INVENTORY.blank_id)[0]
    phones = [bench.M3_INVENTORY.id_to_phone[i] for i in ids]
    out: dict[int, str] = {}
    last = -1
    for op in bench.align_sequences(bench.targets_of(u.m2), bench.decoded_of(phones),
                                    bench.SEQ_CFG):  # fmt: skip
        if op.target is not None:
            last = op.target.phone_index
        if op.op == "insertion" and op.decoded is not None:
            out.setdefault(last, op.decoded.phone)
    return out


def gap_rows(u: Utterance, probs: np.ndarray, starts: np.ndarray, ends: np.ndarray,
             seed: int) -> list[dict]:  # fmt: skip
    centres, duration = (starts + ends) / 2, float(ends[-1]) if len(ends) else 0.0
    seq = aligned_decode_insertions(u, probs)
    gold = gold_insertions(u)
    i2p = bench.M3_INVENTORY.id_to_phone
    k = FEATURES.index("log_odds")
    rows = []
    for gap in gaps_of(aligned_phones(u.m2), duration):
        x, cls = gap_features(probs, centres, gap, bench.M3_INVENTORY.blank_id)
        hit = gap.after_phone_index in seq
        pred = seq[gap.after_phone_index] if hit else (None if cls is None else i2p.get(cls))
        real = gold.get(gap.after_phone_index, set())
        rows.append({"speaker_id": u.speaker, "l1": u.l1, "seed": seed, "sample_id": u.sample_id,
                     "gap": gap.after_phone_index, "y": int(bool(real)),
                     "realized": "|".join(sorted(real)), "predicted": pred or "",
                     "score": float(x[k]), "flag": int(hit), "decided": 1,
                     "x": json.dumps([float(v) for v in x] + [float(hit)])})  # fmt: skip
    return rows


def score_heads(
    utts: list[Utterance],
    heads: list[dict],
    work: Path,
    probs_of=None,
    with_gaps: bool = True,
) -> dict[str, list[dict]]:
    """Rows for every head. A head: {"seed", "sha", "artifacts": {OP: artifact}, "state" or
    "npz"/"temperature", "provenance": {...}, "speaker_scope": str | None}. `probs_of(head, utt)`
    overrides how posteriors are obtained (default: linear head on the utterance's features)."""
    phones, per, gaps = [], [], []
    counts: Counter[str] = Counter()
    for head in heads:
        seed = head["seed"]
        recs, raw = {}, {}
        for u in utts:
            if probs_of is not None:
                probs, starts, ends = probs_of(head, u)
            else:
                assert u.features is not None, u.sample_id
                probs, starts, ends = linear_head_probs(head["state"], u.features)
            paths = export_m4(
                u.sample_id, u.speaker, Path(u.audio_path), 16000, probs, starts, ends,
                bench.M3_INVENTORY, work / f"m3_{head.get('name', 'head')}_{seed}",
                str(head.get("model_id", "asa-m3-xls-r-ctc")), REVISION,
                {"canonical_audio_sha256": u.audio_sha256, "canonical_audio_path": u.audio_path,
                 "m2_sample_id": u.sample_id,
                 "frame_centers_seconds": ((starts + ends) / 2).tolist()},
                {"checkpoint_sha256": head["sha"], **head.get("provenance", {}),
                 "hidden_state_layer": 18, "resolved_model_revision": REVISION},
            )  # fmt: skip
            recs[u.sample_id] = load_m3(paths[0], paths[1], bench.CFG, bench.INVENTORY)
            hyp = [bench.M3_INVENTORY.id_to_phone[i] for i in greedy_decode(
                np.log(np.clip(probs, 1e-12, 1)), bench.M3_INVENTORY.blank_id)[0]]  # fmt: skip
            s, d, i, n = tm.per_counts(u.phones, hyp)
            per.append({"speaker_id": u.speaker, "seed": seed, "sample_id": u.sample_id,
                        "S": s, "D": d, "I": i, "N": n})  # fmt: skip
            if with_gaps:
                gaps += gap_rows(u, probs, starts, ends, seed)
            raw[u.sample_id] = probs
        for op, artifact in head["artifacts"].items():
            for u in utts:
                res = bench.analyze_loaded(u.m2, recs[u.sample_id], bench.CFG, bench.INVENTORY,
                                           artifact)  # fmt: skip
                index = {pr["phone_index"]: pr for pr in res["phone_results"]}
                for g in bench.perceived_gold(u.sample_id, u.speaker, u.m2, u.phones, counts):
                    pr = index.get(g.phone_index)
                    ev = (pr or {}).get("evidence") or {}
                    phones.append({
                        "speaker_id": u.speaker, "l1": u.l1, "seed": seed, "op": op,
                        "sample_id": u.sample_id, "phone_index": g.phone_index,
                        "target_phone": g.target_phone, "label": g.label,
                        "realized_phone": g.realized_phone or "",
                        "log_margin": "" if not pr or pr.get("log_margin") is None
                        else pr["log_margin"],
                        "peak_log_margin": "" if ev.get("peak_log_margin") is None
                        else ev["peak_log_margin"],
                        "duration": "" if not pr or pr.get("duration") is None else pr["duration"],
                        "frames_used": "" if not pr or pr.get("frames_used") is None
                        else pr["frames_used"],
                        "decision": "missing_prediction" if pr is None else pr["decision"],
                        "predicted_phone": "" if pr is None
                        else pr.get("predicted_phone_hypothesis") or "",
                        "p_error": "" if not pr or pr.get("calibrated_error_probability") is None
                        else pr["calibrated_error_probability"],
                    })  # fmt: skip
        print(f"scored head seed {seed} ({len(utts)} utterances)", flush=True)
    return {"phones": phones, "per_counts": per, "gaps": gaps}
