"""Phase 1: the target sample fixed by phase_1_plan.md, and the counts the plan is based on.

python scripts/xai_v2/phase1_sample.py --data-root D:/Project/ASA-platform

Reads labels, alignments and the v1 cache. Runs no model. Writes phase_1/planning.json, which holds
counts and a hash of the sample, not utterance ids.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.xai_v2.phase0_baseline import OUT, REPO, context, frozen_runner, git, write_json

# feat/paper2-xai-v4-controls; its deep results were known when the plan was written
REFERENCE = "374233d660f67b4ce6efc18788768e3ead35efa6"
REFERENCE_DEEP = "docs/reports/xai_audit/results/paper2_v2_deep.csv"
SEED = 20261227
PER_SPEAKER = 10
N_PRIMARY = 7  # size of the Holm family in the plan


def draw_sample(utts, seen: set[str]) -> list[tuple[str, str, int, int]]:
    """(speaker, utterance, position of a mispronounced phone, position of a correct phone):
    PER_SPEAKER utterances per speaker (all, if fewer are left), uniformly among those that hold
    both kinds of phone and are not in `seen`; then one phone of each kind, uniformly.
    In drawing order, so the first k of a speaker are a random subset too."""
    pool = defaultdict(list)
    for u in sorted(utts, key=lambda u: u.sid):
        scored = [i for i, p in sorted(u.phones.items())
                  if np.isfinite(p["linear_l18"]["log_margin"])]  # fmt: skip
        wrong = [i for i in scored if u.phones[i]["label"] != "correct"]
        right = [i for i in scored if u.phones[i]["label"] == "correct"]
        if wrong and right and u.sid not in seen:
            pool[u.speaker].append((u.sid, wrong, right))
    out = []
    for k, speaker in enumerate(sorted(pool)):
        rng = np.random.default_rng([SEED, k])
        n = len(pool[speaker])
        for j in rng.choice(n, min(PER_SPEAKER, n), replace=False):
            sid, wrong, right = pool[speaker][j]
            out.append((speaker, sid, int(rng.choice(wrong)), int(rng.choice(right))))
    return out


def reference_rows() -> list[dict]:
    return list(csv.DictReader(git("show", f"{REFERENCE}:{REFERENCE_DEEP}").splitlines()))


def seen_utterances(ctx: dict, corpus: str, reference: list[dict]) -> set[str]:
    return {t["utt"].sid for t in ctx["targets"][corpus]} | {
        r["sample_id"] for r in reference if r["corpus"] == corpus
    }


def sample_hash(sample) -> str:
    return hashlib.sha256("\n".join(":".join(map(str, r)) for r in sample).encode()).hexdigest()


def movable(rows: list[tuple[str, str, bool]]) -> dict:
    """How much a permutation of the labels inside speaker x phone cells can change."""
    cells = defaultdict(list)
    for speaker, phone, wrong in rows:
        cells[speaker, phone].append(wrong)
    mixed = [c for c in cells.values() if 0 < sum(c) < len(c)]
    # a random permutation gives a phone the other label with probability 2 p (1 - p)
    changed = sum(2 * sum(c) * (len(c) - sum(c)) / len(c) for c in cells.values())
    return {"phones": len(rows), "errors": sum(w for *_, w in rows), "cells": len(cells),
            "phones_in_mixed_cells": sum(map(len, mixed)),
            "errors_in_mixed_cells": sum(map(sum, mixed)),
            "expected_share_of_labels_changed": changed / len(rows)}  # fmt: skip


def detectable_effect(n: int, alpha: float, power: float = 0.8) -> float:
    """Smallest mean / SD between speakers that a two-sided one-sample t test finds."""
    from scipy.optimize import brentq
    from scipy.stats import nct, t

    crit = t.ppf(1 - alpha / 2, n - 1)
    return float(brentq(lambda d: nct.sf(crit, n - 1, d * n**0.5) - power, 0.01, 50))


def v1_agreement(rd, ctx, corpus: str) -> dict:
    """What v1's maps already show: |IG| rank agreement between the two baselines, and between two
    targets of one utterance."""
    from scipy.stats import spearmanr

    out = {}
    for m in rd.MODELS:
        by_speaker, by_utt, delta = defaultdict(list), defaultdict(list), []
        for t in ctx["targets"][corpus]:
            r = ctx["deep"].data[f"{rd.target_key(t)}:{m}"]
            zero, pink = (np.abs(np.array(r["attr"][k])) for k in ("ig_zero", "ig_pink"))
            by_speaker[t["utt"].speaker].append(float(spearmanr(zero, pink).statistic))
            by_utt[t["utt"].sid].append(zero)
            delta += [abs(i["f_x"] - i["f_baseline"]) for i in r["ig_info"].values()]
        means = [np.mean(v) for v in by_speaker.values()]
        pairs = [float(spearmanr(*v[:2]).statistic) for v in by_utt.values() if len(v) > 1]
        out[m] = {"zero_vs_pink_mean_of_speakers": float(np.mean(means)),
                  "zero_vs_pink_sd_between_speakers": float(np.std(means, ddof=1)),
                  "two_targets_n_pairs": len(pairs), "two_targets_mean": float(np.mean(pairs)),
                  "n_maps": len(delta), "n_delta_below_0.1": int((np.array(delta) < 0.1).sum()),
                  "delta_median": float(np.median(delta))}  # fmt: skip
    return out


def reinitialised(rows: list[dict], corpus: str, speaker: dict[str, str]) -> dict:
    """The reference branch: rank agreement of |IG| with the original map after the head, or the
    head and the top 4 encoder layers, got fresh weights. Mean over speakers."""
    last = {"directmd_s42": ("whole_head", "encoder_17_15"),
            "linear_s42": ("ctc_head", "encoder_17_15")}  # fmt: skip
    out: dict = {}
    for m, stages in last.items():
        out[m] = {}
        for name, stage in zip(("head", "head_and_top_4_layers"), stages, strict=True):
            by = defaultdict(list)
            for r in rows:
                if r["corpus"] == corpus and r["model"] == m and r[f"rho_ig__{stage}"]:
                    by[speaker[r["sample_id"]]].append(float(r[f"rho_ig__{stage}"]))
            out[m][name] = {"n": sum(map(len, by.values())),
                            "mean": float(np.mean([np.mean(v) for v in by.values()]))}  # fmt: skip
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    p.add_argument("--data-root", type=Path, required=True)
    root = p.parse_args().data_root.resolve()
    rd = frozen_runner(root, REPO / ".tmp/xai_v2/phase1_sample")
    ctx, _ = context(rd, root, rd.CACHE)
    import ablate_single_encoder as ab

    for name in ("VN_GOLD", "VN_M2", "EPADB_M2", "MANIFEST"):
        setattr(ab, name, root / getattr(ab, name).relative_to(ab.REPO))

    reference = reference_rows()
    res: dict = {
        "reference_commit": REFERENCE,
        "seed": SEED,
        "max_utterances_per_speaker": PER_SPEAKER,
        "corpora": {},
    }
    for corpus in rd.CORPORA:
        seen = seen_utterances(ctx, corpus, reference)
        sample = draw_sample(ctx["utts"][corpus], seen)
        n_speakers = len({r[0] for r in sample})
        labels = {u.sid: u.phones for u in ctx["utts"][corpus]}
        res["corpora"][corpus] = {
            "speakers": n_speakers, "utterances": len(sample), "targets": 2 * len(sample),
            "utterances_of_each_speaker": sorted(Counter(r[0] for r in sample).values()),
            "excluded_as_seen": len(seen), "sample_sha256": sample_hash(sample),
            "error_types": Counter(labels[s][i]["label"] for _, s, i, _ in sample),
            "smallest_two_sided_sign_flip_p": 2 / 2**n_speakers,
            "detectable_mean_over_sd_unadjusted": detectable_effect(n_speakers, 0.05),
            "detectable_mean_over_sd_holm_first_step":
                detectable_effect(n_speakers, 0.05 / N_PRIMARY),
            "v1_agreement": v1_agreement(rd, ctx, corpus),
            "reference_reinitialised": reinitialised(
                reference, corpus, {u.sid: u.speaker for u in ctx["utts"][corpus]}),
        }  # fmt: skip

    def rows(utts):
        out = []
        for u in utts:
            phone = {iv.phone_index: iv.canonical_target_phone for iv in u["m2"].phone_intervals}
            out += [(u["speaker"], phone[i], lab != "correct") for i, lab in u["gold"]
                    if phone.get(i)]  # fmt: skip
        return out

    vn = rows(ab.load_vn())
    res["label_permutation"] = {
        "note": "training partitions, before phones without a feature frame are dropped",
        "epadb": movable(rows(ab.load_epadb("m4_calibration_dev"))),
        **{f"l2arctic_without_{s}": movable([r for r in vn if r[0] != s]) for s in rd.VN},
    }
    write_json(OUT / "phase_1/planning.json", res)


if __name__ == "__main__":
    main()
