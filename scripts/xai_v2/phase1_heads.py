"""Phase 1, Task 4: DirectMD heads trained from scratch on true and on permuted labels (CPU).

Plan: phase_1_plan.md, section 7. Labels are permuted in the training partition only, inside each
speaker x canonical phone cell; the test partition is never touched.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.xai_v2.phase0_baseline import write_json

TRUE_SEEDS = (42, 52, 62, 72, 82)
PERMUTATIONS = (1, 2, 3, 4, 5)
HEADS = tuple([f"true_s{s}" for s in TRUE_SEEDS] + [f"perm_{k}" for k in PERMUTATIONS])
# the same permuted labels as perm_k with another training seed: how alike the maps of two heads are
# when only the seed differs and the labels carry no information
AGAIN_HEADS = ("again_1", "again_2", "again_3")
MAPPED_HEADS = ("true_s42", "true_s52", "true_s62", "perm_1", "perm_2", "perm_3")  # with IG maps
PERMUTATION_SEED = 20261227
# As on the reference branch. The number of CPU threads changes the rounding, and training amplifies
# it: with 4 threads the EpaDB head of seed 42 moves by 0.72 logits on average, 4.7 at most.
THREADS = 6
REFERENCE_SEEDS = (42, 52, 62)  # trained on the reference branch too


def permuted_labels(examples: list[dict], k: int) -> list[np.ndarray]:
    """The y of every utterance after permutation k inside speaker x phone cells."""
    cells: dict = defaultdict(list)
    for n, u in enumerate(examples):
        for j, phone in enumerate(u["phone_name"]):
            cells[u["speaker"], phone].append((n, j))
    out = [u["y"].copy() for u in examples]
    rng = np.random.default_rng([PERMUTATION_SEED, k])
    for cell in sorted(cells):
        places = cells[cell]
        for (n, j), source in zip(places, rng.permutation(len(places)), strict=True):
            a, b = places[source]
            out[n][j] = examples[a]["y"][b]
    return out


def train_pooled(examples: list[tuple], seed: int, epochs: int = 8):
    """From paper2_controls.py at the reference commit: ablate_single_encoder.train_md on pooled
    inputs, with the same draws and the same updates. examples: (pooled, phone ids, y)."""
    import torch

    from asa_m3.single_encoder import DirectMDHead, bce_loss

    torch.manual_seed(seed)
    rng = random.Random(seed)
    head = DirectMDHead(hidden=examples[0][0].shape[1] // 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    ys = torch.cat([y for _, _, y in examples]).numpy()
    pos_weight = float((len(ys) - ys.sum()) / max(ys.sum(), 1))
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        head.train()
        for i in order:
            z, phone, y = examples[i]
            loss = bce_loss(_logits(head, z, phone), y, pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return head.eval()


def _logits(head, z, phone):
    import torch

    return head.mlp(torch.cat([z, head.phone(phone)], -1)).squeeze(-1)


def pooled(examples: list[dict]) -> list[tuple]:
    """The pooling has no trained weights, so it is done once for all heads."""
    import torch

    from asa_m3.single_encoder import DirectMDHead

    pooler = DirectMDHead(hidden=examples[0]["x"].shape[1]).requires_grad_(False)
    return [(pooler.pool(torch.from_numpy(u["x"]), torch.from_numpy(u["seg"])),
             torch.from_numpy(u["phone"]), torch.from_numpy(u["y"])) for u in examples]  # fmt: skip


def train_one(name: str, train: list[dict], train_pooled_: list[tuple]):
    import torch

    kind, _, number = name.partition("_")
    if kind == "true":
        return train_pooled(train_pooled_, int(number[1:]))
    ys = permuted_labels(train, int(number))
    return train_pooled(
        [(z, p, torch.from_numpy(y)) for (z, p, _), y in zip(train_pooled_, ys, strict=True)],
        int(number) + (100 if kind == "again" else 0),
    )


def load_examples(rd, root: Path) -> dict[str, list[dict]]:
    """{"l2arctic", "epadb_dev", "epadb_test"} -> md_examples with the stored layer-18 features."""
    import ablate_single_encoder as ab

    def move(p: Path) -> Path:
        return root / p.relative_to(ab.REPO)

    for name in ("VN_GOLD", "VN_M2", "EPADB_M2", "MANIFEST", "EPADB_FEATS"):
        setattr(ab, name, move(getattr(ab, name)))
    ab.VN_FEATS = tuple(move(p) for p in ab.VN_FEATS)
    return {"l2arctic": ab.md_examples(ab.load_vn()),
            "epadb_dev": ab.md_examples(ab.load_epadb("m4_calibration_dev")),
            "epadb_test": ab.md_examples(ab.load_epadb("test_epadb"))}  # fmt: skip


def partition(data: dict[str, list[dict]], fold: str) -> tuple[list[dict], list[dict]]:
    """(train, test) of a fold as in v1, checked to share no speaker."""
    if fold == "epadb":
        train, test = data["epadb_dev"], data["epadb_test"]
    else:
        train = [u for u in data["l2arctic"] if u["speaker"] != fold]
        test = [u for u in data["l2arctic"] if u["speaker"] == fold]
    if not train or not test or {u["speaker"] for u in train} & {u["speaker"] for u in test}:
        raise RuntimeError(f"{fold}: empty partition or a speaker on both sides")
    return train, test


def run_heads(rd, root: Path, out: Path, folds: tuple[str, ...],
              names=(*HEADS, *AGAIN_HEADS)) -> None:  # fmt: skip
    import torch

    from asa_m3.single_encoder import DirectMDHead

    torch.set_num_threads(THREADS)
    data = load_examples(rd, root)
    out.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        train, test = partition(data, fold)
        z_train, z_test = pooled(train), pooled(test)
        for name in names:
            path = out / f"{fold}_{name}.pt"
            if path.is_file():
                continue
            head = train_one(name, train, z_train)
            with torch.inference_mode():
                logits = torch.cat([_logits(head, z, p) for z, p, _ in z_test])
            torch.save({
                "state_dict": head.state_dict(), "logits": logits,
                "y": torch.cat([y for *_, y in z_test]),
                "phone": [p for u in test for p in u["phone_name"]],
                "speaker": [u["speaker"] for u in test for _ in u["rows"]],
            }, path.with_suffix(".tmp"))  # fmt: skip
            path.with_suffix(".tmp").replace(path)
            print("head", fold, name, flush=True)
        gaps = {}
        for seed in REFERENCE_SEEDS:
            ref = DirectMDHead(hidden=test[0]["x"].shape[1]).eval()
            path = root / f".tmp/xai_v4/heads/{fold}_clean1_s{seed}.pt"
            ref.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            with torch.inference_mode():
                want = torch.cat([_logits(ref, z, p) for z, p, _ in z_test])
            got = torch.load(out / f"{fold}_true_s{seed}.pt", weights_only=True)["logits"]
            gaps[f"s{seed}"] = float((got - want).abs().max())
        write_json(out / f"{fold}_vs_reference.json", {"max_abs_logit_difference": gaps})
        if not max(gaps.values()) < 0.05:
            raise SystemExit(f"{fold}: true-label heads differ from the reference branch: {gaps}")


def within_phone_auc(score, y, phone) -> tuple[float, int]:
    """ROC-AUC from pairs of an error and a correct token of the SAME phone, pooled over phones,
    and the number of pairs. 0.5 for a score that only knows how often a phone goes wrong."""
    from scipy.stats import rankdata

    score, y, phone = np.asarray(score, float), np.asarray(y, bool), np.asarray(phone)
    wins, pairs = 0.0, 0
    for p in np.unique(phone):
        s, t = score[phone == p], y[phone == p]
        n1, n0 = int(t.sum()), int((~t).sum())
        if n1 and n0:
            wins += rankdata(s)[t].sum() - n1 * (n1 + 1) / 2
            pairs += n1 * n0
    return (float(wins / pairs) if pairs else float("nan")), pairs
