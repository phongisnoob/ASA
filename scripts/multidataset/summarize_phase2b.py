"""v3 Step 2B summary: Zero-VN-Train over seeds and VN-Adapted LOSO PER from per JSONs.

    python scripts/multidataset/summarize_phase2b.py docs/reports/.../phase2 --out .../phase2b.json

Zero-VN-Train `espeak_seed_<s>_per.json`: the epoch with the lowest non-VN dev PER.
VN-Adapted `vn_espeak_s<s>_f<k>_l<lambda>_per.json`: per fold and seed, lambda and epoch are picked
by the dev PER of the fold's training speakers (validation rows); the held-out speaker's S/D/I/N
are pooled over the 4 folds. Each lambda is also reported on its own (epoch still picked on dev).
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HELD_OUT = {1: "HQTV", 2: "PNV", 3: "THV", 4: "TLV"}
SEEDS = (42, 52, 62)
LAMBDAS = ("0.1", "1.0")
SETS = ("eval600", "eval466")


def best_epoch(result: dict) -> tuple[str, dict]:
    return min(result["epochs"].items(), key=lambda kv: (kv[1]["dev_per"], int(kv[0])))


def pooled(rows: list[dict]) -> dict:
    s, d, i, n = (sum(r[k] for r in rows) for k in ("S", "D", "I", "N"))
    return {"per": 100 * (s + d + i) / n, "S": s, "D": d, "I": i, "N": n}


def mean_sd(values: list[float]) -> dict:
    return {"mean": statistics.mean(values), "sd": statistics.pstdev(values), "values": values}


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    def load(name: str) -> dict:
        return json.loads((args.folder / f"{name}_per.json").read_text(encoding="utf-8"))

    out: dict = {"zero_vn": {}, "vn_adapted": {}}
    for seed in SEEDS:
        epoch, row = best_epoch(load(f"espeak_seed_{seed}"))
        out["zero_vn"][seed] = {"epoch": int(epoch)} | {
            k: row[k]["per"] for k in ("eval600", "eval466", "epadb_dev", "epadb_test")
        } | {f"{k}_by_speaker": {s: v["per"] for s, v in row[f"{k}_by_speaker"].items()}
             for k in SETS}  # fmt: skip
    for choice in ("dev_selected", *LAMBDAS):
        per_seed: dict = {}
        for seed in SEEDS:
            folds: dict[str, list[dict]] = {k: [] for k in SETS}
            picked: dict = {}
            for fold, spk in HELD_OUT.items():
                candidates = [
                    (lam, *best_epoch(load(f"vn_espeak_s{seed}_f{fold}_l{lam}")))
                    for lam in (LAMBDAS if choice == "dev_selected" else (choice,))
                ]
                lam, epoch, row = min(candidates, key=lambda c: (c[2]["dev_per"], c[0]))
                picked[fold] = {"lambda": lam, "epoch": int(epoch), "dev_per": row["dev_per"]}
                for k in SETS:
                    folds[k].append(row[f"{k}_by_speaker"][spk])
            per_seed[seed] = {"picked": picked} | {k: pooled(folds[k]) for k in SETS} | {
                f"{k}_by_speaker": {HELD_OUT[f]: r["per"] for f, r in enumerate(folds[k], 1)}
                for k in SETS
            }  # fmt: skip
        out["vn_adapted"][choice] = {
            "seeds": per_seed,
            **{k: mean_sd([per_seed[s][k]["per"] for s in SEEDS]) for k in SETS},
        }
    out["zero_vn_mean"] = {
        k: mean_sd([out["zero_vn"][s][k] for s in SEEDS])
        for k in ("eval600", "eval466", "epadb_dev", "epadb_test")
    }
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in SETS:
        z, v = out["zero_vn_mean"][k], out["vn_adapted"]["dev_selected"][k]
        print(
            f"{k}: Zero-VN {z['mean']:.2f}±{z['sd']:.2f}  VN-Adapted {v['mean']:.2f}±{v['sd']:.2f}"
        )


if __name__ == "__main__":
    main()
