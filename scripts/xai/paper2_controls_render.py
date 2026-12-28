"""Figure 5 of the Paper 2 audit (protocol section 9), from results/paper2_v4.json only."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.xai import paper2_audit as p2
from scripts.xai import run_xai_demo as v1
from scripts.xai.paper2_render import CORPUS, GRID, INK, INK2, WIDTH, style

RESULTS = p2.OUT / "results/paper2_v4.json"
COLOR = {"l2arctic": "#257de0", "epadb": "#f47230"}
LADDER = {"public": "Public,\nuntouched", "headonly": "Frozen,\nhead trained",
          "fullft": "Fully\nfine-tuned"}  # fmt: skip
SYSTEMS = LADDER | {"linear": "7c19bf8", "clean1": "DirectMDHead"}
ARMS = {"clean3": "Clean ×3 (control)", "pink": "+ pink", "babble": "+ babble",
        "multi": "+ both"}  # fmt: skip


def load() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8"))


def dots(ax, names: dict, cell, scale=1.0, hollow=False, shift=0.0) -> None:
    """One dot with its 95% CI per row and corpus; cell(corpus, key) -> {point, ci95}."""
    for c, corpus in enumerate(v1.CORPORA):
        for row, key in enumerate(names):
            v = cell(corpus, key)
            y = row + (c - 0.5) * 0.36 + shift
            ax.plot([scale * x for x in v["ci95"]], [y, y], color=COLOR[corpus], lw=1.3, zorder=2)
            ax.plot(scale * v["point"], y, "os"[c], ms=4.5, color=COLOR[corpus],
                    mfc="white" if hollow else COLOR[corpus], zorder=3)  # fmt: skip
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def figure(d: dict, path: Path) -> None:
    from matplotlib.lines import Line2D

    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.2))
    pop, fil = d["population"], d["fills"]
    dots(axes[0], LADDER, lambda c, k: pop[c]["families"][k]["babble_10"]["loss"])
    axes[0].set_title("(a) Same encoder,\nthree stages")
    axes[0].set_xlabel("ROC-AUC lost,\nbabble 10 dB")
    for fill, shift in (("natural", -0.07), ("pink", 0.07)):
        dots(axes[1], SYSTEMS, lambda c, k, f=fill: fil[c]["families"][k][f]["matched_wins"],
             100, fill == "pink", shift)  # fmt: skip
    axes[1].axvline(50, color=INK2, lw=0.8, ls="--")
    axes[1].set_title("(b) Equal-length far\nwindow beats target")
    axes[1].set_xlabel("Windows (%),\n50 = no preference")
    dots(axes[2], {k: v for k, v in ARMS.items() if k != "clean3"},
         lambda c, k: pop[c]["contrasts"][f"auc_{k}_vs_clean3"]["babble_10"])
    axes[2].axvline(0, color=INK2, lw=0.8)
    axes[2].set_title("(c) DirectMDHead,\nnoise training")
    axes[2].set_xlabel("ROC-AUC gained,\nbabble 10 dB")
    handles = [Line2D([], [], color=COLOR[c], marker="os"[k], ms=4.5, lw=1.3, label=CORPUS[c])
               for k, c in enumerate(v1.CORPORA)]  # fmt: skip
    handles += [Line2D([], [], color=INK, marker="o", ms=4.5, lw=0, label="natural-speech fill"),
                Line2D([], [], color=INK, marker="o", ms=4.5, lw=0, mfc="white",
                       label="pink-noise fill (b)")]  # fmt: skip
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.8)
    fig.legend(handles=handles, loc="lower center", ncols=4, frameon=False, columnspacing=1.4)
    v1.save(fig, path)
