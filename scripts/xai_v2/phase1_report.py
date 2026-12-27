"""Figures, tables and manifest of Phase 1, only from the files that `phase1_run aggregate` wrote.

python -m scripts.xai_v2.phase1_report

It computes no statistic: every number is read from results/xai_faithfulness_v2/phase_1. It was
written before any Phase 1 result existed. The text of phase_1_report.md is written by hand.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.xai_v2.phase0_baseline import OUT, REPO, git, write_json

RESULTS, DOCS = OUT / "phase_1", REPO / "docs/reports/xai_faithfulness_v2"
FILES = ("confirmatory.json", "attribution_stability.json", "sanity_randomization.json",
         "label_randomization.json", "baseline_comparison.csv", "recheck.json")  # fmt: skip
KIND = {"directmd": ("DirectMDHead", "#257de0"), "linear_l18": ("7c19bf8", "#f47230")}
CORPUS = {"epadb": "EpaDB", "l2arctic": "L2-ARCTIC (Vietnamese)"}
TESTS = {"H1": "H1  other baseline", "H2": "H2  small edits", "H4": "H4  permuted labels",
         "H3": "H3  randomised model"}  # fmt: skip
EDITS = {"noise_30db": "Noise, 30 dB", "silence_swap": "Silence replaced",
         "shift_100ms": "100 ms shift"}  # fmt: skip
BASELINES = {"zero": "Silence", "pink": "Pink noise", "matched": "Own background",
             "context": "Context kept", "pink_free": "Pink, free norm."}  # fmt: skip
STAGES = {
    "cascade_head": "Head", "cascade_top": "Head + layers 15-18",
    "random_s1": "Head + all layers, seed 1", "random_s2": "Head + all layers, seed 2",
    "random_s3": "Head + all layers, seed 3", "random_hf": "Head + all layers, library init.",
    "cascade_cnn": "Everything, also the CNN", "only_top": "Only layers 15-18",
    "only_low": "Only layers 1-14", "only_position": "Only position and projection",
    "only_cnn": "Only the CNN",
}  # fmt: skip
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STYLE = {"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
         "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
         "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False,
         "axes.titlesize": 10, "axes.titlelocation": "left", "savefig.dpi": 200}  # fmt: skip


def interval(ax, y: float, r: dict, color: str) -> None:
    """Mean and t interval over speakers; nothing where the results file has only counts."""
    if "mean" in r:
        ax.plot(r["t_ci95"], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
        ax.plot(r["mean"], y, "o", ms=8, color=color, mec="white", mew=1.5, zorder=4)
    else:
        ax.annotate("too few utterances", (0.02, y), xycoords=("axes fraction", "data"),
                    va="center", color=MUTED, fontsize=8)  # fmt: skip


def legend(fig) -> None:
    dots = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=n) for n, c in KIND.values()]
    fig.legend(handles=dots, loc="outside upper right", ncols=2, frameon=False)


def rows(ax, labels: list[str]) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_confirmatory(tests: dict):
    r = tests["corpora"]["epadb"]["all_maps"]
    fig, axes = plt.subplots(2, 1, figsize=(7, 4.2), layout="constrained", height_ratios=(3, 1.2))
    panels = ((axes[0], ("H1", "H2", "H4"), "Difference in Spearman correlation (95% t interval)"),
              (axes[1], ("H3",), "log2 ratio of attribution near the target phone"))  # fmt: skip
    for ax, names, label in panels:
        rows(ax, [TESTS[n] for n in names])
        ax.axvline(0, color=MUTED, lw=1)
        for y, n in enumerate(names):
            for dy, (kind, (_, color)) in zip((-0.17, 0.17), KIND.items(), strict=True):
                if (one := r.get(f"{n}/{kind}")) is None:
                    continue  # H4 exists for DirectMDHead only
                if one.get("result") == "withheld_label_null_failed":
                    ax.annotate("withheld: label control failed", (0.02, y + dy), va="center",
                                xycoords=("axes fraction", "data"), color=MUTED)  # fmt: skip
                    continue
                if "speaker_means" in one:
                    ax.plot(one["speaker_means"], [y + dy] * len(one["speaker_means"]), "o", ms=4,
                            color=color, alpha=0.35, mew=0)  # fmt: skip
                interval(ax, y + dy, one, color)
        ax.set_xlabel(label)
    fig.suptitle("Confirmatory tests, EpaDB (small dots: speakers)",
                 x=0.01, ha="left", fontsize=10)  # fmt: skip
    legend(fig)
    return fig


def fig_stability(stable: dict, tests: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharex=True, sharey=True)
    rng = np.random.default_rng(0)  # only the vertical jitter of the dots
    for ax, corpus in zip(axes, CORPUS, strict=True):
        rows(ax, list(EDITS.values()))
        for dy, (kind, (_, color)) in zip((-0.2, 0.2), KIND.items(), strict=True):
            ref = tests["corpora"][corpus]["reference_two_phones_of_one_utterance"][kind]
            if "mean" in ref:
                ax.axvline(ref["mean"], color=color, lw=1.5, ls=(0, (4, 3)))
            for y, edit in enumerate(EDITS):
                per = stable["corpora"][corpus][kind][edit]["spearman_abs_per_target"].values()
                v = np.array([x for x in per if x is not None])
                ax.plot(v, y + dy + rng.uniform(-0.13, 0.13, len(v)), "o", ms=3, color=color,
                        alpha=0.3, mew=0)  # fmt: skip
                if len(v):
                    ax.plot([np.median(v)] * 2, [y + dy - 0.17, y + dy + 0.17], color=INK, lw=2)
        ax.set_title(CORPUS[corpus])
        ax.set_xlabel("Spearman |IG|, original and edited audio")
    fig.suptitle("One dot per phone, black: median, dashed: two phones of one utterance",
                 x=0.01, ha="left", fontsize=10)  # fmt: skip
    legend(fig)
    return fig


def fig_baselines(table: list[dict]):
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4), layout="constrained")
    n = list(BASELINES)
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#257de0"])
    for row, corpus in zip(axes, CORPUS, strict=True):
        for ax, (kind, (name, _)) in zip(row, KIND.items(), strict=True):
            m = np.full((len(n), len(n)), np.nan)
            for r in table:
                if (r["corpus"], r["model"], r["metric"]) == (corpus, kind, "spearman_abs"):
                    i, j = sorted((n.index(r["baseline_a"]), n.index(r["baseline_b"])))
                    m[j, i] = float(r["mean"]) if r["mean"] else np.nan
            ax.imshow(m, cmap=blues, vmin=0, vmax=1)
            for (j, i), v in np.ndenumerate(m):
                if np.isfinite(v):
                    ax.text(i, j, f"{v:.2f}", ha="center", va="center", color=INK)
            names = list(BASELINES.values())
            ax.set_xticks(range(len(n) - 1), names[:-1], rotation=30, ha="right")
            ax.set_yticks(range(1, len(n)), names[1:])
            ax.set_xlim(-0.5, len(n) - 1.5)
            ax.set_ylim(len(n) - 0.5, 0.5)
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(length=0)
            ax.set_title(f"{CORPUS[corpus]}, {name}")
    fig.suptitle("Spearman |IG| between baselines, mean over speakers",
                 x=0.01, ha="left", fontsize=10)  # fmt: skip
    return fig


def fig_randomisation(sanity: dict):
    fig, ax = plt.subplots(figsize=(7.5, 5.2), layout="constrained")
    names = {**STAGES, "shifted": "Control: map shifted in time"}
    rows(ax, list(names.values()))
    for dy, (kind, (_, color)) in zip((-0.17, 0.17), KIND.items(), strict=True):
        models = sanity["corpora"]["epadb"][kind]["models"]
        for y, name in enumerate(names):
            r = (models["control_shifted_map"] if name == "shifted"
                 else models[name]["similarity"]["spearman_abs"])  # fmt: skip
            interval(ax, y + dy, r, color)
    for edge in (6.5, 10.5):  # cascade | single parts | control
        ax.axhline(edge, color=MUTED, lw=0.8)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("Spearman |IG|, trained and randomised model (95% t interval over speakers)")
    fig.suptitle("Re-initialised parts, EpaDB", x=0.01, ha="left", fontsize=10)
    legend(fig)
    return fig


def cell(r: dict) -> str:
    if "mean" not in r:
        return "-"
    lo, hi = r["t_ci95"]
    return f"{r['mean']:.3f} [{lo:.3f}; {hi:.3f}]"


def table(head: list[str], body: list[list]) -> str:
    lines = [head, ["---"] * len(head), *body]
    return "\n".join("| " + " | ".join(map(str, x)) + " |" for x in lines) + "\n"


def tables(tests: dict, sanity: dict, labels: dict, faith: dict | None) -> str:
    """The tests, controls, map quality and faithfulness. Other values are in the JSON files."""
    out = ["# Phase 1: bảng số liệu\n", "Sinh tự động bởi `scripts/xai_v2/phase1_report.py`, không "
           "sửa tay. Ngoặc vuông là khoảng t 95% theo người nói.\n"]  # fmt: skip
    groups = (("mọi bản đồ", "all_maps"), ("bỏ ca có cờ", "without_flagged_maps"))
    for corpus, c in tests["corpora"].items():
        out.append(f"## {CORPUS[corpus]}: H1–H4 ({c['role']})\n")
        out.append(table(
            ["Phép", "Ca", "Trung bình", "p Holm", "Kết quả", "Câu", "Người nói", "Bỏ"],
            [[k, name, cell(r), "-" if r.get("p_holm") is None else f"{r['p_holm']:.4f}",
              r.get("result", "-"),
              *(r.get(x, 0) for x in ("n_utterances", "n_speakers", "n_undefined"))]
             for name, group in groups for k, r in c[group].items()]))  # fmt: skip
        out.append(f"## {CORPUS[corpus]}: head học nhãn thật và nhãn hoán vị\n")
        auc = ("within_speaker_phone_auc", "within_phone_auc")
        out.append(table(["Head", "AUC trong ô người nói × âm", "AUC trong từng âm"],
                         [[h, *(f"{r[a]:.3f}" for a in auc)]
                          for h, r in labels[corpus]["heads"].items()]))  # fmt: skip
        out.append(f"Trung bình các hoán vị: {labels[corpus]['permuted_mean']:.3f}; "
                   f"đạt mức null: {labels[corpus]['null_as_expected']}.\n")  # fmt: skip
        if controls := labels[corpus].get("controls_on_subset"):
            out.append(table(["Đối chứng của H4", "Spearman"],
                             [[k, cell(r)] for k, r in controls.items()]))  # fmt: skip
        for kind, (name, _) in KIND.items():
            s = sanity["corpora"][corpus][kind]
            if controls := s["models"]["h1_h2_of_a_random_model"]:
                out.append(f"### {name}: H1, H2 trên mẫu phụ, model đã học và model ngẫu nhiên\n")
                out.append(table(["Phép / model", "Trung bình"],
                                 [[k, cell(r)] for k, r in controls.items()]))  # fmt: skip
            out.append(f"### {name}: chất lượng bản đồ\n")
            out.append(table(["Bản đồ", "Số", "ok", "low_delta", "not_converged"], [
                [k, *(q.get(x, 0) for x in ("maps", "ok", "low_delta", "not_converged"))]
                for k, q in s["map_quality"].items()]))  # fmt: skip
            if faith:
                out.append(f"### {name}: Comprehensiveness (cao hơn là tốt), Sufficiency (thấp hơn "
                           "là tốt)\n")  # fmt: skip
                keys = ("ig", "occlusion", "shifted", "ig_minus_occlusion", "ig_minus_shifted")
                out.append(table(["Metric", *keys], [[k, *(cell(r[x]) for x in keys)]
                                 for k, r in faith[corpus][kind].items()]))  # fmt: skip
    return "\n".join(out)


def main(results: Path = RESULTS, docs: Path = DOCS) -> None:
    if missing := [f for f in FILES if not (results / f).is_file()]:
        raise SystemExit(f"Run the aggregate step first; missing: {missing}")

    def load(name: str) -> dict:
        return json.loads((results / name).read_text(encoding="utf-8"))

    tests, stable, sanity, labels = (load(f) for f in FILES[:4])
    faith = load("faithfulness.json") if (results / "faithfulness.json").is_file() else None
    with (results / "baseline_comparison.csv").open(encoding="utf-8", newline="") as f:
        baselines = list(csv.DictReader(f))
    figures = docs / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, fig in {
            "phase_1_confirmatory": fig_confirmatory(tests),
            "phase_1_stability": fig_stability(stable, tests),
            "phase_1_baselines": fig_baselines(baselines),
            "phase_1_randomisation": fig_randomisation(sanity),
        }.items():
            fig.savefig(figures / f"{name}.png")
            plt.close(fig)
    text = tables(tests, sanity, labels, faith)
    (docs / "phase_1_tables.md").write_text(text, encoding="utf-8", newline="\n")
    made = [*sorted(p for p in results.iterdir() if p.is_file() and "manifest" not in p.name),
            *sorted(figures.glob("phase_1_*.png")), docs / "phase_1_tables.md"]  # fmt: skip
    write_json(results / "phase_1_manifest.json", {
        "phase": 1, "code_commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_files": git("status", "--porcelain").splitlines(),
        "maps_fingerprint": load("recheck.json")["maps_fingerprint"],
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in made}})  # fmt: skip


if __name__ == "__main__":
    main()
