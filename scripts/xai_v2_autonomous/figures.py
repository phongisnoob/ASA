"""Figures and one table file, only from results/xai_faithfulness_v2_autonomous/<part>/*.json.

python -m scripts.xai_v2_autonomous.figures --part fresh
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.xai_v2.phase1_report import GRID, INK, MUTED, STYLE, table
from scripts.xai_v2_autonomous import provenance as pv

DOCS = pv.REPO / "docs/reports/xai_faithfulness_v2_autonomous"
KIND = {"directmd": ("DirectMD", "#257de0"), "linear_l18": ("7c19bf8", "#f47230")}
FILLS = {"room_a": ("Room noise", "#257de0"), "room_b": ("Room noise, other piece", "#f47230"),
         "pink": ("Pink noise", "#00b894"), "zero": ("Digital silence", "#f2a600")}  # fmt: skip
REGION = {"target": "Target phone", "near": "Near speech (100 ms)", "far": "Far speech",
          "silence": "Silence"}  # fmt: skip


def mark(ax, y: float, r: dict, color: str, ms: float = 7) -> None:
    if r.get("mean") is None:
        return
    if "ci95" in r:
        ax.plot(r["ci95"], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
    ax.plot(r["mean"], y, "o", ms=ms, color=color, mec="white", mew=1.2, zorder=4)


def lines(ax, names: list[str]) -> None:
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def legend(fig, names: dict) -> None:
    dots = [plt.Line2D([], [], marker="o", ls="", ms=7, color=c, label=n)
            for n, c in names.values()]  # fmt: skip
    fig.legend(handles=dots, loc="outside upper right", ncols=len(names), frameon=False)


def title(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=10)


def fig_text(r: dict):
    names = {"phone": "Phone name only", "text": "Phone and neighbours, no audio",
             "linear_l18": "7c19bf8", "text+linear_l18": "Text + 7c19bf8",
             "directmd": "DirectMD", "text+directmd": "Text + DirectMD",
             "retrained/background": "Retrained: hears background only",
             "retrained/context_audio": "Retrained: hears other speech only",
             "retrained/target_audio": "Retrained: hears target phone only",
             "retrained/everything": "Retrained: hears everything"}  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    lines(ax, list(names.values()))
    ax.axvline(0.5, color=MUTED, lw=1)
    for y, n in enumerate(names):
        mark(ax, y, r["scores"][n]["within_phone"], "#257de0")
    ax.set_xlabel("AUC among cases of the same phone (0.5 = no information), 95% interval")
    count = len(r["eligible_speakers"])
    title(fig, f"What a table of neighbouring phones knows, and what audio adds ({count} speakers)")
    return fig


def fig_regions(r: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained", sharey=True)
    for ax, (kind, (name, _)) in zip(axes, KIND.items(), strict=True):
        lines(ax, list(REGION.values()))
        ax.axvline(0, color=MUTED, lw=1)
        for k, (fill, (_, color)) in enumerate(FILLS.items()):
            for y, g in enumerate(REGION):
                mark(ax, y + 0.18 * (k - 1.5), r["detectors"][kind]["fills"][fill]["shapley"][g],
                     color, 6)  # fmt: skip
        ax.set_title(name)
        ax.set_xlabel("Shapley share of logit(error) - logit(correct)")
    legend(fig, FILLS)
    title(fig, "What tells an error from a correct reading")
    return fig


def fig_crossover(r: dict):
    rows = {"Intact recordings, wrong - right": ("difference_of_intact_recordings",),
            "Donor wrong - donor right": ("donor_effect", "all"),
            "  at equal text score": ("K2_at_equal_text",),
            "  joints that pass the panel": ("donor_effect", "valid_joints"),
            "  same kind of neighbours": ("donor_effect", "same_kind_of_neighbours"),
            "  hard cuts": ("donor_effect", "hard_cut"),
            "Recipient wrong - recipient right": ("recipient_effect", "all"),
            "Control: own audio put back": ("controls", "own audio", "change"),
            "Control: swap elsewhere": ("controls", "elsewhere", "change"),
            "Control: another phone put in": ("controls", "other phone", "change")}  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    lines(ax, list(rows))
    ax.axvline(0, color=MUTED, lw=1)
    for dy, (kind, (_, color)) in zip((-0.15, 0.15), KIND.items(), strict=True):
        for y, path in enumerate(rows.values()):
            v = r["detectors"][kind]
            for p in path:
                v = v[p]
            mark(ax, y + dy, v, color)
    ax.set_xlabel("Change of the error logit (95% interval over speakers)")
    legend(fig, KIND)
    title(fig, "Same phone, same speaker, audio swapped")
    return fig


def fig_planted(r: dict):
    methods = {"removal_shapley": ("Removal, Shapley", "#257de0"),
               "ig_room_absolute": ("IG, noise baseline", "#f47230"),
               "ig_zero_absolute": ("IG, zero baseline", "#00b894")}  # fmt: skip
    fig, ax = plt.subplots(figsize=(7.5, 3.4), layout="constrained")
    lines(ax, [f"{n} (head AUC {r['regions'][g]['learned_auc']:.2f})" for g, n in REGION.items()])
    ax.axvline(r["chance"], color=MUTED, lw=1)
    ax.annotate("chance", (r["chance"], -0.42), color=MUTED, fontsize=8, ha="left", va="center",
                xytext=(3, 0), textcoords="offset points")  # fmt: skip
    for k, (m, (_, color)) in enumerate(methods.items()):
        for y, g in enumerate(REGION):
            mark(ax, y + 0.2 * (k - 1), r["regions"][g]["found"][m] | {"ci95": [np.nan] * 2}, color)
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("Share of recordings where the method points to the region with the planted tone")
    legend(fig, methods)
    title(fig, "Known cause")
    return fig


def fig_corruption(r: dict):
    names = [c for c in r["detectors"]["directmd"] if c != "clean"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 9), layout="constrained", sharey=True)
    what = {"within_phone": "AUC, same phone", "errors_missed": "Errors missed",
            "correct_flagged": "Correct phones flagged"}  # fmt: skip
    for ax, (m, label) in zip(axes, what.items(), strict=True):
        lines(ax, names)
        ax.axvline(0, color=MUTED, lw=1)
        for dy, (kind, (_, color)) in zip((-0.17, 0.17), KIND.items(), strict=True):
            for y, c in enumerate(names):
                mark(ax, y + dy, r["detectors"][kind][c][m], color, 5)
        ax.set_xlabel(f"{label}: change")
    legend(fig, KIND)
    title(fig, f"Against the clean recording, {r['speakers']} speakers")
    return fig


def fig_abstention(r: dict):
    names = {"margin": ("Distance to threshold", "#257de0"),
             "base": ("+ mild noise and text", "#f47230"),
             "base+removal": ("+ removal of regions", "#00b894")}  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained", sharey=True)
    for ax, (kind, (name, _)) in zip(axes, KIND.items(), strict=True):
        c = r["detectors"][kind]["curves"]
        for p, (_, color) in names.items():
            ax.plot(c["coverage"], c[p], color=color, lw=2)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(name)
        ax.set_xlabel("Share of phones answered")
    axes[0].set_ylabel("Wrong among the answered")
    axes[0].set_ylim(bottom=0)
    legend(fig, names)
    title(fig, "Abstention")
    return fig


def cell(r: dict, digits: int = 3) -> str:
    if r.get("mean") is None:
        return "-"
    x = f"{r['mean']:.{digits}f}"
    return x + (f" [{r['ci95'][0]:.{digits}f}; {r['ci95'][1]:.{digits}f}]" if "ci95" in r else "")


def tables(got: dict) -> str:
    out = ["Sinh tự động bởi `scripts/xai_v2_autonomous/figures.py`, không sửa tay. Ngoặc vuông: "
           "khoảng t 95% theo người nói.\n"]  # fmt: skip
    if r := got.get("tests"):
        label = "khẳng định" if r["status"] == "confirmatory" else "thăm dò"
        out += [f"## Tám phép thử ({label})\n", table(
            ["Phép thử", "Giá trị", "Người", "p", "p sau Holm", "Kết luận", "Ở cùng mức lời câu"],
            [[k, cell(v, 4), v["n_speakers"], *("-" if v[q] is None else f"{v[q]:.2g}"
                                                for q in ("p", "p_holm")), v["verdict"],
              cell(r["at_equal_text"].get(k, {}))] for k, v in r["tests"].items()])]  # fmt: skip
    if r := got.get("text_and_audio"):
        out += ["## Lời câu và âm thanh\n", table(["Điểm", "AUC", "AUC trong cùng âm"], [
            [k, cell(v["auc"]), cell(v["within_phone"])] for k, v in r["scores"].items()])]
        out += [table(["Hiệu AUC trong cùng âm", "Giá trị"], [
            [k, cell(v)] for k, v in r["other_gains"].items()])]  # fmt: skip
        for kind, v in r["audio_beyond_text"].items():
            out += [table([f"{KIND[kind][0]}: thêm vào lời câu", "Mức tăng", "Người", "Âm"], [
                [k, cell(x), x["n_speakers"], x.get("phones", "-")]
                for k, x in v.items() if "mean" in x])]  # fmt: skip
    if r := got.get("coalitions"):
        out.append(f"## Bỏ vùng ({r['pairs']} cặp, {r['speakers']} người)\n")
        for kind, (name, _) in KIND.items():
            f = r["detectors"][kind]["fills"]
            rows = [["đủ âm thanh", *(cell(v["difference_full"], 2) for v in f.values())],
                    ["không còn gì", *(cell(v["difference_nothing_left"], 2) for v in f.values())]]
            rows += [[f"Shapley: {g}", *(cell(v["shapley"][g], 2) for v in f.values())]
                     for g in REGION]  # fmt: skip
            rows += [[k, *(cell(v[k], 2) for v in f.values())] for k in (
                "target_alone", "context_alone", "lost_without_target", "lost_without_context",
                "interaction_target_context")]  # fmt: skip
            out.append(table([name, *f], rows))
    if r := got.get("corruption"):
        out.append(f"## Nhiễu và kênh ({r['speakers']} người, {r['phones']} âm)\n")
        keys = ("auc", "within_phone", "errors_missed", "correct_flagged", "mean_logit")
        for kind, (name, _) in KIND.items():
            out.append(table([f"{name}: đổi so với bản sạch", *keys], [
                [c, *(cell(v[m]) for m in keys)] for c, v in r["detectors"][kind].items()]))
    if r := got.get("abstention"):
        out.append("## Im lặng\n")
        for kind, (name, _) in KIND.items():
            v = r["detectors"][kind]
            out.append(table([f"{name}: AUGRC", "Giá trị"], [
                *([k, cell(x, 4)] for k, x in v["augrc"].items()),
                *([k, cell(v[k], 4)] for k in ("augrc_of_a_perfect_ranking",
                                               "augrc_of_a_random_ranking")),
                *([k, cell(x, 4)] for k, x in v["changes"].items())]))  # fmt: skip
    return "\n".join(out)


FIGURES = {"text_and_audio": fig_text, "coalitions": fig_regions, "crossover": fig_crossover,
           "planted": fig_planted, "corruption": fig_corruption,
           "abstention": fig_abstention}  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("test", "fresh"), required=True)
    o = p.parse_args()
    got = {f.stem: json.loads(f.read_text(encoding="utf-8"))
           for f in sorted((pv.RESULTS / o.part).glob("*.json"))}  # fmt: skip
    (DOCS / "figures").mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE | {"text.color": INK}):
        for name, draw in FIGURES.items():
            if name in got:
                fig = draw(got[name])
                fig.savefig(DOCS / f"figures/{o.part}_{name}.png")
                plt.close(fig)
                print(name)
    text = f"# Bảng số liệu, nhóm `{o.part}`\n\n" + tables(got)
    (DOCS / f"tables_{o.part}.md").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
