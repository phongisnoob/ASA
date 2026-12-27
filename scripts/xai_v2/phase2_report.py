"""Figures, tables and manifest of Phase 2, only from the files in results/.../phase_2.

python -m scripts.xai_v2.phase2_report
"""

from __future__ import annotations

import hashlib
import json

import matplotlib.pyplot as plt

from scripts.xai_v2.phase0_baseline import OUT, git, write_json
from scripts.xai_v2.phase1_report import CORPUS, DOCS, KIND, STYLE, cell, interval, rows, table
from scripts.xai_v2.phase2_tokens import GROUPS

RESULTS = OUT / "phase_2"
JUDGE = {"wav2vec2": ("wav2vec2-espeak", "#257de0"), "allosaurus": ("Allosaurus", "#f47230")}
GROUP = {"vowel": "Vowels", "fricative": "Fricatives", "stop": "Stops", "other": "Others"}
MUTED = "#666666"
P3_ROWS = {
    "P3": "Same energy removed (P3)",
    "P3_if_energies_are_close": "Same, only regions of similar energy",
    "whole_regions": "Both regions removed completely",
}


def dots(fig, names: dict) -> None:
    marks = [plt.Line2D([], [], marker="o", ls="", ms=8, color=c, label=n)
             for n, c in names.values()]  # fmt: skip
    fig.legend(handles=marks, loc="outside upper right", ncols=2, frameon=False)


def fig_judges(r: dict):
    fig, ax = plt.subplots(figsize=(7, 2.9), layout="constrained")
    for i, g in enumerate(GROUPS):
        for j, (name, (_, color)) in enumerate(JUDGE.items()):
            v = r["judges"][name][f"all/{g}"]
            interval(ax, i - 0.14 + 0.28 * j, {"mean": v["balanced_accuracy"],
                                               "t_ci95": v["ci95"]}, color)  # fmt: skip
    low = r["pass_if"]["ci95_low"]
    ax.axvline(low, color=MUTED, lw=1, ls="--")
    ax.annotate("the whole interval must lie to the right", (low, -0.42), xytext=(4, 0),
                textcoords="offset points", fontsize=8, color=MUTED, va="center")  # fmt: skip
    ax.axvline(0.5, color=MUTED, lw=1)
    ax.annotate("guessing", (0.5, -0.42), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=MUTED, va="center")  # fmt: skip
    rows(ax, [GROUP[g] for g in GROUPS])
    ax.set_xlim(0.48, 0.92)
    ax.set_xlabel("Balanced accuracy against human labels (95% interval over speakers)")
    dots(fig, JUDGE)
    return fig


def fig_bands(r: dict):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained", sharey=True, sharex=True)
    for ax, (c, title) in zip(axes, CORPUS.items(), strict=True):
        for i, k in enumerate(P3_ROWS):
            for j, (kind, (_, color)) in enumerate(KIND.items()):
                y = i - 0.14 + 0.28 * j
                interval(ax, y, r["corpora"][c]["models"][kind][k], color)
        rows(ax, list(P3_ROWS.values()))
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title)
    fig.supxlabel("|Change of the logit|, characteristic minus control region (95% t interval)",
                  fontsize=9, color=MUTED)  # fmt: skip
    dots(fig, KIND)
    return fig


def fig_profile(r: dict, edges: list[float]):
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.8), layout="constrained", sharex=True, sharey=True)
    where = {
        "target": "In the target phone",
        "near": "Within 100 ms",
        "far": "Rest of the utterance",
    }
    middle = [f"{(a * b) ** 0.5 / 1000 if a else b / 2000:.1f}"
              for a, b in zip(edges, edges[1:], strict=False)]  # fmt: skip
    for line, (c, corpus) in zip(axes, CORPUS.items(), strict=True):
        for ax, (w, title) in zip(line, where.items(), strict=True):
            for kind, (_, color) in KIND.items():
                y = r["corpora"][c]["models"][kind]["abs_change_whole_band"]["all"][w]
                ax.plot(range(len(y)), y, color=color, lw=2, marker="o", ms=5)
            ax.set_title(f"{corpus}: {title.lower()}", fontsize=8.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_axisbelow(True)
            ax.set_xticks(range(len(middle)), middle)
        line[0].set_ylabel("Mean |change of logit|")
    axes[0, 0].set_ylim(bottom=0)  # the axes share it; set after the last line is drawn
    fig.supxlabel("Removed band, centre in kHz", fontsize=9, color=MUTED)
    dots(fig, KIND)
    return fig


def tables(judges: dict, bands: dict) -> str:
    out = ["# Phase 2: bảng số", "", "Sinh bằng `python -m scripts.xai_v2.phase2_report`.", ""]
    out += ["## Giám khảo so với nhãn người", ""]
    body = []
    for name, (label, _) in JUDGE.items():
        for k, v in judges["judges"][name].items():
            mid = v["median_speaker"]
            body.append([label, k, str(v["n_correct"]), str(v["n_error"]),
                         f"{v['balanced_accuracy']:.3f} [{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}]",
                         "–" if mid is None else f"{mid:.3f}",
                         "đạt" if v["passes"] else "không"])  # fmt: skip
    out += [table(["Giám khảo", "Bộ / nhóm", "Âm đúng", "Âm lỗi", "Độ chính xác cân bằng",
                   "Trung vị người nói", "Kết quả"], body), ""]  # fmt: skip
    names = {"P3": "P3", "whole_regions": "Bỏ hết cả hai dải",
             "P3_if_energies_are_close": "P3, chỉ âm có hai dải chênh dưới 2 lần"}  # fmt: skip
    out += ["## P3: thay đổi logit, dải đặc trưng trừ dải đối chứng", ""]
    body = []
    for c, title in CORPUS.items():
        for kind, (label, _) in KIND.items():
            m = bands["corpora"][c]["models"][kind]
            body += [[title, label, names[k], str(m[k]["n_utterances"]), cell(m[k])] for k in names]
            for part, title2 in (("P3_by_group", "P3"), ("whole_regions_by_group", "Bỏ hết"),
                                 ("P3_by_label", "P3")):  # fmt: skip
                body += [[title, label, f"{title2}: {g}", str(v["n_utterances"]), cell(v)]
                         for g, v in m[part].items()]  # fmt: skip
    out += [table(["Bộ", "Hệ", "Đại lượng", "Câu", "Trung bình [KTC 95%]"], body), ""]
    return "\n".join(out)


def main() -> None:
    names = ("judges_natural", "bands", "bands_design")
    judges, bands, design = (
        json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8")) for n in names
    )
    figures = DOCS / "figures"
    with plt.rc_context(STYLE):
        made = {"judges": fig_judges(judges), "bands": fig_bands(bands),
                "band_profile": fig_profile(bands, design["band_edges_hz"])}  # fmt: skip
        for name, fig in made.items():
            fig.savefig(figures / f"phase_2_{name}.png")
            plt.close(fig)
    (DOCS / "phase_2_tables.md").write_text(tables(judges, bands), encoding="utf-8", newline="\n")
    files = [*sorted(p for p in RESULTS.iterdir() if "manifest" not in p.name),
             DOCS / "phase_2_tables.md", *sorted(figures.glob("phase_2_*.png"))]  # fmt: skip
    write_json(RESULTS / "phase_2_manifest.json", {
        "phase": 2, "code_commit": git("rev-parse", "HEAD").strip(),
        "uncommitted_files": git("status", "--porcelain").splitlines(),
        "status": {"P1_P2_phone_replacement": "BLOCKED: no judge passed the entrance check",
                   "P3_bands": "done, no conclusion about acoustic cues",
                   "validation_by_people": "not done"},
        "judges": {"wav2vec2": "facebook/wav2vec2-lv-60-espeak-cv-ft",
                   "allosaurus": "allosaurus 1.0.2, uni2005"},
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    })  # fmt: skip


if __name__ == "__main__":
    main()
