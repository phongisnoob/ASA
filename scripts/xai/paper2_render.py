"""Figures 1-4 and paper2_tables.tex of the Paper 2 audit, from the result files only.

Called by render_report.py. Figure 1 also needs the v1 attribution cache in .tmp/xai.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.xai import paper2_audit as p2
from scripts.xai import run_xai_demo as v1

KEYS = ("directmd_s42", "linear_s42", "zerovn_s42")
NAME = {"directmd_s42": "DirectMDHead", "linear_s42": "7c19bf8", "zerovn_s42": "Zero-VN"}
FROZEN = {"directmd_s42": "frozen", "linear_s42": "frozen CTC", "zerovn_s42": "full fine-tuned"}
CORPUS = {"l2arctic": "L2-ARCTIC (VN)", "epadb": "EpaDB"}
COLOR = {"directmd_s42": "#257de0", "linear_s42": "#f47230", "zerovn_s42": "#00b894"}
MARK = {"directmd_s42": "o", "linear_s42": "s", "zerovn_s42": "^"}
INK, INK2, GRID, RED = "#191919", "#666666", "#e7e7e7", "#dc3c3d"
BANDS = ("0–1", "1–2", "2–4", "4–8")
SHORT = dict(zip(p2.LABELS, ("Correct", "Subst.", "Deletion"), strict=True))
WIDTH = 7.16  # inches, IEEE two-column text width: fonts print at their nominal size


def load() -> dict:
    return json.loads((p2.OUT / "results/paper2_v2_summary.json").read_text(encoding="utf-8"))


def figure_values(d: dict) -> dict:
    """The R_TC (|delta logit| scale) that figures 4 and table 3 show."""
    return {"r_tc": {c: {k: d["deep"][c][k]["all"]["r_tc"]["point"] for k in KEYS}
                     for c in v1.CORPORA}}  # fmt: skip


# ---- figures -------------------------------------------------------------------------------------


def style():
    plt = v1.style()
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8,
                         "axes.linewidth": 0.6, "axes.titlepad": 5})  # fmt: skip
    return plt


def tidy(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def legend(fig, extra=(), y=0.0):
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=COLOR[k], marker=MARK[k], ms=5, lw=2,
                      label=f"{NAME[k]} ({FROZEN[k]})") for k in KEYS]  # fmt: skip
    handles += [*extra, Line2D([], [], color=INK, lw=1, label="95% CI")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncols=3,
               frameon=False, columnspacing=1.4, handlelength=1.8)  # fmt: skip


def grouped(ax, cells: list[list[dict]], labels, scale=1.0, control=None, offset=0.27):
    """One group per label; cells[model][group]; control = same shape, drawn as a white diamond."""
    for m, key in enumerate(KEYS):
        for g, c in enumerate(cells[m]):
            if c["point"] is None:
                continue
            x = g + (m - 1) * offset
            ax.bar(x, scale * c["point"], offset - 0.04, color=COLOR[key], lw=0)
            if c["ci95"]:
                ax.plot([x, x], [scale * v for v in c["ci95"]], color=INK, lw=1)
            if control:
                ax.plot(x, scale * control[m][g]["point"], "D", ms=4, mfc="white", mec=RED, mew=1.2,
                        zorder=5)  # fmt: skip
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0)
    tidy(ax)


def figure_case(path: Path) -> None:
    args = argparse.Namespace(corpus=list(v1.CORPORA), models=list(v1.MODELS), max_samples=60,
                              limit_utts=None, device="cpu", out=p2.OUT)  # fmt: skip
    ctx = v1.make_context(args)
    case = v1.case_study(ctx)
    assert case is not None
    v1.figure_case(ctx, case, path)


def figure_bands(d: dict, path: Path) -> None:
    plt = style()
    s = d["s_bands"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.7), sharey=True)
    panels = [("deletion", "/s/ deleted"), ("substitution", "/s/ substituted (all)"),
              ("correct", "/s/ correct"), ("S_voiced", "/s/ → voiced\n(Z, ZH, D, R, N)"),
              ("S_unvoiced", "/s/ → voiceless\n(SH, T, K, CH)")]  # fmt: skip
    for ax, (kind, title) in zip(axes.flat, panels, strict=False):
        grouped(ax, [s["models"][k]["bands"][kind] for k in KEYS], BANDS)
        ax.set_title(f"{title}, n = {s['n'][kind]}", fontsize=7.8)
        ax.tick_params(labelleft=True)
    for ax in axes[:, 0]:
        ax.set_ylabel("Δ logit (original − masked)")
    for ax in (*axes[1, :2], axes[0, 2]):
        ax.set_xlabel("Masked band inside /s/ (kHz)")
    axes[1, 2].axis("off")
    axes[1, 2].text(0, 0.95, "Δ logit > 0: the band pushes\nthe score towards “error”.\n\n"
                    "Δ logit < 0: the band pushes\nit towards “correct”.\n\nL2-ARCTIC (VN).",
                    va="top", fontsize=8, color=INK, transform=axes[1, 2].transAxes)  # fmt: skip
    fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=1.2)
    legend(fig)
    v1.save(fig, path)


def figure_aggregate(d: dict, path: Path) -> None:
    from matplotlib.lines import Line2D

    plt = style()
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.9))
    deep = lambda q: [[d["deep"][c][k]["all"][q] for c in v1.CORPORA] for k in KEYS]  # noqa: E731
    n = d["meta"]["n_deep"]
    panels = [
        (f"(a) Mass_in ±40 ms (IG), n = {n} ↑", deep("mass40_ig"), deep("chance40"), 1),
        (f"(b) Silence leakage (IG), n = {n} ↓", deep("leakage_ig"), deep("chance_sil"), 1),
        (f"(c) Comprehensiveness, n = {n} ↑", deep("comprehensiveness"),
         deep("comprehensiveness_random"), 1),
        (f"(d) Sufficiency, n = {n} ↓", deep("sufficiency"), deep("sufficiency_random"), 1),
        ("(e) Flips, silence swap (%) ↓", [[d["population"][c][k]["swap_same"]["all"][
            "flip"] for c in v1.CORPORA] for k in KEYS], None, 100),
    ]  # fmt: skip
    for ax, (title, cells, control, scale) in zip(axes.flat, panels, strict=False):
        grouped(ax, cells, list(CORPUS.values()), scale, control)
        ax.set_title(title, fontsize=8)
    ax = axes[1, 1]  # three seeds where three sets of weights exist
    for g, c in enumerate(v1.CORPORA):
        x = d["population"][c]["linear_over_seeds"]["swap_same"]["all"]["flip"]
        ax.plot([g] * 3, [100 * v for v in x["per_seed"].values()], "_", ms=8, color=INK, mew=1.4,
                zorder=6)  # fmt: skip
    ax = axes[1, 2]
    for k in KEYS:
        for c, ls in zip(v1.CORPORA, ("-", (0, (3, 1.5))), strict=True):
            r = d["deep"][c][k]
            stages = r["reinit_stages"]
            x = np.linspace(0, 1, len(stages) + 1)
            y = [1.0, *(r["all"][f"rho_ig__{q}"]["point"] for q in stages)]
            ax.plot(x, y, color=COLOR[k], ls=ls, lw=1.6, marker=MARK[k], ms=4)
            ci = r["all"][f"rho_ig__{stages[-1]}"]["ci95"]
            ax.plot([1, 1], ci, color=INK, lw=1)
    ax.axhline(0.5, color=RED, lw=1, ls=":")
    ax.text(0.95, 0.52, "gate G1", color=INK2, fontsize=7, ha="right")
    ax.set_xticks([0, 1], ["trained", "+4 layers"])
    ax.set(ylim=(0, 1.05), title=f"(f) Re-init: |ρ| of IG, n = {d['meta']['n_reinit']} ↓")
    ax.title.set_fontsize(8)
    ax.text(0.5, 0.9, "solid: L2-ARCTIC\ndashed: EpaDB", fontsize=7, color=INK2,
            transform=ax.transAxes, va="top")  # fmt: skip
    tidy(ax)
    fig.tight_layout(rect=(0, 0.1, 1, 1), h_pad=1.2)
    legend(fig, [Line2D([], [], marker="D", ls="", ms=4, mfc="white", mec=RED, mew=1.2,
                        label="Chance (a, b) / random ranking (c, d)"),
                 Line2D([], [], marker="_", ls="", ms=8, color=INK, mew=1.4,
                        label="7c19bf8 seeds 42, 52, 62 (e)")])  # fmt: skip
    v1.save(fig, path)


def figure_noise(d: dict, path: Path) -> None:
    from matplotlib.lines import Line2D

    plt = style()
    fig = plt.figure(figsize=(WIDTH, 7.6))
    top = fig.add_gridspec(2, 3, left=0.085, right=0.99, top=0.945, bottom=0.515, hspace=0.42,
                           wspace=0.3)  # fmt: skip
    low = fig.add_gridspec(1, 4, left=0.085, right=0.99, top=0.375, bottom=0.165, wspace=0.42)
    metrics = (("roc_auc", "ROC-AUC", 1), ("recall", "Recall at OP2 (%)", 100),
               ("alert_disappearance", "Alerts lost (%)", 100))  # fmt: skip
    for r, c in enumerate(v1.CORPORA):
        for j, (q, title, scale) in enumerate(metrics):
            ax = fig.add_subplot(top[r, j])
            for m, k in enumerate(KEYS):
                for noise, ls in (("pink", "-"), ("babble", (0, (3, 1.5)))):
                    cells = [d["population"][c][k][x]["all"][q]
                             for x in ("clean", *(f"{noise}_{s}" for s in p2.SNRS))]  # fmt: skip
                    x = np.arange(4) + (m - 1) * 0.07 + (0.02 if noise == "babble" else -0.02)
                    ax.plot(x, [scale * v["point"] for v in cells], color=COLOR[k], ls=ls, lw=1.5,
                            marker=MARK[k], ms=3.5)  # fmt: skip
                    for xi, v in zip(x, cells, strict=True):
                        if v["ci95"]:
                            ax.plot([xi, xi], [scale * b for b in v["ci95"]], color=COLOR[k],
                                    lw=0.8, alpha=0.7)  # fmt: skip
            ax.set_xticks(range(4), ["clean", *(str(s) for s in p2.SNRS)])
            ax.set_title(f"{CORPUS[c]}: {title}", fontsize=8)
            if r == 1:
                ax.set_xlabel("Active-speech SNR (dB)")
            tidy(ax)
    for j, c in enumerate(v1.CORPORA):
        ax = fig.add_subplot(low[0, 2 * j])
        grouped(ax, [[d["deep"][c][k]["by_label"][a]["r_tc"] for a in p2.LABELS] for k in KEYS],
                [SHORT[a] for a in p2.LABELS])  # fmt: skip
        ax.axhline(1, color=RED, lw=0.9, ls=":")
        ax.set_title(f"{CORPUS[c]}:\nmedian R_TC (|Δ logit|)", fontsize=8)
        high = max(d["deep"][c][k]["by_label"][a]["r_tc"]["ci95"][1] for k in KEYS
                   for a in p2.LABELS)  # fmt: skip
        ax.set_ylim(0, np.ceil(high / 0.5 + 0.2) * 0.5)  # room above the tallest interval
        ax = fig.add_subplot(low[0, 2 * j + 1])
        grouped(ax, [[d["population"][c][k]["babble_10"][a]["flip"] for a in p2.LABELS]
                     for k in KEYS], [SHORT[a] for a in p2.LABELS], 100,
                [[d["population"][c][k]["swap_same"][a]["flip"] for a in p2.LABELS]
                 for k in KEYS])  # fmt: skip
        ax.set_title(f"{CORPUS[c]}:\nflips, babble 10 dB (%)", fontsize=8)
    fig.text(0.01, 0.975, "A. Noise added over the speech", fontsize=9, fontweight="bold")
    fig.text(0.01, 0.44, "B. By annotated error type", fontsize=9, fontweight="bold")
    legend(fig, [Line2D([], [], color=INK2, lw=1.5, label="Pink noise"),
                 Line2D([], [], color=INK2, lw=1.5, ls=(0, (3, 1.5)), label="4-talker babble"),
                 Line2D([], [], marker="D", ls="", ms=4, mfc="white", mec=RED, mew=1.2,
                        label="Flips, silence swap (B)"),
                 Line2D([], [], color=RED, lw=0.9, ls=":", label="R_TC = 1 (B)")])  # fmt: skip
    v1.save(fig, path)


# ---- tables --------------------------------------------------------------------------------------


def num(c: dict | None, digits=2, scale=1.0, sign=False, ci=True) -> str:
    if not c or c["point"] is None:
        return "--"
    f = lambda v, s=sign: f"{scale * v:{'+' if s else ''}.{digits}f}".replace("-", "$-$")  # noqa: E731
    text = f(c["point"])
    if ci and c.get("ci95"):
        text += r" {\scriptsize [" + ", ".join(f(v) for v in c["ci95"]) + "]}"
    return text


def seeds(x: dict, digits=1, scale=100.0) -> str:
    f = lambda v: f"{scale * v:.{digits}f}".replace("-", "$-$")  # noqa: E731
    return f"{f(x['mean'])}$\\pm${f(x['std'])} {{\\scriptsize [{f(x['min'])}, {f(x['max'])}]}}"


def wrap(label: str, caption: str, spec: str, body: list[str]) -> str:
    return "\n".join([r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}",
                      rf"\label{{tab:{label}}}", r"\resizebox{\textwidth}{!}{%",
                      rf"\begin{{tabular}}{{{spec}}}", r"\toprule", *body, r"\bottomrule",
                      r"\end{tabular}}", r"\end{table*}", ""])  # fmt: skip


def header(first: str, keys=KEYS) -> list[str]:
    n = len(keys)
    return [" & ".join(["", *(rf"\multicolumn{{{n}}}{{c}}{{{CORPUS[c]}}}" for c in v1.CORPORA)])
            + r" \\", rf"\cmidrule(lr){{2-{n + 1}}}\cmidrule(lr){{{n + 2}-{2 * n + 1}}}",
            " & ".join([first, *(NAME[k] for _ in v1.CORPORA for k in keys)]) + r" \\",
            r"\midrule"]  # fmt: skip


def line(name: str, cells) -> str:
    return " & ".join([name, *cells]) + r" \\"


def tables(d: dict) -> str:
    pairs = [(c, k) for c in v1.CORPORA for k in KEYS]
    pop = lambda c, k, cond, g, q: d["population"][c][k][cond][g].get(q)  # noqa: E731
    out = ["% Generated by scripts/xai/render_report.py from results/paper2_v2_summary.json.",
           "% Do not edit. Needs \\usepackage{booktabs,graphicx,amssymb}.", ""]  # fmt: skip

    # 1: silence swap
    body = header("Seed 42 [95\\% CI]")
    for name, g, q, sign in (
        ("Decisions flipped (\\%)", "all", "flip", False),
        ("Error alerts lost (\\%)", "all", "alert_disappearance", False),
        ("$\\Delta$Recall (pp)", "all", "recall_change", True),
        ("Flipped, $<$100\\,ms from silence (\\%)", "near_silence", "flip", False),
        ("Flipped, $/\\theta, \\eth/$ (\\%)", "th_dh", "flip", False),
        ("Flipped, word-final /t, d, k/ (\\%)", "final_tdk", "flip", False),
    ):
        body.append(line(name, (num(pop(c, k, "swap_same", g, q), 1, 100, sign)
                                for c, k in pairs)))  # fmt: skip
    body += [r"\midrule", r"\multicolumn{7}{l}{\textit{Three seeds: mean$\pm$SD [min, max]}} \\"]
    for name, g, q in (("Decisions flipped (\\%)", "all", "flip"),
                       ("Error alerts lost (\\%)", "all", "alert_disappearance"),
                       ("$\\Delta$Recall (pp)", "all", "recall_change")):  # fmt: skip
        body.append(line(name, (
            seeds(d["population"][c]["linear_over_seeds"]["swap_same"][g][q])
            if k == "linear_s42" else "--" for c, k in pairs)))  # fmt: skip
    for name, q, mine in (("Recall, clean (\\%)", "recall", "recall_clean"),
                          ("FRR, clean (\\%)", "frr", "frr_clean")):  # fmt: skip
        body.append(line(name, (
            seeds(d["population"][c]["linear_over_seeds"]["clean"]["all"][mine])
            if k == "linear_s42" else seeds(d["directmd_seed_stability"][c][q])
            if k == "directmd_s42" else "--" for c, k in pairs)))  # fmt: skip
    out.append(wrap("silence-swap", "Silence replaced by that of another speaker, speech untouched "
                    "(all test phones, OP2). Only one set of DirectMDHead weights and one Zero-VN "
                    "seed were audited; -- marks runs that do not exist.",
                    "l" + "c" * 6, body))  # fmt: skip

    # 2: noise
    body = [r"& & & $\Delta$ROC-AUC & $\Delta$PR-AUC & Flipped (\%) & Alerts lost (\%) & "
            r"New false alerts (\%) & $\Delta$Recall (pp) & $\Delta$FRR (pp) & Verdict \\",
            r"\midrule"]  # fmt: skip
    code = {"robust": "R", "vulnerable": "V", "inconclusive": "?"}
    for c in v1.CORPORA:
        for m, k in enumerate(KEYS):
            for j, noise in enumerate(p2.NOISES):
                conds = [f"{noise}_{s}" for s in p2.SNRS]
                cells = [" / ".join(num(pop(c, k, x, "all", q), dg, sc, sg, ci=False)
                                    for x in conds)
                         for q, dg, sc, sg in (
                             ("roc_auc_change", 3, 1, True), ("pr_auc_change", 3, 1, True),
                             ("flip", 1, 100, False), ("alert_disappearance", 1, 100, False),
                             ("new_false_alert", 1, 100, False), ("recall_change", 1, 100, True),
                             ("frr_change", 1, 100, True))]  # fmt: skip
                cells.append(" / ".join(code[d["population"][c][k][x]["verdict"]] for x in conds))
                body.append(line(CORPUS[c] if m == j == 0 else "",
                                 [NAME[k] if j == 0 else "", noise.capitalize(), *cells]))
        body.append(r"\midrule")
    body.append(r"\multicolumn{11}{l}{\textit{Only the speech / only the silence noisy, 10\,dB: "
                r"decisions flipped (\%)}} \\")  # fmt: skip
    for c in v1.CORPORA:
        for m, k in enumerate(KEYS):
            text = "; ".join(
                f"{n.capitalize()} " + " / ".join(num(pop(c, k, f"{n}_10_{s}", "all", "flip"), 1,
                                                      100, ci=False)
                                                  for s in ("speech_only", "silence_only"))
                for n in p2.NOISES)  # fmt: skip
            body.append(line(CORPUS[c] if m == 0 else "",
                             [NAME[k], rf"\multicolumn{{9}}{{l}}{{{text}}}"]))
    out.append(wrap("noise", "Noise added over the speech at 20 / 15 / 10\\,dB active-speech SNR "
                    "(all test phones, OP2). Verdict by the pre-registered rule: R robust, "
                    "V vulnerable, ? inconclusive. Recall can rise while ROC-AUC falls, because "
                    "noise also adds false alarms ($\\Delta$FRR).",
                    "lllcccccccc", body))  # fmt: skip

    # 3: faithfulness
    body = header(f"$n={d['meta']['n_deep']}$ phones per corpus")
    deep = lambda c, k, q: d["deep"][c][k]["all"].get(q)  # noqa: E731
    for name, q, dg, sc, sg in (
        ("Mass\\_in $\\pm$40\\,ms (IG)", "mass40_ig", 2, 1, False),
        ("\\quad lift over chance", "mass40_lift_ig", 1, 1, False),
        ("Pointing Game $\\pm$40\\,ms (\\%)", "pointing40_ig", 0, 100, False),
        ("Silence leakage (IG)", "leakage_ig", 2, 1, False),
        ("\\quad lift over chance", "leakage_lift_ig", 2, 1, False),
        ("Comprehensiveness $-$ random", "comprehensiveness_minus_random", 2, 1, True),
        ("Sufficiency", "sufficiency", 2, 1, False),
        ("$R_{TC}$, median of $|\\Delta\\mathrm{logit}|$ ratios", "r_tc", 2, 1, False),
        ("All other speech $>$ target (\\%)", "all_speech_exceeds_target", 0, 100, False),
        ("Near speech ($\\leq$100\\,ms) $>$ target (\\%)", "near_speech_exceeds_target", 0, 100,
         False),
        ("Far speech ($>$100\\,ms) $>$ target (\\%)", "far_speech_exceeds_target", 0, 100, False),
        ("Babble 10\\,dB: $\\Delta$Mass\\_in (occl.)", "mass40_babble_change", 3, 1, True),
        ("Babble 10\\,dB: $\\Delta$Pointing (pp)", "pointing40_babble_change", 1, 100, True),
    ):
        body.append(line(name, (num(deep(c, k, q), dg, sc, sg) for c, k in pairs)))
    body += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{Cascading re-initialisation, "
             rf"$n={d['meta']['n_reinit']}$: $|\rho|$ (drop $\Delta\rho=1-|\rho|$)}}}} \\"]
    names = ("Classification layer", "Head complete", "+ top encoder layer",
             "+ next three encoder layers")  # fmt: skip
    for method, tag in (("ig", "IG"), ("occ", "occl.")):
        for pos, name in enumerate(names):
            cells = []
            for c, k in pairs:
                st: list[str] = list(d["deep"][c][k]["reinit_stages"])
                if len(st) == 3:  # a linear CTC head: its only layer is also the whole head
                    st.insert(1, "")
                cells.append("--" if not st[pos] else num(
                    deep(c, k, f"rho_{method}__{st[pos]}")) + " (" + num(
                    deep(c, k, f"drop_{method}__{st[pos]}"), ci=False) + ")")  # fmt: skip
            body.append(line(f"{name}, {tag}", cells))
    out.append(wrap("faithfulness", "Faithfulness and reliance on context. $R_{TC}$ divides the "
                    "effect of masking the target phone by that of masking all speech and silence "
                    "outside it together, in one pass; rows named speech mask that speech alone.",
                    "l" + "c" * 6, body))

    # 4: error types
    body = header("Correct / Substitution / Deletion")
    lab = p2.LABELS
    for name, cond, metric in (("Flagged at OP2, clean (\\%)", "clean", None),
                          ("Flipped, silence swap (\\%)", "swap_same", "flip"),
                          ("Flipped, pink 10\\,dB (\\%)", "pink_10", "flip"),
                          ("Flipped, babble 10\\,dB (\\%)", "babble_10", "flip"),
                          ("Alerts lost, babble 10\\,dB (\\%)", "babble_10",
                           "alert_disappearance")):  # fmt: skip
        body.append(line(name, (" / ".join(num(pop(c, k, cond, a, metric or (
            "frr" if a == "correct" else "recall")), 1, 100, ci=False) for a in lab)
            for c, k in pairs)))  # fmt: skip
    for name, q, dg, sc in (("$R_{TC}$ (median)", "r_tc", 2, 1),
                            ("Far speech $>$ target (\\%)", "far_speech_exceeds_target", 0, 100),
                            ("$|\\Delta\\mathrm{logit}|$ target", "abs_target", 1, 1),
                            ("$|\\Delta\\mathrm{logit}|$ far speech", "abs_far_speech", 1, 1),
                            ("$|\\Delta\\mathrm{logit}|$ silence", "abs_silence", 1, 1),
                            ("Mass\\_in $\\pm$40\\,ms", "mass40_ig", 2, 1),
                            ("Silence leakage", "leakage_ig", 2, 1)):  # fmt: skip
        body.append(line(name if q != "r_tc" else f"Median {name.replace(' (median)', '')}", (
            " / ".join(num(d["deep"][c][k]["by_label"][a][q], dg, sc, ci=False) for a in lab)
            for c, k in pairs)))  # fmt: skip
    s = d["s_bands"]
    n = s["n"]
    body += [r"\midrule", r"\multicolumn{7}{l}{\textit{/s/ on L2-ARCTIC: $\Delta$logit when one "
             r"band inside the segment is masked}} \\ ".rstrip(),
             line("", [rf"\multicolumn{{2}}{{c}}{{{NAME[k]}}}" for k in KEYS]),
             line("Band (kHz)", ["Deletion", "Substitution"] * 3)]  # fmt: skip
    for b, band in enumerate(BANDS):
        body.append(line(band.replace("–", "--"), (
            num(s["models"][k]["bands"][kind][b], 2, 1, True)
            for k in KEYS for kind in ("deletion", "substitution"))))  # fmt: skip
    body.append(line("", ["Subst.\\ voiced", "Subst.\\ voiceless"] * 3))
    for b, band in enumerate(BANDS):
        body.append(line(band.replace("–", "--"), (
            num(s["models"][k]["bands"][kind][b], 2, 1, True)
            for k in KEYS for kind in ("S_voiced", "S_unvoiced"))))  # fmt: skip
    body.append(line("", [r"\multicolumn{2}{c}{Correct /s/}"] * 3))
    for b, band in enumerate(BANDS):
        body.append(line(band.replace("–", "--"), (
            rf"\multicolumn{{2}}{{c}}{{{num(s['models'][k]['bands']['correct'][b], 2, 1, True)}}}"
            for k in KEYS)))  # fmt: skip
    out.append(wrap("error-types", f"Results by annotated error type. /s/ sample: {n['deletion']} "
                    f"deletions, {n['S_voiced']} voiced and {n['S_unvoiced']} voiceless "
                    f"substitutions, {n['correct']} correct.", "l" + "c" * 6, body))  # fmt: skip
    return "\n".join(out)


def render(figures: bool = True) -> None:
    d = load()
    (p2.OUT / "paper2_tables.tex").write_text(tables(d), encoding="utf-8", newline="\n")
    print("wrote", p2.OUT / "paper2_tables.tex")
    if figures:
        fig = p2.OUT / "figures"
        figure_case(fig / "fig1_case_study_s_phoneme.png")
        figure_bands(d, fig / "fig2_time_freq_s_heatmap.png")
        figure_aggregate(d, fig / "fig3_aggregate_audit_l2arctic_epadb.png")
        figure_noise(d, fig / "fig4_noise_and_error_type_audit.png")
