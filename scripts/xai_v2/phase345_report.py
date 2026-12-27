"""Figures, tables and manifests of Phases 3, 4 and 5, only from the files in results/.

python -m scripts.xai_v2.phase345_report 3 [4 5]
"""

from __future__ import annotations

import hashlib
import json
import sys

import matplotlib.pyplot as plt
import numpy as np

from scripts.xai_v2.phase0_baseline import OUT, git, write_json
from scripts.xai_v2.phase1_report import CORPUS, DOCS, KIND, STYLE, interval, rows, table
from scripts.xai_v2.phase2_report import MUTED, dots

GROUP = {"target": "Target phone", "near": "Near speech (100 ms)", "far": "Far speech",
         "near+far": "All other speech", "silence": "Silence"}  # fmt: skip
PLACE = {"near": ("Near speech removed", "#257de0"), "far": ("Far speech removed", "#f47230"),
         "silence": ("Silence replaced", "#1baf7a")}  # fmt: skip
CONDITION = {
    "pink/silence_only/10": "Pink noise 10 dB, silence only",
    "babble/silence_only/10": "Babble 10 dB, silence only",
    "room/silence_only/10": "Room noise 10 dB, silence only",
    "pink/full/10": "Pink noise 10 dB",
    "babble/full/10": "Babble 10 dB",
    "room/full/10": "Room noise 10 dB",
    "babble/full/5": "Babble 5 dB",
    "reverb/0.3": "Reverberation 0.3 s",
    "reverb/0.6": "Reverberation 0.6 s",
    "low_pass": "Low-pass 4 kHz",
    "telephone": "Telephone",
}
PROBE = {"silence_sound": "Sound of the silence", "silence_duration": "Durations of silence",
         "speech_channel": "Level and spectrum of speech", "all": "All 25 numbers"}  # fmt: skip
POLICY = {"margin": ("Distance to threshold (C)", "#257de0"),
          "mean_margin": ("Same, mean of 5 versions (C2)", "#1baf7a"),
          "all": ("With evidence features (B)", "#f47230")}  # fmt: skip


def cell(r: dict, digits: int = 3) -> str:
    if "mean" not in r:
        return "-"
    low, high = r["t_ci95"]
    return f"{r['mean']:.{digits}f} [{low:.{digits}f}; {high:.{digits}f}]"


def read(phase: int, name: str) -> dict:
    return json.loads((OUT / f"phase_{phase}/{name}.json").read_text(encoding="utf-8"))


def panels(labels: list[str], value, xlabel: str, height: float, zero: bool = True):
    """One panel per corpus, one row per label, one mark per detector."""
    fig, axes = plt.subplots(
        1, 2, figsize=(9, height), layout="constrained", sharey=True, sharex=True
    )
    for ax, (c, title) in zip(axes, CORPUS.items(), strict=True):
        for i in range(len(labels)):
            for j, (kind, (_, color)) in enumerate(KIND.items()):
                interval(ax, i - 0.14 + 0.28 * j, value(c, kind, i), color)
        rows(ax, labels)
        if zero:
            ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title)
    fig.supxlabel(xlabel, fontsize=9, color=MUTED)
    dots(fig, KIND)
    return fig


def phase3() -> tuple[dict, str]:
    r, layers = read(3, "interactions"), read(3, "layers")
    m = {c: d["models"] for c, d in r["corpora"].items()}
    names = list(GROUP)
    figs = {
        "groups": panels(
            list(GROUP.values()), lambda c, k, i: m[c][k]["loss_when_removed"][names[i]],
            "Loss of separation between mispronounced and correct phones when removed "
            "(logits, 95% t interval)", 3.3),
    }  # fmt: skip

    ring = [f"ring/{k}" for k in range(5)]
    figs["distance"] = panels(
        ["0-40 ms from the target", "40-100 ms", "100-200 ms", "200-400 ms", "Over 400 ms",
         "The two neighbouring phones", "Far piece as long as the target", "Target phone"],
        lambda c, k, i: m[c][k]["abs_change_by_distance"][
            [*ring, "neighbours", "far_as_long_as_target", "donor0/14"][i]],
        "Mean |change of the logit| when this part is removed (95% t interval)", 4.2)  # fmt: skip

    four = [g for g in GROUP if g != "near+far"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    top = max(abs(v["mean"]) for k in KIND for v in m["epadb"][k]["interactions"].values())
    for ax, (kind, (label, _)) in zip(axes, KIND.items(), strict=True):
        z = np.full((4, 4), np.nan)
        for pair, v in m["epadb"][kind]["interactions"].items():
            a, b = (four.index(x) for x in pair.split("x"))
            z[max(a, b), min(a, b)] = v["mean"]
            low, high = v["t_ci95"]
            ax.text(min(a, b), max(a, b), f"{v['mean']:+.2f}\n[{low:.2f}; {high:.2f}]",
                    ha="center", va="center", fontsize=7.5)  # fmt: skip
        shown = ax.imshow(z[1:, :3], cmap="RdBu_r", vmin=-1.6 * top, vmax=1.6 * top,
                          extent=(-0.5, 2.5, 3.5, 0.5))  # fmt: skip
        ax.set_xticks(range(3), ["Target", "Near", "Far"])
        ax.set_yticks(range(1, 4), ["Near", "Far", "Silence"])
        ax.set_title(label)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.colorbar(shown, ax=axes, shrink=0.8, label="Interaction (logits)")
    figs["interactions"] = fig

    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained", sharey=True)
    for ax, (c, title) in zip(axes, CORPUS.items(), strict=True):
        at = layers[c]["frozen"]
        x = [int(k) for k in at]
        for name, (_, color) in PLACE.items():
            v = [at[k][name]["l2"] for k in at]
            ax.plot(x, [q["mean"] for q in v], color=color, lw=2, marker="o", ms=5)
            ax.fill_between(x, *zip(*(q["t_ci95"] for q in v), strict=True), color=color,
                            alpha=0.15, lw=0)  # fmt: skip
        ax.set_xticks(x, ["CNN", *map(str, x[1:])])
        ax.set_title(title)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Movement of the target\n(1 = like another phone)")
    fig.supxlabel("XLS-R layer", fontsize=9, color=MUTED)
    dots(fig, PLACE)
    figs["layers"] = fig

    body, wide = [], []
    for c, title in CORPUS.items():
        for kind, (label, _) in KIND.items():
            q = m[c][kind]
            lines = {"H1": q["H1"], "H2": q["H2"], "Khoảng cách trên câu gốc": q["separation_full"]}
            lines |= {f"Mất khi bỏ {k}": v for k, v in q["loss_when_removed"].items()}
            lines |= {f"Shapley {k}": v for k, v in q["shapley"].items()}
            lines |= {f"Chỉ giữ {k}": v for k, v in q["separation_retained"].items()}
            for f, v in q["by_fill"].items():
                lines |= {f"{h}, thay bằng {f}": v[h] for h in ("H1", "H2")}
            for f, v in q["by_error_type"].items():
                lines |= {f"{h}, lỗi {f}": v[h] for h in ("H1", "H2")}
            lines |= {f"{h}, chỉ câu chưa từng dùng": q["only_new_utterances"][h]
                      for h in ("H1", "H2")}  # fmt: skip
            body += [[title, label, k, str(v["n_utterances"]), cell(v)] for k, v in lines.items()]
            for which, s in q["phones"].items():
                wide += [[title, label, which, g, cell(s["loss_when_removed"][g]),
                          cell(s["abs_shapley"][g]),
                          f"{100 * s['share_of_decisions_changed'][g]:.1f}"]
                         for g in s["shapley"]]  # fmt: skip
    text = ["## Khoảng cách điểm giữa âm sai và âm đúng", "",
            table(["Bộ", "Hệ", "Đại lượng", "Câu", "Trung bình [KTC 95%]"], body), "",
            "## Từng loại âm", "", "Mất mát = điểm gốc trừ điểm sau khi bỏ; điểm cao = nghi sai.",
            "", table(["Bộ", "Hệ", "Âm", "Bỏ", "Mất mát", "abs(Shapley)", "Quyết định đổi (%)"],
                      wide)]  # fmt: skip
    return figs, "\n".join(text)


def phase4() -> tuple[dict, str]:
    r, probes = read(4, "robustness"), read(4, "nuisance_probes")
    m = {c: d["models"] for c, d in r["corpora"].items()}
    names = list(CONDITION)
    label = list(CONDITION.values())
    figs = {
        "auc": panels(label, lambda c, k, i: m[c][k]["conditions"][names[i]]["auc_change"],
                      "Change of ROC-AUC inside speakers against the clean wave "
                      "(95% t interval over speakers)", 4.8),
        "false_rejection": panels(
            label, lambda c, k, i: m[c][k]["conditions"][names[i]]["op1"]["false_rejection_change"],
            "Change of the share of correct phones that are flagged, at the frozen OP1 threshold",
            4.8),
    }  # fmt: skip
    fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
    which = {"epadb": ("EpaDB, new speakers", "#257de0"),
             "l2arctic": ("L2-ARCTIC, new speakers", "#f47230")}  # fmt: skip
    for i, s in enumerate(PROBE):
        for j, (c, (_, color)) in enumerate(which.items()):
            interval(ax, i - 0.14 + 0.28 * j, probes[c][s]["other_speakers"]["gain"], color)
    rows(ax, list(PROBE.values()))
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel("ROC-AUC gained over knowing the target phone only (95% t interval)")
    dots(fig, which)
    figs["probes"] = fig

    head = ["Bộ", "Hệ", "Điều kiện", "AUC", "Đổi AUC [KTC 95%]", "FRR OP1", "Recall OP1",
            "FRR OP2", "Recall OP2", "Đổi quyết định OP1 (%)",
            "Trung vị / P95 abs(Δlogit)"]  # fmt: skip
    body = []
    for c, title in CORPUS.items():
        for kind, (name, _) in KIND.items():
            for k, v in ({"clean": m[c][kind]["clean"]} | m[c][kind]["conditions"]).items():
                rate = [f"{100 * v[op][x]['mean']:.1f}" for op in ("op1", "op2")
                        for x in ("false_rejection", "error_recall")]  # fmt: skip
                d = v["abs_logit_change"]
                body.append([title, name, k, f"{v['auc']['mean']:.3f}", cell(v["auc_change"], 3),
                             *rate, f"{100 * v['op1']['decisions_changed']['mean']:.1f}",
                             f"{d['median']:.2f} / {d['p95']:.2f}"])  # fmt: skip
    gains = [[CORPUS[c], PROBE[s], t, f"{v['auc_phone_only']:.3f}", cell(v["gain"], 3),
              *(f"{v['gain_with_features_of_another_utterance'][q]:.3f}"
                                             for q in ("mean", "largest"))]
             for c in CORPUS for s in PROBE
             for t, v in probes[c][s].items() if "gain" in v]  # fmt: skip
    text = ["## Mọi điều kiện", "", table(head, body), "", "## Probe nền", "",
            table(["Bộ", "Đặc trưng", "Cách chia", "AUC chỉ biết âm đích", "Tăng thêm [KTC 95%]",
                   "Đối chứng: trung bình", "Đối chứng: lớn nhất"], gains)]  # fmt: skip
    return figs, "\n".join(text)


def phase5() -> tuple[dict, str]:
    r = read(5, "risk_coverage")["models"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained", sharey=True)
    for ax, (kind, (label, _)) in zip(axes, KIND.items(), strict=True):
        c = r[kind]["curves"]
        for name, (_, color) in POLICY.items():
            ax.plot(100 * np.array(c["coverage"]), 100 * np.array(c[name]), color=color, lw=2)
        ax.set_title(label)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel("Wrong among answered (%)")
    fig.supxlabel("Phones answered (%), mean over 10 test speakers", fontsize=9, color=MUTED)
    dots(fig, POLICY)
    figs = {"risk_coverage": fig}
    body, change = [], []
    for kind, (label, _) in KIND.items():
        for name, v in r[kind]["policies"].items():
            body.append([label, name] + [f"{v[k]['mean'] * (1 if 'per_100' in k else 100):.1f}"
                                         for k in v])  # fmt: skip
        change += [[label, k, cell(v, 4)] for k, v in r[kind]["augrc_change"].items()]
        change += [[label, f"AUGRC {k}", cell(v["augrc"], 4)] for k, v in r[kind]["areas"].items()]
    text = ["## AUGRC (thấp hơn là tốt hơn)", "",
            table(["Hệ", "So sánh", "Trung bình [KTC 95%]"], change), "",
            "## Chính sách, ngưỡng đặt trên dev (%)", "",
            table(["Hệ", "Chính sách", "Độ phủ", "Sai trong số đã trả lời", "Recall lỗi",
                   "Recall trong số đã trả lời", "FRR", "FRR trong số đã trả lời",
                   "Cảnh báo / 100 âm"], body)]  # fmt: skip
    return figs, "\n".join(text)


STATUS = {
    3: {"grouped_removal": "done", "layers": "done, representation only",
        "layer_probes_and_attention_rollout": "not done (optional)",
        "phonetic_counterfactuals": "not used: Phase 2 gate failed"},
    4: {"noise_reverberation_channel": "done, all simulated", "nuisance_probes": "done",
        "measured_rooms_and_devices": "BLOCKED: no data", "third_corpus": "not done"},
    5: {"offline_study": "done on EpaDB", "M4_integration": "not done",
        "feedback_text": "not generated"},
}  # fmt: skip


def main() -> None:
    for phase in map(int, sys.argv[1:]):
        with plt.rc_context(STYLE):
            figs, text = {3: phase3, 4: phase4, 5: phase5}[phase]()
            for name, fig in figs.items():
                fig.savefig(DOCS / f"figures/phase_{phase}_{name}.png")
                plt.close(fig)
        title = f"# Phase {phase}: bảng số\n\nSinh bằng `python -m scripts.xai_v2.phase345_report"
        path = DOCS / f"phase_{phase}_tables.md"
        path.write_text(f"{title} {phase}`.\n\n{text}\n", encoding="utf-8", newline="\n")
        results = OUT / f"phase_{phase}"
        files = [*sorted(p for p in results.iterdir() if "manifest" not in p.name), path,
                 *sorted((DOCS / "figures").glob(f"phase_{phase}_*.png"))]  # fmt: skip
        write_json(results / f"phase_{phase}_manifest.json", {
            "phase": phase, "code_commit": git("rev-parse", "HEAD").strip(),
            "uncommitted_files": git("status", "--porcelain").splitlines(),
            "status": STATUS[phase],
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        })  # fmt: skip


if __name__ == "__main__":
    main()
