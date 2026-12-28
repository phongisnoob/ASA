"""Fill reports 03 and 04, paper2_tables.tex and figures 1-5 from the result files.

python scripts/xai/render_report.py             # template -> report, tables and figures
python scripts/xai/render_report.py --no-figures
python scripts/xai/render_report.py --check     # every quoted number vs. the JSON; exit 1 on a gap

Template tokens: {{path}}, {{path:format}}, {{path:ci}} (95% CI, 3 decimals; ci2: 2), {{path:pct}},
{{path:pctci}}, {{path:verdict}}. A path is dotted from the JSON root ("probe." =
results/silence_probe.json, "v2." = results/paper2_v2_summary.json, "v4." =
results/paper2_v4.json); "~" at its start stands for
"corpora.". Decimals typed by hand are refused unless they are in the CONSTANTS (design
thresholds, not results).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2])]
from scripts.xai import paper2_controls_render, paper2_render  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs/reports/xai_audit"
REPORTS = {OUT / "03_template.md": OUT / "03_demo_findings_and_slides.md",
           OUT / "04_template.md": OUT / "04_controls_and_mitigation.md"}  # fmt: skip
SUMMARY = OUT / "results/xai_audit_summary.json"
TOKEN = re.compile(r"\{\{([^}:]+)(?::([^}]+))?\}\}")
CONSTANTS = {"0,02", "0,05", "0,5", "0,55", "1,2", "1,28", "2,5"}

VERDICT = {"robust": "bền", "vulnerable": "dễ hỏng", "inconclusive": "chưa rõ",
           "relies_on_target_segment": "dựa vào âm đích",
           "relies_on_speech_context": "dựa vào ngữ cảnh lời nói",
           "relies_on_far_speech": "dựa vào lời nói xa",
           "background_leakage": "rò rỉ từ nền", "supported": "ủng hộ", "refuted": "bị bác",
           "unclear": "chưa rõ"}  # fmt: skip


def lookup(data, path: str):
    for key in path.replace("~", "corpora.", 1).split("."):
        data = data[int(key)] if isinstance(data, list) else data[key]
    return data


def show(value, fmt: str | None) -> str:
    if isinstance(value, dict) and "point" in value and fmt not in ("ci", "ci2", "pctci"):
        value = value["point"]
    if fmt == "verdict":
        return ", ".join(VERDICT[v] for v in ([value] if isinstance(value, str) else value))
    if fmt in ("ci", "ci2", "pctci"):
        if value["ci95"] is None:
            return "không có CI"
        k, d = {"pctci": (100, 1), "ci": (1, 3), "ci2": (1, 2)}[fmt]
        text = "[{}; {}]".format(*(f"{k * v:.{d}f}" for v in value["ci95"]))
    elif value is None:
        text = "không có"
    elif fmt == "pct":
        text = f"{100 * value:.1f}"
    elif fmt:
        text = format(value, fmt)
    else:
        text = str(value)
    return re.sub(r"(?<=\d)\.(?=\d)", ",", text)


def fill(data: dict, template_path: Path, report_path: Path) -> None:
    template = template_path.read_text(encoding="utf-8")
    # section numbers are not results
    prose = re.sub(r"(?m)^#+ \d+\.\d+\.|mục \d+\.\d+", "", TOKEN.sub("", template))
    typed = {n for n in re.findall(r"(?<![\w.,/])\d+[.,]\d+(?![\w/]|\.\d)", prose)
             if n not in CONSTANTS}  # fmt: skip
    if typed:
        raise SystemExit(f"Decimals typed by hand in {template_path.name}: {sorted(typed)}")
    report_path.write_text(TOKEN.sub(lambda m: show(lookup(data, m[1]), m[2]), template),
                           encoding="utf-8", newline="\n")  # fmt: skip
    print("wrote", report_path)


def compare(data: dict, template_path: Path, report_path: Path) -> tuple[int, list[str]]:
    """Walk the published text and the template together, one quoted number at a time."""
    bad: list[str] = []
    report, pos, n = report_path.read_text(encoding="utf-8"), 0, 0
    parts = TOKEN.split(template_path.read_text(encoding="utf-8"))  # text, path, format, text, ...
    for k in range(0, len(parts), 3):
        if not report.startswith(parts[k], pos):
            raise SystemExit(f"Text differs from the template near: {report[pos : pos + 80]!r}")
        pos += len(parts[k])
        if k + 1 < len(parts):
            want = show(lookup(data, parts[k + 1]), parts[k + 2])
            n += 1
            if not report.startswith(want, pos):
                bad.append(f"{parts[k + 1]}: JSON {want}, report {report[pos : pos + 20]!r}")
                break  # the texts are out of step from here on
            pos += len(want)
    if pos != len(report) and not bad:
        bad.append("text after the end of the template")
    return n, bad


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")  # Windows consoles
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    data["probe"] = json.loads((OUT / "results/silence_probe.json").read_text(encoding="utf-8"))
    data["v2"] = paper2_render.load()
    data["v4"] = paper2_controls_render.load()
    if not args.check:
        for template, report in REPORTS.items():
            fill(data, template, report)
        paper2_render.render(figures=not args.no_figures)
        if not args.no_figures:
            paper2_controls_render.figure(data["v4"], OUT / "figures/fig5_controls.png")
        return
    n = 0
    bad: list[str] = []
    for template, report in REPORTS.items():
        k, wrong = compare(data, template, report)
        n, bad = n + k, bad + wrong
    if (OUT / "paper2_tables.tex").read_text(encoding="utf-8") != paper2_render.tables(data["v2"]):
        bad.append("paper2_tables.tex differs from the JSON")
    print(f"{n} quoted values checked, {len(bad)} discrepancies", *bad, sep="\n")
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
