"""LOSO report: per-method and per-speaker summaries, CSV tables and the Markdown report.

Pure formatting of results that ``loso_runner`` has already computed; nothing here fits or
evaluates.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np


def aggregate_false_report_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    combined: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"n_gold_correct": 0, "false_reports": 0}
    )
    for row in rows:
        key = (row["operating_point"], row["requested_method"], row["target_phone"])
        combined[key]["n_gold_correct"] += row["n_gold_correct"]
        combined[key]["false_reports"] += row["false_reports"]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (op, method, phone), counts in combined.items():
        grouped[(op, method)].append(
            {
                "operating_point": op,
                "requested_method": method,
                "target_phone": phone,
                **counts,
                "false_report_rate": counts["false_reports"] / counts["n_gold_correct"]
                if counts["n_gold_correct"]
                else None,
            }
        )
    result: list[dict[str, Any]] = []
    for _, values in sorted(grouped.items()):
        result.extend(
            {"rank": rank, **row}
            for rank, row in enumerate(
                sorted(
                    values,
                    key=lambda v: (v["false_report_rate"] or 0, v["false_reports"]),
                    reverse=True,
                )[:5],
                start=1,
            )
        )
    return result


def _population_mean_sd(values: list[float]) -> dict[str, float | int | None]:
    """Mean and population SD (ddof=0) of the finite values; ``None`` when there are none."""
    if not values:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=0)),
    }


SUMMARY_METRICS = (
    "coverage",
    "abstention_rate",
    "conflict_rate",
    "selective_precision",
    "selective_recall",
    "selective_f1",
    "selective_macro_f1",
    "forced_precision",
    "forced_recall",
    "forced_f1",
    "forced_macro_f1",
    "pr_auc",
    "roc_auc",
    "aurc",
    "far",
    "frr",
    "ece",
    "brier",
    "nll",
    "substitution_f1",
    "deletion_f1",
    "acoustic_only_diagnosis_rate",
    "insertion_candidates",
    "insertions_with_timestamp",
    "insertions_without_timestamp",
    "insertion_timestamp_rate",
    "phone_specific_threshold_count",
    "phone_specific_fallback_test_phones",
    "phone_specific_fallback_rate",
    "alignment_exclusion_rate",
)


class RunSummaries(NamedTuple):
    by_method: list[dict[str, Any]]
    by_held_out_speaker: list[dict[str, Any]]


def _metric_summaries(rows: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    summaries: dict[str, dict[str, float | int | None]] = {}
    for metric in SUMMARY_METRICS:
        values = [float(row[metric]) for row in rows if row.get(metric) is not None]
        summaries[metric] = _population_mean_sd([v for v in values if math.isfinite(v)])
    return summaries


def summarize_runs(rows: list[dict[str, Any]]) -> RunSummaries:
    """Mean ± SD of every metric per (operating point, method), and per held-out speaker."""
    by_method: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    by_speaker: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_method[(row["operating_point"], row["requested_method"])].append(row)
        by_speaker[
            (row["held_out_speaker"], row["operating_point"], row["requested_method"])
        ].append(row)
    method_summary = [
        {
            "operating_point": op,
            "requested_method": method,
            "n_runs": len(values),
            "resolved_methods": dict(Counter(v["resolved_method"] for v in values)),
            **_metric_summaries(values),
        }
        for (op, method), values in sorted(by_method.items())
    ]
    speaker_summary = [
        {
            "held_out_speaker": speaker,
            "operating_point": op,
            "requested_method": method,
            "n_seeds": len(values),
            **_metric_summaries(values),
        }
        for (speaker, op, method), values in sorted(by_speaker.items())
    ]
    return RunSummaries(method_summary, speaker_summary)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("\n", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_diagnosis_confusions(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels_by_key: dict[tuple[str, str, str], tuple[list[str], list[str]]] = {}
    counts: dict[tuple[str, str, str], Counter[tuple[str, str]]] = defaultdict(Counter)
    for run in runs:
        speaker = str(run["fold_speaker"])
        for method in run["methods"]:
            evaluation = method.get("evaluation")
            if not isinstance(evaluation, dict):
                continue
            confusion = evaluation.get("confusion_matrix")
            if not isinstance(confusion, dict):
                continue
            gold_labels = list(confusion["gold_labels"])
            predicted_labels = list(confusion["predicted_labels"])
            matrix = confusion["matrix"]
            keys = (
                (speaker, str(method["operating_point"]), str(method["requested_method"])),
                ("ALL", str(method["operating_point"]), str(method["requested_method"])),
            )
            for key in keys:
                labels_by_key[key] = (gold_labels, predicted_labels)
                for i, gold_label in enumerate(gold_labels):
                    for j, predicted_label in enumerate(predicted_labels):
                        counts[key][(gold_label, predicted_label)] += int(matrix[i][j])

    rows: list[dict[str, Any]] = []
    for key in sorted(labels_by_key):
        speaker, op, method = key
        gold_labels, predicted_labels = labels_by_key[key]
        for gold_label in gold_labels:
            row: dict[str, Any] = {
                "held_out_speaker": speaker,
                "operating_point": op,
                "requested_method": method,
                "gold_label": gold_label,
                "n_gold": sum(
                    counts[key][(gold_label, predicted)] for predicted in predicted_labels
                ),
            }
            row.update(
                {
                    f"pred_{predicted}": counts[key][(gold_label, predicted)]
                    for predicted in predicted_labels
                }
            )
            rows.append(row)
    return rows


DETECTION_TABLE_METRICS = (
    "coverage",
    "selective_precision",
    "selective_recall",
    "selective_f1",
    "selective_macro_f1",
    "forced_precision",
    "forced_recall",
    "forced_f1",
    "forced_macro_f1",
    "pr_auc",
    "roc_auc",
    "aurc",
    "far",
    "frr",
)

CALIBRATION_TABLE_METRICS = (
    "ece",
    "brier",
    "nll",
)

DIAGNOSIS_TABLE_METRICS = (
    "substitution_f1",
    "deletion_f1",
    "conflict_rate",
    "acoustic_only_diagnosis_rate",
    "alignment_exclusion_rate",
    "insertion_candidates",
    "insertions_with_timestamp",
    "insertions_without_timestamp",
    "insertion_timestamp_rate",
)

FALLBACK_TABLE_METRICS = (
    "phone_specific_threshold_count",
    "phone_specific_fallback_test_phones",
    "phone_specific_fallback_rate",
)

SPEAKER_TABLE_METRICS = (
    "coverage",
    "selective_f1",
    "forced_f1",
    "pr_auc",
    "aurc",
    "frr",
    "substitution_f1",
    "deletion_f1",
)


def _table_header(columns: list[str], alignment: str) -> list[str]:
    """Markdown header and separator rows; ``alignment`` has one ``l`` or ``r`` per column."""
    if len(alignment) != len(columns) or set(alignment) - {"l", "r"}:
        raise ValueError("alignment needs one 'l' or 'r' per column")
    separators = ["---:" if side == "r" else "---" for side in alignment]
    return [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(separators) + "|",
    ]


def _mean_sd_cell(metric: dict[str, Any], *, show_n: bool = False) -> str:
    """Markdown table cell for a ``_population_mean_sd`` summary."""
    if metric["mean"] is None:
        return "—"
    cell = f"{metric['mean']:.4f} ± {metric['sd']:.4f}"
    return f"{cell} (n={metric['n']})" if show_n else cell


def _summary_table_row(
    labels: list[str], row: dict[str, Any], metrics: tuple[str, ...], *, show_n: bool = False
) -> str:
    cells = [*labels, *(_mean_sd_cell(row[metric], show_n=show_n) for metric in metrics)]
    return "| " + " | ".join(cells) + " |"


def write_loso_outputs(output: Path, report: dict[str, Any]) -> None:
    if "diagnosis_confusion_matrix" not in report:
        report["diagnosis_confusion_matrix"] = _aggregate_diagnosis_confusions(report["runs"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(output / "per_run_metrics.csv", report["per_run_metrics"])
    _write_csv(output / "per_speaker_summary.csv", report["per_speaker_summary"])
    _write_csv(output / "diagnosis_confusion_matrix.csv", report["diagnosis_confusion_matrix"])
    _write_csv(output / "top_false_report_groups.csv", report["top_false_report_groups"])
    _write_csv(output / "reliability_diagram.csv", report["reliability_diagram"])
    lines = [
        "# ASA M4: kết quả đánh giá 4-fold LOSO",
        "",
        f"- Loại dữ liệu: {report['run_mode']}",
        f"- Số lượt: {len(report['runs'])} (4 folds × 3 seeds)",
        f"- Sample hợp lệ: {report['dataset']['eligible_utterance_count']}",
        f"- Số kết quả method × operating point: {len(report['per_run_metrics'])}",
        "- Mean ± SD dùng SD quần thể (`ddof=0`); giá trị không tính được giữ `null`.",
        "",
        "## Tổng hợp theo phương pháp",
        "",
        *_table_header(
            [
                "OP",
                "Method",
                "Coverage",
                "Selective P",
                "Selective R",
                "Selective F1",
                "Selective macro F1",
                "Forced P",
                "Forced R",
                "Forced F1",
                "Forced macro F1",
                "PR-AUC",
                "ROC-AUC",
                "AURC",
                "FAR",
                "FRR",
            ],
            "llrrrrrrrrrrrrrr",
        ),
    ]
    for row in report["summary"]:
        lines.append(
            _summary_table_row(
                [row["operating_point"], row["requested_method"]], row, DETECTION_TABLE_METRICS
            )
        )
    lines.extend(
        [
            "",
            "## Chất lượng calibration",
            "",
            "ECE dùng 10 equal-width bins. `—` nghĩa là phương pháp không xuất xác suất lỗi đã "
            "hiệu chuẩn.",
            "",
            *_table_header(
                ["OP", "Method", "ECE", "Brier", "NLL"],
                "llrrr",
            ),
        ]
    )
    for row in report["summary"]:
        lines.append(
            _summary_table_row(
                [row["operating_point"], row["requested_method"]], row, CALIBRATION_TABLE_METRICS
            )
        )
    lines.extend(
        [
            "",
            "## Chẩn đoán, căn chỉnh và insertion",
            "",
            *_table_header(
                [
                    "OP",
                    "Method",
                    "Substitution F1",
                    "Deletion F1",
                    "Conflict rate",
                    "Acoustic-only diagnosis rate",
                    "Alignment exclusion",
                    "Insertion candidates",
                    "With timestamp",
                    "Without timestamp",
                    "Timestamp fraction",
                ],
                "llrrrrrrrrr",
            ),
        ]
    )
    for row in report["summary"]:
        lines.append(
            _summary_table_row(
                [row["operating_point"], row["requested_method"]], row, DIAGNOSIS_TABLE_METRICS
            )
        )
    lines.extend(
        [
            "",
            "Insertion precision/recall are null unless a separately adjudicated insertion gold "
            "set is supplied. "
            "Counts above are candidate-level and do not enter phone detection metrics.",
            "",
            "## Ngưỡng phone-specific và fallback global",
            "",
            *_table_header(
                [
                    "OP",
                    "Requested method",
                    "Phone models",
                    "Test phones using global fallback",
                    "Fallback rate",
                ],
                "llrrr",
            ),
        ]
    )
    for row in report["summary"]:
        if row["requested_method"] not in ("phone_specific_threshold", "auto"):
            continue
        lines.append(
            _summary_table_row(
                [row["operating_point"], row["requested_method"]],
                row,
                FALLBACK_TABLE_METRICS,
                show_n=True,
            )
        )
    lines.extend(
        [
            "",
            "## Theo speaker giữ lại (auto, mean ± SD qua ba seed)",
            "",
            *_table_header(
                [
                    "Held-out speaker",
                    "OP",
                    "Coverage",
                    "Selective F1",
                    "Forced F1",
                    "PR-AUC",
                    "AURC",
                    "FRR",
                    "Substitution F1",
                    "Deletion F1",
                ],
                "llrrrrrrrr",
            ),
        ]
    )
    for row in report["per_speaker_summary"]:
        if row["requested_method"] != "auto":
            continue
        lines.append(
            _summary_table_row(
                [row["held_out_speaker"], row["operating_point"]], row, SPEAKER_TABLE_METRICS
            )
        )
    lines.extend(
        [
            "",
            "## Năm nhóm phone báo lỗi oan nhiều nhất (auto, gộp các fold và seed)",
            "",
            *_table_header(
                [
                    "OP",
                    "Rank",
                    "Target phone",
                    "False reports",
                    "Gold-correct phones",
                    "False-report rate",
                ],
                "lrlrrr",
            ),
        ]
    )
    for row in report["top_false_report_groups"]:
        if row["requested_method"] != "auto":
            continue
        lines.append(
            f"| {row['operating_point']} | {row['rank']} | {row['target_phone']} | "
            f"{row['false_reports']} | {row['n_gold_correct']} | {row['false_report_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Ma trận nhầm lẫn chẩn đoán (auto, gộp 12 lượt)",
            "",
            "`uncertain` và `not_evaluated` là các cột riêng; insertion không nằm trong ma trận "
            "phone target.",
            "",
            *_table_header(
                [
                    "OP",
                    "Gold",
                    "Correct",
                    "Substitution",
                    "Deletion",
                    "Uncertain",
                    "Not evaluated",
                    "Missing",
                ],
                "llrrrrrr",
            ),
        ]
    )
    for row in report["diagnosis_confusion_matrix"]:
        if row["held_out_speaker"] != "ALL" or row["requested_method"] != "auto":
            continue
        lines.append(
            f"| {row['operating_point']} | {row['gold_label']} | {row['pred_correct']} | "
            f"{row['pred_substitution']} | {row['pred_deletion']} | {row['pred_uncertain']} | "
            f"{row['pred_not_evaluated']} | {row['pred_missing_prediction']} |"
        )
    lines.extend(
        [
            "",
            "## Tệp đầu ra",
            "",
            "- `evaluation.json`: chi tiết theo fold, seed, method, confusion matrix và metric.",
            "- `per_run_metrics.csv`: 12 lượt × method × operating point, gồm AURC, chẩn đoán, "
            "insertion và loại trừ.",
            "- `per_speaker_summary.csv`: mean ± SD qua ba seed cho từng speaker giữ lại và "
            "method.",
            "- `diagnosis_confusion_matrix.csv`: phone-level confusion rows by held-out speaker "
            "and aggregated.",
            "- `top_false_report_groups.csv`: năm nhóm phone có false-report rate cao nhất cho "
            "từng method/OP.",
            "- `reliability_diagram.csv`: bins reliability của Platt/isotonic; ECE dùng 10 bins "
            "đều.",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
