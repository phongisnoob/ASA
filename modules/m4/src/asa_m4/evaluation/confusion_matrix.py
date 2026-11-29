"""Labelled confusion matrix (rows = gold, columns = predicted)."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from typing import Any


def build_confusion(
    pairs: Iterable[tuple[str, str]], gold_labels: Sequence[str], pred_labels: Sequence[str]
) -> dict[str, Any]:
    gi = {g: i for i, g in enumerate(gold_labels)}
    pj = {p: j for j, p in enumerate(pred_labels)}
    matrix = [[0] * len(pred_labels) for _ in gold_labels]
    for g, p in pairs:
        matrix[gi[g]][pj[p]] += 1
    return {
        "gold_labels": list(gold_labels),
        "predicted_labels": list(pred_labels),
        "matrix": matrix,
        "row_totals": [sum(r) for r in matrix],
    }


def to_csv(cm: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["gold\\predicted", *cm["predicted_labels"], "row_total"])
    for g, row, tot in zip(cm["gold_labels"], cm["matrix"], cm["row_totals"], strict=True):
        w.writerow([g, *row, tot])
    return buf.getvalue()
