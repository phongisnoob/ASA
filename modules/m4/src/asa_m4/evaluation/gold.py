"""Gold-label contract for M4 evaluation/calibration (neutral CSV).

The CSV stays neutral about annotation sources. Real labels must be converted only after an
annotation audit; the four-speaker L2-ARCTIC conversion and its sequence-alignment rule are
documented in ``docs/evaluation.md`` and ``docs/reports/m4_loso_protocol_2026-12-08.md``.

Columns
-------
sample_id, speaker_id, label                    required
phone_index                                      required for correct / substitution / deletion
                                                 (the M2 ``phone_index`` of the target phone)
target_phone                                     optional (cross-checked when present)
realized_phone                                   required for substitution and insertion
insertion_after_phone_index                      insertion only (M2 phone_index of the preceding
                                                 target phone; empty = utterance start)
l1                                               optional
split                                            optional: train | dev | test
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..exceptions import EvaluationError

PHONE_LABELS = ("correct", "substitution", "deletion")
ALL_LABELS = (*PHONE_LABELS, "insertion")


@dataclass(frozen=True)
class GoldRow:
    sample_id: str
    speaker_id: str
    label: str
    phone_index: int | None
    target_phone: str | None
    realized_phone: str | None
    insertion_after_phone_index: int | None
    l1: str | None
    split: str | None


@dataclass
class GoldTable:
    rows: list[GoldRow]
    sha256: str
    source: str
    split_filter: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def speakers(self) -> set[str]:
        return {r.speaker_id for r in self.rows}

    @property
    def phone_rows(self) -> list[GoldRow]:
        return [r for r in self.rows if r.label in PHONE_LABELS]

    @property
    def insertion_rows(self) -> list[GoldRow]:
        return [r for r in self.rows if r.label == "insertion"]


def _opt_int(v: str | None, where: str) -> int | None:
    if v is None or v.strip() == "":
        return None
    try:
        return int(v)
    except ValueError as exc:
        raise EvaluationError(f"{where}: expected integer, got {v!r}") from exc


def load_gold(path: str | Path, *, split_column: str = "split", use_split: str | None) -> GoldTable:
    """Load gold labels.  If a split column exists and ``use_split`` is given, ONLY those rows
    are returned (so ``calibrate`` can never see test rows and ``evaluate`` never dev rows)."""
    p = Path(path)
    if not p.is_file():
        raise EvaluationError(
            f"Gold annotation file not found: {p}. "
            "Supervised evaluation is not possible without it."
        )
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    reader = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    cols = set(reader.fieldnames or [])
    missing = {"sample_id", "speaker_id", "label"} - cols
    if missing:
        raise EvaluationError(f"Gold CSV missing required column(s): {sorted(missing)}")
    has_split = split_column in cols
    rows: list[GoldRow] = []
    seen: set[tuple[str, str, int | None, int | None, str]] = set()
    notes: list[str] = []
    for ln, r in enumerate(reader, start=2):
        where = f"{p.name}:{ln}"
        label = (r.get("label") or "").strip().lower()
        if label not in ALL_LABELS:
            raise EvaluationError(
                f"{where}: unknown label {r.get('label')!r}; allowed {ALL_LABELS}"
            )
        sample_id, speaker = (r.get("sample_id") or "").strip(), (r.get("speaker_id") or "").strip()
        if not sample_id or not speaker:
            raise EvaluationError(f"{where}: sample_id and speaker_id are required")
        split = (r.get(split_column) or "").strip().lower() or None if has_split else None
        if has_split and use_split is not None and split != use_split:
            continue
        pidx = _opt_int(r.get("phone_index"), where)
        after = _opt_int(r.get("insertion_after_phone_index"), where)
        realized = (r.get("realized_phone") or "").strip().upper() or None
        if label in PHONE_LABELS and pidx is None:
            raise EvaluationError(f"{where}: phone_index required for label {label!r}")
        if label == "substitution" and realized is None:
            raise EvaluationError(f"{where}: realized_phone required for substitution")
        if label == "insertion" and realized is None:
            raise EvaluationError(f"{where}: realized_phone required for insertion")
        key = (sample_id, label if label == "insertion" else "phone", pidx, after, realized or "")
        if label != "insertion":
            key = (sample_id, "phone", pidx, None, "")
        if key in seen:
            raise EvaluationError(f"{where}: duplicate gold row for {key}")
        seen.add(key)
        rows.append(
            GoldRow(
                sample_id,
                speaker,
                label,
                pidx,
                (r.get("target_phone") or "").strip().upper() or None,
                realized,
                after,
                (r.get("l1") or "").strip() or None,
                split,
            )
        )
    if not rows:
        raise EvaluationError(
            f"No gold rows left after split filter {use_split!r} (split column present: "
            f"{has_split}). Supervised evaluation/calibration is not possible."
        )
    if not has_split and use_split is not None:
        notes.append(
            "annotation file has no split column: the caller is responsible for supplying only "
            f"{use_split!r} data"
        )
    return GoldTable(rows, sha, p.name, use_split if has_split else None, notes)
