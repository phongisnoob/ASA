"""M4 configuration.

All numerical assumptions live here (and in the YAML files) - never inside the
algorithms.  Unknown keys are rejected so typos cannot silently change
behaviour.  None of the defaults below is a scientifically validated decision
threshold; they are engineering tolerances or policy switches (see
``docs/algorithm.md``).
"""

from __future__ import annotations

import hashlib
import json
import math
import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

from .exceptions import ConfigError

PRIMARY_SCORES = ("mean_log_margin", "peak_log_margin")
CALIBRATION_FEATURES = ("log_margin", "peak_log_margin", "target_mean_log_posterior")
# Inter-phone insertion calibrators (detection.insertion_scorer) score gaps, not phones.
INSERTION_CALIBRATION_FEATURE = "insertion_gap_score"
CALIBRATION_METHODS = ("auto", "global_threshold", "phone_specific_threshold", "platt", "isotonic")


@dataclass
class InventoryConfig:
    path: str | None = None  # M2 configs/phone_to_id.json; None -> bundled UNVERIFIED default
    expected_id: str = "asa-arpabet-cmu39"
    expected_version: str = "1.0.0"
    ctc_blank_id: int = 0
    require_verified: bool = False  # abort unless the FULL phone map was loaded from a file


@dataclass
class SchemaConfig:
    m2_schema_versions: tuple[str, ...] = ("1.0",)
    m3_schema_versions: tuple[str, ...] = ("1.0",)


@dataclass
class InputCheckConfig:
    require_audio_hash_match: bool = False  # True: abort when hashes are not comparable
    allow_missing_speaker_id: bool = True


@dataclass
class ScoreConfig:
    probability_range_tolerance: float = 1e-6
    prob_row_sum_tolerance: float = 1e-3
    log_prob_upper_tolerance: float = 1e-6
    log_prob_lse_tolerance: float = 1e-3
    renormalize_invalid_probabilities: bool = False  # never silent: adds a warning when True
    log_floor: float = 1e-12  # floor used only when log() is taken of probabilities


@dataclass
class TimingConfig:
    audio_duration_tolerance_seconds: float = 0.05  # engineering tolerance for end padding
    monotonic_tolerance_seconds: float = 1e-6


@dataclass
class AlignmentQCConfig:
    accepted_statuses: tuple[str, ...] = ("success",)
    on_unusable: str = "mark"  # "mark" -> emit insufficient_alignment_quality, "abort" -> raise
    error_severities: tuple[str, ...] = ("error", "fatal")
    # M2 flag-code vocabulary is NOT verified; extend these after reading M2 docs/data_contract.md
    error_flag_codes: tuple[str, ...] = ()
    info_flag_codes: tuple[str, ...] = ("variant_unselected",)
    word_blocking_flag_codes: tuple[str, ...] = ()
    interval_tolerance_seconds: float = 1e-3


@dataclass
class FrameMappingConfig:
    min_usable_frames: int = 1  # data-availability condition, not a pronunciation threshold
    min_overlap_seconds: float = 0.0
    numeric_epsilon_seconds: float = 1e-9  # overlaps <= this are floating-point noise, not evidence
    boundary_margin_seconds: float = 0.0  # trim each side of the M2 interval (sensitivity analysis)
    boundary_start_offset_seconds: float = 0.0  # perturbation, sensitivity analysis only
    boundary_end_offset_seconds: float = 0.0


@dataclass
class ScoringConfig:
    epsilon: float = 1e-8
    primary_score: str = "mean_log_margin"


@dataclass
class SequenceConfig:
    use_m3_decoded: bool = True
    allow_m4_greedy_decode: bool = True  # decode M3 posteriors (never M2) if M3 sent no sequence
    match_cost: float = 0.0
    substitution_cost: float = 1.0
    deletion_cost: float = 1.0
    insertion_cost: float = 1.0
    time_tiebreak: bool = True
    allowed_decoding_modes: tuple[str, ...] = ("ctc_greedy", "ctc_beam", "unconstrained_other")


@dataclass
class CalibrationRefConfig:
    artifact_path: str | None = None  # None -> score-only mode (scored_uncalibrated)


@dataclass
class InsertionScoringConfig:
    # Fitted inter-phone insertion combiner (detection.insertion_scorer, v3 Phase 4). None keeps
    # the default output: no ``insertion_gap_scores`` and an unchanged config hash.
    combiner_path: str | None = None


@dataclass
class SensitivityConfig:
    shift_seconds: tuple[float, ...] = (0.01, 0.02)  # exploration values, not meaningful limits


@dataclass
class OutputConfig:
    include_timestamp: bool = False  # False keeps outputs byte-reproducible
    indent: int = 2


@dataclass
class LoggingConfig:
    level: str = "INFO"


@dataclass
class M4Config:
    inventory: InventoryConfig = field(default_factory=InventoryConfig)
    schema: SchemaConfig = field(default_factory=SchemaConfig)
    input_checks: InputCheckConfig = field(default_factory=InputCheckConfig)
    scores: ScoreConfig = field(default_factory=ScoreConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    alignment_qc: AlignmentQCConfig = field(default_factory=AlignmentQCConfig)
    frame_mapping: FrameMappingConfig = field(default_factory=FrameMappingConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    calibration: CalibrationRefConfig = field(default_factory=CalibrationRefConfig)
    insertion_scoring: InsertionScoringConfig = field(default_factory=InsertionScoringConfig)
    sensitivity: SensitivityConfig = field(default_factory=SensitivityConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        _require(self.scoring.primary_score in PRIMARY_SCORES, "scoring.primary_score invalid")
        _require(self.scoring.epsilon > 0, "scoring.epsilon must be > 0")
        _require(self.scores.log_floor > 0, "scores.log_floor must be > 0")
        _require(self.frame_mapping.min_usable_frames >= 1, "min_usable_frames must be >= 1")
        _require(self.frame_mapping.min_overlap_seconds >= 0, "min_overlap_seconds must be >= 0")
        _require(
            self.frame_mapping.numeric_epsilon_seconds >= 0, "numeric_epsilon_seconds must be >= 0"
        )
        _require(
            self.frame_mapping.boundary_margin_seconds >= 0, "boundary_margin_seconds must be >= 0"
        )
        _require(self.alignment_qc.on_unusable in ("mark", "abort"), "on_unusable: mark|abort")
        _require(self.inventory.ctc_blank_id >= 0, "ctc_blank_id must be >= 0")
        for name in ("match_cost", "substitution_cost", "deletion_cost", "insertion_cost"):
            _require(getattr(self.sequence, name) >= 0, f"sequence.{name} must be >= 0")
        _require(
            self.sequence.substitution_cost > self.sequence.match_cost,
            "substitution_cost must exceed match_cost",
        )
        _require(self.timing.audio_duration_tolerance_seconds >= 0, "duration tolerance >= 0")
        _require(
            self.logging.level.upper() in ("DEBUG", "INFO", "WARNING", "ERROR"),
            "logging.level invalid",
        )
        for d in self.sensitivity.shift_seconds:
            _require(math.isfinite(d) and d > 0, "sensitivity.shift_seconds must be > 0")


@dataclass
class CalibrationSettings:
    """Settings of the ``calibrate`` command (``configs/calibration.yaml``)."""

    method: str = "auto"
    feature: str = "log_margin"
    objective: str = "f1"  # f1 | youden | recall_at_frr
    uncertain_band_width: float = 0.0  # policy choice, 0 = no uncertain band
    tune_uncertain_band: bool = False
    min_selective_coverage: float = 4 / 5
    max_frr: float = 5 / 100
    min_total_instances: int = 100
    min_class_instances: int = 20
    min_phone_instances: int = 30
    min_phone_class_instances: int = 5
    min_isotonic_instances: int = 500
    cv_folds: int = 5
    seed: int = 0
    logistic_l2: float = 1e-4
    # method=auto prefers the simplest method whose CV F1 is within this tolerance of the best
    cv_selection_tolerance: float = 0.01
    split_column: str = "split"
    dev_split_value: str = "dev"

    def validate(self) -> None:
        _require(self.method in CALIBRATION_METHODS, f"method must be one of {CALIBRATION_METHODS}")
        _require(
            self.feature in (*CALIBRATION_FEATURES, INSERTION_CALIBRATION_FEATURE),
            "feature invalid",
        )
        _require(
            self.objective in ("f1", "youden", "recall_at_frr"),
            "objective must be f1|youden|recall_at_frr",
        )
        _require(self.uncertain_band_width >= 0, "uncertain_band_width must be >= 0")
        _require(0 <= self.min_selective_coverage <= 1, "min_selective_coverage must be in [0, 1]")
        _require(0 <= self.max_frr <= 1, "max_frr must be in [0, 1]")
        _require(self.cv_folds >= 2, "cv_folds must be >= 2")
        _require(self.logistic_l2 >= 0, "logistic_l2 must be >= 0")
        _require(self.cv_selection_tolerance >= 0, "cv_selection_tolerance must be >= 0")


@dataclass
class EvaluationSettings:
    min_group_size: int = 30  # groups smaller than this report counts only
    ece_bins: int = 10
    split_column: str = "split"
    eval_split_value: str = "test"

    def validate(self) -> None:
        _require(self.min_group_size >= 1, "min_group_size must be >= 1")
        _require(self.ece_bins >= 1, "ece_bins must be >= 1")


def _require(cond: bool, message: str) -> None:
    if not cond:
        raise ConfigError(message)


def _build[T](cls: type[T], data: Any, where: str) -> T:
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in fields(typing.cast(Any, cls))}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(known)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints[name]
        if is_dataclass(hint):
            kwargs[name] = _build(typing.cast(type, hint), value, f"{where}.{name}")
        elif typing.get_origin(hint) is tuple:
            if not isinstance(value, (list, tuple)):
                raise ConfigError(f"{where}.{name}: expected a list")
            kwargs[name] = tuple(value)
        else:
            origin = typing.get_origin(hint)
            if origin in (typing.Union, types.UnionType):
                allowed = typing.get_args(hint)
                if value is not None and not isinstance(
                    value, tuple(a for a in allowed if a is not type(None))
                ):
                    raise ConfigError(f"{where}.{name}: bad type {type(value).__name__}")
            elif hint is float and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            elif hint in (int, float, str, bool) and (
                not isinstance(value, hint) or (hint is not bool and isinstance(value, bool))
            ):
                raise ConfigError(f"{where}.{name}: expected {hint.__name__}, got {value!r}")
            kwargs[name] = value
    return cls(**kwargs)


def _load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read config {path}: {exc}") from exc
    return data or {}


def load_config(path: str | Path | None = None) -> M4Config:
    cfg = _build(M4Config, _load_yaml(path) if path else {}, "config")
    cfg.validate()
    return cfg


def load_calibration_settings(path: str | Path | None = None) -> CalibrationSettings:
    s = _build(CalibrationSettings, _load_yaml(path) if path else {}, "calibration_settings")
    s.validate()
    return s


def load_evaluation_settings(path: str | Path | None = None) -> EvaluationSettings:
    s = _build(EvaluationSettings, _load_yaml(path) if path else {}, "evaluation_settings")
    s.validate()
    return s


def config_to_dict(cfg: Any) -> dict[str, Any]:
    data = asdict(cfg)
    # Opt-in sections are left out at their defaults, so default outputs and hashes are unchanged.
    if isinstance(cfg, M4Config) and cfg.insertion_scoring == InsertionScoringConfig():
        data.pop("insertion_scoring")
    return data


def config_hash(cfg: Any) -> str:
    payload = json.dumps(config_to_dict(cfg), sort_keys=True, default=list)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
