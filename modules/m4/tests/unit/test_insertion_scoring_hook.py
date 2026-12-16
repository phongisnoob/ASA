"""Opt-in insertion combiner in the analysis (M4Config.insertion_scoring); off by default."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from asa_m4.config import InsertionScoringConfig, config_hash, config_to_dict, load_config
from asa_m4.detection.insertion_scorer import (
    ALIGNED_INSERTION,
    COMBINER_KIND,
    FEATURES,
    load_combiner,
)
from asa_m4.exceptions import ConfigError
from conftest import run
from fixtures.synthetic import build_sample


def _combiner(path: Path, features: tuple[str, ...], **changes: object) -> Path:
    n = len(features)
    weights = [0.0] * n + [-2.0]
    weights[features.index("peak_insert")] = 3.0
    if ALIGNED_INSERTION in features:
        weights[features.index(ALIGNED_INSERTION)] = 4.0
    data = {
        "kind": COMBINER_KIND,
        "features": list(features),
        "mean": [0.0] * n,
        "scale": [1.0] * n,
        "weights": weights,
        **changes,
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_default_config_has_no_insertion_scores_and_an_unchanged_hash(tmp_path, cfg):
    assert "insertion_scoring" not in config_to_dict(cfg)
    result = run(build_sample(insertions={1: "AH"}), tmp_path, cfg)
    assert "insertion_gap_scores" not in result
    on = replace(cfg, insertion_scoring=InsertionScoringConfig(str(tmp_path / "c.json")))
    assert config_hash(on) != config_hash(cfg)
    assert config_to_dict(on)["insertion_scoring"]["combiner_path"].endswith("c.json")


@pytest.mark.parametrize("features", [FEATURES, (*FEATURES, ALIGNED_INSERTION)])
def test_configured_combiner_scores_every_gap(tmp_path, cfg, features):
    path = _combiner(tmp_path / "combiner.json", features)
    on = replace(cfg, insertion_scoring=InsertionScoringConfig(str(path)))
    sample = build_sample(insertions={1: "AH"})
    result = run(sample, tmp_path, on)
    plain = run(sample, tmp_path / "plain", cfg)

    scores = result["insertion_gap_scores"]
    n_phones = len(result["phone_results"])
    assert [row["after_phone_index"] for row in scores] == list(range(-1, n_phones))
    assert all(0.0 <= row["insertion_score"] <= 1.0 for row in scores)
    assert all(row["end_time"] >= row["start_time"] for row in scores)
    # the inserted AH after canonical phone 1 is the strongest gap
    best = max(scores, key=lambda row: row["insertion_score"])
    assert best["after_phone_index"] == 1 and best["predicted_phone"] == "AH"
    # everything else in the analysis is unchanged
    for key in ("phone_results", "insertion_candidates", "word_results", "summary"):
        assert result[key] == plain[key]


def test_combiner_artifact_is_validated(tmp_path):
    with pytest.raises(ConfigError, match="is not an"):
        load_combiner(_combiner(tmp_path / "a.json", FEATURES, kind="something_else"))
    with pytest.raises(ConfigError, match="features must be"):
        load_combiner(_combiner(tmp_path / "b.json", FEATURES[:3]))
    with pytest.raises(ConfigError, match="one value per feature"):
        load_combiner(_combiner(tmp_path / "c.json", FEATURES, mean=[0.0]))
    with pytest.raises(ConfigError, match="positive scales"):
        load_combiner(_combiner(tmp_path / "d.json", FEATURES, scale=[0.0] * len(FEATURES)))
    with pytest.raises(ConfigError, match="Cannot read"):
        load_combiner(tmp_path / "missing.json")
    model, features = load_combiner(_combiner(tmp_path / "ok.json", FEATURES))
    assert features == FEATURES and model.weights is not None
    assert np.isfinite(model.logit(np.zeros((1, len(FEATURES))))).all()


def test_insertion_scoring_can_be_enabled_from_yaml(tmp_path):
    path = _combiner(tmp_path / "combiner.json", FEATURES)
    yaml_file = tmp_path / "m4.yaml"
    yaml_file.write_text(f"insertion_scoring:\n  combiner_path: '{path.as_posix()}'\n", "utf-8")
    assert load_config(yaml_file).insertion_scoring.combiner_path == path.as_posix()


def test_combiner_is_read_from_disk_once_per_file_version(tmp_path, cfg, monkeypatch):
    from asa_m4.detection import insertion_scorer

    reads: list[Path] = []
    real = insertion_scorer.load_combiner

    def counting(path):
        reads.append(Path(path))
        return real(path)

    monkeypatch.setattr(insertion_scorer, "load_combiner", counting)
    path = _combiner(tmp_path / "combiner.json", FEATURES)
    on = replace(cfg, insertion_scoring=InsertionScoringConfig(str(path)))
    sample = build_sample(insertions={1: "AH"})
    first = [run(sample, tmp_path / f"u{i}", on)["insertion_gap_scores"] for i in range(3)]
    assert len(reads) == 1
    assert first[0] == first[1] == first[2]
    # a changed file on disk is read again
    _combiner(path, FEATURES, l2=2.5)
    run(sample, tmp_path / "after", on)
    assert len(reads) == 2
