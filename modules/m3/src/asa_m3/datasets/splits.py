"""Speaker-disjoint role assignment for the multi-dataset plan, with the leakage invariants checked in code.

Roles (one per speaker, speakers keyed as ``dataset:speaker_id``):

* ``m3_stage1_train``: L2-ARCTIC non-Vietnamese speakers, EpaDB official train speakers, TIMIT train.
* ``vn_loso``: the four L2-ARCTIC Vietnamese speakers; train/test inside it follows the frozen LOSO folds.
* ``m4_calibration_dev``: speakers M3 never trains on (EpaDB test half, speechocean762 train split).
* ``test_epadb``, ``test_speechocean762``, ``test_gmu_vietnamese``: locked benchmarks.
* ``unused``: TIMIT test (no benchmark is defined on it).
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

M3_TRAIN_ROLES = frozenset({"m3_stage1_train", "vn_loso"})
DEV_ROLES = frozenset({"m4_calibration_dev"})
TEST_ROLES = frozenset({"test_epadb", "test_speechocean762", "test_gmu_vietnamese", "test_buckeye_native"})
EPADB_DEV_SALT = "asa-epadb-m4dev-v1"
EPADB_DEV_SPEAKERS = 10
BUCKEYE_TEST_SALT = "asa-buckeye-test-v1"
BUCKEYE_TEST_SPEAKERS = 4
SPLIT_VERSION = "1.0.0"


def speaker_key(row: dict[str, str]) -> str:
    return f"{row['dataset']}:{row['speaker_id']}"


def _source_split(row: dict[str, str]) -> str:
    return str(json.loads(row["meta_json"] or "{}").get("source_split", ""))


def epadb_dev_speakers(official_test_speakers: set[str]) -> set[str]:
    """Deterministic half of the official EpaDB test speakers used for M4 calibration."""
    ranked = sorted(official_test_speakers, key=lambda s: hashlib.sha256(f"{EPADB_DEV_SALT}:{s}".encode()).hexdigest())
    return set(ranked[:EPADB_DEV_SPEAKERS])


def buckeye_test_speakers(speakers: set[str]) -> set[str]:
    """Deterministic Buckeye speakers held out as the native-English test set."""
    ranked = sorted(speakers, key=lambda s: hashlib.sha256(f"{BUCKEYE_TEST_SALT}:{s}".encode()).hexdigest())
    return set(ranked[:BUCKEYE_TEST_SPEAKERS])


def role_for(row: dict[str, str], epadb_dev: set[str], buckeye_test: frozenset[str] = frozenset()) -> str:
    dataset, split = row["dataset"], _source_split(row)
    if dataset == "l2arctic":
        return "vn_loso" if row["l1"] == "Vietnamese" else "m3_stage1_train"
    if dataset == "epadb":
        if split == "train":
            return "m3_stage1_train"
        return "m4_calibration_dev" if row["speaker_id"] in epadb_dev else "test_epadb"
    if dataset == "speechocean762":
        return "m4_calibration_dev" if split == "train" else "test_speechocean762"
    if dataset == "gmu":
        return "test_gmu_vietnamese"
    if dataset == "timit":
        return "m3_stage1_train" if split == "train" else "unused"
    if dataset == "buckeye":
        return "test_buckeye_native" if row["speaker_id"] in buckeye_test else "m3_stage1_train"
    raise ValueError(f"No split rule for dataset {dataset!r}")


def assign_roles(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    epadb_test = {r["speaker_id"] for r in rows if r["dataset"] == "epadb" and _source_split(r) == "test"}
    dev = epadb_dev_speakers(epadb_test)
    buckeye = frozenset(buckeye_test_speakers({r["speaker_id"] for r in rows if r["dataset"] == "buckeye"}))
    return [{**row, "split_role": role_for(row, dev, buckeye)} for row in rows]


def speakers_by_role(rows: list[dict[str, str]]) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        roles[row["split_role"]].add(speaker_key(row))
    return roles


def check_invariants(rows: list[dict[str, str]], vn_folds: dict | None = None) -> None:
    """Raise AssertionError on any speaker leakage between M3 training, M4 calibration and test benchmarks."""
    role_of: dict[str, str] = {}
    for row in rows:
        key = speaker_key(row)
        if role_of.setdefault(key, row["split_role"]) != row["split_role"]:
            raise AssertionError(f"Speaker {key} has more than one role")
    roles = speakers_by_role(rows)
    m3_train = set().union(*(roles[r] for r in M3_TRAIN_ROLES))
    dev = set().union(*(roles[r] for r in DEV_ROLES))
    tests = set().union(*(roles[r] for r in TEST_ROLES))
    if m3_train & dev:
        raise AssertionError(f"M3 training speakers used for M4 calibration: {sorted(m3_train & dev)}")
    if (m3_train | dev) & tests:
        raise AssertionError(f"Train/dev speakers inside a test benchmark: {sorted((m3_train | dev) & tests)}")
    for row in rows:
        if row["dataset"] == "gmu" and row["split_role"] != "test_gmu_vietnamese":
            raise AssertionError("Every GMU Vietnamese speaker must stay in the locked external test")
        if row["dataset"] == "speechocean762" and _source_split(row) == "test" and row["split_role"] != "test_speechocean762":
            raise AssertionError("The official speechocean762 test split must stay locked")
    if vn_folds is not None:
        vn = {s.split(":", 1)[1] for s in roles["vn_loso"]}
        if set(vn_folds["speakers"]) != vn:
            raise AssertionError(f"LOSO fold speakers {vn_folds['speakers']} differ from vn_loso speakers {sorted(vn)}")
        fold_ids = {s["sample_id"] for fold in vn_folds["folds"] for s in fold["samples"]}
        vn_ids = {r["utterance_id"] for r in rows if r["split_role"] == "vn_loso"}
        if vn_ids != fold_ids:
            raise AssertionError(f"vn_loso utterances differ from the frozen LOSO folds ({len(vn_ids)} vs {len(fold_ids)})")
        for fold in vn_folds["folds"]:
            if fold["test_speaker"] in set(fold["train_speakers"]) | set(fold["validation_speakers"]):
                raise AssertionError(f"LOSO fold {fold['fold']} trains on its test speaker")


def split_summary(rows: list[dict[str, str]], manifest_sha256: str) -> dict:
    roles = speakers_by_role(rows)
    utterances: dict[str, int] = defaultdict(int)
    for row in rows:
        utterances[row["split_role"]] += 1
    return {
        "version": SPLIT_VERSION,
        "manifest_sha256": manifest_sha256,
        "epadb_dev_rule": f"sha256('{EPADB_DEV_SALT}:<speaker>') ascending, first {EPADB_DEV_SPEAKERS} official test speakers",
        "roles": {role: {"speakers": sorted(keys), "n_speakers": len(keys), "n_utterances": utterances[role]}
                  for role, keys in sorted(roles.items())},
    }


def write_split_summary(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
