"""End-to-end tests through the public CLI.  ALL DATA IS SYNTHETIC (tests/fixtures/synthetic.py).

Nothing asserted here is a performance claim about ASA: the synthetic posteriors are trivially
separable, so perfect metrics below only prove that the plumbing (joins, splits, leakage guards,
calibration application) is wired correctly.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from asa_m4.cli import main
from asa_m4.schemas.m4_output import validate_output
from conftest import subdir
from fixtures.synthetic import INV, build_sample

pytestmark = pytest.mark.synthetic

M4 = Path(__file__).resolve().parents[2]
ROOT = M4


def _env(module: Path) -> dict[str, str]:
    env = os.environ.copy()
    source = str(module / "src")
    env["PYTHONPATH"] = source + os.pathsep + env.get("PYTHONPATH", "")
    return env

CORPUS_WORDS = [
    ("think", ["TH", "IH1", "NG", "K"]),
    ("sing", ["S", "IH1", "NG"]),
    ("this", ["DH", "IH1", "S"]),
]
PHONES = sorted(INV.phone_to_id)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _has_key(obj, key):
    if isinstance(obj, dict):
        return key in obj or any(_has_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_key(v, key) for v in obj)
    return False


# ------------------------------------------------------------------------------ single sample
def test_cli_analyze_writes_valid_deterministic_json_and_leaves_m2_untouched(tmp_path, capsys):
    smp = build_sample(substitutions={0: "S"})
    m2p, m3j, m3z = smp.write(tmp_path)
    m2_before = m2p.read_bytes()
    outs = []
    for name in ("o1.json", "o2.json"):
        rc = main(
            [
                "analyze",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3j),
                "--m3-scores",
                str(m3z),
                "--output",
                str(tmp_path / name),
                "--quiet",
            ]
        )
        assert rc == 0
        outs.append((tmp_path / name).read_bytes())
    assert outs[0] == outs[1]  # byte-for-byte reproducible (no timestamp by default)
    assert m2p.read_bytes() == m2_before
    res = json.loads(outs[0])
    assert validate_output(res) == []
    assert res["analysis_status"] == "scored_uncalibrated" and res["sample_id"] == "S001"
    inv_block = res["phone_inventory"]
    # bundled default inventory + 4 observed ids: a PARTIAL match, never "verified"
    assert inv_block["verification"] == "observed_ids_match_partial_only"
    assert inv_block["full_mapping_loaded_from_file"] is False
    assert (inv_block["n_distinct_phones_observed"], inv_block["n_unobserved_phones"]) == (4, 35)
    assert inv_block["n_phones_in_inventory"] == 39 and len(inv_block["fingerprint_sha256"]) == 64
    assert res["provenance"]["inputs"]["m2_json_sha256"]
    assert not _has_key(
        res, "realized_phone"
    )  # M4 never emits a ground-truth-looking 'realized_phone' property
    first = res["phone_results"][0]
    assert first["target_phone"] == "TH" and first["best_competing_phone"] == "S"
    assert first["error_candidate"]["hypothesis_phone"] == "S" and first["decision"] == "uncertain"


def test_cli_analyze_prints_text_summary(tmp_path, capsys):
    m2p, m3j, m3z = build_sample(substitutions={0: "S"}).write(tmp_path)
    assert (
        main(
            [
                "analyze",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3j),
                "--output",
                str(tmp_path / "o.json"),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "scored_uncalibrated" in out and "substitution->S" in out and "NOT definitive" in out


def test_cli_missing_m3_is_a_clear_error_not_fake_data(tmp_path, capsys):
    m2p, *_ = build_sample().write(tmp_path)
    rc = main(["analyze", "--m2-json", str(m2p), "--output", str(tmp_path / "o.json")])
    err = capsys.readouterr().err
    assert rc == 2 and "M3InputMissingError" in err and "will not fabricate" in err
    assert not (tmp_path / "o.json").exists()


def test_cli_validate_reports_and_sets_exit_code(tmp_path, capsys):
    m2p, m3j, m3z = build_sample().write(tmp_path)
    assert (
        main(["validate", "--m2-json", str(m2p), "--m3-json", str(m3j), "--m3-scores", str(m3z)])
        == 0
    )
    rep = json.loads(capsys.readouterr().out)
    assert (
        rep["inputs_valid"]
        and rep["alignment_usable_for_diagnosis"]
        and rep["m3"]["softmax_applied"] is False
    )
    bad = build_sample(alignment_status="failed", sample_id="S002")
    m2b, m3jb, m3zb = bad.write(tmp_path)
    assert main(["validate", "--m2-json", str(m2b), "--m3-json", str(m3jb)]) == 1
    # mismatching recordings are refused outright
    assert (
        main(
            [
                "analyze",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3jb),
                "--output",
                str(tmp_path / "x.json"),
            ]
        )
        == 2
    )


@pytest.mark.parametrize("scores_type", ["logits", "log_probabilities"])
def test_cli_declared_score_types(tmp_path, scores_type):
    smp = build_sample(substitutions={0: "S"})
    m2p, m3j, m3z = smp.write(tmp_path, scores_type=scores_type)
    assert (
        main(
            [
                "analyze",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3j),
                "--output",
                str(tmp_path / "o.json"),
                "--quiet",
            ]
        )
        == 0
    )
    res = read(tmp_path / "o.json")
    assert res["provenance"]["m3_processing"] == {
        "scores_type_declared": scores_type,
        "softmax_applied": scores_type == "logits",
    }
    assert res["phone_results"][0]["best_competing_phone"] == "S"


def test_cli_wrong_declared_type_is_rejected(tmp_path, capsys):
    m2p, m3j, m3z = build_sample().write(tmp_path, scores_type="logits")
    meta = read(m3j)
    meta["scores_type"] = "probabilities"
    m3j.write_text(json.dumps(meta))
    assert (
        main(
            [
                "analyze",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3j),
                "--output",
                str(tmp_path / "o.json"),
            ]
        )
        == 2
    )
    assert "ScoreValidationError" in capsys.readouterr().err


def test_cli_inventory_file_must_agree_with_m2_ids(tmp_path, capsys):
    m2p, m3j, m3z = build_sample().write(tmp_path)
    swapped = dict(INV.phone_to_id)
    swapped["TH"], swapped["IH"] = swapped["IH"], swapped["TH"]
    inv_path = tmp_path / "phone_to_id.json"
    inv_path.write_text(
        json.dumps(
            {
                "inventory_id": INV.inventory_id,
                "version": INV.version,
                "ctc_blank_id": 0,
                "phone_to_id": swapped,
            }
        )
    )
    rc = main(
        [
            "analyze",
            "--m2-json",
            str(m2p),
            "--m3-json",
            str(m3j),
            "--phone-to-id",
            str(inv_path),
            "--output",
            str(tmp_path / "o.json"),
        ]
    )
    assert rc == 2 and "InventoryMismatchError" in capsys.readouterr().err


def test_cli_sensitivity(tmp_path, capsys):
    m2p, m3j, m3z = build_sample(substitutions={0: "S"}).write(tmp_path)
    assert (
        main(
            [
                "sensitivity",
                "--m2-json",
                str(m2p),
                "--m3-json",
                str(m3j),
                "--output",
                str(tmp_path / "sens.json"),
            ]
        )
        == 0
    )
    rep = read(tmp_path / "sens.json")
    assert (
        rep["kind"] == "asa_m4_boundary_sensitivity" and "NOT boundary-independent" in rep["note"]
    )
    assert set(rep["perturbations"]) == {
        f"{k}_{d}s"
        for k in ("shift_earlier", "shift_later", "shrink", "expand")
        for d in ("0.01", "0.02")
    }
    shift = rep["perturbations"]["shift_later_0.02s"]
    assert shift["n_phones_compared"] == 4 and shift["mean_abs_delta_log_margin"] is not None
    # Shrinking stays inside each homogeneous synthetic segment => scores cannot move ...
    shrink = rep["perturbations"]["shrink_0.01s"]
    assert (
        shrink["mean_abs_delta_log_margin"] == pytest.approx(0.0)
        and shrink["n_best_competitor_changed"] == 0
    )
    # ... while shifting by a full frame pulls the NEIGHBOURING phone into the window:
    # M4 is boundary dependent and the analysis must expose that (never hide it).
    assert (
        shift["mean_abs_delta_log_margin"] > 1.0
        and shift["max_abs_delta_log_margin"] > shift["mean_abs_delta_log_margin"] - 1e-9
    )


def test_analyze_dir_collects_failures_instead_of_hiding_them(tmp_path, capsys):
    m2d, m3d, out = subdir(tmp_path, "m2"), subdir(tmp_path, "m3"), tmp_path / "out"
    build_sample(sample_id="S001", substitutions={0: "S"}).write(m2d)
    for f in m2d.glob("S001.m3.*"):
        f.rename(m3d / f.name)
    build_sample(sample_id="S002").write(m2d)  # S002 has no M3 in m3d
    for f in m2d.glob("S002.m3.*"):
        f.unlink()
    rc = main(["analyze-dir", "--m2-dir", str(m2d), "--m3-dir", str(m3d), "--output-dir", str(out)])
    rep = read(out / "batch_report.json")
    assert rc == 1 and rep["n_samples"] == 2 and rep["n_failed"] == 1
    status = {e["sample"]: e for e in rep["entries"]}
    assert (
        status["S001"]["status"] == "ok" and status["S002"]["error_type"] == "M3InputMissingError"
    )
    assert (out / "S001_mdd.json").exists() and not (out / "S002_mdd.json").exists()


# ----------------------------------------------------------------------- full synthetic study
def _make_corpus(root: Path, n_speakers=48, seed=7):
    rng = np.random.default_rng(seed)
    m2d, m3d = subdir(root, "m2"), subdir(root, "m3")
    l1s = ["ARA", "MAN", "KOR", "SPA"]
    speakers = {f"SPK{i:02d}": l1s[i % 4] for i in range(n_speakers)}
    gold = []  # (sample, speaker, phone_index, label, target, realized, l1)
    for i, (spk, l1) in enumerate(speakers.items()):
        subs, cidx = {}, 0
        for _, phones in CORPUS_WORDS:
            for ph in phones:
                base = ph.rstrip("012")
                if rng.random() < 0.3:
                    subs[cidx] = str(rng.choice([p for p in PHONES if p != base]))
                gold.append(
                    (
                        f"U{i:03d}",
                        spk,
                        cidx,
                        "substitution" if cidx in subs else "correct",
                        base,
                        subs.get(cidx, ""),
                        l1,
                    )
                )
                cidx += 1
        build_sample(
            sample_id=f"U{i:03d}", speaker_id=spk, words=CORPUS_WORDS, substitutions=subs
        ).write(m2d)
    for f in list(m2d.glob("*.m3.*")):
        f.rename(m3d / f.name)
    return m2d, m3d, speakers, gold


def _set_m3_provenance(m3d: Path, **overrides) -> None:
    for f in m3d.glob("*.m3.json"):
        meta = json.loads(f.read_text(encoding="utf-8"))
        meta["model_provenance"] = {
            "checkpoint_sha256": "a" * 64,
            "checkpoint_fold": 1,
            "checkpoint_seed": 42,
            "held_out_speaker": "HQTV",
            "hidden_state_layer": 18,
            "resolved_model_revision": "rev-1",
            **overrides,
        }
        f.write_text(json.dumps(meta), encoding="utf-8")


def test_cli_calibration_is_scoped_to_the_m3_checkpoint(tmp_path, capsys):
    m2d, m3d, _speakers, gold = _make_corpus(tmp_path, n_speakers=24)
    _set_m3_provenance(m3d)
    gold_csv = tmp_path / "gold.csv"
    with open(gold_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        header = ["sample_id", "speaker_id", "phone_index", "label", "target_phone"]
        w.writerow([*header, "realized_phone", "split"])
        for sid, spk, pi, label, tgt, real, _l1 in gold:
            w.writerow([sid, spk, pi, label, tgt, real, "dev"])
    cal_cfg = tmp_path / "calibration.yaml"
    cal_cfg.write_text(
        yaml.safe_dump(
            {
                "min_total_instances": 50,
                "min_class_instances": 10,
                "min_phone_instances": 10,
                "min_phone_class_instances": 3,
                "cv_folds": 3,
                "min_isotonic_instances": 100,
            }
        )
    )
    preds = tmp_path / "pred"
    analyze = ["analyze-dir", "--m2-dir", str(m2d), "--m3-dir", str(m3d)]
    assert main([*analyze, "--output-dir", str(preds)]) == 0
    calibrate = ["calibrate", "--predictions", str(preds), "--annotations", str(gold_csv),
                 "--calibration-config", str(cal_cfg)]  # fmt: skip
    artifact = tmp_path / "calibration.json"
    assert main([*calibrate, "--output", str(artifact)]) == 0
    dev = read(artifact)["development_data"]
    assert dev["m3_checkpoint_sha256"] == "a" * 64
    assert (dev["outer_fold_speaker"], dev["outer_seed"]) == ("HQTV", 42)
    assert (dev["m3_hidden_state_layer"], dev["m3_encoder_revision"]) == (18, "rev-1")
    assert dev["m3_temperature"] == 1.0  # M3 omits the field when it does not scale

    # predictions made at T = 1.5 give an artifact that applies at T = 1.5 only
    _set_m3_provenance(m3d, temperature=1.5)
    preds_t, artifact_t = tmp_path / "pred_t", tmp_path / "calibration_t.json"
    assert main([*analyze, "--output-dir", str(preds_t)]) == 0
    calibrate_t = [*calibrate, "--output", str(artifact_t)]
    calibrate_t[calibrate_t.index(str(preds))] = str(preds_t)
    assert main(calibrate_t) == 0
    assert read(artifact_t)["development_data"]["m3_temperature"] == 1.5
    with_t = [*analyze, "--calibration", str(artifact_t), "--output-dir"]
    assert main([*with_t, str(tmp_path / "same_t")]) == 0
    _set_m3_provenance(m3d)
    assert main([*with_t, str(tmp_path / "other_t")]) != 0

    # the artifact is refused for scores from another checkpoint
    _set_m3_provenance(m3d, checkpoint_sha256="b" * 64)
    out = tmp_path / "other"
    assert main([*analyze, "--output-dir", str(out), "--calibration", str(artifact)]) != 0
    errors = {e.get("error_type") for e in read(out / "batch_report.json")["entries"]}
    assert errors == {"CalibrationScopeError"}
    assert not any(
        read(f).get("analysis_status") == "scored_calibrated" for f in out.glob("*_mdd.json")
    )

    # predictions from two checkpoints cannot be calibrated together
    first = preds / "U000_mdd.json"
    original = read(first)
    mixed = read(first)
    mixed["provenance"]["m3_model_provenance"]["checkpoint_sha256"] = "c" * 64
    first.write_text(json.dumps(mixed), encoding="utf-8")
    capsys.readouterr()
    assert main([*calibrate, "--output", str(tmp_path / "mixed.json")]) == 2
    assert "more than one M3 checkpoint" in capsys.readouterr().err

    # nor can predictions from one checkpoint at two posterior temperatures
    original["provenance"]["m3_model_provenance"]["temperature"] = 1.5
    first.write_text(json.dumps(original), encoding="utf-8")
    assert main([*calibrate, "--output", str(tmp_path / "mixed.json")]) == 2
    assert "m3_temperature" in capsys.readouterr().err
    assert not (tmp_path / "mixed.json").exists()


def test_full_synthetic_study_split_calibrate_evaluate_with_leakage_guards(tmp_path, capsys):
    m2d, m3d, speakers, gold = _make_corpus(tmp_path)

    # 1) speaker-independent split (no utterance-level random split)
    spk_csv = tmp_path / "speakers.csv"
    spk_csv.write_text(
        "speaker_id,l1\n" + "\n".join(f"{spk},{l1}" for spk, l1 in speakers.items()),
        encoding="utf-8",
    )
    split_csv = tmp_path / "split.csv"
    assert (
        main(
            [
                "make-split",
                "--speakers-csv",
                str(spk_csv),
                "--output",
                str(split_csv),
                "--fractions",
                "0.4,0.3,0.3",
                "--seed",
                "1",
            ]
        )
        == 0
    )
    split = {r["speaker_id"]: r["split"] for r in csv.DictReader(open(split_csv))}
    dev_spk = {s for s, v in split.items() if v == "dev"}
    test_spk = {s for s, v in split.items() if v == "test"}
    assert dev_spk and test_spk and not dev_spk & test_spk

    gold_csv = tmp_path / "gold.csv"
    with open(gold_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "sample_id",
                "speaker_id",
                "phone_index",
                "label",
                "target_phone",
                "realized_phone",
                "l1",
                "split",
            ]
        )
        for sid, spk, pi, label, tgt, real, l1 in gold:
            w.writerow([sid, spk, pi, label, tgt, real, l1, split[spk]])

    # 2) score-only predictions for everybody (no thresholds exist yet)
    pred0 = tmp_path / "pred_uncal"
    assert (
        main(
            ["analyze-dir", "--m2-dir", str(m2d), "--m3-dir", str(m3d), "--output-dir", str(pred0)]
        )
        == 0
    )

    # 3) calibrate on DEV rows only; forbidding the test speakers is enforced
    cal_cfg = tmp_path / "calibration.yaml"
    cal_cfg.write_text(
        yaml.safe_dump(
            {
                "min_total_instances": 50,
                "min_class_instances": 10,
                "min_phone_instances": 10,
                "min_phone_class_instances": 3,
                "cv_folds": 3,
                "min_isotonic_instances": 100,
            }
        )
    )
    test_list = tmp_path / "test_speakers.txt"
    test_list.write_text("\n".join(sorted(test_spk)))
    artifact = tmp_path / "calibration.json"
    assert (
        main(
            [
                "calibrate",
                "--predictions",
                str(pred0),
                "--annotations",
                str(gold_csv),
                "--output",
                str(artifact),
                "--calibration-config",
                str(cal_cfg),
                "--forbidden-speakers",
                str(test_list),
                "--created-at",
                "2000-01-01T00:00:00+00:00",
            ]
        )
        == 0
    )
    art = read(artifact)
    assert (
        set(art["development_data"]["speaker_ids"]) == dev_spk
    )  # exactly the dev speakers, no test speaker
    assert (
        art["development_data"]["split_filter"] == "dev"
        and art["development_data"]["annotation_sha256"]
    )
    assert (
        art["inventory"]["id"] == INV.inventory_id
        and art["metrics"]["cross_validation"] is not None
    )
    # forbidding the DEV speakers must trip the leakage guard
    dev_list = tmp_path / "dev_speakers.txt"
    dev_list.write_text("\n".join(sorted(dev_spk)))
    capsys.readouterr()
    assert (
        main(
            [
                "calibrate",
                "--predictions",
                str(pred0),
                "--annotations",
                str(gold_csv),
                "--output",
                str(tmp_path / "x.json"),
                "--calibration-config",
                str(cal_cfg),
                "--forbidden-speakers",
                str(dev_list),
            ]
        )
        == 2
    )
    assert "SpeakerLeakageError" in capsys.readouterr().err

    # 4) re-analyse with the artifact, evaluate on TEST rows only
    pred1 = tmp_path / "pred_cal"
    assert (
        main(
            [
                "analyze-dir",
                "--m2-dir",
                str(m2d),
                "--m3-dir",
                str(m3d),
                "--output-dir",
                str(pred1),
                "--calibration",
                str(artifact),
            ]
        )
        == 0
    )
    one = read(pred1 / "U000_mdd.json")
    assert (
        one["analysis_status"] == "scored_calibrated"
        and one["calibration"]["calibration_version"] == art["calibration_version"]
    )
    assert validate_output(one) == []
    out = tmp_path / "eval"
    assert (
        main(
            [
                "evaluate",
                "--predictions",
                str(pred1),
                "--gold",
                str(gold_csv),
                "--output",
                str(out),
                "--calibration",
                str(artifact),
            ]
        )
        == 0
    )
    rep = read(out / "evaluation.json")
    n_test_rows = sum(1 for g in gold if g[1] in test_spk)
    assert rep["n_gold_phone_rows"] == n_test_rows and rep["gold"]["split_filter"] == "test"
    assert rep["gold"]["n_speakers"] == len(test_spk)
    det = rep["detection_overall"]
    assert (
        det["n_gold"] == n_test_rows
        and det["coverage"] == 1.0
        and sum(det["counts"].values()) == n_test_rows
    )
    # synthetic posteriors are trivially separable => plumbing check only (NOT a performance claim)
    assert det["metrics"]["f1"] == 1.0 and rep["diagnosis"]["diagnosis_error_rate"] == 0.0
    assert set(rep["detection_per_l1"]) == {"ARA", "KOR", "MAN", "SPA"}
    assert (out / "confusion_matrix.csv").exists() and (out / "summary.txt").exists()

    # 5) evaluating the DEV split with an artifact fitted on it is refused
    ev_cfg = tmp_path / "evaluation.yaml"
    ev_cfg.write_text("eval_split_value: dev\nmin_group_size: 5\n")
    capsys.readouterr()
    assert (
        main(
            [
                "evaluate",
                "--predictions",
                str(pred1),
                "--gold",
                str(gold_csv),
                "--output",
                str(tmp_path / "bad"),
                "--calibration",
                str(artifact),
                "--evaluation-config",
                str(ev_cfg),
            ]
        )
        == 2
    )
    assert "SpeakerLeakageError" in capsys.readouterr().err


def test_calibrate_and_evaluate_without_usable_gold_labels(tmp_path, capsys):
    m2d, m3d, speakers, gold = _make_corpus(tmp_path, n_speakers=4)
    pred = tmp_path / "pred"
    assert (
        main(["analyze-dir", "--m2-dir", str(m2d), "--m3-dir", str(m3d), "--output-dir", str(pred)])
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "calibrate",
                "--predictions",
                str(pred),
                "--annotations",
                str(tmp_path / "nope.csv"),
                "--output",
                str(tmp_path / "c.json"),
            ]
        )
        == 2
    )
    assert "EvaluationError" in capsys.readouterr().err
    assert (
        main(
            [
                "evaluate",
                "--predictions",
                str(pred),
                "--gold",
                str(tmp_path / "nope.csv"),
                "--output",
                str(tmp_path / "e"),
            ]
        )
        == 2
    )
    only_test = tmp_path / "g.csv"
    only_test.write_text(
        "sample_id,speaker_id,phone_index,label,split\nU000,SPK00,0,correct,test\n"
    )
    assert (
        main(
            [
                "calibrate",
                "--predictions",
                str(pred),
                "--annotations",
                str(only_test),
                "--output",
                str(tmp_path / "c.json"),
            ]
        )
        == 2
    )
    assert "No gold rows" in capsys.readouterr().err  # test rows can never reach calibration


def test_make_split_cli_rejects_bad_input(tmp_path, capsys):
    p = tmp_path / "s.csv"
    p.write_text("name\nA\n")
    assert main(["make-split", "--speakers-csv", str(p), "--output", str(tmp_path / "o.csv")]) == 2


def test_readme_real_m2_command_requires_the_full_map(tmp_path, capsys):
    """Documented real-M2 invocation: --phone-to-id plus configs/real_m2.yaml."""
    m2p, m3j, m3z = build_sample(substitutions={0: "S"}).write(tmp_path)
    base = [
        "analyze",
        "--m2-json",
        str(m2p),
        "--m3-json",
        str(m3j),
        "--config",
        "configs/real_m2.yaml",
    ]
    # without --phone-to-id the bundled default is used => partial evidence only => refused
    assert main([*base, "--output", str(tmp_path / "a.json")]) == 2
    assert "require_verified" in capsys.readouterr().err
    # with the full map loaded from a file => accepted, and the provenance is recorded
    inv_file = tmp_path / "phone_to_id.json"
    inv_file.write_text(json.dumps({"<blank>": 0, **INV.phone_to_id}), encoding="utf-8")
    assert (
        main(
            [*base, "--phone-to-id", str(inv_file), "--output", str(tmp_path / "b.json"), "--quiet"]
        )
        == 0
    )
    block = read(tmp_path / "b.json")["phone_inventory"]
    assert block["verification"] == "full_mapping_loaded_from_file_and_observed_ids_match"
    assert (
        block["inventory_source"] == "phone_to_id.json"
        and block["id_version_declared_in_source"] is False
    )
    assert block["n_phones_in_inventory"] == 39 and block["inventory_source_sha256"]


def test_m4_loso_cli_smoke_writes_full_reports(tmp_path: Path) -> None:
    output = tmp_path / "loso-smoke"
    result = subprocess.run(
        [sys.executable, "-m", "asa_m4.cli", "evaluate-loso", "--smoke-test",
         "--output-dir", str(output)],
        cwd=ROOT, env=_env(M4), text=True, capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    assert report["synthetic_only"] is True
    assert len(report["runs"]) == 12
    assert len(report["per_run_metrics"]) == 12 * 5 * 2
    assert all(row["aurc"] is not None for row in report["per_run_metrics"])
    assert all("acoustic_only_diagnosis_rate" in row for row in report["per_run_metrics"])
    assert all("insertion_timestamp_rate" in row for row in report["per_run_metrics"])
    assert len(report["diagnosis_confusion_matrix"]) == 5 * 2 * 5 * 3
    all_rows = [
        row for row in report["diagnosis_confusion_matrix"]
        if row["held_out_speaker"] == "ALL" and row["requested_method"] == "auto"
    ]
    assert len(all_rows) == 2 * 3
    assert (output / "per_run_metrics.csv").is_file()
    assert (output / "per_speaker_summary.csv").is_file()
    assert (output / "diagnosis_confusion_matrix.csv").is_file()
    assert (output / "top_false_report_groups.csv").is_file()
    assert (output / "reliability_diagram.csv").is_file()
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert "Ma trận nhầm lẫn chẩn đoán" in markdown
    assert "AURC" in markdown
