"""``asa-m4`` command line interface.

Validation, inference, calibration and evaluation are separate sub-commands so that
a calibration artifact can only ever be fitted from development data and evaluation
never fits anything.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .adapters.m2_adapter import load_m2
from .adapters.m3_adapter import load_m3
from .calibration.calibrator import CalibrationExamples, fit_calibration
from .calibration.scope import m3_posterior_temperature
from .config import (
    M4Config,
    load_calibration_settings,
    load_config,
    load_evaluation_settings,
)
from .evaluation.confusion_matrix import to_csv
from .evaluation.evaluator import evaluate, feature_from_result, load_predictions
from .evaluation.gold import load_gold
from .evaluation.loso_runner import DemoArtifactSpec, run_loso
from .evaluation.loso_smoke import run_loso_smoke
from .evaluation.sensitivity import boundary_sensitivity
from .evaluation.splits import assert_speaker_disjoint, speaker_independent_split
from .exceptions import EvaluationError, M3InputMissingError, M4Error
from .inventory import PhoneInventory
from .pipeline import analyze_sample, load_calibration, resolve_inventory
from .reporting.json_exporter import dumps, write_json
from .reporting.summary import format_text_summary
from .schemas.calibration import CalibrationScope
from .schemas.m4_output import validate_output
from .validation.alignment_validator import assess_alignment
from .validation.input_validator import validate_pair
from .validation.inventory_validator import cross_check_inventory
from .validation.m2_audit import audit_m2_package

log = logging.getLogger("asa_m4")


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="M4 YAML configuration (default: built-in defaults)")
    p.add_argument(
        "--phone-to-id", help="M2 configs/phone_to_id.json (else bundled UNVERIFIED default)"
    )


def _setup(args: argparse.Namespace) -> tuple[M4Config, PhoneInventory]:
    cfg = load_config(args.config)
    logging.basicConfig(level=cfg.logging.level.upper(), format="%(levelname)s %(message)s")
    return cfg, resolve_inventory(cfg, getattr(args, "phone_to_id", None))


def _m3_args(p: argparse.ArgumentParser, required: bool = True) -> None:
    p.add_argument("--m2-json", required=required, help="M2 alignment JSON")
    p.add_argument("--m3-json", help="M3 metadata JSON (<id>.m3.json)")
    p.add_argument("--m3-scores", help="M3 scores NPZ (default: scores_file from the metadata)")


# ------------------------------------------------------------------------------ validate
def cmd_validate(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    m2 = load_m2(args.m2_json)
    m3 = load_m3(args.m3_json, args.m3_scores, cfg, inv)
    warnings = validate_pair(m2, m3, cfg)
    ver = cross_check_inventory(m2, inv)
    assess = assess_alignment(
        m2,
        inv,
        cfg.alignment_qc,
        audio_duration=m3.meta.audio_duration_seconds,
        duration_tolerance=cfg.timing.audio_duration_tolerance_seconds,
    )
    report: dict[str, Any] = {
        "sample_id": m2.sample_id,
        "inputs_valid": True,
        "inventory": {
            **inv.describe(),
            **ver.to_dict(),
        },
        "m3": {
            "num_frames": m3.meta.num_frames,
            "scores_type": m3.meta.scores_type,
            "frame_timing_type": m3.timing.kind,
            "softmax_applied": m3.processing["softmax_applied"],
            "has_decoded_sequence": m3.decoded is not None,
            "scores_integrity_verified": m3.scores_integrity_verified,
            "warnings": m3.warnings,
        },
        "m2": {
            "alignment_status": m2.alignment_status,
            "n_phone_intervals": len(m2.phone_intervals),
            "n_silence_or_other_intervals": len(m2.intervals) - len(m2.phone_intervals),
        },
        "pair_warnings": warnings,
        "alignment_usable_for_diagnosis": assess.usable,
        "alignment_fatal_reasons": assess.fatal_reasons,
        "alignment_flags": assess.flags,
        "phones_with_issues": len(assess.phone_issues),
    }
    print(dumps(report), end="")
    return 0 if assess.usable else 1


# ------------------------------------------------------------------------------ audit-m2
def cmd_audit_m2(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    rep = audit_m2_package(args.m2_root, alignment_dir=args.alignment_dir, cfg=cfg)
    if args.output:
        write_json(rep, args.output)
    inv = rep["inventory"].get("phone_to_id", {})
    print(f"M2 root: {rep['m2_root']}")
    print(
        f"phone_to_id.json loaded: {inv.get('loaded')}  identical to M4 bundled: "
        f"{inv.get('identical_to_bundled_default')}  phones: {inv.get('n_phones_m2')}"
    )
    for name in ("id_to_phone", "phoneme_inventory"):
        if name in rep["inventory"]:
            print(f"{name}.json: {rep['inventory'][name].get('status')}")
    print(f"alignment files audited: {rep['n_alignment_files']}")
    for e in rep["alignment_files"]:
        print(
            f"  {e['file']}: "
            + (
                e.get("error")
                or f"phones={e['n_phone_intervals']} canonical={e['n_canonical_phones']} "
                f"audio_hash={e['audio_sha256_found']} "
                f"inventory={e['inventory_verification']['verification']} "
                f"usable={e['alignment_usable_for_diagnosis']}"
            )
        )
    if rep["quality_flag_vocabulary"]:
        print(
            "quality flags seen:",
            ", ".join(
                f"{v['code']}[{v['severity']}]x{v['count']}" for v in rep["quality_flag_vocabulary"]
            ),
        )
    for f in rep["findings"]:
        print("FINDING:", f)
    for e in rep["errors"]:
        print("ERROR:", e)
    print("RESULT:", "OK" if rep["ok"] else "PROBLEMS FOUND")
    return 0 if rep["ok"] else 1


# ------------------------------------------------------------------------------ inspect
def cmd_inspect_calibration(args: argparse.Namespace) -> int:
    """Load and validate a calibration artifact; print its identity and M3 scope as JSON."""
    _, inv = _setup(args)
    art = load_calibration(args.calibration, inv)
    if art is None:  # pragma: no cover - argparse requires --calibration
        raise M4Error("--calibration is required")
    sys.stdout.write(
        dumps(
            {
                "calibration_version": art.calibration_version,
                "method": art.method,
                "feature": art.feature,
                "objective": art.objective,
                "scoped": art.scope.is_scoped,
                "scope": art.scope.to_dict(),
            },
            2,
        )
    )
    return 0


# ------------------------------------------------------------------------------ analyze
def _run_one(
    m2_json: Path,
    m3_json: Path | None,
    m3_scores: Path | None,
    out: Path,
    cfg: M4Config,
    inv: PhoneInventory,
    cal: Any,
) -> dict[str, Any]:
    res = analyze_sample(m2_json, m3_json, m3_scores, cfg, inventory=inv, calibration=cal)
    problems = validate_output(res)
    if problems:
        raise M4Error("Internal error: output failed schema validation: " + "; ".join(problems[:5]))
    write_json(res, out, cfg.output.indent)
    return res


def cmd_analyze(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    cal = load_calibration(args.calibration or cfg.calibration.artifact_path, inv)
    res = _run_one(
        Path(args.m2_json),
        Path(args.m3_json) if args.m3_json else None,
        Path(args.m3_scores) if args.m3_scores else None,
        Path(args.output),
        cfg,
        inv,
        cal,
    )
    if not args.quiet:
        print(format_text_summary(res), end="")
    print(f"wrote {args.output}", file=sys.stderr)
    return 0


def cmd_analyze_dir(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    cal = load_calibration(args.calibration or cfg.calibration.artifact_path, inv)
    m2_dir, m3_dir, out_dir = Path(args.m2_dir), Path(args.m3_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    for m2_path in sorted(m2_dir.glob("*.json")):
        if m2_path.name.endswith(".m3.json"):
            continue
        stem = m2_path.stem
        m3_json = m3_dir / f"{stem}.m3.json"
        entry: dict[str, Any] = {"sample": stem}
        try:
            if not m3_json.is_file():
                raise M3InputMissingError(
                    f"No M3 metadata {m3_json.name} in {m3_dir}. "
                    "M4 never fabricates M3 predictions."
                )
            res = _run_one(m2_path, m3_json, None, out_dir / f"{stem}_mdd.json", cfg, inv, cal)
            entry.update(status="ok", analysis_status=res["analysis_status"])
        except M4Error as exc:
            entry.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            log.error("%s: %s", stem, exc)
        entries.append(entry)
    n_fail = sum(1 for e in entries if e["status"] != "ok")
    write_json(
        {
            "kind": "asa_m4_batch_report",
            "n_samples": len(entries),
            "n_failed": n_fail,
            "entries": entries,
        },
        out_dir / "batch_report.json",
    )
    print(
        f"{len(entries) - n_fail}/{len(entries)} samples analysed; report: "
        f"{out_dir / 'batch_report.json'}",
        file=sys.stderr,
    )
    if not entries:
        raise EvaluationError(f"No M2 JSON files found in {m2_dir}.")
    return 1 if n_fail else 0


# ------------------------------------------------------------------------------ calibrate
# M3 model_provenance field -> calibration development_data scope field
_M3_PROVENANCE_TO_SCOPE = (
    ("checkpoint_sha256", "m3_checkpoint_sha256"),
    ("held_out_speaker", "outer_fold_speaker"),
    ("checkpoint_seed", "outer_seed"),
    ("hidden_state_layer", "m3_hidden_state_layer"),
    ("resolved_model_revision", "m3_encoder_revision"),
)


def _calibration_scope_from_predictions(preds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Scope fields shared by every prediction's M3 model, so the artifact is checkpoint-bound.

    Predictions without recorded M3 provenance leave the artifact unscoped (as before), with
    a warning; predictions from different M3 models are refused.
    """
    seen = set()
    for r in preds.values():
        model = (r.get("provenance") or {}).get("m3_model_provenance") or {}
        fields = {scope_key: model.get(key) for key, scope_key in _M3_PROVENANCE_TO_SCOPE}
        fields["m3_temperature"] = m3_posterior_temperature(model)
        seen.add(json.dumps(fields, sort_keys=True))
    scopes = [json.loads(s) for s in seen]
    if len(scopes) > 1:
        raise EvaluationError(
            "Calibration predictions come from more than one M3 checkpoint or model setting: "
            + "; ".join(sorted(seen))
        )
    scope = scopes[0]
    if scope["m3_checkpoint_sha256"] is None:
        log.warning(
            "Predictions record no M3 checkpoint; the calibration artifact will be unscoped "
            "and M4 cannot refuse it for scores from another checkpoint."
        )
        return {}
    CalibrationScope.from_development_data(scope)  # refuse what the artifact loader would refuse
    return scope


def cmd_calibrate(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    settings = load_calibration_settings(args.calibration_config)
    gold = load_gold(
        args.annotations, split_column=settings.split_column, use_split=settings.dev_split_value
    )
    preds, preds_sha = load_predictions(args.predictions)
    if args.forbidden_speakers:
        forbidden = [
            ln.strip()
            for ln in Path(args.forbidden_speakers).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert_speaker_disjoint(
            gold.speakers, forbidden, ("calibration (dev) speakers", "forbidden (test) speakers")
        )
    scope_info = _calibration_scope_from_predictions(preds)
    pidx = {
        (sid, p["phone_index"]): p
        for sid, r in preds.items()
        for p in r["phone_results"]
        if p["phone_index"] is not None
    }
    spk, phones, scores, errs = [], [], [], []
    n_missing = 0
    for g in gold.phone_rows:
        pr = pidx.get((g.sample_id, g.phone_index))
        score = feature_from_result(pr, settings.feature) if pr else None
        if pr is None or score is None or pr["target_phone"] is None:
            n_missing += 1
            continue
        spk.append(g.speaker_id)
        phones.append(pr["target_phone"])
        scores.append(float(score))
        errs.append(0 if g.label == "correct" else 1)
    import numpy as np

    ex = CalibrationExamples(spk, phones, np.array(scores), np.array(errs))
    art = fit_calibration(
        ex,
        settings,
        inventory_info=inv.describe(),
        dev_info={
            "annotation_file": gold.source,
            "annotation_sha256": gold.sha256,
            "predictions_sha256": preds_sha,
            "split_filter": gold.split_filter,
            "split_column": settings.split_column,
            "n_gold_phone_rows": len(gold.phone_rows),
            "n_gold_rows_without_usable_score": n_missing,
            **scope_info,
        },
        created_at=args.created_at,
    )
    art.save(args.output)
    print(
        f"method={art.method} version={art.calibration_version} n={ex.n} "
        f"speakers={art.development_data['n_speakers']} -> {args.output}"
    )
    for n in art.notes:
        print("note:", n)
    return 0


# ------------------------------------------------------------------------------ evaluate
def cmd_evaluate(args: argparse.Namespace) -> int:
    ev_settings = load_evaluation_settings(args.evaluation_config)
    gold = load_gold(
        args.gold, split_column=ev_settings.split_column, use_split=ev_settings.eval_split_value
    )
    preds, sha = load_predictions(args.predictions)
    cal = None
    if args.calibration:
        from .schemas.calibration import CalibrationArtifact

        cal = CalibrationArtifact.load(args.calibration)
    report = evaluate(preds, gold, ev_settings, calibration=cal, predictions_sha256=sha)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    write_json(report, out / "evaluation.json")
    (out / "confusion_matrix.csv").write_text(
        to_csv(report["confusion_matrix"]), encoding="utf-8", newline="\n"
    )
    det = report["detection_overall"]
    lines = [
        "ASA M4 evaluation (counts are always reported next to metrics)",
        f"gold phone rows: {report['n_gold_phone_rows']}  "
        f"distribution: {report['gold_label_distribution']}",
        f"decided: {det['n_decided']}  uncertain: {det['n_uncertain']}  "
        f"not evaluated/missing: {det['n_not_evaluated_or_missing']}  coverage: {det['coverage']}",
        f"detection metrics (decided phones): {det.get('metrics')}",
        f"threshold-free: {report['threshold_free']}",
        f"diagnosis: {report['diagnosis']}",
        *[f"WARNING: {w}" for w in report["warnings"]],
    ]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


def cmd_evaluate_loso(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    if args.smoke_test:
        report = run_loso_smoke(args.output_dir, cfg, inv)
        print(
            f"synthetic smoke: {len(report['per_run_metrics'])} evaluations; "
            f"reports written to {args.output_dir}"
        )
        return 0
    if not args.manifest or not args.gold:
        raise EvaluationError("Real LOSO requires both --manifest and --gold")
    demo_artifact = None
    if args.demo_artifact_speaker or args.demo_artifact_seed or args.demo_artifact_op:
        if not all((args.demo_artifact_speaker, args.demo_artifact_seed, args.demo_artifact_op,
                    args.demo_artifact_output)):
            raise EvaluationError(
                "Demo artifact packaging requires --demo-artifact-speaker, --demo-artifact-seed, "
                "--demo-artifact-op and --demo-artifact-output together"
            )
        demo_artifact = DemoArtifactSpec(
            args.demo_artifact_speaker,
            args.demo_artifact_seed,
            args.demo_artifact_op,
            Path(args.demo_artifact_output),
        )
    elif args.demo_artifact_output:
        raise EvaluationError("--demo-artifact-output requires an explicit fold, seed and OP")
    report = run_loso(
        args.manifest,
        args.gold,
        args.output_dir,
        cfg,
        inv,
        demo_artifact=demo_artifact,
    )
    print(
        f"real LOSO: {len(report['per_run_metrics'])} evaluations; "
        f"reports written to {args.output_dir}"
    )
    return 0


# ------------------------------------------------------------------------------ sensitivity
def cmd_sensitivity(args: argparse.Namespace) -> int:
    cfg, inv = _setup(args)
    cal = load_calibration(args.calibration or cfg.calibration.artifact_path, inv)
    m2 = load_m2(args.m2_json)
    m3 = load_m3(args.m3_json, args.m3_scores, cfg, inv)
    rep = boundary_sensitivity(m2, m3, cfg, inv, cal)
    write_json(rep, args.output)
    for name, v in rep["perturbations"].items():
        print(
            f"{name:<22} decision_changed={v['n_decision_changed']:>3} "
            f"competitor_changed={v['n_best_competitor_changed']:>3} "
            f"mean|d_margin|={v['mean_abs_delta_log_margin']}"
        )
    return 0


# ------------------------------------------------------------------------------ make-split
def cmd_make_split(args: argparse.Namespace) -> int:
    with open(args.speakers_csv, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "speaker_id" not in rows[0]:
        raise EvaluationError("speakers CSV needs a 'speaker_id' column (optional 'l1').")
    speakers = {r["speaker_id"].strip(): (r.get("l1") or "").strip() or None for r in rows}
    fr = tuple(float(x) for x in args.fractions.split(","))
    if len(fr) != 3:
        raise EvaluationError("--fractions must be 'train,dev,test'")
    split = speaker_independent_split(speakers, (fr[0], fr[1], fr[2]), args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["speaker_id", "l1", "split"])
        for spk in sorted(split):
            w.writerow([spk, speakers[spk] or "", split[spk]])
    counts = {s: sum(1 for v in split.values() if v == s) for s in ("train", "dev", "test")}
    print(f"speaker-independent split written to {args.output}: {counts}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="asa-m4", description="ASA M4 - Mispronunciation Detection and Diagnosis"
    )
    ap.add_argument("--version", action="version", version=f"asa-m4 {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate", help="validate M2/M3 inputs (no analysis)")
    _common(p)
    _m3_args(p)
    p.set_defaults(func=cmd_validate)  # noqa: E702

    p = sub.add_parser(
        "audit-m2", help="audit a REAL M2 package (inventory + alignment JSON) against M4"
    )
    p.add_argument("--m2-root", required=True, help="e.g. ../m2")
    p.add_argument(
        "--alignment-dir",
        help="directory of M2 alignment JSONs (default: <root>/data/outputs/**/json)",
    )
    p.add_argument("--config", help="M4 YAML configuration")
    p.add_argument("--output", help="write the full audit report as JSON")
    p.set_defaults(func=cmd_audit_m2)

    p = sub.add_parser("analyze", help="analyse one sample")
    _common(p)
    _m3_args(p)  # noqa: E702
    p.add_argument("--output", required=True)
    p.add_argument("--calibration", help="calibration artifact JSON (else score-only mode)")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser(
        "inspect-calibration",
        help="validate a calibration artifact and print the M3 model it is scoped to",
    )
    _common(p)
    p.add_argument("--calibration", required=True, help="calibration artifact JSON")
    p.set_defaults(func=cmd_inspect_calibration)

    p = sub.add_parser(
        "analyze-dir", help="analyse every <id>.json in --m2-dir with <id>.m3.json in --m3-dir"
    )
    _common(p)
    p.add_argument("--m2-dir", required=True)
    p.add_argument("--m3-dir", required=True)  # noqa: E702
    p.add_argument("--output-dir", required=True)
    p.add_argument("--calibration")
    p.set_defaults(func=cmd_analyze_dir)

    p = sub.add_parser(
        "calibrate", help="fit a calibration artifact from annotated DEVELOPMENT data"
    )
    _common(p)
    p.add_argument(
        "--predictions", required=True, help="directory of M4 result JSONs (score-only is fine)"
    )
    p.add_argument("--annotations", required=True, help="gold CSV (see docs/evaluation.md)")
    p.add_argument("--output", required=True)
    p.add_argument("--calibration-config", help="configs/calibration.yaml")
    p.add_argument(
        "--forbidden-speakers",
        help="text file of speaker ids (e.g. test speakers) that must not appear",
    )
    p.add_argument("--created-at", help="override the artifact timestamp (reproducible builds)")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("evaluate", help="evaluate predictions against gold labels (no fitting)")
    p.add_argument("--predictions", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--output", required=True, help="output directory")
    p.add_argument(
        "--calibration", help="artifact used for the predictions (enables speaker-leakage check)"
    )
    p.add_argument("--evaluation-config", help="configs/evaluation.yaml")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser(
        "evaluate-loso", help="fit and evaluate M4 under the fixed 4-speaker × 3-seed LOSO protocol"
    )
    _common(p)
    p.add_argument("--manifest", help="JSON manifest containing all 12 checkpoint-bound M2/M3 runs")
    p.add_argument(
        "--gold", help="audited normalized phone-level gold CSV for the 466 eligible samples"
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="run the complete protocol on synthetic fixtures",
    )
    p.add_argument("--demo-artifact-speaker", choices=("HQTV", "PNV", "THV", "TLV"))
    p.add_argument("--demo-artifact-seed", type=int, choices=(42, 52, 62))
    p.add_argument("--demo-artifact-op", choices=("OP1", "OP2"))
    p.add_argument("--demo-artifact-output", help="copy the selected fold-specific artifact here")
    p.set_defaults(func=cmd_evaluate_loso)

    p = sub.add_parser("sensitivity", help="boundary-perturbation sensitivity for one sample")
    _common(p)
    _m3_args(p)  # noqa: E702
    p.add_argument("--output", required=True)
    p.add_argument("--calibration")
    p.set_defaults(func=cmd_sensitivity)

    p = sub.add_parser(
        "make-split", help="speaker-independent train/dev/test split (stratified by L1)"
    )
    p.add_argument("--speakers-csv", required=True, help="CSV with speaker_id[,l1]")
    p.add_argument("--output", required=True)
    p.add_argument("--fractions", default="0.6,0.2,0.2")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_make_split)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except M4Error as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
