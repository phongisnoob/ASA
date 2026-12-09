#!/usr/bin/env python
"""Run the same M2 -> M3 -> M4 CLI path as the Gradio demo.

Inputs and model artifacts are supplied by the caller. The temporary corpus and
intermediate outputs live under ``.tmp/`` and are removed unless ``--keep`` is
passed. The full JSON report is written separately to ``--output``.

The steps live in ``scripts/demo_pipeline``; this module is the entry point and keeps
the names callers and tests use.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in {None, ""}:  # support `python scripts/demo_cli.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.demo_pipeline.core import (  # noqa: E402
    M2_PHONE_TO_ID,
    M2_ROOT,
    M3_ROOT,
    M4_ROOT,
    PINNED_REVISION,
    UNCALIBRATED_NOTE,
    AudioProbe,
    Check,
    Dependencies,
    Preflight,
    StageFailure,
)
from scripts.demo_pipeline.per_check import l2arctic_per_check  # noqa: E402
from scripts.demo_pipeline.preflight import preflight  # noqa: E402
from scripts.demo_pipeline.render import (  # noqa: E402
    _print_timing,
    analysis_header,
    canonical_phone_sequence,
    render_evidence_table,
    render_preflight,
)
from scripts.demo_pipeline.stages import _run_pipeline  # noqa: E402

__all__ = [
    "M2_PHONE_TO_ID", "M2_ROOT", "M3_ROOT", "M4_ROOT", "PINNED_REVISION", "UNCALIBRATED_NOTE",
    "AudioProbe", "Check", "Dependencies", "Preflight", "StageFailure", "analysis_header",
    "build_parser", "canonical_phone_sequence", "l2arctic_per_check", "main", "preflight",
    "render_evidence_table", "render_preflight", "run_demo",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run M2 prepare/validate/legacy MFA, M3 predict, and M4 analyze locally."
    )
    parser.add_argument(
        "--audio", type=Path, help="input mono 16 kHz WAV, at most 30 seconds"
    )
    script_group = parser.add_mutually_exclusive_group()
    script_group.add_argument(
        "--script", help="script text (1–2000 non-whitespace characters)"
    )
    script_group.add_argument(
        "--script-file", type=Path, help="UTF-8 file containing the script"
    )
    parser.add_argument("--checkpoint", type=Path, help="M3 CTC checkpoint (.pt)")
    parser.add_argument("--xlsr-dir", type=Path, help="local pinned XLS-R directory")
    parser.add_argument(
        "--mfa-acoustic-model", help="installed MFA acoustic model name or local path"
    )
    parser.add_argument(
        "--calibration", type=Path, help="optional M4 calibration artifact JSON"
    )
    parser.add_argument(
        "--expect-layer",
        type=int,
        help="require this checkpoint hidden_state_layer, e.g. 18",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo_cli_result.json"),
        help="full JSON report path",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="replace an existing --output file"
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="retain temporary corpus and M2/M3/M4 artifacts",
    )
    return parser


def run_demo(args: argparse.Namespace, deps: Dependencies | None = None) -> int:
    deps = deps or Dependencies()
    report = preflight(args, deps)
    if not report.ok:
        print(analysis_header("not_run", report.calibration))
        print("Preflight: FAIL; các lỗi cần sửa:")
        print(render_preflight(report))
        return report.exit_code
    try:
        payload, output_path = _run_pipeline(args, report, deps)
    except StageFailure as exc:
        print(analysis_header("failed", report.calibration))
        print("Preflight: PASS")
        print(render_preflight(report))
        print(f"LỖI nguyên văn tại bước {exc.stage}: {exc}")
        if exc.command:
            print("Lệnh:", subprocess.list2cmdline(exc.command))
        if exc.returncode is not None:
            print(f"Mã thoát: {exc.returncode}")
        _print_timing(exc.timings)
        if args.keep and exc.workspace:
            print("Thư mục tạm được giữ:", exc.workspace)
        return 1
    except Exception as exc:  # noqa: BLE001 -- surface orchestration failures without a traceback.
        print(analysis_header("failed", report.calibration))
        print("Preflight: PASS")
        print(render_preflight(report))
        print(f"LỖI nguyên văn: {type(exc).__name__}: {exc}")
        return 1

    m4_result = payload["m4_result"]
    print(
        analysis_header(
            str(payload.get("analysis_status") or "unknown"), report.calibration
        )
    )
    print("Preflight: PASS")
    print(render_preflight(report))
    checkpoint = payload["checkpoint"]
    print(
        "Checkpoint thực dùng: "
        f"hidden_state_layer={checkpoint.get('hidden_state_layer')}; "
        f"experiment_label={checkpoint.get('experiment_label')}; "
        f"num_classes={checkpoint.get('num_classes')}; "
        f"encoder_revision={checkpoint.get('encoder_revision')}; "
        f"fold_id={checkpoint.get('fold_id')}; seed={checkpoint.get('seed')}"
    )
    print("Thiết bị M3:", "GPU (CUDA)" if payload["device"] == "cuda" else "CPU")
    _print_timing(payload["timings_seconds"])
    canonical = " ".join(payload["canonical_phone_sequence"])
    decoded = " ".join(payload["free_decoded_phone_sequence"])
    print("Chuỗi giải mã tự do:", decoded)
    print("Chuỗi âm chuẩn:     ", canonical)
    per_check = payload["per_check"]
    if per_check["status"] == "computed":
        marker = " [SYNTHETIC_FIXTURE_TEST_ONLY]" if per_check["synthetic"] else ""
        print(
            "PER nối dây một câu (không phải đánh giá)"
            f"{marker}: {per_check['per_percent']:.3f}% "
            f"(S={per_check['substitutions']}, D={per_check['deletions']}, "
            f"I={per_check['insertions']}, N={per_check['reference_phones']})"
        )
    elif per_check["status"] == "skipped":
        print("PER nối dây: chưa tính:", per_check["reason"])
    print("Bằng chứng theo âm:")
    print(render_evidence_table(m4_result, m2_record=payload["m2_record"]))
    print(f"JSON đầy đủ: {output_path}")
    if args.keep:
        print("Thư mục tạm được giữ:", payload["retained_workspace"])
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2
    return run_demo(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
