"""Deterministic plain-text report (no LLM, no free-form feedback)."""

from __future__ import annotations

from typing import Any


def _fmt(x: Any, nd: int = 3) -> str:
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def format_text_summary(result: dict[str, Any]) -> str:
    s = result["summary"]
    cal = result["calibration"]
    lines = [
        f"ASA M4 - {result['sample_id']}  (speaker: {result['speaker_id']})",
        f"reference: {result['reference_text']}",
        f"analysis_status: {result['analysis_status']}   calibration applied: {cal['applied']}",
        f"phones: {s['n_phone_intervals']} total, {s['n_phones_evaluated']} evaluated, "
        f"{s['n_phones_not_evaluated']} not evaluated",
        "decisions: " + ", ".join(f"{k}={v}" for k, v in s["decision_counts"].items() if v),
        f"error candidates (score/sequence evidence, NOT definitive): "
        f"{s['n_phones_with_error_candidate']} phone(s), "
        f"{s['n_insertion_candidates']} insertion(s)",
        "",
        f"{'idx':>3} {'word':<10} {'tgt':<4} {'t0':>6} {'t1':>6} {'frm':>3} {'margin':>7} "
        f"{'competitor':<10} {'decision':<13} candidate",
    ]
    for p in result["phone_results"]:
        cand = p.get("error_candidate")
        cand_txt = "-" if not cand else f"{cand['candidate_type']}->{cand['hypothesis_phone']}"
        lines.append(
            f"{_fmt(p['phone_index']):>3} {str(p['word'] or '-'):<10} {str(p['target_phone']):<4} "
            f"{_fmt(p['start_time'], 2):>6} {_fmt(p['end_time'], 2):>6} "
            f"{_fmt(p['frames_used']):>3} "
            f"{_fmt(p['log_margin'], 2):>7} {str(p['best_competing_phone'] or '-'):<10} "
            f"{p['decision']:<13} {cand_txt}"
        )
    for ins in result["insertion_candidates"]:
        lines.append(
            f"  + insertion candidate: {ins['decoded_phone']} at "
            f"{_fmt(ins['start_time'], 2)}-{_fmt(ins['end_time'], 2)} s (word {ins['word']})"
        )
    if result["quality_flags"]:
        lines += ["", "quality flags:"]
        lines += [f"  [{f['severity']}] {f['code']}" for f in result["quality_flags"]]
    return "\n".join(lines) + "\n"
