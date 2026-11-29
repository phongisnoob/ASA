"""Manual mutation check: inject realistic bugs one at a time and confirm the test suite fails.

Run from the repository root:  python tools/mutation_check.py
Each mutation is restored afterwards.  This is a manual quality tool, not part of pytest.
"""

import subprocess
from pathlib import Path

MUTATIONS = [
    (
        "CTC collapse merges across blank",
        "src/asa_m4/acoustic/ctc_decoder.py",
        "        if cur != prev and cur != blank_id:\n            out.append(cur)\n        prev = cur",
        "        if cur != blank_id and (not out or out[-1] != cur):\n            out.append(cur)\n        prev = cur",
    ),
    (
        "softmax applied twice to probabilities",
        "src/asa_m4/acoustic/posterior_processor.py",
        "        lp = np.log(np.clip(p, cfg.log_floor, 1.0))\n        return ProcessedPosteriors(p, lp, scores_type, False, warnings)",
        "        lp = log_softmax(p)\n        return ProcessedPosteriors(np.exp(lp), lp, scores_type, True, warnings)",
    ),
    (
        "hypothesis copied from M2 target",
        "src/asa_m4/diagnosis/error_classifier.py",
        '        hyp, hyp_id, hyp_src = seq_decoded_phone, seq_decoded_id, "m3_decoded_sequence_alignment"',
        '        hyp, hyp_id, hyp_src = ps.target_phone, ps.target_phone_id, "m3_decoded_sequence_alignment"',
    ),
    (
        "silence treated as phone",
        "src/asa_m4/schemas/m2_input.py",
        '        return self.label_role == "phone"',
        "        return True",
    ),
    (
        "evaluator ignores speaker leakage",
        "src/asa_m4/evaluation/evaluator.py",
        "    if calibration is not None:  # test speakers",
        "    if False:  # test speakers",
    ),
    (
        "calibration sees every split",
        "src/asa_m4/evaluation/gold.py",
        "        if has_split and use_split is not None and split != use_split:\n            continue",
        "        pass",
    ),
    (
        "uncalibrated run makes definitive decisions",
        "src/asa_m4/diagnosis/error_classifier.py",
        "    if calibration is None:\n        return _decide(",
        "    if False:\n        return _decide(",
    ),
    (
        "frame overlap counted unweighted/noise frames",
        "src/asa_m4/acoustic/frame_mapper.py",
        "keep = overlap > max(fm.min_overlap_seconds, fm.numeric_epsilon_seconds)",
        "keep = overlap >= 0",
    ),
    # ---- real-M2 integration fixes (FIX 1-4) ----
    (
        "FIX1: real canonical_phones (base_phone) not recognised",
        "src/asa_m4/adapters/m2_adapter.py",
        '    if any(isinstance(it, dict) and "base_phone" in it for it in raw):',
        "    if False:",
    ),
    (
        "FIX2: nested provenance.inputs.audio.sha256 ignored",
        "src/asa_m4/adapters/m2_adapter.py",
        '        if isinstance(audio, dict) and audio.get("sha256") is not None:',
        "        if False:",
    ),
    (
        "FIX2: M2 audio hash format not validated",
        "src/asa_m4/hashing.py",
        "    if not _SHA256_RE.match(v):",
        "    if False:",
    ),
    (
        "FIX3: partial match reported as full verification",
        "src/asa_m4/validation/inventory_validator.py",
        "    full = inventory.loaded_from_file",
        "    full = inventory.loaded_from_file or n_obs > 0",
    ),
    (
        "FIX3: canonical phone_id never checked against inventory",
        "src/asa_m4/validation/inventory_validator.py",
        "        if cp.phone_id == inventory.blank_id or inventory.phone_to_id[cp.phone] != cp.phone_id:",
        "        if False:",
    ),
    (
        "FIX3: require_verified accepts partial evidence",
        "src/asa_m4/pipeline.py",
        "    if cfg.inventory.require_verified and not verification.is_full:",
        "    if False:",
    ),
    (
        "FIX4: missing canonical interval not detected",
        "src/asa_m4/validation/alignment_validator.py",
        "        out.missing_targets = [cp for cp in m2.canonical_phones if cp.index not in have]",
        "        out.missing_targets = []",
    ),
    (
        "FIX4: interval/canonical inconsistency ignored",
        "src/asa_m4/validation/alignment_validator.py",
        "            if bad:\n                n_inconsistent += 1",
        "            if False:\n                n_inconsistent += 1",
    ),
]
ok = True
for name, path, old, new in MUTATIONS:
    p = Path(path)
    orig = p.read_text()
    if old not in orig:
        print(f"!! mutation pattern not found: {name}")
        ok = False
        continue
    p.write_text(orig.replace(old, new, 1))
    try:
        r = subprocess.run(
            ["python", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"],
            capture_output=True,
            text=True,
        )
        caught = r.returncode != 0
        print(f"{'CAUGHT ' if caught else 'MISSED '} {name}")
        ok &= caught
    finally:
        p.write_text(orig)
print("ALL MUTATIONS CAUGHT" if ok else "SOME MUTATIONS MISSED")
