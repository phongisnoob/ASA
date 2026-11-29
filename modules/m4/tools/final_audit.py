"""Mechanical Phase-6 audit.  Run from the repository root:  python tools/final_audit.py

Checks what can be checked by machine; items that need real M2/M3 data or human labels are
reported as NOT VERIFIABLE instead of being claimed.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from asa_m4.adapters.m2_adapter import parse_m2  # noqa: E402
from asa_m4.config import load_config  # noqa: E402
from asa_m4.inventory import CMU39_PHONES, load_inventory  # noqa: E402
from asa_m4.pipeline import analyze_sample  # noqa: E402
from asa_m4.schemas.m4_output import validate_output  # noqa: E402
from asa_m4.validation.inventory_validator import cross_check_inventory  # noqa: E402
from asa_m4.validation.m2_audit import audit_m2_package  # noqa: E402
from fixtures import m2_contract as C  # noqa: E402

EX = ROOT / "examples" / "m3_output_contract"
results: list[tuple[str, bool | None, str]] = []


def check(name: str, ok: bool | None, detail: str = "") -> None:
    results.append((name, ok, detail))


def has_key(obj, key) -> bool:
    if isinstance(obj, dict):
        return key in obj or any(has_key(v, key) for v in obj.values())
    if isinstance(obj, list):
        return any(has_key(v, key) for v in obj)
    return False


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


cfg = load_config(ROOT / "configs" / "default.yaml")
inv = load_inventory(None)
m2_path = EX / "S001.json"
before = sha(m2_path)
res1 = analyze_sample(m2_path, EX / "S001.m3.json", EX / "S001.m3.npz", cfg)
res2 = analyze_sample(m2_path, EX / "S001.m3.json", EX / "S001.m3.npz", cfg)
m2 = json.loads(m2_path.read_text())

check("M2 input unchanged after analysis (example)", sha(m2_path) == before)
check(
    "Phone inventory: 39 CMU phones + CTC blank=0, 40 classes",
    set(inv.phone_to_id) == set(CMU39_PHONES) and inv.blank_id == 0 and inv.num_classes == 40,
)
# ---- real-M2 integration checks (contract-style fixture; NOT real M2 files) ----
cm = parse_m2(C.fresh())
check(
    "Contract-style M2: all 13 canonical phones parsed (base_phone/phone_id/index/word_index/stress)",
    cm.canonical_phones is not None
    and len(cm.canonical_phones) == 13
    and cm.canonical_phones[0].phone_id == 10
    and cm.canonical_phones[6].stress == 0,
)
check(
    "Contract-style M2: nested provenance.inputs.audio.sha256 extracted",
    cm.audio_sha256 == C.AUDIO_SHA256,
)
_ver = cross_check_inventory(cm, inv)
check(
    "Bundled inventory + observed ids is reported as PARTIAL, never as verified",
    _ver.status == "observed_ids_match_partial_only"
    and not _ver.is_full
    and _ver.n_distinct_phones_observed == 12
    and _ver.n_unobserved_phones == 27,
    _ver.status,
)
with tempfile.TemporaryDirectory() as _td:
    _root = Path(_td) / "ASA_M2_STANDIN"
    (_root / "configs").mkdir(parents=True)
    (_root / "configs" / "phone_to_id.json").write_text(
        json.dumps(
            {
                "inventory_id": inv.inventory_id,
                "version": inv.version,
                "ctc_blank_id": 0,
                "phone_to_id": {"<blank>": 0, **inv.phone_to_id},
            }
        )
    )
    (_root / "data" / "outputs" / "d" / "json").mkdir(parents=True)
    (_root / "data" / "outputs" / "d" / "json" / "S001.json").write_text(json.dumps(C.fresh()))
    _rep = audit_m2_package(_root)
check(
    "audit-m2 works end to end on a contract-style stand-in package",
    _rep["ok"]
    and _rep["alignment_files"][0]["inventory_verification"]["verification"]
    == "full_mapping_loaded_from_file_and_observed_ids_match",
)
check(
    "Verified against the REAL ASA M2 files (S001-S003, phone_to_id.json, ...)",
    None,
    "NOT VERIFIED against real M2 alignment files: run "
    "asa-m4 audit-m2 --m2-root ../m2",
)
check(
    "Silence excluded: only phone-role intervals scored",
    len(res1["phone_results"]) == sum(i["label_role"] == "phone" for i in m2["phone_alignments"])
    and len(m2["phone_alignments"]) > len(res1["phone_results"]),
)
check(
    "M2 aligned_label never used as hypothesis / no 'realized_phone' key in output",
    not has_key(res1, "realized_phone"),
)
check("Output is valid against the M4 schema validator", validate_output(res1) == [])
check("Output reproducible (two runs identical)", json.dumps(res1) == json.dumps(res2))
check(
    "Uncalibrated run makes no definitive decision",
    all(
        p["decision"] in ("uncertain", "not_evaluated") and p["calibrated_confidence"] is None
        for p in res1["phone_results"]
    )
    and res1["calibration"]["applied"] is False,
)

banned = re.compile(r"(?<![\w.])0\.(7|8|9|5)\b(?!\d)")
offenders = [
    f"{p}:{n}"
    for p in (ROOT / "src").rglob("*.py")
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
    if banned.search(line.split("#")[0])
]
check("No hard-coded 0.5/0.7/0.8/0.9 decision thresholds in src/", not offenders, str(offenders))

demo = json.loads((ROOT / "examples" / "synthetic_calibration_artifact.json").read_text())
check(
    "Example calibration artifact is labelled synthetic / not fitted",
    "SYNTHETIC" in demo["calibration_version"] and any("NOT fitted" in n for n in demo["notes"]),
)
check(
    "Example inputs carry SYNTHETIC banners",
    "SYNTHETIC" in (EX / "README.txt").read_text() and m2["provenance"].get("synthetic") is True,
)

out_files = list((ROOT / "examples" / "example_outputs").glob("*.json"))
bad_json = []
for f in out_files:
    try:
        json.loads(f.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    except ValueError as exc:
        bad_json.append(f"{f.name}: {exc}")
check(
    f"All {len(out_files)} example output files are strict JSON (no NaN/Inf)",
    not bad_json,
    str(bad_json),
)

readme = (ROOT / "README.md").read_text(encoding="utf-8")
links = re.findall(r"\]\(((?:docs|examples|configs)/[^)#\s]+)", readme)
missing = [link for link in links if not (ROOT / link).exists()]
check(f"README relative links resolve ({len(links)} checked)", not missing, str(missing))
docs_required = [
    "architecture",
    "algorithm",
    "data_contract",
    "calibration",
    "evaluation",
    "limitations",
    "references",
]
check(
    "All required Vietnamese docs present",
    all((ROOT / "docs" / f"{d}.md").is_file() for d in docs_required) and bool(readme),
)
check(
    "Hard-coded M2 file writes: no open(..., 'w') on M2 paths in src",
    not re.search(
        r"m2[^\n]*write_(text|bytes)",
        "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src").rglob("*.py")),
        re.I,
    ),
)

r = subprocess.run(
    [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "-k",
        "leak or forbidden or dev_rows or split",
    ],
    cwd=ROOT,
    capture_output=True,
    text=True,
)
check(
    "Speaker-leakage / dev-only calibration tests pass",
    r.returncode == 0,
    r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:],
)

check(
    "Real M3 output available / end-to-end MDD inference verified on real data",
    None,
    "NOT VERIFIABLE: no real M3 output supplied",
)
check(
    "Human-annotated MDD labels / experimental performance",
    None,
    "NOT AVAILABLE: no annotations; no performance metrics are claimed",
)
check("Windows run", None, "NOT VERIFIED: tests were run on Linux only")
check(
    "Existing M2 package not broken",
    None,
    "NOT VERIFIABLE: no M2 package in the environment (M4 does not import or modify M2)",
)

width = max(len(n) for n, _, _ in results)
failed = 0
for name, ok, detail in results:
    tag = "PASS" if ok is True else ("FAIL" if ok is False else "N/V ")
    failed += ok is False
    print(f"[{tag}] {name.ljust(width)}  {detail}")
print(
    f"\n{sum(o is True for _, o, _ in results)} passed, {failed} failed, "
    f"{sum(o is None for _, o, _ in results)} not verifiable here"
)
sys.exit(1 if failed else 0)
