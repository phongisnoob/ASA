"""Bước 1, thống kê (1/2): dựng lại điểm số từng âm vị của các bảng mới chỉ có mean ± SD.

Không train, không infer encoder: đọc log-prob đã export (.npz) hoặc bản ghi M3 đã lưu, và artifact
calibration OP1/OP2 đã fit lúc chạy thí nghiệm; chấm lại bằng chính M4 của repo ASA. Mỗi lượt chạy
được đối chiếu với bảng gốc (*_metrics.csv, *_m3_per); lệch quá 1e-6 thì ghi vào gate.

    ASA_DIR=<repo ASA có .tmp/> <venv>/python scripts/multidataset/paper1_step1/stats_regen.py {zero_vn|trunk|gmu} OUT
OUT/<hệ>__<tập>/{phones,per_counts}.csv  (định dạng rescore, đọc được bằng tier2_metrics)
OUT/gate_<nhóm>.json                      từng chỉ số: giá trị gốc, giá trị dựng lại, khớp hay không
"""  # noqa: E501

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(os.environ["ASA_DIR"]).resolve()
TMP = REPO / ".tmp"
GROUP, OUT = sys.argv[1], Path(sys.argv[2]).resolve()
RUNS = {"zero_vn": TMP / "v3_retrain_dl/runs", "trunk": TMP / "tier2/colab_v1/runs_trunk_v1",
        "gmu": TMP / "v3_retrain_dl/runs"}  # fmt: skip
os.environ["ASA_V3_RUNS"] = str(RUNS[GROUP])
sys.path[:0] = [str(REPO / p) for p in ("scripts/multidataset", "modules/m3/src", "modules/m4/src")]
import run_m4_benchmarks as bench  # noqa: E402
import score_external_v3 as sx  # noqa: E402
import score_finetuned_m4 as ft  # noqa: E402
import tier2_report as tr  # noqa: E402

from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m4.acoustic.posterior_processor import apply_temperature  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

CHECK = ("roc_auc", "pr_auc", "forced_f1", "frr", "selective_f1", "coverage", "ece")
gate: list[dict] = []


def compare(where: str, metric: str, old, new) -> None:
    if old in (None, ""):
        return
    gate.append({"run": where, "metric": metric, "published": float(old), "regenerated": float(new),
                 "ok": abs(float(old) - float(new)) < 1e-6})  # fmt: skip


def metrics_csv(path: Path) -> dict:
    with path.open(encoding="utf-8") as s:
        return {(r["held_out_speaker"], int(r["seed"]), r["benchmark"], r["operating_point"]): r
                for r in csv.DictReader(s) if r["group"] == "all"}  # fmt: skip


def per_rows(src, decoded: dict, seed: str) -> list[dict]:
    out = []
    for sid, hyp in sorted(decoded.items()):
        r = src.data.rows[sid]
        ref = [bench.M3_INVENTORY.phone_to_id.get(p, -1) for p in json.loads(r["actual_phones"])]
        s, d, i = bench.align_counts(ref, hyp)
        out.append({"speaker_id": r["speaker_id"], "seed": seed, "sample_id": sid,
                    "S": s, "D": d, "I": i, "N": len(ref)})  # fmt: skip
    return out


def per_of(rows: list[dict]) -> float:
    return 100 * sum(r["S"] + r["D"] + r["I"] for r in rows) / sum(r["N"] for r in rows)


def phone_rows(src, golds: dict, records: dict, arts: dict, published: dict, run: str, seed: int,
               tag: str) -> dict[str, list[dict]]:  # fmt: skip
    out: dict[str, list[dict]] = {n: [] for n in golds}
    for op, art in arts.items():
        preds = {s: bench.analyze_loaded(src.m2(s), rec, bench.CFG, bench.INVENTORY, art)
                 for s, rec in records.items()}  # fmt: skip
        idx = {(s, p["phone_index"]): p for s, res in preds.items() for p in res["phone_results"]}
        for name, gold in golds.items():
            row = bench.score(name, preds, gold, art, op, run, seed)
            old = published[(run, seed, name, op)]["artifact_version"]
            assert art.calibration_version == old, (tag, op, art.calibration_version, old)
            for k in CHECK:
                compare(f"{tag}|{name}|{op}", k, published[(run, seed, name, op)][k], row[k])
            for g in gold:
                p = idx.get((g.sample_id, g.phone_index)) or {}
                val = lambda k, p=p: "" if p.get(k) is None else p[k]  # noqa: E731
                out[name].append({
                    "speaker_id": g.speaker_id, "seed": tag, "op": op, "sample_id": g.sample_id,
                    "phone_index": g.phone_index, "label": g.label,
                    "log_margin": val("log_margin"),
                    "decision": p.get("decision", "missing_prediction"),
                    "p_error": val("calibrated_error_probability")})  # fmt: skip
    return out


def artifacts(folder: Path, sha: str) -> dict:
    arts = {op: CalibrationArtifact.load(folder / f"{op}_auto.json") for op in ("OP1", "OP2")}
    for a in arts.values():
        assert a.development_data["m3_checkpoint_sha256"] == sha, folder
    return arts


def finetuned(src, label: str, art_root: Path, report: Path) -> None:
    """Zero-VN / SharedTrunk: log-prob export của checkpoint đã chọn."""
    published = metrics_csv(report / "external_metrics.csv")
    infos = {u["seed"]: u for u in json.loads(
        (report / "external_summary.json").read_text(encoding="utf-8"))["units"]
        if u["label"] == label}  # fmt: skip
    phones: dict = {}
    pers: dict = {}
    for seed, info in infos.items():
        run, epoch, t = info["run"], info["epoch"], info["temperature"]
        assert ft.checkpoint_sha(run, epoch) == info["checkpoint_sha256"]
        arts = artifacts(art_root / label / f"seed_{seed}", info["checkpoint_sha256"])
        tests = [n for n in sx.available_tests(run, epoch) if n != sx.BUCKEYE]
        for set_name in dict.fromkeys(sx.TESTS[n][0] for n in tests):
            golds = {n: src.data.gold[sx.TESTS[n][1]] for n in tests if sx.TESTS[n][0] == set_name}
            sids = sorted({g.sample_id for gold in golds.values() for g in gold})
            rec, dec = ft.m3_records(src, run, epoch, set_name, sids, t,
                                     OUT / f"work_{label}", {})  # fmt: skip
            for n, rows in phone_rows(src, golds, rec, arts, published, label, seed,
                                      str(seed)).items():  # fmt: skip
                phones.setdefault(n, []).extend(rows)
            if set_name != "so762_test":
                (n,) = golds
                rows = per_rows(src, dec, str(seed))
                compare(f"{seed}|{n}", "per", info[f"{n}_m3_per"], per_of(rows))
                pers.setdefault(n, []).extend(rows)
            print(label, seed, set_name, len(sids), flush=True)
        buckeye = ft.RUNS / run / "export" / f"epoch_{epoch:02d}" / "buckeye_test.npz"
        if buckeye.is_file():
            with np.load(buckeye) as z:
                dec = {s: greedy_decode(np.exp(apply_temperature(z[s].astype(np.float64), t)),
                                        bench.M3_INVENTORY.blank_id)[0]
                       for s, r in src.data.rows.items()
                       if r["split_role"] == "test_buckeye_native"}  # fmt: skip
            rows = per_rows(src, dec, str(seed))
            compare(f"{seed}|buckeye", "per", info["buckeye_test_m3_per"], per_of(rows))
            pers.setdefault("buckeye", []).extend(rows)
    for n in {*phones, *pers}:
        write(f"{label}__{n}", phones.get(n, []), pers.get(n, []))


def saved_gmu(src, name: str, root: Path, prefix: str, art_of) -> None:
    """GMU của 7c19bf8 / joint_full / l2arctic_all: bản ghi M3 đã lưu trong external_<hệ>/."""
    published = metrics_csv(root / f"{prefix}_metrics.csv")
    extra = json.loads((root / f"{prefix}_extra.json").read_text(encoding="utf-8"))
    gold = {"B_gmu": src.data.gold["test_gmu_vietnamese"]}
    sids = sorted({g.sample_id for g in gold["B_gmu"]})
    phones, pers = [], []
    folder = root / (prefix if prefix != "external" else "external_joint_full")
    for u in extra:
        run, seed, sha = u["run"], u["seed"], u["checkpoint_sha256"]
        tag = f"{run}_{seed}"
        rec, dec = {}, {}
        for s in sids:
            js = folder / run / f"seed_{seed}" / f"{s}.m3.json"
            assert sha in js.read_text(encoding="utf-8"), js
            npz = js.with_suffix(".npz")
            rec[s] = load_m3(js, npz, bench.CFG, bench.INVENTORY)
            dec[s] = greedy_decode(rec[s].probs, bench.M3_INVENTORY.blank_id)[0]
        phones += phone_rows(src, gold, rec, artifacts(art_of(run, seed), sha), published, run,
                             seed, tag)["B_gmu"]  # fmt: skip
        rows = per_rows(src, dec, tag)
        compare(f"{tag}|B_gmu", "per", u["B_gmu_m3_per"], per_of(rows))
        pers += rows
    write(name, phones, pers)
    print(name, len(extra), "checkpoint", flush=True)


def write(name: str, phones: list[dict], pers: list[dict]) -> None:
    for f, rows in (("phones", phones), ("per_counts", pers)):
        if rows:
            tr.write_csv(OUT / name / f"{f}.csv", rows)


def main() -> None:
    src = ft.Sources()
    if GROUP == "zero_vn":
        finetuned(src, "zero_vn", TMP / "v3_retrain/external/artifacts",
                  TMP / "tier2/ws2_external")  # fmt: skip
    elif GROUP == "trunk":
        finetuned(src, "trunk", TMP / "tier2/ws4/trunk_v1_epadb/artifacts",
                  TMP / "tier2/ws4/trunk_v1_epadb/report")  # fmt: skip
    else:
        ws4 = TMP / "multidataset/m4_v2/ws4_gmu/sentence"
        v3 = TMP / "multidataset/m4_v3/epadb_only"
        sent = TMP / "tier2/gmu_sentence_l2arctic_all"
        base = Path(os.environ["BASELINE_ARTIFACTS"])
        saved_gmu(src, "7c19bf8__gmu_sentence", ws4, "external_baseline_7c19bf8",
                  lambda run, seed: base / run / f"seed_{seed}")  # fmt: skip
        saved_gmu(src, "joint_full__gmu_sentence", ws4, "external",
                  lambda run, seed: ws4 / run / f"seed_{seed}/artifacts")  # fmt: skip
        for tag, root in (("sentence", sent), ("paragraph", v3)):
            saved_gmu(src, f"l2arctic_all__gmu_{tag}", root, "external_l2arctic_all",
                      lambda run, seed, root=root: root / run / f"seed_{seed}/artifacts")  # fmt: skip  # noqa: E501
    bad = [g for g in gate if not g["ok"]]
    tr.dump(OUT / f"gate_{GROUP}.json", {"checked": len(gate), "mismatches": bad, "rows": gate})
    print(f"gate {GROUP}: {len(gate) - len(bad)}/{len(gate)} khớp")


if __name__ == "__main__":
    main()
