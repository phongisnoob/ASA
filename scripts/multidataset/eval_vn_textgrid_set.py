"""M3 PER and M4 detection of the frozen Vietnamese LOSO checkpoints on a manually annotated set.

    python scripts/multidataset/eval_vn_textgrid_set.py WORK --mode heldout|unseen

WORK holds canonical_audio_manifest.csv (asa_m3 prepare-canonical-audio), m2_alignment/json
(asa-m2 align-mfa) and features_layer_18 (asa_m3 extract-features --hidden-state-layer 18).

heldout  the speakers are the 4 L2-ARCTIC Vietnamese speakers (e.g. their suitcase narratives):
         each is scored only by the 3 checkpoints that held it out.
unseen   new speakers (e.g. annotated paper1 recordings): all 12 checkpoints score every speaker.

Each run uses its own saved OP1/OP2 `auto` artifact (fitted on its 3 Vietnamese dev speakers).
Gold is built as in the Vietnamese LOSO: minimum-edit alignment of the M2 targets to the manual
perceived phones. Nothing is trained, selected or refitted here. Writes WORK/m4/{gold.csv,
per_run_metrics.csv}; rows have group "all" (unseen only) or a speaker id.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "modules/m3/src"), str(REPO / "modules/m4/src")]
from asa_m3.audio_dataset import sha256_file  # noqa: E402
from asa_m3.checkpoint_io import load_checkpoint_safely  # noqa: E402
from asa_m3.ctc import greedy_decode  # noqa: E402
from asa_m3.export import export_m4  # noqa: E402
from asa_m3.inventory import PhoneInventory as M3Inventory  # noqa: E402
from asa_m3.metrics import align_counts  # noqa: E402
from asa_m4.adapters.m2_adapter import load_m2  # noqa: E402
from asa_m4.adapters.m3_adapter import load_m3  # noqa: E402
from asa_m4.config import EvaluationSettings, load_config  # noqa: E402
from asa_m4.diagnosis.sequence_aligner import (  # noqa: E402
    DecodedToken,
    TargetToken,
    align_sequences,
)
from asa_m4.evaluation.evaluator import evaluate  # noqa: E402
from asa_m4.evaluation.gold import GoldTable, load_gold  # noqa: E402
from asa_m4.evaluation.loso_runner import (  # noqa: E402
    CHECKPOINT_SHA256,
    _flatten_result,
    _score_exclusions,
)
from asa_m4.pipeline import analyze_loaded, resolve_inventory  # noqa: E402
from asa_m4.schemas.calibration import CalibrationArtifact  # noqa: E402

RUNS = REPO / ".tmp/m3_loso_layernorm_20261210/runs"
ARTIFACTS = REPO / ".tmp/m4_loso_layernorm_results/artifacts"
REVISION = "1a640f32ac3e39899438a2931f9924c02f080a54"
SPEAKER_BY_FOLD = {1: "HQTV", 2: "PNV", 3: "THV", 4: "TLV"}
KEYS = ("per", "coverage", "selective_f1", "forced_f1", "pr_auc", "roc_auc", "far", "frr", "ece")
CONFIGS = REPO / "modules/m2/configs"


def build_gold(work: Path, canon: dict, inventory, out: Path):
    seq_cfg = replace(load_config(REPO / "modules/m4/configs/default.yaml").sequence,
                      time_tiebreak=False)
    m2_files = {p.stem: p for p in (work / "m2_alignment/json").glob("*.json")}
    ids = sorted(set(canon) & set(m2_files))
    rows, m2_records = [], {}
    counts = {"correct": 0, "substitution": 0, "deletion": 0, "insertion": 0}
    for sid in ids:
        row, m2 = canon[sid], load_m2(m2_files[sid])
        assert m2.speaker_id == row["speaker_id"] and m2.audio_sha256 == row["audio_sha256"], sid
        canonical = sorted(m2.canonical_phones or [], key=lambda p: p.index)
        by_index: dict[int, list] = {}
        for interval in m2.phone_intervals:
            if interval.canonical_phone_index is not None:
                by_index.setdefault(interval.canonical_phone_index, []).append(interval)
        assert {p.index for p in canonical} == set(by_index), sid
        targets = []
        for k, phone in enumerate(canonical):
            (iv,) = by_index[phone.index]
            targets.append(TargetToken(
                seq_index=k, phone_id=phone.phone_id, phone=phone.phone, phone_index=iv.phone_index,
                canonical_phone_index=phone.index, word_index=phone.word_index,
                start=iv.start_time, end=iv.end_time))
        decoded = [DecodedToken(seq_index=i, phone_id=inventory.phone_id(p), phone=p, start=None,
                                end=None, confidence=None)
                   for i, p in enumerate(json.loads(row["phone_labels"]))]
        for op in align_sequences(targets, decoded, seq_cfg):
            if op.op == "insertion":
                counts["insertion"] += 1
                continue
            label = "correct" if op.op == "match" else op.op
            counts[label] += 1
            rows.append({"sample_id": sid, "speaker_id": row["speaker_id"], "label": label,
                         "phone_index": op.target.phone_index, "target_phone": op.target.phone,
                         "realized_phone": op.decoded.phone if op.decoded else "",
                         "insertion_after_phone_index": "", "l1": row["l1"], "split": ""})
        m2_records[sid] = m2
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gold.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps({"utterances": len(ids), "gold_counts": counts}), flush=True)
    return ids, m2_records, load_gold(out / "gold.csv", split_column="split", use_split=None)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("work", type=Path)
    p.add_argument("--mode", choices=("heldout", "unseen"), required=True)
    a = p.parse_args()
    work, out = a.work, a.work / "m4"
    cfg = load_config(REPO / "modules/m4/configs/real_m2.yaml")
    inventory = resolve_inventory(cfg, str(CONFIGS / "phone_to_id.json"))
    m3_inventory = M3Inventory.load(
        CONFIGS / "phone_to_id.json", CONFIGS / "id_to_phone.json",
        CONFIGS / "phoneme_inventory.json",
        REPO / "modules/m4/src/asa_m4/resources/default_phone_inventory.json")
    canon = {r["sample_id"]: r for r in
             csv.DictReader((work / "canonical_audio_manifest.csv").open(encoding="utf-8-sig"))}
    ids, m2_records, gold = build_gold(work, canon, inventory, out)
    spk_of = {sid: canon[sid]["speaker_id"] for sid in ids}
    if a.mode == "heldout":
        assert set(spk_of.values()) <= set(SPEAKER_BY_FOLD.values())
    else:
        assert not set(spk_of.values()) & set(SPEAKER_BY_FOLD.values())
    groups = {g: GoldTable([r for r in gold.rows if spk_of[r.sample_id] == g], gold.sha256,
                           gold.source, split_filter=f"speaker:{g}", notes=list(gold.notes))
              for g in sorted(set(spk_of.values()))}
    if a.mode == "unseen":
        groups["all"] = gold
    settings = EvaluationSettings(min_group_size=1, ece_bins=10)
    features = work / "features_layer_18"

    metrics = []
    for fold, held_out in SPEAKER_BY_FOLD.items():
        run_ids = [s for s in ids if a.mode == "unseen" or spk_of[s] == held_out]
        if not run_ids:
            continue
        for seed in (42, 52, 62):
            ckpt = RUNS / f"fold_{fold}" / f"seed_{seed}" / "best.pt"
            sha = sha256_file(ckpt)
            assert sha == CHECKPOINT_SHA256[(held_out, seed)]
            state = load_checkpoint_safely(ckpt)
            assert state["config"]["model"].get("normalize_hidden_states") is True
            w, b = state["head"]["weight"].float(), state["head"]["bias"].float()
            m3_by_id, sdi = {}, {}
            for sid in run_ids:
                with np.load(features / f"{sid}.npz", allow_pickle=False) as v:
                    x = torch.from_numpy(np.ascontiguousarray(v["features"], dtype=np.float32))
                    starts = np.asarray(v["frame_start_seconds"])
                    ends = np.asarray(v["frame_end_seconds"])
                with torch.inference_mode():
                    probs = torch.softmax(
                        F.linear(F.layer_norm(x, x.shape[-1:]), w, b), dim=-1
                    ).numpy()
                audio = Path(canon[sid]["audio_path"])
                paths = export_m4(
                    sid, canon[sid]["speaker_id"], audio, 16000, probs, starts, ends, m3_inventory,
                    out / "m3" / held_out / f"seed_{seed}",
                    str(state.get("model_id", "asa-m3-xls-r-ctc")),
                    state["resolved_model_revision"],
                    {"canonical_audio_sha256": canon[sid]["audio_sha256"],
                     "canonical_audio_path": str(audio), "m2_sample_id": sid,
                     "frame_centers_seconds": ((starts + ends) / 2).tolist()},
                    {"checkpoint_sha256": sha, "checkpoint_fold": fold, "checkpoint_seed": seed,
                     "held_out_speaker": held_out, "hidden_state_layer": 18,
                     "resolved_model_revision": REVISION})
                m3_by_id[sid] = load_m3(paths[0], paths[1], cfg, inventory)
                hyp, _ = greedy_decode(np.log(np.clip(probs, 1e-12, 1)), 0)
                ref = [int(i) for i in json.loads(canon[sid]["phone_ids"])]
                sdi[sid] = (*align_counts(ref, hyp), len(ref))
            for op in ("OP1", "OP2"):
                artifact = CalibrationArtifact.load(
                    ARTIFACTS / held_out / f"seed_{seed}" / f"{op}_auto.json")
                dev = artifact.development_data
                assert dev["m3_checkpoint_sha256"] == sha and held_out not in dev["speaker_ids"]
                preds = {s: analyze_loaded(m2_records[s], m3_by_id[s], cfg, inventory, artifact)
                         for s in run_ids}
                for name, table in groups.items():
                    keep = {r.sample_id for r in table.rows} & set(run_ids)
                    if not keep:
                        continue
                    sub = {s: q for s, q in preds.items() if s in keep}
                    report = evaluate(sub, table, settings, calibration=artifact)
                    row = _flatten_result(held_out, seed, "auto", op, report, artifact,
                                          _score_exclusions(table.phone_rows, sub, cfg))
                    tot = [sum(sdi[s][j] for s in keep) for j in range(4)]
                    row.update(group=name, per=100 * sum(tot[:3]) / tot[3], n_ref_phones=tot[3])
                    metrics.append(row)
            print(f"done {held_out}/seed_{seed}", flush=True)

    with (out / "per_run_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(metrics)
    for op in ("OP1", "OP2"):
        print(f"\n{op} auto (mean ± SD over the runs that scored each group)")
        for g in groups:
            rs = [r for r in metrics if r["operating_point"] == op and r["group"] == g]
            cells = []
            for k in KEYS:
                v = [float(r[k]) for r in rs if r.get(k) not in (None, "")]
                cells.append(f"{k}={st.mean(v):.3f}±{st.pstdev(v):.3f}" if v else f"{k}=—")
            print(f"  {g:10s} n={len(rs):2d} " + " ".join(cells))


if __name__ == "__main__":
    main()
