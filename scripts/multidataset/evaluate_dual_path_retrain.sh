#!/usr/bin/env bash
# Score a Dual-Path retrain exactly as Phase 3 did, from the runs' exported log-probabilities.
#
#   scripts/multidataset/evaluate_dual_path_retrain.sh RUNS_DIR OUT_DIR
#
# RUNS_DIR  the `runs/` folder written by notebooks/v3_dual_path_retrain_colab.ipynb (copied from
#           Drive; only export/, summary.json, provenance.json... are needed, not the .pt files).
# OUT_DIR   where selection, rescoring and tables go (e.g. .tmp/v3_retrain).
#
# Steps (Phase 3 protocol, unchanged): select each unit's checkpoint on EpaDB dev
# (score_finetuned_m4.py select), score it on eval_600 (score), join it with the frozen
# 7c19bf8 detection into Dual-Path (build_dual_path.py), and compute the v3 tables with paired
# bootstrap CIs against 7c19bf8 (report_tables.py --edition v3 --raw).
set -euo pipefail
cd "$(dirname "$0")/../.."
RUNS_DIR=$(cd "$1" && pwd)
OUT=$2
PY=${PY:-.tmp/ci_venvs/m3/Scripts/python.exe}
OLD=.tmp/v3/rescore   # inputs that do not depend on the retrain: 7c19bf8 scoring and gold
export PYTHONIOENCODING=utf-8 PYTHONPATH=modules/m3/src ASA_V3_RUNS=$RUNS_DIR

mkdir -p "$OUT/rescore" "$OUT/tables"
for item in baseline_7c19bf8__vn_loso vn600_manifest.csv gold_with_insertions.csv; do
    [ -e "$OUT/rescore/$item" ] || cp -r "$OLD/$item" "$OUT/rescore/"
done
$PY scripts/multidataset/score_finetuned_m4.py select --out "$OUT/m4ft"
$PY scripts/multidataset/score_finetuned_m4.py score --out "$OUT/m4ft" --rescore "$OUT/rescore"
$PY scripts/multidataset/build_dual_path.py --rescore "$OUT/rescore" \
    --detection baseline_7c19bf8__vn_loso --finetuned zero_vn__vn_loso --name dual_zero_vn__vn_loso
$PY scripts/multidataset/build_dual_path.py --rescore "$OUT/rescore" \
    --detection baseline_7c19bf8__vn_loso --finetuned vn_adapted__epadb_only --name dual_vn_adapted__vn_loso
$PY scripts/multidataset/report_tables.py "$OUT/tables" --edition v3 --raw "$OUT/rescore" > "$OUT/tables/tables.md"
grep -E "dual_vn_adapted__vn_loso \| PER" "$OUT/tables/tables.md" || true
