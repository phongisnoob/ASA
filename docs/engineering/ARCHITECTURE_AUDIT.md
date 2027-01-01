# Architecture audit

Date: 2027-01-01. Baseline: commit `fabe81a` on `research/asa-unified-pronunciation-assessment`.
Method: code reading by four independent reviewers, then a direct check of each item listed here.
No model, audio, MFA or dataset was used. This is an engineering record; research decisions are in
[`research/`](../../research/README.md) and are not changed by it.

## Data flow

| Step | Service path (demo) | CLI path |
|---|---|---|
| Entry | `apps/demo/app.py` `run_live`, over HTTP | `scripts/demo_cli.py` → `scripts/demo_pipeline/stages.py` |
| M2 alignment | `apps/services/m2_api.py` runs the `asa-m2` CLI; MFA worker | `asa-m2` subprocess |
| M3 posteriors | `apps/services/m3_api.py`, `M3Predictor` in process | `asa-m3` subprocess |
| M4 evidence and decisions | `apps/services/m4_api.py`, `analyze_sample` in process | `asa-m4` subprocess |
| Merge of sentences | `apps/demo/app.py` `merge_sentences` | not applicable (one recording) |

Module packages do not import each other. They meet at versioned files: the M2 JSON, the M3
`.m3.json` + `.m3.npz`, the M4 calibration artifact and the M4 output JSON. M3 also reads the M2 and
M4 phone inventories to check that the three agree. The M3 service, the demo and the demo CLI read the
M3 pair through `apps/m3_scores.py`; M4 uses its own adapter. Phone and word numbers of a recording
with several sentences are counted once, by the M2 service (`index_offsets`).

## Component status

| Component | Status |
|---|---|
| M2 normalisation, G2P, corpus, MFA alignment | Implemented; unit tests pass. Live MFA not run here |
| M2 Qwen aligner | Present; marked unverified by its own CLI |
| M3 inference and export | Implemented; tests pass with fake encoders |
| M4 scoring, calibration, evaluation | Implemented; tests pass on synthetic fixtures |
| M4 insertions | Partial: candidates stay `uncertain`; the gap scorer is opt-in |
| Services and demo | Implemented; guard tests pass. Containers not built here |
| Per-L1 calibration map | Partial: the service supports it, the demo never sends `speaker_l1` |
| `contracts/` | Real M2, M3-exporter and M4 output is validated against all three schemas on synthetic files (Increments 05 and 07) |

## What is already strong

- Sample, speaker and audio-hash pairing is checked across M2, M3 and M4; a mismatch stops the run.
- Checkpoints load with `weights_only=True` after SHA-256, inventory and configuration checks.
- Posterior type, shape, normalisation and timing are validated on both sides of the M3/M4 boundary.
- Unknown keys in M2 and M4 YAML configuration are rejected.
- Request identifiers and workspace paths are validated.

## Main weaknesses

The ranked list, with evidence and proposed fixes, is in
[`IMPLEMENTATION_BACKLOG.md`](IMPLEMENTATION_BACKLOG.md). Three themes recur:

1. **Status stronger than the check behind it.** Calibration reported `verified` without comparing
   the posterior temperature (fixed, see [`IMPLEMENTATION_LOG.md`](IMPLEMENTATION_LOG.md)); M3 health
   reported `ready` after a failed model load (also fixed); M2 cleanup always
   reported `cleaned: true` (fixed, Increment 08; leftover workspaces are reported, and swept if a retention time is set); the publication audit passes files that contain escaped machine paths.
   Three of four readers of M3 scores did not check the digest, and the demo CLI accepted calibration
   files M4 refuses (both fixed, Increment 08).
2. **Two paths, different settings.** The demo service aligned with a wider MFA beam than the CLI (fixed,
   Increment 06). M2 and the demo numbered the phones of several sentences by different rules (fixed,
   Increment 08).
3. **Contracts published but not enforced by a test**, mainly for M3 (fixed, Increments 04, 05 and 07).
