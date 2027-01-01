# Internal module APIs

These API wrappers coordinate the existing module interfaces for the Gradio
demo. Their `/v1/*` request bodies are private orchestration messages; they do
not replace or redefine the M2/M3/M4 data contracts.

- M2 invokes `asa-m2 prepare-corpus`, `validate-corpus`, and `align-mfa` with
  their supported arguments. MFA uses the M2 configured `legacy` mode and an
  explicitly configured installed acoustic model.
- M2's settings come from `$ASA_M2_CONFIG`, else M2's packaged `default.yaml`, as for the
  `asa-m2` CLI and the demo pipeline. Containers use the packaged file unless the overlay
  `docker-compose.m2-config.yml` is added; see
  [Custom M2 settings](../../docs/architecture/deployment.md#custom-m2-settings).
  `m2_service.yaml` is merged on top and holds only what concerns the service itself.
- M2 keeps MFA loaded: it starts `mfa_worker.py` (in the MFA conda
  environment, on `127.0.0.1:8765`, or `ASA_MFA_WORKER_PORT`) at service
  start-up, and `align-mfa` sends the corpus to it through
  `alignment.mfa.worker_url` in `m2_service.yaml` (with another port, M2 adds a
  `--config` that sets the matching URL). The worker serves each request on its
  own thread, so its `/health` answers during a long alignment; alignments run
  one at a time. When `asa-m2` cannot reach the worker (it died or never
  answered), M2 stops it, starts a new one and retries the alignment once.
  The worker repeats `mfa align`'s two passes (speaker adaptation, same beams,
  `acoustic_scale` 0.083333, same TextGrid clean-up).
  MFA dithers its features, so neither `mfa align` nor the worker is exactly
  repeatable; on 40 recordings their phone boundaries agree as closely as two
  `mfa align` runs do. `/health` reports `mfa_worker`.
- A transcript with several sentences (ending in `.`, `!` or `?`, but not after
  `Mr.`, `Dr.`, `e.g.`, initials such as `J.` and the like, nor inside `3.14`;
  `U.S.`, `a.m.`, `etc.` and similar end one only before a capital letter) is
  aligned once whole, cut in the middle of each pause between sentences, and
  each sentence is aligned again as its own sample. A recording over 20 s or 30
  words without sentence punctuation is cut at its pauses (a gap of 0.35 s or
  more, else the longest gap near an even split) into parts of at most about 25
  words. Each clip extends 0.12 s into its neighbours (within the recording) so
  edge consonants are not cut off; its alignment is then kept inside the
  sentence. The response lists the sentences under `segments` with
  `offset_seconds` (where the clip starts), `clip_start_seconds`,
  `clip_end_seconds`, `pad_left_seconds` and the sentence's own
  `sentence_start_seconds` / `sentence_end_seconds`. The top-level `m2_record`
  then holds those sentence alignments on the recording's time axis
  (`m2_record_source: "sentence_segments"`), so the demo's timeline shows the
  same phone times as the M4 results.
  Each entry of `segments` also has `index_offsets`; see
  [Index numbering](#index-numbering).
- M3 loads the selected checkpoint once per process (in the background at
  start-up, or on the first request) and keeps it in memory; every
  `/v1/predict` and `/v1/predict_batch` call runs `asa_m3`'s predictor in
  process on the prepared M2 manifest and exact canonical audio path, one
  forward pass at a time, and writes the same JSON+NPZ pair `asa-m3 predict`
  writes. `ASA_M3_WARMUP=0` skips the 0.5 s warm-up pass after loading;
  `ASA_M3_DTYPE=fp16` runs float16 on CUDA (float32 otherwise);
  `ASA_M3_TEMPERATURE` overrides the checkpoint's posterior temperature (1 by
  default). `/health` reports `model_loaded` and, once loaded, `model`. After a
  failed load or warm-up it reports `ready: false` with the error in `missing`;
  the next request retries the load. While the first load is still running it
  reports `ready: true` with `model_loaded: false`, and requests wait for it. A v3
  checkpoint with a fine-tuned encoder (`encoder_frozen: false` or
  `trainable_top_layers`) is loaded with its `encoder` weights; set
  `ASA_M3_MODEL_REVISION` and the encoder directory to its pinned base snapshot.
  The demo analyses each sentence with M4 and joins the results on the
  recording's time axis.
- M4 runs `asa_m4`'s analysis in process (what `asa-m4 analyze` does) using
  the M2 phone mapping and the M2 JSON / M3 JSON+NPZ artifacts.
  `/v1/analyze_batch` analyses all sentences of one request in one call, in
  order. `ASA_M4_CONFIG` optionally names an M4 YAML (as `asa-m4 --config`),
  e.g. one with `insertion_scoring.combiner_path` to add uncalibrated
  `insertion_gap_scores`. To enable calibrated scoring, set
  `ASA_M4_CALIBRATION_PATH` to the artifact path inside the container (for
  example `/models/m4/calibration.json`) and place the file in the host
  directory configured by `ASA_M4_CALIBRATION_HOST_DIR` (default
  `./local-models/m4`). `/health` validates the artifact once per file version
  (kind, schema, phone inventory, as `asa-m4 inspect-calibration`), keeps it in
  memory and reports its recorded M3 scope under `calibration`; a missing or
  invalid file marks the service not ready. `ASA_M4_CALIBRATION_MAP`, a JSON
  object such as `{"vn": "/models/m4/vn.json", "non_vn_other":
  "/models/m4/other.json"}`, adds one artifact per speaker L1: a request's
  `speaker_l1` picks its own entry, else `non_vn_other` for an L1 other than
  `vn`, else `ASA_M4_CALIBRATION_PATH`. `/health` reports every map artifact
  under `calibration_map`. Each `/v1/analyze` call is refused with 422 when the
  artifact's recorded M3 checkpoint, fold, seed, layer, encoder revision or
  posterior temperature differs from the M3 output's `model_provenance`, so a
  mismatched artifact is never applied silently. A checkpoint-scoped artifact that
  records no temperature applies only at temperature 1: setting `ASA_M3_TEMPERATURE` to
  another value requires an artifact fitted at that value.
- M2 creates `/work/<request_id>` exclusively. A request whose workspace already
  exists gets 409 and leaves it untouched; a request that fails or is cancelled
  removes only the workspace it created. Uploads must be readable WAV files with
  at least one channel, a sample rate of 8 kHz or higher, and a duration within
  `ASA_MAX_AUDIO_SECONDS` (default 90). Transcripts are limited to
  `ASA_MAX_TRANSCRIPT_WORDS` words (default 150).

All services mount the same temporary `/work` volume. Only the Gradio UI is exposed to
the host; the module APIs stay on the Compose network.

## Workspace lifecycle

`/work/<request_id>` holds the uploaded recording and every intermediate file of a request.

| Event | Effect |
|---|---|
| `/v1/align` starts | M2 creates the directory |
| `/v1/align` fails or is cancelled | M2 deletes it, once the `asa-m2` command it started has ended. If the service itself is killed or forced to stop, files can be left for the sweep below |
| `/v1/align` succeeds | It stays, because M3 and M4 read and write it |
| M3 or M4 gets a request whose workspace does not exist | 404; the directory is not created |
| The workspace is deleted while M3 or M4 works in it | 410; what they wrote after the deletion is removed again |
| `DELETE /v1/work/<request_id>` | M2 deletes it; the demo sends this at the end of every run, also after an error |

| Answer to DELETE | Meaning |
|---|---|
| 200, `cleaned: true`, `removed` | The directory existed and nothing of it is left |
| 200, `cleaned: true`, `absent` | There was no such directory |
| 202, `cleaned: false`, `scheduled` | M2 is still aligning this request and deletes the directory when that ends |
| 500, `cleaned: false`, `failed` | Files are left. The M2 log names them, relative to `/work`; the request can be repeated |

DELETE waits only for M2's own alignments (one service process). It does not wait for M3 or M4:
a client should send it after its last request has ended.

### Leftover workspaces

If the demo or M2 is killed, or a deletion fails, the recording stays in the `pipeline-work`
volume. To tell leftovers from workspaces in use, M2, M3 and M4 renew the lease of a workspace,
the time of its `.lease` file, when a request starts and every minute until it ends. M2 looks
at the leases when it starts and every five minutes.

| `ASA_WORKSPACE_RETENTION_HOURS` | Effect |
|---|---|
| empty (default) | Nothing is deleted. M2's log names workspaces whose lease is older than 2 hours |
| a number, at least 2 | M2 deletes a workspace when two checks in a row find the same lease older than this |
| anything else | M2 does not start |

- Before M2 deletes a workspace it renames it to `.swept-<request_id>`. If the deletion is cut short,
  the next check finishes it when a number is set; otherwise the log names the directory.
- A workspace without a `.lease` file, for example from an older version, is named in the log and
  never deleted.
- A client that waits longer than this time between two requests for one workspace can lose it;
  the next request then gets 404. The demo does not wait.
- Use the same version of M2, M3 and M4: an older M3 or M4 renews no lease.

To remove everything at once, stop the stack; this deletes the volume with every workspace in it:

```powershell
docker compose down --volumes
```

## Index numbering

| Index | Counts | Not counted |
|---|---|---|
| `phone_index` | M2 phone-tier entries: phones, OOV markers, unknown labels | silence |
| `canonical_phone_index` | entries of `canonical_phones` (targets of words with a selected variant) | OOV words, words without a selected variant |
| `word_index` | tokens of the transcript | |
| `interval_index` | rows of one alignment list, silence included | |

M4 has one result per M2 phone and one, with `phone_index: null`, per target without an
interval. It has none for OOV markers and unknown labels, so its `phone_index` values can
have gaps.

Each sentence of a recording is analysed on its own, with indices from 0. M2 counts how far
they move on the whole recording and returns it as `index_offsets` of the segment (one
number for each of the first three rows). Both the top-level `m2_record` and the demo's
merged M4 result use these numbers, so one phone has one set of indices everywhere. Do not
derive them from the length of M4's lists.
