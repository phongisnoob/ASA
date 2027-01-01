# Internal module APIs

These API wrappers coordinate the existing module interfaces for the Gradio
demo. Their `/v1/*` request bodies are private orchestration messages; they do
not replace or redefine the M2/M3/M4 data contracts.

- M2 invokes `asa-m2 prepare-corpus`, `validate-corpus`, and `align-mfa` with
  their supported arguments. MFA uses the M2 configured `legacy` mode and an
  explicitly configured installed acoustic model.
- M2's settings come from `$ASA_M2_CONFIG`, else M2's packaged `default.yaml`, as for the
  `asa-m2` CLI and the demo pipeline (`docker-compose.yml` does not pass the variable on, so
  containers use the packaged file). `m2_service.yaml` is merged on top and holds only what
  concerns the service itself.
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

All services mount the same temporary `/work` volume. The demo requests cleanup
after each run. Only the Gradio UI is exposed to the host; the module APIs stay
on the Compose network.
