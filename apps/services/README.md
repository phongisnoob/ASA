# Internal module APIs

These API wrappers coordinate the existing module interfaces for the Gradio
demo. Their `/v1/*` request bodies are private orchestration messages; they do
not replace or redefine the M2/M3/M4 data contracts.

- M2 invokes `asa-m2 prepare-corpus`, `validate-corpus`, and `align-mfa` with
  their supported arguments. MFA uses the M2 configured `legacy` mode and an
  explicitly configured installed acoustic model.
- M3 invokes `asa-m3 predict` using the prepared M2 manifest and the exact
  canonical audio path. The M3 checkpoint is supplied externally.
- M4 invokes `asa-m4 analyze` using the M2 phone mapping and the M2 JSON / M3
  JSON+NPZ artifacts. To enable calibrated scoring, set
  `ASA_M4_CALIBRATION_PATH` to the artifact path inside the container (for
  example `/models/m4/calibration.json`) and place the file in the host
  directory configured by `ASA_M4_CALIBRATION_HOST_DIR` (default
  `./local-models/m4`). `/health` validates the artifact with
  `asa-m4 inspect-calibration` (kind, schema, phone inventory) and reports its
  recorded M3 scope under `calibration`; a missing or invalid file marks the
  service not ready. Each `/v1/analyze` call is refused with 422 when the
  artifact's recorded M3 checkpoint, fold, seed, layer or encoder revision
  differs from the M3 output's `model_provenance`, so a mismatched artifact is
  never applied silently.
- M2 creates `/work/<request_id>` exclusively. A request whose workspace already
  exists gets 409 and leaves it untouched; a request that fails or is cancelled
  removes only the workspace it created. Uploads must be readable WAV files with
  at least one channel, a sample rate of 8 kHz or higher, and a duration within
  `ASA_MAX_AUDIO_SECONDS` (default 90). Transcripts are limited to
  `ASA_MAX_TRANSCRIPT_WORDS` words (default 150).

All services mount the same temporary `/work` volume. The demo requests cleanup
after each run. Only the Gradio UI is exposed to the host; the module APIs stay
on the Compose network.
