# ASA Gradio demo

The interface is an experimental research prototype. It displays M2's
canonical phone timing, M3's decoded phone sequence and uncalibrated frame
posteriors, and M4's phone-level evidence and uncertainty. It does not show an
aggregate pronunciation score.

Live mode takes a WAV upload or a microphone recording (saved as WAV), a
transcript that the sample-sentence buttons can fill, and a **Clear** button
that resets the inputs and results. The phone detail table can be filtered to
All phones, Errors only, or Uncertain & candidates. These change input and
display only, not M2/M3/M4 processing.

The live and configured-example views share the same deterministic result
presentation: calibration status and decision counts, color-coded word/phone
cards, and a filterable phone detail table. Alignment, insertion candidates,
model sequence, M4 JSON, and the downloadable M2/M3/M4 bundle are in the
collapsed technical section. Display labels map directly from M4 fields and
reason codes; transcript and result text is escaped before rendering HTML.

## Local UI

Install `apps/demo/requirements.txt` in its own Python 3.12 environment and run:

```powershell
python apps/demo/app.py
```

It listens on `127.0.0.1:7860`; `GRADIO_SERVER_NAME` and `GRADIO_SERVER_PORT`
change that. The demo has no login, so read this before using another address: [Network exposure](../../docs/architecture/deployment.md#network-exposure).

For local validation, install `apps/demo/requirements-dev.txt` and run
`python -m pytest tests/integration/test_demo_validation.py -q`. The browser
smoke script is `scripts/check_demo_browser.py`; it checks the rendered page,
quick transcript examples, Clear, the mobile viewport, and the unconfigured-
example message after the app is actually running. Set
`ASA_DEMO_BROWSER_URL` when testing a non-default local port.
Install `apps/demo/requirements-browser.txt` in that environment and run
`python -m playwright install chromium` before using the browser smoke script.

The page starts even when inference dependencies are missing. Live mode then
returns the service's exact preflight blocker. The upload limit is 30 MiB and
90 seconds, and the transcript limit is 150 words, by default; configure
`ASA_MAX_UPLOAD_MB`, `ASA_MAX_AUDIO_SECONDS` and `ASA_MAX_TRANSCRIPT_WORDS` to
change them. Input audio is copied to a
request workspace shared by the isolated services. The demo asks for its deletion after
each request and shows the answer as `recording_deletion` under "Technical details": removed,
scheduled, or not confirmed. Recordings that a crash leaves behind are deleted only if
`ASA_WORKSPACE_RETENTION_HOURS` is set (see
[Workspace lifecycle](../services/README.md#workspace-lifecycle)). Gradio keeps its own copy of the upload in
the demo process's cache; while the demo runs it deletes files older than five minutes, checking
every five minutes (`delete_cache`). The JSON download is temporary and contains analysis
artifacts, not the uploaded recording.

## Example bundle

No permission-cleared real-speech example is currently included. To enable this
mode, store a bundle outside Git and set `ASA_DEMO_EXAMPLE_BUNDLE` to its
`bundle.json`. All paths are relative to the bundle directory and must remain
inside it. The bundle must explicitly record permission provenance:

```json
{
  "permission_status": "cleared",
  "permission_reference": "internal consent/license record identifier",
  "audio_file": "sample.wav",
  "m2_json": "sample.json",
  "m3_json": "sample.m3.json",
  "m3_scores": "sample.m3.npz",
  "m4_json": "sample.m4.json"
}
```

The app checks sample identity, the M3 pair and the M4 contract kind. The M3 check
covers the score digest (`scores_sha256`), array shapes, finite values and class order;
see the [M3 contract](../../contracts/m3/README.md). A bundle whose metadata records no
digest still loads, and its provenance says `m3_scores_integrity_verified: false`. That
value says only whether the scores belong to their metadata; permission is recorded
separately and neither implies the other. The app does not synthesize missing values. The small fixture under
`modules/m4/examples/m3_output_contract/` is synthetic and is for software
tests only; it must not be configured as a spoken example.
