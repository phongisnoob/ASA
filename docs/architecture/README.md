# Architecture and module contracts

The monorepo keeps the module package layouts, dependency manifests, and CLIs
separate. Docker Compose uses an API wrapper for each module; the wrappers
invoke only the supported module commands or analysis entry points.

```mermaid
sequenceDiagram
    participant UI as Gradio demo
    participant M2 as M2 service
    participant M3 as M3 service
    participant M4 as M4 service
    UI->>M2: WAV + transcript
    M2->>M2: prepare-corpus, validate-corpus, align-mfa
    M2-->>UI: M2 alignment JSON + corpus manifest + canonical WAV path
    UI->>M3: canonical WAV + M2 corpus manifest + selected CTC checkpoint
    M3->>M3: predict
    M3-->>UI: M3 metadata JSON + posterior NPZ
    UI->>M4: M2 JSON + M3 JSON + M3 NPZ
    M4->>M4: analyze
    M4-->>UI: validated M4 JSON
    UI->>M2: cleanup request workspace
```

The M2 corpus manifest binds the prepared canonical WAV to its SHA-256. M3
checks that exact audio path and hash before inference. M4 validates M2/M3
schemas, timing, inventory, audio hash, and posterior dimensions. See the
versioned documents in `contracts/` and M4's runtime validators.

## Evidence levels

- M2 output includes canonical targets and forced-alignment intervals. M2 sets
  `realized_phone` to null and does not report actual pronunciation.
- M3 output `asa_m3_phone_posteriors` schema 1.0 contains `[T,40]` frame
  probabilities, exact frame timing arrays, and CTC decoding metadata. Class 0
  is blank; classes 1–39 follow the M2 inventory.
- M4 output `asa_m4_mdd_result` schema 1.0 contains per-phone evidence and
  uncertainty. The runtime `validate_output` function is the authoritative
  validator for the complete output contract.

The included M4 input bundle is explicitly synthetic and tests contract
handling only. It cannot establish real M2→M3→M4 experimental integration.
