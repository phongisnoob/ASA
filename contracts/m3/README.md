# M3 → M4 contract

M3 writes `<sample_id>.m3.json` and `<sample_id>.m3.npz` with its existing
`asa_m3.export.export_m4` implementation. The JSON schema describes that
exporter. The NPZ must include `scores` shaped `[T,40]`, one frame-time array
per frame (`frame_start_seconds`, `frame_end_seconds`, and
`frame_centers_seconds`), and the decoded CTC arrays. The metadata declares the
score key, timing key, inventory, blank ID, class order, model identity,
revision, and exact input audio SHA-256.

The class axis is blank ID 0 then the 39 M2 phones. M4's runtime adapter is
authoritative for NPZ contents and timing validation. M3 scores are not
calibrated correctness probabilities.
