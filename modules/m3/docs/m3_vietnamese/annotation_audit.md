# Rebuilding the Vietnamese annotation audit

`asa-m3 generate-annotation-audit` recomputes the four-speaker annotation report from per-archive `audit_archive()` results. It requires the declared HQTV/PNV/THV/TLV set and validates each eligible sample's actual-phone labels against the canonical manifest before writing.

Example (run from `modules/m3` with `PYTHONPATH=src`):

```powershell
py -3.14 -m asa_m3.cli generate-annotation-audit `
  --archive modules/m2\downloads\l2arctic\HQTV.zip `
           modules/m3\data\raw\l2_arctic\PNV.zip `
           modules/m3\data\raw\l2_arctic\THV.zip `
           modules/m3\data\raw\l2_arctic\TLV.zip `
  --manifest reports\m3_vietnamese\canonical_audio_manifest.csv `
  --output reports\recovery\<run-id>\annotation_audit_summary.corrected.json `
  --excluded-csv reports\recovery\<run-id>\excluded_manual_sample_records.csv `
  --rejected-events-csv reports\recovery\<run-id>\rejected_annotation_events.csv
```

Excluded utterance records carry a speaker-qualified sample ID and retain the original stem, archive hash, manual annotation member, and exclusion reasons. Rejected annotation-row events are a separate list; multiple rejected intervals can belong to one excluded utterance. M2 forced-alignment tiers are not read by this audit.
