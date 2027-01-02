# HANU local data audit

Date: 2027-01-01. Evidence status: **LOCALLY_MEASURED** unless a line says otherwise. Aggregates only. No recording was listened to. Nothing in the dataset was changed or copied.
Source of numbers: [dataset_profile.json](dataset_profile.json), produced by [analysis/profile_dataset.py](analysis/profile_dataset.py).

## 1. What the data is

158 Vietnamese university students read the same 12 English texts aloud in a browser, over four weeks. Each row of the metadata is one recording.

| Field | Meaning (from the dataset README) | Consequence |
|---|---|---|
| `transcript` | The text the speaker was **asked** to read | It is a prompt, not a transcript of what was said and not a phone label |
| `speaker_id` | Pseudonymous speaker | One real person with two IDs cannot be excluded |
| `task_id` | One of 12 texts | One recording per speaker and text, so no repeat takes |
| `proficiency_band` | Always `A2`, assumed for everyone | Not a measurement; do not use as a covariate |
| `submitted_at` | Time to the microsecond, unique per row | A quasi-identifier; never publish |

## 2. Inventory

| Item | Value |
|---|---|
| Recordings / speakers / hours | 1,344 / 158 / 21.42 |
| Missing or unreadable files, duplicate IDs, duplicate speaker-text pairs | 0 |
| Source files matching their recorded SHA-256 | 1,344 of 1,344 |
| Exact duplicate audio | 10 files in 2 groups; each group is one speaker submitting one file for several texts |
| Re-encoded or cropped duplicates | 0 found by matching loudness envelopes (a coarse test; it would miss heavily edited copies) |
| Duration per recording | median 55.6 s; min 3.1; p90 74.7; max 117.2 |
| Model input format | all 16 kHz, mono, 16-bit |
| Original codec | 1,172 Opus; 172 AAC, of which 12 were captured at 16 kHz and 6 at 44.1 kHz |
| Recordings per speaker | median 12; 86 speakers have all 12; 49 speakers have 5 or fewer |
| Minutes per speaker | median 9.1, max 16.7. Equivalent to 121 equally contributing speakers |
| Recordings per text | 156 for the first text, falling to 88 for the last |

## 3. Discrepancies resolved

| Figure | What it counts |
|---|---|
| 1,344 recordings, 21.42 h | Everything in the folder |
| 1,313 recordings, 21.06 h | Left after removing 4 quality-flagged, 10 duplicated-audio and 17 recordings without automatic alignment. The first two counts were measured here; 17 is the remainder and agrees with the earlier inventory |
| 892 / 200 / 221 recordings | Train / calibration / test, counted in the experiment's own file: 110 / 24 / 24 speakers |
| 14.16 h and 13.75 h | Training speakers, whole recordings and cut segments. Calibration is 3.25 h and 3.15 h, test 3.64 h and 3.51 h |
| At most about 6 h | HANU audio actually heard by one training run in December ([forensic audit](PRIOR_EXPERIMENT_FORENSIC_AUDIT.md)) |

There is no conflict: the two inventories used different filters.

## 4. Recording quality

- Level: 95th-percentile frame level has median −16.7 dBFS. 509 recordings touch full scale at least once, but only one exceeds 0.1% of samples, so clipping is minor.
- Loud-to-quiet range (95th minus 10th percentile): median 44.8 dB; 12 recordings below 20 dB. This is a rough noise indicator, not a signal-to-noise ratio, because browser noise suppression can output digital silence (76 recordings are more than 20% exact zeros).
- **Channel and speaker are almost the same variable.** Speaker identity explains about 93% of the variance in level and 90% of the variance in loud-to-quiet range (intraclass correlation). No speaker used both formats: 139 used Opus and 19 used AAC. Any method that "removes channel" will also remove speaker, and the reverse.

## 5. Prompts and generalisation

- 12 texts, 133 lines, **129 distinct**, 567 word types. The figure of 129 is confirmed.
- All 39 phones occur, but the rarest (ZH) is 0.1% of the canonical phones. 3,663 triphone types occur, equivalent to about 1,290 equally frequent ones. These are phones in the **prompt**, not phones that were spoken.
- All 129 sentences are read in all three December splits.

| Corpus | Distinct texts | HANU sentences also present (exact; the same count at 80% word overlap) |
|---|---:|---:|
| Labelled training set | 324 | 20 |
| eval_600 | 153 | 20 |
| L2-ARCTIC 6-speaker test | 304 | 20 |
| GMU | 4 | 0 |
| EpaDB test | 61 | 0 |

The 20 shared sentences are CMU ARCTIC prompts in two of the 12 texts.

| Question | Can HANU answer it? |
|---|---|
| **Track A:** new speaker, known sentences | Yes. 158 speakers share the texts |
| **Track B:** new speaker and new sentences | Only weakly. Holding out one week leaves 3 unseen texts, about 45 test recordings, and roughly half of the held-out word types unseen. Three texts are too few to generalise over texts, and 4 repeated lines must be removed. A real Track B needs new prompts |

## 6. What this means for training

1. 21 hours overstates the variety: it is 129 sentences repeated by up to 156 people.
2. Speaker-balanced sampling is easy and worthwhile. Text-balanced sampling should correct the decline from 156 to 88 recordings.
3. Exclude the 4 flagged and 10 duplicated recordings.
4. The data describes speaker variety well and sentence variety poorly. That suits threshold checks and a fixed-prompt classroom product better than representation learning.

## 7. Limits

No human phone labels exist. Real error rates are unknown. Same-person checks across IDs were not done. Noise, second voices and misreadings were not assessed, as that needs listening.
