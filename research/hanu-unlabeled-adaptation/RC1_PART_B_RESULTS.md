# RC-1 part B: results

Date: 2027-01-02. Evidence status: **LOCALLY_MEASURED** for the numbers, **INFERENCE** where marked. Exploratory: the test sets had been used before.
Plan and rule: [RUN_CARD_RC1.md](RUN_CARD_RC1.md), sections 3, 5 and 9. Numbers: [rc1_part_b_results.json](rc1_part_b_results.json). Script: `analysis/rc1_part_b.py`.

## 1. Conclusion

**The written rule gives CLOSE: drop the pseudo-label route.**

- The teacher does hear something real in HANU. Its true scores work better than the same scores shuffled.
- Adding HANU still makes the error head slightly **worse** than training on labelled data alone.

## 2. Decision contrasts

Within-phone ROC-AUC, 20 seeds.

| Contrast | Set | Mean | Seed interval | Speaker interval | Seeds above zero |
|---|---|---:|---|---|---:|
| HS − HS-shuffle | eval_600 | +.0054 | [.0050, .0058] | [.0037, .0066] | 20/20 |
| | GMU | +.0055 | [.0047, .0063] | [.0042, .0069] | 20/20 |
| **HS − HL** | eval_600 | **−.0052** | [−.0056, −.0048] | [−.0062, −.0038] | **0/20** |
| | GMU | **−.0058** | [−.0068, −.0048] | [−.0073, −.0044] | **0/20** |

Rule 1 says: CLOSE if either contrast has a seed interval entirely below 0.005. HS − HL is below zero altogether. This is not a near miss.

## 3. All arms

| Arm | HANU target | eval_600 within-phone | eval_600 AUC | eval_600 recall at 5% FRR | GMU within-phone | GMU AUC | GMU recall at 5% FRR |
|---|---|---:|---:|---:|---:|---:|---:|
| H0 | none, stage 1 only | .8020 | .8172 | .311 | .7119 | .8065 | .279 |
| **HL** | **none** | **.8161** | **.8303** | **.334** | **.7242** | **.8146** | **.284** |
| HT | phone error rate, no teacher | .8039 | .8237 | .305 | .7097 | .8107 | .270 |
| HS-own | teacher, shuffled within speaker and phone | .8038 | .8260 | .311 | .7116 | .8095 | .268 |
| HS-shuffle | teacher, shuffled within word position | .8055 | .8275 | .316 | .7129 | .8106 | .269 |
| HS | teacher, as is | .8109 | .8292 | .324 | .7184 | .8119 | .275 |

FRR = false-rejection rate.

- Labelled-only HL is best on both Vietnamese sets and on every measure in the table.
- On L2-ARCTIC and EpaDB, HS and HL are level in pooled AUC (+.0006 and −.0001), and HS is lower within phone (−.0028 and −.0014).
- False rejection on GMU is unchanged by HANU: mean 7.5%, and about 2.5% to 19% by speaker, for both HL and HS.

## 4. Reading

- **The order HT < HS-shuffle < HS < HL holds on both Vietnamese sets (within-phone).** The more a target carries only an average for the phone or word, the more it hurts. Such targets teach the head to lean on the text instead of the sound. INFERENCE
- The teacher's own signal wins back part of that loss, not all of it.
- HS beats HS-own as well, so the signal is more than each speaker's general level.
- My earlier view that the labels are "mostly predictable from the text" holds, but the remainder is real information. It is just not enough to help.

## 5. What this does and does not show

| Shown | Not shown |
|---|---|
| Teacher scores on HANU do not help a head on this frozen encoder, with this weight (0.25) and teacher | That every use of HANU is useless |
| The harm is consistent over 20 seeds and two Vietnamese sets | Why December's **full** fine-tuning gained +.003 to +.004 (C − L). That used filtered hard labels and trained the encoder; it was not repeated here |
| | Any effect on HANU learners themselves: they have no human labels |

Trying other weights, filters or teachers on these same test sets would be searching for a good result. The rule was written to prevent that.

## 6. Checks

- The user confirmed that training with HANU is permitted. The agreement itself was not seen.
- Only HANU-Train was unpacked (110 speakers, 18,707 segments). HANU-Cal and HANU-Test were not extracted.
- Each run heard 6.0 h of HANU over 5 epochs, from all 110 speakers, with the same phones and order in every HANU arm.
- All 308,619 phones matched a teacher score one to one. No HANU speaker ID or audio file is in validation or test.
- Features match part A's exactly on a check sample.
- HL repeats part A's HL with new random streams: .8303 against .8306 on eval_600.
- 100 stage 2 runs finished with finite losses. No stop condition was met. Test sets were scored once.
- The seed SD of the two decision contrasts on eval_600 was .0008-.0009, far below the .005 feared after part A, because paired arms share their starting head and batches. The interval therefore describes variation in this paired design, with one encoder.
- Time: 15 minutes for features, about 4 minutes for stage 2, about 1 minute for scoring.
- No upload, no listening, no cloud. The unpacked HANU audio copy was deleted afterwards; the original pack was not touched. Heads and pooled HANU features stay in the ignored folder `outputs/rc1b/`; the features are derived from participant audio and must not be shared.
