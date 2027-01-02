# RC-1 part A: results

Date: 2027-01-02. Evidence status: **LOCALLY_MEASURED** for the numbers, **INFERENCE** where marked. Exploratory: all four test sets had been used before.
Plan: [RUN_CARD_RC1.md](RUN_CARD_RC1.md). Numbers: [rc1_part_a_results.json](rc1_part_a_results.json). Script: `analysis/rc1_part_a.py`.

## 1. Conclusion

- **Extra training on labelled data alone gives the gain that December's head-only HANU arm showed.** HANU is not needed to explain that arm.
- Averaging three heads helps on every set. Removing the speaker mean helps on some measures only. Choosing the layer on validation data failed.
- The NO-GO stands. Part A cannot say whether teacher labels carry anything more; that was tested in [part B](RC1_PART_B_RESULTS.md) later the same day.

## 2. Main result

ROC-AUC gain from the second training stage.

| Set | HL − H0: labelled data only, 10 seeds | Seed interval | December D − A: with HANU labels, 3 seeds |
|---|---:|---|---:|
| eval_600 (4 Vietnamese speakers) | +.0122 | [.0073, .0171] | +.0103 |
| GMU (11 Vietnamese speakers) | +.0077 | [.0024, .0130] | +.0079 |
| L2-ARCTIC (6 speakers) | +.0103 | [.0065, .0141] | +.0097 |
| EpaDB (10 speakers) | +.0099 | [.0071, .0127] | +.0114 |

Speaker intervals also exclude zero on all four sets.

- This is the control December lacked. The same schedule **without HANU** gives a gain of the same size.
- The two columns use different encoders, so this is a strong hint, not a paired test. INFERENCE
- "Extra training" includes a lower learning rate and larger batches. Stage 1 is noisy, and stage 2 settles it: on eval_600 the spread between seeds halves, from .0069 to .0035.
- It says nothing direct about the full fine-tuning gain, C − L (+.0042 and +.0034). That one still has no identified cause.

## 3. All arms

Mean of 10 seeds.

| Set | Metric | H0 | HL | HL-layer | HL-centre | HL-ensemble |
|---|---|---:|---:|---:|---:|---:|
| eval_600 | ROC-AUC | .8184 | .8306 | .8232 | **.8457** | .8354 |
| | within-phone AUC | .7989 | .8172 | .8022 | .8204 | **.8245** |
| | recall at 5% false rejection | .312 | .339 | .322 | **.350** | .349 |
| GMU | ROC-AUC | .8074 | .8151 | .8073 | .8152 | **.8198** |
| | within-phone AUC | .7109 | .7255 | .7133 | .7272 | **.7336** |
| | recall at 5% false rejection | .278 | .282 | .284 | **.302** | .287 |
| L2-ARCTIC | ROC-AUC | .8124 | .8228 | .8186 | **.8304** | .8272 |
| EpaDB | ROC-AUC | .9024 | .9122 | .9132 | .9145 | **.9157** |

| Arm against HL | Reading |
|---|---|
| **Ensemble of 3 heads** | AUC +.003 to +.005 on all four sets, +.0048 on eval_600 and +.0047 on GMU. About the size of December's C − L. Cheap here: one encoder pass, three small heads |
| **Speaker mean removed** | AUC +.0151 on eval_600 and +.0076 on L2-ARCTIC, but **+.0001 on GMU**. Within-phone AUC is not clearly better on either Vietnamese set. Brier score is worse on all four sets, so thresholds and calibration would need refitting |
| **Layer chosen on validation** | Layer 15 was chosen over 18 by .7980 against .7972, which is noise. It is **worse** on both Vietnamese sets (AUC −.0074 and −.0078). Keep layer 18 |

With the cut-off set on eval_600, false rejection on GMU still varies widely by speaker: HL 2.7-19.5% (mean 7.7%), HL-centre 2.3-10.3% (mean 6.2%). The narrower range with centring is worth testing on new speakers. It is not evidence yet.

The heads are weaker than December's (eval_600 .831 against .847 for L), as expected: this encoder was not fine-tuned on learner speech.

## 4. What this means for part B

The run card assumed a paired seed SD of .003. In part A it was about **.005** on eval_600 within-phone AUC (HL-centre − HL). Simulated again:

| Seeds | No true effect: CLOSE | True +.004: PASS at most | True +.004: INCONCLUSIVE |
|---|---:|---:|---:|
| 10 | 96% | 37% | 48% |
| 20 | 100% | 71% | 4% |

Recommendation: **use 20 seeds if part B is run**. The extra cost is small. Part B arms share initialisation and labelled batches, so their SD may turn out lower. This change must be made before part B starts.

## 5. Checks

- Pack SHA-256 matches the December record. Only the six labelled sets were written to disk. **No HANU audio was extracted or fed to a model.** The archive also holds HANU files; they were skipped while unpacking.
- No training speaker or audio file is in validation or test.
- The metric code reproduces a stored December result (eval_600, arm C, seed 42: AUC .8503, within-phone .8322). Phone and error counts match December on all four sets.
- All 50 training runs finished with finite losses. Each took 10,376 + about 362 steps, none skipped.
- No stop condition was met. Test sets were scored once, after the layer choice.
- Time: 4 minutes for features, about 9 minutes for training (5 processes at once), under 1 minute for scoring. Peak memory 1.7 GB for features.
- Heads and features are in the ignored folder `outputs/rc1/` (2.1 GB) and are not in Git.

## 6. Limits

- One encoder; 4 and 11 Vietnamese speakers; sets used before.
- Four contrasts on several metrics, with no multiplicity correction.
- The script is identified by its SHA-256 in the results file, not by a commit.
