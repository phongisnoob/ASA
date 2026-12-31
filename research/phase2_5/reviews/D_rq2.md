# RQ2 audit: centred vs raw score

Verdict: DEMOTE RQ2 to one secondary, estimation-only comparison. Make RQ1 the lead result, reframed (section 5).
Everything on speechocean762 is label counts or SIMULATION; no speechocean762 score was read. Shapes come from raw -log_margin on
16 already inspected speakers (6 L2-ARCTIC, 10 EpaDB test; D1 7c19bf8, D2 Zero-VN 6-spk). Children, new devices: unknown.
Unit "SD" = SD of correct-phone residual. Files: labels.py, shape.py, sim.py (500 reps, 17 scenarios), extra.py, cal.py, rq1.py, tab.py.

## 1. What centring does
- Exactly removes an additive speaker offset. Does nothing for scale or upper-tail differences.
- On the 16 speakers the offset is small: median of correct phones SD .41 (D1), .19 (D2), i.e. about .11-.12 residual SD including
  sampling noise. The protocol simulation assumes .2-.3. Own 5% cut SD: .83 -> .70 (D1), .54 -> .38 (D2) after centring.
- The median of all phones tracks error prevalence: Spearman .81 (D1), .78 (D2), vs .24 for the median of correct phones. n=16.
- Median shift from errors alone (AUC .79): .10 SD at 10% errors, .21 at 20%, .52-.54 at 45%. Recall at a fixed cut 25 -> 22.5-22.9 -> 20.5 -> 14.6.
  Lower quartile: 25 -> 17.8-19.1 at 45%. Mean/SD z-norm: 25 -> 7.
- Simulated change by learner (offset SD .1 / .2 / .3), points: 3-4 errors +1.5 / +2.3 / +3.5; 5-13 errors +.7 / +1.2 / +1.9; 14+ errors -3.4 / -3.4 / -3.3.
  FRR 14+ errors 4.0 -> 3.3, <3 errors 3.6 -> 4.1. So a transfer of detections from weak to strong learners.
- Spearman(alarm rate, error prevalence) .50 -> .39 (z-norm .22): proficiency information is reduced, not erased.
- Reference from first ~17 phones (1 utterance): -2.8 macro vs raw; ~70 phones (4 utt.): -1.1; whole recording: -.4 (offset .1). Not an online method as defined.
- Alternatives (macro / micro vs raw, offset .1): lower quartile -.6/-3.0; z -.1/-7.5; median+IQR -1.5/-9.7. z wins macro (+3.3) when scales differ (SD .2).
  Lower quartile is the better-motivated reference under high prevalence, but no variant dominates. Choosing by result = forking path;
  now it is still legal only if fixed before scores are seen, with the reason written down. L01 (2008) already did speaker normalisation.
- Real scores, 16 inspected speakers, in-sample 80% cut, centred-raw: L2-ARCTIC +.2 / +.0; EpaDB test +3.0 / +2.8 points, seeds +.6 to +5.3; correlation of gain with prevalence -.87 / -.85 (EpaDB).
  Pilot in repo (-3.2 to +.9) used logits of other models (HANU fine-tuning configurations A-L), not the planned score. The sign is therefore open.

## 2. Fairness
Speakers, audio, checkpoints, alignment, labels, protection, denominator, calibration speakers are the same. Not the same: centring also uses the test learner's
whole recording; raw does not. State it as "+ unlabelled full recording", not as an equal-information contest. Equal protection still leaves different FRR by subgroup.

| # | Method | Test-learner data | External labels | Mode | No enrolment | Keep? |
|---|---|---|---|---|---|---|
| 1 | Pooled cut | none | yes | online | yes | keep (RQ1) |
| 3 | Speaker rule | none | yes | online | yes | keep (RQ1, RQ3) |
| 6 | Median | unlabelled, whole recording | yes | offline | no | keep, secondary |
| 2 | Per phone | none | yes + table | online | yes | one baseline line at most |
| 8 | Text only | none | yes + table | online | yes | keep as sanity baseline (RQ3 text overlap) |
| L01 | Speaker factor | unlabelled | yes | offline | no | keep only with RQ2; exact formula must be written |
| 4 | Max cut (PAC) | none | yes | online | yes | delete as method; give as a protection level on the RQ1 curve |
| 5 | Group | group label | yes | online | needs group | delete; report subgroups descriptively |
| 7 | Abstain on second score | none | yes + table | online | yes | delete, answers no RQ |
| - | Audio + text | none | yes + table + weight | online | yes | delete, answers no RQ (weight .6 is a free choice) |
| - | 4 labelled utterances | labelled | yes | offline | no | delete |

## 3. The 3-point margin
- 175 speakers hold 4,462 of 4,543 errors, median 8 (the median 4 is over all 250). 3 points = 134 errors if uniform; .24 errors for the median counted learner,
  .12 for the median of all 250, over 20 utterances. One caught error in a 3-error learner moves the endpoint .19 points.
- Expected recall about 25% (range 19-30 for AUC .74-.83) vs 30% pooled (24-36). FDR about 73% raw, 75% pooled, 77% centred: 1,150 true vs 3,180 false alarms.
- No basis for 3 points found (one web search plus the repo matrix; not exhaustive). Nearest: Silpachai et al. 2024 (LLT 28(1), n=30):
  feedback 100% and 66% accurate not different, both better than 33%. That concerns feedback accuracy, not recall. Call 3 points an exploratory prespecified margin.

## 4. Power (Monte Carlo SD of the estimate, three seeds averaged; Holm = alpha .025)
| Offset SD | Endpoint | mean | SE | MDE80 (Holm) | P(equivalent at true 0), one detector |
|---|---|---|---|---|---|
| .1 | >=3 errors | -.4 | .49 | 1.4 (1.5) | 100% |
| .1 | >=5 | -1.3 | .51 | 1.4 (1.6) | 100% |
| .1 | >=1 (228 speakers) | +.2 | .53 | 1.5 (1.6) | 100% |
| .1 | micro (error-weighted) | -4.3 | .79 | 2.2 (2.4) | 93% |
| .2 | >=3 | +.1 | .64 | 1.8 (2.0) | 99% |
| .3 | >=3 / >=5 / >=1 / micro | +.8/-.6/+1.7/-4.3 | .80/.84/.87/1.15 | 2.2/2.4/2.4/3.2 (2.5/2.6/2.7/3.5) | 93/89/86/48% |
| .45 | >=3 / micro | +1.8/-4.0 | .91/1.49 | 2.6/4.2 (2.8/4.6) | 82/3% |
- One seed instead of three: SE .72 vs .49. AUC .74/.83: SE .43/.56. Averaging over protection 50-95% (alternative endpoint): SE .32, mean -.5.
- SAP bootstrap agrees: SE .53 vs MC .47 (offset .1), .78 vs .83 (offset .3).
- 3 points stays detectable while SE < 1.07 (.97 with Holm). Repo's 1.0-1.3 comes from larger offsets, no seed averaging and AUC about .87.
- ANSWER: yes, powered to DETECT 3 points, for macro recall. No for the SAP class "substantial" (CI wholly beyond 3): 80% needs a true effect of 4.4-5.6.
  No for the likely effect: power 5-16% at the simulated means (offset .1-.3).
- Estimand: >=3 drops 75 learners (30%, 32% of correct phones), who gain most from centring. ge1/ge3/ge5/micro give +.2/-.4/-1.3/-4.3 on the SAME data.
  The conclusion is set by the weighting. 56 learners with 14+ errors hold 82% of errors but 32% of the weight. "Equivalent" would hide about -3.4 for them.

## 5. RQ1 as primary
- Speaker rule minus pooled: -5.0 to -5.2 (base), -4.4 to -6.9 over scenarios; SE .5-.75, 95% CI about +-1.0-1.5. Sign predetermined (stricter cut on the same curve): estimate, do not test.
- Problem: with IDENTICAL learners the cost is already -3.8 (SE .4), protected 52% pooled -> 81%. With 10x phones it is -1.2. Base with 4x phones -4.0.
  About three quarters of the simulated cost is finite-recording noise in empirical FRR, not learner differences.
- Therefore interesting only with: cost curve over protection; decomposition against an identical-learner null (permute phones between learners, by utterance);
  dependence on recording length; micro and macro; who pays; FDR.
- Best single primary: RQ1 cost, macro recall over learners with >=1 error (228), CI from the recalibrated bootstrap, with the null-decomposition as the key companion.

## 6. Limits
Speaker effects Gaussian; utterance SD .2, offset-error correlation .3 (tested 0 and .6: macro moves by up to about 1.8 points) assumed; errors placed at random; residual pools from adults of other L1s and other labels.
