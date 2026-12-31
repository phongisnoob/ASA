# Independent statistical audit: speaker false-alarm rule, RQ1-RQ3

Audited code/plan: commit a7d2c83 (the working tree gained uncommitted edits by others during the audit; the functions tested here are unchanged by them). All numbers are simulation or exact calculation under stated assumptions, not evidence about learners. Implementation was written before the repository code was read (`core.py`), then compared (`cross.py`).

Files: `core.py`, `check_core.py` (brute-force check, 0 mismatches), `gen.py` (scenarios, true values), `truth.py`/`tune2.py`/`truth.json`, `sim.py`/`sim_*.npy`, `ana.py`/`ana.log` (main table), `rq1.py`, `small.py`, `rq3.py`, `extra.py`, `cross.py`.

## 1. Estimands and what the rule gives
Speaker record Z_i = (all phones, scores, labels, record size). q_i = phi(Z_i), with m_i correct scored phones, q_i = (floor(m_i/20)+1)-th largest correct score. T = q_(k), k = ceil(.8(n+1)), T=+inf if k>n. Speaker j is *protected* iff empirical FPR_j(T) <= 5% iff q_j <= T (also with ties, because alarms are strict).

- **Marginal.** If Z_1..Z_n+1 are exchangeable, P(q_new <= T) >= k/(n+1) >= .8. Proof: q_new <= q_(k) of the others iff q_new <= the k-th smallest of all n+1; by symmetry at least k of the n+1 have this property. Equality k/(n+1) without ties; ties only raise it. n=250: 201/251=.8008. Averages over calibration sets AND the new speaker. Needs n>=4.
- **PAC / training-conditional.** For iid speakers with F_q continuous the realised share F_q(T) ~ Beta(k, n+1-k); with ties it is stochastically larger. Chance that the realised share is really >=.80: only .536 (n=125), .525 (n=250); 5th percentile .741 / .758. A 95% PAC statement needs a stricter rank, k=108 of 125 or 211 of 250; the maximum is required only at n=14. This step needs iid, not just exchangeability.
- **Empirical.** x of N under the threshold is a description. In leave-one-out it is exactly 200 of 250 without ties (>=200 with ties), by construction.
- **Individual conditional.** P(FPR_i<=5% | speaker i or i's covariates) is not controlled, nor is protection within a subgroup. Two equal groups whose q differ by .3/.6/1.0 SD give 84/76%, 88/72%, 93/67% protection at a marginal 80%. In particular **no 80% guarantee holds within the RQ2 evaluation subset** (>=3 wrong phones), because eligibility is a function of the labels.
- **Edge cases.** m<20: no alarm allowed, q=max. m=0: q=-inf, vacuously protected, loosens T; must be excluded by a rule fixed on record size. Unequal m is harmless if m is part of the exchangeable record; the budget then concerns empirical FPR on records of that size distribution, not latent FPR. Missing scores: valid if missingness is part of the record and the same function phi is applied; the guarantee covers scored phones only. n<4: T=+inf.
- **Exchangeability must be of the whole record including its size.** Exchangeable abilities with different record sizes are not enough: same people, target records of 30 correct phones gives 73% protected.

**RQ2 estimand.** theta_{n-1} = E[ Rec_new^c(T^c_{n-1}) - Rec_new^r(T^r_{n-1}) | W_new>=3 ], over calibration sets of n-1 speakers and an independent speaker, for the three given checkpoints. It is a property of (population, n, 5%, 80%, min 3 errors, record length), not of the scores alone. Leave-one-out is (up to O(1/n)) unbiased for it. In smooth cases dependence on n is negligible (theta at 24, 124, 249 and infinity agree within .1 point) and theta_{n-1} may be read as the fixed-threshold effect. **It is not negligible when the 80% quantile of q lies on an atom boundary** (tied scores): scenario "ties" gives theta_249=2.8 whereas the plug-in at infinity jumps between -4 and +9.7. Rec_i is an unweighted mean over speakers: a speaker with 3 errors counts as one with 160.

## 2. Exchangeability threats
| Threat | Same corpus | Broader L2 | Other corpus |
|---|---|---|---|
| Recording length | mild (part of record) if new records follow the same design; correct counts below ~100 matter | matters | matters below ~100 correct phones; 340 vs 1000-4300 changed protection <1 point here |
| Age (child/adult) | marginal claim holds for the same mix; per-group protection can fail | mix changes: marginal claim fails | fails |
| L1 | corpus is one L1: claim is about that L1 | not covered at all | fails |
| Prompts | shared prompts = common effect; claim is conditional on this prompt set | fails | fails |
| Annotators | shared panel: conditional on panel | label meaning may move | "correct" is redefined; not the same estimand |
| Prevalence | harmless as part of the record for raw; **moves the median**, so matters for centring | matters | matters |
Largest: device/score shift, L1 and label definition (a shift of only .2 residual SD lowers protection from 80% to 59%). A new same-corpus-like speaker: defensible. Broader L2: unsupported extrapolation. Different corpus: testable only as failure (section 8).

## 3. Where phone independence is needed
Not needed: marginal and PAC guarantee, LOO, speaker bootstrap/jackknife, beta-binomial test, Clopper-Pearson over speakers. Needed (or a cluster replacement): the plan's "4% latent exceeds 5% empirically 34% of the time", "19/59 correct phones" personal-threshold rule with 95% confidence (59 independent; 19 needs phone exchangeability), latent-FPR p-values with Benjamini-Hochberg, kappa sample size (uses assumed design effect 2). Speakers must be independent for PAC, bootstrap, and binomial intervals.

## 4. Bootstrap audit
- In a multinomial resample 1/e of speakers are absent and others occur 2+ times; leaving out only one copy would leave the evaluated speaker in his own calibration set. The code removes **all** copies and re-ranks among n-w_i. This is right, and matches explicit duplication and my version to 5e-17 in >115,000 weighted comparisons including heavy ties, binary scores, tiny counts, n=5-8.
- It matters little. n=250: SE 1.29/1.29/1.29 and coverage 95.1/95.2/95.2% with all / one / no copies removed. n=25: SE 4.35/4.44/4.56, coverage 97.6/98.3/98.6%. Do not present the fix as essential.
- Duplicates create ties in q and coarser rank selection: bootstrap mean minus estimate is at most .03 point in smooth scenarios (.10-.25 with tied scores, -.10 at n=25). SE overstated by 1-9%, more when the effect is small (equal_iid .81 vs .76).
- Not a problem of leakage but of **what fails**: naive speaker-level paired SE (threshold held fixed) rejects 10-12% under null; coverage 87-93%.

| Method | Estimand | Finding |
|---|---|---|
| LOO + recalibrated bootstrap SE | theta_249 | coverage 94.9-97.1% in smooth scenarios |
| Same, percentile | theta_249 | 94.8-98.3%; the only one near nominal under coarse ties (94.5%) |
| Grouped jackknife, 25x10, recalibrated | theta_249 | 94.7-98.3%; SE 8-40% too large, noisy |
| Half-sampling (n/2 without replacement; scale 1) | theta_249 | 95.0-97.3%; no duplicates; practically identical to bootstrap |
| Influence function, finite-difference slope | fixed-threshold limit | 94.7-96.2%, closest SE; fails under coarse ties (28.5%) |
| One split, t-test on held-out half | conditional on the two frozen thresholds | 94.2-95.6% **for that conditional value**, 80-88% for theta_124: rejects 12-20% if read as marginal; SE ~1.4x LOO |
| 100 repeated splits | theta_124 | SD 1.79 vs LOO 1.90, no gain worth it; no simple valid SE (within-split SE gives 98.7-99.2%) |

Primary: keep LOO + recalibrated bootstrap. Add half-sampling as a prespecified check, and a tie rule (below).

## 5. Simulation under ten scenarios
n=250, 360 scoreable phones, 3 seeds, 500 bootstrap draws. Errors per speaker median 4, mean 17, about 67% >=3 and 49% >=5 (requested 70%/47%). d'=1.8 (SD .5), speaker offset SD .5 unless stated. Truth from 4 x 100,000 speakers with exact integration over the order-statistic law. "Rej" = rejection of zero (type I in null rows, power elsewhere). MC SE: .35 point for type I with 4,000 replicates, about .5 for coverage with 2,000. Points = percentage points.

| Scenario | Reps | Truth | Bias | True SD | Mean SE | Coverage | Rej |
|---|---|---|---|---|---|---|---|
| 1a equal in distribution, independent noise | 4000 | 0.0 | -.00 | .76 | .81 | 96.7 | **3.4** |
| 1b centring acts, zero expected difference (scale-linked offset) | 4000 | 0.0 | +.05 | 1.27 | 1.29 | 95.8 | **4.3** |
| 1c centring acts, zero difference (offset-proficiency r=.71) | 4000 | 0.0 | -.01 | 1.60 | 1.64 | 95.3 | **4.9** |
| 2 no offsets | 2000 | -1.58 | +.01 | .66 | .72 | 97.1 | 61 |
| 2 pure offsets .5 | 2000 | +4.99 | +.07 | 1.59 | 1.67 | 95.6 | 86 |
| 3 offset tied to proficiency, r=.6 (null version is 1c) | 2000 | +.82 | -.04 | 1.59 | 1.65 | 95.8 | 7 |
| 4 heavy tails (t3) | 2000 | +5.01 | +.05 | 1.71 | 1.74 | 95.8 | 84 |
| 5 triple prevalence | 2000 | +3.95 | -.04 | 1.46 | 1.51 | 95.3 | 74 |
| 6 lengths 54-900 | 2000 | +4.54 | +.02 | 1.70 | 1.75 | 95.9 | 74 |
| 7 correct counts ~10-360 | 2000 | -1.65 | -.02 | 1.91 | 1.94 | 94.9 | 14 |
| 8 clustered utterances | 2000 | +5.24 | -.02 | 1.68 | 1.73 | 95.5 | 87 |
| 9 ties, grid .1 | 1000 | +5.21 | -.06 | 1.80 | 1.77 | 94.7 | 82 |
| 9 ties, grid .25 | 1000 | +3.59 | +.03 | 1.59 | 1.97 | 98.5 | 46 |
| 9 ties, grid .5 (quantile on an atom boundary) | 2000 | +2.8 | +.14 | 5.64 | 4.17 | **82.5** | 29 |
| 9 ties, grid 1 | 2000 | -3.46 | -.04 | 1.40 | 1.46 | 95.9 | 68 |
| 10 missing (3% correct, 20% wrong, by speaker) | 2000 | +5.09 | -.02 | 1.71 | 1.77 | 95.7 | 83 |

RQ1 (pooled minus speaker rule, one seed, 1000 reps, both cuts LOO): coverage 96.0% (truth 9.25, SD 1.30, SE 1.41) and 96.3% with variable lengths.

Reading: calibration of the primary test is sound. SE is NOT known to be 1.0-1.3: it grows with offset spread, 1.6-1.9 here. The repository power table is unadjusted (5%), one seed, 200 replicates; with Holm's first step 80% power needs 3.1 SE, i.e. 3.1-4.0 points at SE 1.0-1.3 and ~5 at SE 1.6, not 2.8-3.6. A power table by offset SD is a table of truth as much as of precision. Bias with missing data is zero only relative to the scored-phone estimand.

## 6. Three seeds
The interval is **conditional on the three checkpoints** (and on corpus, prompts, annotators). Averaging three runs estimates the mean effect of those runs; the shared-speaker resampling is right. It does not cover future training: if the true effect varies between runs with SD .5/1/2 points, the stated 95% interval covers the training-population mean 94/92/84% (SE 1.15). With 3 runs that variance has 2 df (t=4.30), so a useful interval is not available. Report: the averaged estimate with its interval labelled "these three checkpoints", all three seed estimates and range; no "robust to training randomness" claim.

## 7. Tests, margin, multiplicity
Per detector, two-sided 5% (single-detector figures):

| SE | True 0: "equivalent" 95% CI (90% CI) | True 0: undecided | True 3: "meaningful" | True 5: "meaningful" |
|---|---|---|---|---|
| 1.0 | 70% (82%) | 25% | 2% | 51% |
| 1.15 | 48% (66%) | 47% | 2% | 41% |
| 1.3 | 27% (49%) | 69% | 2% | 33% |
| 1.6 | 0% (18%) | 95% | 2% | 24% |

- "Meaningful" needs a true difference of 5.8-6.7 points for 80% power: the 3-point margin acts as roughly 6. Both detectors "equivalent" at true 0 (correlation .3): 50% at SE 1.0, **7%** at SE 1.3. Equivalence is impossible above SE 1.52 (95% CI) or 1.82 (90%). 80% power for equivalence needs SE <=.92 (95%) / 1.02 (90%). The most probable honest result is "undecided".
- Logic is valid: |theta|>3 and equivalence claims are each at one-sided 2.5% per detector (family <=5%); equivalence in both is intersection-union. Using the 90% interval is standard TOST but over two detectors separately needs correction, so the 95% choice is defensible; state it as such. Equivalent-and-significant can coexist only if SE<.76, so class order is immaterial.
- Holm over 2 is valid under dependence (any rejection 4.7% at the null). Unadjusted 95% intervals can exclude 0 while Holm p>.05: allowed, but say so. The margin has no stated justification from learner benefit; add one.
- **Agreement of classes is not evidence of agreement of detectors**: two detectors with the same true effect fall in different classes 25-42% of the time. The plan's detector-difference interval is right, but its 80% detectable gap is ~3-4.6 points. "Undecided" twice must not become a common conclusion of no effect.
- Dropped detector: keeping factor 2 is valid. But AUC<.65 is computed on the same endpoint data; report that detector's result as descriptive rather than suppress it.
- RQ1: intervals only, fine; cost is inevitable and mixes learner heterogeneity with finite-record noise, so do not read it as a learner effect without separating them.

Code points (minor): (a) `own_cuts`/`rates`/`Speakers` accept NaN silently and keep it in the denominators (cuts equal in only 40% of speakers with 10% missing; recall changed .0001 there), contrary to the plan's "drop unscored phones"; drop first or raise. (b) m=0 returns -inf silently. (c) The `se == 0` guard misses rounding noise: a constant nonzero difference returned p~1e-290; harmless for real data. (d) Doc: "the 90/95% columns must use the strictest cut" holds only at the minimum n.

## 8. RQ3
Conditional on U=F_q(T)~Beta(k,n+1-k), protected count of m target speakers is Binomial(m,U); so violations V ~ BetaBinomial(m, n+1-k, k) and p=P(V>=v). Matches simulation (max error .0021, 200,000 draws); code indexing correct. n=125, k=101. Actual size .032-.042.

| 125 calibration speakers | m=10 | m=20 | m=43 |
|---|---|---|---|
| Violations needed at 5% / 1.25% | 5 / 6 | 8 / 10 | 15 / 17 |
| No rejection when realised share is 70% (5% / 1.25%) | 85 / 95% | 77 / 95% | 71 / 88% |
| Same, share 60% | 63 / 83% | 42 / 76% | 20 / 42% |
| Rejection, same people but 30 correct phones | 10% | 15% | 18% |
| Rejection, shift .2 SD, 340 -> 4300 phones | 40 -> 42% | 61 -> 65% | 79 -> 82% |

- Ties: conservative (protected 97-99.7%, size ~0): a coarse score cannot fail the test.
- Noisy q_i does not hurt validity when record sizes are exchangeable. The plan's statement that longer recordings can mask a broken promise is not general: here longer made failure slightly easier to see. Keep the length-matching, drop the directional rule.
- Max p over three seeds is valid and conservative; the power table ignores it, so true power is lower.
- Rejection refutes exchangeability for that corpus pair; no cause. Non-significance says nothing: with 10 speakers, 40% of learners violating still passes 63-83% of the time.

**Positive evidence** is possible by an exact one-sided lower bound for the share at the *frozen* threshold, treating target speakers as a random sample of the target population. It needs no source-target exchangeability.

| Claim (95% one-sided) | Minimum n, zero violations | n for 80% power, true share .80 / .85 / .90 / .95 |
|---|---|---|
| share >=70% | 9 | 130 / 57 / 33 / 19 |
| share >=80% | 14 | impossible / 398 / 94 / 37 |
With four-test correction (1.25%): 196/82/43/24 and -/590/138/53. If the promise transfers perfectly, 10, 20, 43 speakers show >=70% with probability 12%, 23%, 39%. So none of the present targets can support a positive transfer claim at 80%, and only a lucky one at 70%. A stricter rank (108/125, mean share .857) would still need ~300 speakers for >=80%.

## Verdict
The primary RQ2 analysis is statistically defensible for one narrow estimand: average recall difference over speechocean762-like speakers with >=3 majority-label errors, at 249 calibration speakers, for three fixed checkpoints. Conditions: continuous scores (check share of speakers tied at T before the lock; if q has an atom near the 80% rank use the percentile interval and say the estimand is unstable), NaN rejected in code, SE described as unknown, corrected power, estimation-first reporting. RQ3 can detect gross failure only and cannot support "transfers".

## Limits of this audit
Synthetic Gaussian/t scores; offsets, d' and seed noise are my assumptions. Error-count distribution approximates, not reproduces, the real one. Prompt and annotator effects shared by all speakers were not simulated. Coverage at a non-null truth is reported as the dual of type I error at that value.
