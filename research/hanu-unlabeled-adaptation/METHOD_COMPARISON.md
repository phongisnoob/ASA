# Method comparison

Date: 2027-01-01. Evidence status: **INFERENCE** from [literature](LITERATURE_REVIEW.md), [data audit](HANU_LOCAL_DATA_AUDIT.md) and [experiment audit](PRIOR_EXPERIMENT_FORENSIC_AUDIT.md). Ratings are judgements. There is no combined score, on purpose.

## 1. Methods that could use unlabelled HANU

| Method | Objective; how it uses HANU | Speech evidence | MDD evidence | Fit to 129 sentences, 158 speakers | Likely effect on error detection / PER | Main risk | Cost | Verdict |
|---|---|---|---|---|---|---|---|---|
| No adaptation (L or the current model) | None | – | – | – | Reference | None | None | **Default** |
| Frozen layer choice | None; picks a layer on labelled learners | Moderate | Weak | Good | Small / small | Over-tuning on dev | Minutes, 4 GB GPU | Pursue, **without HANU** |
| Speaker or utterance centring | Subtract a mean; HANU not required | Moderate | None | Good | Unknown, small | Removes a speaker's systematic error | Minutes | Pursue as ablation |
| Hard pseudo-labels, as in December | BCE to confident teacher labels | Strong | Weak, mixed recall | **Poor**: labels restate the text | +.003 to +.004, unexplained / none | Confirmation bias | 19 min per seed (T4) | **Reject as a repeat** |
| Soft targets on the error head | BCE to teacher probability, every phone | Moderate | None | Better: keeps ambiguous phones | Unknown / none | Copies teacher misses | Head only | Defer; one arm in RC-1 |
| Mean Teacher / momentum labels | CTC or consistency to an averaged model | Strong | Weak, mixed recall | Weak | Small / better | Recall falls unseen | Full encoder, about 6 GB or more | Defer |
| Consistency without labels (FixMatch, R-Drop) | Agreement between augmented or dropout views | Moderate | Weak | Risky: masking can erase a final consonant, which **is** the label | Unknown | Teaches invariance to errors | Full encoder or head | Defer; mild channel noise only |
| Continued SSL, adapters or LoRA, source audio mixed in | The encoder's own masked-prediction loss | Conflicting | **None** | Weak: few contexts, so the usual phone is easy to guess | Unknown / unknown | Rare deviations smoothed away | Large effective batch; not feasible on 4 GB | Defer |
| Continued SSL, HANU only, full encoder | Same | Conflicting | None | Poor | Unknown | Forgetting, memorised prompts | As above | Reject for now |
| DANN, CORAL, MMD | Make source and target features alike | Modest | None found for MDD; child speech recognition only | Poor: speaker and channel cannot be separated, and texts differ by design | May hide errors | Aligns accent away | Moderate | Reject for now |
| Entropy test-time adaptation | Make each output more confident | Good for WER | None | – | Likely harmful | Unstable thresholds | Slower scoring | Reject for scoring |
| Unlabelled contrastive, same-prompt phones as positives | Pull the same prompted phone together | – | None | Poor | Harmful by design | Treats errors as correct | Moderate | Reject |
| Sampling and weighting | Speaker- and text-balanced draws | Weak | None | Good hygiene | Small | None | None | Use inside any run |

Every method that changes features or scores needs the head and thresholds refitted, and needs human labels to **judge** it.

## 2. Options that do not use unlabelled HANU

| Option | Why it ranks higher |
|---|---|
| Human-labelled Vietnamese test and threshold speakers | The missing piece for every row above |
| Labelled-only controls (head-only, more epochs) | The unlabelled gain cannot be read without them |
| Averaging several labelled-only models | Already matches C's AUC gain on both Vietnamese sets, with no HANU; costs more inference |
| Alignment-free scoring | Direct MDD evidence, no new data; check recall at a fixed false-rejection rate |
| Supervised contrastive or margin loss on labelled corpora | Uses real errors; modest published gain |

## 3. Ranking

1. Human-labelled Vietnamese evaluation data.
2. Labelled-only and placebo controls ([RUN_CARD_RC1.md](RUN_CARD_RC1.md)).
3. Frozen layer choice and centring.
4. Soft targets on the error head, only if RC-1 shows that pseudo-labels carry audio information.
5. Adapter-based continued pretraining on mixed audio.

Among methods that do use unlabelled HANU, **soft targets on a frozen encoder rank first**. They are cheap, run locally, and avoid the selection that made the December labels restate the text. Word position still explains about 44% of the variance of the DirectMD score. No published MDD study was found that tests them.

**Update, 2027-01-02:** [RC-1 part B](RC1_PART_B_RESULTS.md) tested them. They made the head worse than labelled data alone. Items 4 and 2 above are finished; soft targets are now **rejected** for this setup.

## 4. Disagreements between reviewers, and how they were settled

| Question | Views | Resolution |
|---|---|---|
| Can the current test sets resolve +0.004? | Literature agents: no. Speaker bootstrap: interval excludes zero | Both are right about different things. With the trained models fixed, the paired difference is measurable on these speakers. Across training runs it is not established with 3 seeds, except for within-phone AUC on GMU. Attribution is a separate problem that more seeds do not fix |
| Is continued pretraining harmful? | Earlier notes: yes. New search: San 2024 shows a clear gain at 10 h | Evidence conflicts, perhaps because of batch size. Deferred on risk and missing MDD evidence, not rejected as proven bad |
| Does a strong text prior make C's gain false? | Lead: the labels restate the text. Counter-evidence: within-phone AUC rose too | The gain is real in the stored scores and probably not chance. Its cause is unknown. RC-1 narrows it down, but cannot rule out plain distillation |
