# Final decision

Date: 2027-01-01. Evidence status: **INFERENCE** from verified evidence in this folder. A technical recommendation by an AI system, not a human review.

## Decision: NO-GO

**Do not run further adaptation on unlabelled HANU now.** Put the effort into human-labelled Vietnamese evaluation data, and run the cheap controls that the December experiment lacked.

NO-GO means "not justified by current evidence". It does not mean "shown not to work". [RC-1](RUN_CARD_RC1.md), a small local diagnostic, was run on 2027-01-02 and **closed the pseudo-label route** ([results](RC1_PART_B_RESULTS.md)).

## Reasons, strongest first

1. **A benefit could not be recognised.** HANU has no human labels. The Vietnamese test sets have 4 and 11 speakers and have already been used to make choices.
2. **The December labels are mostly predictable from the text.** Text alone predicts them with AUC 0.977, and about 95% would survive shuffling between speakers. The "error" labels hold a little more: about 14-15% of them change.
3. **The observed gain is small and has no identified cause.** C − L is +0.004 and +0.003 in pooled AUC, with seed-level intervals that include zero, and PER on eval_600 is 0.11 points worse. **Averaging three labelled-only models gives the same gain without HANU.** Extra audio, extra loss weight and regularisation were not controlled.
4. **The literature gives no strong reason to expect more.** In the closest studies PER improves while recall is mixed.
5. **The data is narrow.** 21 hours, but 129 sentences, with speaker and channel inseparable.
6. **Permission for model training and cloud use is unconfirmed.** No suitable cloud route is open, and 4 GB of local GPU memory rules out most encoder-level methods.

## What would change it

All of these, each measurable:

| # | Condition |
|---|---|
| 1 | Written confirmation that the data may be used to train models, and where |
| 2 | At least 30 human-labelled Vietnamese **test** speakers plus separate threshold speakers, partly double-annotated, with sentences absent from training |
| 3 | A method other than teacher pseudo-labels, with its own run card and controls. The original condition, RC-1 ending in PASS, **was not met**: HS − HL was −.0052 on eval_600 and −.0058 on GMU |
| 4 | On the new labelled set, recall at a 5% false-rejection rate does not fall |

RC-1 ended in CLOSE, so the pseudo-label route is dropped. Continued pretraining would then need its own case.

## Strongest argument against this decision

C beat L in all 3 seeds on both Vietnamese sets and for all 4 and 9 of 11 speakers, and on GMU the within-phone gain (+0.0052) excludes zero over both seeds and speakers. It also holds on eval_600 sentences that are absent from HANU-Train, so memorised prompts do not explain it. A small real effect is likely. But +0.004 would not change what a learner sees, while the false-rejection rate varies from 2.8% to 21.5% between people, partly through sampling noise. That variation is the larger problem, and labels are what address it.

## Next step

1. A person asks the data provider the questions in [GOVERNANCE_AND_DATA_ACCESS.md](GOVERNANCE_AND_DATA_ACCESS.md).
2. RC-1 part A is done ([results](RC1_PART_A_RESULTS.md)). It supports this decision: the gain of December's head-only HANU arm also appears with labelled data alone.
3. RC-1 part B is done ([results](RC1_PART_B_RESULTS.md)): CLOSE. What remains is human labels.
