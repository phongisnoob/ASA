# Unlabelled HANU speech: audit, research and decision

Date: 2027-01-01. Evidence status: **REPRODUCED_FROM_REPO_ARTIFACTS** and **LOCALLY_MEASURED** for numbers about the experiment and data; **LITERATURE_SUPPORTED** for papers; **INFERENCE** for the decision. Written by an AI system and not reviewed by a person. Aggregates only.

An earlier desk study is in `../hanu_unlabeled_adaptation/` (underscores). This folder replaces its conclusions where they differ.

## A. Executive decision

**NO-GO** for further adaptation on unlabelled HANU now. Collect human-labelled Vietnamese evaluation data first. The one cheap experiment proposed, [RC-1](RUN_CARD_RC1.md), was run on 2027-01-02 and ended in **CLOSE**: adding HANU with teacher scores made the error head slightly worse than labelled data alone ([results](RC1_PART_B_RESULTS.md)). Details: [FINAL_DECISION.md](FINAL_DECISION.md).

## B. Repository state

- Branch `fix/m2-m3-m4-contract-integrity`, HEAD `d19b8d35baeb4e15ef6c834b3124543d5b50f2fe` at start and end.
- 48 refs inspected (25 local, 22 remote, `origin/HEAD`).
- `7c19bf8` → 40 commits → `c55e62e` → 92 commits → HEAD. The experiment commit `d5c3f02` sits one commit off `c55e62e` and is **not** in HEAD.
- New work should start from HEAD, not from the experiment branch.
- Details: [REPOSITORY_BRANCH_AUDIT.md](REPOSITORY_BRANCH_AUDIT.md).

## C. Dataset profile

- 1,344 recordings, 158 speakers, 21.42 h. Usable: 1,313 recordings, 21.06 h.
- Split by speaker: 110 / 24 / 24.
- Only 129 distinct lines and 567 word types. No human pronunciation labels.
- Details: [HANU_LOCAL_DATA_AUDIT.md](HANU_LOCAL_DATA_AUDIT.md).

## D. Prior experiment

- All 60 stored ROC-AUC values were reproduced from the stored scores.
- With HANU minus without (C − L): +0.0042 on eval_600, +0.0034 on GMU. Speaker intervals exclude zero; seed-level intervals do not. Within-phone AUC on GMU (+0.0052) excludes zero on both. PER on eval_600 is 0.11 points worse.
- Averaging three labelled-only models gives the same AUC gain without HANU.
- Text alone predicts the kept pseudo-labels with AUC 0.977.
- Missing control: shuffled labels. The other missing control, a head-only labelled-only arm, was run on 2027-01-02: **labelled data alone gives the same gain** as December's head-only HANU arm (on a different encoder). [Results](RC1_PART_A_RESULTS.md).
- Details: [PRIOR_EXPERIMENT_FORENSIC_AUDIT.md](PRIOR_EXPERIMENT_FORENSIC_AUDIT.md), [code forensics](agent_reports/code_forensics.md).

## E. Literature

No study was found that uses unlabelled Vietnamese-accented English for error detection. In the closest studies PER improves and recall is mixed. [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md), [sources.bib](sources.bib).

## F. Method comparison

Labels and controls rank above every unlabelled method. Among unlabelled methods, soft targets on a frozen encoder rank first. [METHOD_COMPARISON.md](METHOD_COMPARISON.md).

## G. Protocol

B0-B7, splits, seeds, metrics, statistics, selection and gates: [EXPERIMENT_PROTOCOL.md](EXPERIMENT_PROTOCOL.md).

## H. Governance

Local research use only. Consent for model training, and December's cloud upload, need an answer from the data provider. [GOVERNANCE_AND_DATA_ACCESS.md](GOVERNANCE_AND_DATA_ACCESS.md).

## I. Implementation status

- New files only, all in this folder. No pipeline code changed.
- Analysis scripts were run on stored outputs and on the local dataset. On 2027-01-01 no model was trained or run.
- On 2027-01-02, with the user's approval, [RC-1 part A](RC1_PART_A_RESULTS.md) was run locally on **labelled data only**: 50 small heads on a frozen public encoder. No HANU audio was used, and nothing was listened to or uploaded.
- Later that day, after the user approved it and confirmed permission, [RC-1 part B](RC1_PART_B_RESULTS.md) was run locally: 100 small heads, 20 seeds, HANU-Train audio, frozen encoder. Outcome: **CLOSE**.
- Next steps: [IMPLEMENTATION_ROADMAP.md](IMPLEMENTATION_ROADMAP.md).

## J. Risks and red-team findings

An independent AI reviewer recomputed the key numbers with its own code and attacked the draft. It found no arithmetic error and agreed with NO-GO for encoder-level, cloud and repeat pseudo-label training. It would call RC-1 a conditional go.

| Severity | Finding | Status |
|---|---|---|
| Critical | None | – |
| High | HANU audio may have been uploaded against the agreement in December | **Open**, needs a person |
| High | No human labels, so a benefit to HANU learners cannot be measured | **Open**, main reason for NO-GO |
| High | RC-1's shuffled arm still used HANU audio and teacher averages, so its conclusion did not follow | Fixed: arms HT and HS-own added, conclusion reworded |
| High | An RC-1 pass could be plain distillation, not specific to HANU | Stated as a limit; not removed |
| High | RC-1's 0.005 rule was underpowered, and conflicted with the final decision | Fixed: one ordered rule, with simulated error rates |
| Medium | Evidence in favour of HANU was missing (GMU within-phone gain) | Fixed |
| Medium | Simple baseline not mentioned: averaging labelled-only models | Fixed |
| Medium | "Labels barely depend on the audio" was overstated | Fixed |
| Medium | Shared random generator would break pairing; run card fields missing | Fixed |
| Medium | Speakers could overlap under different IDs across sets | **Open**, cannot be checked from IDs |
| Low | False-rejection spread includes sampling noise; one paper described too strongly | Fixed |

The reviewer checked six papers in the PDFs and found one wording problem. It did not check PER from raw decodes, consent documents, or every table entry.

## K. Final GO / NO-GO

**NO-GO.** Reopen when all four measurable conditions in [FINAL_DECISION.md](FINAL_DECISION.md) hold: written permission; at least 30 labelled Vietnamese test speakers plus separate threshold speakers; a new, separately justified method, because RC-1 closed the pseudo-label route; recall does not fall on the new set.

## L. Reproducibility and Git status

- During the study nothing was committed or pushed. On 2027-01-02 the user decided to push this folder, and only this folder, to the new branch `research/hanu-unlabeled-adaptation`, before the data provider had answered the [open questions](GOVERNANCE_AND_DATA_ACCESS.md). Earlier uncommitted files were left as they were.
- `git fetch origin` was run once; no branch was switched, merged or reset.
- Scripts: `analysis/recompute_experiment.py`, `analysis/pseudo_label_structure.py` (arguments: stored outputs folder, output folder) and `analysis/profile_dataset.py` (dataset folder, output folder).
- Aggregates: `experiment_summary.json`, `pseudo_label_summary.json`, `dataset_profile.json`, `branch_inventory.json`, `rc1_part_a_results.json`, `rc1_part_b_results.json`.
