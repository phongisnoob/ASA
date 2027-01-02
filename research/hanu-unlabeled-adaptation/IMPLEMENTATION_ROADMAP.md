# Implementation roadmap

Date: 2027-01-01. Evidence status: **INFERENCE** (a plan). No pipeline code was changed in this task.

| Step | Work | Needs | Gate | Done when |
|---|---|---|---|---|
| 0 | Ask the data provider and the university about consent, model training, cloud use and December's upload | A person | – | Written answers are on file |
| 1 | Review and commit this folder | User | – | The plan is dated in Git **before** any run |
| 2 | Small head-only script for [RC-1](RUN_CARD_RC1.md), with a synthetic smoke test | New branch from `d19b8d3` | G0 | Metric code reproduces a stored December value; synthetic run passes |
| 3 | RC-1 part A | Step 2 | G0 | **Done 2027-01-02**: [results](RC1_PART_A_RESULTS.md) |
| 4 | RC-1 part B | Steps 0, 3 | G1 | **Done 2027-01-02: CLOSE** ([results](RC1_PART_B_RESULTS.md)) |
| 5 | Labelled Vietnamese set | Step 0 and the phase 3 conditions | G2 | Agreement reported; test speakers locked |
| 6 | One confirmatory test | Steps 4, 5 | G3 | One primary result, both intervals |

Steps 0 and 5 matter most. Steps 2-4 are cheap and can stop the line of work early.

## Not built, on purpose

- No training code for SSL, adapters or adversarial methods: no gate for them is open.
- No new split or manifest validator: `datasets/hanu/` already has one.

## Fixes to make if December code is reused

| Fix | Why |
|---|---|
| Use separate random generators for labelled and HANU batches | Adding HANU changed the order of the labelled batches, so arms were not paired |
| Divide the pseudo-loss by a count that filtering cannot change | Filtering silently multiplied the weight of each label by 5 |
| Log applied optimiser steps, skipped steps and clipping | Skipped steps are currently invisible |
| Pass `warnings` by name in `ft_teacher.py` | On the current branch it lands in the wrong field |
| Reuse stored alignments, or set the aligner beams explicitly | The default changed from 10/40 to 100/400 |
| Check at run time that the ASA folder is at the pinned commit and clean | Nothing checks this today |
