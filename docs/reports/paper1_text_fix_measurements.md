# Paper #1 text-tool fix measurements

All measurements below use only the explicitly synthetic fixtures under
`tools/paper1_text/tests/fixtures/`. They are software checks, not research
results.

## Before the changes

Baseline tests ran with Python 3.14.4: **23 passed, 0 failed**.

| Measure | Observed value |
|---|---:|
| Target groups covered after first selected sentence | 11 / 12 |
| Target groups covered after first 2 selected sentences | 11 / 12 |
| Target groups covered after first 3 selected sentences | 11 / 12 |
| Target groups covered after first 5 selected sentences | 11 / 12 |
| R5 error sentences in `passages.synthetic.csv` | 9 / 19 (11 matching pairs) |
| R5 error sentences in `arctic_shared_100.synthetic.txt` | 0 / 100 |

The 11 groups already present after the first selected sentence were C1, C2,
C3, C4, K1, K2, K3, K4, P1, V1, and V2. O1 was absent. The 100-sentence
fixture did not reproduce an R5 error, so the broad R5 concern was only
partially observed on the supplied fixtures.

## After the changes

The selector returned 20 / 20 sentences with the default minimum of three
occurrences per group. Group coverage by the first 1, 2, 3, and 5 selected
sentences remained 11 / 12 for each prefix. The repeated synthetic sentence
structure places all 11 available groups in the first selected sentence; O1 is
not present in the eligible fixture pool. The new selection objective therefore
uses group opportunity counts rather than treating this fixture's early group
coverage as the selection goal.

| Group | Occurrences | Initial | Medial | Final | Whole word | Minimum | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| C1 | 20 | 0 | 0 | 20 | 0 | 3 | met |
| C2 | 22 | 0 | 0 | 22 | 0 | 3 | met |
| C3 | 12 | 0 | 0 | 12 | 0 | 3 | met |
| C4 | 22 | 0 | 0 | 22 | 0 | 3 | met |
| K1 | 16 | 16 | 0 | 0 | 0 | 3 | met |
| K2 | 84 | 3 | 13 | 68 | 0 | 3 | met |
| K3 | 44 | 23 | 1 | 20 | 0 | 3 | met |
| K4 | 120 | 120 | 0 | 0 | 0 | 3 | met |
| V1 | 136 | 40 | 55 | 41 | 0 | 3 | met |
| V2 | 20 | 0 | 20 | 0 | 0 | 3 | met |
| O1 | 0 | 0 | 0 | 0 | 0 | 3 | below minimum |
| P1 | 178 | 40 | 36 | 102 | 0 | 3 | met |

| Measure | Observed value |
|---|---:|
| R5 error sentences in `passages.synthetic.csv` | 0 / 19 |
| R5 warning sentences in `passages.synthetic.csv` | 9 / 19 (11 matching pairs) |
| R5 error sentences in `arctic_shared_100.synthetic.txt` | 0 / 100 |
| R5 warning sentences in `arctic_shared_100.synthetic.txt` | 0 / 100 |

Neither fixture has a `target_word` column, so all R5 findings are warnings by
the new policy. Tests separately cover a target-word pair becoming an error and
a non-target pair remaining a warning.

Final Paper #1 tests ran with Python 3.12.10 after installing the Paper #1 and
M2 requirements and M2 editable package: **26 passed, 0 failed**.
