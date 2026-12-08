# Paper #1 text tools

These tools check reading passages, select anchor sentences, and prepare a review table of possible D1 control words. All committed input fixtures in `tests/fixtures/` are fabricated and labeled **synthetic**; they do not contain L2-ARCTIC text, student data, audio, or research results.

## Reused project code

The tools load pronunciations through M2's existing `CMUdictBackend` at `modules/m2/src/asa_m2/g2p/cmudict_backend.py` and use M2's canonical 39-phone ARPAbet inventory in `modules/m2/configs/phoneme_inventory.json`. They do not modify or extend any file under `contracts/`.

## Setup

Install the M2 and Paper #1 dependencies, expose the M2 package, and install pytest for the test suite:

```powershell
python -m pip install -r modules/m2/requirements.txt
python -m pip install -r tools/paper1_text/requirements.txt
python -m pip install -e modules/m2 --no-deps
python -m pip install pytest
```

The default `config.yaml` deliberately leaves the three real input paths blank. The CLI names each missing input and tells you which config key or option to set. It never substitutes `wordfreq` for SUBTLEX-US.

```yaml
inputs:
  passages: "C:/private/research/passages.csv"
  arctic_shared_100: "C:/private/research/arctic_shared_100.txt"
  subtlex: "C:/private/reference/SUBTLEX-US.csv"
```

Paths in `config.yaml` are resolved relative to that file. Passage inputs require `passage_id`, `sentence_id`, `text`, and `block`. The optional `target_word` column is a string containing a list of target words separated by `|` (for example, `bus|stop`). It identifies target words for R5 and R9: an R5 boundary pair involving one of these words is an error, while matching non-target pairs are warnings. If the column is present but empty, no words are marked as targets. If the column is absent, the existing warning behavior is retained and every R5 finding is a warning. For R9, an absent or empty field means every word is counted as a possible target. Frequency tables require a `Word` column and either `Zipf` or `SUBTLWF`. When Zipf is absent, the reported conversion is `Zipf = log10(SUBTLWF) + 3`.

## Run

Check passages and write both report formats:

```powershell
.\.venv-m2\Scripts\python.exe tools/paper1_text/check_passages.py `
  --passages C:/private/research/passages.csv `
  --frequency C:/private/reference/SUBTLEX-US.csv `
  --json-out reports/paper1_text.json `
  --markdown-out reports/paper1_text.md
```

Select 20 eligible sentences from the researcher's 100-line file:

```powershell
.\.venv-m2\Scripts\python.exe tools/paper1_text/select_anchor_sentences.py `
  --sentences C:/private/research/arctic_shared_100.txt `
  --json-out reports/anchors.json `
  --markdown-out reports/anchors.md
```

Review D1 target annotations and control-word candidates:

```powershell
.\.venv-m2\Scripts\python.exe tools/paper1_text/match_controls.py `
  --passages C:/private/research/passages.csv `
  --frequency C:/private/reference/SUBTLEX-US.csv `
  --json-out reports/controls.json `
  --markdown-out reports/controls.md
```

`check_passages.py` applies R1–R9. Error-level findings return exit code 1; R9, non-target R5 pairs, R5 findings without a `target_word` column, and proposed R8 spelling additions are warnings. A missing path, malformed input, or missing CMUdict returns exit code 2. Every sentence is included in the manual review list because idioms and familiarity need instructor judgment.

The anchor selector requires exactly 100 non-empty lines. Its configurable `--minimum-group-occurrences` option defaults to 3. For each of 20 slots it maximizes additional target-group opportunities toward that per-group minimum, then newly covered ARPAbet phones; ties go to the earliest source line. It reports selected occurrence counts by group and word position (initial, medial, final), each target word's group evidence, and groups below the minimum. Pronunciation variants contribute a union without inflating a word's count. Since the shared-100 text has no `target_word` column, R5 findings there are warnings and do not exclude sentences. Invalid candidates and eligible candidates outside the 20-slot budget both appear in the rejection table with reasons.

Target labels use CMUdict pronunciation and report per-word positions/counts. `C2_ed` requires a CMUdict stem candidate and a regular past/participle ending in T, D, or IH0 D; V2 accepts AH1/AH2 but excludes AH0 and the weak-function-word entries `a` and `the`; K1_p_b only tags initial P/B, while K1_onset_cluster tags onset clusters. `C4_s` remains a provisional label but does not count toward C4 coverage; only `C4_schwa` does. The provisional definitions of C4, O1, and P1 remain pending instructor confirmation.

`match_controls.py` tags C1–C3, K1–K4, V1–V2, plus the temporary C4/O1/P1 labels supplied by the researcher. Its output reports each D1 word's group, position, and occurrence count. The report marks C4, O1, and P1 definitions as provisional pending instructor confirmation. It lists candidates only; a reviewer must choose controls. Candidates meet Zipf ≥ 4.0 and same syllable count plus either exact pronunciation or the same final stressed vowel/rhyme. Homophones rank first. Target/candidate pairs must preserve the sequence of /l, n, r/; candidates containing /θ, ð/ are excluded. Because no spelling-consistency metric was supplied, candidate spelling ease is explicitly unassessed and no proxy score is invented. D1 time budget is reported against the requested approximate 63–195 tokens, with error-group × following-context cells checked against 8–10 distinct words.

`spelling_lists.yaml` contains the researcher-provided R8 lists. The extra words are kept under `PROPOSED_EXPANSIONS` with status `đề xuất, chờ duyệt`; their appearances outside D1 create warnings rather than approved-list errors.

## Synthetic fixtures and tests

Regenerate the fabricated fixtures if needed:

```powershell
.\.venv-m2\Scripts\python.exe tools/paper1_text/tests/fixtures/generate_synthetic_fixtures.py
```

Run the test suite:

```powershell
python -m pytest tools/paper1_text/tests -q
```

Observed before/after fixture measurements are in [the fix report](../../docs/reports/paper1_text_fix_measurements.md); the report contains synthetic software-fixture results only.

Run the checker on the synthetic sample to inspect its expected violations:

```powershell
.\.venv-m2\Scripts\python.exe tools/paper1_text/check_passages.py `
  --passages tools/paper1_text/tests/fixtures/passages.synthetic.csv `
  --frequency tools/paper1_text/tests/fixtures/subtlex.synthetic.csv `
  --data-label synthetic `
  --json-out $env:TEMP/paper1_text.synthetic.json `
  --markdown-out $env:TEMP/paper1_text.synthetic.md
```

Other project documentation inspected before this implementation (`README.md`, `docs/architecture/README.md`, `docs/development.md`, and `modules/m2/README.md`) contains no Paper #1 passage rules that conflict with R1–R9.
