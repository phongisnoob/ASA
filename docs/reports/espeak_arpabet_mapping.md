# eSpeak XLSR-53 to ASA ARPAbet Mapping

Date: 2026-12-08  
Branch: `codex/espeak-arpabet-map` (created from `codex/small-fixes`)  
Implementation commit: `03f42c127c722181fc2781f53dfb7d3ecf54277e`

## Existing m2 mapping

The existing `espeak_en_us_ipa` table maps eSpeak-ng en-us IPA units to CMU-39 ARPAbet phones. `PhoneMapping` validates and applies that table; `EspeakBackend` strips prefix stress marks, converts each unit, then builds an ARPAbet pronunciation variant. The same resource also classifies MFA ARPAbet labels. The resource and config copies of `phoneme_mapping.json` were byte-identical when checked. The new XLSR mapping is separate and does not change those existing mappings or `phone_to_id.json`.

## Vocabulary source and coverage

Fetched only `vocab.json` from `facebook/wav2vec2-xlsr-53-espeak-cv-ft`; no model weights were fetched. The resolve response reported revision `2c733782da5604684829819a5eb744c193fe9398`. SHA-256: `d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0`. The downloaded vocabulary is retained as `modules/m2/src/asa_m2/resources/wav2vec2_xlsr_53_espeak_cv_ft_vocab.json` so tests can check the source set.

| Category | Count | Reason / handling |
| --- | ---: | --- |
| Vocabulary tokens | 392 | Read from the downloaded vocab file. |
| Active standard mappings | 51 | Map to one or more ASA phones. |
| Intentionally omitted | 3 | `<pad>` is the CTC blank; `<s>` and `</s>` are sequence controls. |
| Unmapped, including pending ambiguity | 338 | 20 ambiguous proposals and 318 tokens without a safe direct mapping to CMU-39. Unknowns return `<UNK>` and are counted. |

The 318 other unresolved tokens include `<unk>`, `??`, `1`, uppercase notation tokens, and multilingual phones or marked/tone-bearing units absent from ASA's English CMU-39 inventory. Guessing would either invent an English phone or erase a contrast, so these remain unresolved. The vocabulary contains no standalone length or stress marker token to omit.

The active standard mappings reach every phone in `phone_to_id.json`; the missing-phone set was empty for the 39-phone inventory.

Coverage command (PowerShell; Python expression and output shown exactly):

```powershell
$script = "import json,sys; from pathlib import Path; sys.path.insert(0,'modules/m2/src'); from asa_m2.phonemes.mapping import map_espeak_sequence as f; r=Path('modules/m2/src/asa_m2/resources'); v=json.loads((r/'wav2vec2_xlsr_53_espeak_cv_ft_vocab.json').read_text(encoding='utf-8')); m=json.loads((r/'espeak_ipa_to_arpabet.json').read_text(encoding='utf-8')); p=json.loads((r/'phone_to_id.json').read_text(encoding='utf-8'))['phone_to_id']; s={}; f(list(v),stats=s); std=[e for e in m['entries'] if e['confidence']=='standard']; amb={e['source_token'] for e in m['entries'] if e['confidence']=='ambiguous'}; omitted={e['source_token'] for e in m['omit_by_design']}; unresolved=set(v)-{e['source_token'] for e in std}-omitted; special={'<unk>','??','1','N','S','X'}; covered={x for e in std for x in e['arpabet']}; print('vocab',len(v),'stats',s,'unmapped',s.get('unknown',0)+s.get('ambiguous',0),'special',len(unresolved&special),'other',len(unresolved-amb-special),'arpabet_missing',sorted(set(p)-covered))"
.\.venv-m2\Scripts\python.exe -c $script
```

Output: `vocab 392 stats {'omitted': 3, 'unknown': 318, 'mapped': 51, 'ambiguous': 20} unmapped 338 special 6 other 312 arpabet_missing []`.

Vocabulary fetch and hash commands:

```powershell
curl.exe -L --fail --silent --show-error --dump-header $hdr --output $tmp https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft/resolve/main/vocab.json
certutil.exe -hashfile $tmp SHA256
```

The `X-Repo-Commit` response header supplied the revision above.

## Ambiguous proposals awaiting review

The left side is the provisional candidate in the JSON; the right side is the alternative. `map_espeak_sequence` returns `<UNK>` for every one until it is reviewed.

| Source token | Proposal A | Proposal B | Reason |
| --- | --- | --- | --- |
| `a` | AE | AA | Open IPA /a/ varies by language and accent and does not identify the CMU vowel split. |
| `e` | EH | EY | Close-mid /e/ is not exactly English /ɛ/ or /eɪ/. |
| `o` | OW | AO | Close-mid /o/ may be monophthongal or a realization of GOAT. |
| `u` | UW | UH | Short /u/ has no length or laxness cue to settle the choice. |
| `ɐ` | AH | AA | Near-open central /ɐ/ lies between the central and open-back CMU categories. |
| `ɜ` | ER | AH | The token lacks length, stress, and rhotic-context information needed to settle the CMU choice. |
| `ᵻ` | IH | AH | This reduced central vowel can correspond to either CMU phone by word. |
| `ɾ` | T | D | The flap is an allophone of either phoneme and has no context here to distinguish them. |
| `iə` | IY AH | IY ER | The centering offglide may be schwa or rhotic depending on pronunciation convention. |
| `aɪɚ` | AY ER | AY R | CMU variants for words such as “fire” differ on whether the rhotic portion is syllabic. |
| `aɪə` | AY AH | AY ER | The centering sequence may have a rhotic or non-rhotic second element. |
| `əl` | AH L | L | Syllabic l may be expanded with an inserted vowel or represented as one syllabic segment. |
| `n̩` | AH N | N | Syllabic n may be expanded with an inserted vowel or represented as one syllabic segment. |
| `l̩` | AH L | L | Syllabic l may be expanded with an inserted vowel or represented as one syllabic segment. |
| `aː` | AE | AA | Length is clear, but open-vowel quality and accent are not. |
| `eː` | EH | EY | Long /e/ has no exact CMU-39 monophthong equivalent. |
| `oː` | AO | OW | Long /o/ can correspond to different English back-vowel categories by accent. |
| `oːɹ` | AO R | OW R | The rhotic sequence is clear, but the preceding long /o/ quality varies by accent. |
| `e:` | EH | EY | ASCII-colon /e/ has no exact CMU-39 monophthong equivalent. |
| `o:` | AO | OW | ASCII-colon /o/ can correspond to different English back-vowel categories by accent. |

## Information loss

Schwa is merged into AH, so the mapping cannot distinguish a learner's schwa realization from another AH-like vowel. Vowel length is not represented in the 39 base phones, so length contrasts disappear where a long vowel maps to its short-quality counterpart. Stress and lexical tone are not separate target phones; tokens that encode unsupported prosody remain unresolved. If a syllabic consonant proposal is later approved as a vowel-plus-consonant sequence, that expansion could affect insertion/deletion comparisons. These are representational limitations, not measured error rates. No speech or held-out evaluation was run for this mapping.

## Tests and environment

Python `3.12.10`; pytest `9.2.0`; pluggy `1.7.0`; pytest-cov `7.1.0`.

```powershell
.\.venv-m2\Scripts\python.exe -m pytest modules/m2/tests/unit/test_espeak_ipa_mapping.py modules/m2/tests/unit/test_inventory.py modules/m2/tests/unit/test_g2p.py
```

Result: **158 passed**. The new tests exercise every standard table entry, unknown-token `<UNK>` counting, ambiguous-token handling, omission counts, source-token membership in the downloaded vocab, and ARPAbet target membership in `phone_to_id.json`.

```powershell
.\.venv-m2\Scripts\python.exe -m pytest modules/m2/tests/unit
```

Result: **542 passed, 56 failed**. Failures were in the existing CLI/MFA, corpus/pipeline, TextGrid, and utilities tests outside this mapping change. Examples include the Windows symlink test failing with `WinError 1314` and a path separator expectation (`a\\b` versus `a/b`). Those failures were not changed here. Live integration tests were not run; this work uses the static vocabulary and local mapping function and does not load model weights or call live services.
