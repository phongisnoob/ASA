# Governance and data access

Date: 2027-01-01. Evidence status: **DIRECTLY_VERIFIED** for what documents say; **UNVERIFIED** for consent and agreements themselves. This is not legal advice.

## 1. What the documents say

- The dataset README limits use to research agreed with the data provider, forbids passing the data to third parties, and states that speakers consented to research use.
- That statement is an assertion. No consent form, provider agreement or ethics decision was found in the places examined. They may exist elsewhere.
- The project's Colab runbook says not to put student audio on Colab or Drive. The December experiment ran on Colab with a pack containing HANU audio. **This conflict is unresolved.**

## 2. Permission matrix

| Operation | Status | Done in this task? |
|---|---|---|
| Local inspection of files and metadata | USER_AUTHORIZED_LOCAL, and consistent with the README | Yes |
| Local acoustic measurements | USER_AUTHORIZED_LOCAL | Yes, aggregates only |
| Listening to recordings | USER_AUTHORIZED_LOCAL, not needed | No |
| Local model inference on HANU | USER_AUTHORIZED_LOCAL | Yes, 2027-01-02: features for HANU-Train (RC-1 part B) |
| Local training with HANU | USER_AUTHORIZED_LOCAL **only after a run-card go-ahead**; whether the agreed purpose covers model training: REQUIRES_PROVIDER_OR_INSTITUTION_CONFIRMATION. On 2027-01-02 the user confirmed it is permitted; the agreement was not seen | Yes, 2027-01-02: small heads, locally (RC-1 part B) |
| Colab, Drive or other cloud | REQUIRES_PROVIDER_OR_INSTITUTION_CONFIRMATION. Treat as not allowed: the README forbids third-party sharing | No |
| External APIs and hosted models | Same as above | No HANU audio or transcript was sent to any API by a script. See the note below |
| Annotation by people outside the team | REQUIRES_PROVIDER_OR_INSTITUTION_CONFIRMATION | No |
| Publishing aggregates | NOT_VERIFIED; low risk, but ask | Yes, 2027-01-02: this folder's aggregates, pushed at the user's decision |
| Publishing weights trained on HANU | REQUIRES_PROVIDER_OR_INSTITUTION_CONFIRMATION | No |
| Sharing audio, transcripts or per-speaker results | PROHIBITED_BY_AGREEMENT, going by the README | No |
| Commercial use | NOT_VERIFIED; outside the stated research purpose | No |

**Note on this assistant.** This work was done by a cloud AI model running commands locally. Audio never entered the conversation. Aggregates, the README, file headers and some recording IDs printed by an older local report did. The user should count this when deciding what "third party" means.

## 3. Open issues

| Severity | Issue | Action, by a person |
|---|---|---|
| High | HANU audio went to Colab/Drive in December, and the agreement is unclear | Find out whether it was allowed. Until then make no new uploads, and decide what to do with copies still on Drive |
| High | The local Drive staging folder holds a file whose name says it is a private speaker map. It was **not opened**. Whether it was uploaded is unknown | Check Drive. Keep the map apart from the audio pack |
| Medium | Consent for model training, and what happens if a speaker withdraws | Ask the provider; keep the answer in writing |
| Low | `submitted_at` is precise to the microsecond | Coarsen it in any derived file |

**This folder** holds no participant-level data, but it describes the open issues above. The advice was to keep it local until the provider has answered, because the GitHub repository is public. On 2027-01-02 the user decided to push it first.

The public branch `feat/hanu-full-finetune` was searched: no recording IDs and no speaker map were found in the experiment folder.

Annotation of HANU remains under the phase 3 decision ([conditions](../phase3_hanu/GO_NO_GO_DECISION.md)). Nothing here changes it.
