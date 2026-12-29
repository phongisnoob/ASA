# Cuộc thi, rubric và cách chấm điểm

Kiểm tra ngày 2026-12-29. Mục 1–2 là kết luận của lead. Từ mục 3 trở đi là phân tích chi tiết bằng tiếng Anh. Mã nguồn G01–G15, H01–H03, F01–F14 xem [LITERATURE_MATRIX.md](LITERATURE_MATRIX.md). "Derived" là phép tính của chúng tôi, không phải số công bố.

## 1. Bốn loại "điểm" phải tách riêng

| Loại | Đo cái gì | Ai định nghĩa | Ví dụ | Dùng trong bài này |
|---|---|---|---|---|
| (a) Rubric thi | Năng lực nói tổng thể, thiên về mức dễ hiểu | Tổ chức thi | IELTS band 0–9 (H01), TOEFL iBT (H02), CEFR (H03) | Chỉ làm bối cảnh |
| (b) Luật cuộc thi | Hệ nào thắng theo một mục tiêu đã chọn | Ban tổ chức | D, D_full (G02–G04), F1 (G05–G06), UAR (G08) | Tham khảo định nghĩa và ví dụ về metric bị khai thác |
| (c) Metric ML | Chất lượng dự đoán so với nhãn | Cộng đồng nghiên cứu | FRR, FAR, F1, AUC, Brier, risk-coverage | **Dùng** |
| (d) Điểm cho người học | Phản hồi trong sản phẩm | Nhà sản phẩm | Thang 0–100 | **Không dùng**, vì không có điểm của người cho người Việt |

Không có công thức hợp lệ nào để đổi loại này sang loại khác. Không rubric nào trong ba bộ trên cho cách quy từ tỷ lệ lỗi âm vị ra band.

### Rubric và phần hệ MDD quan sát được

| Rubric | Tiêu chí liên quan | Quan sát được một phần | Không quan sát được |
|---|---|---|---|
| IELTS (H01) | Pronunciation | Âm và từ có thể bị đọc sai | Ngắt cụm, trọng âm câu, ngữ điệu, mức cố gắng của người nghe |
| IELTS (H01) | Ba tiêu chí còn lại | Không có | Từ vựng, ngữ pháp, mạch lạc, vì lời câu cho sẵn |
| TOEFL iBT bản 2025 (H02) | Listen and Repeat, Interview, 0–5 mỗi câu | Từ bị thiếu hoặc không rõ | Nội dung, trí nhớ, mức dễ hiểu |
| CEFR 2020 (H03) | Sound articulation | Âm đích được đọc như mong đợi hay không | Khả năng tự sửa, nói dài |
| CEFR 2020 (H03) | Overall control, Prosodic features | Không có | Mức dễ hiểu, trọng âm, nhịp, ngữ điệu |

Phát âm chỉ giải thích 16% phương sai của mức nghe hiểu ở cấp từ trong nghiên cứu F10. Vì vậy không được gọi tỷ lệ lỗi âm vị là "độ dễ hiểu".

## 2. Kết luận cho ASA

1. **Không lấy D, D_full hay trọng số k = 3 làm metric chính.** Trọng số đó phạt câu trả lời sai nghĩa, một khái niệm không tồn tại ở nhãn âm vị.
2. **Metric tỷ số khuyến khích từ chối ít và chắc.** Đội thắng năm 2018 chỉ cần hạ ngưỡng từ 0,5 xuống 0,35 là D tăng từ 11,97 lên 19,09, trong khi F1 giảm từ 0,791 xuống 0,755 (G12, Table 6). Một hệ có quyền im lặng còn dễ khai thác điều này hơn.
3. **Mượn một ý tưởng từ CALL 2019:** đặt mức tối thiểu cho **cả hai** lớp trước khi so hệ thống. Không mượn con số 50%.
4. **Không cuộc thi nào đã xem có luật cho "không chắc".** Trong ví dụ tự tính ở mục 4–5, cùng một hệ có F1 từ 0,48 đến 0,67 tùy cách đếm 10 âm bị từ chối. Bài phải nêu luật đếm và báo độ phủ riêng cho âm đúng và âm sai.
5. **Khoảng tin cậy phải theo người nói.** NOCASA là cuộc thi duy nhất trong nhóm này có in khoảng tin cậy, với 8 người nói ở tập test.
6. **speechocean762, L2-ARCTIC và EpaDB là dataset, không phải cuộc thi.**

## 3. Detailed analysis

### 3.1 Spoken CALL Shared Task (G01-G04, G12)

**Organisers.** Universities of Geneva, Birmingham and Radboud; Cambridge from 2018. Birmingham also competed in 2017. The organisers disclose this and say data was processed in Geneva.

**Labels.** Each item has a "language" label (fully correct) and a "meaning" label. The system accepts or rejects. Pronunciation counts as wrong only if it yields another meaningful word or is incomprehensible (2017, sec. 2.2; similar in 2019, sec. 2.1). So this is not a pronunciation task.

**Definitions (2018 sec. 2.3; 2019 sec. 2.3).** CA correct accepts, CR correct rejects, FR false rejects. PFA is a false accept whose meaning is right. GFA is a false accept whose meaning is also wrong ("gross").

```
FA    = PFA + k.GFA                 k = 3
Z     = CA + CR + FA + FR           (counts are then divided by Z)
RCR   = CR/(CR+FA)                  RFR = FR/(FR+CA)
RCA   = CA/(FR+CA)                  RFA = FA/(CR+FA)
D     = RCR/RFR = CR(FR+CA) / (FR(CR+FA))
DA    = RCA/RFA = CA(CR+FA) / (FA(FR+CA))
Dfull = sqrt(D.DA) = sqrt( CA.CR / (FA.FR) )
P = CA/(CA+FA),  R = CA/(CA+FR),  SA = CA + CR (normalised)
```

The task names "D_A" and "D_full" are written DA and Dfull in the papers. In 2017 PFA and GFA are called FA1 and FA2.

**Ranking and constraints**

| Edition | Ranked by | Constraint | Reason given |
|---|---|---|---|
| 2017 | D, k = 3 | None in the paper | Sec. 7 notes D could be gamed by rejecting only near-certain errors |
| 2018 | D, k = 3 | At least 25% of incorrect utterances rejected | Not stated in the paper |
| 2019 | Dfull, k = 3 | At least 50% of incorrect rejected and at least 50% of correct accepted | Reasonable for a useful system, and stops gaming by ignoring one component |

**Why D first, then Dfull.** 2019 sec. 1 says students mind false rejects much more than false accepts, and D was approachable. By 2018 D had "topped out". The 2018 paper adds that teachers worry more about false accepts.

**Points a reader could miss**

- **The weight changes the rates, not only a penalty.** Because FA contains k.GFA, RCR is not the plain share of errors rejected. The 2018 winner LLL rejected 113 of 250 errors (45.2%), but its printed RCR is 0.305 (derived; the only integer solution matching the printed row).
- **The floor is ambiguous.** The paper's words describe the plain share. The winning team compared the floor with the printed, weighted value (IRej > 0.25). The papers do not settle which was applied.
- **The threshold did the work.** Lowering t raised D by 60% and lowered F-1 (G12, Table 6). LLL ranked 1st on D, yet DDD beats it on both F and Dfull.
- **Entries below the floor remain in the table.** In 2019 JJJ has a printed RCR of 0.236, below 0.5, and is listed last. How it was treated is not specified. In 2017, five entries were below 0.25 (GGG, AAA, FFF, HHH, TTT), but that paper has no floor.
- **Inconsistencies in the sources.** The 2019 paper gives the 2018 best Dfull as 5.691 and the baseline as 3.954. The 2018 Table 1 shows 5.778 (DDD) and 4.520. The 2018 paper says 6,698 new training utterances and the 2019 paper says 6,998. The 2017 best is quoted in 2018 as under 5 on different test data, so "four times higher" compares with the baseline on the 2018 test set.

### 3.2 Speak & Improve Challenge 2025 (G07, G13)

- **Organisers:** University of Cambridge and Cambridge University Press & Assessment.
- **Tracks:** closed and open for each task, one submission a day, seven at most.
- **SLA score:** the prediction is the mean of four part scores (eq. 2), and RMSE = sqrt(mean((pred - ref)^2)) over submissions. The paper names RMSE without printing its formula.
- **ASR:** SpWER ignores case and punctuation, and makes hesitations and partial words optionally deletable.
- **Feedback:** ERRANT F0.5, which weights precision above recall. The paper does not state why.
- **Results:** SLA open track only, from a participant (G13). No organiser results paper was found, so winners of the other tasks are not reported here.
- **Trivial system:** predicting one constant grade gives an RMSE near 0.69 (derived from the Dev grade distribution in Table 2, assuming grades 0.5 apart). The overall score is a mean of four parts, so the true figure may differ.

### 3.3 NOCASA 2025 (G08)

- **Organisers:** Aalto University and NTNU, in the TEFLON project.
- **Rules:** five trials on the test set; only teams with an accepted paper enter the final leaderboard.
- **Metric:** UAR = (1/C) x sum over classes of (correct in class c / items in class c), C = 5. The paper describes this in words. It was chosen because accuracy rewards predicting the majority classes.
- **Trivial system:** always predicting one class gives UAR 20%.
- **Uncertainty:** 95% bootstrap CIs are printed. The top two teams overlap heavily, so their order is not secure. Whether resampling was by speaker is not specified, and there are only 8 test speakers.
- **Calibration:** not scored. The paper reports a mean confidence of about 84% at 54.45% accuracy, which suggests overconfidence (our reading), and proposes posterior calibration.

### 3.4 Iqra'Eval 2025 and IQRA 2026 (G05, G06)

**Formulas (2025 eqs. 1-6; the challenge site gives the same).** TR = CD + ED.

```
FRR = FR/(TA+FR)    FAR = FA/(FA+TR)    DER = ED/(CD+ED)
P   = TR/(TR+FR)    R   = TR/(TR+FA) = 1 - FAR    F1 = 2PR/(P+R)
```

TA, TR, FR and FA are counts in the formulas. In the results tables, the TA, FR, FA and CD columns are rates.

**Problems found**

1. **CD is worded wrongly.** Both papers say diagnosis is correct when the prediction matches the *canonical* phone. That would be an accept. The leaderboard code counts a correct diagnosis when the prediction matches the *annotated* phone.
2. **"PER" in 2026 is not the usual phone error rate.** The caption of Table 2 defines it as 1 - Accuracy, and the code sets it to 1 - (TA+TR)/(TA+TR+FA+FR). Six rows of Table 2 reproduce this to within 0.0002 (derived). It is a binary detection error, so accept-all would score about 0.067, equal to the seventh-ranked team's 0.0668.
3. **Extra inserted phones appear to be uncounted.** The code loops over annotated phones, so a phone the system adds between correct phones seems not to become a false reject. This is from reading the code; it was not run.
4. **The baseline may be carried over.** F1 0.4414 is given for both editions although the test set changed. The 2026 printed P and R give 0.4359.
5. **The 2025 best is quoted two ways in the 2026 paper:** about 0.47 (sec. 1) and about 0.30 (sec. 5.5). The 2025 paper says 0.4726.

The code was read on 2026-12-29 (Space last modified 2026-04-26), so it may differ from the version used for ranking, although it matches the table.

**Trivial systems (derived).** The implied error rate is about 6.7% of phones. Accept-all gives F1 = 0 and reject-all about 0.125. The last-placed 2026 entry scored 0.2150.

**Ranking robustness.** The top three in 2026 are within 0.0044 F1 and no CIs are given. The Space text allows unlimited submissions and keeps each team's best F1, which risks tuning to the test set. Whether that applied during the official period is not clear.

### 3.5 ASR campaigns (G09, G10) and ComParE 2015 (G11, G14)

- **TLT 2020 and ETLT 2021 (FBK, ETS; Cambridge in 2021):** WER = (S + D + I) / N, with one submission a day and at most 7 (2020) or 11 (2021) per track. The papers name WER without printing the formula. Empty output scores 100%. No pronunciation score is involved.
- **ComParE 2015 Degree of Nativeness:** Spearman rho, chosen as more conservative and robust than Pearson. Ten test trials. Teams could gain by clustering utterances by speaker and smoothing: the entry in G14 went from 0.710 to 0.745 on test. A constant prediction has undefined rho.

### 3.6 Comparison

| Aspect | CALL 2017-18 (D) | CALL 2019 (Dfull) | IQRA 2025-26 | NOCASA | S&I SLA | TLT/ETLT | ComParE DN |
|---|---|---|---|---|---|---|---|
| Optimisation target | Informative rejects | Informative rejects and accepts | Detecting errors | Equal recall per star level | Close holistic score | Word accuracy | Correct ordering |
| Class imbalance | Rates per class; D unaffected if per-class rates and gross share stay fixed | Same | F1 depends on error prevalence | Handled by UAR | Not handled | Not applicable | Not handled |
| FA/FR asymmetry | Strongly favours low FR; gross FA x3 | Symmetric except gross FA x3 | Equal weight per FA and FR in F1 | None | None | Not applicable | None |
| Calibration | Not scored | Not scored | Not scored | Discussed, not scored | Not scored | Not scored | Not scored |
| Ties in ranking | Not specified | Not specified; OOO and PPP tie at 5.608 | Not specified | Not specified | Not specified | Not specified | Not specified |
| Missing responses | Not specified | Not specified | Scorer rejects a file with missing IDs (code) | Not specified | Not specified; submission needs all four parts | Not specified | Not specified |
| Abstention | Not allowed; output is accept/reject | Same | No abstain label | No | No | No | No |
| Aggregation | Pooled over utterances | Pooled | Pooled over phones (code) | Macro over classes | Mean over submissions | Not specified | Pooled over files (as described) |
| Accept-all | 0/0; limit 1.0 only when k = 1 | 0/0; fails floor | F1 = 0 | One class: 20% | Constant: about 0.69 | Not applicable | Undefined |
| Reject-all | D = 1 | 0/0; fails floor | F1 about 0.125 | As above | As above | Empty output: 100% | Undefined |
| One sure rejection, FR = 0 | Infinite; fails 2018 floor | Infinite; fails floor | High P, very low R | Not applicable | Not applicable | Not applicable | Not applicable |
| CIs published | No | No | No | Yes | No | No | No |

**A correction to a common reading.** G01 says accept-all has D = 1.0 in the limit. That holds for k = 1. With k = 3 and some gross errors, random rejection scores below 1 (0.63 to 0.77 in the worked example), so 1.0 is not the chance level (derived).

**How wide are the intervals? (derived)** Item bootstrap on the recovered counts, 2,000 resamples, ignoring speaker clustering, so probably too narrow:

| Entry | Score | 95% interval |
|---|---|---|
| 2018 LLL | D 19.09 | 11.49 to 41.32 |
| 2018 DDD | D 10.71 | 8.24 to 14.74 |
| 2018 LLL | Dfull 5.20 | 3.97 to 7.73 |
| 2018 DDD | Dfull 5.78 | 4.76 to 7.29 |
| 2019 GGG | Dfull 6.34 | 5.16 to 8.17 |

LLL's D rests on 12 false rejects. In 2019 the second and third entries (6.229 and 6.130) lie well inside GGG's interval. A paired test would be needed to compare systems properly.

## 4. Worked example (made-up counts)

**CALL.** 40 correct and 20 incorrect answers. CA = 36, FR = 4, CR = 12, PFA = 6, GFA = 2, k = 3.

- FA = 6 + 3x2 = 12
- RCR = 12/(12+12) = 0.5; RFR = 4/40 = 0.1; D = 0.5/0.1 = **5**
- RCA = 36/40 = 0.9; RFA = 12/24 = 0.5; DA = 0.9/0.5 = **1.8**
- Dfull = sqrt(5 x 1.8) = 3; check: sqrt(36x12/(12x4)) = sqrt(9) = **3**
- Plain share of errors rejected = 12/20 = 0.6, not 0.5

Reject-all: RCR = 1, RFR = 1, D = 1. Accept-all: RCR = RFR = 0, D undefined. One sure rejection with FR = 0: D infinite.

**MDD.** 90 correct and 10 mispronounced phones. TA = 81, FR = 9, FA = 4, CD = 3, ED = 3, so TR = 6.

- FRR = 9/90 = 0.1; FAR = 4/10 = 0.4; DER = 3/6 = 0.5
- P = 6/15 = 0.4; R = 6/10 = 0.6; F1 = 0.48/1.0 = **0.48**
- Detection accuracy = 87/100 = 0.87, lower than accept-all at 0.90
- Reject-all: P = 0.1, R = 1, F1 = 0.2/1.1 = 0.182. Accept-all: F1 = 0

**UAR.** Confusion rows [1,2,1], [1,3,2], [0,1,9]: recalls 1/4, 3/6, 9/10, so UAR = 1.65/3 = **0.55** and accuracy = 13/20 = 0.65. Always predicting class 3 gives UAR 0.333 and accuracy 0.50.

**Published example.** G01 Table 2 lists percentages for six earlier systems. The recomputed D values are 4.238, 5.377, 7.934, 4.636, 5.221 and 5.616; the printed values are 4.24, 5.38, 7.93, 4.66, 5.24 and 5.59. The gaps fit inputs rounded to 0.1 point.

**Script.** `python -I research/analysis/shared_task_metrics.py` ran with all checks passing.

## 5. What transfers to phone-level MDD with abstention

**Can be used**

- FRR, FAR, DER, P, R and F1 as in 3.4, always with the raw counts, the error prevalence, and accept-all and reject-all rows.
- The two-sided floor from CALL 2019, as a design idea: fix minimum performance on both classes before comparing systems. The 50% values were chosen for that task.
- Dfull with k = 1 as a secondary, prevalence-free summary. It is the square root of the odds ratio. It needs a stated rule for zero cells.
- Per-class averaging (UAR) for balanced detection.
- Confidence intervals as in NOCASA, but resampled by speaker.

**Should not be used**

- **D as a main metric.** It rewards rare, safe rejections, which is exactly what an abstaining system can produce at will.
- **k = 3.** It weights answers that are wrong in meaning. Phone labels have no such category, and no source justifies 3 empirically.
- **The 25% and 50% floors as given.** They belong to utterance-level answers with about 25% errors.
- **1 - detection accuracy, or a "PER" defined that way.** Accept-all looks good when errors are rare.
- **SLA RMSE, Spearman and WER.** They score a different construct.
- **Direct comparison with IQRA F1 values.** Those are instructed errors by native Arabic speakers.

**What no competition here provides: a rule for abstention.** The treatment has to be defined and reported, because it changes the result. In the example, let the system abstain on 10 phones that were 3 TA, 5 FR and 2 FA (derived, not official):

| Treatment of the 10 abstentions | P | R | F1 |
|---|---|---|---|
| No abstention | 0.400 | 0.600 | 0.480 |
| Dropped (coverage 0.90) | 0.600 | 0.750 | 0.667 |
| Counted as accept | 0.600 | 0.600 | 0.600 |
| Counted as an error | 0.400 | 0.600 | 0.480 |
| Answers only 1 sure error (coverage 0.01), rest dropped | 1.000 | 1.000 | 1.000 |

Suggested reporting, as our recommendation:

1. Give risk-coverage curves, with coverage shown separately for correct and mispronounced phones.
2. Report F1 at fixed coverage, never selective F1 alone.
3. Add one full-coverage score in which abstentions are counted as accepts or as errors.
4. Choose thresholds on held-out speakers. G12 shows that a tuned threshold may not transfer.
5. State the rules for ties, missing phones and inserted phones in advance.

## 6. Access problems

- The three official CALL sites (regulus.unige.ch) answered 503 with a notice that access is limited to certain countries over the holidays. They are not dead. We did not work around the block, so announcements, instructions and any scoring script there are **unread**. The CALL facts above come from the ISCA Archive and ACL Anthology papers.
- The Birmingham copy of the 2018 paper returned 403; the ISCA Archive copy was used.
- No organiser paper with Speak & Improve evaluation results was found.
- IQRA test labels and the leaderboards' live state were not examined.
