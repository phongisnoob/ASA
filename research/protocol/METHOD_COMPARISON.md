# So sánh phương pháp

> **Trạng thái 2026-12-31: NO-GO.** Không khóa và không chạy theo tài liệu này. Nó được sửa cho đúng để lưu lại và để dùng lại từng phần. Lý do: [GO_NO_GO_DECISION.md](../phase2_5/GO_NO_GO_DECISION.md).

> Bảng quyết định giữ hay bỏ từng phương pháp, và phân loại theo loại nhãn cần dùng, nằm ở [RQ2_METHOD_AND_POWER_AUDIT.md](../phase2_5/RQ2_METHOD_AND_POWER_AUDIT.md) mục 3.

Số mô phỏng lấy từ [protocol_simulation.json](../analysis/protocol_simulation.json). Chúng cho biết phương pháp *hành xử* thế nào khi giả định đúng, **không** cho biết người học thật ra sao.

## 1. Điểm mấu chốt: chỉ có hai việc khác nhau

1. **Chọn điểm dừng.** Ngưỡng gộp, ngưỡng conformal, quy tắc theo người nói đều dùng cùng một điểm số với một ngưỡng chung. Chúng nằm trên **cùng một đường đánh đổi**. Quy tắc theo người nói chỉ chọn điểm chặt hơn. (Có test.)
2. **Đổi điểm số.** Chỉ cách này mới có thể dời cả đường đánh đổi: ngưỡng theo âm, chuẩn hóa theo người học, thêm lời câu, ngưỡng riêng.

Vậy câu hỏi công bằng là: **cùng quy tắc bảo vệ, điểm số nào bắt được nhiều lỗi hơn?**

**Từ chối trả lời** quanh ngưỡng cũng chỉ là nâng ngưỡng, nếu âm bị từ chối vẫn ở trong mẫu số. (Có test.) Nó chỉ thêm thông tin khi dựa vào một điểm số *thứ hai*.

## 2. Tám phương pháp

Ký hiệu: `s` điểm thô, `i` người, `p` âm, `t` ngưỡng chung theo quy tắc 5%/80%.

| # | Phương pháp | Công thức báo lỗi | Cần dữ liệu gì | Bảo đảm | Người mới chưa có gì? |
|---|---|---|---|---|---|
| 1 | Ngưỡng gộp | `s > t_gộp`, 5% trên mọi âm đúng | Người hiệu chuẩn có nhãn | Không có cho từng người | Dùng được |
| 2 | Theo từng âm | `s − c_p > t` | Thêm bảng `c_p` từ người khác | Câu biên, nếu `c_p` học ở người ngoài nhóm hiệu chuẩn | Dùng được |
| 3 | Quy tắc theo người nói / conformal | `s > t` | Người hiệu chuẩn có nhãn, mỗi người nhiều câu | **Câu biên** (S01) | Dùng được |
| 4 | Conformal mức tin cậy cao | `s > max q_i` | 14 người cho 80%, 29 cho 90% (độ tin 95%); nhiều người hơn thì hạng nới dần, như 108/125 | **PAC** (S08, S13) | Dùng được |
| 5 | Theo nhóm (L1, tuổi) | `s > t_g` | Ít nhất 4 người **mỗi nhóm** cho 80%, 9 cho 90% | Câu biên trong từng nhóm (S05) | Phải biết nhóm |
| 6 | Trừ trung vị của người học | `s − med_i > t` | Bản thu **không nhãn** của người mới | Câu biên, nếu mọi người qua cùng phép biến đổi | Chấm sau khi đọc xong cả bài |
| 7 | Từ chối dựa vào điểm thứ hai | Báo khi `s > t` và điểm thứ hai đồng ý | Như 2 hoặc 8 | Câu biên, nếu đặt ngưỡng trên quyết định cuối | Dùng được |
| 8 | Chỉ lời câu | `log-odds(lỗi của p) > t` | Bảng lỗi theo âm từ người khác | Câu biên | Dùng được |

Mốc tham khảo thêm:
- **Có vài câu gán nhãn của chính người mới:** trừ trung vị các âm *đúng* trong 4 câu đầu.
- **Trần cho "mọi người học":** nếu biết chắc tỷ lệ lỗi không quá π, chỉ được báo tối đa 5% × (1 − π) số âm. Recall tối đa khi đó là 45% / 28% / 20% ở π = 10 / 15 / 20%. Đây là giá thật của chữ "mọi".

## 3. Giới hạn và chỗ gãy

| # | Hạn chế chính | Người có ít hoặc không có câu hiệu chuẩn |
|---|---|---|
| 1 | Người đọc nhiều chi phối; khoảng nửa số người vượt mức | Không cần câu nào |
| 2 | Âm hiếm có ít mẫu; học nhầm quy luật của corpus | Không cần |
| 3 | Bản thu của người mới ngắn hơn thì lời hứa hụt | Không cần, nhưng **độ dài phải giống nhau** |
| 4 | Một người có nhãn xấu quyết định ngưỡng cho tất cả | Không cần |
| 5 | Nhóm nhỏ không đặt được ngưỡng; L1 thường chỉ có 4 người | Không cần, trừ nhãn nhóm |
| 6 | Người nhiều lỗi có trung vị cao, nên lỗi bị che. Gãy khi độ rộng phân bố đổi | Không có câu nào thì quay về cách 3 |
| 7 | Dễ "thắng" giả nếu bỏ âm từ chối khỏi mẫu số | Không cần |
| 8 | Không nghe audio; báo giống nhau cho mọi người đọc cùng câu | Không cần |

## 4. Mô phỏng: bảo vệ / bắt lỗi (%)

Mục tiêu bảo vệ 80%. Mỗi ô là phần trăm người trong mức / recall trung bình theo người. 200 lần lặp, 20 người kiểm tra mỗi lần.

| Tình huống | 1 Gộp | 3 Người nói | 2 Theo âm | 6 Trừ trung vị | 4 câu có nhãn | 8 Lời câu | Audio + lời câu |
|---|---|---|---|---|---|---|---|
| 5 người hiệu chuẩn | 56/43 | 83/33 | 83/35 | 85/37 | 82/36 | 82/16 | 82/39 |
| 20 người hiệu chuẩn | 57/42 | 80/35 | 80/37 | 82/38 | 81/37 | 81/17 | 81/41 |
| 40 người hiệu chuẩn | 58/42 | 80/35 | 80/37 | 81/38 | 82/37 | 80/17 | 80/41 |
| Hiệu chuẩn 60 câu, người mới 4 câu | 58/42 | **76**/34 | 77/36 | **71**/38 | 73/37 | 67/17 | 75/41 |
| Điểm lệch +0,3 ở corpus mới | 23/53 | **50**/44 | 49/47 | 82/38 | 79/38 | 78/17 | 50/51 |
| Người mới sai 40% thay vì 20% | 59/42 | 81/34 | 81/36 | 99/**28** | 79/37 | 96/13 | 85/38 |
| Điểm rộng hơn 1,3 lần | 12/43 | **33**/37 | 31/39 | **10**/40 | 18/39 | 81/17 | 36/42 |
| Người nói không khác nhau | 52/44 | 81/40 | 82/43 | 81/38 | 80/38 | 80/17 | 82/47 |
| Người nói khác nhau nhiều | 66/37 | 81/29 | 81/30 | 82/38 | 82/37 | 81/16 | 81/34 |

**Đọc bảng:**
- Trung vị ở đây tính cả 4 câu đầu vốn không đem đánh giá. Vì vậy ở dòng "người mới 4 câu" nó dùng 8 câu, và số 71% có thể còn lạc quan.
- Trừ trung vị chỉ có lợi khi người nói **khác nhau về mức điểm**. Nếu họ giống nhau, nó làm mất khoảng 2 điểm.
- Nó chịu được lệch tịnh tiến nhưng **gãy nặng hơn điểm thô** khi độ rộng phân bố đổi, và che lỗi của người sai nhiều.
- Mô phỏng này dựng lệch theo kiểu tịnh tiến, nên **vốn thiên vị** cho cách trừ trung vị. Vì vậy cần dữ liệu thật.

**Theo nhóm.** Hai nhóm lệch nhau 0,3, mỗi nhóm 20 người hiệu chuẩn: quy tắc chung bảo vệ 92% nhóm này nhưng chỉ 68% nhóm kia. Đặt ngưỡng riêng cho 81% và 80%.

## 5. So sánh công bằng

| Yêu cầu | Cách làm |
|---|---|
| Cùng mục tiêu bảo vệ | Mọi điểm số dùng cùng quy tắc 5%/80% |
| Cùng dữ liệu train | Cùng checkpoint; phương pháp chỉ là hậu xử lý |
| Cùng ngân sách hiệu chuẩn | Cùng người, cùng câu. Cách cần nhãn của người mới xếp **riêng**, không xếp hạng chung |
| Cùng tỷ lệ lỗi | So theo cặp trên cùng người; báo thêm theo ba nhóm ít, vừa, nhiều lỗi |
| Cùng chính sách từ chối | Âm từ chối ở lại mẫu số |
| Báo đủ | Bảo vệ, recall, FNR, độ phủ, FDR, FPR cao nhất |

**Không chọn "phương pháp thắng" trên người hiệu chuẩn.** Chọn 1 trong 4 cách trên chính 19 người hiệu chuẩn làm tỷ lệ vượt mức tăng từ 10% lên khoảng 17% khi mục tiêu bảo vệ là 90%, hoặc từ 20% lên khoảng 29% khi mục tiêu là 80%, nếu bốn cách độc lập nhau (tính chính xác). Protocol đăng ký trước một so sánh chính.

## 6. Chọn gì (sau giai đoạn 2.5)

| Vai trò | Phương pháp |
|---|---|
| **RQ1, chính** | 1 (ngưỡng gộp) và 3 (quy tắc theo người nói) |
| **Phụ, chỉ ước lượng** | 6 (trừ trung vị), kèm chuẩn hóa kiểu L01 |
| **Kiểm tra hợp lý** | 8 (chỉ lời câu) |
| **Nhiều nhất một dòng** | 2 (theo âm) |
| **Bỏ** | 5, 7, audio + lời câu, 4 câu có nhãn |

Cách 4 chỉ là một điểm trên đường chi phí. **Trừ trung vị không cùng lượng thông tin với điểm thô:** nó dùng thêm cả bản thu không nhãn của người được chấm, nên không chấm tức thời được.

## 7. Kiến thức cổ điển, không nhận là mới

Quy tắc ở mục 2 dòng 3 (S01, tiền thân S07); bảng số người tối thiểu (S10, S02); phân loại Neyman–Pearson (S13–S15); hiệu chuẩn theo nhóm (S05, L03); quy tắc theo rủi ro (S08, S09); FDR (S16–S19); chi phí lệch (S23, S24); biểu đồ kiểm soát (S25); chuẩn hóa theo người nói (L01, N09). Biểu đồ kiểm soát chỉ hợp để theo dõi hệ thống khi chạy thật, nên không đưa vào protocol.
