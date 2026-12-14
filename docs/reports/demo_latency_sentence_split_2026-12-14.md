# Demo: độ trễ, MFA chạy sẵn và chia câu (14/12/2026)

Đo trên Docker Compose của máy dev, chạy CPU. Các con số chỉ dùng để so sánh trước và sau trên cùng máy, không phải cam kết hiệu năng.

## 1. Checkpoint và calibration của demo

Không cần đổi gì. `.env` đã trỏ demo tới checkpoint LayerNorm 10/12:

- Checkpoint `fold_1/seed_42/best.pt`, SHA-256 `c1d42f62…`. Đây là fold HQTV, seed 42, lớp 18, `normalize_hidden_states: true`, và trùng với `CHECKPOINT_SHA256` trong `loso_runner.py`.
- Calibration `cal-449d92dca1ff` (global threshold). Scope của nó ghi đúng checkpoint, fold, seed và lớp trên; các speaker dev là PNV, THV và TLV.

M4 kiểm scope cho mọi lượt chạy, và mọi lượt chạy bên dưới đều báo `calibration.scope.status: verified`.

## 2. Giữ MFA chạy sẵn

**Nguyên nhân chậm.** Trước đây mỗi request gọi `mfa align` mới. Riêng phần căn chỉnh mất khoảng 30 s cho một câu 3 s; thêm `mfa version` (4,6 s) và thời gian nạp thư viện.

**Cách làm.** `apps/services/mfa_worker.py` là một tiến trình nạp mô hình âm học một lần và giữ lại.

- Nó lặp lại đúng hai lượt của `mfa align`:
  - lượt 1 với `final.alimdl`;
  - fMLLR theo speaker;
  - lượt 2 với `final.mdl`.
- Tham số giữ như MFA: beam 100 / 400 từ `m2_service.yaml`, `acoustic_scale` 0,083333, và cùng bước dọn TextGrid.
- M2 khởi động worker khi service khởi động. `align-mfa` gửi corpus sang worker qua `worker_url`.

**Độ khớp với `mfa align`** (40 câu tiếng Việt, 10 câu mỗi speaker, so ranh giới phone):

| So sánh | Ranh giới trùng | Lệch tối đa | Nhãn khác |
|---|---|---|---|
| `mfa align` với `mfa align` (2 lần chạy) | 99,0% | 40 ms | 1 |
| `mfa align` với worker | 99,2% | 40 ms | 1 |

MFA thêm dither vào MFCC, nên chính `mfa align` cũng không cho kết quả y hệt giữa hai lần chạy. Worker khớp với MFA ở mức MFA khớp với chính nó. Quyết định M4 trên hai bản ghi demo trùng hoàn toàn với lúc dùng `mfa align`: 38/38 và 537/537.

## 3. Chia audio dài theo câu

**Lý do.** M3 được train trên từng câu ngắn, nên một bản ghi 69 s là đầu vào ngoài phân bố train.

**Cách làm.**

1. M2 căn chỉnh cả bản ghi một lần.
2. M2 cắt ở giữa khoảng lặng giữa hai câu. Câu kết thúc ở `.`, `!` hoặc `?`.
3. M2 căn chỉnh lại từng câu như một mẫu riêng.
4. M3 chấm tất cả các câu trong một lần nạp model (`/v1/predict_batch`).
5. M4 phân tích từng câu.
6. Demo ghép kết quả theo trục thời gian của cả bản ghi.

Điểm cắt là giữa khoảng lặng, cố định từ đầu, không chỉnh theo dữ liệu.

**Chất lượng.** Đo trên bản ghi 69 s (16 câu của HQTV), so với nhãn L2-ARCTIC. Có 9 câu có gold, gồm 323 phone.

- HQTV là speaker bị giữ ra khỏi checkpoint này.
- Không tham số nào được chỉnh trên speaker này; đây chỉ là phép đo.

| Cách chạy | Bỏ phiếu trắng | Precision | Recall | F1 |
|---|---|---|---|---|
| Cả bản ghi (cũ) | 16,1% | 0,697 | 0,883 | 0,779 |
| Tự chia câu (mới) | 14,6% | 0,740 | 0,919 | 0,820 |
| Từng câu gửi riêng (tham chiếu) | 15,6% | 0,716 | 0,921 | 0,806 |

Chênh lệch F1 giữa tự chia câu và cả bản ghi là +0,04. Khoảng tin cậy bootstrap 95% theo câu là [−0,023; 0,157], tức là **chưa có ý nghĩa thống kê**, vì chỉ có 1 speaker và 9 câu.

Kết luận hợp lý là chia câu không làm kém đi và đưa đầu vào về đúng dạng M3 đã train. Chưa thể khẳng định nó tốt hơn.

Quyết định của bản tự chia trùng 479/537 phone với bản gửi từng câu riêng. Chúng không trùng hết vì điểm cắt khác nhau và dither của MFA.

## 4. Độ trễ đầu-cuối (giây)

| Bản ghi | Giai đoạn | M2 | M3 | M4 | Tổng |
|---|---|---|---|---|---|
| Câu ngắn (3 s) | Ban đầu | 36,7 | 15–19 | 0,5 | ~55 |
| Câu ngắn (3 s) | MFA chạy sẵn | 3,9–6,7 | 14–15 | 0,5–0,7 | ~19–22 |
| 69 s, 149 từ | Ban đầu (cả bản ghi) | 40,9 | 29 | 1,7 | ~72 |
| 69 s, 149 từ | MFA chạy sẵn, chưa chia câu | 9,6 | 29 | 1,7 | ~40 |
| 69 s, 149 từ | MFA chạy sẵn + chia 16 câu | 12,5 | 25,7 | 8,7 | ~47 |

- **Câu ngắn** nhanh hơn khoảng 2,5 lần. Phần lớn thời gian còn lại là M3: mỗi request nạp lại XLS-R, khoảng 12 s.
- **Bản ghi dài, chia câu** chậm hơn bản không chia khoảng 7 s. Nguyên nhân:
  - M2 căn chỉnh hai lần;
  - M4 được gọi 16 lần, khoảng 0,55 s mỗi lần.

  Nếu cần, có thể gọi M4 song song, hoặc giữ XLS-R nạp sẵn trong M3 như đã làm với MFA. Cả hai chưa làm.

## Giới hạn

- Câu được cắt theo dấu câu trong transcript. Chữ viết tắt có dấu chấm (ví dụ "Mr.") sẽ bị coi là hết câu.
- Nếu một câu không căn chỉnh được với đoạn audio của nó, request bị từ chối với `transcript_mismatch` và nêu câu đó.
- Chỉ đo trên một máy, một speaker và 2 bản ghi.
