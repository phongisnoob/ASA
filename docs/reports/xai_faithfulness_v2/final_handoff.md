# Bàn giao: XAI faithfulness v2

Bản soát cuối toàn nhánh, 2026-12-28. Số liệu lấy từ `results/xai_faithfulness_v2/`. Ngoặc vuông là khoảng t 95% theo người nói.

## A. Tóm tắt

**Chưa thể gọi là hoàn tất:** thí nghiệm thay âm (P1, P2 của Phase 2) còn bị chặn vì không có người nghe.

- IG phụ thuộc mạnh vào baseline và không ổn định trước nhiễu nhẹ. Không nên dùng một bản đồ IG đơn lẻ để giải thích vì sao âm bị chấm sai.
- Khi bỏ từng vùng, âm đích là vùng quan trọng nhất ở cả hai hệ. DirectMD còn giữ 3,11 trong 7,53 logit khoảng cách khi mọi âm thanh đã bị thay, phần lớn vì biết âm đích là âm gì.
- Nhiễu cả câu, vang và băng điện thoại (đều mô phỏng) làm cả hai hệ kém đi. Không tìm thấy bằng chứng học tắt qua nền, nhưng phép kiểm chỉ bắt được dấu hiệu rất mạnh.
- Bằng chứng XAI không giúp đủ để quyết định khi nào nên im lặng. Không nối gì vào M4.

## B. Nhánh

| | |
|---|---|
| Nhánh | `feat/xai-faithfulness-v2`, đã push lên `origin` ngày 2026-12-28; chưa merge, chưa mở PR |
| Tách từ | `feat/xai-faithfulness-audit` tại `dfc58af`; nhánh đó và `main` không bị sửa |
| Commit cuối của phần thí nghiệm | `c9418d9`; bản soát cuối là commit chứa file này |
| Thay đổi so với gốc | chỉ thêm file (gồm `.gitattributes`); ngoại lệ duy nhất là 3 dòng ở `.github/workflows/ci.yml` |
| Trong nhánh không có | âm thanh, trọng số, dữ liệu thô, khóa bí mật. Không đổi file phụ thuộc nào của các module |

## C. Trạng thái từng phần

| Phần | Phân loại | Ghi chú |
|---|---|---|
| Phase 0: đối chiếu bản cũ | VERIFIED | |
| Phase 1: độ tin cậy của IG | VERIFIED | qua cổng |
| Phase 2: thay âm (P1, P2) | **BLOCKED** | hai cổng đều trượt; cần người nghe |
| Phase 2: che dải tần (P3) | VERIFIED | đã chạy, nhưng không cho kết luận về đặc tính âm học |
| Phase 3: âm đích và ngữ cảnh | VERIFIED | qua cổng |
| Phase 4: nhiễu, vang, kênh | VERIFIED | biến đổi mô phỏng trên giọng thật |
| Phase 4: phòng, thiết bị thật; rò rỉ thiết bị | **BLOCKED** | không có dữ liệu hay nhãn thiết bị |
| Phase 5: chính sách im lặng | VERIFIED | không đạt tiêu chuẩn; với 7c19bf8 là sát ngưỡng, chưa kết luận được; test đã mở ở phase trước |
| Phase 5: code chính sách và câu phản hồi | SYNTHETIC-ONLY | chỉ có unit test; chưa có người học thử |
| Thêm âm, méo âm | NOT SUPPORTED | hai hệ không có nhãn này |

## D. Cũ và mới

| | v1 | v2 |
|---|---|---|
| Cache | khóa theo âm thanh, bỏ qua trọng số | khóa theo trọng số và mọi đầu vào |
| Baseline của IG | báo riêng im lặng | 4 baseline, có mức tham chiếu |
| Mốc so với "không học gì" | tỉ lệ thời lượng | mạng khởi tạo ngẫu nhiên, head học nhãn hoán vị |
| "Lời nói xa" | mọi lời nói ngoài âm đích | tách gần (≤ 100 ms) và xa |
| Khoảng tin cậy | theo câu | theo người nói, đổi dấu chính xác, Holm |
| Tương tác, Shapley | không có | đủ 16 liên minh |
| Kết luận từ L2-ARCTIC | như EpaDB | chỉ mô tả (4 người nói) |

## E. Công thức chính

`f` là logit, cao = nghi đọc sai.

| Đại lượng | Định nghĩa |
|---|---|
| IG | `(x − x') · ∫ ∇f(x' + α(x − x')) dα`, trên khung CNN. Sai số completeness = `|Σ IG − (f(x) − f(x'))|` |
| Khoảng cách | `v(S) = f_sai(S) − f_đúng(S)` khi chỉ giữ các vùng S |
| Mất khi bỏ A | `v(N) − v(N∖A)` |
| Tương tác | `[v(N) − v(N∖A)] − [v(N∖B) − v(N∖(A∪B))]`; dương = bổ trợ |
| Đổi AUC | AUC trong từng người nói, điều kiện trừ bản sạch |
| AUGRC | trung bình theo độ phủ của (số phán đoán sai được trả lời / tổng số âm); thấp là tốt |
| Kiểm định | trung bình mỗi người nói, đổi dấu chính xác hai phía, Holm trong từng phase |

Chi tiết: [Phase 1](phase_1_plan.md), [Phase 2](phase_2_plan.md), [Phase 3](phase_3_formula_audit.md), [Phase 4](phase_4_plan.md), [Phase 5](phase_5_plan.md).

## F. Kết quả chính (EpaDB, 10 người nói)

| Phép | Mẫu | DirectMD | 7c19bf8 |
|---|---|---|---|
| P1-H1 đổi baseline, trừ mức tham chiếu | 95 câu, 190 âm | 0,011 [−0,075; 0,097], p 0,79 | 0,035 [−0,039; 0,110], p 0,71 |
| P1-H2 biến đổi nhỏ, trừ mức tham chiếu | như trên | 0,271 [0,170; 0,372], p 0,014 | 0,247 [0,158; 0,336], p 0,014 |
| P1-H3 tập trung hơn mạng ngẫu nhiên | như trên | −0,187 [−0,259; −0,114], p 0,014 (**ngược dự đoán**) | 0,060 [−0,045; 0,165], p 0,71 |
| P1-H4 đổi seed trừ đổi nhãn | như trên | 0,313 [0,265; 0,361], p 0,014 | không áp dụng |
| P2-P3 dải đặc trưng trừ đối chứng | 95 câu, 190 âm | −0,92 [−1,25; −0,60], p 0,012 | −1,08 [−1,42; −0,73], p 0,012 |
| P3-H1 tương tác đích × ngữ cảnh | 150 câu, 300 âm | 1,95 [0,74; 3,15], p 0,008 | −0,05 [−0,97; 0,87], p 0,90 |
| P3-H2 đích trừ ngữ cảnh | như trên | 0,35 [−0,47; 1,17], p 0,70 | 1,24 [−0,14; 2,63], p 0,22 |
| P4 AUC bản sạch | 353 câu, 5.698 âm | 0,914 | 0,765 |
| P4 nhiễu 10 dB chỉ ở khoảng lặng | như trên | −0,003 [−0,010; 0,003], p 0,25 | −0,004 [−0,007; 0,000], p 0,10 |
| P4 nhiễu 10 dB cả câu | như trên | −0,013 [−0,021; −0,005], p 0,031 | −0,029 [−0,045; −0,014], p 0,016 |
| P4 vang 0,6 giây | như trên | −0,026 [−0,036; −0,017], p 0,016 | −0,051 [−0,074; −0,028], p 0,016 |
| P4 điện thoại | như trên | −0,005 [−0,009; −0,002], p 0,029 | −0,013 [−0,022; −0,003], p 0,031 |
| P5 thêm XAI, trừ khoảng cách tới ngưỡng | như trên | −0,0004 [−0,0007; −0,0000], p 0,070 | −0,0008 [−0,0014; −0,0002], p 0,059 |
| P5 thêm XAI, trừ khoảng cách qua 5 bản nhiễu | như trên | −0,0001 [−0,0006; 0,0005], p 0,78 | −0,0006 [−0,0009; −0,0003], p 0,008 |

p đã hiệu chỉnh Holm trong từng phase. 7c19bf8 không chấm được 2 trong 5.698 âm. L2-ARCTIC tiếng Việt (4 người nói) chỉ mô tả, xem từng báo cáo.

**Mốc bắt buộc đọc kèm AUC:** chỉ biết âm đích là âm gì đã đạt 0,851, cao hơn điểm thô của 7c19bf8. Chỉ so các ca cùng một âm: DirectMD 0,830 [0,803; 0,858], 7c19bf8 0,683 [0,658; 0,708].

## G. Lỗi tìm được ở lần soát cuối

Hai agent độc lập soát song song: một soát số liệu, một soát công thức và code. Đây là máy soát, không phải người.

| Mức | Lỗi | Xử lý |
|---|---|---|
| Cao | CI sẽ đỏ: 7 test Phase 5 cần scikit-learn, job `scripts-and-tools` không cài. Tái hiện trên bản clone sạch | Thêm bước cài vào job; test không bị bỏ qua |
| Vừa | Phase 4 quên báo một đối chứng trong kế hoạch: nhiễu ở khoảng lặng, giữ nguyên chuẩn hóa. 7c19bf8: −0,0045 [−0,0076; −0,0013], p Holm 0,035, nên "không có ý nghĩa" tùy cách chuẩn hóa | Thêm vào báo cáo, `exploratory.json` và bảng "được viết" |
| Vừa | Phase 3 quên nói H2 đổi theo cách điền, và tương tác của từng âm ở DirectMD không lặp lại trên L2-ARCTIC | Đã thêm |
| Vừa | Phase 5 viết "không có lợi ích" từ p = 0,78 | Sửa thành "không thấy bằng chứng có lợi" |
| Thấp | Hai số làm tròn sai (76% và −0,0008); 2 câu test, 3 câu dev bị loại mà không ghi lý do | Đã sửa |
| Thấp | Vài con số của reviewer ở Phase 2 không có artifact | Ghi rõ trong báo cáo |

**Soát công thức và code:** không có lỗi mức cao. Agent tính lại bằng code riêng và khớp: H1–H4 của Phase 1, che dải tần và P3, Shapley theo đủ 24 thứ tự, các phép thử chính của Phase 3, 4 và 5.

| Mức | Lỗi | Xử lý |
|---|---|---|
| Vừa | R06 chỉ được sửa ở Phase 1. Phase 2–5 vẫn dùng cách phủ quyết của v1 cho OP1/OP2 của 7c19bf8 | Ghi vào bốn báo cáo; tính lại ở `phase_5/veto_timing.json`. Bản sạch EpaDB: 7 quyết định đổi. P5 của 7c19bf8: p 0,059 → 0,065; chỉ sửa bản sạch thì 0,047 |
| Vừa | Tên bản ghi Phase 4 và 5 chỉ phụ thuộc ba file code, không gồm trọng số, dữ liệu, code chấm; checkout kiểu CRLF làm đổi tên | Sửa mô tả sai trong code; `.gitattributes` cố định LF. **Đổi model hay dữ liệu thì phải tự dời bản ghi cũ.** Không tìm thấy bản ghi cũ nào bị dùng nhầm |
| Vừa | Chạy lại `score` ở Phase 2 hoặc 3 xóa bản ghi cũ ngay từ đầu | Ghi ở mục K, chưa sửa code |
| Vừa | Dòng cuối bị cắt do sập làm Phase 4 và 5 không chạy tiếp được | Đã sửa, có test |
| Thấp | Phase 2–5 không có mã kiểm trọng số và tự tính lại như Phase 1 | Bù bằng lần chấm lại ở mục H |
| Thấp | `conditions.json` mô tả bản vang cũ | Đã sửa |

**Sổ rủi ro Phase 0, theo agent:** đã đóng R03, R04, R09, R10, R13, R18, R19. Đóng một phần R01, R02, R05, R06, R11, R14–R17, R20, R23, R24. Còn mở R07, R12, R21, R22. R08 là giới hạn của phát biểu v1.

Các lỗi trước đó nằm trong `phase_N_agent_review.md` của từng phase.

## H. Kiểm tra

| Bộ | Đạt | Hỏng | Bỏ qua | Ghi chú |
|---|---|---|---|---|
| `scripts/tests`, `tools/tests` (CPU, máy này) | 341 | 0 | 0 | 2 test đánh dấu hỏng có chủ ý (`xfail`): hành vi cũ của v1 (R01, R12) |
| `ruff check .`, `mypy` ở gốc | đạt | 0 | – | 125 file |
| `modules/m2`, `m3`, `m4` | – | – | – | không chạy lại: nhánh không sửa gì trong `modules/`; kết quả cũ ở Phase 0 |
| CI trên GitHub (Linux, Python 3.12), commit `41376e9` | 11 job | 0 | – | [lần chạy 52214068929](https://github.com/phongisnoob/ASA/actions/runs/52214068929) |

- **Chấm lại trên GPU** (`final_gpu_recheck.json`, RTX 3050, 2 câu mỗi phần): Phase 3, 4 và 5 trùng từng giá trị với bản ghi đã dùng trong báo cáo.
- **Chạy tiếp sau khi thiếu bản ghi cuối** (Phase 4): đủ bản ghi và trùng bản cũ.
- **Bảng và hình:** 5 file bảng và 15 hình sinh lại giống hệt; mọi mã băm trong manifest khớp.
- **Trích dẫn:** 25 mã arXiv và 14 DOI đều tồn tại và đúng tên bài. Nội dung từng bài không được đọc lại ở lần này.

## I. Thời gian và bộ nhớ

| Việc | GPU | Thời gian | VRAM cấp phát cao nhất |
|---|---|---|---|
| Phase 1, 10.800 bản đồ | L4 (Colab) | không ghi tổng | chưa đo |
| Phase 3, 420 âm | RTX 3050 4 GB | 3,70 giây mỗi âm | 1,46 GiB |
| Phase 4, 953 câu | RTX 3050 | 2.038 giây | 1,84 GiB |
| Phase 4, nhiễu cục bộ; chấm lại vang | RTX 3050 | 297; 171 giây | chưa đo |
| Phase 5, 693 câu | RTX 3050 | 1.021 giây | 1,40 GiB |

VRAM đo ở lần chấm lại vài câu, nên câu dài hơn có thể cần nhiều hơn; bộ nhớ mà PyTorch giữ lên tới 2,54 GiB. RAM tiến trình cao nhất 2,93 GiB. Phase 4 chấm mỗi lần 8 bản âm thanh. File trung gian của Phase 1–5 khoảng 1,8 GB, phần lớn là của giám khảo Phase 2. **Hết bộ nhớ GPU:** chưa thử.

## J. Được và không được viết

| Được viết | Không được viết |
|---|---|
| Bản đồ IG đổi nhiều khi đổi baseline hay thêm nhiễu nhẹ | IG cho biết vì sao âm bị chấm sai |
| Bỏ âm đích làm mất khoảng cách nhiều nhất trong bốn vùng | Hệ chỉ nghe âm đích; ngữ cảnh gây ra phán đoán |
| Với biến đổi mô phỏng, AUC giảm 0,005–0,051 ở ba điều kiện | Hệ bền hay không bền ở lớp học, điện thoại thật |
| Không tìm thấy bằng chứng học tắt qua nền trong từng người nói | Hai hệ không học tắt |
| Đặc trưng XAI đã thử không đạt tiêu chuẩn đặt trước | XAI vô ích cho MDD |
| Kết quả cho người nói mới, câu quen (97% lời dev trùng test) | Kết quả cho câu mới |
| – | Đã kiểm chứng counterfactual ngữ âm |
| – | Có người nghe hay người học đã đánh giá |

## K. Lệnh chạy lại

Cần dữ liệu và trọng số không nằm trong git, liệt kê trong [phase_0_reproducibility.md](phase_0_reproducibility.md). Môi trường đã dùng: Windows, Python 3.14.4, torch 2.11.0+cu128, transformers 4.57.6, numpy 2.5.2, scipy 1.18.1, scikit-learn 1.10.0, matplotlib 3.11.2, captum 0.9.0, praat-parselmouth 0.4.7. Trên Linux chỉ Phase 1 đã chạy (Colab); với các phase khác, mới có unit test chạy trên Linux (CI).

Chạy từ thư mục gốc của nhánh. Thay hai đường dẫn cho đúng máy.

```powershell
$py = "D:/Project/ASA-platform/.venv-xai/Scripts/python.exe"; $root = "D:/Project/ASA-platform"
```

Phase 1, theo thứ tự `heads`, `maps`, `faith`, `recheck`, `aggregate`:

```powershell
foreach ($s in "heads","maps","faith","recheck","aggregate") { & $py -m scripts.xai_v2.phase1_run $s --data-root $root; if ($LASTEXITCODE) { break } }
```

Phase 2, che dải tần:

```powershell
foreach ($s in "design","score","aggregate") { & $py -m scripts.xai_v2.phase2_bands $s --data-root $root; if ($LASTEXITCODE) { break } }
```

Phase 3:

```powershell
foreach ($s in "plan","score","aggregate") { & $py -m scripts.xai_v2.phase3_run $s --data-root $root; if ($LASTEXITCODE) { break } }
```

Phase 4:

```powershell
foreach ($s in "phase4_splits","phase4_run score","phase4_run local","phase4_reverb","phase4_run aggregate","phase4_probes","phase4_exploratory") { $m, $a = $s -split " "; & $py -m "scripts.xai_v2.$m" @($a | Where-Object { $_ }) --data-root $root; if ($LASTEXITCODE) { break } }
```

Phase 5:

```powershell
foreach ($s in "score","aggregate") { & $py -m scripts.xai_v2.phase5_selective $s --data-root $root; if ($LASTEXITCODE) { break } }
```

Bảng, hình và manifest, không cần GPU:

```powershell
& $py -m scripts.xai_v2.phase1_report; & $py -m scripts.xai_v2.phase2_report; & $py -m scripts.xai_v2.phase345_report 3 4 5
```

Test:

```powershell
& $py -m pytest scripts/tests -q
```

Các lệnh `aggregate` và báo cáo **ghi đè** file trong `results/`. `phase2_bands score` và `phase3_run score` **xóa bản ghi cũ trước khi chấm**: sao lưu `.tmp/xai_v2` trước. Phase 1, 4 và 5 chạy tiếp phần còn thiếu. Lệnh của giám khảo Phase 2 nằm ở đầu `phase2_entrance.py` và `phase2_splice.py`.

## L. Chưa làm

| Việc | Lý do |
|---|---|
| Thay âm (P1, P2) | cần người nghe |
| Phòng, điện thoại, micro thật | cần ghi âm mới hoặc bộ RIR |
| Rò rỉ thiết bị | dữ liệu không có nhãn thiết bị |
| Câu mới, học tắt giữa người nói | cần bộ dữ liệu khác, nhiều người hơn |
| Thử chính sách và câu phản hồi với người học | cần người học và giáo viên |
| Nối chính sách vào M4 | không đạt tiêu chuẩn; còn thiếu phần đổi `substitution`/`deletion` thành `error` |
| Sao lưu đầu vào ngoài git (R22) | cần bạn chọn nơi lưu |
