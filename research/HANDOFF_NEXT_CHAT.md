# Bàn giao

Branch: `research/asa-unified-pronunciation-assessment`. Commit nội dung giai đoạn 3: `88bce5ae3e1134517aaa0e2df15025158e10dfe9`. H6: `19b21a4`. Giai đoạn 2.5: `b64ea0e`. Giai đoạn 2: `f7e5918`. Giai đoạn 1: `f1dfbb1`.

## Trạng thái

| Hạng mục | Trạng thái |
|---|---|
| H5, báo oan theo từng người học | **NO-GO** ngày 2026-12-31 |
| H6, ảnh hưởng của nhãn tham chiếu | **NO-GO** ngày 2026-12-31 |
| Gán nhãn HANU (giai đoạn 3) | **NO-GO** ngày 2026-12-31, có điều kiện mở lại |
| Hướng đang được duyệt | **Không có** |
| Protocol gán nhãn V2 | Bản nháp, **chưa duyệt, chưa áp dụng** |
| Train, suy luận, gán nhãn, mở nhãn HANU-Test | Chưa làm |

## Vì sao dừng ở HANU

- Có lời khẳng định đồng thuận trong README của dữ liệu, chưa có văn bản.
- Với hai người gán, kết luận chỉ đúng cho hai người đó.
- 10 câu chỉ có khoảng 23 âm tắc cuối, quá ít cho câu hỏi đáng quan tâm nhất.
- Người Việt nói tiếng Anh đã có dữ liệu gán nhãn từ 2017.

Đọc: [quyết định](phase3_hanu/GO_NO_GO_DECISION.md), rồi [báo cáo chính](phase3_hanu/PHASE3_MASTER_REPORT.md). H5 và H6: [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md).

## Việc cần con người

1. Xin mẫu đồng thuận và văn bản thỏa thuận từ bên cung cấp HANU. Hỏi trường về xét đạo đức.
2. Mượn toàn văn V.E Corpus (Dang và Dang Thi 2017) và Luong 2026.
3. Quyết định có xét riêng nghiên cứu nhỏ trên dữ liệu công khai không ([hướng D](phase3_hanu/RESEARCH_DIRECTION_COMPARISON.md)).
4. Cho phép tải một file của speechocean762, nếu cần. Lead khuyến nghị chưa cần.

## Đừng làm lại

- Không dùng hai bản hướng dẫn gán nhãn cũ.
- Không gọi P1S01–P1S20 là "chưa từng thấy".
- Không viết "đầu tiên" cho dữ liệu người Việt.

## Chạy lại

```
python research/phase3_hanu/analysis/annotation_design.py OUT.json
python research/phase3_hanu/analysis/final_consonants.py L2_ARCTIC_FOLDER OUT.json
pytest research/phase3_hanu/analysis
```

Cần numpy, scipy. Script thứ hai cần L2-ARCTIC (công khai). H6 và 2.5: mục 8 của [H6_GO_NO_GO.md](h6/H6_GO_NO_GO.md).

## Prompt gợi ý cho chat sau

> Tiếp tục branch `research/asa-unified-pronunciation-assessment` của repo ASA. Đọc `research/HANDOFF_NEXT_CHAT.md` và `research/phase3_hanu/GO_NO_GO_DECISION.md`. Tôi chọn: [ghi hướng, hoặc giấy tờ đã có]. Cố bác bỏ nó trước. Giữ mọi điều cấm của giai đoạn 3: không train, không suy luận, không gán nhãn, không mở HANU-Test, không tải dữ liệu, trừ khi tôi cho phép rõ ràng.
