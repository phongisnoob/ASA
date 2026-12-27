# Phase 5: bảng số

Sinh bằng `python -m scripts.xai_v2.phase345_report 5`.

## AUGRC (thấp hơn là tốt hơn)

| Hệ | So sánh | Trung bình [KTC 95%] |
| --- | --- | --- |
| DirectMDHead | stability_minus_margin | -0.0001 [-0.0002; -0.0000] |
| DirectMDHead | stability_minus_mean_margin | 0.0002 [-0.0003; 0.0006] |
| DirectMDHead | evidence_minus_margin | -0.0002 [-0.0006; 0.0002] |
| DirectMDHead | evidence_minus_mean_margin | 0.0001 [-0.0005; 0.0006] |
| DirectMDHead | all_minus_margin | -0.0004 [-0.0007; -0.0000] |
| DirectMDHead | all_minus_mean_margin | -0.0001 [-0.0006; 0.0005] |
| DirectMDHead | AUGRC margin | 0.0231 [0.0167; 0.0295] |
| DirectMDHead | AUGRC mean_margin | 0.0228 [0.0164; 0.0292] |
| DirectMDHead | AUGRC stability | 0.0230 [0.0167; 0.0293] |
| DirectMDHead | AUGRC evidence | 0.0229 [0.0162; 0.0295] |
| DirectMDHead | AUGRC all | 0.0227 [0.0162; 0.0293] |
| 7c19bf8 | stability_minus_margin | -0.0002 [-0.0005; 0.0002] |
| 7c19bf8 | stability_minus_mean_margin | 0.0001 [-0.0002; 0.0003] |
| 7c19bf8 | evidence_minus_margin | -0.0007 [-0.0011; -0.0003] |
| 7c19bf8 | evidence_minus_mean_margin | -0.0004 [-0.0007; -0.0001] |
| 7c19bf8 | all_minus_margin | -0.0008 [-0.0014; -0.0002] |
| 7c19bf8 | all_minus_mean_margin | -0.0006 [-0.0009; -0.0003] |
| 7c19bf8 | AUGRC margin | 0.0328 [0.0252; 0.0404] |
| 7c19bf8 | AUGRC mean_margin | 0.0325 [0.0251; 0.0400] |
| 7c19bf8 | AUGRC stability | 0.0326 [0.0250; 0.0402] |
| 7c19bf8 | AUGRC evidence | 0.0321 [0.0248; 0.0394] |
| 7c19bf8 | AUGRC all | 0.0320 [0.0246; 0.0393] |


## Chính sách, ngưỡng đặt trên dev (%)

| Hệ | Chính sách | Độ phủ | Sai trong số đã trả lời | Recall lỗi | Recall trong số đã trả lời | FRR | FRR trong số đã trả lời | Cảnh báo / 100 âm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DirectMDHead | no_abstention | 100.0 | 11.5 | 73.4 | 73.4 | 8.0 | 8.0 | 20.1 |
| DirectMDHead | margin@0.9 | 92.0 | 8.0 | 52.2 | 66.2 | 3.0 | 3.2 | 12.1 |
| DirectMDHead | margin@0.8 | 84.2 | 6.3 | 21.9 | 45.2 | 0.6 | 0.7 | 4.8 |
| DirectMDHead | margin@0.7 | 75.6 | 4.8 | 11.0 | 35.7 | 0.3 | 0.3 | 2.4 |
| DirectMDHead | mean_margin@0.9 | 91.9 | 8.1 | 51.9 | 65.9 | 3.1 | 3.2 | 12.0 |
| DirectMDHead | mean_margin@0.8 | 83.7 | 6.0 | 22.3 | 46.4 | 0.6 | 0.7 | 4.7 |
| DirectMDHead | mean_margin@0.7 | 75.3 | 4.8 | 9.8 | 33.2 | 0.2 | 0.2 | 2.0 |
| DirectMDHead | stability@0.9 | 92.1 | 8.0 | 52.6 | 66.3 | 3.0 | 3.1 | 12.1 |
| DirectMDHead | stability@0.8 | 84.2 | 6.1 | 25.4 | 50.6 | 0.8 | 0.9 | 5.5 |
| DirectMDHead | stability@0.7 | 75.5 | 4.9 | 9.9 | 32.6 | 0.2 | 0.3 | 2.1 |
| DirectMDHead | evidence@0.9 | 92.0 | 8.0 | 52.2 | 66.2 | 2.9 | 3.1 | 12.0 |
| DirectMDHead | evidence@0.8 | 84.3 | 6.3 | 22.9 | 46.1 | 0.7 | 0.7 | 5.0 |
| DirectMDHead | evidence@0.7 | 75.2 | 4.7 | 11.1 | 37.0 | 0.2 | 0.3 | 2.4 |
| DirectMDHead | all@0.9 | 91.9 | 8.0 | 51.7 | 65.9 | 3.0 | 3.1 | 11.9 |
| DirectMDHead | all@0.8 | 84.1 | 6.0 | 25.4 | 50.9 | 0.8 | 0.9 | 5.5 |
| DirectMDHead | all@0.7 | 75.4 | 4.7 | 10.0 | 33.8 | 0.2 | 0.3 | 2.2 |
| 7c19bf8 | no_abstention | 100.0 | 14.9 | 46.8 | 46.8 | 6.3 | 6.3 | 13.7 |
| 7c19bf8 | margin@0.9 | 90.9 | 11.2 | 37.1 | 48.0 | 3.3 | 3.6 | 9.5 |
| 7c19bf8 | margin@0.8 | 81.6 | 8.6 | 13.0 | 28.3 | 1.1 | 1.2 | 3.2 |
| 7c19bf8 | margin@0.7 | 72.4 | 6.2 | 1.4 | 5.8 | 0.2 | 0.2 | 0.4 |
| 7c19bf8 | mean_margin@0.9 | 91.3 | 11.3 | 37.9 | 48.1 | 3.5 | 3.8 | 9.8 |
| 7c19bf8 | mean_margin@0.8 | 81.5 | 8.4 | 14.4 | 30.9 | 1.1 | 1.2 | 3.5 |
| 7c19bf8 | mean_margin@0.7 | 71.7 | 6.2 | 2.2 | 8.9 | 0.2 | 0.2 | 0.6 |
| 7c19bf8 | stability@0.9 | 91.0 | 11.4 | 36.1 | 47.2 | 3.6 | 3.9 | 9.5 |
| 7c19bf8 | stability@0.8 | 81.6 | 8.6 | 15.6 | 32.7 | 1.2 | 1.4 | 3.8 |
| 7c19bf8 | stability@0.7 | 72.1 | 6.2 | 1.3 | 4.9 | 0.2 | 0.2 | 0.4 |
| 7c19bf8 | evidence@0.9 | 91.0 | 11.2 | 37.6 | 48.5 | 3.4 | 3.6 | 9.7 |
| 7c19bf8 | evidence@0.8 | 82.0 | 8.5 | 16.9 | 34.8 | 1.3 | 1.5 | 4.1 |
| 7c19bf8 | evidence@0.7 | 72.4 | 6.0 | 1.2 | 4.9 | 0.1 | 0.1 | 0.3 |
| 7c19bf8 | all@0.9 | 90.9 | 11.1 | 37.8 | 49.1 | 3.6 | 3.8 | 9.8 |
| 7c19bf8 | all@0.8 | 81.3 | 7.9 | 19.0 | 39.2 | 1.2 | 1.3 | 4.4 |
| 7c19bf8 | all@0.7 | 72.1 | 5.9 | 1.4 | 5.7 | 0.1 | 0.1 | 0.3 |

