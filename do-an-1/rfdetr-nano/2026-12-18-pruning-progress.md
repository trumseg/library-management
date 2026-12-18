# RF-DETR Nano — pruning 30% (18/12/2026)

Baseline: best v7, seed 20261016, step 250. Chấm 5 lớp bằng COCOeval trên 4.400 ảnh; PyTorch RTX 3090 FP32. Input gốc 384 × 384.

| Chỉ số | Baseline | Mục tiêu |
|---|---:|---:|
| Parameters | 30,161,468 | ≤ 21,113,027 |
| GFLOPs/ảnh đếm được | 15.939683904 | ≤ 11.157778733 |
| mAP50–95 | 51.4103769% | ≥ 48.3257543% |

## Kết quả kiểm chứng đến nay

- Cắt trực tiếp 4 block kết hợp FFN: giảm 31.38% Params / 36.02% GFLOPs; mAP50–95 0.0323% trên 4.400 ảnh. Loại.
- Thu hẹp đơn lẻ FFN ở L1, L2: giảm 1.31% Params / 1.43% GFLOPs; mAP50–95 49.1868%. Mức nén quá nhỏ so với mục tiêu.
- Nén FFN theo nấc kết hợp fine-tune có nhãn thật chưa đạt mục tiêu 30%. Ở giai đoạn được chọn của lượt 384, Params giảm 5.87%, GFLOPs giảm 6.44%, nhưng mAP giảm tương đối 12.61% trên 4.400 ảnh.
- Loại 12 nhóm query/proposal chỉ dùng khi train: Params giảm 11.0787% từ 30,161,468 còn 26,819,972. GFLOPs không đổi, tensor bbox và logits giống chính xác trên 300 ảnh đã kiểm tra.
- Hạ độ phân giải xuống 352 sau khi loại nhóm train-only: mAP50–95 46.8785% trên 300 ảnh validation, mốc 384 trên tập này là 48.4555%.
- Phân rã hạng thấp FFN và giảm resolution đạt các mốc tài nguyên 30%, nhưng cấu hình cắt trực tiếp tốt nhất chỉ đạt 29.9960% mAP50–95 trên 300 ảnh validation. Loại phương án nén trực tiếp.

Đang chạy thử nén từng nấc ở 352, có fine-tune ngắn bằng nhãn thật. Chưa dùng distillation. Kết luận trước khi có kết quả kiểm chứng trên 4.400 ảnh: **chưa đạt đồng thời cả ba mục tiêu**.

GFLOPs là phần phép toán đếm được của fvcore (1 FMA = 1 FLOP), với handler attention/sampler và hiệu chỉnh LayerNorm theo runtime. Không suy ra tốc độ Jetson từ số GFLOPs.
