# RF-DETR Nano V9 · Mở block ViT cuối

Run lab: `/home/edabk/hieu/reports/rfdetr_nano/train_v9_vit_tail/20261222_100559/`. Dữ liệu chính thức: `/home/edabk/hieu/data/coco5_expanded_16k_valid1k_test1k/`. Tập test nội bộ không dùng.

## Baseline đo trước khi fine-tune

V7 chạy lại trên RTX 3090 với PyTorch FP32, TF32 tắt, batch 1, đầu vào 384×384 và cùng COCOeval. Kết quả trùng mốc đã lưu, 51,4104% mAP50–95 trên 4.400 ảnh và 44,6051% trên validation 1.000. Pretrained đo ở lượt trước đạt 51,3344% trên cùng 4.400 ảnh. V7 hơn pretrained 0,076 điểm mAP tổng, nhưng AP50–95 ô tô giảm 0,104 điểm và AP xe máy nhỏ giảm 0,560 điểm. Quyết định trước khi train là xuất phát từ V7, thử sửa phần đặc trưng và định vị thay cho lặp lại cấu hình mở decoder cuối của V8.

## Fine-tune và kết quả

Chỉ cập nhật block ViT cuối L11 và đầu bbox, tổng 1.907.844 trên 30.161.468 tham số. Giá trị LR đỉnh xác nhận trong log là 2e-6 và 2e-5. Batch 2, accumulation 4, BF16, 2.000 bước, warm-up 1.000, seed 20261016. Run đã thấy đủ 16.000 ảnh khác nhau. Checkpoint best ở bước 1.500, native validation 45,1526%, chấm lại COCOeval đạt 44,5797% trên 1.000 ảnh.

| Chỉ số trên 4.400 ảnh | V7 | V9 | Δ điểm phần trăm |
|---|---:|---:|---:|
| mAP50–95 | 51,4104% | 51,2668% | −0,1436 |
| mAP50 | 73,9834% | 73,9012% | −0,0822 |
| AP75 | 55,3942% | 55,0225% | −0,3717 |
| AP vật nhỏ | 26,5436% | 26,3380% | −0,2056 |
| Người | 56,1571% | 56,2614% | +0,1043 |
| Ô tô | 42,4261% | 42,4729% | +0,0468 |
| Xe máy | 47,7908% | 47,2321% | −0,5587 |
| TV | 68,2424% | 67,9614% | −0,2809 |
| Điện thoại | 42,4355% | 42,4059% | −0,0295 |

AP của ô tô nhỏ tăng 0,123 điểm, AP xe máy nhỏ giảm 0,192 điểm. Kết quả chưa qua điều kiện tăng mAP và giữ đủ 5 lớp. Giữ V7 làm bản chính.

Forward RTX 3090 đo riêng khi không có tác vụ GPU khác tại thời điểm bắt đầu. Cả hai dùng cùng 32 ảnh, CUDA Events, 50 lượt warm-up, 300 lượt đo × 3, FP32 batch 1. V7 p50/p95 6,43/6,49 ms, V9 6,45/6,52 ms. Cả hai có cùng kiến trúc và số tham số. Không dùng số này suy tốc độ Jetson.

Bằng chứng trên lab: `baseline.json`, `plan.json`, `comparison.csv`, `speed_v7.json`, `speed_v9.json`, `train/train.log`, `train/checkpoint_best_total.pth` và `evidence_SHA256SUMS`.
