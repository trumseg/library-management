# Đối chiếu Nano v7, bản cắt Nano và RF-DETR Pico PE-Core-T

## Cách thực hiện

1. Giữ Nano v7 seed 20261016, best step 250 làm mốc. Giữ đúng danh sách 4.400 ảnh và COCO category IDs 1, 3, 4, 72, 77. Chấm theo COCOeval, maxDets [1,10,100] và cùng ngưỡng thu thập 0,0. Bỏ 300 validation và 300 test của dự án khỏi danh sách chấm này như giao thức v7.
2. Tạo venv Python 3.12 riêng. Dùng RF-DETR 1.13.2, rf-detr-plus 1.3.1, timm 1.0.32 và PyTorch 2.7.1+cu128. Venv Pico tái sử dụng PyTorch CUDA đã cài và cài RF-DETR mới riêng. Lần thử Python 3.13 không tải được PyTorch đã build cho 3.12, nên chuyển về 3.12. Venv huấn luyện Nano không bị sửa.
3. Nạp checkpoint COCO Pico chính thức, SHA-256 `70cf9d5401577b8d729a9984d71fc11cdbde97696c701c905e703fafcc8c4060`. Xác nhận PE-Core-T, ảnh 560×560, patch 20×20, decoder 3 lớp, 200 query, shape bbox [1,200,4] và logits [1,200,91]. Pico là đối chứng kiến trúc khác. Checkpoint Nano v7 đã fine-tune 5 lớp, checkpoint Pico dùng trọng số COCO công bố. Không fine-tune và không distill trong lượt này.
4. Đếm Params từ tensor thật. Đếm forward batch 1 với fvcore, 1 FMA = 1 FLOP, handler SDPA/grid sampler và hiệu chỉnh LayerNorm theo số lần gọi. Số GFLOPs là phần đếm được. Các toán tử chưa tính đầy đủ gồm RoPE elementwise, softmax, GELU, SiLU và TopK. Chấm trên RTX 3090 FP32, TF32 tắt, map đúng COCO ID trước hậu xử lý.

## Kết quả cùng 4.400 ảnh

| Bản | Params | GFLOPs/ảnh | mAP50–95 |
|---|---:|---:|---:|
| Nano v7, 384×384 | 30.161.468 | 15,9397 | 51,4104% |
| Bản cắt Nano, 352×352, Q300 | 20.913.284 | 10,3679 | 43,0404% |
| Cùng bản cắt, 352×352, Q200 | 20.887.284 | 9,9751 | 42,9401% |
| Pico COCO, 560×560, Q200 | 8.435.170 | 6,4519 | 45,8460% |

Pico giảm **72,03% Params**, **59,52% GFLOPs**, tụt **10,82% mAP tương đối**. Pico hơn Nano cắt Q300 **2,8055 điểm**, nhưng còn thiếu **2,9939 điểm** để chạm ngưỡng 48,8399%. Dùng điểm COCO 80 lớp từ tài liệu thay cho kết quả 5 lớp sẽ thay đổi giao thức so sánh.

| Lớp | Nano v7 AP50–95 | Pico AP50–95 | Pico − v7 (điểm %) |
|---|---:|---:|---:|
| person | 56,16% | 52,27% | -3,89 |
| car | 42,43% | 37,04% | -5,38 |
| motorcycle | 47,79% | 41,81% | -5,98 |
| tv | 68,24% | 62,94% | -5,31 |
| cell phone | 42,44% | 35,18% | -7,26 |

## Vì sao hai hướng cho kết quả khác nhau

Cách học Pico áp dụng lên Nano trước đây chỉ giảm từ 300 xuống 200 query. Nó giảm thêm 0,3928 GFLOPs của cấu hình cắt và mất thêm 0,1004 điểm mAP. Các khối ViT đã bị thu hẹp trong cả hai bản. Pico chính thức đổi hẳn backbone pretrained sang PE-Core-T, đồng thời dùng lưới patch 28×28 và decoder 3 lớp. Nano 352 dùng lưới 22×22 và 2 lớp decoder. Vì backbone, độ phân giải, decoder và lịch sử huấn luyện cùng thay đổi, phép thử chỉ xác nhận hiệu quả của cả cấu hình, chưa xác định bao nhiêu AP đến từ riêng backbone hay riêng việc tăng resolution. [Kiến trúc Pico do Roboflow công bố](https://roboflow.com/blog/rf-detr-atto-detects-objects#what-changes-between-atto-femto-and-pico).
