# Đồ án 1 · RF-DETR Nano 5 lớp trên RTX 3090

## 1. Bộ dữ liệu COCO đã lọc và chốt

Dataset chính thức trên lab là `/home/edabk/hieu/data/coco5_expanded_16k_valid1k_test1k/`.

| Tập | Số ảnh | Cách chọn |
|---|---:|---|
| Train | 16.000 | Từ COCO train2017, giữ 8.000 ảnh mốc và bổ sung ảnh, ưu tiên xe máy và ô tô nhỏ. |
| Validation | 1.000 | Từ phần train2017 dành riêng cho đánh giá, ưu tiên lớp hiếm và vật nhỏ. Đã loại ảnh validation khỏi cả hai pool train. |
| Test nội bộ | 1.000 | Giữ 300 ảnh COCO val2017 cũ, thêm 700 ảnh train2017 chưa dùng. Phần tăng chủ yếu là người và ô tô. |

Giữ tất cả annotation của năm lớp mục tiêu trên mỗi ảnh được chọn theo ID COCO person 1, car 3, motorcycle 4, tv 72, cell phone 77. Kiểm tra ảnh, bbox, trùng ID và trùng nội dung RGB giữa các tập. Dataset có `dataset_summary.json`, `selection_manifest.json`, `test_additions.jsonl` và `_annotations.coco.json` cho mỗi tập. Test 1.000 ảnh chưa chấm. Tập đối chiếu lịch sử 4.400 ảnh khác tập test nội bộ và giữ nguyên.

## 2. Mô hình fine-tune

Dùng Nano V7 5 lớp đạt 51,4104% trên 4.400 ảnh làm checkpoint khởi tạo. V9 mở block ViT cuối L11 và đầu dự đoán bbox, tổng 1.907.844 tham số được cập nhật. Các block ViT khác, neck, proposal, decoder và đầu phân lớp giữ cố định. Dùng nhãn thật và loss phát hiện RF-DETR. RTX 3090, RF-DETR 1.11.2, đầu vào 384×384, BF16, batch 2, tích lũy 4, AdamW, seed 20261016, warm-up 1.000 bước. LR đỉnh L11 là 2e-6 và đầu bbox là 2e-5. Train đủ 2.000 bước và đi qua 16.000 ảnh khác nhau. Chọn best ở bước 1.500 trên validation.

Bản V9 chạy một lượt FP32 đạt 51,2668% mAP50–95. So với trước fine-tune V7, xe máy giảm 0,559 điểm, TV giảm 0,281 điểm và AP vật nhỏ giảm 0,206 điểm. Người và ô tô tăng 0,104 và 0,047 điểm. Fine-tune đơn thuần chưa nâng mAP.

Checkpoint bàn giao tại `/home/edabk/hieu/reports/rfdetr_nano/doan1_accuracy_speed/20261222_102148/model/nano_v9_finetuned.pth`. Cấu hình suy luận ở `model/inference_config.json`. SHA-256 checkpoint là `34a86a344a1745a15d9db52e271c87aba9cf6980314a740e7dfbf2a43fd1a633`.

## 3. Tối ưu suy luận và kết quả

Suy luận ảnh gốc và ảnh lật ngang trong cùng batch hai ảnh. Đổi tọa độ hộp ảnh lật về ảnh gốc. Với mỗi hộp gốc, tìm hộp cùng lớp từ ảnh lật có IoU cao nhất. Nếu IoU ≥0,55, lấy trung bình tọa độ theo confidence của hai hộp và giữ nguyên điểm, nhãn, số lượng dự đoán của nhánh gốc. Chọn quy tắc trên validation 1.000 ảnh. Sau đó so FP16 và BF16 trên validation, chọn BF16 vì probe nhanh hơn và đạt điều kiện validation đã đặt. Trọng số V9 giữ nguyên ở bước tối ưu này.

| Cấu hình trên RTX 3090 | mAP50–95, 4.400 ảnh | mAP50 | AP vật nhỏ | Forward p50/p95 | Pipeline p50/p95 | Ảnh/s |
|---|---:|---:|---:|---:|---:|---:|
| Nano COCO pretrained FP32 | 51,3344% | 74,1823% | 26,6156% | 6,48/6,55 ms | 11,28/12,60 ms | 88,69 |
| V9 fine-tune FP32 một lượt | 51,2668% | 73,9012% | 26,3380% | 6,50/6,58 ms | 10,05/10,67 ms | 99,43 |
| V9 ảnh gốc + lật, FP32 | 51,6160% | 73,7946% | 27,5627% | 9,34/9,42 ms | 12,72/13,31 ms | 78,54 |
| **V9 ảnh gốc + lật, BF16** | **51,6126%** | 73,5775% | **27,2736%** | **5,33/5,48 ms** | **10,87/12,28 ms** | **92,07** |

| AP50–95 từng lớp | Pretrained | V7 | V9 một lượt | V9 tối ưu BF16 |
|---|---:|---:|---:|---:|
| Người | 56,1486% | 56,1571% | 56,2614% | 56,6129% |
| Ô tô | 42,5297% | 42,4261% | 42,4729% | 42,9202% |
| Xe máy | 47,6767% | 47,7908% | 47,2321% | 47,2026% |
| TV | 68,0953% | 68,2424% | 67,9614% | 68,3616% |
| Điện thoại | 42,2219% | 42,4355% | 42,4059% | 42,9659% |

Độ chính xác chấm bằng COCOeval bbox, chính xác cùng 4.400 ảnh và 5 COCO ID, maxDets [1,10,100], thu điểm >0, batch suy luận theo cấu hình. Tốc độ dùng cùng 32 ảnh, batch một ảnh nguồn, ba lượt × 300, warm-up 50 mỗi lượt. Phương án lật đưa hai phiên bản của một ảnh qua GPU cùng lúc. Forward dùng CUDA Events và đầu vào có sẵn trên GPU. Pipeline tính từ đọc JPEG đến tạo dự đoán trong bộ nhớ. TensorRT và Jetson chưa đo.

**Kết luận.** So pretrained, phương án V9 tối ưu BF16 tăng 0,2782 điểm mAP50–95, giảm 3,60% độ trễ pipeline p50 và tăng 3,81% throughput. So cùng V9 chưa tối ưu, mAP50–95 tăng 0,3459 điểm, đổi lại pipeline chậm thêm 0,82 ms. AP xe máy vẫn thấp hơn cả pretrained và V7, mAP50 cũng giảm so pretrained. Dùng phương án BF16 cho kết quả tối ưu mAP tổng trên RTX 3090. V7 vẫn là đối chứng nếu yêu cầu giữ AP đầy đủ từng lớp. Chưa chấm test nội bộ, chưa đo Jetson.

**Nguồn số liệu.** `decision.json`, `amp_decision.json`, `speed.json`, `speed_amp.json`, `v7_v9_comparison.csv`, log và cấu hình trong run lab `/home/edabk/hieu/reports/rfdetr_nano/doan1_accuracy_speed/20261222_102148/`.
