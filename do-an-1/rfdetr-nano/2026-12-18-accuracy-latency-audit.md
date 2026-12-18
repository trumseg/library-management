# Rà soát độ chính xác và độ trễ trước fine-tune

Baseline V7 seed 20261016, best step 250. Đánh giá 5 lớp trên đúng 4.400 ảnh COCO đã sử dụng trước đó, COCOeval maxDets [1,10,100], ngưỡng thu thập 0,0. Hai lượt 384/352 của V7 dùng cùng trọng số. Hai lượt 384/352 của bản cắt cũng dùng cùng trọng số nội suy, hệ số 0,75 chọn trên 300 validation.

| Mô hình | Params | GFLOPs/ảnh | mAP50–95 | Forward CUDA p50/p95 (ms) | Pipeline p50 (ms) |
|---|---:|---:|---:|---:|---:|
| V7 384 | 30.161.468 | 15,9397 | 51,4104% | 6,44 / 6,52 | 10,08 |
| V7 352, trọng số giữ nguyên | 30.161.468 | 13,4062 | 48,8495% | 5,12 / 5,18 | 8,65 |
| Bản cắt 352, alpha 0,75 | 20.913.284 | 10,3679 | 43,0404% | 4,75 / 4,82 | 8,24 |
| Cùng bản cắt ở 384 | 20.913.284 | 12,2926 | 44,6035% | 5,96 / 6,02 | 9,54 |

Đo tốc độ trên RTX 3090, PyTorch FP32, TF32 tắt, batch 1. Forward nhận tensor trên GPU, CUDA Events, 50 warm-up và 200 lần đo mỗi lượt, lặp 3. Bảng ghi trung vị giữa ba lượt. Pipeline bắt đầu từ đọc JPEG và kết thúc khi đã tạo kết quả COCO trong bộ nhớ. Benchmark chưa đo vẽ/ghi ảnh, ONNX, TensorRT hoặc Jetson. GFLOPs dùng preset fvcore nhất quán (1 FMA = 1 FLOP), có handler attention/sampler và hiệu chỉnh LayerNorm theo số lần gọi.

## Vì sao AP giảm

Chỉ giảm từ 384 xuống 352, V7 mất **2,5608 điểm** mAP, tương đương **4,98%**. Tại cùng 352, bản cắt mất tiếp **5,8091 điểm** so với V7. Đưa bản cắt trở lại 384 lấy lại **1,5631 điểm**, nhưng vẫn hụt **6,8069 điểm** so với V7 ở 384 và chỉ giảm **22,88% GFLOPs**. Vì vậy chất lượng mất do cả độ phân giải và cắt backbone.

| Chỉ số trên 4.400 ảnh | V7 384 | V7 352 | Bản cắt 352 |
|---|---:|---:|---:|
| AP50 | 73,98% | 70,89% | 63,44% |
| AP75 | 55,39% | 52,11% | 45,77% |
| AR@100 | 65,29% | 63,23% | 59,73% |
| AP vật nhỏ | 26,54% | 22,58% | 15,25% |
| AP vật vừa | 59,83% | 56,96% | 51,59% |
| AP vật lớn | 80,43% | 79,82% | 73,66% |

| Lớp | AP50–95 V7 384 | AP50–95 V7 352 | AP50–95 bản cắt 352 |
|---|---:|---:|---:|
| Người | 56,16% | 54,30% | 48,92% |
| Ô tô | 42,43% | 40,02% | 33,35% |
| Xe máy | 47,79% | 45,38% | 36,77% |
| TV | 68,24% | 66,11% | 60,00% |
| Điện thoại | 42,44% | 38,44% | 36,15% |

- Vật nhỏ giảm từ 26,54% xuống 15,25%. Xe máy giảm 11,02 điểm và ô tô giảm 9,07 điểm AP50–95 so với V7 384.
- Trong 10.552 hộp thật không crowd, số có ít nhất một dự đoán với IoU ≥0,75 dù bỏ qua nhãn lớp là 7.104 → 6.739 → 6.307. Khi yêu cầu đúng lớp, số tương ứng là 7.104 → 6.737 → 6.306. Đây là độ phủ của các hộp đã thu thập, không phải ghép COCO một-một. Mất hộp định vị sát là tín hiệu rõ ràng. Phép thử này chưa loại trừ ảnh hưởng của xếp hạng confidence đến AP.

## Vì sao độ trễ vẫn còn

Trên V7 384, forward CUDA p50 là **6,44 ms**. ViT đo riêng khoảng **3,41 ms/ảnh**, neck **1,45 ms**, decoder **1,02 ms**. Ở 352, V7 còn 5,12 ms. Bản cắt 352 còn 4,75 ms, tức pruning chỉ bớt thêm khoảng **0,37 ms** ở cùng resolution. ViT vẫn là khối GPU tốn nhất ở bản cắt, khoảng 2,82 ms; decoder vẫn khoảng 1,02 ms. ViT attention và FFN được đo ở lượt hook riêng và là thành phần nằm trong ViT, không cộng lặp. Kết quả phụ thuộc backend và kích thước tensor; chưa xác định kernel cụ thể gây chênh lệch neck theo resolution.

Bản cắt giảm **34,96% GFLOPs**, còn độ trễ forward p50 giảm khoảng **26%**. Độ trễ pipeline giảm khoảng **18%** do đọc ảnh và tiền xử lý vẫn chiếm khoảng **2,65 ms/ảnh** sau cắt. Kết quả không dùng để suy tốc độ Jetson.

## Quyết định trước lượt fine-tune tiếp

Lượt fine-tune phối hợp có nhãn thật trên 2.000 ảnh đã dừng sớm sau 8 epoch. Best riêng đạt 42,5406% trên 4.400 ảnh. Nội suy trọng số trước và sau huấn luyện chọn trên 300 validation, đạt **43,0404%**. Lượt 8.000 ảnh đã được dừng theo yêu cầu để chuyển sang chẩn đoán. Mức mục tiêu vẫn là **48,3258%**, nên bản hiện tại còn thiếu **5,2853 điểm**. Bản giữ nguyên ViT ở 352 giữ được AP theo ngưỡng nhưng chỉ giảm khoảng 15,89% GFLOPs.

Phép thử phục hồi tiếp theo nên tập trung vào định vị hộp nhỏ và các lớp xe máy/ô tô. Chọn checkpoint trên 300 valid và theo dõi AP75, AP vật nhỏ cùng mAP50–95; có thể dùng một cấu hình lấy mẫu tăng độ phủ vật nhỏ trên tập train và giữ nguyên phần còn lại để tách ảnh hưởng. Giữ đối chứng 384/352 trong cùng quy trình. Chưa chạy lượt fine-tune đó.
