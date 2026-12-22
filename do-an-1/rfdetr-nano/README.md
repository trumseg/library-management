# Đồ án 1 · RF-DETR Nano 5 lớp

Đồ án bàn giao bộ COCO đã lọc, mô hình Nano fine-tune trên bộ đó và kết quả so sánh độ chính xác–tốc độ trên RTX 3090. Các kết quả Jetson chờ phần cứng.

## Dữ liệu đã chốt

| Tập | Số ảnh | Nguồn |
|---|---:|---|
| Train | 16.000 | COCO train2017 |
| Validation | 1.000 | COCO train2017, tách khỏi train, ưu tiên lớp hiếm và vật nhỏ |
| Test nội bộ | 1.000 | 300 ảnh COCO val2017 và 700 ảnh train2017 chưa dùng |

Giữ các hộp người (1), ô tô (3), xe máy (4), TV (72) và điện thoại (77) trong mỗi ảnh đã chọn. Có thống kê ID và SHA-256 trong `data/dataset_summary.json`. Tập 4.400 ảnh đối chiếu giữ cố định, riêng với test nội bộ 1.000 ảnh.

Bộ ảnh và nhãn đầy đủ trên lab tại `/home/edabk/hieu/data/coco5_expanded_16k_valid1k_test1k/`. Git lưu annotation nén của train/validation, danh sách ảnh và script dựng lại từ COCO đã tải. Ảnh JPEG, checkpoint và annotation test nội bộ bàn giao tại lab.

```bash
python scripts/materialize_train_valid.py /path/to/coco /path/to/coco5_train_valid
```

## Mô hình và đo đối chứng

V9 khởi tạo từ V7, fine-tune block ViT cuối và đầu bbox trong 2.000 bước, chọn best ở bước 1.500 trên validation. Dùng PyTorch 2.7.1+cu128, RF-DETR 1.11.2, batch hiệu dụng 8, đầu vào 384×384. Các script trong `reproduction/` ghi đúng pipeline trên lab và phụ thuộc đường dẫn cùng evaluator của run cũ. Script suy luận một ảnh chỉ cần môi trường RF-DETR và checkpoint 5 lớp.

```bash
python scripts/infer.py /path/to/checkpoint_best_total.pth /path/to/image.jpg
python scripts/infer.py /path/to/checkpoint_best_total.pth /path/to/image.jpg --flip-refine --precision bf16
```

Đọc [báo cáo chính](results/BAO_CAO_DO_AN_1.md) và [lượt fine-tune V9](results/V9_FINE_TUNE.md). Các báo cáo pruning cũ vẫn lưu để tham chiếu phần mở rộng.
