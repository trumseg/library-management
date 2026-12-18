# Áp dụng cách phân bổ tính toán của Pico vào RF-DETR Nano v7

**Kết quả đã đo.** Giảm số query xuống 200 có tác động nhỏ đến AP, nhưng tiết kiệm ít GFLOPs toàn mô hình. Chưa có cấu hình đạt đồng thời giảm 30% Params, giảm 30% GFLOPs và mức tụt mAP không quá 5% tương đối.

Baseline v7 seed 20261016 ở 384×384, 30.161.468 Params, 15,9397 GFLOPs/ảnh và 51,4104% mAP50–95 trên 4.400 ảnh. Mục tiêu là tối đa 21.113.027 Params, 11,1578 GFLOPs/ảnh và tối thiểu 48,8399% mAP50–95. Đo trên cùng danh sách ảnh và cùng COCOeval năm lớp, RTX 3090 PyTorch FP32, batch 1. GFLOPs dùng cùng preset fvcore và quy ước 1 FMA = 1 FLOP. Không fine-tune hay dùng distillation trong lượt này.

## Các bước cải thiện đã thử

1. **Bỏ phần chỉ dùng khi train.** Giữ nhóm query/proposal hoạt động lúc suy luận. Dùng mốc đã kiểm tra bbox và logits giống hệt trên 300 ảnh. Bước này giảm 11,08% Params và giữ nguyên GFLOPs.
2. **Giảm số query từ 300 xuống 200 như Pico.** Cắt tensor embedding query và reference point, đổi cả số proposal đưa vào decoder. Đo riêng trên Nano 384 để tách ảnh hưởng. Trên 4.400 ảnh, mAP còn 51,2141%, tụt 0,3817% tương đối. GFLOPs giảm 2,46%, Params giảm tổng cộng 11,16%. Giữ kết quả này làm đối chứng query.
3. **Giữ lưới 384 và phối hợp cắt ViT.** Dùng lại trọng số đã hiệu chỉnh với 5 head và FFN 1.024 ở cả 12 block. Giảm số query xuống 200 hoặc 100 vẫn chưa giảm đủ GFLOPs. Vì Pico xen kẽ attention cửa sổ và toàn ảnh, thử chuyển riêng các block global L3, L6, L9 sang cửa sổ. L9 mất AP nhiều nhất trong ba phép riêng. Chuyển cả ba mới vượt mốc 30% GFLOPs nhưng AP trên 300 valid tụt sâu. Loại tại sàng lọc.
4. **Dùng 352 và 200 query để kiểm tra cấu hình đủ ngân sách.** Chọn bằng mAP trên 300 valid trong số cấu hình đủ hai ngưỡng tài nguyên. Chấm đủ 4.400 ảnh đạt 42,9401% mAP50–95. So với bản cắt 352 Q300 đã đo (43,0404%), bước giảm query mất thêm 0,1004 điểm AP và tiết kiệm khoảng 0,3928 GFLOPs. Điểm hụt chính đã có trước bước giảm query.

## Kết quả kiểm chứng trên 4.400 ảnh

| Bản | Params | GFLOPs/ảnh | mAP50–95 | Tụt mAP tương đối |
|---|---:|---:|---:|---:|
| Baseline v7 | 30.161.468 | 15,9397 | 51,4104% | 0,00% |
| V7 384 · bỏ nhóm train-only · Q200 | 26.793.972 | 15,5469 | 51,2141% | 0,38% |
| Bản cắt 352 · Q200 | 20.887.284 | 9,9751 | 42,9401% | 16,48% |

## Sàng lọc trên 300 validation

| Bản | Giảm Params | Giảm GFLOPs | mAP50–95 | AP vật nhỏ | AP75 |
|---|---:|---:|---:|---:|---:|
| V7 384 · bỏ nhóm train-only · Q300 | 11,08% | 0,00% | 48,4555% | 23,93% | 50,29% |
| V7 384 · bỏ nhóm train-only · Q200 | 11,16% | 2,46% | 48,2422% | 23,69% | 49,98% |
| V7 384 · bỏ nhóm train-only · Q100 | 11,25% | 4,80% | 48,0884% | 24,08% | 49,96% |
| Bản cắt 384 · Q300 | 30,66% | 22,88% | 42,5972% | 15,95% | 42,69% |
| Bản cắt 384 · Q200 | 30,75% | 25,34% | 42,5860% | 16,19% | 43,15% |
| Bản cắt 384 · Q100 | 30,83% | 27,68% | 41,7671% | 15,68% | 41,97% |
| Bản cắt 384 · Q100 · L3 sang cửa sổ | 30,83% | 28,69% | 40,7818% | 15,52% | 40,51% |
| Bản cắt 384 · Q100 · L6 sang cửa sổ | 30,83% | 28,69% | 39,6212% | 15,14% | 39,87% |
| Bản cắt 384 · Q100 · L9 sang cửa sổ | 30,83% | 28,69% | 37,3346% | 14,16% | 37,90% |
| Bản cắt 384 · Q100 · cả L3/L6/L9 sang cửa sổ | 30,83% | 30,72% | 33,5285% | 13,06% | 33,91% |
| Bản cắt 352 · Q200 | 30,75% | 37,42% | 42,5155% | 15,83% | 44,77% |

## Kết luận kỹ thuật

Giữ **200 query** là thay đổi có bằng chứng ít ảnh hưởng AP. Để đạt mục tiêu 30%, phần cần xử lý tiếp là encoder. Chuyển các block global hiện có sang cửa sổ ở mức vừa đủ ngân sách làm mất AP mạnh, do đó loại hướng này trong cấu hình đã thử. Pico có lợi thế từ backbone PE-Core-T nhỏ được thiết kế cho cấu hình đó. Lượt này giữ backbone Nano để đo lợi ích của việc phân bổ lại query/attention và thay đổi resolution. Bản cắt đạt tài nguyên vẫn còn thiếu **5,8998 điểm phần trăm mAP50–95** trên tập đánh giá. Chưa có checkpoint đạt đủ ba điều kiện.

Nguồn ý tưởng kiến trúc [Roboflow giải thích Atto, Femto và Pico](https://roboflow.com/blog/rf-detr-atto-detects-objects#what-changes-between-atto-femto-and-pico).
