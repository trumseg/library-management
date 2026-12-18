# Báo cáo kiểm chứng pruning 30% — cập nhật 18/12/2026

**Kết quả hiện tại:** chưa có cấu hình vừa giảm 30% Params, giảm 30% GFLOPs, vừa giữ mAP50–95 giảm không quá 6% tương đối. Không distillation. Độ phân giải 352 và 320 được thử sau khi được phép.

Baseline v7 seed 20261016, best step 250, input 384×384, batch 1, PyTorch RTX 3090 FP32. Trên 4.400 ảnh, mAP50–95 51,4104%, Params 30.161.468, 15,9397 GFLOPs được đếm. Mục tiêu gồm tối đa 21.113.027 Params, tối đa 11,1578 GFLOPs và ít nhất 48,3258% mAP50–95.

## Các hướng đã kiểm tra

| Phương án | Input | Giảm Params | Giảm GFLOPs | mAP50–95 | Tập đánh giá |
|---|---:|---:|---:|---:|---|
| V7 baseline | 384 | — | — | 51,4104% | 4.400 |
| Bỏ 12 nhóm query/proposal train-only | 384 | 11,08% | 0,00% | Tensor bbox/logits giống hệt | 300 |
| Cắt FFN theo nấc, phục hồi ngắn, nấc được chọn | 384 | 5,87% | 6,44% | 44,9294% | 4.400 |
| Giảm resolution sau bỏ nhóm train-only | 352 | 11,08% | chưa đo trong phép đối chứng này | 46,8785% | 300 |
| Phân rã FFN rank 176 | 352 | 31,12% | 34,40% | 29,9960% | 300 |
| Phối hợp decoder FFN 768 + rank208 ViT | 352 | 30,59% | 32,36% | 36,2372% | 300 |
| Giữ 5 attention head và 1.024 FFN, hiệu chỉnh bằng ảnh train | 352 | 30,66% | 34,96% | 41,8181% | 4.400 |
| Cùng mức cắt, chọn neuron theo gradient loss | 352 | 30,66% | 34,53% | 39,1707% | 300 |
| Giảm gate từ 1 đến 0 trong 2 epoch với nhãn thật, cắt tensor ở cuối | 352 | 30,66% | 34,96% | 38,7508% | 300 |

So sánh trực tiếp với pretrained/v7 chỉ nên làm trên cùng tập 4.400. 300 ảnh dùng sàng lọc; baseline tương ứng 48,4555% ở 384.

## Ghi chú kỹ thuật

- Bỏ nhóm query/proposal chỉ dùng ở training là phương án có ảnh hưởng Params rõ ràng nhất với đầu ra giữ nguyên qua kiểm tra. Giảm 3.341.496 tham số. Tuy vậy compute forward không đổi.
- Cấu hình 352, 5 head, FFN 1.024 giảm Params/GFLOPs đúng yêu cầu, đạt 41,8181% mAP trên 4.400 ảnh trước phục hồi. Tụt 18,6583% tương đối. Fine-tune trực tiếp bằng nhãn thật được dừng khi validation suy giảm tiếp (25,13%, 22,33%, 20,11% ở step 250, 500, 750), vì không có dấu hiệu phục hồi.
- Fine-tune qua giảm gate chạy đủ 2.000 optimizer steps. Best sau khi tất cả gate ở 0 được chọn tại step 2.000. Cắt vật lý xong có sai lệch tensor thô tối đa 0,8492 ở bbox và 3,6320 ở logits so với bản gate=0 trên 300 ảnh; chưa xác nhận tương đương. Chấm bản cắt thực đạt 38,7508% trên 300, thấp nên không chấm tiếp 4.400.
- Chọn kênh theo gradient loss dùng 128 ảnh train thật và không distillation. Bản cắt trực tiếp chưa vượt cách hiệu chỉnh sai số đầu ra.
- Các phép đo GFLOPs dùng cùng preset fvcore, 1 FMA = 1 FLOP; đầu vào tương ứng 384 hoặc 352. Giảm resolution làm thay đổi tải tính toán, không làm thay đổi Params.

Mức giảm tài nguyên lớn đã đạt, nhưng mức chính xác mục tiêu vẫn chưa được chứng minh. Các lượt fine-tune nhẹ đã thử không đủ phục hồi. Tiếp tục huấn luyện dài hơn cần chốt phạm vi với người dùng.

## Lượt phục hồi cuối — giữ nguyên ViT đã cắt

Chọn cấu hình 352, 5 attention head và FFN 1.024 mỗi block. Giữ ViT đã cắt, cập nhật neck, proposal, decoder và head bằng nhãn thật của bộ 2.000 ảnh train. Cấu hình tối đa 6 epoch, AdamW, LR 5e-5, batch 2 và tích lũy 4. Dừng sớm ở epoch 5 (1.250 bước), best là epoch 3, step 750, validation mAP50–95 40,7893%. Trên 4.400 ảnh, best đạt **41,6698%**, thấp hơn bản trước phục hồi 41,8181% và thấp hơn baseline 18,9467% tương đối. Params và GFLOPs giữ 20.913.284 và 10,3679.

Kiểm tra bổ sung 5 ảnh cho thấy đầu ra 12 block ViT của bản gate=0 và bản cắt vật lý có sai số L2 tương đối rất nhỏ. Sai khác lớn từng quan sát ở logits/bbox cuối chưa được cô lập trên toàn bộ tập. Không tuyên bố tương đương tensor.

Chốt trong phạm vi fine-tune ngắn đã thử: mức nén 30% đạt về tài nguyên, chưa đạt về mAP. Cấu hình tốt nhất trên 4.400 ảnh ở mức nén này vẫn là bản hiệu chỉnh attention + FFN trước fine-tune (41,8181%). Các cấu hình không đạt không được xem là ứng viên triển khai.
