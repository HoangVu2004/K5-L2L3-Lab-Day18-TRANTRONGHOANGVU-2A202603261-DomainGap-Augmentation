# Báo cáo Day 18

Mã số: 2A202603261
Link fork GitHub: https://github.com/HoangVu2004/K5-L2L3-Lab-Day18-TRANTRONGHOANGVU-2A202603261-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (GPU NVIDIA GeForce GTX 1650, CUDA:0)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả lệnh `labels`: tập `test_real` (24 ảnh) có 96 `car` và 35 `person` (giữ nguyên 119, chỉnh 7, thêm 5, xóa 17); tập `real_train` (30 ảnh) có 140 `car` và 15 `person` (giữ nguyên 140, chỉnh 0, thêm 15, xóa 37). Nhãn gán sẵn của YOLO26x thường gán nhầm phần nắp ca-pô xe gắn camera ở mép dưới ảnh thành `car` (ví dụ ở `r045`, `r047` phải xóa box ở vùng y=268–300), gán nhầm người thành xe như ở `r011`, và bỏ sót các xe nhỏ ở xa hoặc nằm sát rìa như ở `r016` và `r057`. Trường hợp khó quyết định là các xe đỗ nối đuôi bị che khuất phần lớn và có kích thước sát ngưỡng 12×12 pixel (như cụm xe bên trái ở `r020` hay các xe xa ở `r011`), phải phóng to để xác định phần nhìn thấy có đủ lớn và rõ để giữ hay loại bỏ.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 62.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 59.4 | 66.6 | 52.3 | 80.2 |
| synth_only | 37.7 | 50.7 | 24.6 | 99.8 |

Trên `results/synth_only_misses.jpg`, ở ảnh `r028` model bỏ sót 13/14 vật thể (nhiều ô tô đỗ san sát và người đi bộ ở phần tối) và ở `r020` bỏ sót 10/13 vật thể (xe ở xa, xe bị cắt mép phải). Quan sát `results/synth_only_batch.jpg` so với `results/real_only_batch.jpg` cho thấy ảnh mô phỏng CARLA có bề mặt trơn mịn, bối cảnh đơn giản với ít vật thể lớn (nhiều cảnh đêm, mưa, sương mù và có xe buýt không gắn nhãn), trong khi ảnh thật là cảnh đường phố ban ngày nhiều bóng râm, tán cây và nhiều xe nhỏ đỗ sát nhau.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Không dùng file loại ảnh riêng (`synth_exclude.txt`), giữ nguyên cấu hình train 400 bước, `imgsz` 480, `freeze` 10 ở các lượt để so sánh từng yếu tố.

- **thu1** (30 ảnh thật + 200 ảnh mô phỏng không lọc): Giả thuyết là thêm 200 ảnh synthetic sẽ bổ sung mẫu `person` (tập `real_train` chỉ có 15 nhãn `person`) và `car`, giúp tăng AP50 thật. Kết quả AP50 thật tăng từ 59.4 lên 64.2 (`car` 75.8, `person` 52.7). Quyết định giảm lượng synthetic xuống 100 ở lượt sau để tăng tỉ lệ ảnh thật.
- **thu2** (30 ảnh thật + 100 ảnh mô phỏng): Giả thuyết là giảm `synth.count` từ 200 xuống 100 sẽ giảm thiên lệch sang domain mô phỏng. Kết quả AP50 thật tăng tiếp lên 64.8, riêng `person` tăng từ 52.7 lên 57.6. Quyết định giữ mức trộn 30 thật + 100 synthetic và thêm augmentation đơn giản.
- **thu3** (từ `thu2`, thêm augmentation đơn giản `fliplr: 0.5`, `hsv_s: 0.4`, `hsv_v: 0.4`, `scale: 0.4`, `translate: 0.1`): Giả thuyết là lật ngang, đổi sáng/bão hòa và thu phóng giúp giảm overfit vào 30 ảnh thật và nhận diện vật thể ở nhiều kích cỡ hơn. Kết quả AP50 thật tăng lên 67.2 (`car` 73.2, `person` 61.1, Recall 62.6). Soát `results/thu3_batch.jpg` thấy các ảnh lật ngang (chữ trên xe buýt bị ngược ở `train-s-01-0056.jpg`) và thu nhỏ (`r059.jpg`) vẫn giữ box khớp sát vật thể. Quyết định thử lọc synthetic ban ngày ở `thu4`.
- **thu4** (từ `thu3`, lọc 100 ảnh mô phỏng ban ngày trời quang `night: 0, rain: 0, fog: 0`): Giả thuyết là bỏ cảnh đêm/mưa/sương mù sẽ thu hẹp domain gap ánh sáng. Kết quả AP50 `car` tăng lên 78.4 nhưng `person` giảm từ 61.1 xuống 54.0 nên AP50 chung còn 66.2 (thấp hơn 67.2 của `thu3`), cho thấy tập có đủ điều kiện ánh sáng giúp tổng quát hóa `person` tốt hơn. Quyết định quay lại cấu hình dữ liệu của `thu3` để thử augmentation nâng cao.
- **thu5** (từ `thu3`, thêm offline `copies: 1`, `apply_to: "synth"`, `style: "fda"`, `paste_car: 4`, `paste_person: 4`): Giả thuyết là chuyển phong cách màu từ ảnh thật bằng FDA và dán thêm vật thể nhỏ sẽ tăng recall cho người và xe nhỏ. Kết quả AP50 thật đạt 68.8 (`person` tăng mạnh lên 66.1, nhưng `car` giảm còn 71.5 và Precision giảm từ 78.1 xuống 74.8). Soát `results/thu5_augmented.jpg` thấy các xe và người dán vào nằm đúng phối cảnh đường, nhưng phép FDA gây quầng sáng loang màu mạnh trên nền ảnh mô phỏng ban đêm/sương mù nên làm nhiễu dự đoán xe. Quyết định thử augmentation ghép ảnh nâng cao trên ảnh gốc ở `thu6`.
- **thu6** (từ `thu3`, thêm online `mosaic: 1.0`, `mixup: 0.1`): Giả thuyết là Mosaic kết hợp ngẫu nhiên 4 ảnh thật và mô phỏng sẽ tạo bối cảnh phức tạp và vật thể nhỏ gần với thực tế mà không gây nhiễu màu như FDA. Kết quả đạt AP50 thật cao nhất là 71.2 (`car` 76.0, `person` 66.3, Recall 64.9, Precision 79.4). Soát `results/thu6_batch.jpg` thấy bốn khung ghép tạo ra nhiều vật thể nhỏ với box chính xác, và `results/thu6_misses.jpg` cho thấy số vật thể bỏ sót giảm rõ rệt so với baseline (như `r028` giảm từ 13 xuống 9, `r011` từ 8 xuống 4, `r015` từ 7 xuống 3).

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 59.4 | 66.6 | 52.3 | 58.0 | 75.2 | 80.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 37.7 | 50.7 | 24.6 | 30.5 | 88.9 | 99.8 |
| thu6 | 30+100+0 | 400 | 480 | 10 | 71.2 | 76.0 | 66.3 | 64.9 | 79.4 | 100.0 |
| thu5 | 30+100+100 | 400 | 480 | 10 | 68.8 | 71.5 | 66.1 | 63.4 | 74.8 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 67.2 | 73.2 | 61.1 | 62.6 | 78.1 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 66.2 | 78.4 | 54.0 | 61.8 | 80.2 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 64.8 | 72.1 | 57.6 | 58.0 | 80.9 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 64.2 | 75.8 | 52.7 | 61.1 | 80.0 | 99.8 |

Cấu hình được chọn là `thu6`, đạt 71.2 AP50 trên 24 ảnh thật, tăng +11.8 điểm AP50 so với `real_only` (59.4), trong đó `car` tăng +9.4 điểm và `person` tăng +14.0 điểm. Việc trộn 100 ảnh mô phỏng cùng augmentation đơn giản (`fliplr`, `hsv`, `scale`, `translate`) và `mosaic` + `mixup` giúp cải thiện đáng kể cả recall lẫn độ chính xác nhận diện người đi bộ và xe nhỏ. Một giới hạn của kết quả này là toàn bộ các lượt thử nghiệm đều được so sánh và chọn lọc trên cùng một tập 24 ảnh `test_real` cố định với một giá trị seed (0), nên cấu hình tốt nhất có thể bị tối ưu quá mức cho tập ảnh nhỏ này và mức cải thiện thực tế trên tập kiểm tra độc lập có thể chênh lệch.
