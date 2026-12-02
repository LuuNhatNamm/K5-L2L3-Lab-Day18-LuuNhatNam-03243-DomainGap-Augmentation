# Báo cáo Day 18

- MSSV `2A202603243`
- [Fork GitHub](https://github.com/LuuNhatNamm/K5-L2L3-Lab-Day18-LuuNhatNam-03243-DomainGap-Augmentation)
- Google Colab, GPU Tesla T4, mô hình YOLO26n, seed `0`

## 1. Dữ liệu và rà nhãn

Bài dùng 30 ảnh thật để huấn luyện và 24 ảnh thật để so cấu hình. Hai tập được rà trên CVAT local và xuất sang YOLO bằng lệnh `labels`. Script chỉ đưa box có diện tích từ 144 px² vào bộ YOLO. Tập so cấu hình có 126 box, gồm 103 `car` và 23 `person`. Tập train có 152 box, gồm 139 `car` và 13 `person`.

| Tập | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|
| Test thật | 123 | 3 | 0 | 17 |
| Train thật | 143 | 1 | 8 | 33 |

Một lỗi của nhãn gán sẵn là nhận phần nắp capo xe gắn camera thành `car`, ví dụ `r019.jpg`. Một ca khó là `r034.jpg`. Người ở xa khá nhỏ và ban đầu có box `person`. Khi nhìn kỹ có thể thấy người đang đi xe đạp, nên box này được bỏ theo guideline. Ảnh rà sau chuyển đổi nằm ở [test_labels.jpg](results/test_labels.jpg) và [train_labels.jpg](results/train_labels.jpg).

## 2. Baseline và domain gap

Domain gap (điểm AP50): 56.3

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 40.6 | 59.7 | 21.5 | 92.0 |
| synth_only | 43.7 | 53.1 | 34.2 | 100.0 |

AP50 tính từ đường precision–recall qua nhiều ngưỡng tin cậy. Một box được tính đúng khi khớp lớp và có IoU từ 0,50 với box chuẩn. AP50 chung là trung bình AP50 của hai lớp. Recall trong bảng kết quả dùng ngưỡng tin cậy 0,25.

Với `synth_only`, AP50 giảm từ 100,0 trên 24 ảnh mô phỏng xuống 43,7 trên 24 ảnh thật. Trong `r028.jpg`, mô hình bỏ sót 13/15 đối tượng ở ngưỡng 0,25, gồm 9 xe và 4 người. Nhiều xe đỗ sát nhau và một số người xuất hiện nhỏ hoặc trong vùng tối. Trong [batch synthetic](results/synth_only_batch.jpg), các mẫu đường ít vật thể hơn và có nhiều khoảng trống quanh đối tượng. Sự khác biệt này có thể góp phần làm tăng lỗi bỏ sót trên ảnh thật. [Ảnh minh họa ca bỏ sót](results/synth_only_misses.jpg)

## 3. Quá trình thử nghiệm

Các lượt lấy ảnh từ 448 ảnh CARLA trong `data/synth.csv` theo seed `0`. Mẫu lấy theo số lượng trong cấu hình, không áp bộ lọc thời tiết, số vật thể hoặc danh sách loại ảnh. Với cùng seed, 100 ảnh của `thu2` là một phần của 200 ảnh trong `thu1`. `thu3` và `thu4` dùng đúng danh sách train của `thu2`, mỗi lượt bật một phép biến đổi. Bốn lượt giữ cùng mức 400 bước cấu hình, kích thước ảnh 480 và freeze 10.

| Lượt | Giả thuyết và thay đổi | Kết quả và quyết định |
|---|---|---|
| `thu1` | Thêm 200 ảnh mô phỏng vào 30 ảnh thật để xem dữ liệu mô phỏng có bổ sung tín hiệu huấn luyện hữu ích hay không. | AP50 thật đạt **51,8**, tăng 11,2 điểm so với `real_only`. Chạy thêm mức 100 ảnh để đo tác động của lượng ảnh mô phỏng. |
| `thu2` | Giảm còn 100 ảnh mô phỏng để thử xem hỗn hợp có tỉ trọng ảnh thật cao hơn sẽ cải thiện AP50 hay không. | AP50 đạt **48,6**, thấp hơn `thu1` 3,2 điểm. Dùng cấu hình này làm mốc chung để đo từng phép augmentation. |
| `thu3` | Bật lật ngang với xác suất `0.5` để thử tác động của việc đổi hướng xuất hiện của xe và người. | AP50 đạt **54,5**, tăng 5,9 điểm so với `thu2`. Dùng kết quả này để so với Mosaic, giữ cùng danh sách ảnh. |
| `thu4` | Bật Mosaic với xác suất cấu hình `1.0` để thử tác động của việc ghép cảnh và thay đổi bố cục. | AP50 đạt **56,2**, tăng 7,6 điểm so với `thu2` và 1,7 điểm so với `thu3`. Chọn theo AP50 chung trên ảnh thật. |

Trong [batch của thu3](results/thu3_batch.jpg), chữ CARLA trên xe buýt ở `train-s-01-0030.jpg` bị đảo chiều, cho thấy ảnh đã lật. Box `person` vẫn bao quanh người áo đỏ. Trong [batch của thu4](results/thu4_batch.jpg), ô mang tên `train-s-01-0065.jpg` cho thấy phần xe đỏ bị cắt theo đường ghép và box `car` bao phần còn lại. Một số mảnh xe rất hẹp ở mép ghép, nên đây là nhóm cần chú ý khi rà chất lượng Mosaic.

## 4. Kết quả và kết luận

Bảng từ `python scripts/lab.py compare`. Cột Thật+Synth+Aug đếm số ảnh trong danh sách train và số bản sao được tạo offline. Lật ngang và Mosaic của `thu3` và `thu4` diễn ra trong lúc train.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_only | 0+448+0 | 400 | 480 | 10 | 43.7 | 53.1 | 34.2 | 37.3 | 85.5 | 100.0 |
| real_only | 30+0+0 | 400 | 480 | 10 | 40.6 | 59.7 | 21.5 | 50.0 | 67.0 | 92.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 56.2 | 67.3 | 45.1 | 62.7 | 73.1 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.5 | 68.7 | 40.2 | 61.1 | 74.0 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.8 | 70.4 | 33.2 | 60.3 | 71.7 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.6 | 65.4 | 31.8 | 57.9 | 73.0 | 98.1 |

**Cấu hình đã chọn `thu4`.** AP50 thật đạt **56,2**, cao hơn `real_only` **15,6 điểm**. `thu1` đạt AP50 lớp `car` cao nhất là 70,4, còn `thu4` đạt AP50 lớp `person` cao nhất là 45,1. So với lật ngang ở `thu3`, Mosaic tăng 4,9 điểm cho `person` và giảm 1,4 điểm cho `car`. Vì tiêu chí chọn là AP50 chung, kết quả nghiêng về `thu4`.

Sáu lượt dùng cùng 24 ảnh thật để đánh giá và chọn cấu hình, trong đó chỉ có 23 box `person`. Với một seed và tập so cấu hình nhỏ, chênh lệch 1,7 điểm giữa `thu4` và `thu3` có thể thay đổi khi dùng ảnh khác. Mức tăng 15,6 điểm là kết quả trên tập so cấu hình của lab. Cần tập ảnh thật độc lập để đo mức tăng khi chấm.
