# Hai kiểm tra khả thi đã chạy trên server

**Trạng thái.** Phân tích thăm dò sau khi biết kết quả REED-EEG. Chỉ dùng các shard train. Không cập nhật trọng số, không đọc EEG validation/test, không sử dụng OpenBMI. Cache và checkpoint thuộc dự án hiện tại. Đây là dữ liệu phát triển đã qua nhiều lựa chọn, không đưa các con số này vào bảng xác nhận.

## A. Có tín hiệu tay trái và phải ở mức người không?

![Công suất theo vùng và tần số](pilot.png)

Mỗi điểm là một người. Vạch ngang là mean. Từ trial 4 s × 200 Hz đã tiền xử lý, trừ trung bình từng kênh, nhân Hann và cộng bình phương biên độ rFFT trong dải [low,high). Tính dB từng kênh, rồi ipsilateral trừ contralateral. Với tay trái lấy C3 trừ C4, tay phải lấy C4 trừ C3. Lấy trung bình đều hai tay trong từng lượt, rồi đều các lượt trong mỗi người. Dấu dương nghĩa là công suất đối bên thấp hơn. Không có mốc nghỉ trước cue, vì vậy gọi là **bất đối xứng công suất**, chưa đủ để gọi là ERD.

| Train | N | C3/C4 beta, dB | P1/P2 beta, dB | Chênh lệch hai vùng, dB (CI bootstrap 95%) |
|---|---:|---:|---:|---:|
| BCI IV-2a | 5 | 0.242 | 0.193 | 0.049 [−0.139, 0.288] |
| High-Gamma | 7 | 0.048 | 0.216 | −0.168 [−0.322, −0.025] |
| PhysioNet MI | 70 | 0.350 | 0.044 | 0.307 [0.203, 0.422] |

CI mô tả dùng 10,000 mẫu bootstrap người trong từng tập, không hiệu chỉnh việc xem nhiều dải. Ở PhysioNet, 56/70 người có chênh lệch C3/C4 beta dương, 51/70 cùng dấu giữa R04 và R12, Spearman giữa hai lượt là 0.468. Với 8–13 Hz, hiệu hai vùng chỉ 0.123 dB [−0.047, 0.295]. Beta được ưu tiên **sau khi đã xem dữ liệu**. Kết quả High-Gamma ngược dấu cho hiệu hai vùng, nên không diễn giải HG như một chuẩn sinh lý đúng sẵn. Hai acquisition HG không có nghĩa là hai ngày. Chỉ số first_last trong CSV dùng thứ tự tên file, không suy lịch thời gian từ tên file.

[CSV đầy đủ](pilot.csv) · [Mã](pilot.py) · [PDF](pilot.pdf)

## B. Khi decoder thay đổi, hiệu năng chuyển miền đi theo hướng nào?

![Ba đường theo seed](probe.png)

**Cách đo.** Dùng sáu checkpoint Sequential FT, forward, ba seed. Giữ nguyên head BCI bốn lớp và chỉ so sánh logit tay phải với tay trái. Đánh giá zero-shot trên PhysioNet train, 70 người × 3 runs × 15 trial = 3,150 trial duy nhất. Dùng tín hiệu gốc qua vòng rFFT/irFFT và bốn biến thể, tổng 94,500 lượt dự đoán gồm cả lần không đổi trên sáu checkpoint. Mỗi biến thể tăng beta 13–30 Hz bên phải 0.5 dB và giảm bên trái 0.5 dB hoặc đảo lại, ở C3/C4 hoặc P1/P2. Giữ pha. Không dùng nhãn để đặt hướng can thiệp.

| Chỉ số trung bình qua 3 seed | Trước HG | Sau HG | Sau − trước |
|---|---:|---:|---:|
| BA hai tay với ngưỡng logit bằng 0 | 60.32% | 57.93% | −2.39 pp |
| AUC trong run, positive = phải | 0.6467 | 0.6168 | −0.0298 |
| Tỷ lệ dự đoán phải, cân bằng hai lớp | 51.95% | 48.73% | −3.22 pp |
| Độ nhạy C3/C4, logit/dB | 0.05928 | 0.09038 | +0.03110 |
| Độ nhạy P1/P2, logit/dB | 0.03468 | 0.03901 | +0.00433 |
| Hiệu hai vùng chia SD logit, SD/dB | 0.01318 | 0.02796 | +0.01478 |

BA và sensitivity lấy đều hai lớp trong run, đều run và người. AUC dùng tổng hạng với midrank cho ties từng run rồi mean. Chỉ số chuẩn hóa dùng SD của hiệu logit trên toàn bộ trial đích gốc theo checkpoint. Cả ba seed có cùng chiều tăng hiệu vùng và giảm BA/AUC. Các chênh lệch tính trước làm tròn. Lần chạy lại có thêm AUC và tỷ lệ dự đoán phải là phân tích hậu kiểm.

**Phân biệt ba đại lượng.** A đo bất đối xứng tín hiệu phân biệt nhãn. B đo phản ứng của decoder khi chỉnh tín hiệu theo hướng cố định. AUC đo thứ hạng dự đoán thật. Một mô hình tuyến tính có thể phản ứng cùng hướng ở gần như tất cả người dù bất đối xứng của từng người khác nhau. Vì vậy số người có derivative dương không đo được độ khớp sinh lý cá nhân.

**Giới hạn.** Đây là phân loại nhị phân có điều kiện từ hai logit, không so trực tiếp với BA bốn lớp của paper cũ. Thay đổi AUC loại trừ lời giải thích chỉ dịch ngưỡng trong từng run, chưa loại nhiễu mắt, artifact cơ, thay đổi calibration phi tuyến, phân bố đầu vào hoặc bất ổn trên miền mới. Không có nhánh xáo nhãn. Không có kiểm định nhân quả. PhysioNet từng trượt gate của bản đồ PED 110 ô. Probe mới chưa chứng minh qua gate đó và cũng chưa có kiểm tra độ lặp độc lập cho chính nó.

[JSON theo seed](probe.json) · [Mã inference](probe.py) · [Mã vẽ](plot_probe.py) · [PDF](probe.pdf)

## Chạy lại từ repo có cache và checkpoints

```bash
.venv/bin/python journal/pilot.py
OMP_NUM_THREADS=2 PYTHONPATH=src .venv/bin/python journal/probe.py
.venv/bin/python journal/plot_probe.py
```

Chọn thiết bị bằng CUDA_VISIBLE_DEVICES nếu cần. Các script ghi đè bản xuất pilot cùng tên trong journal/. Không cần tải EEG để đọc PNG, CSV hoặc JSON. Repo nền fac4a34, config high_gamma_replacement_ped_v1. Kiểm tra stage, task và training config hash trong probe. Nên khóa thêm digest của từng checkpoint trước xác nhận.
