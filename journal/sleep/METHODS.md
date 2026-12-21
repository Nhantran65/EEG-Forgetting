# Phương pháp, dữ liệu và mã tái lập

## Dữ liệu

- [PSG-IPA v1.0.0](https://physionet.org/content/psg-ipa/1.0.0/) có 20 bản ghi chia bốn tác vụ, **chỉ 5** bản ghi thuộc tác vụ chấm sleep stages. Dùng 60 file manual, 60 semiauto, 5 auto, đối chiếu SHA-256. Căn theo onset, giữ epoch 30 giây W/N1/N2/N3/R có đủ cả 25 chuỗi, không nối qua khoảng trống. Kết quả chính trên 12 manual scorers. Semi-auto và auto chỉ để khám phá. Hai phiên chấm có thứ tự cố định, không suy nhân quả về automation bias. [Bài gốc](https://doi.org/10.1371/journal.pone.0275530).
- [Dreem Open Datasets](https://ieeexplore.ieee.org/document/9146268/) dùng bản [evaluation tại commit 1e4c142](https://github.com/Dreem-Organization/dreem-learning-evaluation/tree/1e4c142d84634b60898845243b01b81d7eb4acec). Kiểm tra 400 file scorer, 5 chuỗi trên mỗi bản ghi. Giữ cặp có đủ hai epoch hợp lệ ở tất cả người chấm, không lấp -1. Có 25 DOD-H và 55 DOD-O. Nếu tải [tín hiệu](https://zenodo.org/records/15900394), đối chiếu [ghi chú 56 file DOD-O](https://github.com/Dreem-Organization/dreem-learning-open) trước khi ghép. Chưa tải các gói EEG lớn.
- Sáu mô hình trong results/.../base_models so với từng người chấm, không so riêng majority. Áp dụng khung thời gian từ evaluation.py và README, kiểm tra đầu cuối và độ dài. Ở DOD-H, ba mã bắt đầu bằng 3e842aa8, 5bf0f969, b5d5785d cho 620/745, 947/1007, 918/978 epoch dự đoán/tham chiếu ở mô hình đầu kiểm tra. Không tự dịch chuỗi để tăng khớp. Giữ 22 bản ghi chung cho cả sáu mô hình. DOD-O giữ 55. Các giới hạn thời gian theo ID trong README không làm thay đổi các số chính khi kiểm tra độ nhạy ở file mô hình. Xác nhận lại mapping với tác giả trước nộp.
- Sleep-EDF là phân tích hậu kiểm tệp dự đoán lưu cục bộ, không tham gia ước lượng chính. Dùng EDF header và annotation để kiểm tra lỗ hổng thời gian. Dùng trung bình đêm trong người rồi đều người và seed, không dùng 37 nghìn epoch như n độc lập.

## Định nghĩa

Gọi $y_{it}$ là nhãn người i đặt ở mốc t, $R$ là số người chấm và $p_{tk}$ là tỷ lệ phiếu cho lớp k. Cặp t là t và t+1.

$$
q_t=R^{-1}\sum_i 1[y_{it}\ne y_{i,t+1}],\qquad
u_t=1-\sum_k p_{tk}p_{t+1,k}.
$$

$q_t$ là tỷ lệ thay đổi khi theo từng người. $u_t$ là xác suất đổi nhãn nếu rút độc lập từ hai phân bố. Đối chứng chọn hai người khác nhau không hoàn lại có xác suất $(Ru_t-q_t)/(R-1)$. Khoảng cách trung bình giữa $u$ và $q$ phản ánh độ bền nhãn trong cùng người vượt giả định độc lập. Bao gồm cả quy tắc chấm và thiên hướng người chấm, chưa tách được phần sinh học.

Chỉ biết hai phân bố, xác suất đổi nhãn nằm trong khoảng

$$
L_t=\tfrac12\sum_k |p_{tk}-p_{t+1,k}|,\qquad
U_t=1-\max(0,\max_k (p_{tk}+p_{t+1,k}-1)).
$$

Cận dưới từ lượng khối lượng có thể giữ trên đường chéo, cận trên từ lượng trùng tối thiểu bắt buộc. Đây là cận ghép phân bố tiêu chuẩn. Không tuyên bố công thức là phát minh. Khoảng trung bình [10,34; 27,78] ở DOD-H và [12,12; 31,02] ở DOD-O tính theo 100 cặp là **cận định danh** từ marginals, khác CI.

Giữ lần lượt một scorer ra ngoài. Tính lại q,u,L,U trên bốn người còn lại để dự đoán $e_{it}=1[y_{it}\ne y_{i,t+1}]$. Trung bình bình phương sai số theo cặp, người chấm và bản ghi. Fit logistic trên cohort kia với intercept và (u,L,U), sau đó thêm q. Trọng số đều bản ghi. Cùng cơ chế loại nhãn thiếu cho mọi mô hình. Không dùng danh tính người chấm như feature. Kết quả logistic là exploratory vì đã biết kết quả so sánh ban đầu.

Bootstrap 10.000 lần theo bản ghi, giữ mọi rater và cặp trong cùng bản ghi. CI percentile của thay đổi Brier thêm q so với logistic chỉ dùng marginals là [−0,000164; −0,000022] khi test DOD-H và [−0,000293; −0,000153] khi test DOD-O. Khoảng tin cậy có điều kiện trên model đã fit, không bao gồm bất định do chọn tập fit hay panel. Không dùng hai chiều transfer như hai replication hoàn toàn độc lập. Không có thông tin để coi người chấm qua các cohort là các panel độc lập.

Với mô hình có nhãn cứng, $b_t$ là chỉ báo đổi nhãn. Báo riêng tỷ lệ khớp stage với từng chuyên gia, $100|mean(b)-mean(q)|$ theo từng bản ghi và $100\,mean[b(1-q)+(1-b)q]$ đo bất đồng về sự xuất hiện ranh giới. Cả hai mô hình đổi nhãn cùng lúc chưa chắc cùng hướng. Nên bổ sung ma trận chuyển có hướng và dung sai thời gian trước khi gửi.

## Chạy từ gốc repo

Không gửi dữ liệu lên cloud. Thư mục tạm bên dưới chứa nhãn công khai. Dùng Python trong môi trường repo có NumPy, SciPy, matplotlib và MNE. Chạy script sẽ ghi lại các CSV và figures trong thư mục này.

```bash
set -e
d=$(mktemp -d)
p=.venv/bin/python
s=journal/sleep
curl -fLsS https://codeload.github.com/Dreem-Organization/dreem-learning-evaluation/zip/1e4c142d84634b60898845243b01b81d7eb4acec -o "$d/dod.zip"
$p -B "$s/panel.py" "$d/ipa"
$p -B "$s/dreem.py" "$d/dod.zip"
$p -B "$s/calibration.py" "$d/dod.zip"
$p -B "$s/models.py" "$d/dod.zip"
$p -B "$s/figures.py"
curl -fLsS https://jufo-rest.csc.fi/v1.1/massa.json.zip -o "$d/jufo.zip"
$p "$s/jufo.py" "$d/jufo.zip"
# Optional, requires local Sleep-EDF raw, cache and archived predictions
PYTHONPATH=src $p -B "$s/audit.py"
```

Archive Dreem SHA-256 `6290f67971e304bb78e4f63008aac2e3f02ba60f98e852c1866cb94cdd4bff03`. JUFO export last-modified 2026-12-20, SHA-256 `f596478c4e2de10bb7ba5f46cd44759f201a80fffedb5d149e8f707283dc5ace`. Export JUFO thay đổi theo thời gian. File [jufo.csv](jufo.csv) chỉ đọc Jufo_history đúng năm, không suy hạng từ trường newLevel.
