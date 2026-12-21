# Figures & Tables

## Fig. 1 — Overview Architecture

![Fig. 1 — Overview Architecture](figures/project_architecture.png)

[PDF](figures/project_architecture.pdf) · [draw.io](figures/project_architecture.drawio)

- Pipeline đi từ tiền xử lý EEG qua CBraMod và học nối tiếp đến đánh giá hiệu năng cùng bản đồ channel–frequency của task cũ.
- Sequential FT, EWC và DER++ dùng chung thiết kế thí nghiệm gồm 3 thứ tự task × 3 seed, với 2.500 bước học cho mỗi task.
- Reliability và faithfulness xác định dataset đủ điều kiện đo PED, bổ sung góc nhìn về explanation bên cạnh mức quên hiệu năng F_rel.

## Table I — Quantitative Validation of Channel–Frequency Reliance

| Dataset | Median cosine | Subjects ≥ 0.50 | Margin drop (control P95) | BA drop, pp (control P95) | PED analysis |
|---|---:|---:|---:|---:|---|
| BCI IV-2a | 0.863 | 2/2 | 1.904 (0.725) | 25.06 (12.11) | Included |
| High-Gamma | 0.992 | 4/4 | 1.801 (1.594) | 25.63 (25.53) | Included |
| Sleep-EDF | 0.997 | 15/15 | 1.481 (2.036) | 29.99 (36.51) | Excluded |

[LaTeX](tables/table1_reliability.tex) · [PDF](tables/table1_reliability_preview.pdf)

- Reliability yêu cầu cosine hữu hạn, median ≥ 0.70 và ít nhất 2/3 subject có cosine ≥ 0.50; số liệu dùng checkpoint seed 42 trên validation, với Sleep ở cap 200 mẫu/subject/class trước khi chia fit/gate.
- Faithfulness yêu cầu cả margin drop và BA drop của top-mask vượt control P95 trong ngoặc, trong đó BA dùng điểm phần trăm (pp) và số trong ngoặc không phải SD hay khoảng tin cậy.
- BCI và High-Gamma đủ điều kiện đo PED dù High-Gamma chỉ vượt ngưỡng BA khoảng 0.10 pp, còn Sleep không đạt faithfulness nên chỉ bị loại khỏi PED cho task cũ và vẫn tham gia training.

## Fig. 2 — Channel–Frequency Reliance Shift

![Fig. 2 — Channel–Frequency Reliance Shift](figures/figure2_reliance_shift.png)

[PDF](figures/figure2_reliance_shift.pdf) · [SVG](figures/figure2_reliance_shift.svg)

- Hình biểu thị After − Before của bản đồ BCI sau khi Sequential FT học High-Gamma, lấy trung bình bản đồ positive-normalized của 3 seed trên cùng dữ liệu validation.
- Màu cam là giảm và xanh là tăng tỷ trọng reliance theo điểm phần trăm, nổi bật là giảm delta tại CPz và tăng beta tại CP3/CPz/P1.
- Hiệu năng BCI cải thiện trung bình (F_rel = −0.255) trong khi PED = 0.243, cho thấy giữ hiệu năng không đồng nghĩa giữ explanation và PED được tính riêng chứ không phải hiệu từng ô trong panel chênh lệch.

## Table II — Main Continual-Learning Results

| Old task ← Newly learned task | n | Sequential FT: F_rel | Sequential FT: PED | EWC: F_rel | EWC: PED | DER++: F_rel | DER++: PED |
|---|---:|---:|---:|---:|---:|---:|---:|
| BCI ← High-Gamma | 3 | -0.255 ± 0.100 | 0.243 ± 0.067 | -0.113 ± 0.062 | 0.015 ± 0.004 | -0.070 ± 0.101 | 0.052 ± 0.012 |
| BCI ← Sleep | 6 | 0.067 ± 0.171 | 0.140 ± 0.024 | 0.064 ± 0.093 | 0.017 ± 0.005 | -0.053 ± 0.108 | 0.069 ± 0.018 |
| High-Gamma ← BCI | 6 | 0.156 ± 0.036 | 0.082 ± 0.020 | -0.009 ± 0.006 | 0.0003 ± 0.0002 | 0.036 ± 0.051 | 0.033 ± 0.006 |
| High-Gamma ← Sleep | 6 | 0.153 ± 0.049 | 0.169 ± 0.042 | 0.004 ± 0.021 | 0.010 ± 0.004 | 0.003 ± 0.021 | 0.063 ± 0.016 |

[LaTeX](tables/table2_main.tex) · [PDF](tables/table2_main_preview.pdf)

Mỗi run học đủ **ba task**, với đánh giá lại tất cả task đã học sau từng stage.

Ví dụ thứ tự **BCI → High-Gamma → Sleep**:

| Thời điểm | Model vừa học xong | Các task được đánh giá |
|---|---|---|
| Stage 1 | BCI | BCI |
| Stage 2 | High-Gamma | BCI, High-Gamma |
| Stage 3 | Sleep | BCI, High-Gamma, Sleep |

Vì vậy, trong thứ tự này:

- **BCI ← High-Gamma:** So kết quả BCI ở stage 1 với stage 2 để đo tác động của việc học High-Gamma.
- **BCI ← Sleep:** So kết quả BCI ở stage 2 với stage 3 để đo tác động tiếp theo của việc học Sleep.
- **High-Gamma ← Sleep:** So kết quả High-Gamma ở stage 2 với stage 3 để đo tác động của việc học Sleep.

**Mỗi hàng đo một bước chuyển trong chuỗi ba task, không phải một run riêng chỉ học A → B.**
Bảng tổng hợp các bước chuyển tương ứng từ cả ba thứ tự học, nên hàng **High-Gamma ← BCI** đến từ những thứ tự mà High-Gamma được học trước BCI.

Các giá trị là **mean ± sample SD** trên `n` cell order–seed ghép cặp, không phải `n` subject độc lập; F_rel âm biểu thị cải thiện hiệu năng trên test, còn PED đo thay đổi attribution trên validation.

## Fig. 3 — Performance–PED Decoupling & Paired Reduction

![Fig. 3 — Performance–PED Decoupling & Paired Reduction](figures/figure3_performance_ped.png)

[PDF](figures/figure3_performance_ped.pdf) · [SVG](figures/figure3_performance_ped.svg)

- **Chart (a) — Hiệu năng và cách đọc EEG:** Mỗi điểm ứng với một phương pháp–order–seed–bước chuyển task, bên trái đường dọc 0 là hiệu năng tăng, bên phải là giảm và càng cao thì explanation càng đổi nhiều; vì vậy các điểm cam phía trên bên trái cho thấy Sequential FT làm task cũ tốt hơn nhưng vẫn thay đổi cách sử dụng EEG, còn EWC xanh dương nằm gần đáy biểu thị drift thấp.
- **Chart (b) — Mức giảm drift so với Sequential:** Mỗi điểm là ΔPED = PED của EWC hoặc DER++ trừ PED của Sequential FT trong cùng điều kiện order–seed–hướng chuyển task, nên 0 là bằng nhau, giá trị âm là ít drift hơn và −0.10 nghĩa là PED thấp hơn 0.10 chứ không phải giảm 10%; cả hai phương pháp đều có 21/21 điểm dưới 0.
- **Hộp và hình thoi:** Hộp chứa 50% giá trị giữa, vạch trong hộp là median và hình thoi đen là trung bình 21 chênh lệch; EWC giảm drift nhiều hơn về trung bình nhưng hình chưa đánh giá cái giá về khả năng học task mới, còn các điểm có phụ thuộc nên suy luận thống kê của paper dùng 9 khối order–seed thay vì xem 21 điểm là độc lập.
