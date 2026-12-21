# Protocol đề xuất trước khi đăng ký

Đây là thiết kế nghiên cứu tiếp theo. Chỉ các phép tính ở [pilot](01_PILOT.md) đã chạy. Bất kỳ quyết định nào dựa vào dữ liệu thăm dò phải ghi là quyết định sau khi xem pilot. Khóa phiên bản protocol, hash code, seeds, dữ liệu và tiêu chí loại mẫu trước khi mở cohort xác nhận.

## 1. Câu hỏi và các lời giải thích cạnh tranh

| Câu hỏi | Kết quả phân biệt được | Điều gì bác bỏ cách giải thích hấp dẫn nhất? |
|---|---|---|
| RQ1. Học vận động thực có làm decoder tưởng tượng vận động nhạy hơn với bất đối xứng beta trung tâm? | So sánh cập nhật nhãn đúng với cùng dữ liệu xáo nhãn, hiệu ứng theo vùng và checkpoint | Tăng đồng đều ở cặp đỉnh, theta và beta, hoặc chỉ do tăng thang logit |
| RQ2. Thay đổi đó giúp ai khi chuyển ngày ghi? | Tương tác giữa thay đổi độ nhạy và bất đối xứng beta cá nhân đo độc lập ngày 1, dự báo thay đổi AUC ngày 2 | Mô hình chỉ dịch ngưỡng, không đổi thứ hạng, hoặc tương tác không dự đoán ngoài mẫu |
| RQ3. Decoder đang dùng tín hiệu liên quan tới tay hay hướng nhìn? | Đổi ánh xạ cue–tay, đối chiếu EMG/EOG, phân tích theo thời gian | Tín hiệu đi theo cue khi đảo ánh xạ, hoặc mất sau khi loại chuyển động |

Không giả định drift luôn có hại. Một decoder có thể tăng trọng số cho đặc điểm có ích ở nhóm này nhưng ít ổn định ở nhóm khác. Giả thuyết về cá nhân là phần rủi ro nhất, cần lặp lại độc lập.

## 2. Tách dữ liệu theo mục đích

| Vai trò | Dữ liệu và cách dùng | Khóa chống rò rỉ |
|---|---|---|
| Phát triển | BCI IV-2a tay trái/phải → High-Gamma tay trái/phải, head riêng. Dùng train A01–05, sub-1–7. Validation A06–07, sub-8–11 cho tuning. | Thực nghiệm nhị phân mới. Mô hình bốn lớp cũ chỉ có trong pilot. Hai bộ khác cả site, montage gốc lẫn paradigm. |
| Khám phá ngoài miền | PhysioNet EEGMMIDB train S001–070, MI runs 4/8/12. | Đã xem pilot. Không gọi đây là xác nhận. Phần test cũ đã từng dùng ở dự án trước. Không gộp 105 người thành mẫu mới. |
| Xác nhận | [OpenBMI](https://academic.oup.com/gigascience/article/8/5/giz002/5304369), tối đa 54 người hai ngày. Cố định model nguồn. Chỉ dùng block offline mỗi ngày để giảm nhiễu feedback. | Ngày 1 đo đặc điểm, ngày 2 đo hiệu ứng. Không fine-tune trên OpenBMI, không đổi cửa sổ theo ngày 2. Xác minh trước khi dùng số trial, quyền truy cập, channel names, mốc cue, feedback và pretraining. |
| Phân biệt vận động với site | Cùng người PhysioNet có execution 3/7/11 và imagery 4/8/12 theo [protocol](https://physionet.org/content/eegmmidb/1.0.0/). Thay HG bằng execution cùng nguồn, tách nhóm người cập nhật khỏi nhóm đánh giá. | Hiện có 109 file R04 nhưng 0 R03 trong raw local. Cần tải, kiểm tra cả 3 runs, QC và loader riêng. Cả hai điều kiện vẫn chung cue trái/phải. |
| Xác nhận mạnh nhất | Thu mới với hướng cue và tay bắt chéo, có tín hiệu mắt/cơ. | Cần duyệt đạo đức, consent, power riêng. Nếu không thu, giảm kết luận xuống tín hiệu EEG gắn với tác vụ. |

Áp dụng cùng thứ tự kênh qua tên điện cực, cùng reference, đơn vị và sampling rate. Trước khi train, kiểm tra giao montage thật trên tất cả nguồn. Nếu thiếu kênh, huấn luyện lại toàn bộ nhánh mới trên giao đã khóa. Không nội suy chỉ cho một cohort. Ghi riêng ảnh hưởng của chuyển từ 4 sang 2 lớp. Giữ EEGNet huấn luyện từ đầu làm đối chứng không phụ thuộc nguồn pretraining.

## 3. Estimands

Với $P$ là công suất dB của trial và $h=+1$ cho tay phải, $-1$ cho tay trái, tính trung bình đều hai tay, rồi trung bình đều các run. Đặc điểm cá nhân ngày 1 là

$$
L_i=E_{bal}[h(P_{C4}-P_{C3})]_{13–30\,Hz}.
$$

Không có baseline trước cue trong cache cũ. Để đo ERD theo thời gian phải epoch lại raw. Kiểm tra mốc từng dataset, baseline không chồng trial trước, tránh rò do filter và giữ riêng giai đoạn cue. Đề xuất baseline −1.0 đến −0.2 s nếu dữ liệu cho phép, so sánh 0–0.5, 0.5–1.5 và 1.5–3.5 s sau cue. Cửa sổ muộn là kiểm tra độ bền, không loại được chú ý thị giác kéo dài.

Với $g=z_R-z_L$, tăng biên độ Fourier bên phải theo hệ số $10^{\delta/20}$ và giảm bên trái theo hệ số nghịch đảo, giữ pha. $T_{r,-\delta}$ đảo hướng đó. Định nghĩa

$$
S_{itr}=E_{bal}\left[\frac{g_t(T_{r,+\delta}x)-g_t(T_{r,-\delta}x)}{2\delta}\right],\quad
B_{it}=\frac{S_{it,C3/C4}-S_{it,P1/P2}}{\sigma_{t}}.
$$

Chọn $\delta=0.5$ dB mỗi bên. Mẫu số đạo hàm là độ thay đổi tham số can thiệp, không phải thay đổi hiệu hai kênh. $\sigma_t$ ở nghiên cứu xác nhận lấy từ SD logit trên tập hiệu chuẩn nguồn cố định tại mỗi checkpoint. Pilot dùng SD trên tập đích nên không chuyển thẳng trị số làm ngưỡng. Báo cáo song song giá trị thô, giá trị chuẩn hóa và kiểm tra thay đổi slope khi δ = 0.25, 1.0. Nếu SD bằng 0 ghi decoder suy biến. Đối chiếu thêm biến đổi bảo toàn tổng năng lượng cặp, đưa dữ liệu về cùng reference sau can thiệp và kiểm tra phân bố ngoài miền. P1/P2 cũng có thể mang thông tin cảm giác vận động.

**Đối chiếu chính RQ1.** Trên ngày 1, lấy trung bình seed của từng người trước suy luận.

$$
D_i=(B_{after}-B_{before})_{true}-(B_{after}-B_{before})_{shuffle}.
$$

Một hiệu ứng có hướng đòi hỏi cả thay đổi C3/C4 và đối chiếu vùng cùng được báo cáo. Nếu chỉ P1/P2 giảm thì viết rõ điều đó. Giữ đối chiếu không cập nhật và replay task cũ để phân biệt học với nhiễu optimizer. Nhãn xáo có thể làm thay đổi gradient norm và độ khó, nên không đủ một mình để kết luận cơ chế.

**RQ2.** Đo $D_i$ ở nửa B ngày 1, $L_i$ ở nửa A, đảo hai nửa rồi trung bình chéo. Dùng phân chia block thời gian nếu có đủ hai lớp. Tính $Y_i$ giống đối chiếu D nhưng thay B bằng AUC tay phải ngày 2. Với checkpoint xuất phát chung, hai số trước cập nhật triệt tiêu. Fit hồi quy sau khi center biến liên tục

$$
Y_i=\alpha+\beta_L L_i+\beta_D D_i+\beta_I L_i D_i+\beta_0 AUC_{i,day1,before}+\epsilon_i.
$$

Kỳ vọng $\beta_I>0$ chỉ là giả thuyết. Báo cáo hệ số, CI HC3, điểm ảnh hưởng, độ phân tán D và độ lặp L giữa nửa. Nếu D gần hằng hoặc độ lặp thấp, không chia cao/thấp tùy ý. So dự báo ngoài mẫu bằng leave-one-participant-out, chuẩn hóa trong fold, so MAE với mô hình bỏ tương tác. BA ngưỡng cố định, ROC-AUC, calibration và tỷ lệ dự đoán phải phân biệt sai ngưỡng với mất phân tách. Không gọi đây là mediation.

## 4. Ma trận chạy có thứ tự

| Giai đoạn | Số lần chạy dự kiến | Quyết định |
|---|---:|---|
| E0. Kiểm tra code trên tín hiệu mô phỏng | Không train EEG | Tín hiệu beta đối bên, tín hiệu chỉ ở mắt và nhiễu trắng. Đảo nhãn/điện cực phải đảo dấu theo định nghĩa. δ = 0 phải khôi phục input tới sai số float. Kiểm tra derivative với decoder log-power tuyến tính đã biết. |
| E1. Smoke test nguồn | 1 seed, tái dùng nếu protocol không đổi | Kiểm tra head, không rò nhãn, dữ liệu/tần số, checkpoint before chung, học được task mới, wall time, peak VRAM. Không xem OpenBMI. |
| E2. Main | 2 kiến trúc × 5 seeds × (1 stage MI + 3 stage nhánh) = 40 stage | CBraMod và EEGNet. Ba nhánh HG thật, HG xáo trong từng người và acquisition, tiếp tục MI. No-update tái dùng before. |
| E3. Kiểm tra site | Thêm 2 × 5 × 2 = 20 stage | Execution PhysioNet thật/xáo trên cùng tập người nguồn. Dùng OpenBMI làm đích độc lập. So nhất quán giữa nguồn. |
| E4. Xác nhận ngày 2 | Inference, không train thêm | Mở theo protocol đã khóa, báo cáo cả kết quả âm và mất mẫu. |
| E5. Phân ly cue | Thí nghiệm riêng | Yếu tố 2 × 2 hướng cue × tay, block thuận/nghịch counterbalance, thêm cue-only, mắt và EMG. Giải mã xuyên ánh xạ, phân tích confound task rule và độ khó. |

Giữ seeds 3407, 42, 2026, 7, 123 như lựa chọn kỹ thuật, không suy luận trên seed. Mỗi stage 2,500 updates × batch 64 theo baseline là điểm xuất phát, tương ứng 100k updates E2 và 50k E3. Chọn ngân sách theo đường học validation nguồn cho mỗi kiến trúc trước xác nhận. Dùng optimizer và trạng thái khởi tạo giống nhau giữa nhánh trong một kiến trúc. Ghi checkpoint 0/250/1000/2500 để xem thời điểm xuất hiện, so sánh chính ở cuối. Ước lượng GPU-giờ bằng số stage nhân median thời gian/stage theo từng kiến trúc cộng inference đo ở E1. Không suy thời gian từ số GPU.

## 5. Suy luận và giới hạn

- Đơn vị người. Resample cả người cùng mọi ngày, nhánh và seed. CI percentile 10,000 lượt cho mean D, kiểm định t ghép cặp hai phía ở mức 0.05 và kiểm tra độ nhạy bằng sign test. Báo riêng phân tán qua seeds và leave-one-seed-out. CI theo người có điều kiện trên bộ model đã huấn luyện.
- Chỉ một primary, CBraMod, beta, C3/C4 trừ P1/P2, HG thật trừ xáo. EEGNet là replication. Mu, theta, dose, thời điểm và vị trí khác là secondary, Holm cho family đã định hay cluster permutation cho map thăm dò. Không chọn ROI từ map xác nhận.
- Với paired t-test hai phía 0.05, power lý tưởng theo phân bố t không trung tâm cho $d_z=0.3/0.4/0.5$ lần lượt là 21/34/49% khi n=17, 58/82/95% khi n=54 và 70/91/99% khi n=70. Đây không phải power của tương tác. Trước khi nâng RQ2 thành confirmatory, mô phỏng mất mẫu, độ tin cậy và tương quan giữa L,D trên development. Nếu không đủ power, báo CI thăm dò, không lấy thêm seed thay người.
- Báo cáo tất cả người đạt QC kỹ thuật khóa trước, không loại người BA thấp. Log thiếu ngày, kênh lỗi, trial còn lại mỗi tay, predictor suy biến, số người theo cohort. Kiểm tra lại điều kiện sử dụng và đạo đức của mỗi nguồn.
