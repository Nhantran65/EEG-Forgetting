# Phương án ưu tiên nếu đích là The Journal of Neuroscience

**Câu hỏi độc lập** · *Which components of hand-specific beta lateralization generalize from executed to imagined movements when the visual instruction is reversed?*

Đối tượng suy luận là người. Một hiệu ứng đối bên cần tách được ba biến: bên kích thích thị giác, tay dự định và vận động thật. Khi tay và cue luôn đi cùng nhau như ở nhiều bộ public, hồi quy thêm covariate không thể tách hoàn toàn chúng. [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) đặt target bên trái/phải. [OpenBMI](https://academic.oup.com/gigascience/article/8/5/giz002/5304369) dùng mũi tên. Đây là lý do đầu tư thí nghiệm mới nếu mục tiêu là cơ chế.

## Thiết kế khả thi để thảo luận với phòng lab

- Hai ngày, mỗi ngày có imagery và execution. Dùng luật thuận và nghịch đã counterbalance giữa người. Ví dụ mũi tên trái trong block thuận quy định tay trái, trong block nghịch quy định tay phải. Chia nhiều mini-block, đổi thứ tự để không gắn một luật với đầu/cuối buổi. Cân bằng từng tổ hợp cue × tay × mode. Phân tích riêng chi phí đổi luật, đo độ chính xác hiểu luật và mệt mỏi.
- Bắt đầu với fixation và baseline, cue ngắn, khoảng chuẩn bị jitter, rồi go trung tính. Giữ màn hình như nhau khi thực hiện. Bổ sung trial cue-only yêu cầu nhìn, không chuẩn bị tay và no-go bất ngờ sau chuẩn bị. Không gộp hai loại này vì ức chế cũng sinh đáp ứng. Counterbalance cue ký hiệu trung tính như một robustness check nếu đủ thời lượng.
- Ví dụ để pilot logistics: 2 mode × 2 luật × 2 hướng × 20 trial = 160 trial tác vụ/ngày, thêm 40 control. Với chu kỳ trung bình 9 s, khoảng 30 phút ghi tác vụ chưa tính nghỉ, hướng dẫn và lắp điện cực. Đây là ngân sách thử, điều chỉnh bằng độ lặp và tỷ lệ loại thực tế. Không suy cỡ mẫu người từ số trial.
- Thu ≥64 EEG nếu có, EOG ngang/dọc, EMG hai cẳng tay, đánh dấu thời điểm chuyển động, lực hoặc gia tốc nếu có. Ghi tay thuận, chất lượng tưởng tượng, điều kiện mắt và mốc trigger. Khóa QC bằng pilot riêng, làm mù với hiệu ứng chính. Trình duyệt đạo đức và đồng thuận trước tuyển.
- Chia người pilot, phát triển, xác nhận trước phân tích. Không tuyển theo mức BA. Chọn n xác nhận bằng mô phỏng hiệu ứng tối thiểu có ý nghĩa, tương quan nội cá nhân, dropout và mất trial, tách người giữa train/test. Phân tích chính về tín hiệu không cần train mạng.

## Định nghĩa trước kết quả có thể bác bỏ

1. **Primary signal test.** Với tín hiệu $b=10\log_{10}(P_{C4}/P_{C3})$ sau trừ baseline cùng trial, tính $H=(\bar b_R-\bar b_L)/2$ theo tay chủ đích với trọng số bằng nhau cho hai hướng cue. Dùng cửa sổ chuẩn bị cố định trước go và trước EMG. Đánh giá H của imagery ở ngày 2 bằng CI theo người. So riêng hiệu cue khi cân bằng tay. Chú ý quan hệ tay = cue × luật nếu mã hóa ±1. Không fit đồng thời tay và tương tác cue × luật như hai biến độc lập.
2. **Cross-mode generalization.** Học hướng phân biệt tay từ execution ngày 1, kiểm tra imagery ngày 2 với luật đảo. Chạy cả hai chiều luật, tránh train/test cùng trial. So với within-imagery cùng số trial, decoder chỉ dùng EOG/EMG và cue-only. Báo cả mean, dấu từng người, khoảng tin cậy và permutation giữ block. Nếu chỉ giải mã tốt ở luật thuận thì chưa tách được hướng nhìn.
3. **Time and specificity.** Phân biệt chuẩn bị trước go, hành động và beta rebound sau khi ngừng. Chỉ gọi rebound khi có đủ thời gian hậu vận động và đối chứng nghỉ. So CAR và surface Laplacian nếu montage cho phép. Không gọi C3/C4 là nguồn M1 đã định vị.
4. **Model analysis.** Đặt thí nghiệm thay đổi decoder ở vai trò cầu nối. Test cùng tín hiệu với EEGNet và CBraMod, so hướng đạo hàm với H ngày khác. Nếu độ nhạy decoder đổi mà H không ổn định, chỉ kết luận về decoder.
5. **Phân biệt vắng bằng chứng với tương đương.** Chỉ gọi imagery và execution tương đương nếu đã chọn biên tương đương có lý do và CI nằm trong biên. Không dùng p > 0.05 để nói hai cơ chế giống nhau.

## Figures riêng cho tuyến này

Fig. 1 thiết kế cue × tay và timing EOG/EMG. Fig. 2 beta theo thời gian ở hai luật, mu và theta làm đối chiếu. Fig. 3 generalization matrix mode × luật × ngày. Fig. 4 phân rã phần giải mã theo tay, cue và artifact. Fig. 5 so độ nhạy model với tín hiệu từng người. Không thêm bảng PED cũ để lấp khoảng trống.

Nếu OpenBMI chưa đủ baseline hoặc không có đảo cue, chỉ dùng cho replication phần lateralization/transfer tương thích. Hạn chế đó phải xuất hiện ngay cạnh kết quả. Đây là **phương án thay thế** cho thiết kế public-data ở [02](02_EXPERIMENTS.md). Chọn một primary duy nhất trước khi xem dữ liệu xác nhận.
