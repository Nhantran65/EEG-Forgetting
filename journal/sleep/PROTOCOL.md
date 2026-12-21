# Đề cương journal và lựa chọn theo JUFO

## Tạp chí

Đối chiếu [cổng JUFO của TSV và CSC](https://www.tsv.fi/en/assessment-and-openness/assessment-of-publication-channels/jufo-portal), [export chính thức](https://jufo-rest.csc.fi/v1.1/) và [snapshot 12 journal](jufo.csv) ngày 21/12/2026. Thứ tự dưới đây ưu tiên JUFO, sau đó mức độ phù hợp với bằng chứng dự kiến. Q1 được tra riêng theo SJR, chưa xác nhận JCR hiện hành của trường.

| Ưu tiên | Journal và hồ sơ JUFO | JUFO 2026 | Đối chiếu SJR 2025 | Điều kiện để chọn |
|---|---|---:|---|---|
| 1 | [Clinical Neurophysiology](https://jufo-rest.csc.fi/v1.1/kanava/53610) | 3 | [Q1 Neurology (clinical), 97/408](https://www.scimagojr.com/journalsearch.php?q=14900&tip=sid) | Cần liên hệ tín hiệu EEG và ý nghĩa bệnh học. Không chọn nếu chỉ mới tính lại metric. |
| 2 | [SLEEP](https://jufo-rest.csc.fi/v1.1/kanava/67178) | 2 | [Q1 Behavioral Neuroscience, 5/94](https://www.scimagojr.com/journalsearch.php?clean=0&q=19830&tip=sid) | Phù hợp nhất nếu câu chuyện chính là độ tin cậy của cấu trúc giấc ngủ, nhiều chuyên gia và sai lệch theo đêm. [Scope](https://academic.oup.com/SLEEP/pages/About). |
| Khác | [PLOS Computational Biology](https://jufo-rest.csc.fi/v1.1/kanava/65159) | 3 | [Q1 Modeling and Simulation](https://www.scimagojr.com/journalsearch.php?clean=0&q=4000151810&tip=sid) | Chỉ cân nhắc khi có kết quả sinh học có thể khái quát, không dùng Q1 ngành mô hình hóa để thay Q1 Neuroscience. |

[TSV xác nhận loại cấp 3 từ 2027](https://www.tsv.fi/en/arviointi-ja-avoimuus/julkaisukanavien-arviointi/julkaisufoorumi/julkaisufoorumin-luokituksen-kaytto-julkaisutiedonkeruussa). [Phân loại áp dụng theo năm xuất bản](https://www.tsv.fi/en/assessment-and-openness/assessment-of-publication-channels/publication-forum/levels-of-publication-channels). Với bài dự kiến ra năm 2027 hoặc sau đó, mục tiêu là **cấp 2 của năm xuất bản**. Dữ liệu lịch sử đã tải chưa có hàng năm 2027 cho các kênh này. Tra lại trước khi submit và khi bài ra. Nếu Clinical Neurophysiology và SLEEP cùng cấp 2, ưu tiên SLEEP cho thiết kế hiện tại vì đúng ngành và đúng phạm vi nghiên cứu. Nếu trường bắt buộc neuroscience Q1 theo category, ưu tiên SLEEP ngay từ đầu. Không mặc định mọi kênh cấp 3 cũ tự động giữ hạng cao nhất.

## Khoảng trống cần bảo vệ trước reviewer

| Nghiên cứu gần nhất | Điều đã biết | Phần cần làm thêm |
|---|---|---|
| [Sleep Revolution](https://doi.org/10.1111/jsr.13956) | Bất đồng giữa chuyên gia liên quan tới các giai đoạn chuyển. | Đo sai lệch của số chuyển khi thay đổi cách tổng hợp và khi giữ nguyên mốc mà thay người chấm. |
| [Hypnodensity overview](https://www.frontiersin.org/journals/sleep/articles/10.3389/frsle.2023.1163477/full) và [multi-label scoring](https://academic.oup.com/sleep/article/46/5/zsad028/7034145) | Xác suất từng epoch, độ mơ hồ và tính liên tục đã được nghiên cứu. | Xác định khi nào phân bố từng epoch đủ dự báo và khi nào cần thông tin chuyển của cùng người. Phải so với chỉ số continuity đã công bố. |
| [Large-scale automated staging](https://pmc.ncbi.nlm.nih.gov/articles/PMC6251659/) và [StageGuard, preprint](https://arxiv.org/abs/2607.23284) | Smoothing làm thay đổi mức phân mảnh và đã có decoder ràng buộc chuyển. | Kiểm tra đồng thời chuyển bỏ sót, chuyển thừa và việc giữ chuyển có tín hiệu. Không coi ít chuyển hơn luôn tốt. |
| [PSG-IPA paper](https://doi.org/10.1371/journal.pone.0275530) và [Dreem](https://ieeexplore.ieee.org/document/9146268/) | Đã so agreement, hiệu năng tự động và chấm có trợ giúp. | Đánh giá ở mức cặp epoch có cùng người chấm và hậu quả trên chỉ số từng đêm. Không tuyên bố lần đầu so AI với người. |

Đây là rà soát có mục tiêu. Đối chứng độc lập minh họa mất liên hệ thời gian. Nó không đại diện mọi cách dùng hypnodensity. Các số pilot không đủ để tuyên bố phương pháp mới vượt mọi decoder hoặc có giá trị lâm sàng.

## RQ và thí nghiệm tiếp theo

**RQ1.** Đếm chuyển khi theo cùng người khác bao nhiêu so với khi chỉ giữ tỷ lệ phiếu? Phần mô tả đã chạy. Cần tách các hướng W↔N1, N1↔N2, N2↔N3 và REM↔Wake. Kiểm tra cả cấu hình ba lớp W/NREM/REM. Nếu hiệu ứng chủ yếu biến mất sau gộp N1–N2, giới hạn kết luận ở bất đồng staging chi tiết.

**RQ2.** Trên một cohort mới, thêm thông tin về chuyển tiếp khi huấn luyện có giảm sai số số lần chuyển của từng đêm so với các baseline mạnh? Đây là primary đề xuất. [ISRUC-SLEEP cohort I](https://sleeptight.isr.uc.pt/index.html%40page_id%3D48.html) công bố 100 người có rối loạn giấc ngủ, hai chuyên gia. Chưa tải hay QC. Tách scoring scheme, reference, channel names, thời gian lights-off, filter và missing labels. Không giả định hai người là panel 5 người, không dùng 1 người để tạo đặc trưng dự báo người kia như thí nghiệm 4→1.

**RQ3.** Các ranh giới do người và model cùng xác định có đi kèm thay đổi tín hiệu phù hợp với hướng chuyển không? Ví dụ N2→N3 có thay đổi công suất chậm ở vùng trán hay không sau khi cân bằng thời điểm trong đêm và độ dài bout? Đối chiếu N3→N2, chuyển chỉ model phát hiện và mốc giả trong cùng giai đoạn. Nhãn N3 vốn dựa trên sóng chậm, nên đây là kiểm tra tính phù hợp có nguy cơ vòng tròn. Ưu tiên thêm tín hiệu không cấp cho model, ví dụ đặc trưng nhịp tim từ ECG nếu kênh và chất lượng cho phép, hoặc arousal được chuyên gia đánh dấu độc lập. Không suy cơ chế bệnh từ nhãn hoặc đồng nhất thay đổi nhãn với arousal.

### Ma trận chạy tối thiểu

1. **Kiểm tra khả thi không GPU.** Tải manifest và kiểm tra mapping tín hiệu–hypnogram từng nguồn. Đối chiếu lỗi ba ID DOD-H. Kiểm tra số người, electrode chung, số cặp hợp lệ, khoảng nghỉ và quyền dùng. Dùng 5 PSG-IPA làm pilot. Dùng Dreem làm development vì đã xem số. Chưa mở nhãn đích để chọn thiết kế.
2. **Đối chứng.** Trên Dreem split theo người, giữ nguyên encoder và input cho mọi nhánh. So argmax, HMM fit từ train và decoder có duration prior với mô hình nhiều đầu. Cả ba baseline đầu có thể dùng chung logits. Khóa một baseline mạnh bằng validation nguồn. Kiểm tra sensitivity với smoothing matched theo số chuyển trên validation nguồn.
3. **Nhánh đề xuất.** Dùng EEG nhiều epoch. Học phân bố stage và xác suất đổi từ tín hiệu với loss trung bình theo đêm $CE(p_t,\hat p_t)+\lambda BCE(q_t,\hat q_t)$. So với λ=0 và nhánh cùng tham số dùng target u thay q. Không cung cấp phiếu người chấm cho inference. Một lựa chọn chặt hơn là dự báo ma trận 5×5 nhãn kề nhau và lấy một trừ tổng đường chéo. Khi giải mã thành chuỗi cần ràng buộc nhãn chung giữa hai cặp liên tiếp. Tách kết quả xác suất và kết quả sau decoding.
4. **Ngân sách.** Một backbone gọn và ba điều kiện λ=0, q, u × 5 seeds = 15 fits cho cấu hình đã chọn, chưa tính tuning. Dùng cùng subject split, minibatch và compute. Thêm backbone thứ hai chỉ sau khi kiểm tra được hiệu ứng ở validation nguồn. Có thể dùng CBraMod cho sensitivity. Không cần tái chạy continual matrix cũ.
5. **Xác nhận độc lập.** Khóa trước một comparator, một checkpoint rule, ngưỡng và mã QC. Đánh giá một lần trên ISRUC. Đơn vị là người, trung bình seed trong người. Sai số chính là trị tuyệt đối của hiệu số chuyển dự đoán và trung bình hai người chấm, trên 100 cặp. Đối chiếu thêm trung bình hai sai số tuyệt đối để thấy tác động của việc lấy trung bình tham chiếu. Báo chênh lệch ghép cặp cùng CI bootstrap theo người. Kiểm tra trước cỡ mẫu bằng SD chênh lệch development và ngưỡng ý nghĩa do nhóm ngủ xác lập. Không suy power từ tổng số epoch.
6. **Điều kiện tiếp tục.** Chỉ kết luận cải thiện nếu giảm sai số đêm so với baseline mạnh và không làm mất chuyển được hỗ trợ theo tiêu chí đã khóa. Báo exact F1 và F1 dung sai ±1 epoch với ghép một-một, kappa/BA, calibration, bias có dấu, Bland–Altman, người bất đồng lớn nhất và độ bền theo nhóm. Kiểm tra lại trên scorer riêng, không chọn scorer thuận lợi. Nếu q không thắng u hay baseline, bỏ tuyên bố algorithmic novelty. Nếu kết quả cũng không ảnh hưởng đến diễn giải giấc ngủ, dừng ở technical report.

## Figure plan và overlap

1. **Fig. 1** · Hai panel có cùng phân bố phiếu từng epoch nhưng một panel giữ nguyên và một panel đổi toàn bộ. Gắn cận L/U và ví dụ thực sau QC.
2. **Fig. 2** · [Dữ liệu đã đo](evidence.pdf). Bổ sung paired distributions, cỡ mẫu và phân rã N1.
3. **Fig. 3** · [Sáu mô hình](models.pdf). Thêm per-night Bland–Altman và sai số ranh giới thật/thừa.
4. **Fig. 4** · EEG/ECG khóa theo thời điểm chuyển và mốc giả, tách hướng chuyển.
5. **Fig. 5** · External validation, sai số thiết kế trước, đối chứng mạnh, trade-off giữ ranh giới và tổng số chuyển.
6. **Table I–II** · QC, số người và phương pháp chấm. Kết quả paired primary và ablations. Supplement gồm mô tả missingness, seed, mapping ID, test chống rò rỉ, đối chiếu bài cũ.

Đề xuất dùng PSG-IPA, Dreem và ISRUC cho bài chính. Cả ba nguồn nằm ngoài ma trận chính cũ. Không dùng lại con số, bảng, hình, PED hoặc kết luận chính của REED-EEG. Phân tích Sleep-EDF hậu kiểm để nội bộ và mô tả nguồn gốc giả thuyết khi cần. Nếu công trình này phát triển từ bài trước, dẫn và khai báo đúng mức dùng lại. Mục tiêu ≤30% vẫn cần kiểm kê claim, code, dữ liệu, hình và đo similarity trên bản viết cuối. Không suy tỷ lệ từ số file hoặc dựa riêng vào cách diễn đạt.
