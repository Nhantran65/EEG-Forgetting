# REED-EEG · Hai hướng nghiên cứu journal

[Motor EEG](#motor-eeg) · [Sleep EEG, kết quả đa chuyên gia và xếp hạng JUFO](sleep/README.md)

[Tải artifact HTML tương tác](https://raw.githubusercontent.com/Nhantran65/EEG-Forgetting/master/journal/artifact.html) · Lưu file rồi mở bằng trình duyệt để xem ngoại tuyến và chuyển giữa tám chỉ số pilot vận động. Chọn **Sleep** ở đầu trang để đọc phân tích giấc ngủ. Nếu repo yêu cầu đăng nhập, mở [artifact.html](artifact.html) trên GitHub và chọn **Download raw file**.

## Motor EEG

**Khuyến nghị.** Nếu dùng dữ liệu công khai, ưu tiên **NeuroImage** với câu hỏi liệu tăng độ nhạy của decoder với bất đối xứng beta trung tâm sau học vận động thực có dự báo phân biệt tưởng tượng tay trái/phải ở ngày ghi khác hay không. Nếu có thể thu EEG mới, ưu tiên [thí nghiệm đảo cue](05_NEUROSCIENCE_STUDY.md) cho **The Journal of Neuroscience**. Chưa có cơ sở hứa hẹn kết quả hay chấp nhận bài.

## Phát hiện đã đo, chưa xác nhận

![Độ nhạy beta tăng, hiệu năng chuyển miền giảm trong pilot](probe.png)

Dùng head BCI có sẵn trên 3,150 trial PhysioNet thuộc train của 70 người. Sau khi học High-Gamma, hiệu độ nhạy beta C3/C4 trừ P1/P2 chuẩn hóa tăng từ **0.01318 lên 0.02796 SD/dB**, trong khi **BA giảm 60.32% → 57.93%**, **AUC giảm 0.6467 → 0.6168**. Cả ba seed cùng chiều. Chưa có đối chứng xáo nhãn, chưa thể gán thay đổi hiệu năng cho beta. Đây là ví dụ để đặt giả thuyết, không phải kiểm định xác nhận.

Bài trước mô tả độ trôi của phân bố reliance dương. Phép đo đó bỏ hướng tác động của từng tay và tổng độ lớn. Hai decoder có thể có PED nhỏ mà phản ứng với việc tăng beta bên phải khác nhau. Kết quả mới cần đánh giá cả hướng, vùng, khả năng lặp lại và hiệu quả trên người chưa dùng để phát triển.

## Quyết định đầu tư

| Hướng | Điểm mới | Rủi ro và khuyến nghị |
|---|---|---|
| A. Transfer qua ngày trên dữ liệu công khai | Đặc điểm từng người ngày 1, mô hình nguồn, dự báo ngày 2, true vs shuffled và hai kiến trúc | Khả thi trước. Nếu không vượt kiểm tra đặc hiệu/độ lặp, ưu tiên bài phương pháp hoặc báo kết quả âm. |
| B. Thu mới tách hướng cue và tay | Tương phản sinh lý do thiết kế, đo mắt/cơ, khái quát qua luật | Mạnh nhất về neuroscience và ít dùng lại nhất. Chọn nếu có phòng lab và ngân sách. |
| C. Thêm regularizer bảo toàn beta | Thử penalty trên chênh sensitivity trước/sau ở anchor train. So với distillation logits, placebo vùng khác và matched compute. | Chỉ làm khi đã biết tính hữu ích. Pilot cho thấy tăng sensitivity có thể đi cùng giảm AUC. Không tối ưu và đánh giá duy nhất bằng cùng một probe. |
| D. Thêm seeds/backbones vào ma trận PED | Tăng kiểm tra độ bền của nghiên cứu cũ | Hợp với supplement. Không đủ làm luận điểm mới. Joint-reference gate cũ trượt 2/3 seed HG, không dùng làm ground truth. |

## Vì sao cần thay câu hỏi?

- [CLEX](https://doi.org/10.1016/j.neucom.2024.127960) đã dùng tham chiếu offline và [SHAPC](https://doi.org/10.1109/CVPRW63382.2024.00566) đo sự nhất quán attribution qua học liên tục. [EvoBrain](https://arxiv.org/abs/2606.01767) đặt bài toán cross-task EEG. Kiểm tra lại trạng thái preprint trước khi trích. Offline comparator hữu ích khi tuyên bố alignment với joint training, không bắt buộc cho câu hỏi tay–cue.
- [Schirrmeister và cộng sự](https://pmc.ncbi.nlm.nih.gov/articles/PMC5655781/) đã perturb phổ đầu vào và quan sát dự đoán decoder vận động. [Ravindran & Contreras-Vidal](https://doi.org/10.1038/s41598-023-43871-8) dùng ground truth mô phỏng để benchmark EEG explanations. Không tuyên bố phát minh spectral perturbation. Phần cần chứng minh là quan hệ giữa cập nhật model, tín hiệu từng người và chuyển ngày.
- [Pfurtscheller và cộng sự](https://pubmed.ncbi.nlm.nih.gov/9469657/) gợi ý hoạt động đối bên trong imagery. [McFarland và cộng sự](https://pubmed.ncbi.nlm.nih.gov/10791681/) cho thấy phân bố mu và beta khác nhau và imagery không đơn giản là phiên bản yếu của execution. [Nghiên cứu so sánh theta/beta](https://pubmed.ncbi.nlm.nih.gov/33647383/) củng cố lý do tách giai đoạn và mode. Không mặc định beta mạnh luôn tốt.
- [Haufe và cộng sự](https://pubmed.ncbi.nlm.nih.gov/24239590/) phân biệt mô hình giải mã với diễn giải tín hiệu. [Benchmark NeuroImage](https://doi.org/10.1016/j.neuroimage.2023.120109) phân biệt faithfulness và plausibility. Một bản đồ nhìn hợp sinh lý chưa đủ chứng minh decoder dùng đặc điểm đúng hoặc ổn định trên ngày khác.

## Lộ trình đọc và thực hiện

1. [Hai pilot và mã tái lập](01_PILOT.md). Xác minh hướng nhãn, kênh và kiểm tra nhiễu trước khi chạy lớn.
2. [Protocol public-data](02_EXPERIMENTS.md). Trước tiên kiểm tra quyền và montage OpenBMI, test perturbation trên tín hiệu mô phỏng, sau đó smoke test một seed. Nếu pass, khóa ma trận 40 stage, thêm 20 cho kiểm tra site. Không mở ngày 2 để chọn model.
3. [Storyboards và bố cục](03_FIGURES_AND_PAPER.md). Năm hình, hai bảng, caption, dữ liệu và appendix.
4. [Q1 và overlap](04_VENUES_OVERLAP.md). Chưa thể chứng nhận ≤30%. Nếu tính theo bộ dữ liệu thì phương án A vượt ngưỡng. Chọn B cho yêu cầu đó.
5. [Thiết kế thu mới](05_NEUROSCIENCE_STUDY.md). Khóa một primary riêng cho cơ chế thần kinh trước khi thu.

## Hồ sơ tìm kiếm

Ngày 21/12/2026, bốn nhánh độc lập trong một batch theo [outline](outline.yaml). Tổng cộng 42 bản ghi nguồn trước khử trùng. Đây là rà soát có mục tiêu, không phải systematic review. Các JSON là ghi chú nguồn và đề xuất độc lập bằng tiếng Anh. Khi có nhiều phương án, dùng quyết định trong tài liệu tiếng Việt. Ví dụ snapshot PhysioNet curated 103 người và split local 105 người là hai phiên bản khác nhau. Không gộp chúng hoặc gọi là hai replication.

- [Motor](results/Motor.json) · 14 nguồn về sinh lý và đối chứng.
- [Prior](results/Prior.json) · 9 nguồn về CL, XAI và điểm mới.
- [Datasets](results/Datasets.json) · 8 nguồn về cohort, dữ liệu và tiền huấn luyện.
- [Venues](results/Venues.json) · 11 bản ghi về venue, quartile và chính sách.

Các mục chưa chắc chắn được đánh dấu trong risks, đặc biệt quyền từng phiên bản dữ liệu, overlap pretraining ở cấp người, xếp hạng JCR mới và prior-publication policy. Đối chiếu [bản đồ REED-EEG](../papers/01_PAPER_MAP.md) khi viết disclosure. Chưa sửa hay gửi bài cũ.
