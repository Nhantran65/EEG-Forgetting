# Cấu trúc bài và storyboard

**Working title** · *Does motor execution training change how EEG decoders use lateralized beta activity during motor imagery?*

**Running title** · *Sensorimotor beta and cross-session EEG decoding*

Giữ tên dạng câu hỏi đến khi có dữ liệu độc lập. Nếu không có đối chứng cùng nguồn, thay “motor execution training” bằng “cross-dataset adaptation”. Tránh đặt “neural reorganization” vì bộ não người tham gia không được đo trước và sau việc huấn luyện mạng.

## Design logic

```mermaid
flowchart LR
 A[Source imagery decoder] --> B[True movement labels]
 A --> C[Within-recording shuffled labels]
 A --> D[Continue imagery]
 E[New participants day 1] --> F[Independent hand contrast L]
 E --> G[Signed decoder response B]
 B --> G
 C --> G
 D --> G
 G --> H[Matched contrast D]
 F --> I[Participant-level prediction]
 H --> I
 I --> J[Locked day 2 AUC change]
 K[Reversed cue mapping and EMG] --> L[Hand vs cue specificity]
```

## Năm hình chính, hai bảng

Các panel dưới đây là kế hoạch. Không vẽ điểm giả cho kết quả chưa có. Dùng [pilot A](pilot.pdf) và [pilot B](probe.pdf) như hình nội bộ để quyết định đầu tư. Vẽ lại từ cohort xác nhận với CI theo người khi viết bài.

| Hình | Panel và dữ liệu cần lưu | Câu hỏi mà người đọc có thể tự kiểm tra |
|---|---|---|
| 1. Study design | a) timelines cue và baseline từng nguồn. b) ba nhánh cùng checkpoint khởi đầu, thêm đường no update. c) ma trận ngày × vai trò dữ liệu và mức phân tích. | Ai được dùng để train, chọn metric và xác nhận? |
| 2. Signal phenotype | a) scalp maps cùng scale đối xứng của tương phản tay phải/trái theo thời gian. b) time–frequency C3/C4 và P1/P2 có baseline. c) paired dots ngày 1–2, identity line và độ lặp. | Có tương phản sinh lý lặp lại được theo người, có trước cue hoặc chỉ xuất hiện sớm? |
| 3. Model sensitivity | a) hướng tăng/giảm biên độ từng cặp điện cực. b) dose–response theo nhánh. c) forest plot của D, kèm hai thành phần trung tâm và đỉnh, CI theo người, phân lớp kiến trúc. | Hiệu ứng có đặc hiệu vùng, dải, nhãn và còn sau chuẩn hóa? |
| 4. Functional relevance | a) thay đổi AUC và BA ngày 2. b) Y theo L, đường fitted tại D phân vị 25/75 nếu đủ dữ liệu, giữ biến liên tục. c) paired error full vs reduced trên người giữ ra ngoài. | Hiệu ứng có giá trị dự báo ngày khác hay chỉ thay threshold? |
| 5. Rival explanations | a) true/shuffle theo nguồn HG và PhysioNet. b) sớm/muộn và có/không loại EOG/EMG. c) ma trận train–test thuận/nghịch cue nếu thu mới. | Khi đổi cue còn đi theo tay không? Nếu thiếu panel c, caption phải nói còn nhiễu cue. |
| Table 1 | N tuyển, N đủ ngày, exclusions, trial mỗi tay, montage, ngày, feedback, thông tin tiền huấn luyện. | Mẫu nào thực sự độc lập? |
| Table 2 | Estimand, đơn vị, n người, hiệu ứng và CI, baseline và learned-task performance, multiplicity, nhánh kiểm chứng. | Model có thật sự học tác vụ mới và cỡ hiệu ứng có ý nghĩa thực tế? |

### Caption drafts

1. *Training branches and participant separation. All adaptation branches start from the same imagery checkpoint. Day-one measurements are separated from the day-two transfer outcome.*
2. *Hand-dependent EEG power across recording days. Each participant contributes equally to the hemisphere contrast. The shaded interval marks the prespecified analysis window.*
3. *Directional sensitivity to bilateral beta modulation. Paired contrasts compare real and shuffled movement labels at central and parietal sites. Intervals resample participants with all conditions retained.*
4. *Cross-day transfer and individual differences. Day-one lateralization and model sensitivity enter a participant-level prediction of day-two discrimination. Prediction errors are evaluated on held-out individuals.*
5. *Sensitivity to alternative explanations. Panels compare recording sources, time windows and artifact controls.* Bổ sung cue reversal chỉ khi có dữ liệu.

### Bố cục viết

- **Introduction.** Mở bằng tính biến thiên giữa người và ngày của tín hiệu sensorimotor. Sau đó trình bày sự khác nhau giữa đặc điểm tín hiệu và hàm quyết định. Nêu giới hạn cue và lý do cần đối chiếu nhãn, rồi mới dẫn REED-EEG ở vai trò tiền đề.
- **Methods.** Participants/provenance → EEG preprocessing → day separation → paired training branches → bilateral intervention → preregistered primary and sensitivity analyses. Khóa bảng mapping nhãn trái/phải và hướng dấu.
- **Results.** QC và attrition, phenotype có lặp không, ước lượng D, hiệu quả dự báo ngoài mẫu, cuối cùng là điều kiện bác bỏ. Báo cả null result và mức học task mới. Không dùng headline pilot thay kết quả xác nhận.
- **Discussion.** Tách ba câu hỏi về tín hiệu trong EEG, độ nhạy của decoder và hiệu năng. Nếu D tăng nhưng AUC giảm, thử global shift, feature redundancy, cue, sai khớp phân bố. Nếu không lặp lại thì ghi pilot phụ thuộc miền. Nếu chỉ EEGNet hoặc chỉ CBraMod cho hiệu ứng thì giới hạn theo kiến trúc.
- **Supplement A–F.** Manifest và loại mẫu, preprocessing và reference, sanity checks mô phỏng, đường học và độ phân tán seed, robustness và multiplicity, bảng đối chiếu bài trước cùng code/data statement.

### Đặc tả dữ liệu cho hình

Mỗi hàng hiệu ứng giữ cohort, pseudonymous ID, day, run, architecture, seed, branch, checkpoint, region, band, dose, class count, raw sensitivity, scale, BA, AUC, artifact flag. Lưu riêng QC và lý do loại, không xuất tín hiệu gốc. Mỗi figure có script, CSV aggregate, PDF vector và manifest SHA-256. Giữ màu thống nhất cho true và shuffled, phân biệt bằng nét để đọc được khi in đen trắng. Bản đồ scalp hiển thị điện cực thật, không diễn giải nội suy thành nguồn vỏ não.
