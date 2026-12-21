# Phương án dự phòng độc lập · Đo chuyển giai đoạn ngủ từ EEG có nhiều người chấm

**Working title** · *When sleep stages agree but transitions differ: estimating sleep continuity from multi-scorer EEG annotations*

**Quyết định đầu tư.** Nên làm bước xác nhận ngoài mẫu trước khi huấn luyện backbone. Đích ưu tiên theo JUFO hiện có là Clinical Neurophysiology nếu chứng minh được ý nghĩa trên tín hiệu sinh lý và nhóm bệnh. SLEEP phù hợp trực tiếp nhất với câu hỏi đo giấc ngủ. Không có bằng chứng rằng cần beta lateralization, chuyển giao vận động, PED hay một GPU mới để làm phần đầu.

[Phương pháp và tái lập](METHODS.md) · [Kế hoạch journal và JUFO](PROTOCOL.md) · [Bảng xếp hạng theo ISSN](jufo.csv) · [Ghi chú trước khi xem số Dreem](analysis-plan.md)

## 1. Vấn đề khoa học

Hai chuyên gia có thể chấm N1 và N2 khác nhau suốt một đoạn dài, trong khi cả hai đều thấy giấc ngủ ổn định. Nếu chỉ giữ tỷ lệ 50/50 ở từng mốc 30 giây thì không thể biết mỗi người giữ nguyên nhãn hay cả hai đồng loạt đổi nhãn. Cùng tỷ lệ phiếu, xác suất chuyển quan sát được có thể là 0 hoặc 1. Giả định độc lập cho 0.5 ở cả hai ví dụ.

Điều này quan trọng khi dùng EEG để nghiên cứu **độ liên tục của giấc ngủ**. [Nghiên cứu SHHS](https://pubmed.ncbi.nlm.nih.gov/20596541/) cho thấy thời lượng các đoạn REM và NREM liên quan đến ngưng thở tắc nghẽn khi ngủ. [Utility of sleep stage transitions](https://pubmed.ncbi.nlm.nih.gov/21120130/) nghiên cứu giá trị của các chuyển giai đoạn đối với đo độ liên tục. Cần tách một ranh giới chấm điểm khỏi một vi thức giấc sinh lý. Các phép đếm dưới đây gồm cả Wake và không thay thế arousal index.

## 2. Kết quả đã chạy

![Tỷ lệ chuyển và dự báo người chấm giữ lại](evidence.png)

**A.** Mỗi hàng lấy trung bình đều bản ghi. Mẫu số là 100 cặp epoch kề nhau có nhãn hợp lệ. Cột độc lập là đối chứng toán học tự xây dựng, không được gán cho một sản phẩm chấm ngủ cụ thể.

| Nguồn | Bản ghi × người chấm | Cặp hợp lệ | Theo cùng người | Giả định độc lập | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| PSG-IPA, manual | 5 × 12 | 5.103 | 12,68 | 20,83 | +8,14 |
| DOD-H | 25 × 5 | 24.862 | 10,87 | 21,54 | +10,67 [8,86; 12,99] |
| DOD-O | 55 × 5 | 53.043 | 12,96 | 23,80 | +10,84 [9,51; 12,26] |

Khoảng trong ngoặc là CI bootstrap 95% theo bản ghi, tính trước khi làm tròn. Cả **80/80 bản ghi Dreem** có chênh lệch dương. Đây là hiện tượng về cách tổng hợp phiếu. Nó không cho biết hệ thống AI nói chung đếm gấp đôi số chuyển hoặc có bao nhiêu chuyển sinh lý thật.

**B.** Giữ lại một người chấm, dùng bốn người còn lại dự đoán xem người thứ năm có đánh dấu một thay đổi hay không. Brier loss càng thấp càng tốt. Hai dòng cuối dùng logistic regression fit trên cohort đối diện, phân tích bổ sung sau khi thấy kết quả ban đầu.

| Estimator | DOD-H | DOD-O |
|---|---:|---:|
| Giả định độc lập | 0,10894 | 0,12023 |
| Tỷ lệ chuyển của bốn người | 0,07947 | 0,09166 |
| Total variation giữa hai phân bố phiếu | 0,07841 | 0,09028 |
| Logistic từ tỷ lệ phiếu, không cần danh tính người chấm | 0,07347 | 0,08493 |
| Thêm tỷ lệ chuyển của cùng người vào logistic | 0,07338 | 0,08472 |

**Điểm quan trọng nhất cho quyết định chạy tiếp.** Theo dõi cùng người rất quan trọng để định nghĩa phép đo. Khi dự báo một người chấm khác, bổ sung thông tin đó vào mô hình đã hiệu chỉnh chỉ giảm Brier khoảng 0,00009 và 0,00022. Chưa có lý do xem mức này là quan trọng trong thực tế. Vì thế bài nên kiểm tra việc bảo toàn cấu trúc giấc ngủ trên dữ liệu độc lập, tránh xây một mạng phức tạp chỉ để thắng đối chứng độc lập. Đây là dự đoán từ phiếu của chuyên gia, chưa phải dự đoán trực tiếp từ EEG.

## 3. Hệ quả trên mô hình thật

![Sáu mô hình có sẵn trên hai cohort](models.png)

Trên DOD-O, SimpleNet đạt tỷ lệ khớp từng epoch trung bình với năm người chấm cao nhất trong sáu mô hình (81,18%). Tuy nhiên nó cho **10,29** chuyển trên 100 cặp so với **12,96** theo panel. Sai lệch tuyệt đối trung bình từng bản ghi là 2,86. MixedNeuralNetwork có tỷ lệ khớp 75,31% nhưng sai lệch tuyệt đối 2,37. Mô hình này đồng thời đặt ranh giới khác người chấm thường xuyên hơn (14,94% so với 12,52%). Đếm gần đúng tổng số vẫn có thể đặt sai thời điểm. Không dùng một trong ba chỉ số để thay thế hai chỉ số kia.

Đây là tái phân tích dự đoán công khai, không phải huấn luyện lại. Ba bản ghi DOD-H không khớp độ dài của chuỗi dự đoán được loại đồng loạt khi so sáu mô hình. Phân tích phiếu chuyên gia giữ cả 25. Dùng tên thư mục của bản phát hành để nhận diện mô hình. Không suy khác biệt DOD-O và DOD-H là hiệu ứng nhân quả của bệnh.

## 4. Liên hệ với EEG-Forgetting

Phân tích phụ trên 27 tệp dự đoán Sleep-EDF test cũ trong thứ tự Sleep → High-Gamma → BCI, gồm 15 người, 29 đêm và 37.227 epoch. Kiểm tra đúng thứ tự bằng nhãn và mã người, bỏ 15 vị trí gián đoạn. Ở EWC, sau HG, accuracy trung bình theo đêm rồi người và seed từ 76,32% xuống 75,69%. Số chuyển dự đoán từ 21,60 xuống 20,89 trên 100 cặp, gần hơn một chút với nhãn tham chiếu 10,98. Trong khi đó F1 cho thời điểm chuyển giảm từ 34,52% xuống 33,21%. Đây là accuracy thông thường và F1 nhị phân của ranh giới, khác BA và PED trong bài cũ.

Kết quả cũ chỉ cung cấp động cơ. Giữ ngoài phân tích chính để giảm overlap. Không mở lại gate explanation Sleep đã trượt, không chọn tham số trên test. Có thể tách nghiên cứu giấc ngủ thành bài độc lập dù toàn bộ giả thuyết motor beta thất bại.

## 5. Giới hạn và quyết định

- Có thể viết phần phương pháp và kết quả thăm dò ngay. Chưa nên gửi bài với đối chứng độc lập làm phát hiện duy nhất. Phụ thuộc thời gian đã được nghiên cứu và các decoder chuỗi vốn dùng ngữ cảnh.
- Chạy tiếp xác nhận trên cohort chưa dùng và phân tích EEG quanh ranh giới. Nếu không có cải thiện trên đối chứng mạnh, giữ đóng góp đánh giá khi chứng minh được sai lệch đủ lớn của phép đo sinh lý. Nếu cả hai cùng thất bại thì dừng.
- Không công bố lại nhãn cá nhân hay EEG. Gói lưu mã nguồn và tổng hợp. Kiểm tra điều khoản của đúng bản dữ liệu và phê duyệt của đơn vị trước khi sử dụng trong manuscript.
