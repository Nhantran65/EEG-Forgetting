# Từ câu hỏi đến bằng chứng

Luận điểm của bài là hiệu năng trên tác vụ cũ có thể tăng ngay khi mô hình thay đổi mạnh cách dùng tín hiệu. REED-EEG là quy trình đánh giá. Sequential FT, EWC và DER++ là ba chiến lược học được đánh giá. Hai RQ dưới đây tổ chức bài viết, không hàm ý đăng ký trước.

| Research question | Câu trả lời ngắn | Đóng góp và bằng chứng |
|---|---|---|
| **RQ1. How much does old-task channel–frequency reliance change immediately after learning a new EEG task?** | Với Sequential FT, mean PED theo hướng từ 0.082 đến 0.243. Lớn nhất ở BCI ← High-Gamma, nơi hiệu năng tăng. | **C1** kiểm định phép đo (Fig. 1, Table I, Eq. 2–4). **C2** ước lượng PED từng người (Eq. 5–7, Fig. 2, Table II). |
| **RQ2. How does drift relate to predictive forgetting, and how do EWC and DER++ change drift under matched conditions?** | Thứ hạng theo hai thước đo không đồng nhất. So với Sequential, ΔPED trung bình theo block là −0.1222 với EWC và −0.0804 với DER++. | **C3** so sánh ghép cặp và tách hai tiêu chí đánh giá (Eq. 1, 8, Table II, Fig. 3). |

## Bố cục đề xuất

| Phần | Lập luận cần hoàn tất | Nếu thiếu chỗ |
|---|---|---|
| Abstract | Bài toán → cách đo → 27 runs → ví dụ trái chiều → kết quả ghép cặp | Giữ dấu âm và baseline |
| Introduction | Đặt CLEX và SHAPC cạnh các nghiên cứu EEG tĩnh. Đặt RQ trước ba đóng góp tiếng Anh ở brief §2 | Gộp related work vào đoạn hai |
| Methods | Từ checkpoint đến margin, signed map, gate, positive map và PED. Giải thích vì sao trừ biến thiên nội bộ | Giữ Eq. 7, viết Eq. 1 bằng lời, chuyển derivation sang phụ lục |
| Setup | Nêu task ID, chia người, bốn block, ba thứ tự, ba seed, test cho BA và validation cho PED | Đưa sweep và buffer sang Appendix B |
| Results | Xác định tập đủ điều kiện trước khi diễn giải PED. Đọc ví dụ BCI rồi đến bốn hướng và block CI | Gộp Fig. 2–3 theo bản PDF năm trang |
| Discussion | Phân biệt ổn định với đúng đắn, drift với tổn hại, hiệu năng cũ với khả năng học mới | Giữ giới hạn số người, gate seed 42 và số order |
| Conclusion | Đề xuất báo cáo song song hai phép đo trong phạm vi đã thử | Tránh kết luận cơ chế |

## Đối chiếu theo nội dung

| Gói này | paper/main.pdf (4 trang) | Forgetting_Paper.pdf (5 trang, bản riêng) |
|---|---|---|
| Fig. 1 quy trình | Fig. 1 cùng bản đồ | Fig. 1 |
| Table I kiểm định | Mô tả trong bài | Table I |
| Fig. 2 phân bố trước, sau, chênh lệch | Fig. 1 | Fig. 2a chỉ phần chênh lệch |
| Table II kết quả | Table I | Table II |
| Fig. 3a và 3b | Fig. 2a và 2b | Fig. 2b và 2c |

## Những câu cần tránh

- “Accuracy and PED are independent.” Spearman trong từng phương pháp chỉ mô tả 21 điểm phụ thuộc. Ví dụ phản ánh hai kết quả khác nhau trên cùng bước chuyển.
- “EWC is the best learner.” EWC có mean PED thấp nhất cả bốn hướng. Xếp hạng toàn diện cần thêm hiệu năng task mới, chi phí và đối chiếu trực tiếp.
- “Sleep shows no drift.” Sleep thiếu điều kiện để diễn giải PED. Sleep vẫn xuất hiện ở cột tác vụ mới.
- “The network moved to a different brain area.” Một điện cực mang tín hiệu tổng hợp. Tỷ trọng sau chuẩn hóa còn phụ thuộc các ô khác.

## Thuật ngữ

Bản bốn trang dùng *Physiological Explanation Drift*. Gói này theo tên REED-EEG và cách mở rộng *Post-hoc Explanation Drift* của bản năm trang để tránh hàm ý cơ chế sinh lý. Hai tên chỉ cùng phép tính ở Eq. 7. Khi ghép nội dung, thống nhất tên ở abstract, hình, caption và supplement.
