# REED-EEG | Tài liệu viết bài

*Reliability-aware Evaluation of Explanation Drift in Continual EEG Learning*

Sau khi học High-Gamma, Sequential FT làm tốt hơn trên BCI IV-2a ở cả ba seed, dù phân bố kênh và dải tần mà dự đoán phụ thuộc vào đã thay đổi. Mức quên tương đối trung bình là **−0.255 ± 0.100**, còn độ trôi giải thích (PED) là **0.243 ± 0.067**. EWC và DER++ đều có PED thấp hơn Sequential FT trong **21/21** cặp tương ứng cho mỗi phương pháp. Đây là kết quả về hành vi của CBraMod dưới phép che phổ.

## Đường đọc

| Việc cần làm | Tài liệu |
|---|---|
| Chốt câu chuyện, RQ, contributions và vị trí từng kết quả | [01 · Paper map](01_PAPER_MAP.md) |
| Viết từ đầu bằng số liệu và protocol chi tiết | [00 · Writing brief](00_WRITING_BRIEF.md), §1–6 thiết kế, §7–11 đo lường và kết quả, §12–13 literature và captions |
| Đưa công thức vào LaTeX | [02 · Equations](02_EQUATIONS.md) |
| Xem và lấy hình, bảng | [03 · Figures & tables](03_FIGURES_TABLES.md), [hình](figures/), [bảng](tables/) |
| Biên tập bản tiếng Anh | [12 · Manuscript](12_MANUSCRIPT.md) và [BibTeX](references.bib) |
| Viết supplement hoặc phản hồi reviewer | [13 · Appendix A–C](13_APPENDIX_ABC.md), [14 · Appendix D–F](14_APPENDIX_DEF.md) |
| Kiểm tra số và truy nguồn | [15 · Reproduction](15_REPRODUCTION.md), [dữ liệu dẫn xuất](evidence/) |

Có thể chuyển nguyên thư mục này cho người viết. Bản tiếng Anh dùng các hình và bảng tại đây. Các đường dẫn bắt đầu bằng tên thư mục ngoài gói trong phần tái lập được tính từ gốc repo EEG-Forgetting. Phiên bản cơ sở `1728257` cùng các tài sản biên tập có sẵn trong workspace. Gói giữ riêng với `paper/` để bảo toàn bản thảo cũ.

## Trước khi gửi

- Chốt venue, số trang, cách ẩn danh và quy định supplement. Bản Markdown chưa dàn trang. Nếu cần rút gọn, giữ Table I, công thức PED, giới hạn của gate và đơn vị thống kê trong bài chính.
- Xác nhận tác giả, thứ tự, affiliation, đóng góp tác giả, tài trợ, xung đột lợi ích, yêu cầu đạo đức và điều khoản dữ liệu với nhóm. Chỉ tuyên bố khả năng truy cập code/data theo phạm vi thực sự công bố.
- Kiểm tra lại metadata và nội dung nguồn trích dẫn trước khi nộp. BibTeX kế thừa 11 mục của repo. Gói bổ sung [mô tả BCI IV-2a](https://www.bbci.de/competition/iv/desc_2a.pdf). Kiểm tra yêu cầu trích dẫn của từng kho dữ liệu.
