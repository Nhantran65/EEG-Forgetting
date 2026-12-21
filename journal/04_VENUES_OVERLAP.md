# Chọn tạp chí và kiểm soát phần dùng lại

## Chọn theo câu hỏi khoa học

Sử dụng **SCImago SJR 2025** như một mốc có thể kiểm tra, theo ngành cụ thể. Nếu trường yêu cầu JCR JIF Neurosciences, cần tra đúng edition khi nộp. Không đổi SJR thành JCR hoặc chọn ngành khác để gắn nhãn Q1.

| Venue | Bằng chứng xếp hạng | Khi nào gửi |
|---|---|---|
| [NeuroImage](https://www.scimagojr.com/journalsearch.php?clean=0&q=17495&tip=sid) | Cognitive Neuroscience Q1, 6/127 | Ưu tiên nếu có kiểm chứng sinh lý, tính lặp và giá trị dự báo qua ngày. Nêu rõ đóng góp về đo tín hiệu não theo [scope](https://shop.elsevier.com/journals/neuroimage/1053-8119). |
| [The Journal of Neuroscience](https://www.scimagojr.com/journalsearch.php?clean=0&q=16764&tip=sid) | Neuroscience (miscellaneous) Q1, 20/185 | Mục tiêu cao hơn về cơ chế. Ưu tiên thí nghiệm phân ly tay và cue, đo mắt/cơ, kiểm chứng trên người. Các pilot trên model hiện tại chưa đủ để chọn làm đích đầu. |
| [Human Brain Mapping](https://www.scimagojr.com/journalsearch.php?q=16101&tip=sid) | SJR 2025 Q1 trong bảng category, cần đối chiếu category đơn vị yêu cầu | Khi có bản đồ không gian–thời gian đa montage và độ lặp qua ngày. [Hướng dẫn](https://onlinelibrary.wiley.com/page/journal/10970193/homepage/forauthors.html). |
| [Journal of Neural Engineering](https://www.scimagojr.com/journalsearch.php?clean=0&q=130164&tip=sid) | Biomedical Engineering Q1, 76/347 | Nếu đóng góp nổi bật là thiết kế decoder hoặc giảm suy giảm transfer. Không dùng hạng này để khẳng định Q1 Neurosciences. |
| [Neuroscience](https://www.scimagojr.com/journalsearch.php?clean=0&q=18042&tip=sid) và [Imaging Neuroscience](https://www.scimagojr.com/journalsearch.php?clean=0&q=21101264312&tip=sid) | SJR 2025 Q2 trên các trang tra cứu | Không ưu tiên khi điều kiện bắt buộc là SJR Q1. |

Các hồ sơ [Venues](results/Venues.json) có thêm dữ liệu JCR lịch sử. Chỉ dùng chúng theo niên bản của từng bảng. Chưa xác minh JCR hiện hành qua tài khoản tổ chức.

## Mục tiêu tối đa 30%

Đây là mục tiêu nội bộ. [Elsevier](https://www.elsevier.com/about/policies-and-standards/publishing-ethics) xem xét công bố trùng lặp về bản chất. [Chính sách prepublication của JNeurosci](https://hwmaint.jneurosci.org/misc/ifa_policies.dtl) liệt kê ngoại lệ như abstract và thesis. Không suy ngoại lệ ấy cho full proceedings. Kiểm tra lại [hướng dẫn NeuroImage](https://www.sciencedirect.com/journal/neuroimage/publish/guide-for-authors) hoặc [JNeurosci](https://www.jneurosci.org/content/information-authors) và hỏi editor bằng văn bản nếu tình trạng bài cũ chưa rõ. Chưa có bằng chứng số 30% là ngưỡng do các journal trên công nhận.

### Kiểm kê theo từng loại, không cộng thành một điểm

| Thành phần | REED-EEG | Journal dự kiến | Tiêu chí rà soát |
|---|---|---|---|
| Câu hỏi | Drift lớn bao nhiêu, phương pháp nào giảm | Học vận động ảnh hưởng beta ra sao, dự báo qua ngày, phân ly cue | 0/3 câu hỏi lấy nguyên kết luận cũ |
| Hình, bảng | Pipeline, heatmap, scatter, gate, mean PED | 5 hình và 2 bảng mô tả trong storyboard | 0/7 đối tượng dùng lại, kiểm tra cả panel và underlying values |
| Kết quả chính | 63 chuyển tiếp, 9 block, 21 cặp | Đối chiếu nhãn, hiệu ứng theo người và ngày, cue reversal | 0 dòng chính chép số cũ, nếu cần baseline phải ghi rõ nguồn và phân tích riêng |
| Phương pháp | CBraMod, tập nguồn, chuẩn hóa, spectral occlusion, PED | Giữ một backbone, bổ sung EEGNet, counterfactual biên độ, thiết kế theo ngày | Có tái sử dụng đáng kể pipeline. Dẫn bài và code, không gọi preprocessing hay PED là mới. |
| Dữ liệu | BCI, HG, Sleep, PhysioNet trong lịch sử pilot | BCI, HG, PhysioNet, OpenBMI, có thể thêm thu mới | 2/4 bộ trùng ma trận chính, 3/4 nếu tính cả PhysioNet lịch sử khi chỉ dùng bốn bộ. Nếu yêu cầu ≤30% **theo dataset**, thiết kế này không đạt. |
| Văn bản | Bản 4 trang, bản 5 trang và phiên bản thực sự đã gửi | Viết mới từ phương pháp và kết quả mới, chỉ tóm tắt nghiên cứu trước | Chưa có manuscript journal để đo. Mục tiêu nội bộ dưới 20% phần thân giống chữ, rà từng đoạn bất kể điểm. |

**Nếu tính cả dataset** thì đưa BCI/HG/PhysioNet vào lịch sử phát triển, loại khỏi phân tích chính. Thiết kế thay thế dùng cohort thu mới hai ngày có cả MI và execution làm nguồn và kiểm tra nội bộ theo người tách biệt, OpenBMI làm xác nhận. Dùng trọng số khởi đầu không fine-tune trên các bộ cũ, ví dụ EEGNet từ đầu. Hai cohort phân tích chính đều mới. Không thêm dataset chỉ để giảm tỷ lệ.

### Cách kiểm tra trước khi gửi

1. Xác định phiên bản trước là draft, preprint, bài đang xét hay proceedings đã xuất bản. Không xác nhận trạng thái xuất bản chỉ bằng repo. Lưu bản đã gửi, DOI nếu có, bản quyền, nguồn gốc dữ liệu và các điều kiện dùng lại liên quan.
2. Lập ledger cho từng claim, panel, bảng và phép kiểm với nguồn, hash, mẫu người và đánh dấu reuse / reanalysis / new. Chạy lại cùng phân tích trên đúng checkpoint cũ vẫn là reanalysis.
3. So bản journal với toàn bộ phiên bản cũ bằng công cụ của trường. Lưu báo cáo nguyên bản và báo cáo có cấu hình loại references/quotation được phép, công bố mẫu số, phạm vi corpus và từng nguồn. Không thay từ để che phần trùng. Nếu vượt mục tiêu, bỏ phần lặp, trích dẫn và chuyển trọng tâm về bằng chứng mới.
4. Đính kèm bài trước và bảng khác biệt theo hướng dẫn. Không nộp song song cùng công trình. Nếu editor không nhận extension, chỉ tiếp tục với nghiên cứu độc lập đáp ứng chính sách. Xác minh quyền dùng hình, code và dữ liệu trước công bố.

### Đoạn disclosure để hoàn thiện sau khi chạy

> Our earlier work [citation and status] evaluated stage-wise changes in EEG explanations during continual learning. The present study asks whether adaptation alters sensitivity to hand-related beta asymmetry and whether this change predicts discrimination across recording days. We reuse [list datasets, code and pretrained components]. The following analyses are new [list completed analyses, cohorts and controls]. We provide the earlier manuscript and a comparison of the two studies for editorial assessment.

Chỉ giữ các mệnh đề đúng khi submit. Không tuyên bố “70% new” dựa trên đếm mục.
