# Kiểm tra và tái lập

## Khi chỉ có gói papers

Dùng Python 3 chạy `python3 check.py` từ thư mục này. Script dùng thư viện chuẩn để đối chiếu link nội bộ, citation keys, CSV và các hàng Markdown của Table I–II với JSON. [Review evidence](evidence/review_evidence.json) lưu các đại lượng trung gian. [Statistical report](evidence/statistical_report.json) lưu hệ số tương quan và suy luận theo block. Gói không chứa EEG thô, logits theo trial hoặc model weights.

## Khi có repo

Chạy tại gốc repo với Python 3.12 và uv.

```bash
uv sync --locked
uv run python paper/scripts/review_evidence.py
cmp paper/review_evidence.json papers/evidence/review_evidence.json
cmp paper/statistical_report.json papers/evidence/statistical_report.json
uv run pytest -q tests/test_explanation_drift.py tests/test_training_metrics.py tests/test_margin_reliability.py tests/test_xai_scale_summary.py tests/test_continual_methods.py
```

Verifier gốc tính lại PED, SD, Spearman, sign test và bootstrap từ dữ liệu dẫn xuất. So sánh bằng cmp để xác nhận cùng phiên bản. SHA-256 của summary chính là `2005ef2c8b62207fed1215f896ce855a537ede128f39c12c2d1fe00b3027cc43`. Khi kết quả mới khác snapshot, kiểm tra lại cả các câu trong abstract và phụ lục trước khi thay số.

| Nội dung | Nơi kiểm tra trong repo |
|---|---|
| Lịch sử lựa chọn, thay task, điều chỉnh gate | docs/decisions/0001–0004 và docs/plans/active/eeg-forgetting-icassp-2027.md, amendments v2–v10 |
| Nguồn tín hiệu, montage, chia người | configs/datasets/{bciciv2a,high_gamma,sleep_edf}.yaml, manifests/v3/, src/eeg_forgetting/data/ |
| Backbone, optimizer, Eq. 1, EWC và DER++ | src/eeg_forgetting/models/cbramod.py, training/{metrics,continual,continual_methods}.py trong cùng package, configs/training/{sequential_ft,ewc,derpp}_high_gamma_v1.yaml |
| Eq. 2–7 | src/eeg_forgetting/xai/explanation_drift.py, nhất là positive_distribution, jensen_shannon_divergence và noise_corrected_symmetric_jsd |
| Gate đại diện | configs/xai/{bci_margin_mask_reliability_v2,high_gamma_margin_reliability_v1,sleep_sample_size_amendment_v3}.yaml |
| Matrix chính | configs/xai/high_gamma_replacement_ped_v1.yaml, scripts/run_replacement_ped.py và scripts/summarize_replacement_ped.py |
| Eq. 8 và CI | paper/scripts/review_evidence.py, hàm verify |
| Fig. 1 | figures/project_architecture.drawio trong gói, xuất PDF hoặc SVG sau chỉnh sửa |
| Fig. 2 và Fig. 3 | paper/scripts/build_reliance_shift_figure.py và build_performance_ped_figure.py |
| Table I và II | paper/scripts/build_reliability_table.py và build_main_results_table.py |

Để chạy từ tín hiệu gốc, theo mục **Reproduce from original signals** trong README của repo. High-Gamma cần snapshot NEMAR nm000172 v1.0.2 riêng gồm 28 BDF và sidecars. Git không chứa snapshot, cache, checkpoints hay toàn bộ results. Các script build ghi vào `paper/`, không tự cập nhật gói. Bản đồ và bảng mở rộng được lấy từ workspace, brief biên tập từ `paper/paper-writing-handoff/paper-writing-brief.md`. Một checkout chỉ có commit nền có thể thiếu các bản xuất này.

## Dàn trang

Dùng PDF cho LaTeX, PNG để xem nhanh, SVG khi sửa hình. Hai bảng có sẵn caption, label và môi trường float, cần gói booktabs. Table II dùng table* trải hai cột. Ví dụ khi biên dịch trong thư mục này với graphicx và booktabs đã nạp,

```tex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/project_architecture.pdf}
  \caption{Overview of the REED-EEG evaluation protocol.}
  \label{fig:protocol}
\end{figure*}
\input{tables/table1_reliability.tex}
\input{tables/table2_main.tex}
```

Dùng caption đầy đủ ở brief §13. Sau khi dàn trang, kiểm tra nhãn panel, dấu âm, precision 0.0003 của EWC, chiều mũi tên và các tham chiếu phương trình. Các file preview thể hiện từng bảng riêng.
