# EEG Forgetting — Cơ sở nghiên cứu và bố cục bài báo

## 1. Ý tưởng trung tâm và kết quả đạt được

**Nghiên cứu cho thấy model có thể làm task EEG cũ tốt hơn sau khi học task mới, trong khi cách sử dụng các kênh và dải tần để ra quyết định vẫn thay đổi rõ rệt.** EWC và DER++ giảm sự thay đổi này so với Sequential FT trong toàn bộ các cell ghép cặp được xét.

Project đã hoàn thành một pipeline đánh giá trên **CBraMod, ba task BCI IV-2a / High-Gamma / Sleep-EDF và ba phương pháp Sequential FT / EWC / DER++**: 3 thứ tự học × 3 seed tạo **27 continual runs**, với **63 transition cells** dùng để phân tích PED và **108 artifact bản đồ** có checksum.

Ba kết quả làm nền cho paper là: **(1)** một quy trình kiểm định reliability và faithfulness của channel–frequency reliance, **(2)** estimator PED hiệu chỉnh biến thiên split-half tại từng subject, **(3)** bằng chứng ghép cặp cho thấy performance retention và explanation retention là hai chiều đánh giá bổ sung nhau.

Trường hợp tiêu biểu là **BCI sau khi học High-Gamma bằng Sequential FT**: F_rel = −0.255 cho thấy hiệu năng cải thiện, trong khi PED = 0.243 cho thấy bản đồ reliance vẫn thay đổi. EWC và DER++ giảm PED trong **21/21 so sánh mỗi phương pháp**, đồng thời kết quả được tổng hợp theo 9 khối order–seed để phân tích thống kê.

Tài liệu trình bày bằng tiếng Việt, giữ các thuật ngữ chuyên môn và câu viết mẫu bằng tiếng Anh, nhằm giúp đồng nghiệp nắm đầy đủ nghiên cứu và giúp tác giả soạn bài theo đúng phương pháp, kết quả và bố cục đã chuẩn bị.

## 2. Câu hỏi nghiên cứu và đóng góp

**RQ1 — Explanation drift:** Trong một chuỗi học task, channel–frequency reliance của task cũ thay đổi bao nhiêu ngay sau khi học thêm task mới, sau khi hiệu chỉnh split variability?

**RQ2 — Performance–explanation alignment:** EWC/DER++ giảm drift thế nào so với Sequential FT trong cùng điều kiện, và performance retention có đủ để suy ra explanation retention của từng transition không?

| Contribution đề xuất | Đã làm gì để đạt được | Bằng chứng đưa vào bài |
|---|---|---|
| C1: Protocol đánh giá channel–frequency reliance có reliability và faithfulness gates | Chuẩn hóa lưới occlusion, dùng margin liên tục, chia fit/gate theo subject/class, kiểm tra cosine và top-vs-control deletion, giữ lại cả gate failure | Table I, code occlusion, BCI/HG đủ điều kiện, Sleep bị loại khỏi old-task PED |
| C2: Subject-level split-adjusted PED | Tạo bốn map before/after × fit/gate, positive-normalize, tính symmetric cross-JSD trừ within-checkpoint split JSD, giữ giá trị âm | Công thức PED, unit checks, 108 map artifacts có digest, Fig. 2 minh họa map change |
| C3: Đánh giá ghép cặp làm rõ performance–explanation dissociation trong continual EEG | Khóa model, budget và hyperparameters, chạy 27 run, lấy 63 cell, so 21 cell/method và 9 order–seed blocks | Table II và Fig. 3, BCI cải thiện nhưng PED lớn, EWC/DER++ giảm PED 21/21 |

**Ba câu đóng góp có thể phát triển trong Introduction:**

1. “We operationalize a reliability- and faithfulness-gated channel–frequency reliance protocol for continual EEG model evaluation.”
2. “We define a subject-level PED estimator that contrasts symmetric cross-checkpoint divergence with within-checkpoint split variability.”
3. “Across matched continual-learning trajectories, we show that improved old-task performance can coexist with substantial explanation change, while EWC and DER++ consistently reduce PED relative to sequential fine-tuning.”

## 3. Pipeline toàn bộ nghiên cứu

![Fig. 1 — Overview Architecture](figures/project_architecture.png)

**Luồng thực thi:** raw EEG → audit và split theo subject → preprocessing và cache có provenance → load pretrained CBraMod → ba stage học nối tiếp bằng một phương pháp cố định/run → đánh giá tất cả task đã học sau từng stage → chọn cặp checkpoint liền trước/liền sau một bước chuyển → tạo reliance maps trên validation fit/gate → PED và ghép performance → tổng hợp theo hướng, so phương pháp theo cell và order–seed block.

Gate attribution đại diện được dùng để cho phép scale sang các checkpoint, sơ đồ biểu diễn sự phụ thuộc logic này, **không có nghĩa fidelity được rerun sau mọi stage**. Trong 27 run, phương pháp không đổi giữa chừng: một run là Sequential FT, EWC hoặc DER++ từ đầu đến cuối.

### Những bước thực sự đã thực hiện

1. **Xây dựng data boundary:** audit labels/events/montage/splits, pin cấu hình và nguồn dữ liệu, tạo cache, BCI/PhysioNet/Sleep đi qua frozen manifest v3, còn High-Gamma có source manifest và candidate cache riêng được bind vào replacement configs.
2. **Kiểm tra model integration:** pin upstream CBraMod commit và pretrained-weight hash, strict-load state dict, chứng minh shape/gradient trên batch thật và ghi nhận numerical parity với upstream.
3. **Chọn head và plasticity depth:** loại mean-pooling probe không giữ đủ cấu trúc và sweep có dropout sai trong frozen blocks, chọn depth từ single-task validation, trước khi sử dụng forgetting làm kết quả.
4. **Hoàn thành nhánh Fisher ban đầu:** đo overlap và forgetting, chạy directional audits, high-overlap/random/old-only interventions và robustness trên bộ ba cũ, kết quả không đủ cho headline “Fisher overlap gây quên”, nên chuyển trọng tâm sang XAI.
5. **Phát triển attribution instrument:** từ discrete BA drop sang continuous margin drop, thử reliability, random-mask/ridge và IG trong các pilot, không trình bày mọi pilot này như thành phần của estimator cuối.
6. **Kiểm tra khả năng đo từng task:** PhysioNet không qua subject-level attribution gate, Sleep tăng sample size vẫn reliable nhưng fail fidelity, High-Gamma là candidate được khóa rồi kiểm tra trước khi chạy replacement CL.
7. **Khóa replacement matrix:** giữ depth/budget/EWC/DER++ đã chọn, chạy Sequential trước, xử lý minh bạch near-chance stability gate, rồi scale EWC và DER++.
8. **Chạy primary PED scale:** inference trên validation của BCI/HG với cùng sample IDs trước/sau, tạo maps theo subject, ghép metric test đã lưu và lưu immutable artifacts.
9. **Tổng hợp kết quả và kiểm tra:** mean/SD theo direction, paired differences, blocked bootstrap/sign test, xuất năm visual objects, joint và exploratory sensitivity được lưu riêng.

Các pilot, bản audit và thí nghiệm trung gian tạo nền cho lựa chọn protocol và công cụ đo được sử dụng trong ma trận chính.

## 4. Dữ liệu, nhãn và ranh giới train/validation/test

| Dataset | Bài toán và lớp | Subject train / validation / test | Input một sample | Vai trò hiện tại |
|---|---|---|---|---|
| BCI IV-2a | MI: left hand, right hand, feet, tongue | 5 / 2 / 2 | 22 × 4 × 200 | Training, performance và old-task PED |
| High-Gamma | Motor execution/rest: left hand, right hand, feet, rest | 7 / 4 / 3 | 22 × 4 × 200 | Training, performance và old-task PED |
| Sleep-EDF Sleep Cassette | W, N1, N2, N3, REM | 48 / 15 / 15 | 2 × 30 × 200 | Training và performance, không old-task PED |

**Shared contract:** chọn montage/reference theo dataset, band-pass 0.5–40 Hz, resample 200 Hz, chuyển microvolts rồi chia 100, chia patch 1 s × 200 samples, không fit normalization statistics từ test. BCI và High-Gamma dùng 22 kênh chung và common-average reference, Sleep giữ hai derivations bipolar Fpz–Cz/Pz–Oz, không CAR.

**BCI:** lấy [2,6) s từ trial onset, bỏ EOG và expert-marked artifacts, nhãn E-session lấy từ MAT, T/E sessions chỉ được gộp trong cùng subject. Train A01–A05, validation A06/A07, test A08/A09. **High-Gamma:** 22/128 kênh, lấy [0,4) s từ event onset, train subjects 1–7, validation 8–11, test 12–14, acquisition mang tên train/test trong nguồn vẫn được gộp theo subject trước khi áp dụng split của nghiên cứu. **Sleep:** cohort 78 subject/153 recordings, hai đêm cùng subject phải cùng split, gộp stages 3/4 thành N3, bỏ unknown/movement và crop wake ±30 phút quanh giấc ngủ.

**Phân vai dữ liệu:** train phục vụ gradient, replay và empirical Fisher, validation phục vụ pilot selection, attribution-fit/gate và PED, test phục vụ performance của các checkpoint sau từng stage. Trong primary PED scale, BCI có 489 fit / 493 gate rows trên hai validation subjects, High-Gamma có 1,966 / 1,968 trên bốn validation subjects.

**Điểm quan trọng:** F_rel của một transition được tính từ test subjects, PED được tính từ validation subjects, cặp ghép chung method/order/seed/transition, **không chung subject**. Vì vậy Fig. 3 là association ở cấp transition, không phải sự liên hệ performance–explanation ở cấp cá nhân.

Tên “High-Gamma” là tên dataset, không có nghĩa nghiên cứu phân tích hoạt động >40 Hz: toàn bộ dữ liệu chính bị giới hạn 0.5–40 Hz, với band cuối 30–40 Hz.

## 5. Model, head, phương pháp và training budget

**CBraMod:** dùng upstream commit `b9e961003214326972c567eff390e75b0287e32a`, checkpoint SHA-256 `0792cb808c14e6b7a2bb2ce1dff379bc47bc54c49a779825bdfeb33bf8157178`, pretrained patch embedding cộng temporal/spectral representation và positional encoding, sau đó qua 12 criss-cross transformer blocks. Embedding và tám block đầu đóng băng ở eval mode, bốn block cuối và current task head được train.

**Head:** flatten toàn bộ channel–patch features → Linear(C×P×200,800) → ELU → Dropout → Linear(800,200) → ELU → Dropout → Linear(200,K). Mỗi task có head riêng, các head được khởi tạo trước theo cùng canonical task order, và old heads đóng băng khi chuyển stage. Đây là setting task-aware/multi-head: forward dùng task ID để chọn head.

**Depth selection:** pilot trên bộ ba BCI/PhysioNet/Sleep ban đầu chọn số final blocks nhỏ nhất đạt ít nhất 95% best mean chance-normalized validation BA trong sweep 1/2/4/8, depth 4 đạt 0.4335, vượt ngưỡng 0.4249, so với best 0.4473 ở depth 8. Lựa chọn được giữ khi thay High-Gamma, không retune bằng PED. “Best validation” và checkpoint “exact step 2,500” là hai loại artifact khác nhau, không thay thế lẫn nhau.

| Thành phần | Cấu hình main |
|---|---|
| Optimizer | AdamW, reset mỗi task |
| Learning rate | Backbone 1e−4, current head 5e−4 |
| Schedule | Cosine annealing, minimum LR 1e−6 |
| Budget | 2,500 optimizer steps/task, batch size 64 |
| Regularization | Weight decay 0.05, label smoothing 0.1, gradient clipping norm 1.0 |
| Seeds | 3407, 42, 2026 |

### Sequential FT

Loss là cross-entropy của current task có label smoothing, không có cơ chế bảo vệ old task ngoài frozen head và phần backbone đã cố định. Loss này tạo baseline để đo tác động của EWC/DER++.

### Offline EWC

```text
L_EWC = L_current + (lambda/2) * sum_{old task k} sum_p F[k,p] * (theta[p] - theta_star[k,p])^2
lambda = 100000
```

F là diagonal empirical Fisher từ bình phương gradient observed-label NLL của **từng example**, trung bình trên 1,024 train examples lấy không hoàn lại cho mỗi completed non-final task, model ở eval mode và chỉ xét bốn shared blocks plastic. Giữ một Fisher và một parameter anchor cho mỗi prior task, đây là offline multi-anchor EWC, không phải một Fisher được gộp online. EWC vẫn cho phép trọng số di chuyển và không lưu raw EEG để replay.

### DER++

```text
L_DER++ = L_current + 0.5 * MSE(current_logits_on_replay, stored_logits)
                    + 0.5 * CE(replay_prediction, stored_label)
```

Buffer dùng Algorithm R trên **training-draw stream**, không bảo đảm balanced theo class/subject hoặc uniform trên các unique trials. Lưu float32 EEG, label, logits và task metadata trong fixed slots padded theo sample lớn nhất, cap 8 MiB = 8,388,608 bytes, chứa 119 slots với các task shapes hiện tại. Mỗi update có hai replay draws độc lập, batch size 64 mỗi draw, replay có thể gồm cả mẫu current task đã gặp, và mẫu mới được thêm sau optimizer step với logits tính trước step.

**Ngân sách thí nghiệm:** các phương pháp nhận cùng số current-task optimizer updates, DER++ có thêm replay và EWC có thêm Fisher estimation, còn cap 8 MiB mô tả riêng bộ nhớ replay được lưu thường trực.

**Chọn hyperparameters:** validation pilot BCI→Sleep trên bộ ba cũ, EWC candidates 0/1e3/1e4/1e5 và DER++ 0/8/16/32 MiB, yêu cầu new-task BA giảm không quá 0.02 so với baseline của phương pháp, rồi chọn minimum old-task relative forgetting, tie-break về mức strength/memory nhỏ hơn. Sau đó cố định ở mọi order/seed, kể cả replacement matrix.

## 6. Ba task được học ra sao và 63 cell đến từ đâu

| Order | Chuỗi task | Old-task PED transitions hợp lệ mỗi seed |
|---|---|---|
| Forward | BCI → High-Gamma → Sleep | BCI←High-Gamma, BCI←Sleep, High-Gamma←Sleep |
| Reverse | Sleep → High-Gamma → BCI | High-Gamma←BCI |
| Challenging | High-Gamma → BCI → Sleep | High-Gamma←BCI, High-Gamma←Sleep, BCI←Sleep |

Mỗi run học đủ ba task và đánh giá tất cả task đã học sau từng stage. Chỉ ba order trên được chạy, không phải đủ sáu permutations, “challenging” là tên cấu hình, không phải kết luận thứ tự này khó nhất.

| Thời điểm trong Forward | Vừa học xong | Đánh giá performance |
|---|---|---|
| Stage 1 | BCI | BCI |
| Stage 2 | High-Gamma | BCI, High-Gamma |
| Stage 3 | Sleep | BCI, High-Gamma, Sleep |

BCI←High-Gamma so BCI stage 1/2, BCI←Sleep so BCI stage 2/3, giữ lịch sử đã học High-Gamma, High-Gamma←Sleep so High-Gamma stage 2/3. Đây là **immediate stage-wise changes**, không phải isolated two-task runs hay cumulative first-to-final forgetting.

Mỗi method có (3 + 1 + 3) × 3 seeds = **21 eligible cells**, ba methods tạo 63. BCI←High-Gamma có n=3/method, ba hướng còn lại n=6/method. Nếu tính toàn bộ old-task performance changes trước khi loại Sleep PED thì mỗi run có 3 transitions, tổng 81 performance-transition entries trong 27 run, không gọi toàn bộ 81 là PED observations.

## 7. Từ spectral occlusion đến reliance map

**Bước 1 — Chia dữ liệu cố định:** dùng SHA-256 rank của row trong từng subject/class để chia attribution-fit và attribution-gate, dùng lại đúng các sample IDs tại mọi checkpoint. Sample split seed khác training seed: BCI 20260815, High-Gamma 20260818, Sleep amendment dùng seed 20260821 và cap riêng.

**Bước 2 — Định nghĩa margin:** với nhãn đúng y và logits z, `m(x,y) = z_y(x) − max_{k≠y} z_k(x)`. Margin có thể âm khi model phân loại sai, không loại sai-predicted samples để làm đẹp map và không diễn giải margin như xác suất được calibrate.

**Bước 3 — Tạo 110 masks:** nối các patch về continuous trial 4 s, rFFT theo thời gian, đặt hệ số của đúng một channel–band cell bằng 0, irFFT rồi trả về shape ban đầu. Không FFT riêng từng patch 1 s, không refilter trial đã mask, các FFT bins ngoài band được giữ nguyên. Sleep có 2×5=10 cells, không có 110.

Bands cố định là delta [0.5,4), theta [4,8), alpha [8,13), beta [13,30), gamma [30,40] Hz, half-open intervals tránh trùng bins giữa bands, band cuối bao gồm 40 Hz.

**Bước 4 — Đo effect từng cell:** `d_i,c,b = m(x_i,y_i) − m(O_c,b(x_i),y_i)`. Effect dương nghĩa là mask làm giảm true-class margin, effect âm nghĩa là mask làm tăng margin, không tự động là lỗi tính toán.

**Bước 5 — Tổng hợp:** mean effects trong từng class của mỗi subject, equal mean giữa classes hiện diện, rồi equal mean giữa subjects cho group map. Đây là class-balanced/subject-balanced aggregation, không pool tất cả trials thành một người dùng có trọng số theo số mẫu.

```text
r_subject,half(cell) = mean_over_classes [ mean_over_rows_in_subject_class_half d_i(cell) ]
r_group,half(cell)   = mean_over_subjects r_subject,half(cell)
```

**Bước 6 — Kiểm tra công cụ:** cosine được tính trên signed reliance maps, fidelity chọn top cells ở fit half rồi đo multi-cell mask ở gate half. Reliability và fidelity là hai câu hỏi khác nhau: stable map vẫn có thể không vượt random-mask controls.

**Điểm BCI phải khai báo chính xác:** historical pilot lưu subject-equal, chưa equal-class, map/cosines, Table I hiện dùng reaggregation class-balanced từ cùng raw scores cho A06/A07. Audit lần này cho thấy historical top-22 và top-22 class-balanced **trùng 22/22**, vì vậy fidelity scores đã lưu vẫn đánh giá đúng tập top cells của map mới, đây là xác nhận offline, không phải một fidelity rerun. Cosine thay từ 0.922635/0.803962 sang 0.926597/0.798806, median hiện là 0.862701.

## 8. Table I — Bằng chứng công cụ đủ điều kiện

| Dataset | Median cosine | Subjects ≥ 0.50 | Margin drop (control P95) | BA drop, pp (control P95) | PED analysis |
|---|---:|---:|---:|---:|---|
| BCI IV-2a | 0.863 | 2/2 | 1.904 (0.725) | 25.06 (12.11) | Included |
| High-Gamma | 0.992 | 4/4 | 1.801 (1.594) | 25.63 (25.53) | Included |
| Sleep-EDF | 0.997 | 15/15 | 1.481 (2.036) | 29.99 (36.51) | Excluded |

**Reliability rule:** tất cả subject cosines hữu hạn, median ≥0.70 và ít nhất 2/3 subjects có cosine ≥0.50, n/N trong bảng là số subject vượt ngưỡng trên tổng số subject. Đây là ngưỡng operational được khóa trong workflow.

**Faithfulness rule:** top-mask margin drop và subject-balanced BA drop trên gate half đều phải lớn hơn percentile 95 của controls, ngoặc trong bảng là control P95, không phải SD/CI, BA dùng percentage points, không phải relative percent.

| Dataset | Top mask | Control distribution |
|---|---|---|
| BCI | 22/110 cells | 200 random masks, mỗi mask 22 cells |
| High-Gamma | 22/110 cells | 100 unique random masks, mỗi mask 22 cells |
| Sleep | 3/10 cells | Toàn bộ 120 combinations, bỏ selected mask khỏi 119 controls |

Các controls được thiết kế riêng cho từng dataset: Sleep dùng top 30% và BCI dùng 200 controls. Sleep reliability/fidelity row ở cap 200 samples/subject/class **trước** fit/gate split, có 6,777 fit và 6,782 gate rows trong amendment, không phải mỗi subject có 200 rows mỗi nửa. Median 0.997 trong Table I tương ứng cap 200, giá trị ≈0.971 trong pilot cũ là cap 20.

**Kết quả kiểm định:** BCI và High-Gamma đạt operational inclusion gates, Sleep được giữ trong CL training/performance nhưng bị loại làm old-task PED target. High-Gamma BA chỉ vượt 0.09719 pp, làm kết quả pass nhạy với protocol/sample variation. Kết quả Sleep cho thấy reliability và faithfulness kiểm tra hai tính chất khác nhau của bản đồ.

Gates được thực hiện ở representative seed-42 source checkpoints, không trên mọi model/method/stage.

## 9. Định nghĩa F_rel và PED đúng với implementation

### F_rel: thay đổi hiệu năng được chuẩn hóa

Với R là mean subject-balanced accuracy trên test, chance=1/K:

```text
F_raw = R_before − R_after
F_rel = (R_before − R_after) / (R_before − 1/K)
```

F_rel dương là suy giảm, âm là backward transfer, bằng 0 là performance không đổi, `0.20` không đồng nghĩa accuracy giảm 20 percentage points. Headroom trước task mới phải ≥0.05, nếu không thì F_rel=null và vẫn giữ raw difference, không clip hay thay bằng 0.

Near-chance amendment của replacement Sequential chỉ dùng raw-F cho toàn bộ hướng Sleep←BCI trong **stability gate** khi có replicate headroom 0.0482, nó không hạ threshold hay sửa phép đo F_rel. Bốn hướng trong Table II có đủ valid relative values, nên không trộn raw-F vào bảng này.

### PED: thay đổi phân bố positive reliance, có hiệu chỉnh split variability

Với mỗi subject, lấy positive part của từng reliance map và L1-normalize:

```text
P(cell) = max(r(cell), 0) / sum_cells max(r(cell), 0)
```

Nếu không có finite positive mass thì fail rõ, không thay bằng uniform distribution. Bước này bỏ negative reliance và magnitude tổng: hai signed maps khác nhau vẫn có thể cho cùng positive-normalized distribution, do đó PED không đo mọi dạng thay đổi của decoder.

Ký hiệu B_f/B_g là before fit/gate, A_f/A_g là after fit/gate, JSD dùng log base 2, là divergence chứ không lấy căn:

```text
Cross  = 0.5 * [JSD(P_Bf, P_Ag) + JSD(P_Bg, P_Af)]
Within = 0.5 * [JSD(P_Bf, P_Bg) + JSD(P_Af, P_Ag)]
PED_subject = Cross − Within
PED_cell = mean_over_subjects(PED_subject)
```

Cross biểu diễn thay đổi giữa checkpoints, Within đo variability giữa fit/gate của chính mỗi checkpoint, phép trừ được dùng để giảm đóng góp của sampling variability. Giữ PED âm, PED âm không có nghĩa “bảo vệ kiến thức vượt hoàn hảo”.

### Fig. 2 không phải phép tính PED trên group map

![Fig. 2 — Channel–Frequency Reliance Shift](figures/figure2_reliance_shift.png)

Heatmaps minh họa dùng `positive_normalize((fit_group_map + gate_group_map)/2)` tại mỗi checkpoint/seed, rồi mean ba seeds, Before/After hiển thị mass×100 và After−Before hiển thị percentage-point difference. **PED chính được tính ở từng subject trên bốn normalized maps rồi mới mean**, nên không tính PED từ heatmap trung bình, không cộng các pixel delta để lấy PED và không coi các pixel là independent replicates.

Ví dụ Forward BCI←High-Gamma của Sequential có F_rel mean −0.254767 và PED mean 0.243070, reliance mass giảm mạnh ở delta–CPz và tăng ở beta–CP3/CPz/P1. Dùng mô tả redistribution của positive reliance, không gán “model chuyển vùng não” hoặc “đã tìm ra engram”.

## 10. Table II — Kết quả chính và đơn vị tổng hợp

| Old task ← Newly learned task | n | Sequential FT: F_rel | Sequential FT: PED | EWC: F_rel | EWC: PED | DER++: F_rel | DER++: PED |
|---|---:|---:|---:|---:|---:|---:|---:|
| BCI ← High-Gamma | 3 | -0.255 ± 0.100 | 0.243 ± 0.067 | -0.113 ± 0.062 | 0.015 ± 0.004 | -0.070 ± 0.101 | 0.052 ± 0.012 |
| BCI ← Sleep | 6 | 0.067 ± 0.171 | 0.140 ± 0.024 | 0.064 ± 0.093 | 0.017 ± 0.005 | -0.053 ± 0.108 | 0.069 ± 0.018 |
| High-Gamma ← BCI | 6 | 0.156 ± 0.036 | 0.082 ± 0.020 | -0.009 ± 0.006 | 0.0003 ± 0.0002 | 0.036 ± 0.051 | 0.033 ± 0.006 |
| High-Gamma ← Sleep | 6 | 0.153 ± 0.049 | 0.169 ± 0.042 | 0.004 ± 0.021 | 0.010 ± 0.004 | 0.003 ± 0.021 | 0.063 ± 0.016 |

Mean ± **sample SD (ddof=1)** được tính qua n order–seed cells/method trong từng hướng, sau khi PED đã mean theo old-task validation subjects ở mỗi cell, không phải SD giữa 110 ô, giữa trials, hay CI của mean. Methods ghép theo order/seed/direction, task history có thể khác giữa các order góp vào cùng direction.

Kết quả cụ thể: Sequential BCI←High-Gamma có negative forgetting −0.255±0.100 nhưng PED 0.243±0.067, EWC giảm PED còn 0.015±0.004 và DER++ 0.052±0.012 trong hướng này. EWC có mean PED thấp nhất ở cả bốn direction, còn DER++ cũng thấp hơn Sequential, kết quả này cho thấy EWC có mức giữ ổn định attribution cao nhất trong các phép so sánh đang xét.

Bảng chỉ giữ bốn direction có BCI/HG là task cũ, Sleep không biến mất khỏi training và performance evaluation. Chính việc giữ task khó đo trong vai trò new task, nhưng không diễn giải map khi fidelity fail, làm phạm vi kết luận minh bạch.

## 11. Fig. 3 — Ghép cặp và suy luận thống kê

![Fig. 3 — Performance–PED Relationship and Paired Differences](figures/figure3_performance_ped.png)

**Panel (a):** 63 transition cells, màu là method, marker là old task, trái F_rel=0 là performance tăng, phải là giảm, PED cao là attribution đổi nhiều. Rho theo method lần lượt Sequential −0.370, EWC +0.088, DER++ −0.214. Các hệ số mô tả association trong từng phương pháp trên benchmark này.

**Panel (b):** ΔPED = PED_method − PED_Sequential trong cùng order/seed/direction, mỗi method có 21 chênh lệch, tất cả âm. Hộp là quartiles, whiskers theo 1.5 IQR, đường giữa median, hình thoi **unweighted mean của 21 cell differences**. Các điểm nằm ngoài whiskers vẫn được hiển thị, chúng không bị loại khỏi mean.

**Inferential analysis dùng grain khác:** trước tiên mean các eligible transitions trong từng order–seed block, sau đó so mean của **9 blocks**, bootstrap 20,000 lần với deterministic seed 20260818 và sign test hai phía. Mỗi block có 1 hoặc 3 eligible transitions tùy order, nên unweighted 21-cell mean ở Fig. 3 không nhất thiết bằng 9-block mean dưới đây.

| Method − Sequential | 21-cell mean (Fig. 3 diamond) | 9-block mean | 95% block-bootstrap CI | Negative blocks |
|---|---:|---:|---|---:|
| EWC | -0.1369 | -0.1222 | [-0.1481, -0.0955] | 9/9 |
| DER++ | -0.0922 | -0.0804 | [-0.1032, -0.0581] | 9/9 |

Mỗi method thắng **9/9 blocks**, với sign-test p=0.00390625. Block aggregation giữ các transitions thuộc cùng một run trong cùng đơn vị phân tích, kết quả thống kê mô tả sự nhất quán trên các task orders, seeds và subject splits của benchmark này.

**Câu Results có thể viết:** “Both EWC and DER++ reduced PED in all 21 matched transition cells. Averaging transitions within each order–seed block yielded mean differences of −0.122 and −0.080, respectively, with bootstrap intervals excluding zero.” Sau đó phải nêu n=9, unit của bootstrap và descriptive status của correlations.

## 12. Literature: đặt novelty vào đúng khoảng trống

Các nguồn dưới đây giúp đặt nghiên cứu vào ba hướng liên quan: EEG foundation models, continual learning và explanation stability, metadata và abstracts đã được đối chiếu với nguồn primary.

| Nhánh literature | Nguồn gợi ý | Vai trò trong lập luận |
|---|---|---|
| Backbone EEG | [CBraMod](https://arxiv.org/abs/2412.07236) | Backbone có criss-cross attention và thích nghi nhiều EEG formats, project kế thừa chứ không phát minh backbone |
| Explanation drift trong CL | [CLEX / Drifting explanations](https://www.sciencedirect.com/science/article/pii/S0925231224007318) | Đã nghiên cứu khác biệt explanations khi accuracy tương tự và alignment với offline models |
| Attribution stability trong CL | [SHAPC, CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/JRDB/html/Cai_Is_Our_Continual_Learner_Reliable_Investigating_Its_Decision_Attribution_Stability_CVPRW_2024_paper.html) | Đã định nghĩa SHAP consistency và thống kê đánh giá attribution stability |
| Cross-task continual EEG | [EvoBrain, arXiv:2606.01767](https://arxiv.org/abs/2606.01767) | Setting cross-task EEG và stability–plasticity, không có kết quả head-to-head trong project này |
| EEG-FM robustness / interpretability | [Beyond Accuracy](https://arxiv.org/abs/2605.17562) | Context cho việc accuracy chưa đủ và probing/attribution của EEG-FMs |
| EEG representations | [What Do EEG Foundation Models Capture?](https://arxiv.org/abs/2605.11410) | Context bổ sung về interpretability của representation, không tự chứng minh physiological truth của map hiện tại |
| Physiologically structured XAI | [EEG-PRISM](https://arxiv.org/abs/2608.13676) | Attribution chuyển sang spectral/source domains, project đo thay đổi qua continual stages, không đề xuất source localization |

Tài liệu gốc EWC/DER++ và datasets có trong `references.bib`, EvoBrain được sử dụng ở đây là nghiên cứu cross-task CL năm 2026, arXiv:2606.01767.

**Khoảng trống nên viết dưới dạng synthesis:** generic CL đã có explanation drift, EEG-FM đã có static interpretability, và cross-task EEG đã có continual adaptation, project kết hợp **channel–frequency structured, reliability-aware, stage-wise evaluation** và evidence performance–explanation dissociation trong setting cụ thể.

## 13. Bố cục paper đề xuất và cách viết từng phần

Đề xuất giữ **hai RQs và ba contributions**, với thứ tự năm visual objects: Fig. 1 → Table I → Fig. 2 → Table II → Fig. 3.

| Phần | Vai trò và cách viết | Evidence / visual |
|---|---|---|
| Title | Nêu performance retention không bảo đảm explanation retention, có thể dùng “Reliability-Aware Explanation Drift in Continual EEG Models” để giảm gợi ý sinh học quá mạnh | Không cần metric trong title |
| Abstract | 5 nhịp: problem → missing evaluation view → instrument/PED → setup và 1–2 số chính → bounded implication | 27 runs, 63 cells, paired reductions, không nhồi mọi metric |
| Introduction | P1 động lực continual EEG, P2 prior work và gap, P3 hai RQs, P4 ba contributions | Fig. 1 gần lần đầu giới thiệu protocol |
| Method: setting và pipeline | Task-aware backbone/head, stage-wise evaluation, data roles train/validation/test | Fig. 1, một đoạn giải thích stage 1/2/3 |
| Method: reliance and validation | Margin, rFFT operator, subject/class aggregation, frozen split, operational gates và dataset-specific controls | Table I theo sau định nghĩa |
| Method: PED and performance | Positive normalization, cross-minus-within JSD, negative estimates, F_rel/headroom | Hai công thức chính |
| Experimental setup | Datasets/splits, four-block choice, training details, fixed λ/memory, 3 orders/3 seeds và inferential unit | Dẫn cấu hình, tài liệu bổ sung nếu cần |
| Results 1: instrument validity | Report numbers và gate exclusion, giải thích Sleep/high-gamma threshold caveat ngắn | Table I, đặt bảng tại phần validation để không lặp |
| Results 2: drift despite backward transfer | Mở bằng BCI←High-Gamma, mô tả map redistribution đúng unit, kết nối F_rel âm và PED dương | Fig. 2 → Table II |
| Results 3: matched method comparison | 21/21, 9-block estimate/CI, rồi descriptive within-method rho | Fig. 3 + Table II |
| Discussion / Limitations | Giải thích đóng góp đo lường và vì sao efficacy không bằng faithfulness, nêu risk gần kết luận | Phạm vi diễn giải |
| Conclusion | Hai câu: evidence cụ thể và khuyến nghị report cả performance lẫn explanation trong setting này | Không thêm số/claim mới |

**Thứ tự thực tế để tác giả viết hiệu quả:** (1) Methods và notation → (2) Results theo bảng/fig đã có → (3) Limitations → (4) Introduction/related-work positioning → (5) Abstract/Title cuối cùng. Trình bày bài vẫn theo thứ tự thông thường, thứ tự soạn như trên giúp tránh viết contribution trước rồi ép dữ liệu theo narrative.

**Phân bổ nội dung:** ưu tiên estimator/gates và experimental design, dùng Fig. 1 để tóm tắt pipeline và gộp related work vào Introduction nếu viết short paper.

### Outline câu cho đoạn Results then chốt

- Topic sentence: performance improvement can coexist with altered reliance.
- Evidence sentence: name BCI←High-Gamma, Sequential, F_rel −0.255±0.100 and PED 0.243±0.067, with Table II/Fig. 2.
- Interpretation sentence: changes in the normalized channel–frequency distribution are not captured by favorable backward transfer alone.
- Boundary sentence: this is post-hoc reliance change on fixed validation samples, not evidence of a biological mechanism or necessarily harmful adaptation.

### Caption drafts cho năm visual objects

**Fig. 1:** “Overview of the three-task continual EEG evaluation protocol. One fixed strategy is used per run, and all seen tasks are evaluated after each stage. Representative attribution gates determine old-task eligibility before PED is scaled across checkpoints.”

**Table I:** “Quantitative validation of channel–frequency reliance. Median subject split-half cosine and threshold counts quantify reliability, top-mask margin and BA drops are compared with control 95th percentiles in parentheses. Values use validation data at representative seed-42 checkpoints.”

**Fig. 2:** “BCI IV-2a reliance before and after learning High-Gamma under Sequential FT, averaged over three forward-order seeds. Before/After show positive-normalized group reliance with a shared scale, After−Before shows percentage-point mass changes. Subject-level PED is computed separately from the displayed group maps.”

**Table II:** “Stage-wise performance forgetting and explanation drift within three-task continual runs. Entries are mean ± sample SD over matched order–seed cells, n denotes cells per method. Negative relative forgetting denotes backward transfer, whereas smaller PED denotes less attribution change.”

**Fig. 3:** “Performance–explanation alignment and paired PED differences. (a) Each point is one order–seed–direction cell, colored by method and shaped by old task. (b) Negative method-minus-Sequential differences indicate reduced drift, boxes show quartiles and median, and diamonds show 21-cell means. Inferential statistics use nine order–seed blocks.”
