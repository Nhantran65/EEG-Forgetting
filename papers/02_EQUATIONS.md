# Ký hiệu và công thức

Một cell thí nghiệm là (method, order, seed, old ← new). B và A là checkpoint ngay trước và sau khi học new. Một ô phổ j = (channel, band) là một tọa độ của bản đồ. Hai loại ô này có vai trò khác nhau.

### (1) Hiệu năng trên test

Với $Y_s$ là tập lớp hiện diện của người s, $K$ là số lớp của task và $S$ là tập người test,

$$
R_t=\frac1{|S|}\sum_{s\in S}\frac1{|Y_s|}\sum_{k\in Y_s}
\frac{TP_{tsk}}{TP_{tsk}+FN_{tsk}},\quad
F_{raw}=R_B-R_A,\quad F_{rel}=\frac{F_{raw}}{R_B-1/K}.
$$

Chỉ tính tỷ số khi mẫu số ≥ 0.05. Giữ raw và ghi null cho tỷ số còn lại. Giá trị âm biểu thị cải thiện.

### (2) Hiệu ứng che một ô

$$
m_t(x,y)=z_{t,y}(x)-\max_{k\ne y}z_{t,k}(x),\qquad
d_{itj}=m_t(x_i,y_i)-m_t(O_jx_i,y_i).
$$

$O_j$ đặt các hệ số rFFT của kênh trong dải chỉ định về 0 trên toàn trial rồi biến đổi ngược. Dùng nhãn thật kể cả khi dự đoán sai.

### (3) Bản đồ có dấu trên validation

$$
r_{tshj}=\frac1{|Y_{sh}|}\sum_{k\in Y_{sh}}
\frac1{|I_{shk}|}\sum_{i\in I_{shk}}d_{itj}.
$$

$I_{shk}$ chứa các trial thuộc subject s, nửa h (fit f hoặc gate g), lớp k. Chỉ lấy lớp có mẫu. Bản đồ nhóm lấy trung bình đều các subject.

### (4) Kiểm định tại checkpoint đại diện

$$
c_s=\frac{r_{sf}^{\top}r_{sg}}{\|r_{sf}\|_2\|r_{sg}\|_2},\qquad
\Delta q(M)=q(X_g)-q(O_M X_g).
$$

M gồm các ô đứng đầu trên fit. Đánh giá che đồng thời trên gate cho q là margin trung bình hoặc BA cân bằng theo người. Mỗi mức giảm phải lớn hơn P95 của chính phân bố đối chứng tương ứng. Điều kiện cosine ở Table I áp dụng trước chuẩn hóa dương.

### (5) Phân bố dùng cho PED

$$
P_{tshj}=\frac{[r_{tshj}]_+}{\sum_l [r_{tshl}]_+},\qquad [a]_+=\max(a,0).
$$

Dừng khi mẫu số không hữu hạn hoặc không dương. Nhân cả bản đồ với hằng số dương giữ nguyên P.

### (6) Jensen–Shannon divergence

$$
M=(P+Q)/2,\quad D(P\Vert M)=\sum_{j:P_j>0}P_j\log_2(P_j/M_j),\quad
J(P,Q)=\tfrac12[D(P\Vert M)+D(Q\Vert M)].
$$

M ở đây là phân bố hỗn hợp. J nằm trong [0,1]. Không lấy căn bậc hai.

### (7) Post-hoc Explanation Drift

Bỏ chỉ số s trên P để dễ đọc. Tính riêng cho từng người validation.

$$
\begin{aligned}
C_s &= [J(P_{Bf},P_{Ag})+J(P_{Bg},P_{Af})]/2,\\
W_s &= [J(P_{Bf},P_{Bg})+J(P_{Af},P_{Ag})]/2,\\
PED_s &= C_s-W_s,\qquad PED=\frac1{N}\sum_s PED_s.
\end{aligned}
$$

C so chéo hai nửa giữa checkpoint. W ước lượng biến thiên giữa hai nửa tại cùng checkpoint. Giữ kết quả âm. Phép trừ không bảo đảm ước lượng không chệch. Nếu hai checkpoint cho bản đồ giống hệt trên từng nửa, C = W ngay cả khi hai nửa khác nhau.

### (8) Chênh lệch ghép cặp

$$
d_{mbu}=PED_{mbu}-PED_{FT,bu},\quad
D_{mb}=\frac1{|U_b|}\sum_{u\in U_b}d_{mbu},\quad
\widehat\Delta_m=\frac19\sum_{b=1}^9 D_{mb}.
$$

b là order–seed, u là hướng đủ điều kiện. Hình thoi ở Fig. 3b dùng tổng của 21 chênh lệch chia 21. Trong ước lượng theo block mỗi seed của reverse có trọng số 1/9 thay vì 1/21. Xem [ví dụ số](14_APPENDIX_DEF.md).
