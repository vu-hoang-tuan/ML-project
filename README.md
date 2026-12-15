# Retail Demand Forecasting Using Regularized Linear Models with Precomputed Gradient Descent Step Sizes

Hệ thống dự báo doanh số 48 ngày cho 1.115 cửa hàng của bộ dữ liệu Kaggle **Rossmann Store Sales** bằng regularized linear model, huấn luyện bằng Gradient Descent với step size tính trước.

- **Model: hierarchical regularized linear model.** Mỗi cửa hàng có 40 hệ số riêng, được shrink về hệ số chung bằng penalty theo từng tầng (45.065 tham số). Cấu trúc arrowhead của Gram matrix cho phép lưu model ít hơn 100 lần so với ma trận đầy đủ, giải chính xác bằng Schur complement, và chạy mỗi iteration GD độc lập với số dòng dữ liệu.
- **Huấn luyện: preconditioned Silver GD.** Silver step size schedule (tăng tốc GD không cần momentum) kết hợp với block preconditioner theo cấu trúc của model và best-iterate output.
- **Đánh giá: rolling-origin** trên bốn cửa sổ 48 ngày, so sánh với LightGBM, XGBoost, HistGradientBoosting và RandomForest trên cùng bộ feature.

Báo cáo đầy đủ: [`report/main.pdf`](report/main.pdf).

## Kết quả chính

**Chất lượng dự báo** (RMSPE, mọi siêu tham số chọn trên 3 fold CV; holdout = 14/06–31/07/2015):

| Model | RMSPE trung bình 4 cửa sổ | RMSPE holdout | $R^2$ (log) holdout | Thời gian huấn luyện |
| :--- | :---: | :---: | :---: | :---: |
| Blend (Hierarchical Ridge + LightGBM) | **0,1237** | **0,1099** | **0,929** | – |
| LightGBM | 0,1266 | 0,1149 | 0,917 | 257 s |
| XGBoost | 0,1291 | 0,1138 | 0,921 | 781 s |
| HistGradientBoosting | 0,1313 | 0,1156 | 0,916 | 710 s |
| **Hierarchical Ridge** | 0,1333 | 0,1182 | 0,927 | **18 s** |
| RandomForest | 0,1445 | 0,1265 | 0,911 | 277 s |
| Ridge phẳng (3.432 feature) | – | 0,1407 | 0,896 | 3 s |

**Huấn luyện hierarchical Ridge** ($d = 45.065$):

| | Không preconditioning | Block preconditioning |
| :--- | :---: | :---: |
| Condition number $\kappa$ | 396.926 | **193,5** |
| Silver: iteration để objective gap ≤ $10^{-10}$ | > 1.024 | **287** |
| Constant $2/(M+m)$: iteration để objective gap ≤ $10^{-10}$ | > 1.024 | 873 |

Hierarchical Ridge giảm RMSPE 16% so với linear model phẳng, có $R^2$ (log) cao nhất trong các model đơn lẻ và huấn luyện nhanh hơn gradient boosting 14–43 lần, nhưng RMSPE vẫn kém LightGBM và XGBoost 0,002–0,015. Phân tích lỗi cho thấy phần lớn khoảng cách đến từ 0,4% số dòng (cửa hàng mở cửa vào ngày lễ). Blend hai họ model cho kết quả tốt nhất trên cả bốn cửa sổ.

## Nội dung

1. [Bài toán](#1-bài-toán)
2. [Phương pháp](#2-phương-pháp)
3. [Dữ liệu và feature engineering](#3-dữ-liệu-và-feature-engineering)
4. [Thực nghiệm](#4-thực-nghiệm)
5. [Cấu trúc repository](#5-cấu-trúc-repository)
6. [Cài đặt và chạy](#6-cài-đặt-và-chạy)
7. [Tài liệu tham khảo](#7-tài-liệu-tham-khảo)

---

## 1. Bài toán

Design matrix gồm hai nhóm feature:

- **Dense feature** (87 cột): lag feature từ 49 đến 364 ngày, Empirical Bayes profile theo cửa hàng, các thành phần Fourier theo mùa, lịch khuyến mãi, ngày lễ, đối thủ cạnh tranh.
- **Sparse fixed effect** (3.345 cột): one-hot cho từng cửa hàng và các tương tác `Store × Promo`, `Store × Saturday`. Mỗi cột chỉ khác 0 trên khoảng 0,09% số dòng.

Gram matrix $G = \frac{1}{N}X^\top X$ có $\lambda_{\max} \approx 9{,}928$ và trị riêng dương nhỏ nhất $\approx 1{,}78\cdot10^{-5}$. Với $\lambda_2 = 5\cdot10^{-4}$, condition number là $\kappa = 19.857$. Ở mức này, Gradient Descent với constant step size cần $O(\kappa\log\frac{1}{\varepsilon})$ iteration, còn Nesterov và FISTA đạt $O(\sqrt{\kappa}\log\frac{1}{\varepsilon})$ nhưng phải thêm momentum.

Silver step size schedule (Altschuler & Parrilo 2023; Bok & Altschuler, COLT 2025) là một dãy step size tính trước từ $(M, m)$, giảm độ phức tạp của GD xuống $O(\kappa^{0{,}7864}\log\frac{1}{\varepsilon})$ mà không cần momentum, và áp dụng được cho cả Proximal GD (Lasso, Elastic Net). Tốc độ này vẫn phụ thuộc vào $\kappa$ và vào thang đo của nghiệm. Đề tài khai thác cấu trúc của design matrix để giảm cả hai đại lượng đó.

---

## 2. Phương pháp

### 2.1. Hierarchical regularized linear model (`src/hierarchical.py`)

Với dòng $i$ thuộc cửa hàng $s(i)$, global feature $x_i \in \mathbb{R}^{465}$ và local feature $z_i \in \mathbb{R}^{40}$ (intercept, thứ, tháng, Promo, Promo × thứ, ngày lễ, lag, xu hướng, Fourier):

$$\hat y_i = x_i^\top\beta + z_i^\top\gamma_{s(i)}, \qquad \min_{\beta,\gamma}\ \tfrac12\sum_i c_i\left(y_i - \hat y_i\right)^2 + \tfrac{\lambda_g}{2}\|\beta\|^2 + \tfrac{\lambda_s}{2}\sum_s\|\gamma_s\|^2 .$$

- $\gamma_s$ là **độ lệch** của cửa hàng $s$ so với hiệu ứng chung; penalty $\lambda_s$ kéo độ lệch về 0 khi cửa hàng có ít bằng chứng (partial pooling, tương đương MAP của một linear mixed model).
- $c_i \propto e^{-a_i/\tau}$ là time-decay weight theo tuổi $a_i$ (năm) của dòng dữ liệu.
- **Gram matrix arrowhead.** Mỗi dòng chỉ thuộc một cửa hàng, nên chỉ cần lưu $G_{gg}$ (465×465), $G_{gs,s}$ (40×465) và $G_{ss,s}$ (40×40) cho từng cửa hàng: khoảng $2{,}3\cdot10^7$ số thay vì $2\cdot10^9$. $G$ được tính một lần theo từng khúc 100.000 dòng.
- **Lời giải chính xác** bằng Schur complement: khử $\gamma_s = A_s^{-1}(b_s - G_{gs,s}\beta)$ còn một hệ 465×465.
- **Block preconditioner** $P = \mathrm{blockdiag}(G_{gg} + \lambda_g I,\ G_{ss,1} + \lambda_s I,\ \dots,\ G_{ss,S} + \lambda_s I) = R^\top R$, tính bằng Cholesky trên từng block.
- **Hiệu chỉnh bias** $e^\delta \in [0{,}95; 1]$ cho dự báo trên thang log, chọn trên CV cho mọi model.

### 2.2. Silver step size schedule (`src/schedules.py`)

**Smooth convex và Proximal GD** (`silver_convex_schedule`). Với $\rho = 1+\sqrt{2}$ và $\nu(i)$ là 2-adic valuation của $i$ (số chữ số 0 ở cuối biểu diễn nhị phân):

$$\alpha_t = \frac{1 + \rho^{\nu(t+1) - 1}}{M}.$$

Dãy chuẩn hóa bắt đầu bằng $[\sqrt{2},\ 2,\ \sqrt{2},\ 2+\sqrt{2},\ \sqrt{2},\ 2,\ \sqrt{2},\ 1+(1+\sqrt{2})^2, \dots]$, với rate $O(n^{-1{,}2716})$ tại $n = 2^k - 1$.

**Strongly convex** (`silver_strongly_convex_schedule`). Schedule độ dài $2n$ được xây dựng đệ quy theo $h^{(2n)} = [\tilde h^{(n)}, a_{2n}, \tilde h^{(n)}, b_{2n}]$, với $a_n = \psi(y_n)$, $b_n = \psi(z_n)$, $\psi(u) = \frac{1+\kappa u}{M(1+u)}$ và

$$y_n = \frac{z_{n/2}}{\xi + \sqrt{1+\xi^2}}, \qquad z_n = z_{n/2}\left(\xi + \sqrt{1+\xi^2}\right), \qquad \xi = 1 - z_{n/2}.$$

Khi $z_{2^k} \to 1$, phép trừ `1.0 - z` bị catastrophic cancellation, nên code cập nhật trực tiếp $\xi_j = 1 - z_{2^j}$ bằng một biểu thức chỉ gồm số hạng dương và tính được bound $\tau_{2^k}$ chính xác đến $10^{-300}$.

Schedule xen kẽ nhiều step size ngắn với một số step size rất lớn, vượt xa ngưỡng $2/M$ (stepsize hedging). Objective gap vì vậy không giảm đơn điệu mà tăng tạm thời sau mỗi step size lớn.

![Silver step size schedule](results/figures/report/fig1_silver_schedules.png)

### 2.3. Phân tích phổ (`experiments/spectrum_diagnosis.py`)

- Eigenvector ứng với $\lambda_{\max}$ có **99,99%** khối lượng nằm trong 87 dense feature, chủ yếu là các profile lịch sử tương quan mạnh với nhau (`Hist_StoreDOW_Mean`, `Lag_4wk_Mean`, `Hist_StoreDOWPromo_Mean`).
- $\lambda_{\min} \approx \lambda_2$ đến từ các hướng gần suy biến giữa các cột one-hot của cùng một cửa hàng.
- Các sparse feature có second moment chỉ khoảng $1/1115$, nên hệ số tối ưu tương ứng lớn và chênh lệch thang đo với dense feature.

### 2.4. Preconditioner (`src/preconditioning.py`)

**Jacobi preconditioning** cho Lasso, Elastic Net và Huber-L2. Đổi biến $w = Su$ với $s_i = (G_{ii} + \lambda_2)^{-1/2}$. Hàm mục tiêu không đổi, penalty $\ell_1$ vẫn separable nên proximal operator vẫn là soft-thresholding (ngưỡng $\alpha\lambda_1 s_i$ cho tọa độ $i$). Preconditioner này không giảm $\kappa$, nhưng giảm thừa số $M\|w_0 - w^*\|^2$ trong bound của Bok & Altschuler nhiều bậc độ lớn.

**Block preconditioning** cho Ridge:

$$P = \mathrm{blockdiag}\left(G_{\text{dense}} + \lambda_2 I_{87},\ \left\{G_{[\text{Store}_j,\ \text{Store}_j\times\text{Promo},\ \text{Store}_j\times\text{Sat}]} + \lambda_2 I_3\right\}_{j=1}^{1115}\right) = R^\top R,$$

chạy GD theo $u = Rw$, với $R$ tính bằng Cholesky trên từng block. Preconditioner này xử lý đúng hai nguồn ill-conditioning ở mục 2.3.

| $\lambda_2$ | Không preconditioning | Jacobi | Block |
| :---: | :---: | :---: | :---: |
| $5\cdot10^{-4}$ | 19.857 | 22.219 | **11,9** |
| $2\cdot10^{-3}$ | 4.965 | 5.324 | **4,2** |

### 2.5. Best-iterate output (`src/optimizers.py`)

Theorem 1.1 (Part I) bảo đảm khoảng cách $\|w_n - w^*\|^2$, không bảo đảm objective gap. Bước cuối $b_{2^k}$ của mỗi khối dyadic là step size lớn nhất ($\alpha M \approx 7.107$ với $\kappa = 19.857$), làm objective gap tăng tạm thời dù khoảng cách vẫn giảm. Solver lưu lại iterate có $F$ nhỏ nhất trên toàn bộ quỹ đạo; với Gram matrix, việc tính $F$ dùng lại tích $Gw$ nên gần như không tốn thêm chi phí.

---

## 3. Dữ liệu và feature engineering

Tập `test.csv` yêu cầu dự báo 48 ngày (01/08 đến 17/09/2015). Pipeline dùng 48 ngày cuối của `train.csv` (14/06 đến 31/07/2015, 53.520 dòng) làm holdout có cùng horizon. Tập huấn luyện gồm $N = 798.454$ dòng cửa hàng mở cửa; biến mục tiêu là $\log(1+\text{Sales})$.

1. **Lag feature theo ngày dương lịch (lag ≥ 49 ngày).** Năm 2014, 180 cửa hàng ở Bavaria thiếu khoảng 6 tháng dữ liệu, nên `groupby("Store").shift(49)` theo chỉ số dòng sẽ lệch ngày. `src/features.py` dựng lưới 2D `(DayIdx × Store)` để lấy `log1p(Sales)` cách đúng 49, 56, 63, 70, 84, 182 và 364 ngày. Mọi lag đều lớn hơn horizon nên holdout và test chỉ dùng doanh số đã biết tại thời điểm dự báo.
2. **Empirical Bayes profile.** Trung bình có shrinkage theo thứ bậc `Store` → `(Store, DayOfWeek)` → `(Store, DayOfWeek, Promo)`, mức tăng doanh số khi có Promo, doanh số trung bình trên mỗi khách; chỉ tính trên phần train.
3. **Lịch và khuyến mãi.** `WasClosed_Yesterday`, `PreHoliday_NonSunday`, ngày đầu và cuối đợt Promo, trạng thái `Promo2` theo `PromoInterval`, thông tin đối thủ, 10 thành phần Fourier theo năm và theo tháng.
4. **Huấn luyện full-batch qua Gram matrix** (`GramCache` trong `src/models.py`). Gradient $Gw - b$ được tính trên $G \in \mathbb{R}^{3432\times3432}$ tính trước, nên 2.048 iteration full-batch chỉ mất vài giây trên CPU.

5. **Feature mở rộng cho hierarchical model.** Closure-run feature (ngày sau đợt đóng cửa dài, ngày trước đợt đóng cửa), tương tác thứ × {Promo, SchoolHoliday, ngày lương, Promo2}, tháng × thứ, StoreType × {tháng, thứ, Promo × thứ}, hinge spline tại 5 quantile của 7 biến liên tục, tích từng cặp của 9 biến lịch sử chính, và **forecast-origin feature** cho direct multi-horizon forecasting (mức doanh số gần nhất trước ngày cắt, horizon $h \sim U\{1..48\}$ khi train).
6. **Outlier.** Bộ lọc robust cho dòng train (residual so với median của (cửa hàng, thứ, Promo) và (cửa hàng, tháng), ngưỡng $k\cdot1{,}4826\cdot\mathrm{MAD}$) được đánh giá trên CV: lọc làm RMSPE tăng ở mọi ngưỡng (`results/hierarchical/outlier_cv.csv`), vì phần lớn dòng bị gắn cờ là hiệu ứng có thật như dịp Phục sinh. Cấu hình cuối không lọc; tập đánh giá không bao giờ bị lọc.
7. **Dữ liệu bẩn.** Cột `StateHoliday` lẫn số `0` và chuỗi `"0"`, được chuẩn hóa bằng `astype(str)`; 11 giá trị `Open` thiếu trong `test.csv` (cửa hàng 622, thứ Hai đến thứ Bảy) được điền là mở cửa.

---

## 4. Thực nghiệm

### 4.1. Dự báo: hierarchical model và tree ensemble (`experiments/hierarchical_forecast.py`)

Bốn cửa sổ 48 ngày: ba fold CV kết thúc 09/03, 26/04, 13/06/2015 (chọn $\tau \in \{1{,}5; 2; 3; 5\}$, $\lambda_s \in \{2{,}5; 5; 10; 20; 40\}\cdot10^{-5}$, hệ số bias và trọng số blend) và holdout 14/06–31/07/2015. Với mỗi cửa sổ, feature và profile chỉ dùng dữ liệu trước ngày cắt. CV chọn $\tau = 3$, $\lambda_s = 10^{-4}$, trọng số blend 0,3.

| Model | Fold 1 | Fold 2 | Fold 3 | Holdout |
| :--- | :---: | :---: | :---: | :---: |
| Blend (Hierarchical Ridge + LightGBM) | **0,1754** | **0,1093** | **0,1004** | **0,1099** |
| LightGBM | 0,1761 | 0,1127 | 0,1026 | 0,1149 |
| XGBoost | 0,1829 | 0,1135 | 0,1063 | 0,1138 |
| HistGradientBoosting | 0,1875 | 0,1143 | 0,1081 | 0,1156 |
| Hierarchical Ridge | 0,1812 | 0,1159 | 0,1180 | 0,1182 |
| RandomForest | 0,1960 | 0,1290 | 0,1266 | 0,1265 |

![RMSPE trên bốn cửa sổ](results/figures/report/fig9_rolling.png)

**Phân tích lỗi.** Ở fold 3, khoảng cách với LightGBM tập trung vào ba ngày lễ (01/05, 14/05, 25/05/2015), khi chỉ một số cửa hàng mở cửa và mỗi cửa hàng phản ứng rất khác nhau (0,13–3 lần mức thường ngày):

| Cửa sổ | Dòng mở cửa ngày lễ | Hierarchical / LightGBM (mọi dòng) | Hierarchical / LightGBM (bỏ các dòng này) |
| :--- | :---: | :---: | :---: |
| Fold 2 | 49 (0,11%) | 0,1159 / 0,1127 | 0,1105 / 0,1088 |
| Fold 3 | 172 (0,40%) | 0,1180 / 0,1026 | 0,1041 / 0,1002 |

Fold 1 khó với mọi model: một dòng duy nhất (cửa hàng 898, ngày 31/01/2015) chiếm 15% tổng bình phương sai số, và ngày Carnival 16/02/2015 không có trong dữ liệu.

![RMSPE trên holdout của mọi model](results/figures/report/fig7_baselines.png)

![Dự báo và giá trị thực trên holdout](results/figures/report/fig8_forecast.png)

### 4.2. Huấn luyện hierarchical Ridge

$M$ tính bằng Lanczos trên toán tử $v \mapsto Hv$; $m = \min(\lambda_g, \lambda_s)$ khi không preconditioning. 1.024 iteration từ $w_0 = 0$, so với nghiệm chính xác.

| Preconditioner | Solver | Gap sau 1.024 it. | it. tới $10^{-6}$ | it. tới $10^{-10}$ | Val RMSPE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Không ($\kappa$ = 396.926) | Constant $2/(M+m)$ | 1,6e-3 | – | – | 0,1256 |
| | Silver (Part I) | 7,5e-4 | – | – | 0,1236 |
| | Nesterov (momentum) | 5,0e-5 | – | – | 0,1191 |
| Block ($\kappa$ = 193,5) | Constant $2/(M+m)$ | 4,4e-12 | 438 | 873 | 0,1182 |
| | Silver (Part I) | < 1e-15 | **115** | **287** | 0,1182 |
| | Nesterov (momentum) | < 1e-15 | 47 | 117 | 0,1182 |
| – | Nghiệm chính xác (Schur complement) | 0 | – | – | 0,1182 |

![Objective gap khi huấn luyện hierarchical Ridge](results/figures/report/fig10_hier_solvers.png)

Các mục 4.3–4.5 kiểm chứng Silver step size trên bốn lớp bài toán (Ridge, Lasso, Elastic Net, Huber-L2) với bộ feature phẳng $d = 3.432$, nơi có thể tính đầy đủ phổ của Hessian.

### 4.3. Silver step size khi chưa preconditioning

Objective gap được đo tại các dyadic checkpoint, nơi lý thuyết đưa ra bảo đảm.

| Model | Solver | $\kappa$ | $T$ | $F(w) - F^*$ | Sparsity | Val RMSPE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Ridge ($\lambda_2 = 5\cdot10^{-4}$) | Constant $2/(M+m)$ | 19.857 | 2.048 | 4,31e-02 | 0% | 0,3528 |
| | Silver (Part I) | 19.857 | 2.048 | 5,23e-03 | 0% | 0,1767 |
| | Chebyshev | 19.857 | 2.048 | 2,24e-27 | 0% | 0,1407 |
| | Nesterov (momentum) | 19.857 | 2.048 | 1,03e-16 | 0% | 0,1407 |
| Lasso ($\lambda_1 = 2\cdot10^{-5}$) | ISTA $1/M$ | $\infty$ | 2.047 | 3,63e-04 | 97,3% | 0,1413 |
| | Silver Proximal | $\infty$ | 2.047 | 5,32e-06 | 97,6% | 0,1417 |
| | FISTA (momentum) | $\infty$ | 2.047 | 1,25e-08 | 97,6% | 0,1417 |
| Elastic Net ($\lambda_1 = 1{,}5\cdot10^{-5}$, $\lambda_2 = 5\cdot10^{-4}$) | ISTA $1/M$ | 19.857 | 2.047 | 2,35e-04 | 97,1% | 0,1411 |
| | Silver Proximal | 19.857 | 2.047 | 5,82e-07 | 97,4% | 0,1413 |
| | V-FISTA (momentum) | 19.857 | 2.047 | 7,86e-16 | 97,4% | 0,1413 |
| Huber-L2 ($\delta = 0{,}12$, $\lambda_2 = 2\cdot10^{-3}$) | Constant $2/(M+m)$ | 4.965 | 256 | 2,84e-04 | 0% | 0,1395 |
| | Silver (Part I) | 4.965 | 256 | 4,43e-05 | 0% | 0,1403 |
| | Chebyshev | 4.965 | 256 | 1,62e-02 | 0% | 0,3466 |
| | Nesterov (momentum) | 4.965 | 256 | 3,57e-07 | 0% | 0,1396 |

- Silver cho objective gap nhỏ hơn constant step size trên cả bốn bài toán: 68 lần trên Lasso, 404 lần trên Elastic Net, 6,4 lần trên Huber-L2. Momentum vẫn nhanh hơn, phù hợp với lý thuyết.
- Chebyshev đạt machine precision trên Ridge nhưng không hội tụ trên Huber-L2, vì Hessian của Huber loss thay đổi theo $w$. Silver vẫn hội tụ trong cả hai trường hợp.
- Trên Ridge, iterate tại checkpoint 2048 rơi ngay sau step size lớn nhất nên objective gap cao (5,2e-3), dù khoảng cách đến nghiệm đạt 0,0028, nhỏ hơn bound lý thuyết 0,081. Best-iterate output xử lý đúng hiện tượng này.

### 4.4. Preconditioned Silver GD

| Bài toán | Cấu hình | Objective gap | Iteration đến ngưỡng | Val RMSPE |
| :--- | :--- | :---: | :---: | :---: |
| Ridge (ngưỡng $10^{-10}$) | Silver, iterate tại checkpoint | 5,2e-3 | > 2.048 | 0,1767 |
| | Silver + best iterate | 1,8e-6 | > 2.048 | 0,1408 |
| | Silver + Jacobi + best iterate | 8,6e-9 | > 2.048 | 0,1407 |
| | Silver + block + best iterate | < 1e-16 | **38** | 0,1407 |
| | Constant + block | < 1e-16 | 54 | 0,1407 |
| | Nesterov + block (momentum) | 1,4e-17 | 28 | 0,1407 |
| Lasso (ngưỡng $10^{-6}$) | Silver Proximal | 5,3e-6 | > 2.047 | 0,1417 |
| | Silver Proximal + Jacobi | 3,1e-8 | **1.026** | 0,1417 |
| | FISTA (momentum) | 1,9e-8 | 599 | 0,1417 |
| Elastic Net (ngưỡng $10^{-8}$) | Silver Proximal | 5,8e-7 | > 2.047 | 0,1413 |
| | Silver Proximal + Jacobi | 6,2e-10 | **1.120** | 0,1413 |
| | V-FISTA (momentum) | 8,3e-16 | 783 | 0,1413 |

![Ridge và Huber-L2 với các preconditioner](results/figures/report/fig5_precond_ridge_huber.png)

![Lasso và Elastic Net với Jacobi preconditioning](results/figures/report/fig6_precond_lasso_enet.png)

### 4.5. So sánh với solver của scikit-learn (`experiments/baselines.py`)

| Nhóm | Model | Val RMSPE | $R^2$ (log) | Thời gian huấn luyện |
| :--- | :--- | :---: | :---: | :---: |
| Naive | Cùng thứ, 7 tuần trước (lag 49) | 0,3351 | 0,447 | – |
| | Empirical Bayes mean (Store, DayOfWeek, Promo) | 0,1425 | 0,879 | – |
| scikit-learn | Ridge (Cholesky) | 0,1407 | 0,896 | 3,4 s |
| | Lasso (coordinate descent) | 0,1417 | 0,894 | 96 s |
| | ElasticNet (coordinate descent) | 0,1412 | 0,895 | 100 s |
| | SGDRegressor (5 epoch) | 0,1403 | 0,895 | 2,0 s |
| Silver GD | Lasso + Silver Proximal | 0,1417 | 0,894 | 8,5 s |
| | Elastic Net + Silver Proximal | 0,1413 | 0,895 | 5,5 s |
| | Huber-L2 + Silver (Part I) | 0,1403 | 0,896 | 25 s |

Trên bộ feature phẳng, Silver GD đạt cùng chất lượng với solver chính xác, và Proximal GD trên Gram matrix nhanh hơn coordinate descent hơn 10 lần. Mọi model phẳng dừng ở khoảng 0,140: giới hạn nằm ở cấu trúc model chứ không ở thuật toán tối ưu, và đó là động cơ của hierarchical model.

---

## 5. Cấu trúc repository

```text
Retail-Demand-Forecasting-/
├── run_all.py                    # Chạy toàn bộ pipeline (6 stage)
├── run_experiments.py            # Stage 1: features, Gram matrix, so sánh step size schedule
├── src/
│   ├── features.py               # Feature không có data leakage (phẳng, mở rộng, forecast-origin, rolling fold)
│   ├── hierarchical.py           # Hierarchical Ridge: Gram arrowhead, Schur complement, block preconditioner
│   ├── models.py                 # Ridge, Lasso, ElasticNet, Huber-L2, proximal operator, GramCache
│   ├── schedules.py              # Silver, Chebyshev, constant step size
│   ├── preconditioning.py        # Jacobi và block preconditioning
│   ├── optimizers.py             # GD / Proximal GD, Nesterov / FISTA, best-iterate output
│   ├── metrics.py                # RMSPE, RMSE, MAE, R^2
│   └── plotting.py               # Biểu đồ SVG và dashboard HTML
├── experiments/
│   ├── spectrum_diagnosis.py     # Stage 2: phổ của G và condition number
│   ├── preconditioned_silver.py  # Stage 3: preconditioned Silver GD trên 4 bài toán
│   ├── baselines.py              # Stage 4: naive forecast, scikit-learn, SGD
│   ├── hierarchical_forecast.py  # Stage 5: rolling-origin CV, tree ensemble, blend, so sánh solver
│   ├── make_report_figures.py    # Stage 6: hình (PDF cho báo cáo, PNG cho README)
│   └── make_report_tables.py     # Stage 6: bảng LaTeX từ kết quả CSV
├── tests/test_silver_theory.py   # Unit test cho công thức và bound lý thuyết
├── report/                       # Báo cáo LaTeX và main.pdf
├── papers/                       # Ba bài báo tham khảo (không đưa vào git)
├── rossmann-store-sales/         # Dữ liệu Kaggle (không đưa vào git)
└── results/
    ├── metrics_summary.csv       # Stage 1: kết quả tối ưu và dự báo
    ├── convergence_traces.csv    # Stage 1: objective gap theo iteration
    ├── dashboard.html            # Tổng hợp kết quả stage 1
    ├── preconditioning/          # Stage 2–3: spectrum.csv, summary.csv, traces.csv
    ├── baselines/                # Stage 4: baselines_summary.csv
    ├── hierarchical/             # Stage 5: rolling_scores.csv, holdout_scores.csv, cv_grid.csv, error_analysis.csv, solver_summary.csv
    ├── figures/                  # Biểu đồ SVG (stage 1) và PNG (figures/report/)
    └── logs/                     # Log của các lần chạy
```

---

## 6. Cài đặt và chạy

**Môi trường.** Python ≥ 3.10; đã kiểm thử với Python 3.13, numpy 2.5, pandas 3.1, scikit-learn, matplotlib, LightGBM 4.7 và XGBoost 3.4.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

**Dữ liệu.** Đặt `train.csv`, `test.csv` và `store.csv` vào `./rossmann-store-sales/`, tải từ trang cuộc thi Rossmann Store Sales trên Kaggle hoặc từ bản sao công khai có cùng nội dung (1.017.209 / 41.088 / 1.115 dòng):

```powershell
kaggle datasets download -d pratyushakar/rossmann-store-sales -p rossmann-store-sales --unzip
```

**Chạy.**

```powershell
python -m pytest tests -q            # unit test
python run_all.py                    # toàn bộ pipeline, khoảng 4 giờ trên laptop 8 GB RAM (phần lớn là tree model)
python run_all.py --only hier        # chỉ phần hierarchical model và so sánh với tree ensemble
python run_all.py --only precond     # chỉ chạy một stage
python run_all.py --from baselines   # chạy từ một stage trở đi
python experiments/hierarchical_forecast.py submit  # train 100% train.csv ở chế độ Blend và xuất file nộp Kaggle
```

**Chạy trực tiếp trên Kaggle Notebook (chế độ Blend):**
Import file [`kaggle_blend_submission.ipynb`](kaggle_blend_submission.ipynb) (hoặc chạy 2 dòng sau trong một Kaggle Notebook đã gắn input *Rossmann Store Sales* và bật Internet):

```bash
!rm -rf ML-project && git clone --depth 1 https://github.com/vu-hoang-tuan/ML-project.git
!python ML-project/experiments/hierarchical_forecast.py submit
```

Lệnh `submit` tự động nhận diện `/kaggle/input/rossmann-store-sales`, huấn luyện **Blend (Hierarchical Ridge + LightGBM)** trên 100% `train.csv` và xuất `/kaggle/working/submission.csv` (hỗ trợ thêm `--solver silver`, `--data-dir`, `--out`).

Mỗi stage chạy trong một process riêng để giới hạn bộ nhớ. Stage `report` biên dịch `report/main.pdf` nếu máy có `pdflatex` (MiKTeX hoặc TeX Live).

---

## 7. Tài liệu tham khảo

1. Altschuler, J. M., & Parrilo, P. A. (2023a; J. ACM 2025). *Acceleration by Stepsize Hedging I: Multi-Step Descent and the Silver Stepsize Schedule*. arXiv:2309.07879.
2. Altschuler, J. M., & Parrilo, P. A. (2023b; Math. Program. 2024). *Acceleration by Stepsize Hedging II: Silver Stepsize Schedule for Smooth Convex Optimization*. arXiv:2309.16530.
3. Bok, J., & Altschuler, J. M. (COLT 2025). *Accelerating Proximal Gradient Descent via Silver Stepsizes*. arXiv:2412.05497.
4. Young, D. (1953). *On Richardson's method for solving linear systems with positive definite matrices*. Journal of Mathematics and Physics, 32(1–4), 243–255.
5. Nesterov, Y. (1983). *A method for solving the convex programming problem with convergence rate O(1/k²)*. Soviet Mathematics Doklady.
6. Beck, A., & Teboulle, M. (2009). *A fast iterative shrinkage-thresholding algorithm for linear inverse problems*. SIAM Journal on Imaging Sciences.
7. Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*. NeurIPS.
8. Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
9. Kaggle (2015). *Rossmann Store Sales*. https://www.kaggle.com/competitions/rossmann-store-sales
