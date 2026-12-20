# Bản nháp diễn giải kết quả mô hình (Mục 6 — Phần của B)

## 1. Thí nghiệm loại trừ (Ablation) trên Validation (`T = 140`)
* **Kết quả chính (nhóm bài mới `new`, `n_users = 30,678`):**
  * `als_freq_recency` (`f=64, λ=1, α=40, τ=7, ε=1, 15 vòng`): `NDCG@20 = 0.1027` `[0.1007, 0.1045]`, `Recall@20 = 0.1316` `[0.1291, 0.1340]`.
  * `als_freq` (`α=1`): `NDCG@20 = 0.0879` `[0.0861, 0.0895]`, `Recall@20 = 0.1143`.
  * `als_binary` (`α=1`): `NDCG@20 = 0.0878` `[0.0861, 0.0894]`, `Recall@20 = 0.1142`.
  * Baseline `recent_popularity` (`pop_30d`): `NDCG@20 = 0.0564` `[0.0550, 0.0577]`, `Recall@20 = 0.0656`.
* **Diễn giải theo bản chất mô hình:**
  * Chênh lệch giữa `als_freq_recency` và `als_freq` là `+0.0147` (`CI 95% [0.0136, 0.0160]`, có ý nghĩa thống kê), trong khi `als_freq` gần như không khác biệt có ý nghĩa so với `als_binary` (`+0.0001`, CI chứa `0`).
  * Điều này cho thấy **chỉ đếm tần suất thô (`freq`) chưa đủ**: một bài nghe nhiều lần từ vài tháng trước có thể không còn phản ánh gu hiện tại, thậm chí tạo nhiễu nếu không có suy giảm thời gian. Khi kết hợp **độ gần đây (`exp(-Δ/τ)` với `τ = 7 ngày`)** và **nén logarit (`log1p(s/ε)`)**, trọng số tin cậy `c_ui` kéo vector người dùng `x_u` bám sát gu âm nhạc hiện hành, giúp `als_freq_recency` vượt `recent_popularity` tới **+82.0% về `NDCG@20`** (`+0.0463`, CI `[0.0442, 0.0483]`).
  * Trên nhóm bài quen (`fam`, `n_users = 27,701`), `pure_repeat` đạt `NDCG@20 = 0.3919`, cao hơn `als_freq_recency` (`0.3185`) vì ALS tối ưu tích vô hướng `x_u · y_i` trên không gian tiềm ẩn chung thay vì bám trực tiếp tần suất nghe lại cực đoan — đây là cơ sở thực nghiệm cho việc tách riêng `rerank` ở bước ghép danh sách.

## 2. Đường học (4.4) và Độ nhạy tham số (4.5)
* **Đường học (`learning_curves.csv`, 25 vòng):**
  * Hàm mục tiêu `J` giảm đơn điệu ở cả 4 cấu hình góc (`f ∈ {16, 128} × λ ∈ {0.01, 10.0}`), phần lớn mức giảm tập trung ở 5 vòng đầu và gần bão hòa quanh vòng 12–15 (ví dụ `f=128, λ=10`: `1.894e7` ở vòng 1 → `1.185e7` ở vòng 15 → `1.181e7` ở vòng 25).
  * `f = 16` có `J` cuối cao hơn hẳn (`1.708e7`–`1.726e7`), biểu hiện **kém khớp (underfitting)** do không gian tiềm ẩn quá hẹp. `f = 128` đạt `J` thấp nhất (`1.131e7`–`1.181e7`) nhưng trên validation `NDCG@20` lại thấp hơn `f = 64` (`0.1012` so với `0.1027`), cho thấy dấu hiệu **quá khớp nhẹ (overfitting)** khi tăng số chiều vượt `64`.
* **Độ nhạy (`sensitivity_val_T140.csv`):**
  * `f`: `16 (0.0943) → 32 (0.0996) → 64 (0.1027) → 128 (0.1012)` → chọn `f = 64`.
  * `λ`: ít nhạy trong dải `[0.01, 10.0]` (`0.1027` ở `0.01, 0.1, 1.0` và `0.1029` ở `10.0`) → giữ `λ = 1.0` đã chốt từ quét sơ bộ.
  * `α`: tăng từ `1` (`0.0903`) → `10` (`0.1006`) → `40` (`0.1027`) → `α = 40` tạo độ tương phản tin cậy tốt nhất giữa bài đã nghe và bài chưa nghe.
  * `τ`: `7 ngày (0.1027) > 14 ngày (0.1004) > 30 ngày (0.0938)` → gu nghe nhạc ngắn hạn (~1 tuần) quyết định mạnh nhất khả năng khám phá bài mới trong cửa sổ 7 ngày tới.

## 3. Độ ổn định theo nhiều Seed (4.6) và Chiến lược cập nhật (4.8)
* **Nhiều seed (`42, 43, 44`) trên validation (`T = 140`):** `NDCG@20` nhóm `new` đạt **`0.10259 ± 0.00009`**, nhóm `fam` đạt **`0.31854 ± 0.00016`**. Độ lệch chuẩn rất nhỏ chứng tỏ nghiệm ALS ổn định dù hàm mục tiêu `J` không lồi toàn cục.
* **So sánh 3 chiến lược cập nhật (4.8, validation `T = 140..155`, 5.000 user):**
  * `no_update`: `NDCG@20` nhóm `new = 0.03431` (`Recall@20 = 0.07146`, `167.1s`).
  * `fold_in` hằng ngày: `NDCG@20` nhóm `new = 0.03864` (`Recall@20 = 0.08045`, `183.7s`, **+12.6%** so với không cập nhật).
  * `fold_in` + huấn luyện lại hằng tuần (warm-start `Y0`): `NDCG@20` nhóm `new = 0.03953` (`Recall@20 = 0.08254`, `357.5s`, **+2.3%** so với chỉ `fold_in`).
  * Điều này khẳng định cập nhật vector người dùng `x_u` theo ngày và định kỳ làm mới không gian bài hát `Y` đều mang lại lợi ích thực tế trong mô phỏng vận hành hằng ngày.

## 4. Kết quả Replay Test chính thức (`T = 162..177`)
* **Huấn luyện lại tại `T = 162` (ngày `1..162`, `8,858,060` cặp quan sát):** cả 3 seed `42, 43, 44` đều hội tụ ổn định (`J` cuối lần lượt `14,245,199`, `14,243,549`, `14,244,895`, `sanity_J_monotonic = True`, `sanity_score_users_ok = True`).
* **Replay test 1 lần (`metrics_by_day.csv`, trung bình qua 16 ngày `T = 162..177`, `rho = 0.5`):**
  * **Nhóm bài mới (`new`):** ALS đạt `Recall@20 = 0.0864 ± 0.0024` (so với `popularity = 0.0517 ± 0.0030`, vượt **+67.1%**) và `NDCG@20 = 0.0406 ± 0.0013` (so với `popularity = 0.0380 ± 0.0014`).
  * **Nhóm bài quen (`fam`):** ALS (kết hợp `repeat_scores` qua `rerank`) đạt `NDCG@20 = 0.2830 ± 0.0038` và `Recall@20 = 0.2745 ± 0.0042` (so với `popularity = 0.0886` và `0.0983`).
  * **Lưu ý đọc chỉ số tại `K = 10`:** Trong danh sách ghép `N = 20` với `rho = 0.5`, các bài quen từ `repeat_scores` được ưu tiên xen kẽ ở nửa đầu nên `Recall@10` nhóm `new` thấp (`0.0018`), trong khi toàn bộ phần đóng góp bài mới của ALS thể hiện rõ ở `K = 20`.
