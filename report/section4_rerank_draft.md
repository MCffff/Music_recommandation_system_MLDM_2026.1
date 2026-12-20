# Bản nháp Mục 4.7: Xếp hạng lại (Reranking) — Phần của A

## 4.7.1. Động lực và nguyên tắc tách hai thang đo

Trong dữ liệu nghe nhạc Deezer, hành vi nghe lặp bài đã từng nghe chiếm tới `53,55%` tổng lượt nghe (`53,66%` trên mẫu chính 3%). Kết quả trên tập validation (`T = 140`, xem `report/section6_als_draft.md`) cho thấy hai mô hình có thế mạnh bổ trợ rõ rệt:

- **Bài mới (`new`):** `Implicit ALS` (`als_freq_recency`, `f = 64, λ = 1, α = 40, τ = 7`) đạt `NDCG@20 = 0.1027` (`Recall@20 = 0.1316`), vượt xa `Recent Popularity` (`0.0564`).
- **Bài quen (`fam`):** `Pure Repeat-Listening` (xếp theo tín hiệu suy giảm mũ $s_{ui}$) đạt `NDCG@20 = 0.3919` (`Recall@20 = 0.4575`), cao hơn đáng kể so với `ALS` trên nhóm bài quen (`0.3185`).

Vì điểm dự đoán của `ALS` ($\hat{p}_{ui} = x_u^\top y_i$) xấp xỉ biến nhị phân $p_{ui} \in \{0, 1\}$, còn điểm nghe lặp $s_{ui} = \sum_k e^{-\Delta_k / \tau}$ là tổng trọng số thời gian không bị chặn trên (có thể lớn gấp nhiều lần 1), **hai đại lượng này nằm trên hai thang đo khác nhau**. Việc cộng trực tiếp hoặc trộn chung điểm số để xếp hạng sẽ làm thang lớn lấn át hoàn toàn thang nhỏ và làm biến dạng ý nghĩa thống kê. Do đó, hệ thống **không trộn điểm** mà xếp hạng riêng hai danh sách rồi ghép theo tỷ lệ số lượng $\rho$.

## 4.7.2. Cơ chế ghép theo tỷ lệ $\rho$ (`src/rec/rerank.py`)

Hàm `rerank(new_list, fam_list, rho, N=20)` nhận đầu vào gồm:

- `new_list`: danh sách bài chưa từng nghe đến hết ngày $T$, xếp giảm dần theo điểm `ALS`.
- `fam_list`: danh sách bài đã nghe đến hết ngày $T$, xếp giảm dần theo điểm nghe lặp $s_{ui}$ (từ `repeat_scores` của C).
- $\rho \in [0, 1]$: tỷ lệ bài quen mục tiêu.
- $N = 20$: độ dài danh sách gợi ý cuối cùng.

Quy trình thực thi bảo đảm **đủ $N$ bài, không trùng lặp và bảo toàn thứ tự nội bộ**:

1. Loại trùng lặp trong từng danh sách nhưng giữ nguyên thứ tự xếp hạng gốc.
2. Tính số lượng bài quen mục tiêu: $k_{\text{fam}}^{\text{target}} = \mathrm{round}(N \times \rho)$.
3. Lấy $k_{\text{fam}} = \min(|\text{fam\_list}|, k_{\text{fam}}^{\text{target}})$ bài đầu từ `fam_list`.
4. Loại các bài đã chọn khỏi `new_list`, lấy $N - k_{\text{fam}}$ bài đầu từ phần còn lại của `new_list`. Nhờ đó, **khi thiếu bài quen** (ví dụ người dùng mới hoặc nghe rất ít bài), hệ thống tự động bù phần thiếu bằng bài mới từ `ALS`.
5. Nếu vẫn còn thiếu vị trí (khi `new_list` không đủ ứng viên), bù tiếp bằng các bài quen còn lại chưa xuất hiện trong danh sách.
6. Ghép phần bài quen trước phần bài mới để trả về danh sách `N` bài cuối cùng (`fam + new`).

Ngoài ra, mô-đun cung cấp `rank_familiar_from_scores` để đọc trực tiếp ma trận thưa CSR từ `repeat_scores` (bỏ qua giá trị $\le 0$, phá hòa tất định theo `track_idx` tăng dần) và `rerank_users` để chạy theo lô cho cả chế độ cố định lẫn cá nhân hóa.

## 4.7.3. Hai phiên bản tỷ lệ: $\rho$ cố định và $\rho_u$ cá nhân hóa

1. **Phiên bản cố định ($\rho \in \{0.3, 0.5, 0.7\}$):** áp dụng cùng một hạn ngạch bài quen cho mọi người dùng (tương ứng 6, 10, 14 bài quen trong top-20). Đây là mốc dễ kiểm soát và dễ giải thích khi trình bày sản phẩm.
2. **Phiên bản cá nhân hóa theo người dùng ($\rho_u$):** ước lượng thói quen nghe lặp của từng người dùng $u$ với phép làm mượt (co cụm về tỷ lệ nghe lặp toàn cục `0.5355`):

$$\rho_u = \frac{n_{\text{rep}, u} + a \times 0.5355}{n_u + a}$$

trong đó $n_u$ là tổng số lượt nghe của $u$ đến hết ngày $T$, $n_{\text{rep}, u} = n_u - n_{\text{unique}, u}$ là số lượt nghe lặp đến hết ngày $T$, và $a \ge 0$ là hệ số co cụm:

- Khi $n_u$ nhỏ (người dùng ít dữ liệu hoặc *cold-start*), $\rho_u$ được kéo về tiên nghiệm toàn cục `0.5355` để tránh ước lượng quá dao động.
- Khi $n_u$ lớn, $\rho_u$ bám sát tỷ lệ nghe lặp thực tế của chính người đó.
- Tham số $a$ càng lớn thì mức co cụm về `0.5355` càng mạnh; khi $a$ nhỏ, $\rho_u$ bám sát hành vi cá nhân nhanh hơn.
- **Chống rò rỉ thời gian:** hàm `compute_user_rhos(events, T, a, ...)` chỉ lọc các sự kiện có `day_index <= T`.

Trong pipeline `src/pipeline/replay.py`, cả hai chế độ (`fixed` và `personalized`) đã được tích hợp trực tiếp qua `cfg["rerank"]` và cờ CLI của `scripts/06_run_replay.py` (`--rerank-mode`, `--rho`, `--rerank-a`).

## 4.7.4. Kết quả đánh giá trên Validation (`T = 140`)

Danh sách top-20 sau `rerank` được đánh giá với cấu hình `ALS` đã khóa của B (`als_freq_recency_f64_lam1_a40_tau7_eps1_it15`, `seed = 42`) và `Pure Repeat` ($\tau = 14$) trên cùng tập người dùng validation (`experiments/results/results.csv`, model `als_rerank`):

- Tập đáp án hợp nhất `all`: `32,927` người dùng có ít nhất một bài nghe trong cửa sổ $T+1..T+7$.
- Tập đáp án bài mới `new`: `30,678` người dùng.
- Tập đáp án bài quen `fam`: `27,701` người dùng.

### Bảng 4.7.1 — Hiệu năng `als_rerank` trên Validation (`T = 140`, `K = 20`, CI 95%)

| Biến thể | `all` `NDCG@20` | `all` `Recall@20` | `fam` `NDCG@20` | `fam` `Recall@20` | `new` `NDCG@20` | `new` `Recall@20` |
| --- | --- | --- | --- | --- | --- | --- |
| `rho = 0` (chỉ ALS bài mới) | `0.0643` `[0.0632, 0.0655]` | `0.0545` `[0.0535, 0.0554]` | `0.0000` `[0.0000, 0.0000]` | `0.0000` `[0.0000, 0.0000]` | `0.1027` `[0.1007, 0.1045]` | `0.1316` `[0.1291, 0.1340]` |
| `rho = 0.3` | `0.1904` `[0.1882, 0.1925]` | `0.1356` `[0.1339, 0.1373]` | `0.2357` `[0.2330, 0.2385]` | `0.1939` `[0.1912, 0.1965]` | `0.0559` `[0.0549, 0.0569]` | `0.1063` `[0.1040, 0.1084]` |
| `rho = 0.5` *(khóa mặc định)* | `0.2262` `[0.2237, 0.2287]` | `0.1760` `[0.1737, 0.1781]` | `0.3037` `[0.3005, 0.3070]` | `0.2973` `[0.2936, 0.3011]` | `0.0416` `[0.0408, 0.0425]` | `0.0860` `[0.0839, 0.0880]` |
| `rho = 0.7` | `0.2467` `[0.2439, 0.2493]` | `0.2010` `[0.1985, 0.2034]` | `0.3466` `[0.3433, 0.3500]` | `0.3712` `[0.3670, 0.3750]` | `0.0291` `[0.0284, 0.0298]` | `0.0631` `[0.0612, 0.0648]` |
| `rho = 1` (chỉ Nghe lặp) | `0.2627` `[0.2597, 0.2655]` | `0.2209` `[0.2181, 0.2234]` | `0.3919` `[0.3883, 0.3954]` | `0.4575` `[0.4534, 0.4617]` | `0.0057` `[0.0052, 0.0061]` | `0.0081` `[0.0075, 0.0088]` |
| `rho_u (a = 10)` | `0.2271` `[0.2245, 0.2295]` | `0.1743` `[0.1720, 0.1764]` | `0.2884` `[0.2851, 0.2916]` | `0.2594` `[0.2562, 0.2627]` | `0.0476` `[0.0466, 0.0484]` | `0.0918` `[0.0897, 0.0937]` |
| `rho_u (a = 100)` *(khóa cá nhân hóa)* | `0.2326` `[0.2300, 0.2352]` | `0.1819` `[0.1796, 0.1841]` | `0.3080` `[0.3045, 0.3114]` | `0.2967` `[0.2930, 0.3004]` | `0.0424` `[0.0415, 0.0432]` | `0.0860` `[0.0840, 0.0880]` |

**Nhận xét chính trên Validation:**

1. **Đánh đổi giữa quen và mới:** tăng $\rho$ từ `0` lên `1` làm `all` `NDCG@20` tăng đơn điệu (`0.0643 → 0.2627`) nhờ tỷ trọng nghe lặp cao, nhưng đồng thời đẩy khả năng khám phá bài mới (`new` `Recall@20`) sụt giảm từ `0.1316` xuống `0.0081`. Đây chính là lý do nhóm không chọn $\rho = 1$ và luôn phải báo cáo tách rời cả ba nhóm `all`, `fam`, `new`.
2. **Hiệu quả của `rho_u` cá nhân hóa (`a = 100`):** so với `rho = 0.5` cố định, `rho_u (a = 100)` cải thiện đồng thời `all` `NDCG@20` (`0.2326` so với `0.2262`, khoảng tin cậy 95% không giao nhau), `all` `Recall@20` (`0.1819` so với `0.1760`) và `fam` `NDCG@20` (`0.3080` so với `0.3037`), trong khi **vẫn giữ nguyên** `new` `Recall@20 = 0.0860` và nhỉnh hơn về `new` `NDCG@20` (`0.0424` so với `0.0416`).
3. **So sánh `a = 10` và `a = 100`:** `a = 10` bám sát hành vi cá nhân nhanh hơn nhưng dễ bị nhiễu với người dùng ít lượt nghe, khiến `all` `NDCG@20` thấp hơn `a = 100` (`0.2271` so với `0.2326`). Do đó, nhóm chốt `a = 100` cho biến thể cá nhân hóa.
4. **Hiện tượng ở `K = 10`:** do hàm `rerank` đặt các bài quen lên trước bài mới (`fam + new`), khi $\rho \ge 0.5$ toàn bộ 10 vị trí đầu thường thuộc nhóm bài quen. Vì vậy `new` `Recall@10` giảm xuống `0.0022` ở $\rho \ge 0.5$ (chỉ xuất hiện khi người dùng thiếu bài quen và được bù bài mới), còn toàn bộ đóng góp bài mới thể hiện ở nửa sau của danh sách (`K = 20`).

### Quyết định khóa tham số trước Test (`docs/decision_log.md`)

- **Cấu hình mặc định cho Replay Test chính thức (`config.yaml`):** `rho = 0.5` cố định (cân bằng 10 bài quen + 10 bài mới).
- **Biến thể cá nhân hóa được chốt:** `rho_u` với hệ số co `a = 100` và tiên nghiệm `0.5355`.
- **Không chỉnh sửa** $\rho$ hay $a$ sau khi xem kết quả trên tập `test`.

## 4.7.5. Kết quả trên Replay Test (`T = 162..177`)

Số liệu mốc mặc định `rho = 0.5` (từ `report/section6_als_draft.md`, trung bình qua 16 ngày replay test):

| Biến thể | `all` `NDCG@20` | `all` `Recall@20` | `fam` `NDCG@20` | `fam` `Recall@20` | `new` `NDCG@20` | `new` `Recall@20` |
| --- | --- | --- | --- | --- | --- | --- |
| `rho = 0.5` *(chính thức)* | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `0.2830 ± 0.0038` | `0.2745 ± 0.0042` | `0.0406 ± 0.0013` | `0.0864 ± 0.0024` |
| `rho = 0.3` | `[ĐIỀN SỐ NẾU C CHẠY]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` |
| `rho = 0.7` | `[ĐIỀN SỐ NẾU C CHẠY]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` |
| `rho_u (a = 100)` | `[ĐIỀN SỐ NẾU C CHẠY]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` | `[ĐIỀN SỐ]` |

> Lưu ý: chỉ số `fam` và `new` của `rho = 0.5` được lấy trực tiếp từ `report/section6_als_draft.md` (`metrics_by_day.csv`). Các ô `[ĐIỀN SỐ]` sẽ được cập nhật nếu nhóm xuất thêm bảng gộp `all` và các biến thể `rho` đối chiếu trên test.
