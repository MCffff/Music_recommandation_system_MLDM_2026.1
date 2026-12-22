# Nhật ký quyết định

| Ngày | Quyết định | Lý do | Người ghi |
| --- | --- | --- | --- |
| 2026-12-14 | Đặt N = 20, K = {10, 20}, W = 7 ngày | Trung vị người dùng chỉ nghe ~0,43 lượt/ngày; cửa sổ 7 ngày đảm bảo đủ đáp án đánh giá | Chính (C) |
| 2026-12-14 | Tách đáp án và tập người dùng đánh giá thành nhóm bài mới (`new`) và bài quen (`fam`) | Hành vi nghe lặp chiếm ~53,55%; gộp chung sẽ che lấp khả năng khám phá bài mới | Chính (C) |
| 2026-12-14 | Chuẩn hóa bộ chỉ số: Recall@K (chia cho số đáp án), NDCG@K (nhị phân), HitRate@K, Novelty@K, Coverage@K | Đánh giá đồng thời độ chính xác, thứ hạng, độ mới lạ và độ phủ trên cùng tập người dùng | Chính (C) |
| 2026-12-14 | Giao thức tinh chỉnh & kiểm thử: tinh chỉnh tại T = 140 (train 1..140, val 141..162); khóa cấu hình trước test và replay test 1 lần trên T = 162..177 | Tránh rò rỉ dữ liệu tương lai và tránh học thuộc tập test | Chính (C) |
| 2026-12-14 | Khoảng tin cậy bootstrap 95% (n_boot = 1000, seed cố định) và so sánh cặp theo người dùng | Định lượng độ bất định và kiểm định chênh lệch có ý nghĩa giữa hai mô hình | Chính (C) |
| 2026-12-14 | Tham số baseline: Popularity đếm distinct users trong 30 ngày; Repeat dùng suy giảm mũ τ = 14 ngày; Random dùng SeedSequence([base_seed, T, u]) | Chống nhiễu nghe lặp cực đoan ở Popularity và đảm bảo Random bất biến khi chạy lô/lẻ | Chính (C) |
| 2026-12-14 | Xử lý ca đặc biệt: bỏ qua người dùng không có đáp án khỏi mẫu số; cold-start fallback về Popularity; loại bài thiếu vector hợp lệ | Tránh chia cho 0 và giữ pipeline chạy ổn định ở mọi ngày replay | Chính (C) |
| 2026-12-18 | Cài đặt 3 chế độ trọng số tin cậy (`compute_confidence`, chỉ lấy `day_index <= T`): `binary` (`c = 1 + α`), `freq` (`s = r_ui`), `freq_recency` (`s = Σ exp(-(T - day_index)/τ)`), với `c = 1 + α·log1p(s/ε)` cho hai chế độ sau | Kìm hãm nhiễu nghe lặp cực đoan qua nén logarit, loại bỏ rò rỉ dữ liệu tương lai và giữ đúng giao diện CSR cho ALS và pipeline | Thành viên B (B) |
| 2026-12-18 | Khởi tạo và vòng lặp ALS (`train_als`): khởi tạo `Y ~ N(0, 0.01²)` theo `seed`, `X = 0`; `n_iter = 15`, mặc định `tol = None` (không bật dừng sớm theo mức giảm tương đối của `J`, hỗ trợ tùy chọn `tol`); giải hệ con bằng Cholesky (`cho_factor`/`cho_solve`, dự phòng `np.linalg.solve`) | Khởi tạo nhỏ giúp ổn định bước cập nhật đầu; `X = 0` hợp lệ vì nửa vòng đầu giải `X` từ `Y`; Cholesky khai thác tính xác định dương để giải nhanh và chính xác | Thành viên B (B) |
| 2026-12-18 | Kiểu số thực và chia lô trong ALS: huấn luyện và tính `objective` bằng `float64` (lô tối đa `500.000` cặp quan sát); chấm điểm `score_users` bằng `float32`, tự chia lô giới hạn vùng điểm ở ~128 MB (tối đa `2048` người/lô) và xếp hạng bằng `argpartition` | Giữ độ chính xác số học cho ma trận Gram và hệ tuyến tính khi huấn luyện, đồng thời tránh tràn RAM khi nhân `X @ Y.T` trên ~50.000 bài hát | Thành viên B (B) |
| 2026-12-18 | Chạy ALS đơn luồng ở đợt 1 (chưa bật đa tiến trình 3.9) | Ưu tiên bản chạy đúng và qua đủ unit test làm mốc chuẩn trước khi đo thời gian một vòng trên mẫu dev ở đợt 2 | Thành viên B (B) |
| 2026-12-18 | Hỗ trợ khởi tạo nóng qua `Y0` (và `X0`) trong `train_als`; lưu mô hình bằng `save_als_model` qua `io.save_model` gồm `X`, `Y` và `meta_json` (siêu tham số, `seed`, `mode`, `T`) vào `.npz` | Phục vụ huấn luyện lại định kỳ trong `replay.py` và đồng bộ định dạng checkpoint với `06_run_replay.py` | Thành viên B (B) |
| 2026-12-18 | Thí nghiệm validation (`scripts/05_run_experiments.py`) chỉ đọc train + val, chặn `T + W > val_end`; mẫu dev ghi `split = dev_val` (cả ở 03) | Không thể vô tình tinh chỉnh trên test; số mẫu dev không lẫn với số mẫu chính trong results.csv | Chính (C) |
| 2026-12-18 | Đánh giá ALS trên validation: nhóm `new` chấm các bài đã xuất hiện đến T và loại bài đã nghe, người chưa có lịch sử dùng top Popularity; nhóm `fam` xếp bài đã nghe theo điểm ALS `x_u · y_i`; baseline Random cũng chỉ bốc trong các bài đã xuất hiện đến T | Khớp cách replay của D chọn ứng viên; tránh Novelty ảo do bài chưa ai nghe (độ phổ biến 0); cho phép so ALS với Pure Repeat trên nhóm bài quen (4.7) | Chính (C) |
| 2026-12-18 | Ablation chọn cấu hình tốt nhất mỗi chế độ theo NDCG@20 nhóm `new` trên validation (seed chính 42), chỉ trong lưới ablation (giữ f, λ như cấu hình gốc); so sánh cặp bằng bootstrap hiệu theo người, lưu `paired_<split>_T<T>.csv` | Ablation công bằng giữa ba chế độ trọng số; khác biệt chỉ coi là đáng tin khi khoảng tin cậy không chứa 0 | Chính (C) |
| 2026-12-19 | **[GIÁ TRỊ TẠM ĐỂ ĐO TỐC ĐỘ — KHÔNG PHẢI KẾT QUẢ THÍ NGHIỆM]** Chạy thử `train_als` trên `dev` tại `T = 140` với cấu hình tạm từ `config.yaml`: `mode = freq_recency`, `f = 64`, `lam = 0.1`, `alpha = 15.0`, `tau = 14.0`, `eps = 1.0`, `n_iter = 15`, `seed = 42`. Kết quả kiểm tra hợp lý đạt: `J` giảm đơn điệu từ `3,358,280.82` xuống `2,379,054.56`; `score_users` không trả bài đã nghe | Lấy mốc đo thời gian, RAM và xác nhận tính hợp lý trên dữ liệu thật trước khi chốt lưới tham số thật (4.2) ở đợt 3 trước ablation | Thành viên B (B) |
| 2026-12-19 | Bật đa tiến trình ALS (3.9) cho huấn luyện hàng loạt trên Windows: dùng `ProcessPoolExecutor` + `SharedMemory` cho ma trận yếu tố, chia lô hàng hoạt động, giới hạn `threadpool_limits(limits=1, user_api="blas")` trong mỗi worker, gọi trong `if __name__ == "__main__":` ở `scripts/04_train_als.py`. Trên `dev` (`19,015` user hoạt động, `27,565` bài hoạt động, `1,578,000` cặp, `f = 64`): đơn luồng `9.17 s/vòng` (peak RSS `1,292.7 MB`); `workers = 8` đạt `5.35 s/vòng` (`80.57s` cho 15 vòng, min `1.64s`, peak RSS tiến trình chính `1,306.2 MB`). Ngoại suy mẫu chính (`95,068` user, `34,846` bài, `7,837,547` cặp): đơn luồng ~`32–41 s/vòng` (~`8–10.5 phút`/15 vòng); `workers = 8` ~`18–24 s/vòng` (~`4.5–6 phút`/15 vòng), peak RSS tiến trình chính ước tính ~`2.2–3.0 GB` | Tránh nghẽn tranh chấp luồng BLAS trên Windows và rút ngắn ~1.7x thời gian huấn luyện một lần ALS; dùng làm căn cứ cho A và cả nhóm chốt kích thước mẫu chính và ngân sách chạy thí nghiệm | Thành viên B (B) |
| 2026-12-19 | **[CHỐT `4.1` — GIỮ MẪU `3%`]** Chạy kiểm chứng 3 vòng `train_als` trực tiếp trên `events_train.parquet` (`T = 140`, `mode = freq_recency`, `f = 64`, `lam = 0.1`, `alpha = 15.0`, `tau = 14.0`, `eps = 1.0`, `seed = 42`, `workers = 8`, `--no-save`): `matrix = (103,404 × 50,000)`, `active_users = 95,068`, `active_items = 34,846`, `observed_pairs = 7,837,547`. Kết quả: `load_time = 0.55s`, `confidence_time = 2.08s`, `train_total = 97.71s` (`avg = 32.37s`, `min = 13.59s`, `max = 55.59s`; hai vòng ngoài `max` trung bình `20.76 s/vòng`, quy đổi 15 vòng khoảng `~4.1–7.4 phút`, trung tâm `~5.8 phút` nếu `55.59s` là chi phí khởi tạo vòng 1), `process_rss = 1,232.9 MB`, `process_peak_rss = 2,020.1 MB`; tổng `WorkingSet64` cả cụm `python` (đo bằng PowerShell mỗi `500 ms`) đạt `peak = 2,850.5 MB` (~`2.8 GB`, ~`100 MB/worker` trung bình). `J` giảm đơn điệu `[17,418,385.79, 13,000,934.76, 12,560,697.56]`; `score_users` đạt trên `2,000` user (`2.13s`). **Quyết định:** giữ nguyên mẫu `3%` và bật `workers = 8` (điều chỉnh theo RAM/nhân từng máy) cho lưới thực nghiệm | Thời gian đọc dữ liệu và dựng `C` rất nhỏ (`2.63s`), đỉnh RAM toàn cụm worker chỉ `~2.8 GB` và tốc độ khớp sát ngoại suy; không cần thu nhỏ mẫu hay tạo lại `id_maps.json` | Thành viên B (chờ A xác nhận khóa cứng `id_maps.json`) |
| 2026-12-19 | **[CHỐT LƯỚI `4.2` TRƯỚC VALIDATION]** Khóa lưới tham số trong `config.yaml` và `experiments/configs/val_grid.yaml` (sinh sẵn tệp `<config_id>.yaml` trong `experiments/configs/`): `seed = 42` (`seeds = [42, 43, 44]`), `n_iter = 15`, `eps = 1.0`. Quét sơ bộ trên `freq`: `f ∈ {16, 32, 64}`, `lam ∈ {0.01, 0.1, 1.0}` (9 cấu hình). Lưới ablation (`f = 64, lam = 0.1` mặc định, cố định cho cả 3 chế độ): `binary` & `freq` thử `alpha ∈ {1.0, 10.0, 40.0}`, `freq_recency` thử `alpha ∈ {1.0, 10.0, 40.0} × tau ∈ {7.0, 14.0, 30.0}` (15 cấu hình ablation; 23 tệp duy nhất). Độ nhạy: `f ∈ {16, 32, 64, 128}`, `lam ∈ {0.01, 0.1, 1.0, 10.0}`, `alpha ∈ {1.0, 10.0, 40.0}`, `tau ∈ {7.0, 14.0, 30.0}`. Chỉ chạy trên `train` (1..140) và `val` (`T = 140`), không chỉnh theo `test` | Thống nhất `seed = 42` và ngân sách chạy vừa thời gian (~5.8 phút/lần trên mẫu chính với `workers = 8`); đặt `alpha ∈ {1, 10, 40}` để tránh `alpha = 100` dễ gây quá khớp; giữ `als.py` và `confidence.py` ổn định trong khi chạy | Thành viên B (B) |
| 2026-12-19 | Quét sơ bộ f ∈ {16, 32, 64} × λ ∈ {0,01, 0,1, 1} trên chế độ `freq` (9 lần, suite `prelim` của 05), chọn f và λ rồi đóng băng cho cả ba chế độ trước ablation; ablation dùng α ∈ {1, 10, 40} (τ ∈ {7, 14, 30} cho `freq_recency`), ε = 1, tổng 15 cấu hình; cả hai bước dùng seed 42 (cùng seed baseline và bootstrap) | Theo lưới B đã chốt (2026-12-19); chế độ trung tính để `freq_recency` không có lợi thế khi chọn f, λ; một seed cho gọn, seed ảnh hưởng được đo riêng ở thí nghiệm nhiều seed | Chính (C) |
| 2026-12-19 | Quy tắc chọn cấu hình: tốt nhất theo NDCG@20 nhóm `new`; nếu bootstrap cặp của hiệu NDCG theo người (tốt nhất trừ cấu hình khác) có khoảng tin cậy chứa 0 thì coi là hòa và chọn cấu hình đơn giản hơn (f nhỏ hơn, rồi λ lớn hơn, α nhỏ hơn, τ lớn hơn); mọi cấu hình, cấu hình hòa và cấu hình được chọn ghi vào `selection_<split>_T<T>.csv` | Tránh chọn cấu hình chỉ nhỉnh hơn do nhiễu; Recall@K và nhóm `fam` chỉ để báo cáo | Chính (C) |
| 2026-12-19 | Khóa tập người dùng đánh giá: lần chạy đầu lưu số người và mã băm của nhóm `new`, `fam` vào `cohort_<split>_T<T>.json`; lần sau khác thì dừng, và `compare` dừng nếu các dòng cùng nhóm có số người khác nhau. Validation T = 140 mẫu chính: new 30.678, fam 27.701 người | Mọi cấu hình phải được chấm trên đúng cùng người dùng mới so sánh được | Chính (C) |
| 2026-12-19 | Phân tích lỗi (4.10, `scripts/08_error_analysis.py`): tứ phân vị số lượt nghe đến T tính một lần trên cả tập đánh giá (xếp hạng phá hòa theo mã người dùng); nhóm bài theo số người nghe đến T trong danh mục: hit 10% đầu, trung bình 40% kế tiếp, ít người nghe 50% còn lại, bài chưa ai nghe là ngoài danh mục; 5 người mẫu chọn ngẫu nhiên có phân tầng theo tứ phân vị (seed 42), không chọn theo kết quả | Mọi mô hình so trên cùng nhóm người; ngưỡng cố định trước khi xem kết quả; người mẫu không bị chọn lọc để minh họa có lợi | Chính (C) |
| 2026-12-19 | Chạy lại quét sơ bộ trên mẫu chính với α = 10 cho khớp lưới B đã khóa (lần đầu dùng α = 15 theo `config.yaml` cũ; các dòng cũ giữ nguyên trong results.csv): vẫn chọn f = 64, λ = 1 (NDCG@20 nhóm new 0,0864; λ hầu như không ảnh hưởng, f lớn tốt hơn). Cập nhật `base` của `val_grid.yaml` thành f = 64, λ = 1; 15 cấu hình ablation đã chạy với đúng f, λ này nên không chạy lại | Lưới khóa yêu cầu chọn f, λ bằng quét sơ bộ rồi cố định cho cả ba chế độ; kết quả không đổi khi α gốc đổi | Chính (C) |
| 2026-12-20 | Cấu hình ứng viên cuối của ALS theo quy tắc chọn đã chốt trên ablation: `freq_recency`, α = 40, τ = 7, f = 64, λ = 1, ε = 1, 15 vòng (mục `final` trong `val_grid.yaml`); là tâm của độ nhạy, 3 seed (42, 43, 44) và đường học trên validation | Đợt final cần cấu hình ứng viên để chấm đường học, độ nhạy; B xác nhận khi khóa cấu hình trước test | Chính (C) |
| 2026-12-20 | [N] Đánh giá ALS cộng rerank (`src/rec/rerank.py`) trên validation T = 140 với cấu hình ứng viên: ghép bài mới (ALS) và bài quen (Nghe lặp, τ = 14) theo ρ ∈ {0; 0,3; 0,5; 0,7; 1} và ρ_u riêng từng người với độ co a ∈ {10; 100}; một danh sách 20 bài chấm trên đáp án gộp (nhóm `all`, 32.927 người) và riêng `new`, `fam`; ghi vào results.csv với model `als_rerank` | A chọn ρ từ bảng này; ρ = 0 và ρ = 1 là hai đầu (chỉ ALS bài mới, chỉ Nghe lặp) để đối chiếu | Chính (C) |
| 2026-12-20 | [T] Item-kNN trên validation (nhóm `new`): đã kiểm tra `embeddings.npy` khớp `id_maps.json` (50.000 × 128, chuẩn hóa L2, không hàng rỗng; tích vô hướng TB của cặp bài cùng người nghe 0,569 so với cặp ngẫu nhiên 0,063, xáo trộn hàng còn 0,049). Lưới 5 cấu hình, chốt trước khi chạy: trọng số hồ sơ `binary`, `freq`, `recency` với τ ∈ {7, 14, 30}; chọn theo NDCG@20 nhóm `new`, hòa thì chọn đơn giản hơn (binary < freq < recency, τ lớn trước); người chưa có lịch sử dùng Phổ biến như ALS. Ngân sách nhỏ hơn ALS (5 so với 24 lần) vì mô hình chỉ có các lựa chọn này; ghi rõ trong báo cáo | Baseline cá nhân hóa không cần huấn luyện, so cặp với ALS và Phổ biến ở nhóm bài mới | Chính (C) |
| 2026-12-20 | **[GIAI ĐOẠN 2 — KHÓA CẤU HÌNH ALS CUỐI TRƯỚC TEST]** Chọn `mode = freq_recency`, `f = 64`, `lam = 1.0`, `alpha = 40.0`, `tau = 7.0`, `eps = 1.0`, `n_iter = 15` (`als_freq_recency_f64_lam1_a40_tau7_eps1_it15`). **3 seed định trước:** `[42, 43, 44]` (báo cáo trung bình ± độ lệch chuẩn, không chọn seed tốt nhất). **Chiến lược cập nhật (4.8):** `fold_in` hằng ngày + huấn luyện lại hằng tuần với khởi tạo nóng (`retrain = true`, `retrain_interval = 7`, `retrain_iter = 5`), qua kết quả thử nghiệm validation `T = 140..155` trên 5.000 user (`NDCG@20` nhóm `new`: `fold_in_retrain = 0.03953` > `fold_in = 0.03864` > `no_update = 0.03431`). **NCF `[T]`:** đề xuất bỏ qua để ưu tiên kiểm thử và hoàn thiện báo cáo đúng hạn, ghi nhận là hướng mở rộng ở mục 7. **Mã commit khóa:** `src/models/als.py` (`2b53c8da86dc75f7c208733de97ddecb6a6f7f1a`), `src/models/confidence.py` (`3dec77ca146d6f3c10266bc2c5d3640ce33e7460`) | Ablation (`NDCG@20` `new = 0.1027`, vượt `freq = 0.0879`, `binary = 0.0878`, `recent_popularity = 0.0564`), độ nhạy (`f = 64` tối ưu trước khi `f = 128` giảm nhẹ; `alpha = 40, tau = 7` tốt nhất), đường học (J hội tụ ổn định quanh 15 vòng) và đa seed (`0.10259 ± 0.00009`) đều thống nhất trên validation | Thành viên B (B) |
| 2026-12-20 | **[GIAI ĐOẠN 2 — XÁC NHẬN KHÓA DỮ LIỆU & EMBEDDING]** Xác nhận khóa cứng `id_maps.json` (`103,404` user, `50,000` bài), `embeddings.npy` (`(50000, 128)`, `float32`, chuẩn hóa L2, kiểm tra chéo khớp tuyệt đối `max_abs_diff = 0.0` với `track_embeddings` gốc theo thứ tự `idx_to_track_id` để C chạy Item-kNN) và toàn vẹn 3 tập chia thời gian (`events_train`/`val`/`test`, `test_split.py` đạt). Không tái tạo mẫu hay đổi `id_maps.json` trong đợt final | Đảm bảo mọi mô hình và baseline dùng chung một hệ chỉ mục và ranh giới thời gian cố định | Tuấn (A) |
| 2026-12-20 | **[GIAI ĐOẠN 2 — KHÓA CẤU HÌNH RERANK (4.7) TRƯỚC TEST]** Dựa hoàn toàn trên kết quả validation `T = 140` với cấu hình ALS đã khóa của B (`als_freq_recency_f64_lam1_a40_tau7_eps1_it15`, `experiments/results/results.csv`, không chỉnh theo test): (1) Khóa `rho = 0.5` làm mặc định cân bằng cho replay test chính thức trong `config.yaml` (`all` `NDCG@20 = 0.2262 [0.2237, 0.2287]`, `Recall@20 = 0.1760`, cân bằng giữa `fam` `NDCG@20 = 0.3037` và `new` `Recall@20 = 0.0860`); (2) Chốt hệ số co `a = 100` cho biến thể cá nhân hóa `rho_u` (`all` `NDCG@20 = 0.2326 [0.2300, 0.2352]`, `Recall@20 = 0.1819`, vượt cả `a = 10` lẫn `rho = 0.5` cố định trên cả 3 nhóm `all`, `fam`, `new`); (3) Các biến thể rerank đưa vào đối chiếu/test: `rho cố định ∈ {0.3, 0.5, 0.7}` và `rho_u (a = 100)`, được hỗ trợ đầy đủ trong `src/pipeline/replay.py` | Ghép theo tỷ lệ không trộn hai thang điểm khác nhau (`ALS` và `s_ui`); `a = 100` đạt hiệu năng tốt hơn mà vẫn giữ khả năng khám phá bài mới | Tuấn (A) |
| 2026-12-20 | **[NHẬT KÝ CHẤM TEST — lần 1]** Khoảng 15:00 ngày 2026-12-20, B chạy replay test T = 162..177 (huấn luyện lại tại T = 162, seed 42, 43, 44, `retrain = true`) với cấu hình ALS đã khóa và rerank ρ = 0,5 (giá trị có sẵn trong `config.yaml` từ trước), mô hình: Phổ biến và ALS; kết quả trong `metrics_by_day.csv` và `report/section6_als_draft.md`. Lần chạy này diễn ra trước khi giao thức test dưới đây được ghi | C giữ cửa test, ghi đúng số lần đã chấm; báo cáo nêu rõ thứ tự này ở phần hạn chế | Chính (C) |
| 2026-12-20 | **[GIAO THỨC TEST, ghi sau lần chấm 1]** Không đổi gì của các mô hình đã chấm: ALS cấu hình khóa (3 seed, trung bình ± độ lệch chuẩn) và rerank **giữ ρ = 0,5** như lần chấm 1. Trên validation T = 140, ρ_u với a = 100 cao hơn một chút ở nhóm `all` (0,2326 so với 0,2262) nhưng không thay vào test vì số test đã có; chỉ nêu trong báo cáo. Bổ sung khi chấm: Ngẫu nhiên (seed 42), Nghe lặp (τ = 14), Item-kNN (`knn_recency_tau7`, chọn trên validation trước khi có số test); không có tham số nào chỉnh theo test, ghi chú trong báo cáo là thêm sau lần chấm 1. Chỉ số: Recall@K, NDCG@K với K = 10, 20 cho `new`, `fam` (rerank thêm `all`); bổ sung HitRate, Novelty, Coverage. Cùng tập người dùng cho mọi mô hình (khóa bằng cohort), ghi số người từng nhóm. Bootstrap 1000 lần, seed 42; so cặp theo người dùng: ALS với Phổ biến, Item-kNN, Ngẫu nhiên (`new`), ALS với Nghe lặp (`fam`), rerank với ALS và Nghe lặp (`all`). "Một lần" = một lần chạy giao thức gồm cả 3 seed. Chạy lại chỉ khi lỗi kỹ thuật và ghi thêm dòng ở đây. Số lần đã chấm test: 1 | Mục 2.6, 4.6, 4.11 của kế hoạch; không chọn mô hình, ρ, K, chỉ số hay người dùng theo số test | Chính (C) |

## D · Khóa giao thức replay trước khi mở test

**Nhóm đã xác nhận cấu hình bên dưới.** Chỉ chạy khi dòng khóa bên dưới đã được tạo từ commit mã nguồn sau khi gộp C và D. Commit tiếp theo chỉ ghi quyết định vào nhật ký.

- Mô hình bắt buộc gồm `random`, `recent_popularity`, `pure_repeat`, `als`, `als_rerank`. Có thêm `item_knn` dùng `knn_recency_tau7`. Không dùng NCF trong lượt này.
- ALS dùng `freq_recency`, f = 64, λ = 1, α = 40, τ = 7, ε = 1, 15 vòng, batch_size tối đa 2048. Khởi tạo riêng từ ngày 1–162 cho seed 42, 43, 44. Báo cáo trung bình và độ lệch chuẩn mẫu qua đủ ba seed.
- `fold_in_retrain` cập nhật người hoạt động sau ngày khởi tạo. Khởi tạo nóng từ Y mỗi 7 ngày, 5 vòng tại T = 169 và 176. Tính lại YᵀY mỗi khi Y thay đổi.
- N = 20, K = [10, 20], W = 7, T = 162..177. Popularity đếm người nghe khác nhau trong 30 ngày. repeat_tau = 14 theo baseline của C. ρ cố định = 0.5. Tham số thực thi ở dòng khóa.
- Random và ALS chấm riêng new/fam, Popularity và Item-kNN chỉ new, Repeat chỉ fam. Rerank chấm cùng một danh sách trên hai nhóm, không bỏ các vị trí của nhóm kia. C nhận thêm danh sách gốc để chấm all nếu đã thống nhất. Không chọn lại theo test. Chỉ chạy lại khi lỗi kỹ thuật có biên bản.
- Commit toàn repo và cấu hình đã xác nhận
<!-- D-REPLAY-LOCK -->
```json
{
  "code_commit": "1d0abf29155396b504f11b72bb11680b2a417242",
  "models": [
    "random",
    "recent_popularity",
    "pure_repeat",
    "als",
    "als_rerank",
    "item_knn"
  ],
  "seeds": [
    42,
    43,
    44
  ],
  "model": {
    "mode": "freq_recency",
    "f": 64,
    "lam": 1.0,
    "alpha": 40.0,
    "tau": 7.0,
    "eps": 1.0,
    "n_iter": 15,
    "batch_size": 2048,
    "retrain_interval": 7,
    "retrain_iter": 5
  },
  "strategy": "fold_in_retrain",
  "T": [
    162,
    177
  ],
  "W": 7,
  "N": 20,
  "K": [
    10,
    20
  ],
  "popularity_days": 30,
  "repeat_tau": 14.0,
  "rho": 0.5,
  "a": null,
  "knn_tau": 7.0
}
```

> **Ghi chú tích hợp PR #21.** Khóa trên ghi lại phiên bản D trước khi gộp thay đổi của A. SHA trong khóa chỉ áp dụng cho phiên bản đó. Giữ ρ = 0,5 cho kết quả đã chấm và chỉ đối chiếu các biến thể trên validation.

> **Cập nhật mốc mã nguồn sau PR #23.** Khóa lại tại `1d0abf2` để bao gồm thay đổi của C và D trong mã replay và chấm điểm. Giữ nguyên toàn bộ tham số, mô hình và ba seed đã chốt trước test.
