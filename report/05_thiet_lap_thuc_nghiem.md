# 5. Thiết lập thực nghiệm

Mục này mô tả cách chia dữ liệu, cách dựng đáp án, các chỉ số, các mô hình so sánh và quy trình chạy thí nghiệm. Mọi số trong mục 6 đều sinh ra từ `experiments/results/results.csv` bằng `scripts/07_make_report_assets.py`. Các lựa chọn dưới đây được ghi kèm lý do trong `docs/decision_log.md`.

## 5.1 Chia dữ liệu theo thời gian

Dữ liệu là mẫu 3% người dùng (103.404 người, 50.000 bài) trải trên 184 ngày. Chia theo thời gian, không chia ngẫu nhiên, để mô phỏng đúng cách hệ thống được dùng: chỉ biết quá khứ, gợi ý cho tương lai.

| Tập | Ngày (`day_index`) | Dùng để |
|---|---|---|
| Train | 1 đến 140 | Huấn luyện khi tinh chỉnh |
| Validation | 141 đến 162 | Tinh chỉnh tham số và chọn cấu hình |
| Test | 163 đến 184 | Báo cáo kết quả cuối, **chạy một lần** |

Hai giao thức:

- **Tinh chỉnh:** huấn luyện trên ngày 1 đến 140, đánh giá tại T = 140 bằng dữ liệu validation. Script `05_run_experiments.py` chỉ đọc train và validation và từ chối chạy nếu T + W vượt quá ngày 162, nên không thể vô tình tinh chỉnh trên test.
- **Kết quả cuối:** sau khi khóa cấu hình, huấn luyện lại trên ngày 1 đến 162 và chạy replay test với T từ 162 đến 177 (T + 7 ≤ 184). Chỉ chạy một lần, vì chỉnh tham số theo kết quả test sẽ làm số báo cáo lạc quan giả.

Mọi thống kê dùng để dựng mô hình (độ phổ biến, ma trận tin cậy, danh mục bài) chỉ lấy các lượt nghe có `day_index ≤ T`. Điều này được kiểm tra bằng các test rò rỉ: thêm vài lượt nghe giả có ngày lớn hơn T rồi tạo gợi ý lại, kết quả phải y hệt (`tests/test_leakage.py`, `tests/test_experiments.py`).

## 5.2 Đáp án đúng và hai nhóm đánh giá

Tại thời điểm T, mô hình tạo danh sách N = 20 bài cho mỗi người. **Đáp án** là tập các bài người đó nghe trong 7 ngày tiếp theo (W = 7, tức ngày T + 1 đến T + 7). Dùng cửa sổ 7 ngày vì trung vị người dùng chỉ nghe khoảng 0,43 lượt mỗi ngày; xét một ngày thì hầu hết người dùng không có đáp án để chấm.

Đáp án được tách làm hai nhóm theo lịch sử đến hết ngày T:

- **Bài quen (`fam`):** bài người dùng đã nghe đến hết ngày T.
- **Bài mới (`new`):** mọi bài còn lại.

Phải tách vì nghe lặp chiếm khoảng 53,5% lượt nghe: nếu gộp, mô hình chỉ cần gợi ý lại bài cũ là đã điểm cao, che mất khả năng khám phá bài mới. Mỗi nhóm có danh sách gợi ý và số liệu riêng.

Người dùng không có đáp án trong một nhóm bị bỏ khỏi mẫu số của nhóm đó (tránh chia cho 0). Mọi mô hình được chấm trên **cùng một tập người dùng**, nên so sánh là công bằng. Tại T = 140 trên validation, nhóm bài mới có 30.678 người và nhóm bài quen có 27.701 người (tổng 32.927 người có ít nhất một đáp án).

## 5.3 Chỉ số

Với danh sách top-K của một người và tập đáp án R, K ∈ {10, 20}:

- **Recall@K** = (số đáp án nằm trong top-K) / |R|. Chia cho số đáp án, không chia cho K.
- **NDCG@K** nhị phân: bài trúng ở vị trí i được thưởng 1 / log₂(i + 1), rồi chia cho giá trị tốt nhất có thể với |R| đáp án. Chỉ số này thưởng nhiều hơn khi bài trúng nằm cao.
- **HitRate@K** = 1 nếu top-K có ít nhất một đáp án, ngược lại 0.
- **Novelty@K** = trung bình −log₂(p_i) trên các bài được gợi ý, với p_i là tỷ lệ người dùng có lịch sử đến T đã nghe bài i. Càng cao thì càng gợi ý bài ít người nghe.
- **Coverage@K** = số bài khác nhau được gợi ý trên toàn bộ người dùng, chia cho tổng số bài trong danh mục.

Recall, NDCG và HitRate tính theo từng người rồi lấy trung bình; Novelty và Coverage tính trên toàn bộ danh sách gợi ý. Kiểm tra bằng ví dụ tính tay: top-5 là [a, b, c, d, e], đáp án {b, e, z} cho Recall@5 = 2/3 ≈ 0,667 và NDCG@5 ≈ 0,478 (`tests/test_metrics.py`).

**Chỉ số chính để chọn cấu hình** là NDCG@20 của nhóm bài mới. Nhóm bài quen thường điểm cao hơn nhiều chỉ nhờ nghe lặp nên không dùng để phân biệt các cấu hình ALS.

## 5.4 Khoảng tin cậy và so sánh cặp

Mọi chỉ số theo người đều đi kèm khoảng tin cậy 95% bằng **bootstrap theo người dùng**: lấy mẫu có hoàn lại các người dùng, tính lại trung bình, lặp 1000 lần, lấy phân vị 2,5% và 97,5%. Seed bootstrap cố định nên chạy lại cho cùng kết quả.

Để so hai mô hình A và B, tính **hiệu theo từng người** (A − B) trên cùng tập người dùng rồi bootstrap hiệu đó (so sánh cặp). Cách này loại bỏ phần dao động chung giữa các người dùng, nên khoảng hẹp hơn so với việc so hai khoảng riêng. Nếu khoảng tin cậy của hiệu không chứa 0 thì coi là khác biệt đáng tin ("khác biệt rõ" trong các bảng).

## 5.5 Các mô hình so sánh

Baseline (cài đặt trong `src/models/baselines.py`, chỉ dùng dữ liệu đến T):

| Baseline | Cách làm | Nhóm phù hợp | Vai trò |
|---|---|---|---|
| Ngẫu nhiên | Bốc ngẫu nhiên trong danh mục các bài đã xuất hiện đến T, bỏ bài đã nghe (nhóm mới) | Cả hai | Kiểm tra tính đúng: điểm phải gần 0 ở nhóm bài mới |
| Phổ biến 30 ngày | Xếp bài theo số người *khác nhau* nghe trong 30 ngày gần nhất; bỏ bài đã nghe | Bài mới | Mốc so sánh chính cho khám phá |
| Nghe lặp | Xếp bài đã nghe theo trọng số suy giảm mũ, τ = 14 ngày | Bài quen | Mốc so sánh chính cho bài quen |

Phổ biến đếm số người khác nhau (không đếm lượt nghe) để một vài người nghe lặp cực đoan không làm một bài trông phổ biến giả. Người dùng chưa có lịch sử được gợi ý bằng danh sách Phổ biến.

**ALS ngầm định** (Hu và cộng sự, 2008), tự cài đặt trong `src/models/als.py`, với ba chế độ trọng số tin cậy c_ui = 1 + α · log(1 + s_ui / ε) (riêng `binary` dùng c_ui = 1 + α):

| Chế độ | s_ui |
|---|---|
| `binary` | Có nghe hay không (không dùng s) |
| `freq` | Số lần người u nghe bài i đến ngày T |
| `freq_recency` | Σ exp(−(T − ngày nghe) / τ) trên các lần nghe |

Cách chấm điểm ALS:

- **Nhóm bài mới:** chỉ xếp các bài đã xuất hiện đến T, loại bài người dùng đã nghe; điểm là x_u · y_i. Người chưa có lịch sử dùng danh sách Phổ biến.
- **Nhóm bài quen:** xếp các bài người dùng đã nghe theo điểm x_u · y_i.

Baseline Ngẫu nhiên cũng chỉ bốc trong các bài đã xuất hiện đến T, để Novelty không bị thổi phồng bởi những bài chưa ai nghe.

**Item-kNN** (baseline cá nhân hóa không cần huấn luyện, `recommend_item_knn`): dùng vector bài trong `embeddings.npy` (50.000 × 128, chuẩn hóa L2; đã kiểm tra khớp `id_maps.json`). Hồ sơ người dùng là tổng có trọng số vector các bài đã nghe đến T (trọng số `binary`, `freq` hoặc suy giảm theo thời gian như `freq_recency`); gợi ý các bài chưa nghe có cosine cao nhất. Chỉ chấm ở nhóm bài mới.

**Ghép danh sách (rerank, `src/rec/rerank.py`):** một danh sách N = 20 bài gồm bài quen lấy từ Nghe lặp và bài mới lấy từ ALS. Tỷ lệ bài quen là ρ cố định, hoặc ρ_u riêng từng người: tỷ lệ nghe lặp của người đó đến T, co về tỷ lệ chung với độ co a. Chấm trên đáp án gộp của cả hai nhóm (nhóm `all`) và riêng từng nhóm.

## 5.6 Tham số, ablation và độ nhạy

Các thí nghiệm trên validation (T = 140), lưới do B chốt trước khi chạy, nằm trong `experiments/configs/val_grid.yaml` và ghi ở `docs/decision_log.md`. Cố định ε = 1, 15 vòng lặp.

| Thí nghiệm | Nội dung | Số cấu hình |
|---|---|---|
| Quét sơ bộ | f ∈ {16, 32, 64} × λ ∈ {0,01; 0,1; 1} ở chế độ trung tính `freq` (α = 10). Chọn f = 64, λ = 1 rồi cố định cho ablation để không chế độ nào được lợi thế tinh chỉnh | 9 |
| Ablation trọng số | `binary`, `freq`: α ∈ {1, 10, 40}; `freq_recency`: α ∈ {1, 10, 40} × τ ∈ {7, 14, 30}. Chọn cấu hình tốt nhất mỗi chế độ | 15 |
| Độ nhạy | Đổi **một** tham số quanh cấu hình cuối: f ∈ {16, 32, 64, 128}, λ ∈ {0,01; 0,1; 1; 10}, α ∈ {1, 10, 40}, τ ∈ {7, 14, 30} | 11 (gồm cấu hình cuối) |
| Đường học | J và NDCG@20 theo số vòng lặp (tối đa 25) cho f ∈ {16, 128} × λ ∈ {0,01; 10} | 4 |
| Nhiều seed | Cấu hình cuối chạy seed 42, 43, 44; báo cáo trung bình và độ lệch chuẩn | 3 lần |
| Item-kNN | Trọng số hồ sơ `binary`, `freq`, suy giảm theo thời gian với τ ∈ {7, 14, 30} | 5 |
| Rerank | ρ ∈ {0; 0,3; 0,5; 0,7; 1} và ρ_u với a ∈ {10; 100} | 7 |

**Quy tắc chọn:** cấu hình có NDCG@20 nhóm bài mới cao nhất; nếu khoảng tin cậy của hiệu theo cặp với cấu hình tốt nhất chứa 0 thì coi là hòa và chọn cấu hình đơn giản hơn (f nhỏ hơn, rồi λ lớn hơn, α nhỏ hơn, τ lớn hơn). Cấu hình cuối đã khóa: `freq_recency`, f = 64, λ = 1, α = 40, τ = 7, ε = 1, 15 vòng.

Ablation và độ nhạy dùng một seed (42) cho gọn; seed chỉ ảnh hưởng đến khởi tạo Y của ALS, nên chênh lệch giữa các seed được đo riêng ở thí nghiệm nhiều seed.

## 5.7 Quy trình chạy và tái lập

```
python scripts/03_run_baselines.py            # baseline (đã dùng cho bảng baseline)
python scripts/05_run_experiments.py --suite baselines prelim ablation sensitivity seeds curves rerank knn compare --workers 8
python scripts/08_error_analysis.py --als --workers 8   # phân tích lỗi với cấu hình cuối
python scripts/07_make_report_assets.py       # bảng và hình trong outputs/tables, outputs/figures
```

- Mỗi lần chạy được lưu một dòng mỗi (mô hình, cấu hình, seed, T, K, nhóm, chỉ số) trong `results.csv`; chạy lại thì bỏ qua các lần đã có kết quả.
- Seed cố định (42) cho cả baseline, ALS và bootstrap.
- Chỉ số theo từng người được lưu để so sánh cặp mà không phải chạy lại mô hình.

## 5.8 Hạn chế của thiết lập

- Đánh giá offline chỉ đo việc đoán lại các bài người dùng *thực sự* nghe; một bài hay nhưng người dùng chưa gặp vẫn tính là sai. Vì vậy điểm của nhóm bài mới thấp tuyệt đối, và điều đó không có nghĩa mô hình tệ.
- Mẫu 3% người dùng và chỉ 184 ngày; các số liệu chỉ có ý nghĩa trong mẫu này.
- Tinh chỉnh tại một thời điểm T = 140; kết quả cuối được kiểm tra trên các T khác nhau của replay test, nên độ ổn định theo thời gian được đo ở đó.
- Cấu hình chọn nằm ở mép lưới (α = 40 lớn nhất, τ = 7 nhỏ nhất); lưới khóa trước khi chạy nên không mở rộng sau khi thấy kết quả.
- Ngân sách tinh chỉnh không đều: ALS 24 cấu hình, Item-kNN 5 cấu hình.
- Thứ tự với test: lần chấm test đầu tiên (Phổ biến và ALS, rerank ρ = 0,5) diễn ra trước khi giao thức test được ghi vào nhật ký. Không có tham số nào đổi sau lần chấm đó; Ngẫu nhiên, Nghe lặp và Item-kNN được thêm vào test sau, với cấu hình đã chọn trên validation.
