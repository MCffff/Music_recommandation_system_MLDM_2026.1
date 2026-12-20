# 6. Kết quả

*Bản nháp. Các phần đánh dấu [chờ] sẽ điền khi chấm test xong. Mọi số lấy từ `experiments/results/` và `outputs/tables/` (sinh bởi `scripts/05`, `07`, `08`), validation T = 140, mẫu chính.*

Nhắc lại tập đánh giá: 30.678 người ở nhóm bài mới và 27.701 người ở nhóm bài quen (đã khóa trong `cohort_val_T140.json`); mọi mô hình được chấm trên đúng các người dùng này. Khoảng trong ngoặc vuông là khoảng tin cậy 95% bằng bootstrap theo người dùng (1000 lần).

## 6.1 Baseline

Bảng 6.1. Baseline trên validation, K = 20.

| Nhóm | Mô hình | Số người | Recall@20 | NDCG@20 | HitRate@20 | Novelty@20 | Coverage@20 |
|---|---|---|---|---|---|---|---|
| Bài mới | Ngẫu nhiên | 30678 | 0.0005 [0.0004, 0.0006] | 0.0004 [0.0003, 0.0004] | 0.0057 [0.0049, 0.0066] | 11.96 | 0.6969 |
| Bài mới | Phổ biến 30 ngày | 30678 | 0.0656 [0.0640, 0.0672] | 0.0564 [0.0550, 0.0577] | 0.3009 [0.2959, 0.3056] | 3.07 | 0.0024 |
| Bài quen | Ngẫu nhiên | 27701 | 0.2648 [0.2612, 0.2684] | 0.1839 [0.1816, 0.1862] | 0.7650 [0.7603, 0.7699] | 6.00 | 0.4355 |
| Bài quen | Nghe lặp | 27701 | 0.4575 [0.4534, 0.4617] | 0.3919 [0.3883, 0.3954] | 0.8534 [0.8495, 0.8578] | 5.71 | 0.4040 |

Hình 6.1: `outputs/figures/baselines_val_T140.png` (NDCG@20 kèm khoảng tin cậy, mỗi nhóm một khung).

Nhận xét:

- **Ngẫu nhiên gần bằng 0 ở nhóm bài mới** (NDCG@20 = 0,0004), đúng kỳ vọng khi bốc 20 bài trong vài chục nghìn bài ứng viên. Đây là kiểm tra tính đúng: nếu số này cao bất thường thì tập ứng viên bị thu hẹp nhầm hoặc có rò rỉ.
- **Phổ biến hơn Ngẫu nhiên rõ rệt ở nhóm bài mới:** hiệu NDCG@20 theo cặp là 0,0560 [0,0547, 0,0573]. Khoảng 30% người dùng có ít nhất một bài mới trúng trong top 20. Đổi lại, Phổ biến gợi ý cùng một danh sách cho mọi người nên độ phủ chỉ 0,24% danh mục và độ mới lạ thấp nhất (3,07).
- **Nhóm bài quen dễ hơn nhiều:** ngay cả Ngẫu nhiên (bốc trong các bài người dùng đã nghe) đã đạt NDCG@20 = 0,18. Nghe lặp (xếp bài đã nghe theo độ gần đây) cao hơn Ngẫu nhiên 0,2080 [0,2047, 0,2113]. Đây là lý do phải tách hai nhóm: nếu gộp, điểm của bài quen sẽ che khả năng khám phá bài mới.
- Ở K = 10 kết quả cùng chiều: Phổ biến hơn Ngẫu nhiên 0,0496 [0,0482, 0,0508] NDCG@10 ở nhóm bài mới; Nghe lặp hơn Ngẫu nhiên 0,2146 [0,2109, 0,2184] ở nhóm bài quen.

## 6.2 Ablation trọng số tin cậy

Bảng 6.2. Cấu hình tốt nhất của mỗi chế độ trọng số (f = 64, λ = 1, 15 vòng, chọn theo NDCG@20 nhóm bài mới), K = 20.

| Nhóm | Mô hình | Recall@20 | NDCG@20 | HitRate@20 | Novelty@20 | Coverage@20 |
|---|---|---|---|---|---|---|
| Bài mới | Phổ biến 30 ngày | 0.0656 [0.0640, 0.0672] | 0.0564 [0.0550, 0.0577] | 0.3009 | 3.07 | 0.0024 |
| Bài mới | ALS `binary` (α = 1) | 0.1142 [0.1119, 0.1164] | 0.0878 [0.0861, 0.0894] | 0.4467 | 4.42 | 0.0561 |
| Bài mới | ALS `freq` (α = 1) | 0.1143 [0.1119, 0.1164] | 0.0879 [0.0861, 0.0895] | 0.4468 | 4.43 | 0.0569 |
| Bài mới | ALS `freq_recency` (α = 40, τ = 7) | 0.1316 [0.1291, 0.1340] | 0.1027 [0.1007, 0.1045] | 0.4761 | 4.61 | 0.0832 |
| Bài quen | Nghe lặp | 0.4575 [0.4534, 0.4617] | 0.3919 [0.3883, 0.3954] | 0.8534 | 5.71 | 0.4040 |
| Bài quen | ALS `binary` | 0.3597 [0.3558, 0.3635] | 0.2798 [0.2769, 0.2829] | 0.8079 | 4.26 | 0.1646 |
| Bài quen | ALS `freq` | 0.3636 [0.3597, 0.3674] | 0.2834 [0.2804, 0.2864] | 0.8104 | 4.28 | 0.1656 |
| Bài quen | ALS `freq_recency` | 0.4076 [0.4037, 0.4115] | 0.3185 [0.3154, 0.3215] | 0.8437 | 4.49 | 0.1752 |

Hình 6.2: `outputs/figures/ablation_val_T140.png`. Bảng đủ: `outputs/tables/ablation_val_T140.md`, so cặp: `paired_val_T140.md`.

Bảng 6.3. So sánh cặp theo người dùng, hiệu NDCG@20 [khoảng tin cậy 95%].

| Nhóm | So sánh | Hiệu NDCG@20 |
|---|---|---|
| Bài mới | `freq_recency` − `freq` | +0,0147 [0,0136, 0,0160] |
| Bài mới | `freq_recency` − `binary` | +0,0149 [0,0137, 0,0162] |
| Bài mới | `freq` − `binary` | +0,0001 [−0,0002, 0,0005] |
| Bài mới | `freq_recency` − Phổ biến | +0,0463 [0,0442, 0,0483] |
| Bài quen | `freq_recency` − `freq` | +0,0351 [0,0332, 0,0370] |
| Bài quen | `freq_recency` − Nghe lặp | −0,0734 [−0,0764, −0,0704] |

- **Độ gần đây là thứ tạo khác biệt, tần suất thô thì không.** `freq` và `binary` hòa (khoảng tin cậy chứa 0): đếm số lần nghe mà không xét thời điểm không thêm thông tin. Thêm suy giảm theo thời gian (`freq_recency`) tăng NDCG@20 thêm 0,015 ở nhóm bài mới và 0,035 ở nhóm bài quen, cả hai có ý nghĩa thống kê. Một bài nghe nhiều từ vài tháng trước không còn phản ánh gu hiện tại.
- **ALS hơn Phổ biến 82% ở nhóm bài mới** (0,1027 so với 0,0564), đồng thời phủ rộng hơn 35 lần (8,3% so với 0,24% danh mục) và mới lạ hơn (4,61 so với 3,07).
- **Ở nhóm bài quen, ALS vẫn thua Nghe lặp** (−0,073). ALS chấm điểm qua không gian tiềm ẩn chung nên không bám sát việc nghe lại một bài cụ thể bằng một quy tắc đơn giản theo độ gần đây. Đây là lý do có bước rerank (mục 6.8): bài quen lấy từ Nghe lặp, bài mới lấy từ ALS.
- **Hạn chế:** cấu hình chọn nằm ở mép lưới (α = 40 lớn nhất, τ = 7 nhỏ nhất). Có thể α lớn hơn hoặc τ nhỏ hơn còn tốt hơn; lưới đã khóa trước khi chạy nên không mở rộng sau khi thấy kết quả.

## 6.3 Độ nhạy

Hình 6.3: `outputs/figures/sensitivity_val_T140.png`. Đổi từng tham số quanh cấu hình đã chọn, giữ nguyên các tham số khác (bảng `sensitivity_val_T140.md`).

| Tham số | Giá trị: NDCG@20 bài mới |
|---|---|
| f | 16: 0,0943 · 32: 0,0996 · **64: 0,1027** · 128: 0,1012 |
| λ | 0,01: 0,1027 · 0,1: 0,1027 · **1: 0,1027** · 10: 0,1029 |
| α | 1: 0,0903 · 10: 0,1006 · **40: 0,1027** |
| τ (ngày) | **7: 0,1027** · 14: 0,1004 · 30: 0,0938 |

- **α và τ quan trọng nhất:** từ α = 1 lên 40 tăng 0,012; τ từ 30 xuống 7 ngày tăng 0,009. Gu nghe trong khoảng một tuần gần nhất dự đoán tốt nhất bài sẽ nghe trong 7 ngày tới.
- **f:** tăng đến 64 thì tốt lên; f = 128 thấp hơn một chút (0,1012) nhưng khoảng tin cậy chồng với f = 64, nên chỉ nói là không lợi thêm.
- **λ gần như không ảnh hưởng** trong dải 0,01–10. Với ma trận lớn và trọng số tin cậy cao, số hạng điều chuẩn nhỏ so với phần sai số.
- Nhóm bài quen theo cùng chiều với α, τ, λ; riêng f = 32 cao ngang f = 64 ở nhóm này.

## 6.4 Đường học

Hình 6.4: `outputs/figures/learning_curves_val_T140.png`, bốn cấu hình góc f ∈ {16, 128} × λ ∈ {0,01; 10}, 25 vòng.

- Hàm mục tiêu J giảm đơn điệu ở cả bốn cấu hình, phần lớn trong 5 vòng đầu và gần như phẳng sau vòng 12–15. f = 16 dừng ở J cao hơn hẳn (1,71–1,73 × 10⁷ so với 1,13–1,18 × 10⁷ của f = 128): kém khớp vì không gian tiềm ẩn quá hẹp.
- NDCG@20 nhóm bài mới đạt đỉnh rất sớm (vòng 3) rồi giảm nhẹ khoảng 0,001 đến vòng 25 (f = 128: 0,1026 xuống 0,1012). Đây là dấu hiệu quá khớp nhẹ: J vẫn giảm nhưng chất lượng gợi ý không tăng thêm. Chọn 15 vòng là an toàn: J đã hội tụ và NDCG chỉ kém đỉnh khoảng 0,001.
- Nhóm bài quen giảm từ vòng 1 đến khoảng vòng 10 rồi ổn định; λ = 10 giữ điểm bài quen cao hơn λ = 0,01 một chút ở f = 128.

## 6.5 Nhiều seed

Cấu hình cuối chạy với seed 42, 43, 44 (bảng `seeds_val_T140.md`):

| Nhóm | Recall@20 | NDCG@20 | HitRate@20 |
|---|---|---|---|
| Bài mới | 0,1315 ± 0,0002 | 0,1026 ± 0,0001 | 0,4759 ± 0,0011 |
| Bài quen | 0,4081 ± 0,0005 | 0,3185 ± 0,0002 | 0,8441 ± 0,0009 |

Độ lệch chuẩn giữa các seed (0,0001) nhỏ hơn hàng chục lần độ rộng khoảng tin cậy bootstrap (0,004), nên chênh lệch giữa các mô hình ở trên không phải do may rủi của khởi tạo.

## 6.6 Chiến lược cập nhật

(Theo kết quả của B, validation T = 140..155, 5.000 người dùng; `update_strategies_summary_val.csv`.) NDCG@20 nhóm bài mới: không cập nhật 0,0343; fold-in hằng ngày 0,0386 (+12,6%); fold-in cộng huấn luyện lại hằng tuần với khởi tạo nóng 0,0395 (+2,3% nữa, nhưng thời gian gấp đôi). Cấu hình replay chọn phương án thứ ba. Số này là trung bình theo ngày của replay nên không so trực tiếp với các bảng ở trên (chấm một lần tại T = 140).

## 6.7 Item-kNN

Item-kNN dùng vector bài của `embeddings.npy`: hồ sơ người dùng là tổng có trọng số vector các bài đã nghe, gợi ý các bài chưa nghe gần nhất theo cosine. Năm cấu hình chọn trước khi chạy; chọn theo NDCG@20 nhóm bài mới.

| Cấu hình | NDCG@20 bài mới |
|---|---|
| `binary` | 0,0405 |
| `freq` | 0,0423 |
| `recency`, τ = 30 | 0,0459 |
| `recency`, τ = 14 | 0,0471 |
| **`recency`, τ = 7** | **0,0480 [0,0469, 0,0492]** |

- Cùng xu hướng với ALS: trọng số theo độ gần đây tốt hơn đếm tần suất.
- Item-kNN hơn Ngẫu nhiên rõ (+0,0477), nhưng **thua Phổ biến** (−0,0084 [−0,0100, −0,0067]) và thua ALS (−0,0547 [−0,0563, −0,0529]). HitRate@20 ngang Phổ biến (0,301) nhưng thứ hạng kém hơn.
- Đổi lại Item-kNN phủ rộng nhất (29,8% danh mục) và mới lạ nhất (5,63): nó tìm bài giống bài đã nghe chứ không kéo về bài hit. Ở dữ liệu này, nơi 75% bài mới người dùng nghe là bài hit (mục 6.10), thiên hướng đó lại bất lợi.
- Ngân sách tinh chỉnh nhỏ hơn ALS (5 so với 24 cấu hình) vì mô hình chỉ có các lựa chọn này.

## 6.8 Ghép danh sách bài mới và bài quen (rerank)

Một danh sách 20 bài gồm bài quen (từ Nghe lặp) và bài mới (từ ALS). Tỷ lệ bài quen là ρ cố định, hoặc ρ_u riêng từng người (tỷ lệ nghe lặp của người đó, co về trung bình chung với độ co a). Chấm trên đáp án gộp (nhóm `all`, 32.927 người) và riêng từng nhóm.

| Biến thể | NDCG@20 tất cả | NDCG@20 bài mới | NDCG@20 bài quen |
|---|---|---|---|
| ρ = 0 (chỉ ALS bài mới) | 0,0643 | 0,1027 | 0 |
| ρ = 0,3 | 0,1904 | 0,0559 | 0,2357 |
| **ρ = 0,5** | **0,2262 [0,2237, 0,2287]** | 0,0416 | 0,3037 |
| ρ = 0,7 | 0,2467 | 0,0291 | 0,3466 |
| ρ = 1 (chỉ Nghe lặp) | 0,2627 | 0,0057 | 0,3919 |
| ρ_u, a = 10 | 0,2271 | 0,0476 | 0,2884 |
| ρ_u, a = 100 | 0,2326 [0,2300, 0,2352] | 0,0424 | 0,3080 |

- **ρ là núm vặn đánh đổi giữa nghe lại và khám phá.** Mỗi lần tăng ρ, điểm tổng tăng nhưng điểm bài mới giảm. Điểm tổng cao nhất ở ρ = 1, tức bỏ hẳn bài mới. Lý do: đáp án gộp có nhiều bài quen, mà bài quen dễ đoán hơn nhiều (mục 6.1). Vì vậy không chọn ρ theo điểm tổng.
- **ρ_u riêng từng người tốt hơn ρ cố định ở cùng mức trộn:** a = 100 hơn ρ = 0,5 ở cả điểm tổng (0,2326 so với 0,2262, khoảng tin cậy không chồng) và bài quen, với bài mới gần như bằng nhau.
- Test dùng ρ = 0,5, giá trị đặt trong `config.yaml` trước khi chấm test lần 1 (mục 6.9); ρ_u không được thay vào sau khi đã có số test.

## 6.9 Kết quả test

[chờ] Giao thức test và nhật ký chấm: `docs/decision_log.md`.

- **Lần chấm 1 (B, 2026-12-20):** replay T = 162..177, huấn luyện lại tại T = 162 với cấu hình khóa, 3 seed, rerank ρ = 0,5; mô hình Phổ biến và ALS. Số liệu trung bình theo ngày trong `metrics_by_day.csv`. Lần chấm này diễn ra trước khi giao thức test được ghi vào nhật ký; nêu ở phần hạn chế.
- [chờ] Bổ sung theo giao thức: Ngẫu nhiên, Nghe lặp, Item-kNN; khoảng tin cậy bootstrap theo người dùng và so cặp. Ba mô hình này thêm sau lần chấm 1, không có tham số nào chỉnh theo test.
- [chờ] Hình `replay_by_day.png`, bảng test cuối.

## 6.10 Phân tích lỗi (validation, ALS cấu hình cuối)

### Theo mức hoạt động của người dùng

Người dùng trong tập đánh giá được chia thành bốn nhóm bằng nhau theo số lượt nghe đến hết ngày T (Q1 nghe ít nhất, Q4 nhiều nhất). Ranh giới giữa các nhóm có thể trùng một giá trị vì nhiều người cùng số lượt nghe.

Bảng 6.10a. NDCG@20 theo tứ phân vị số lượt nghe.

| Nhóm | Tứ phân vị | Lượt nghe/người | Số người | Ngẫu nhiên | Phổ biến 30 ngày | Nghe lặp | ALS |
|---|---|---|---|---|---|---|---|
| Bài mới | Q1 | 0–70 | 7975 | 0.0005 [0.0003, 0.0006] | 0.0652 [0.0622, 0.0683] |  | 0.1068 [0.1028, 0.1112] |
| Bài mới | Q2 | 70–180 | 7616 | 0.0003 [0.0002, 0.0005] | 0.0596 [0.0568, 0.0624] |  | 0.1171 [0.1128, 0.1211] |
| Bài mới | Q3 | 180–410 | 7479 | 0.0003 [0.0002, 0.0004] | 0.0543 [0.0517, 0.0569] |  | 0.1033 [0.0996, 0.1069] |
| Bài mới | Q4 | 410–4140 | 7608 | 0.0004 [0.0003, 0.0005] | 0.0462 [0.0441, 0.0486] |  | 0.0835 [0.0805, 0.0863] |
| Bài quen | Q1 | 0–70 | 4441 | 0.4186 [0.4112, 0.4263] |  | 0.5138 [0.5044, 0.5222] | 0.5291 [0.5204, 0.5382] |
| Bài quen | Q2 | 70–180 | 7233 | 0.2019 [0.1978, 0.2062] |  | 0.3866 [0.3797, 0.3932] | 0.3568 [0.3506, 0.3628] |
| Bài quen | Q3 | 180–410 | 7868 | 0.1281 [0.1252, 0.1310] |  | 0.3505 [0.3443, 0.3571] | 0.2755 [0.2706, 0.2813] |
| Bài quen | Q4 | 410–4140 | 8159 | 0.0940 [0.0919, 0.0962] |  | 0.3700 [0.3639, 0.3761] | 0.2113 [0.2075, 0.2157] |

- **Bài mới: người nghe càng nhiều càng khó gợi ý bằng độ phổ biến.** NDCG@20 của Phổ biến giảm từ 0,065 (Q1) xuống 0,046 (Q4), các khoảng tin cậy không chồng nhau giữa Q1 và Q4. Người nghe ít thường nghe theo số đông; người nghe nhiều đã đi vào các bài ngách mà danh sách chung không chạm tới.
- **ALS hơn Phổ biến ở cả bốn nhóm, và lợi thế tương đối lớn nhất ở người nghe nhiều:** gấp 1,64 lần ở Q1 (0,107 so với 0,065) và 1,81 lần ở Q4 (0,084 so với 0,046). Tuy vậy ALS cũng giảm ở Q4: người nghe nhiều có gu rộng, khó đoán đúng trong 20 bài.
- **Bài quen: người nghe ít dễ đoán nhất.** Nghe lặp đạt 0,51 ở Q1 so với 0,35–0,39 ở Q2–Q4. Người nghe ít có lịch sử ngắn, nên bài họ nghe lại gần như chắc chắn nằm trong số ít bài đã nghe; điều này cũng giải thích vì sao Ngẫu nhiên đạt tới 0,42 ở Q1 nhưng chỉ 0,09 ở Q4.
- **ALS chỉ theo kịp Nghe lặp ở người nghe ít** (Q1: 0,529 so với 0,514, khoảng tin cậy chồng nhau) và thua ngày càng xa khi lịch sử dài ra (Q4: 0,211 so với 0,370). Người nghe nhiều có hàng trăm bài đã nghe; quy tắc "bài nghe gần nhất" bắt đúng bài họ sẽ nghe lại tốt hơn điểm tiềm ẩn của ALS. Điều này củng cố việc lấy bài quen từ Nghe lặp ở bước rerank.

### Theo độ phổ biến của bài

Các bài đã có người nghe đến ngày T được xếp theo số người nghe: 10% đầu là bài hit, 40% kế tiếp là trung bình, 50% còn lại là ít người nghe; bài chưa ai nghe là ngoài danh mục (không mô hình nào gợi ý được).

Bảng 6.10b. Nhóm bài mới: gợi ý rơi vào đâu và người dùng thực sự nghe gì (top 20).

| Mô hình | Nhóm bài | % gợi ý | % đáp án | Recall@20 theo nhóm bài |
|---|---|---|---|---|
| Ngẫu nhiên | hit | 9.7% | 75.0% | 0.1% |
| Ngẫu nhiên | trung bình | 40.2% | 22.6% | 0.1% |
| Ngẫu nhiên | ít người nghe | 50.1% | 1.7% | 0.0% |
| Ngẫu nhiên | ngoài danh mục | 0.0% | 0.7% | 0.0% |
| Phổ biến 30 ngày | hit | 100.0% | 75.0% | 7.6% |
| Phổ biến 30 ngày | trung bình | 0.0% | 22.6% | 0.0% |
| Phổ biến 30 ngày | ít người nghe | 0.0% | 1.7% | 0.0% |
| Phổ biến 30 ngày | ngoài danh mục | 0.0% | 0.7% | 0.0% |
| ALS | hit | 97.7% | 75.0% | 12.5% |
| ALS | trung bình | 2.3% | 22.6% | 1.4% |
| ALS | ít người nghe | 0.0% | 1.7% | 0.0% |
| ALS | ngoài danh mục | 0.0% | 0.7% | 0.0% |

- **Ba phần tư số bài mới người dùng nghe là bài hit** (10% bài phổ biến nhất). Vì vậy Phổ biến đã là baseline mạnh ở nhóm bài mới.
- Nhưng Phổ biến chỉ tìm được 7,6% số đáp án thuộc nhóm hit: nó đoán đúng *loại* bài nhưng không đoán được *bài nào*, vì mọi người nhận cùng 20 bài. Gần một phần tư đáp án thuộc nhóm trung bình, Phổ biến không bao giờ chạm tới.
- Chỉ 0,7% đáp án là bài chưa ai nghe trước T, nên giới hạn "không gợi ý được bài hoàn toàn mới" gần như không ảnh hưởng chỉ số.
- **ALS vẫn gần như chỉ gợi ý bài hit** (97,7% gợi ý), nhưng chọn *đúng bài hit* tốt hơn nhiều: Recall trong nhóm hit 12,5% so với 7,6% của Phổ biến. Lợi thế của ALS ở nhóm bài mới phần lớn đến từ việc cá nhân hóa trong số bài hit, chưa phải từ việc mở rộng sang bài ngách (Recall nhóm trung bình chỉ 1,4%, nhóm ít người nghe bằng 0). Bài có nhiều dữ liệu được học tốt hơn, nên đây là thiên lệch phổ biến điển hình của phân rã ma trận.

### Người dùng mẫu

`outputs/examples_val_T140.md`: 5 người chọn ngẫu nhiên, mỗi tứ phân vị một người trước, không chọn theo kết quả; mỗi người có lịch sử gần đây, top 10 của từng mô hình (đánh dấu bài trúng) và các bài thực sự nghe trong 7 ngày sau. Có thể chọn 2–3 người (ví dụ một người Q1 và một người Q4) đưa vào phụ lục.

### Nhiễu của hành vi nghe

Trần của chỉ số thấp không có nghĩa mô hình tệ: một bài người dùng thích nhưng chưa gặp trong 7 ngày vẫn bị tính là sai, và một phần lượt nghe có thể đến từ danh sách phát hoặc đề xuất của nền tảng chứ không phải lựa chọn chủ động (dữ liệu mẫu không có nguồn phát nên không tách được). (Phần này viết cùng D ở mục 7.)
