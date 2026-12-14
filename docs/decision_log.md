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
