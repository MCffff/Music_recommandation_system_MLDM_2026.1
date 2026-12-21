# 7.x Nhiễu của hành vi nghe (nháp của C, viết cùng D)

*Nháp để D bổ sung phần quan sát từ replay và demo. Số liệu lấy từ `report/data_stats.md`, `experiments/results/` và mẫu chính (train + val, ngày 1–162).*

Điểm tuyệt đối của nhóm bài mới thấp: NDCG@20 của ALS khoảng 0,10, HitRate@20 khoảng 0,48. Đọc con số này cần biết dữ liệu nghe nhạc nhiễu ở những chỗ nào.

**1. Người dùng nghe thưa.** Trung vị mỗi người chỉ có 7 ngày có nghe trong 162 ngày, và 80 lượt nghe trong cả 184 ngày. Cửa sổ đáp án 7 ngày của nhiều người chỉ có vài bài, nên một lần gợi ý trượt kéo điểm của người đó về 0. Vì vậy phải chấm theo nhóm lớn và báo khoảng tin cậy: từng người thì rất dao động, trung bình hàng chục nghìn người mới ổn định (khoảng tin cậy rộng khoảng ±0,002).

**2. Nghe lại chiếm hơn một nửa.** 53,7% lượt nghe là nghe lại bài đã nghe. Nếu gộp bài mới và bài quen vào một đáp án, mô hình nào gợi ý lại bài cũ cũng đạt điểm cao. Bảng rerank (mục 6.8) cho thấy rõ: chỉ gợi ý bài quen (ρ = 1) đạt điểm gộp cao nhất mà không khám phá được gì. Đây là lý do tách hai nhóm.

**3. Đáp án chỉ là bài người dùng *gặp* và nghe, không phải mọi bài họ sẽ thích.** Một bài hợp gu nhưng người dùng chưa gặp trong 7 ngày vẫn bị tính là sai. Một phần lượt nghe có thể đến từ danh sách phát, radio hay đề xuất của chính nền tảng, chứ không phải lựa chọn chủ động. Dữ liệu mẫu không có nguồn phát nên không tách được phần này. Hệ quả: điểm offline là cận dưới của chất lượng thật, và so sánh *giữa các mô hình* trên cùng đáp án đáng tin hơn con số tuyệt đối.

**4. Thiên về bài hit.** 75% bài mới người dùng nghe thuộc 10% bài phổ biến nhất (mục 6.10). Một phần có thể do nền tảng vốn đẩy bài hit (vòng phản hồi của hệ gợi ý sẵn có). Vì vậy Phổ biến là baseline mạnh, và mô hình học từ dữ liệu này cũng thiên về bài hit: 97,7% gợi ý của ALS là bài hit.

**5. Độ mịn của dữ liệu.** Số lượt nghe của gần như mọi người dùng (99,9%) là bội số của 10, và 97% số (người, ngày) cũng vậy. Dữ liệu gốc có thể đã được lấy mẫu hoặc gộp trước khi công bố. Điều này không làm sai cách chia theo thời gian, nhưng nghĩa là "số lần nghe" trong trọng số `freq` là con số thô; trọng số theo độ gần đây ít bị ảnh hưởng hơn. Ablation cũng cho thấy `freq` không hơn `binary`.

**6. Gu thay đổi nhanh.** Suy giảm theo thời gian với τ = 7 ngày tốt hơn τ = 30 ngày cả ở ALS lẫn Item-kNN, và cập nhật hằng ngày (fold-in) tốt hơn để nguyên mô hình (mục 6.6). Gu gần đây dự đoán tốt hơn lịch sử dài. Hành vi nghe cũ vì vậy vừa là tín hiệu vừa là nhiễu.

*[D bổ sung: nhận xét từ replay theo ngày, ví dụ ngày có điểm bất thường, người mới xuất hiện, demo.]*
