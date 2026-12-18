# Thống kê dữ liệu và kiểm tra mẫu (Stage 1.5 & 1.9)

Tài liệu này được tạo tự động từ `scripts/02_build_events.py --verify-report` trên dữ liệu đã xử lý trong `data/processed/`.

## 1. So sánh toàn bộ dữ liệu gốc, mẫu chính (3%) và mẫu dev (0.6%)

| Chỉ tiêu | Toàn bộ dữ liệu gốc (tham chiếu) | Mẫu chính (`train+val+test`) | Mẫu dev (`events_dev`) |
| --- | --- | --- | --- |
| Số người dùng | 3,444,027 (100%) | 103,404 (3.00%) | 20,680 (0.60%) |
| Tổng lượt nghe | > 700,000,000 | 21,111,660 | 4,242,750 |
| Số bài hát chuẩn | 50,000 | 50,000 (hoạt động: 35,890) | 50,000 (hoạt động: 28,992) |
| Tỷ lệ nghe lặp | ~53.55% | 53.66% | 53.60% |
| Trung vị lượt nghe / người | ~80 | 80.0 | 80.0 |
| Trung bình lượt nghe / người | — | 204.17 | 205.16 |
| Khoảng `day_index` | 1 .. 184 | 1 .. 184 | 1 .. 184 |

## 2. Thống kê từng tập chia theo thời gian

| Tập dữ liệu | Khoảng ngày (`day_index`) | Số lượt nghe | Số người dùng | Số bài hoạt động | `ts` nhỏ nhất | `ts` lớn nhất |
| --- | --- | --- | --- | --- | --- | --- |
| `events_train.parquet` | 1 .. 140 | 16,046,872 | 95,068 | 34,846 | 1646092801 (2022-03-01 00:00:01 UTC) | 1658188798 (2022-07-18 23:59:58 UTC) |
| `events_val.parquet` | 141 .. 162 | 2,600,987 | 56,505 | 27,783 | 1658188800 (2022-07-19 00:00:00 UTC) | 1660089599 (2022-08-09 23:59:59 UTC) |
| `events_test.parquet` | 163 .. 184 | 2,463,801 | 55,156 | 27,618 | 1660089600 (2022-08-10 00:00:00 UTC) | 1661990350 (2022-08-31 23:59:10 UTC) |
| `events_dev.parquet` | 1 .. 184 | 4,242,750 | 20,680 | 28,992 | 1646092805 (2022-03-01 00:00:05 UTC) | 1661990325 (2022-08-31 23:58:45 UTC) |

- **Kiểm tra thứ tự thời gian (`train.ts.max < val.ts.min < val.ts.max < test.ts.min`):** `PASSED`

## 3. Xử lý embedding bài hát (Stage 1.9)

- **Kích thước và kiểu dữ liệu (`data/processed/embeddings.npy`):** `(50000, 128)`, `dtype=float32`
- **Số vector toàn `0` trong dữ liệu gốc:** `0` / `50,000`
- **Số vector bù theo trung bình `art_id` / trung bình toàn cục:** `0` / `0`
- **Chính sách xử lý fallback:** Nếu có hàng toàn `0`, thay bằng trung bình các vector khác `0` cùng `art_id`; nếu nghệ sĩ không có vector nào khác `0`, thay bằng trung bình toàn cục rồi chuẩn hóa L2.
- **Chuẩn L2 trước chuẩn hóa (min / median / max):** `4.86171e-05` / `13.500323` / `260.415879`
- **Chuẩn L2 sau chuẩn hóa (min / max):** `1.000000` / `1.000000` (số hàng còn bằng 0: `0`)

## 4. Đối chiếu tay 5 người dùng ngẫu nhiên giữa dữ liệu gốc (`data/raw/user_sessions/`) và mẫu đã xử lý

| `user_id` | `user_idx` | Thuộc `dev` | Số lượt ở dữ liệu gốc (500 tệp) | Số lượt ở mẫu đã xử lý | Khớp |
| --- | --- | --- | --- | --- | --- |
| `141713` | `4263` | Không | 350 | 350 | Khớp |
| `926140` | `27994` | Không | 1,860 | 1,860 | Khớp |
| `1061897` | `31957` | Không | 130 | 130 | Khớp |
| `2179790` | `65527` | Có | 40 | 40 | Khớp |
| `2932837` | `88038` | Có | 260 | 260 | Khớp |
