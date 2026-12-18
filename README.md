# music-recsys

Gợi ý nhạc cá nhân hóa hằng ngày dựa trên lịch sử nghe và hành vi nghe lặp (Deezer Listening Events).

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1       # PowerShell trên Windows; Git Bash: source .venv/Scripts/activate; Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/00_check_env.py
```

## Thư mục dữ liệu

`data/` và `outputs/` không được commit lên Git. Sau khi clone repo, tạo các thư mục còn thiếu (hoặc tải các tệp đã xử lý từ Google Drive vào `data/processed/`):

```bash
mkdir -p data/{raw,interim,processed} outputs/{models,figures}
```

## Tái tạo dữ liệu (Công đoạn 1)

Khi đã đặt dữ liệu thô vào `data/raw/user_sessions/` (500 tệp) và `data/raw/track_embeddings/`:

```powershell
# 1. Lấy mẫu người dùng theo hàm băm (mẫu chính < 30 -> ~3%, mẫu dev < 6 -> ~0.6%)
python scripts/01_sample_data.py

# 2. Gộp, gán day_index (UTC từ 2022-03-01), chia train/val/test/dev, tạo id_maps.json và embeddings.npy
python scripts/02_build_events.py

# Hoặc chỉ tạo embeddings.npy và xuất báo cáo kiểm tra mẫu + đối chiếu 5 user gốc:
python scripts/02_build_events.py --only-embeddings --verify-report

# 3. Chạy kiểm thử phần dữ liệu
python -m pytest -v tests/test_split.py
```

## Schema dữ liệu trong `data/processed/`

Tất cả bảng sự kiện đều được sắp theo `(user_idx, ts)` và chia tuyệt đối theo `day_index` (ngày 1 = `2022-03-01 UTC`, ngày 184 = `2022-08-31 UTC`):

| Tệp | Mô tả | Cột / Định dạng |
| --- | --- | --- |
| `events_train.parquet` | Tập huấn luyện mẫu chính (`day_index` 1–140) | `user_idx (int32)`, `track_idx (int32)`, `day_index (int16)`, `ts (int64)`, `session_id (int64)` |
| `events_val.parquet` | Tập validation mẫu chính (`day_index` 141–162) | Như trên |
| `events_test.parquet` | Tập test mẫu chính (`day_index` 163–184) | Như trên |
| `events_dev.parquet` | Mẫu dev (`hash % 1000 < 6`, tập con của mẫu chính, ngày 1–184) | Như trên |
| `id_maps.json` | Ánh xạ cố định giữa ID gốc và chỉ mục liên tục `0..n-1` | `n_users`, `n_items`, `user_id_to_idx`, `idx_to_user_id`, `track_id_to_idx`, `idx_to_track_id` |
| `embeddings.npy` | Ma trận vector bài hát chuẩn hóa L2, khớp thứ tự `track_idx` | NumPy `float32`, shape `(50000, 128)` |

> **Lưu ý:** `id_maps.json` đã được khóa sau khi tạo mẫu; không thay đổi ánh xạ để các phần A, B, C, D dùng chung chỉ mục nhất quán. Thống kê chi tiết và bảng đối chiếu mẫu nằm ở `report/data_stats.md`.

### Cách nạp dữ liệu trong code

```python
from src.common.io import load_events, load_id_maps
# hoặc: from src.data import load_events, load_id_maps

train_df = load_events("train")   # "train" | "val" | "test" | "dev" | "all"
id_maps = load_id_maps()
```

## Thứ tự chạy

`scripts` 00 đến 07 (chi tiết các công đoạn sau bổ sung dần).

## Quy ước

Mọi quyết định tham số ghi vào `docs/decision_log.md`.
