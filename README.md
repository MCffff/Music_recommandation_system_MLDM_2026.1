# Hệ thống gợi ý nhạc cá nhân hóa hằng ngày

Dự án dùng lịch sử nghe Deezer để gợi ý bài quen và bài mới. Mã nguồn gồm các baseline, Weighted ALS, Item-kNN, rerank, đánh giá theo thời gian và ứng dụng demo Streamlit.

## Nội dung có trong kho Git

Kho Git chứa mã nguồn, cấu hình, kiểm thử, tài liệu và các bảng kết quả đã commit. Dữ liệu thô, dữ liệu đã xử lý và thư mục `outputs/` không được lưu trong Git. Vì vậy, sau khi clone, ứng dụng Streamlit chưa có dữ liệu demo để mở; cần lấy bộ dữ liệu đầu ra được cung cấp riêng hoặc tự tạo đầu ra bằng các bước bên dưới.

## Cài đặt trên Windows

Cài Python 3.11 trở lên, mở PowerShell tại thư mục gốc dự án rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/00_check_env.py
```

## Chạy demo Streamlit

Ứng dụng đọc các tệp đã tạo trong `outputs/`; các tệp này không có sẵn trong kho Git. Nếu được cung cấp bộ demo đã xuất, chép đúng cấu trúc `outputs/` vào thư mục gốc dự án rồi chạy:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```

Bộ demo cần tối thiểu `demo_manifest.json`, `demo_recs.json`, `demo_history.parquet` và `metrics_by_day.csv`. Manifest có thể yêu cầu thêm các tệp `metrics_by_day_<mode>.csv`. Nếu chưa có bộ đầu ra này, giao diện sẽ báo thiếu kết quả replay; việc cài package không tự huấn luyện mô hình hay tải dữ liệu.

## Dữ liệu

Dữ liệu nguồn là Deezer Listening Events. Xem thông tin và điều kiện sử dụng tại [Zenodo](https://zenodo.org/records/13890194) và [Deezer RecSys Challenge](https://github.com/deezer/recsys24-pisa). Dữ liệu không được lưu trong kho Git. Đặt dữ liệu thô theo cấu trúc mà script lấy mẫu yêu cầu, gồm `data/raw/user_sessions/` và `data/raw/track_embeddings/`.

Tạo dữ liệu mẫu và các tập chia thời gian:

```powershell
.\.venv\Scripts\python.exe scripts/01_sample_data.py
.\.venv\Scripts\python.exe scripts/02_build_events.py
```

Ngày 1–140 là train, 141–162 là validation và 163–184 là test. Replay đánh giá các mốc T=162–177 với cửa sổ 7 ngày. Không thay đổi ánh xạ ID sau khi tạo dữ liệu đã xử lý.

## Chạy thực nghiệm

Các lệnh sau chạy baseline, huấn luyện ALS, thí nghiệm validation và phân tích lỗi:

```powershell
.\.venv\Scripts\python.exe scripts/03_run_baselines.py
.\.venv\Scripts\python.exe scripts/04_train_als.py --split train
.\.venv\Scripts\python.exe scripts/05_run_experiments.py --suite baselines ablation compare
.\.venv\Scripts\python.exe scripts/05_run_experiments.py --suite sensitivity curves seeds compare
.\.venv\Scripts\python.exe scripts/06_run_replay.py --split val
.\.venv\Scripts\python.exe scripts/08_error_analysis.py --als
.\.venv\Scripts\python.exe scripts/07_make_report_assets.py
```

## Replay và chấm điểm test

Chỉ chạy test sau khi dữ liệu, cấu hình và giao thức đã được khóa. Replay có thể mất nhiều giờ. Cần có đầy đủ dữ liệu đã xử lý và checkpoint theo cấu hình. Sau khi replay hoàn tất, kiểm tra bộ bàn giao, chấm điểm và tạo tài sản báo cáo:

```powershell
.\.venv\Scripts\python.exe scripts/06_run_replay.py --split test
.\.venv\Scripts\python.exe scripts/09_check_handoff.py
.\.venv\Scripts\python.exe scripts/10_score_test.py
.\.venv\Scripts\python.exe scripts/07_make_report_assets.py
```

Script 09 kiểm tra demo và toàn bộ replay test đã lưu trong `outputs/test_replay/`, gồm chỉ mục, thứ hạng từng ngày và dấu `SUCCESS`. Các tệp này không nằm trong Git; chỉ có thể chạy kiểm tra sau khi có đầy đủ đầu ra replay.

Cấu hình chính ở `config.yaml`, lưới validation ở `experiments/configs/val_grid.yaml`, và lịch sử quyết định ở `docs/decision_log.md`.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pytest
```

## Cấu trúc chính

| Đường dẫn | Nội dung |
| --- | --- |
| `src/` | Xử lý dữ liệu, mô hình, đánh giá, replay và ứng dụng |
| `scripts/` | Các lệnh chạy pipeline từ 00 đến 10 |
| `tests/` | Kiểm thử tự động |
| `experiments/configs/` | Cấu hình thí nghiệm và lưới tham số |
| `experiments/results/` | Kết quả đã được commit |
| `report/` | Bản thảo báo cáo và tài liệu kết quả |
| `docs/` | Nhật ký quyết định và tài liệu bàn giao |
