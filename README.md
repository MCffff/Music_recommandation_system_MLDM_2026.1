# Hệ thống gợi ý nhạc cá nhân hóa hằng ngày

Hệ thống sử dụng lịch sử nghe Deezer để dự đoán bài quen và bài mới. Dự án gồm Weighted ALS, các mô hình đối chứng, Item-kNN, cơ chế rerank, đánh giá theo thời gian và giao diện Streamlit ngoại tuyến.

## Cài đặt trên Windows

Dùng Python 3.11 trở lên. Mở PowerShell tại thư mục chứa `config.yaml`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/00_check_env.py
```

## Mở demo từ kết quả có sẵn

Gói bàn giao có dữ liệu demo đã xuất trong `outputs/` và `outputs/demo_curated/`. Chạy

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app/streamlit_app.py
```

Giao diện đọc thứ hạng đã lưu. Bộ minh họa bổ sung chọn một số người dùng theo mức hoạt động trong test và chỉ dùng để trình diễn. Kết quả đánh giá chính thức nằm trong `experiments/results/`.

## Dữ liệu và tái lập thực nghiệm

Dữ liệu nguồn là Deezer Listening Events. Tham khảo https://zenodo.org/records/13890194 và https://github.com/deezer/recsys24-pisa để lấy dữ liệu và xem điều kiện sử dụng. Dữ liệu thô và bảng sự kiện lớn không nằm trong gói code.

Đặt dữ liệu vào `data/raw/user_sessions/` và `data/raw/track_embeddings/`. Có thể đặt trực tiếp các tệp đã xử lý vào `data/processed/` nếu có bộ dữ liệu tương ứng với ánh xạ của dự án.

```powershell
.\.venv\Scripts\python.exe scripts/01_sample_data.py
.\.venv\Scripts\python.exe scripts/02_build_events.py
.\.venv\Scripts\python.exe scripts/03_run_baselines.py
.\.venv\Scripts\python.exe scripts/04_train_als.py --split train
.\.venv\Scripts\python.exe scripts/05_run_experiments.py --suite baselines ablation compare
.\.venv\Scripts\python.exe scripts/05_run_experiments.py --suite sensitivity curves seeds compare
.\.venv\Scripts\python.exe scripts/06_run_replay.py --split val
.\.venv\Scripts\python.exe scripts/08_error_analysis.py --als
.\.venv\Scripts\python.exe scripts/07_make_report_assets.py
```

Ngày 1–140 là train, 141–162 là validation, 163–184 là test. Replay test dùng các mốc T=162–177 và cửa sổ 7 ngày. Cấu hình và quyết định khóa nằm trong `config.yaml`, `experiments/configs/val_grid.yaml` và `docs/decision_log.md`.

Lần chạy test chính thức cần tuân thủ giao thức khóa. Các lệnh dưới đây tạo lần chạy và chấm điểm khi thực sự cần tái lập. Việc huấn luyện và replay có thể mất nhiều giờ.

```powershell
.\.venv\Scripts\python.exe scripts/06_run_replay.py --split test
.\.venv\Scripts\python.exe scripts/10_score_test.py
.\.venv\Scripts\python.exe scripts/07_make_report_assets.py
.\.venv\Scripts\python.exe scripts/09_check_handoff.py
```

Script 09 cần toàn bộ thư mục replay tương ứng, gồm thứ hạng theo ngày và tệp `SUCCESS`. Gói code chỉ kèm kết quả tổng hợp và dữ liệu demo; để chạy 09 cần lấy bộ replay đầy đủ hoặc thực hiện replay theo giao thức. Ghi rõ lý do kỹ thuật nếu phải chấm lại.

## Cấu trúc

| Thư mục | Nội dung |
| --- | --- |
| `src/` | Dữ liệu, mô hình, đánh giá, replay và giao diện |
| `scripts/` | Các công đoạn từ 00 đến 11 và script 12 đóng gói |
| `tests/` | Kiểm thử tự động |
| `experiments/configs/` | Lưới tham số |
| `experiments/results/` | Kết quả validation và test |
| `outputs/tables/`, `outputs/figures/` | Bảng và hình kết quả |
| `docs/` | Nhật ký quyết định |

Chạy bộ kiểm thử bằng

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Script 11 tạo bộ minh họa từ replay đã lưu và dữ liệu đã xử lý. Gói demo hiện có sẵn nên không cần chạy lại script này để mở giao diện.

Script 12 dùng để tạo lại ZIP từ kho Git có commit gốc và các tệp kết quả, demo trên máy. Gói ZIP đã giải nén không có thư mục Git.
