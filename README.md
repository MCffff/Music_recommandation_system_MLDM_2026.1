# music-recsys

Gợi ý nhạc cá nhân hóa hằng ngày dựa trên lịch sử nghe và hành vi nghe lặp (Deezer Listening Events).

## Cài đặt
    python -m venv .venv
    .venv\Scripts\Activate.ps1       # PowerShell trên Windows; Git Bash: source .venv/Scripts/activate; Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/00_check_env.py

## Thư mục dữ liệu
data/ và outputs/ không được commit. Sau khi clone, tạo thư mục bằng:

    mkdir -p data/{raw,interim,processed} outputs/{models,figures}

## Thứ tự chạy
scripts 00 đến 07 (chi tiết bổ sung dần).

## Quy ước
Mọi quyết định tham số ghi vào docs/decision_log.md.
