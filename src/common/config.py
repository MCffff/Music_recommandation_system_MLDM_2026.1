"""Đọc cấu hình chung và diễn giải đường dẫn theo thư mục gốc của dự án."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(rel_path: str | Path) -> Path:
    """Giữ đường dẫn tuyệt đối, tính đường dẫn tương đối từ REPO_ROOT."""
    return (REPO_ROOT / rel_path).resolve()


def load_config(config_path: str | Path | None = None) -> dict:
    """Nạp một bản cấu hình mới cho mỗi lần gọi, kể cả YAML có UTF-8 BOM."""
    path = resolve_path("config.yaml" if config_path is None else config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {path}")
    with path.open(encoding="utf-8-sig") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"Cấu hình YAML phải là một ánh xạ khóa và giá trị: {path}")
    return cfg
