"""Kiểm tra cả khả năng import và phiên bản. Mã thoát 1 nếu có lỗi."""

import importlib
import platform
import sys

PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "matplotlib",
    "streamlit",
    "pytest",
    "yaml",
    "threadpoolctl",
)


def main():
    print(f"{'python':15} {platform.python_version()}  ({sys.executable})")
    missing = []
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            print(f"{name:15} {module.__version__}")
        except (ImportError, OSError, AttributeError, RuntimeError, ValueError) as exc:
            print(f"{name:15} LỖI  {type(exc).__name__}  {exc}")
            missing.append("PyYAML" if name == "yaml" else name)
    if missing:
        print("Cài hoặc sửa môi trường bằng python -m pip install " + " ".join(missing))
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
