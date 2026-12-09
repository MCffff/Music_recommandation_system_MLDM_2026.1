import importlib
import sys

pkgs = ["numpy", "scipy", "pandas", "pyarrow", "matplotlib",
        "streamlit", "pytest", "yaml", "threadpoolctl"]

print("Python", sys.version.split()[0])
for p in pkgs:
    try:
        m = importlib.import_module(p)
        print(f"{p:15s} {getattr(m, '__version__', '?')}")
    except ImportError:
        print(f"{p:15s} THIẾU")
