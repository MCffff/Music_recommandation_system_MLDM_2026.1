"""Khóa mã nguồn và cấu hình trước khi đọc events_test. Tách commit ghi nhật ký."""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path

from src.pipeline.ranking import DEFAULT_MODELS

MARKER = "<!-- D-REPLAY-LOCK -->"
PENDING = "[ĐIỀN SAU KHI MERGE origin/C/feat/final-val VÀ PR CUỐI CỦA D]"
SEEDS = [42, 43, 44]
PARAMS = {
    "mode": "freq_recency",
    "f": 64,
    "lam": 1.0,
    "alpha": 40.0,
    "tau": 7.0,
    "eps": 1.0,
    "n_iter": 15,
    "batch_size": 2048,
    "retrain_interval": 7,
    "retrain_iter": 5,
}


def _git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, encoding="utf-8").strip()


def check_config(cfg):
    expected = {
        "model": PARAMS,
        "time": {"train_end": 140, "val_end": 162, "test_end": 184},
        "eval": {"N": 20, "K_list": [10, 20], "W": 7},
        "replay": {"replay_start": 162, "replay_end": 177, "popularity_days": 30, "retrain": True},
        "grid": {"seeds": SEEDS},
    }
    for section, fields in expected.items():
        for key, value in fields.items():
            if cfg[section][key] != value:
                raise RuntimeError(f"Khác cấu hình khóa: {section}.{key} phải là {value}")


def _payload(commit, cfg, include_knn, repeat_tau, rho, a):
    check_config(cfg)
    if repeat_tau not in (7.0, 14.0) or (rho is None) == (a is None):
        raise ValueError("Xác nhận --repeat-tau 14 hoặc 7 và chọn một trong --rho, --rho-a")
    if (rho is not None and not 0 <= rho <= 1) or (
        a is not None and (a < 0 or not math.isfinite(a))
    ):
        raise ValueError("rho hoặc a không hợp lệ")
    if include_knn is None:
        raise ValueError("Cần --item-knn hoặc --no-item-knn")
    return {
        "code_commit": commit,
        "models": list(DEFAULT_MODELS) + (["item_knn"] if include_knn else []),
        "seeds": SEEDS,
        "model": PARAMS,
        "strategy": "fold_in_retrain",
        "T": [162, 177],
        "W": 7,
        "N": 20,
        "K": [10, 20],
        "popularity_days": 30,
        "repeat_tau": repeat_tau,
        "rho": rho,
        "a": a,
        "knn_tau": 7.0 if include_knn else None,
    }


def _clean(root):
    if _git(root, "status", "--porcelain", "--untracked-files=normal"):
        raise RuntimeError("Cần cây Git sạch trước khi khóa hoặc chạy test")
    for folder in ("data", "outputs"):
        if _git(root, "ls-files", "--", folder):
            raise RuntimeError(f"Git đang theo dõi {folder}/")


def seal(root, cfg, include_knn, repeat_tau, rho, a):
    path = Path(root) / "docs/decision_log.md"
    _clean(root)
    text = path.read_text(encoding="utf-8")
    if text.count(MARKER) != 1 or text.split(MARKER)[1].strip() != PENDING:
        raise RuntimeError("Nhật ký đã khóa hoặc thiếu block D")
    # Dùng cả khi C được squash-merge.
    if "knn_recency_tau7" not in (
        Path(root) / "experiments/results/selection_val_T140.csv"
    ).read_text(encoding="utf-8"):
        raise RuntimeError("Chưa thấy bản C/feat/final-val trong mã nguồn")
    commit = _git(root, "rev-parse", "HEAD")
    payload = _payload(commit, cfg, include_knn, repeat_tau, rho, a)
    head, tail = text.split("## D · Khóa giao thức replay trước khi mở test")
    tail = tail.replace("**Bản chờ nhóm xác nhận.**", "**Nhóm đã xác nhận cấu hình bên dưới.**")
    tail = tail.replace(
        "[CHỜ C XÁC NHẬN: item_knn] dùng `knn_recency_tau7` nếu có.",
        "Có thêm `item_knn` dùng `knn_recency_tau7`." if include_knn else "Không chạy Item-kNN.",
    )
    tail = tail.replace("[XÁC NHẬN repeat_tau = 14.0 vs 7.0]", f"repeat_tau = {repeat_tau:g}")
    tail = tail.replace(
        "[XÁC NHẬN rho = 0.5] hoặc ghi a khi dùng ρᵤ",
        f"ρ cố định = {rho:g}" if a is None else f"ρᵤ với a = {a:g}",
    )
    tail = tail.replace(
        PENDING, "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"
    )
    path.write_text(
        head + "## D · Khóa giao thức replay trước khi mở test" + tail, encoding="utf-8"
    )
    return payload


def read_lock(root, cfg):
    _clean(root)
    text = (Path(root) / "docs/decision_log.md").read_text(encoding="utf-8")
    if text.count(MARKER) != 1 or PENDING in text:
        raise RuntimeError("Chưa khóa replay trong docs/decision_log.md")
    match = re.match(r"\s*```json\s*(.*?)\s*```", text.split(MARKER)[1], re.DOTALL)
    if not match:
        raise RuntimeError("Dòng khóa không hợp lệ")
    lock = json.loads(match[1])
    commit = lock["code_commit"]
    if not re.fullmatch("[a-f0-9]{40}", commit):
        raise RuntimeError("SHA mã nguồn không hợp lệ")
    if _git(
        root, "diff", "--name-only", commit, "HEAD", "--", ".", ":(exclude)docs/decision_log.md"
    ):
        raise RuntimeError("Mã nguồn đã thay đổi so với commit khóa")
    if lock != _payload(
        commit, cfg, "item_knn" in lock["models"], lock["repeat_tau"], lock["rho"], lock["a"]
    ):
        raise RuntimeError("Cấu hình khác giao thức khóa")
    return lock


def claim(outputs, lock, reason):
    """Mkdir nguyên tử trước khi đọc test. Mỗi lần lỗi có thư mục và lý do riêng."""
    folder = Path(outputs) / "test_replay"
    folder.mkdir(parents=True, exist_ok=True)
    previous = sorted(folder.glob("attempt_*"))
    if previous:
        last = previous[-1]
        if (last / "SUCCESS").exists():
            raise RuntimeError("Replay test đã hoàn tất. Không chạy lại để chọn kết quả.")
        if not reason or not reason.strip():
            raise RuntimeError(
                "Đã bắt đầu test. Chỉ thử lại khi có --retry-reason mô tả lỗi kỹ thuật."
            )
        prior = json.loads((last / "protocol.json").read_text(encoding="utf-8"))
        if prior["lock"] != lock:
            raise RuntimeError("Không được thay cấu hình khóa khi thử lại")
    directory = folder / f"attempt_{len(previous) + 1:03d}"
    directory.mkdir()
    (directory / "protocol.json").write_text(
        json.dumps({"lock": lock, "retry_reason": reason}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return directory
