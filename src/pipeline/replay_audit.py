"""Kiểm tra dữ liệu đầu vào, tính tái lập và thời gian của Daily Replay."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd

from src.pipeline.replay import run_replay

LOG = logging.getLogger(__name__)
MAIN_SPLITS = ("train", "val", "test")
EVENT_COLUMNS = ("user_idx", "track_idx", "day_index", "ts", "session_id")


def split_bounds(cfg):
    time = cfg["time"]
    a, b, c = time["train_end"], time["val_end"], time["test_end"]
    return {"train": (1, a), "val": (a + 1, b), "test": (b + 1, c), "dev": (1, c)}


def inspect_parquet(directory, cfg):
    """Đọc footer và quét riêng cột ngày, kể cả khi thiếu thống kê row group."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    report = {}
    for split, (lo, hi) in split_bounds(cfg).items():
        path = directory / f"events_{split}.parquet"
        with pq.ParquetFile(path) as parquet:
            schema = parquet.schema_arrow
            rows = parquet.metadata.num_rows
            LOG.info(
                "%s | rows=%d | %s",
                path.name,
                rows,
                ", ".join(f"{f.name}={f.type}" for f in schema),
            )
            missing = set(EVENT_COLUMNS).difference(schema.names)
            if missing or not rows:
                raise ValueError(f"{path.name}: rows={rows}, thiếu cột {sorted(missing)}")
            for col in EVENT_COLUMNS[:3]:
                if not pa.types.is_integer(schema.field(col).type):
                    raise ValueError(f"{path.name}: {col} phải là số nguyên")
            first, last = hi + 1, lo - 1
            for batch in parquet.iter_batches(columns=["day_index"], batch_size=262144):
                days = batch.column(0)
                if days.null_count:
                    raise ValueError(f"{path.name}: day_index có giá trị thiếu")
                values = days.to_numpy(zero_copy_only=False)
                first = min(first, int(values.min()))
                last = max(last, int(values.max()))
            LOG.info("%s | day_index=%d..%d | cho phép %d..%d", path.name, first, last, lo, hi)
            if first < lo or last > hi:
                raise ValueError(f"{path.name}: ngày nằm ngoài {lo}..{hi}")
            report[split] = (rows, first, last)
    return report


def _main_rows(directory):
    import pyarrow.parquet as pq

    paths = [directory / f"events_{s}.parquet" for s in MAIN_SPLITS]
    if not all(p.is_file() for p in paths):
        return None
    return sum(pq.read_metadata(p).num_rows for p in paths)


def _peak_mib():
    try:
        if sys.platform == "win32":
            import psutil

            return psutil.Process().memory_info().peak_wset / 1024**2
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024**2 if sys.platform == "darwin" else 1024)
    except (ImportError, OSError, AttributeError):
        return None


class RuntimeLog:
    """Ghi nối tiếp. Mỗi ngày gồm pha dự đoán và pha chấm hoãn lại."""

    def __init__(self, outputs, directory, cfg, split, rows, api, run_id):
        self.path = outputs / "runtime_log.txt"
        self.rows = rows
        self.split = split
        self.main_rows = _main_rows(directory) if split == "dev" else None
        self.replay_s = 0.0
        self.check_s = 0.0
        self.write(
            f"\n[{datetime.now().astimezone().isoformat(timespec='seconds')}] run={run_id} "
            f"split={split} rows={rows} seed={cfg['seed']} retrain={cfg['replay']['retrain']} "
            f"REAL={10 - len(api.reference_functions)}/10 fallback={list(api.reference_functions)}"
        )

    def write(self, line):
        with self.path.open("a", encoding="utf-8") as stream:
            print(line, file=stream)

    def record(self, model, mode, result):
        self.replay_s += result.elapsed_s
        lines = [f"model={model} mode={mode}"]
        for day, t in result.timings.items():
            total = t["predict_s"] + t["evaluate_s"]
            lines.append(
                f"T={day} predict_s={t['predict_s']:.6f} evaluate_s={t['evaluate_s']:.6f} "
                f"day_s={total:.6f} fit_s={t['fit_s']:.6f} fold_s={t['fold_s']:.6f} "
                f"rank_s={t['rank_s']:.6f} fold_in={t['fold_in']} retrained={t['retrained']}"
            )
        lines.append(f"model_total_s={result.elapsed_s:.6f}")
        if self.split == "dev":
            if self.main_rows is None:
                lines.append("Thiếu train/val/test, chưa thể ngoại suy theo số dòng.")
            else:
                estimate = result.elapsed_s * self.main_rows / self.rows
                lines.append(
                    f"estimate_main_s = dev_s * rows_main / rows_dev = "
                    f"{result.elapsed_s:.6f} * {self.main_rows} / {self.rows} = {estimate:.6f} "
                    "(xấp xỉ tuyến tính, ALS còn phụ thuộc số user, bài và cặp khác nhau)"
                )
        self.write("\n".join(lines))

    def finish(self, wall_s):
        if self.main_rows is not None:
            self.write(
                f"estimate_main_replay_s = {self.replay_s:.6f} * {self.main_rows} / "
                f"{self.rows} = {self.replay_s * self.main_rows / self.rows:.6f}"
            )
        peak = _peak_mib()
        ram = f"{peak:.1f}" if peak is not None else "N/A"
        self.write(
            f"replay_total_s={self.replay_s:.6f} checks_s={self.check_s:.6f} "
            f"wall_including_io_checks_s={wall_s:.6f} process_peak_MiB={ram}\n"
            "day_s = predict_s + evaluate_s. fit_s, fold_s, rank_s đã nằm trong predict_s."
        )


def verify_dev(ev, cfg, api, model, mode, first, day, runtime):
    """So sánh toàn bộ top-N theo thứ tự, điểm demo và metric, loại thời gian đo."""
    started = perf_counter()
    if cfg["seed"] != 42 or runtime.split != "dev":
        raise ValueError("Kiểm tra tái lập cần mẫu dev và seed=42")
    users = np.sort(ev.user_idx.unique())
    demos = sorted(first.demo[day])
    kwargs = {"demo_users": demos, "mode": mode, "api": api}
    again = run_replay(ev, model, cfg, users, **kwargs)
    if first.rank_digests != again.rank_digests or first.demo != again.demo:
        raise AssertionError("Hai lần chạy cùng seed cho thứ hạng hoặc điểm khác nhau")
    pd.testing.assert_frame_equal(first.metrics, again.metrics, check_exact=True)
    del again

    # Cố định tập người dùng, chỉ thêm một bài chắc chắn chưa từng có vào T+1.
    # Không thay đổi file Parquet hay chọn lại nhóm demo dựa trên sự kiện giả.
    base = ev.loc[:, ["user_idx", "track_idx", "day_index"]].copy()
    new_track = int(base.track_idx.max()) + 1
    user = int(demos[0] if demos else users[0])
    extra = pd.DataFrame({"user_idx": [user], "track_idx": [new_track], "day_index": [day + 1]})
    for col in base:
        if pd.api.types.is_unsigned_integer_dtype(base[col]):
            base[col] = base[col].astype("int64")
    changed = pd.concat([base, extra], ignore_index=True)
    width = cfg["eval"]["W"]
    expected_new, expected_fam = api.build_targets(base, day, W=width)
    if new_track in expected_new.get(user, set()):
        raise AssertionError("Mã bài kiểm tra đã có trong targets")
    expected_new.setdefault(user, set()).add(new_track)
    if api.build_targets(changed, day, W=width) != (expected_new, expected_fam):
        raise AssertionError("Chèn sự kiện không tạo đúng một target mới ở T+1")
    altered = run_replay(changed, model, cfg, users, T_end=day, **kwargs)
    for t, digest in altered.rank_digests.items():
        if digest != first.rank_digests[t] or altered.demo[t] != first.demo[t]:
            raise AssertionError(f"Rò rỉ tương lai ở {model}/{mode} ngày {t}")
    elapsed = perf_counter() - started
    runtime.check_s += elapsed
    message = (
        f"PASS reproducibility seed=42 days={len(first.rank_digests)} users={len(users)} "
        f"model={model} mode={mode} | PASS leakage T={day} injected_day={day + 1} "
        f"new_targets_delta=1 fam_targets_delta=0 sha256={first.rank_digests[day]} "
        f"checks_s={elapsed:.6f}"
    )
    LOG.info(message)
    runtime.write(message)
