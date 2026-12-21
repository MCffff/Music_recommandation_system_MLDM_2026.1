"""Đọc lại đầu ra đã khóa. Không huấn luyện, không chạy replay, không mở events_test."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import file_digest
from itertools import product
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import REPO_ROOT, load_config, resolve_path
from src.pipeline.final_run import summarize
from src.pipeline.handoff import read_day
from src.pipeline.ranking import demo_rows


def verify(output):
    manifest = json.loads((output / "demo_manifest.json").read_text(encoding="utf-8"))
    if manifest["split"] != "test" or manifest["references"] or manifest["seeds"] != [42, 43, 44]:
        raise ValueError("Không phải bộ demo test đã khóa")
    for name in ("demo_recs.json", "demo_history.parquet", "metrics_by_day.csv"):
        with (output / name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != manifest["sha256"][name]:
                raise ValueError(f"Sai SHA-256 ở {name}")
    (run,) = [
        p.parent
        for p in (output / "test_replay").glob("attempt_*/SUCCESS")
        if p.read_text(encoding="utf-8") == manifest["run_id"]
    ]
    index = pd.read_csv(run / "recommendations.csv")
    days = range(162, 178)
    expected = set(product(manifest["seeds"], manifest["models"], days))
    found = set(zip(index.seed, index.model, index["T"]))
    if expected != found or len(index) != len(expected):
        raise ValueError("Thiếu hoặc trùng tổ hợp seed, mô hình, ngày")
    samples = json.loads((output / "demo_recs.json").read_text(encoding="utf-8"))
    history = pd.read_parquet(output / "demo_history.parquet")
    if not 20 <= len(samples) <= 50 or set(map(int, samples)) != set(history.user_idx):
        raise ValueError("Sai tập demo")
    expected_users = np.load(run / "users.npy", allow_pickle=False)
    if not np.array_equal(expected_users, np.arange(manifest["shape"][0])):
        raise ValueError("Thiếu người dùng")
    heard = {
        t: history.loc[history.day_index <= t].groupby("user_idx").track_idx.agg(set).to_dict()
        for t in days
    }
    for row in index.itertuples(index=False):
        rel = Path("recommendations") / f"seed{row.seed}" / row.model / f"T{row.T}.npz"
        if row.file != rel.as_posix():
            raise ValueError("Đường dẫn không khớp chỉ mục")
        users, groups, meta = read_day(run / rel, expected=(row.seed, row.model, row.T))
        if meta["digest"] != row.rank_sha256 or not np.array_equal(users, expected_users):
            raise ValueError(f"Sai hash hoặc tập người dùng ở {row.file}")
        required = {
            "als_rerank": {"mixed"},
            "pure_repeat": {"fam"},
            "recent_popularity": {"new"},
            "item_knn": {"new"},
        }.get(row.model, {"new", "fam"})
        if set(groups) != required or any(
            a.shape[1] != 20 or np.any(a >= manifest["shape"][1]) for a in groups.values()
        ):
            raise ValueError(f"Sai nhóm hoặc kích thước ở {row.file}")
        if "mixed" in groups and (groups["mixed"] < 0).any():
            raise ValueError("Rerank thiếu bài")
        if row.seed == manifest["seed"]:
            for uid, slots in samples.items():
                u = int(uid)
                if (
                    demo_rows(groups, u, heard[row.T].get(u, set()))
                    != slots[str(row.T)][row.model][manifest["primary"]]
                ):
                    raise ValueError(f"Demo lệch danh sách của C ở {row.file}")
    detail = pd.read_csv(run / "metrics_by_seed.csv")
    valid_metrics = {f"{m}@{k}" for m in ("Recall", "NDCG") for k in (10, 20)}
    actual_keys = set(zip(detail.seed, detail.model, detail["T"], detail.group, detail.metric))
    required_keys = {
        (seed, model, day, group, metric)
        for seed, model, day in expected
        for group in {
            "pure_repeat": ("fam",),
            "recent_popularity": ("new",),
            "item_knn": ("new",),
        }.get(model, ("new", "fam"))
        for metric in valid_metrics
    }
    if actual_keys != required_keys:
        raise ValueError("Thiếu chỉ số theo ngày")
    pd.testing.assert_frame_equal(
        summarize(detail),
        pd.read_csv(output / "metrics_by_day.csv"),
        check_dtype=False,
        atol=1e-10,
        rtol=1e-10,
    )
    print(
        f"PASS {len(index)} tệp, {len(samples)} người demo, {len(days)} ngày, đủ seed và khớp hash."
    )
    return run, manifest, index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip", action="store_true", help="Xuất ZIP cho C dưới outputs, không gửi tự động"
    )
    parser.add_argument(
        "--ui", action="store_true", help="Thử mọi cặp ngày/mô hình bằng Streamlit AppTest"
    )
    args = parser.parse_args()
    output = resolve_path(load_config()["paths"]["outputs"])
    run, manifest, index = verify(output)
    if args.ui:
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(REPO_ROOT / "src/app/streamlit_app.py"), default_timeout=60
        ).run()
        if app.exception or app.error:
            raise RuntimeError(f"Không nạp được giao diện: {app.error} {app.exception}")
        for model in manifest["models"]:
            app.selectbox[1].set_value(model)
            for T in range(162, 178):
                app.slider[0].set_value(T).run()
                if (
                    app.exception
                    or app.error
                    or app.slider[0].value != T
                    or app.selectbox[1].value != model
                ):
                    raise RuntimeError(f"Demo lỗi ở {model}, T={T}")
            print(f"PASS Streamlit {model}, T=162..177")
    if args.zip:
        dest = output / f"for_C_{manifest['run_id']}.zip"
        with ZipFile(dest, "x", compression=ZIP_STORED, allowZip64=True) as z:
            for name in [
                "protocol.json",
                "run.json",
                "recommendations.csv",
                "metrics_by_seed.csv",
                "metrics_by_day.csv",
                "means_by_seed.csv",
                "summary_across_seeds.csv",
                "users.npy",
                "SUCCESS",
                *index.file,
            ]:
                z.write(run / name, name)
        print(dest)


if __name__ == "__main__":
    main()
