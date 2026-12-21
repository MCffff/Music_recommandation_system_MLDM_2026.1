"""Tính điểm trực tiếp cho một người dùng với checkpoint của đúng lần xuất demo."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common.config import resolve_path
from src.common.io import load_events
from src.pipeline.ranking import ALS, check_steps, demo_rows, predict
from src.pipeline.replay import _pad, _recommend, get_backend
from src.pipeline.replay_audit import MAIN_SPLITS


@threadpool_limits.wrap(limits=1, user_api="blas")
def live_day(cfg, manifest, user, day, model, mode):
    """Không train lại khi bấm nút. Chỉ đọc lịch sử đến T và checkpoint gần nhất <= T."""
    started = last = perf_counter()
    times = {}

    def step(name):
        nonlocal last
        now = perf_counter()
        times[name] = (now - last) * 1000
        last = now

    start, split = manifest["start"], manifest["split"]
    if not start <= day <= manifest["end"] or split not in ("dev", "main", "test"):
        raise ValueError("Ngày hoặc mẫu ngoài phạm vi trình diễn")
    if mode not in ("binary", "freq", "freq_recency") or mode not in manifest["modes"]:
        raise ValueError("Mode chưa có trong lần chạy này")
    if model not in manifest["models"] or model not in ("als", "als_rerank", "popularity"):
        raise ValueError("Chưa xuất mô hình này")
    cfg = deepcopy(cfg)
    params = manifest["parameters"]
    opts = cfg["model"] = params["model"]
    a = params.get("a", params.get("rerank_a"))
    cfg["rerank"].update(
        rho=params["rho"],
        a=a,
        mode=params.get("rerank_mode", "personalized" if a is not None else "fixed"),
        prior=params.get("rerank_prior", 0.5355),
    )
    # Bản demo một mô hình của A đặt tên danh sách trộn là "als".
    if split != "test" and model == "als" and "rerank_mode" in params:
        model = "als_rerank"
    cfg["replay"]["repeat_tau"] = params.get("repeat_tau", 14.0)
    cfg["replay"]["strict_contracts"] = split == "test" or cfg["replay"]["strict_contracts"]
    cfg["eval"]["N"] = params["N"]
    cfg["replay"]["popularity_days"] = params["popularity_days"]
    cfg["replay"]["score_memory_mb"] = params.get(
        "score_memory_mb", cfg["replay"]["score_memory_mb"]
    )
    loader = partial(load_events, processed_dir=resolve_path(cfg["paths"]["processed"]))
    api = get_backend(strict=cfg["replay"].get("strict_contracts", False), load_events=loader)
    if list(api.reference_functions) != manifest["references"] or any(
        ref != "src.rec.rerank.rerank" for ref in api.reference_functions
    ):
        raise RuntimeError("Các hàm đã thay đổi. Xuất lại demo để dùng cùng phiên bản.")
    X = Y = C = None
    anchor = start
    if model in ALS:
        if not manifest["live_cache"]:
            raise FileNotFoundError(
                "Chưa lưu checkpoint trực tiếp. Chạy script 06 với --live-cache."
            )
        if manifest["retrain"]:
            interval = opts["retrain_interval"]
            anchor += ((day - start) // interval) * interval
        path = resolve_path(cfg["paths"]["outputs"]) / "live" / split / f"{mode}_{anchor}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu {path.name}. Xuất lại với --live-cache.")
        with np.load(path, allow_pickle=False) as raw:
            if (raw["run_id"].item(), raw["day"].item(), raw["mode"].item()) != (
                manifest["run_id"],
                anchor,
                mode,
            ):
                raise ValueError("Checkpoint không khớp bộ demo hiện tại")
            X, Y = raw["X"], raw["Y"]
        step(f"Nạp checkpoint T={anchor}")

    frames = []
    for name in ("dev",) if split == "dev" else MAIN_SPLITS:
        if name == "test" and day <= cfg["time"]["val_end"]:
            continue
        frame = api.load_events(name)
        frames.append(frame.loc[frame.day_index <= day, ["user_idx", "track_idx", "day_index"]])
        del frame
    history = pd.concat(frames, ignore_index=True)
    del frames
    if history.empty:
        raise ValueError("Thiếu lịch sử đến ngày đã chọn")
    n_users = max(int(history.user_idx.max()) + 1, user + 1)
    n_items = int(history.track_idx.max()) + 1
    users = np.array([user], dtype=np.int64)
    step("Đọc và lọc lịch sử")
    if model in ALS:
        n_users, n_items = max(n_users, len(X)), max(n_items, len(Y))
        X, Y = _pad(X, n_users), _pad(Y, n_items)
        users = np.union1d(history.user_idx.unique().astype(np.int64), users)
        mine = history.loc[history.user_idx == user]
        # Replay chỉ fold-in khi có lượt nghe. Nếu hôm nay không hoạt động,
        # dựng lại vector ở ngày hoạt động cuối cùng sau lần train gần nhất.
        active_day = int(mine.day_index.max()) if len(mine) else anchor
        args = (mode, opts["alpha"], opts["tau"], opts["eps"], n_users, n_items)
        C = api.compute_confidence(history, day, *args).tocsr()
        C.sum_duplicates()
        C.eliminate_zeros()
        C.sort_indices()
        weights = C
        if anchor < active_day < day:
            weights = api.compute_confidence(mine, active_day, *args).tocsr()
        step("Tính confidence")
        if active_day > anchor:
            a, b = weights.indptr[user : user + 2]
            X[user] = api.fold_in(
                Y, weights.indices[a:b], weights.data[a:b], opts["lam"], YtY=Y.T @ Y
            )
            step(f"Fold-in T={active_day}")
    if api.reference_functions:
        _, demo = _recommend(
            users, {user}, history, day, n_users, n_items, cfg, api, X, Y, C, focus_user=user
        )
    else:
        check_steps(api, [model], cfg)
        if split == "test":
            users = np.arange(manifest["shape"][0], dtype=np.int64)
        ranked, _ = predict(
            history,
            day,
            users,
            [model],
            cfg,
            api,
            (n_users, n_items),
            X=X,
            Y=Y,
            C=C,
            focus_user=user,
        )
        heard = set(history.loc[history.user_idx == user, "track_idx"])
        demo = {user: demo_rows(ranked[model], int(np.searchsorted(users, user)), heard)}
    step("Tính điểm và xếp hạng")
    times["Tổng"] = (perf_counter() - started) * 1000
    return demo[user], times
