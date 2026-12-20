"""Phân tích lỗi (4.10): chỉ số theo mức hoạt động, theo độ phổ biến của bài, và người dùng mẫu.

Chạy trên validation (train ngày 1..T, đáp án ngày T+1..T+7), giống 05. Luôn có ba baseline;
thêm `--als` để huấn luyện và đưa ALS vào cùng các bảng (mất vài chục phút trên mẫu chính).

Đầu ra (trong outputs/):
    tables/error_activity_<split>_T<T>.csv|md     chỉ số theo tứ phân vị số lượt nghe
    tables/error_popularity_<split>_T<T>.csv|md   gợi ý và đáp án rơi vào nhóm bài nào
    examples_<split>_T<T>.md                      người dùng mẫu: lịch sử, gợi ý, bài thực nghe

Ví dụ:
    python scripts/08_error_analysis.py                  # ba baseline
    python scripts/08_error_analysis.py --als            # thêm ALS với cấu hình trong config.yaml
    python scripts/08_error_analysis.py --als --als-mode freq --alpha 5
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402
from src.common.io import load_events, load_id_maps  # noqa: E402
from src.eval.error_analysis import (  # noqa: E402
    QUARTILES,
    activity_quartiles,
    example_markdown,
    metrics_by_quartile,
    popularity_buckets,
    popularity_profile,
    quartile_ranges,
    recent_history,
    sample_users,
    user_activity,
)
from src.eval.experiments import ALSConfig, train_and_recommend  # noqa: E402
from src.eval.targets import build_targets, get_eval_cohorts  # noqa: E402
from src.models.baselines import (  # noqa: E402
    popularity_scores,
    recommend_popularity,
    recommend_random,
    recommend_repeat,
)

LOG = logging.getLogger("error_analysis")
GROUP_NAMES = {"new": "Bài mới", "fam": "Bài quen"}
MODEL_NAMES = {"random": "Ngẫu nhiên", "recent_popularity": "Phổ biến 30 ngày",
               "pure_repeat": "Nghe lặp", "als": "ALS"}


def fmt_ci(v: float, lo: float, hi: float, d: int = 4) -> str:
    if pd.isna(v):
        return "–"
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def to_markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, md: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    (out_dir / f"{name}.md").write_text(to_markdown(md), encoding="utf-8")
    LOG.info("Bảng %s", name)


# --------------------------------------------------------------------------- setup


def load_validation(args: argparse.Namespace, cfg: dict) -> tuple[pd.DataFrame, int, int]:
    processed = args.processed_dir or resolve_path(cfg["paths"]["processed"])
    splits = ("dev",) if args.dev else ("train", "val")
    events = pd.concat([load_events(s, processed_dir=processed) for s in splits], ignore_index=True)
    W = int(cfg["eval"]["W"])
    if args.T + W > int(cfg["time"]["val_end"]):
        raise SystemExit(f"T + W = {args.T + W} vượt val_end: script 08 chỉ dùng validation.")
    events = events.loc[events["day_index"] <= args.T + W]
    try:
        maps = load_id_maps(processed)
        return events, int(maps["n_users"]), int(maps["n_items"])
    except (FileNotFoundError, KeyError):
        return events, int(events["user_idx"].max()) + 1, int(events["track_idx"].max()) + 1


def als_config(args: argparse.Namespace, cfg: dict) -> ALSConfig:
    params = dict(cfg["model"])
    for key, value in (("mode", args.als_mode), ("f", args.f), ("lam", args.lam),
                       ("alpha", args.alpha), ("tau", args.tau), ("n_iter", args.n_iter)):
        if value is not None:
            params[key] = value
    return ALSConfig.from_mapping(params)


def make_recs(args, cfg, events, n_users, n_items, cohorts, catalog, popular, seed):
    """{model: {group: {user: [track, ...]}}} cho các mô hình cần phân tích."""
    T, N = args.T, int(cfg["eval"]["N"])
    pop_days = int(cfg["replay"]["popularity_days"])
    models = {
        "random": {g: recommend_random(events, T, cohorts[g], n_items, topn=N, base_seed=seed,
                                       valid_items=catalog, group=g) for g in ("new", "fam")},
        "recent_popularity": {"new": recommend_popularity(events, T, cohorts["new"], n_items, topn=N,
                                                          days=pop_days, group="new")},
        "pure_repeat": {"fam": recommend_repeat(events, T, cohorts["fam"], tau=float(cfg["model"]["tau"]),
                                                n_users=n_users, n_items=n_items, topn=N)},
    }
    if args.als:
        als_cfg = als_config(args, cfg)
        LOG.info("Huấn luyện ALS %s", als_cfg.config_id)
        recs, _ = train_and_recommend(events, T, als_cfg, seed, n_users, n_items,
                                      cohorts["new"], cohorts["fam"], catalog, popular, N,
                                      n_workers=args.workers)
        models["als"] = recs
    return models


# --------------------------------------------------------------------------- main


def run(args: argparse.Namespace, cfg: dict) -> list[str]:
    T, W = args.T, int(cfg["eval"]["W"])
    K = max(int(k) for k in cfg["eval"]["K_list"])
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    n_boot = args.n_boot if args.n_boot is not None else int(cfg["eval"]["n_boot"])
    split = "dev_val" if args.dev else "val"
    tag = f"{split}_T{T}"
    out_dir = args.out_dir

    events, n_users, n_items = load_validation(args, cfg)
    targets = dict(zip(("new", "fam"), build_targets(events, T, W=W)))
    cohorts = get_eval_cohorts(targets["new"], targets["fam"])
    hist = events.loc[events["day_index"] <= T]
    catalog = np.unique(hist["track_idx"].to_numpy(dtype=np.int64))
    pop = popularity_scores(events, T, n_items, days=int(cfg["replay"]["popularity_days"]))
    popular = [int(i) for i in catalog[np.lexsort((catalog, -pop[catalog]))][: int(cfg["eval"]["N"])]]

    activity = user_activity(events, T, n_users)
    bucket = popularity_buckets(events, T, n_items, catalog)
    models = make_recs(args, cfg, events, n_users, n_items, cohorts, catalog, popular, seed)

    # Tứ phân vị tính một lần trên cả tập đánh giá, để mọi mô hình và cả hai nhóm dùng chung.
    quart_all = activity_quartiles(activity, cohorts["all"])
    ranges = quartile_ranges(activity, quart_all)
    LOG.info("Số lượt nghe mỗi tứ phân vị:\n%s", ranges.to_string(index=False))

    act_rows, pop_rows = [], []
    for model, by_group in models.items():
        for group, recs in by_group.items():
            q = quart_all.loc[quart_all.index.intersection(list(targets[group]))]
            t = metrics_by_quartile(recs, targets[group], q, K, n_boot=n_boot, seed=seed)
            act_rows.append(t.assign(model=model, group=group, K=K))
            prof = popularity_profile(recs, targets[group], bucket, K)
            pop_rows.append(prof.assign(model=model, group=group, K=K))
    activity_df = pd.concat(act_rows, ignore_index=True)
    popularity_df = pd.concat(pop_rows, ignore_index=True)

    # Bảng markdown: mỗi nhóm một khối, hàng = tứ phân vị, cột = mô hình.
    main = f"NDCG@{K}"
    md_rows = []
    for group in GROUP_NAMES:
        part = activity_df[(activity_df["group"] == group) & (activity_df["metric"] == main)]
        for qn in QUARTILES:
            row = {"Nhóm": GROUP_NAMES[group], "Tứ phân vị": qn}
            r = ranges[ranges["quartile"] == qn].iloc[0]
            row["Lượt nghe/người"] = f"{int(r.min_plays)}–{int(r.max_plays)}"
            row["Số người"] = int(part[part["quartile"] == qn]["n_users"].max())
            for model in models:
                hit = part[(part["model"] == model) & (part["quartile"] == qn)]
                if hit.empty:
                    continue
                h = hit.iloc[0]
                row[f"{MODEL_NAMES[model]} ({main})"] = fmt_ci(h["value"], h["ci_low"], h["ci_high"])
            md_rows.append(row)
    save_table(activity_df, pd.DataFrame(md_rows), out_dir / "tables", f"error_activity_{tag}")

    pop_md = popularity_df.copy()
    pop_md["Mô hình"] = pop_md["model"].map(MODEL_NAMES)
    pop_md["Nhóm"] = pop_md["group"].map(GROUP_NAMES)
    for c in ("share_recs", "share_targets", "recall"):
        pop_md[c] = pop_md[c].map(lambda v: "–" if pd.isna(v) else f"{100 * v:.1f}%")
    pop_md = pop_md.rename(columns={"bucket": "Nhóm bài", "share_recs": "% gợi ý", "share_targets": "% đáp án",
                                    "n_targets": "Số đáp án", "recall": f"Recall@{K} theo nhóm bài"})
    cols = ["Nhóm", "Mô hình", "Nhóm bài", "% gợi ý", "% đáp án", "Số đáp án", f"Recall@{K} theo nhóm bài"]
    save_table(popularity_df, pop_md[cols], out_dir / "tables", f"error_popularity_{tag}")

    # Người dùng mẫu: ngẫu nhiên có phân tầng theo tứ phân vị, không chọn theo kết quả.
    chosen = sample_users(quart_all, args.n_examples, seed=seed)
    parts = [f"# Người dùng mẫu ({tag})", "",
             "Chọn ngẫu nhiên, mỗi tứ phân vị hoạt động một người trước, không chọn theo kết quả. "
             "Dữ liệu không có tên bài nên chỉ ghi mã bài (`track_idx`).", ""]
    for u in chosen:
        group = "new" if u in targets["new"] else "fam"
        recs_u = {MODEL_NAMES[m]: by_group[group].get(u, []) for m, by_group in models.items()
                  if group in by_group}
        parts.append(example_markdown(u, group, quart_all.loc[u], int(activity[u]),
                                      recent_history(events, u, T), recs_u,
                                      targets[group][u], bucket))
    path = out_dir / f"examples_{tag}.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    LOG.info("Người dùng mẫu: %s", path)
    return [f"error_activity_{tag}", f"error_popularity_{tag}", f"examples_{tag}"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phân tích lỗi trên validation")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--processed-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--dev", action="store_true", help="Dùng events_dev.parquet (ghi là dev_val)")
    p.add_argument("--T", type=int, default=None, help="Mặc định time.train_end (140)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--n-boot", type=int, default=None)
    p.add_argument("--n-examples", type=int, default=5)
    p.add_argument("--als", action="store_true", help="Huấn luyện ALS và đưa vào phân tích")
    p.add_argument("--als-mode", choices=["binary", "freq", "freq_recency"], default=None)
    p.add_argument("--f", type=int, default=None)
    p.add_argument("--lam", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--n-iter", type=int, default=None)
    p.add_argument("--workers", type=int, default=1, help="Số tiến trình song song khi huấn luyện ALS")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # log tiếng Việt trên console Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    if args.workers > 1:  # mỗi tiến trình một luồng BLAS, tránh hết bộ nhớ ảo trên Windows
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(var, "1")
    cfg = load_config(args.config)
    if args.T is None:
        args.T = int(cfg["time"]["train_end"])
    args.out_dir = args.out_dir or resolve_path(cfg["paths"]["outputs"])
    run(args, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
