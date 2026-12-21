"""Chấm điểm replay test đã khóa (Giai đoạn 3). Chỉ đọc gợi ý của D, không huấn luyện lại.

Đầu vào: thư mục một lần chạy của D, mặc định lần mới nhất có SUCCESS trong
``outputs/test_replay/attempt_*`` (gồm ``protocol.json``, ``recommendations/``, ``metrics_by_seed.csv``).

Đầu ra (``experiments/results/``):
    test_results.csv   chỉ số mỗi mô hình, nhóm, K: giá trị, khoảng tin cậy bootstrap, độ lệch giữa seed
    test_paired.csv    so sánh cặp theo người dùng đã ghi trong giao thức
    cohort_test.json   số người và SHA-256 của tập người dùng từng nhóm, từng ngày

Chấm lại chỉ khi có lỗi kỹ thuật: cần ``--retry-reason`` và phải ghi thêm dòng trong decision_log.

Ví dụ:
    python scripts/10_score_test.py
    python scripts/10_score_test.py --run-dir outputs/test_replay/attempt_001
    python scripts/10_score_test.py --run-dir outputs/validation/<run_id>   # thử trên validation
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402
from src.common.io import load_events, load_id_maps  # noqa: E402
from src.eval.evaluate import append_results_csv  # noqa: E402
from src.eval.experiments import item_popularity_share  # noqa: E402
from src.eval.targets import build_targets  # noqa: E402
from src.eval.test_scoring import MODEL_GROUPS, score_run, summarize  # noqa: E402

LOG = logging.getLogger("score_test")


def latest_run(outputs: Path) -> Path:
    runs = sorted((outputs / "test_replay").glob("attempt_*"))
    done = [r for r in runs if (r / "SUCCESS").exists()]
    if not done:
        raise FileNotFoundError(f"Chưa có lần chạy test hoàn tất trong {outputs / 'test_replay'}")
    return done[-1]


def run_settings(run_dir: Path, cfg: dict, args) -> tuple[list[str], list[int], list[int], str]:
    """Mô hình, seed, ngày lấy từ khóa của lần chạy (protocol.json), không lấy từ config hiện tại."""
    proto = run_dir / "protocol.json"
    if proto.exists():
        lock = json.loads(proto.read_text(encoding="utf-8"))["lock"]
        lo, hi = lock["T"]
        return list(lock["models"]), [int(s) for s in lock["seeds"]], list(range(lo, hi + 1)), "test"
    # Lần chạy validation: đọc cấu trúc thư mục recommendations/seed<s>/<model>/T<day>.npz.
    rec = run_dir / "recommendations"
    seed_dirs = sorted(rec.glob("seed*"))
    seeds = [int(d.name[4:]) for d in seed_dirs]
    models = args.models or sorted(d.name for d in seed_dirs[0].iterdir() if d.is_dir())
    days = sorted(int(f.stem[1:]) for f in (seed_dirs[0] / models[0]).glob("T*.npz"))
    run = run_dir / "run.json"
    split = json.loads(run.read_text(encoding="utf-8")).get("split", "val") if run.exists() else "val"
    return models, seeds, days, str(split)


def config_ids(lock: dict | None) -> dict[str, str]:
    """config_id trong results.csv, khớp tên đã dùng trên validation."""
    if not lock:
        return {}
    m = lock["model"]
    als = f"als_{m['mode']}_f{m['f']}_lam{m['lam']:g}_a{m['alpha']:g}_tau{m['tau']:g}_eps{m['eps']:g}_it{m['n_iter']}"
    return {
        "random": "random", "recent_popularity": f"pop_{lock['popularity_days']}d",
        "pure_repeat": f"repeat_tau{lock['repeat_tau']:g}", "als": als,
        "als_rerank": f"{als}__rho{lock['rho']:g}", "item_knn": f"knn_recency_tau{lock['knn_tau']:g}",
    }


def to_results_rows(res: pd.DataFrame, ids: dict[str, str], T0: int) -> pd.DataFrame:
    """Dòng cho results.csv. seed = -1: trung bình các seed của giao thức; T = ngày replay đầu."""
    out = res[["model", "group", "K", "metric", "n_users", "value", "ci_low", "ci_high"]].copy()
    out["config_id"] = out["model"].map(lambda m: ids.get(m, m))
    out["seed"] = -1
    out["split"] = "test"
    out["T"] = T0
    return out


def check_against_replay(run_dir: Path, scored, seeds) -> float:
    """So trung bình từng ngày của seed đầu với metrics_by_seed.csv của D (cùng định nghĩa)."""
    path = run_dir / "metrics_by_seed.csv"
    per_seed = run_dir / "recommendations" / f"seed{seeds[0]}" / "metrics_by_day.csv"
    if path.exists():
        theirs = pd.read_csv(path)
    elif per_seed.exists():
        theirs = pd.read_csv(per_seed).assign(seed=seeds[0])
    else:
        LOG.warning("Không có số theo ngày của D, bỏ qua đối chiếu")
        return float("nan")
    worst = 0.0
    for g in ("new", "fam"):
        if g not in scored:
            continue
        gv = scored[g]
        for (model, metric, k, seed), arr in gv.per_seed.items():
            if seed != seeds[0] or not metric.startswith(("Recall", "NDCG")):
                continue
            ours = np.nanmean(arr, axis=0)
            part = theirs[(theirs["model"] == model) & (theirs["group"] == g)
                          & (theirs["metric"] == metric) & (theirs["seed"] == seed)]
            if part.empty:
                continue
            ref = part.set_index("T")["value"].reindex(gv.days).to_numpy(dtype=float)
            worst = max(worst, float(np.nanmax(np.abs(ours - ref))))
    LOG.info("Lệch lớn nhất so với metrics_by_seed.csv của D: %.2e", worst)
    return worst


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Chấm điểm replay test đã khóa")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=ROOT / "experiments" / "results")
    p.add_argument("--models", nargs="+", default=None, help="Chỉ dùng khi chạy thử trên validation")
    p.add_argument("--retry-reason", default=None, help="Lý do kỹ thuật khi chấm lại")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    run_dir = args.run_dir or latest_run(resolve_path(cfg["paths"]["outputs"]))
    models, seeds, days, split = run_settings(run_dir, cfg, args)
    unknown = set(models) - set(MODEL_GROUPS)
    if unknown:
        raise ValueError(f"Mô hình không có trong giao thức chấm: {sorted(unknown)}")
    tag = "test" if split == "test" else f"{split}_replay"
    out_res = args.out_dir / f"{tag}_results.csv"
    if split == "test" and out_res.exists() and not args.retry_reason:
        raise RuntimeError(f"{out_res.name} đã có. Chỉ chấm lại khi lỗi kỹ thuật: thêm --retry-reason "
                           "và ghi vào decision_log.")
    LOG.info("Chấm %s | split=%s models=%s seeds=%s T=%d..%d", run_dir, split, models, seeds,
             days[0], days[-1])

    W, K_list = int(cfg["eval"]["W"]), [int(k) for k in cfg["eval"]["K_list"]]
    n_items = int(load_id_maps()["n_items"])
    events = load_events("all") if split == "test" else pd.concat(
        [load_events("train"), load_events("val")], ignore_index=True)
    # Đáp án và độ phổ biến chỉ phụ thuộc tập (người, bài, ngày): bỏ lượt nghe trùng cho nhanh.
    events = events.drop_duplicates(["user_idx", "track_idx", "day_index"], ignore_index=True)
    LOG.info("Sự kiện (người, bài, ngày) không trùng: %d", len(events))
    pop_cache: dict[int, np.ndarray] = {}

    def item_pop(T: int) -> np.ndarray:
        if T not in pop_cache:
            pop_cache[T] = item_popularity_share(events, T, n_items)
        return pop_cache[T]

    scored, cohort = score_run(run_dir, events, models=models, seeds=seeds, days=days, W=W,
                               K_list=K_list, n_items=n_items, build_targets=build_targets,
                               item_pop=item_pop)
    worst = check_against_replay(run_dir, scored, seeds)
    res, paired = summarize(scored, seeds, n_boot=int(cfg["eval"]["n_boot"]), boot_seed=int(cfg["seed"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_res, index=False)
    paired.to_csv(args.out_dir / f"{tag}_paired.csv", index=False)
    meta = {"run_dir": str(run_dir), "scored_at": datetime.now().isoformat(timespec="seconds"),
            "retry_reason": args.retry_reason, "models": models, "seeds": seeds,
            "T": [days[0], days[-1]], "W": W, "max_abs_diff_vs_replay": worst, "cohort": cohort}
    (args.out_dir / f"cohort_{tag}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                    encoding="utf-8")
    if split == "test":
        lock = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))["lock"]
        path = args.out_dir / "results.csv"
        old = pd.read_csv(path) if path.exists() else pd.DataFrame()
        if not old.empty and (old["split"] == "test").any():
            if not args.retry_reason:
                raise RuntimeError("results.csv đã có dòng test")
            old[old["split"] != "test"].to_csv(path, index=False)  # chấm lại: thay dòng cũ
        append_results_csv(to_results_rows(res, config_ids(lock), days[0]), path)
        LOG.info("Đã thêm %d dòng test vào %s", len(res), path)
    main_rows = res[(res["K"] == 20) & (res["metric"] == "NDCG@20")]
    LOG.info("NDCG@20:\n%s", main_rows[["group", "model", "value", "ci_low", "ci_high", "seed_std",
                                         "n_users"]].to_string(index=False))
    LOG.info("Đã ghi %s.%s", out_res, " Nhớ ghi lần chấm này vào docs/decision_log.md." if split == "test" else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
