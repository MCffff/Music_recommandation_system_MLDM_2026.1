"""Bảng và hình cho báo cáo, đọc từ kết quả của script 03, 05 và 06.

Chỉ đọc kết quả có sẵn, không huấn luyện lại gì. Đầu vào nào chưa có thì bỏ qua
và ghi cảnh báo, nên có thể chạy lại bất cứ lúc nào khi có thêm kết quả.

Đầu vào (mặc định theo config.yaml):
    experiments/results/results.csv               chỉ số + CI (03, 05)
    experiments/results/ablation_<split>_T<T>.csv cấu hình tốt nhất mỗi chế độ (05 compare)
    experiments/results/paired_<split>_T<T>.csv   so sánh cặp (05 compare)
    experiments/results/seeds_<split>_T<T>.csv    nhiều seed (05 compare)
    experiments/results/learning_curves.csv       đường học (05 curves)
    outputs/metrics_by_day*.csv                   chỉ số theo ngày của replay (06)

Đầu ra:
    outputs/tables/*.csv, *.md    bảng định dạng sẵn "giá trị [CI thấp, CI cao]"
    outputs/figures/*.png         hình

Ví dụ:
    python scripts/07_make_report_assets.py                  # validation, T = 140
    python scripts/07_make_report_assets.py --split dev_val  # kết quả trên mẫu dev
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config, resolve_path  # noqa: E402
from src.eval.evaluate import load_results_csv  # noqa: E402
from src.eval.experiments import ALSConfig, expand_sensitivity  # noqa: E402

LOG = logging.getLogger("report_assets")

BASELINES = ["random", "recent_popularity", "pure_repeat"]
LABELS = {
    "random": "Ngẫu nhiên",
    "recent_popularity": "Phổ biến 30 ngày",
    "pure_repeat": "Nghe lặp",
    "als_binary": "ALS binary",
    "als_freq": "ALS freq",
    "als_freq_recency": "ALS freq+recency",
    "item_knn": "Item-kNN",
    "als_rerank": "ALS + rerank",
}
GROUPS = {"new": "Bài mới", "fam": "Bài quen", "all": "Tất cả (gộp)"}
METRICS = ["Recall", "NDCG", "HitRate", "Novelty", "Coverage"]
PARAM_NAMES = {"f": "f (số chiều)", "lam": "λ", "alpha": "α", "tau": "τ (ngày)"}

# Bảng màu mặc định (thứ tự cố định), nền trắng.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
NEUTRAL = "#9c9c9c"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


# --------------------------------------------------------------------------- định dạng


def _digits(metric: str) -> int:
    return 2 if metric.startswith("Novelty") else 4


def fmt_ci(value: float, lo: float, hi: float, digits: int = 4) -> str:
    """0.0564 [0.0550, 0.0577]; bỏ CI nếu thiếu."""
    if pd.isna(value):
        return "–"
    if pd.isna(lo) or pd.isna(hi):
        return f"{value:.{digits}f}"
    return f"{value:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def to_markdown(df: pd.DataFrame) -> str:
    """Bảng markdown đơn giản (không cần thêm thư viện tabulate)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"


def save_table(df: pd.DataFrame, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")  # mở đúng dấu trong Excel
    (out_dir / f"{name}.md").write_text(to_markdown(df), encoding="utf-8")
    LOG.info("Bảng %s (%d dòng)", name, len(df))


def run_label(model: str, config_id: str) -> str:
    if model == "als":
        for mode in ("freq_recency", "binary", "freq"):  # freq_recency trước freq
            if config_id.startswith(f"als_{mode}_"):
                return LABELS[f"als_{mode}"]
        return config_id
    return LABELS.get(model, model)


# --------------------------------------------------------------------------- bảng


def wide_metric_table(res: pd.DataFrame, K: int, label_col: str = "label") -> pd.DataFrame:
    """Một dòng mỗi (nhóm, mô hình); mỗi cột một chỉ số @K dạng "giá trị [CI]"."""
    sub = res[res["K"] == K]
    rows = []
    for (group, label), part in sub.groupby(["group", label_col], sort=False):
        row = {"Nhóm": GROUPS.get(group, group), "Mô hình": label,
               "Số người": int(part["n_users"].iloc[0])}
        for m in METRICS:
            hit = part[part["metric"] == f"{m}@{K}"]
            row[f"{m}@{K}"] = ("–" if hit.empty else
                              fmt_ci(*hit[["value", "ci_low", "ci_high"]].iloc[0], digits=_digits(m)))
        rows.append(row)
    return pd.DataFrame(rows)


def _order(df: pd.DataFrame, label_col: str = "label") -> pd.DataFrame:
    order = {name: i for i, name in enumerate(LABELS.values())}
    g = {"new": 0, "fam": 1, "all": 2}
    return df.sort_values(by=["group", label_col],
                          key=lambda s: s.map(g if s.name == "group" else order).fillna(99))


def paired_table(paired: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    sub = paired[paired["metric"].isin(metrics)].copy()
    rows = []
    for r in sub.itertuples(index=False):
        d = _digits(r.metric)
        rows.append({
            "Nhóm": GROUPS.get(r.group, r.group),
            "Chỉ số": r.metric,
            "A": run_label(r.model_a, r.config_a),
            "B": run_label(r.model_b, r.config_b),
            "TB A": f"{r.mean_a:.{d}f}",
            "TB B": f"{r.mean_b:.{d}f}",
            "A − B [CI 95%]": fmt_ci(r.mean_diff, r.ci_low, r.ci_high, digits=d),
            "Khác biệt rõ": "có" if bool(r.significant) else "không",
        })
    return pd.DataFrame(rows)


def seeds_table(seeds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in seeds.itertuples(index=False):
        d = _digits(r.metric)
        rows.append({
            "Nhóm": GROUPS.get(r.group, r.group),
            "Chỉ số": r.metric,
            "Cấu hình": r.config_id,
            "TB ± độ lệch": f"{r.mean:.{d}f} ± {r.std:.{d}f}",
            "Số seed": int(r.n_seeds),
        })
    return pd.DataFrame(rows)


def sensitivity_frame(res: pd.DataFrame, base: ALSConfig, grid: dict, metric: str) -> pd.DataFrame:
    """Với mỗi tham số: các cấu hình chỉ khác base ở tham số đó (kể cả base)."""
    configs = expand_sensitivity(base, grid)
    als = res[(res["model"] == "als") & (res["metric"] == metric)]
    rows = []
    for param in grid:
        for cfg in configs:
            diff = [k for k in ("f", "lam", "alpha", "tau") if getattr(cfg, k) != getattr(base, k)]
            if diff not in ([], [param]) or cfg.mode != base.mode:
                continue
            hit = als[als["config_id"] == cfg.config_id]
            for r in hit.itertuples(index=False):
                rows.append({"param": param, "x": float(getattr(cfg, param)), "is_base": not diff,
                             "config_id": cfg.config_id, "seed": r.seed, "group": r.group,
                             "metric": metric, "value": r.value, "ci_low": r.ci_low,
                             "ci_high": r.ci_high, "n_users": r.n_users})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Base có thể chạy nhiều seed: giữ seed nhỏ nhất cho khớp với các điểm khác.
    df = df.sort_values("seed").drop_duplicates(["param", "x", "group"])
    return df.sort_values(["param", "group", "x"]).reset_index(drop=True)


# --------------------------------------------------------------------------- hình


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _legend_below(fig: plt.Figure, handles, labels) -> None:
    ncol = min(4, len(labels))
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               frameon=False, fontsize=9)


def _save(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    LOG.info("Hình %s", name)


def bar_ci_figure(df: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    """Một khung mỗi nhóm (thang đo nhóm mới và quen rất khác nhau); thanh = mô hình, vạch = CI."""
    groups = [g for g in GROUPS if g in set(df["group"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.6), squeeze=False)
    for ax, group in zip(axes[0], groups):
        part = _order(df[(df["group"] == group) & (df["metric"] == metric)])
        x = np.arange(len(part))
        vals = part["value"].to_numpy(float)
        err = np.vstack([np.clip(vals - part["ci_low"].to_numpy(float), 0, None),
                         np.clip(part["ci_high"].to_numpy(float) - vals, 0, None)])
        colors = [NEUTRAL if m != "als" else SERIES[0] for m in part["model"]]
        ax.bar(x, vals, width=0.55, color=colors, edgecolor="white", linewidth=1.5)
        ax.errorbar(x, vals, yerr=np.nan_to_num(err), fmt="none", ecolor=TEXT, elinewidth=1, capsize=3)
        highs = part["ci_high"].fillna(part["value"]).to_numpy(float)
        top = np.nanmax(highs) if len(part) else 1
        for xi, v, h in zip(x, vals, highs):
            ax.text(xi, h + top * 0.02, f"{v:.4f}" if v < 0.01 else f"{v:.3f}", ha="center",
                    va="bottom", fontsize=8, color=TEXT)
        rotate = len(part) > 3
        ax.set_xticks(x, part["label"], rotation=20 if rotate else 0, ha="right" if rotate else "center")
        pad = max(0, 3 - len(part)) / 2  # ít thanh thì không để thanh quá to
        ax.set_xlim(-0.7 - pad, len(part) - 0.3 + pad)
        ax.set_ylim(0, top * 1.15 if top > 0 else 1)
        ax.set_title(GROUPS[group], fontsize=10, color=TEXT)
        ax.set_ylabel(metric, fontsize=9, color=TEXT_2)
        _style(ax)
    if (df["model"] == "als").any() and (df["model"] != "als").any():
        handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[0]), plt.Rectangle((0, 0), 1, 1, color=NEUTRAL)]
        _legend_below(fig, handles, ["ALS", "Baseline"])
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def sensitivity_figure(sens: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    params = list(dict.fromkeys(sens["param"]))
    groups = [g for g in GROUPS if g in set(sens["group"])]
    fig, axes = plt.subplots(len(groups), len(params), figsize=(3.2 * len(params), 2.8 * len(groups)),
                             squeeze=False, sharey="row")
    for i, group in enumerate(groups):
        for j, param in enumerate(params):
            ax = axes[i][j]
            part = sens[(sens["param"] == param) & (sens["group"] == group)]
            ax.fill_between(part["x"], part["ci_low"], part["ci_high"], color=SERIES[0], alpha=0.18,
                            linewidth=0)
            ax.plot(part["x"], part["value"], color=SERIES[0], linewidth=2, marker="o", markersize=6,
                    markeredgecolor="white", markeredgewidth=1.5)
            base = part[part["is_base"]]
            ax.plot(base["x"], base["value"], linestyle="none", marker="o", markersize=8,
                    markerfacecolor="white", markeredgecolor=SERIES[0], markeredgewidth=2)
            if param != "tau":
                ax.set_xscale("log")
            ax.set_xticks(part["x"].unique(), [f"{v:g}" for v in part["x"].unique()])
            ax.minorticks_off()
            if i == len(groups) - 1:
                ax.set_xlabel(PARAM_NAMES.get(param, param), fontsize=9, color=TEXT_2)
            if j == 0:
                ax.set_ylabel(f"{metric}\n{GROUPS[group]}", fontsize=9, color=TEXT_2)
            _style(ax)
    fig.suptitle(f"{title} (điểm rỗng = cấu hình gốc)", fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def learning_curve_figure(curves: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    configs = list(dict.fromkeys(curves["config_id"]))[: len(SERIES)]
    panels = [("J", None)] + [(metric, g) for g in GROUPS if g in set(curves["group"])]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.4), squeeze=False)
    for ax, (what, group) in zip(axes[0], panels):
        for color, cid in zip(SERIES, configs):
            c = curves[curves["config_id"] == cid]
            if group is None:
                line = c.drop_duplicates("iter")[["iter", "J"]]
                ax.plot(line["iter"], line["J"], color=color, linewidth=2, label=cid)
            else:
                line = c[(c["group"] == group) & (c["metric"] == what)]
                ax.plot(line["iter"], line["value"], color=color, linewidth=2, marker="o",
                        markersize=4, label=cid)
        ax.set_xlabel("Vòng lặp", fontsize=9, color=TEXT_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title("Hàm mục tiêu J" if group is None else f"{what}, {GROUPS[group]}",
                     fontsize=10, color=TEXT)
        _style(ax)
    _legend_below(fig, *axes[0][0].get_legend_handles_labels())
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def replay_figure(by_day: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    groups = [g for g in GROUPS if g in set(by_day["group"])]
    models = list(dict.fromkeys(by_day["model"]))[: len(SERIES)]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.2 * len(groups), 3.4), squeeze=False)
    for ax, group in zip(axes[0], groups):
        for color, model in zip(SERIES, models):
            line = by_day[(by_day["model"] == model) & (by_day["group"] == group)
                          & (by_day["metric"] == metric)].sort_values("T")
            ax.plot(line["T"], line["value"], color=color, linewidth=2, marker="o", markersize=4,
                    label=model)
        ax.set_xlabel("Ngày T", fontsize=9, color=TEXT_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(metric, fontsize=9, color=TEXT_2)
        ax.set_title(GROUPS[group], fontsize=10, color=TEXT)
        _style(ax)
    _legend_below(fig, *axes[0][0].get_legend_handles_labels())
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


# Màu theo mô hình, giữ nguyên giữa các khung; baseline màu xám, phân biệt bằng nét và nhãn cuối đường.
TEST_STYLE = {
    "als": (SERIES[0], "-"), "als_rerank": (SERIES[1], "-"), "item_knn": (SERIES[2], "-"),
    "recent_popularity": (NEUTRAL, "--"), "pure_repeat": (NEUTRAL, "--"), "random": (NEUTRAL, ":"),
}


def test_by_day_figure(by_day: pd.DataFrame, metric: str, title: str) -> plt.Figure:
    """Chỉ số theo ngày replay test (trung bình các seed), mỗi nhóm một khung, nhãn ở cuối đường."""
    groups = [g for g in ("new", "fam") if g in set(by_day["group"])]
    fig, axes = plt.subplots(1, len(groups), figsize=(5.6 * len(groups), 3.6), squeeze=False)
    for ax, group in zip(axes[0], groups):
        part = by_day[(by_day["group"] == group) & (by_day["metric"] == metric)]
        for model, (color, ls) in TEST_STYLE.items():
            line = part[part["model"] == model].groupby("T")["value"].mean()
            if line.empty or (group == "new" and model == "random"):
                continue
            ax.plot(line.index, line.values, color=color, linestyle=ls, linewidth=2,
                    marker="o" if ls == "-" else None, markersize=3.5)
            ax.annotate(LABELS.get(model, model), (line.index[-1], line.values[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.set_xlabel("Ngày T", fontsize=9, color=TEXT_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(metric, fontsize=9, color=TEXT_2)
        ax.set_title(GROUPS[group], fontsize=10, color=TEXT)
        ax.margins(x=0.22)
        _style(ax)
    fig.suptitle(title, fontsize=11, color=TEXT)
    fig.tight_layout()
    return fig


def test_seed_table(res: pd.DataFrame, K: int) -> pd.DataFrame:
    """Recall, NDCG @K: giá trị [CI] và ± độ lệch giữa seed (chỉ mô hình có seed)."""
    rows = []
    for r in _order(res[res["metric"].isin([f"Recall@{K}", f"NDCG@{K}"])]).itertuples(index=False):
        rows.append({"Nhóm": GROUPS.get(r.group, r.group), "Mô hình": r.label, "Chỉ số": r.metric,
                     "Giá trị [CI 95%]": fmt_ci(r.value, r.ci_low, r.ci_high),
                     "± độ lệch 3 seed": f"{r.seed_std:.4f}", "Số người": int(r.n_users)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- đọc đầu vào


def _read_csv(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        LOG.warning("Chưa có %s, bỏ qua", path)
        return None
    return pd.read_csv(path, encoding="utf-8")


def load_replay_metrics(outputs: Path, primary_mode: str) -> pd.DataFrame | None:
    """Gộp metrics_by_day.csv (chế độ chính) và metrics_by_day_<mode>.csv (chế độ khác)."""
    main = _read_csv(outputs / "metrics_by_day.csv")
    if main is None:
        return None
    frames = [main.assign(model=[f"{m} ({primary_mode})" if "als" in m.lower() else m
                                 for m in main["model"]])]
    for path in sorted(outputs.glob("metrics_by_day_*.csv")):
        mode = path.stem.removeprefix("metrics_by_day_")
        extra = pd.read_csv(path, encoding="utf-8")
        extra = extra[extra["model"].str.lower().str.contains("als")]  # baseline đã có ở bảng chính
        frames.append(extra.assign(model=[f"{m} ({mode})" for m in extra["model"]]))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- main


def make_assets(args: argparse.Namespace, cfg: dict) -> list[str]:
    """Tạo mọi bảng và hình có đủ đầu vào; trả về tên các tệp đã tạo."""
    res_dir = args.results_dir
    tables, figures = args.out_dir / "tables", args.out_dir / "figures"
    K = max(int(k) for k in cfg["eval"]["K_list"])
    main_metric = f"NDCG@{K}"
    tag = f"{args.split}_T{args.T}"
    made: list[str] = []

    res_path = res_dir / "results.csv"
    if not res_path.is_file():
        LOG.warning("Chưa có %s, không có gì để vẽ", res_path)
        return made
    res = load_results_csv(res_path)
    res = res[(res["split"] == args.split) & (res["T"] == args.T)].copy()
    if res.empty:
        LOG.warning("results.csv không có dòng nào cho split=%s, T=%d", args.split, args.T)
        return made
    res["label"] = [run_label(m, c) for m, c in zip(res["model"], res["config_id"])]

    # 1. Baseline.
    base_rows = res[res["model"].isin(BASELINES)]
    if not base_rows.empty:
        save_table(wide_metric_table(_order(base_rows), K), tables, f"baselines_{tag}")
        _save(bar_ci_figure(base_rows, main_metric, f"Baseline, {main_metric} (CI 95%), {tag}"),
              figures, f"baselines_{tag}")
        made += [f"baselines_{tag}"]

    # 2. Ablation (05 compare đã chọn cấu hình tốt nhất mỗi chế độ).
    abl = _read_csv(res_dir / f"ablation_{tag}.csv")
    if abl is not None and not abl.empty:
        abl["label"] = [LABELS.get(lb, lb) for lb in abl["label"]]
        save_table(wide_metric_table(_order(abl), K), tables, f"ablation_{tag}")
        _save(bar_ci_figure(abl, main_metric, f"Ablation trọng số, {main_metric} (CI 95%), {tag}"),
              figures, f"ablation_{tag}")
        made += [f"ablation_{tag}"]

    # 3. So sánh cặp.
    paired = _read_csv(res_dir / f"paired_{tag}.csv")
    if paired is not None and not paired.empty:
        save_table(paired_table(paired, [f"Recall@{K}", main_metric]), tables, f"paired_{tag}")
        made += [f"paired_{tag}"]

    # 4. Nhiều seed.
    seeds = _read_csv(res_dir / f"seeds_{tag}.csv")
    if seeds is not None and not seeds.empty:
        save_table(seeds_table(seeds), tables, f"seeds_{tag}")
        made += [f"seeds_{tag}"]

    # 5. Độ nhạy (cùng lưới với 05 để biết cấu hình nào thuộc tham số nào).
    grid = yaml.safe_load(args.grid.read_text(encoding="utf-8-sig")) if args.grid.is_file() else {}
    base = ALSConfig.from_mapping({**cfg["model"], **((grid or {}).get("base") or {}),
                                   **((grid or {}).get("final") or {})})
    sens = sensitivity_frame(res, base, (grid or {}).get("sensitivity") or {}, main_metric)
    if not sens.empty:
        out = sens.assign(**{"giá trị [CI]": [fmt_ci(v, lo, hi) for v, lo, hi in
                                              zip(sens["value"], sens["ci_low"], sens["ci_high"])]})
        save_table(out[["param", "x", "group", "config_id", "n_users", "giá trị [CI]"]],
                   tables, f"sensitivity_{tag}")
        _save(sensitivity_figure(sens, main_metric, f"Độ nhạy ALS, {tag}"), figures, f"sensitivity_{tag}")
        made += [f"sensitivity_{tag}"]
    else:
        LOG.warning("Chưa có kết quả độ nhạy (suite sensitivity của 05), bỏ qua")

    # 6. Đường học.
    curves = _read_csv(res_dir / "learning_curves.csv")
    if curves is not None:
        curves = curves[(curves["split"] == args.split) & (curves["T"] == args.T)]
    if curves is not None and not curves.empty:
        _save(learning_curve_figure(curves, main_metric, f"Đường học ALS, {tag}"),
              figures, f"learning_curves_{tag}")
        made += [f"learning_curves_{tag}"]

    # 8. Test cuối (10_score_test.py), không phụ thuộc split/T đang vẽ.
    made += make_test_assets(res_dir, args.outputs, tables, figures, K)

    # 7. Replay theo ngày (06).
    by_day = load_replay_metrics(args.outputs, cfg["model"]["mode"])
    if by_day is not None and not by_day.empty:
        _save(replay_figure(by_day, main_metric, f"Replay theo ngày, {main_metric}"),
              figures, "replay_by_day")
        made += ["replay_by_day"]
    return made


def make_test_assets(res_dir: Path, outputs: Path, tables: Path, figures: Path, K: int) -> list[str]:
    test = _read_csv(res_dir / "test_results.csv")
    if test is None or test.empty:
        return []
    test = test.copy()
    test["label"] = [LABELS.get(m, m) for m in test["model"]]
    test["config_id"] = test["model"]
    made = []
    for k in sorted(set(test["K"])):
        sub = test[test["K"] == k]
        # Novelty, Coverage không có n_users (chỉ số của cả danh sách): lấy theo dòng cùng mô hình.
        sub = sub.assign(n_users=sub.groupby(["model", "group"])["n_users"].transform("max"))
        save_table(wide_metric_table(_order(sub), int(k)), tables, f"test_K{k}")
        made.append(f"test_K{k}")
    save_table(test_seed_table(test[test["K"] == K], K), tables, "test_seeds")
    main_metric = f"NDCG@{K}"
    _save(bar_ci_figure(test, main_metric, f"Test cuối, {main_metric} (CI 95%, TB 3 seed)"), figures, "test")
    made += ["test_seeds", "test"]
    paired = _read_csv(res_dir / "test_paired.csv")
    if paired is not None and not paired.empty:
        paired = paired.assign(config_a=paired["model_a"], config_b=paired["model_b"])
        save_table(paired_table(paired, [f"Recall@{K}", main_metric]), tables, "test_paired")
        made.append("test_paired")
    runs = sorted((outputs / "test_replay").glob("attempt_*/metrics_by_day.csv"))
    if runs:
        by_day = pd.read_csv(runs[-1], encoding="utf-8")
        _save(test_by_day_figure(by_day, main_metric, f"Replay test theo ngày, {main_metric}"),
              figures, "test_by_day")
        made.append("test_by_day")
    return made


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bảng và hình cho báo cáo")
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--grid", type=Path, default=ROOT / "experiments" / "configs" / "val_grid.yaml")
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--outputs", type=Path, default=None, help="Thư mục chứa metrics_by_day*.csv")
    p.add_argument("--out-dir", type=Path, default=None, help="Nơi ghi tables/ và figures/")
    p.add_argument("--split", default="val")
    p.add_argument("--T", type=int, default=None, help="Mặc định time.train_end (140)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # log tiếng Việt trên console Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    outputs = resolve_path(cfg["paths"]["outputs"])
    args.results_dir = args.results_dir or resolve_path(cfg["paths"]["results"])
    args.outputs = args.outputs or outputs
    args.out_dir = args.out_dir or outputs
    if args.T is None:
        args.T = int(cfg["time"]["train_end"])
    made = make_assets(args, cfg)
    LOG.info("Xong: %d nhóm bảng/hình trong %s", len(made), args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
