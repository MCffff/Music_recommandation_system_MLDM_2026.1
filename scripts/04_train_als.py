"""CLI entry point to train Implicit ALS, benchmark timing/RAM, and run sanity checks."""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
from ctypes import wintypes
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.io import load_events, load_id_maps
from src.models.als import save_als_model, score_users, train_als
from src.models.confidence import compute_confidence


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _process_memory_mb() -> tuple[float, float] | None:
    """Return (current_rss_mb, peak_rss_mb) on Windows, or None on unsupported OS."""
    if os.name != "nt":
        return None
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            mb = 1024.0 * 1024.0
            return counters.WorkingSetSize / mb, counters.PeakWorkingSetSize / mb
    except OSError:
        return None
    return None


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Implicit ALS on one configuration.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    parser.add_argument("--split", choices=["dev", "train", "all"], default="dev")
    parser.add_argument("--T", type=int, default=140)
    parser.add_argument("--mode", type=str, default=None)
    parser.add_argument("--f", type=int, default=None)
    parser.add_argument("--lam", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--eps", type=float, default=None)
    parser.add_argument("--n-iter", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--score-users-limit", type=int, default=2000)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def _verify_sanity(
    C,
    X: np.ndarray,
    Y: np.ndarray,
    hist: list[float],
    topn: int,
    score_limit: int,
) -> tuple[bool, bool, float]:
    """Check monotonic J decrease and verify score_users excludes all seen items."""
    monotonic_j = len(hist) <= 1 or bool(np.all(np.diff(hist) <= 1e-9))

    active_users = np.flatnonzero(np.diff(C.indptr) > 0)
    sample_users = active_users[: min(len(active_users), score_limit)]

    t_score_0 = perf_counter()
    top_idx, top_scores = score_users(
        X[sample_users], Y, seen=C[sample_users], topn=topn
    )
    score_elapsed = perf_counter() - t_score_0

    no_seen_leak = True
    for row_pos, u in enumerate(sample_users):
        s, e = int(C.indptr[u]), int(C.indptr[u + 1])
        heard = set(C.indices[s:e].tolist())
        rec_items = top_idx[row_pos]
        if any(int(item) in heard for item in rec_items):
            no_seen_leak = False
            break
    descending_scores = (
        top_scores.shape[1] <= 1
        or bool(np.all(top_scores[:, :-1] >= top_scores[:, 1:]))
    )
    return monotonic_j, (no_seen_leak and descending_scores), score_elapsed


def main() -> None:
    args = _parse_args()
    with args.config.open(encoding="utf-8-sig") as stream:
        cfg = yaml.safe_load(stream)

    model_cfg = cfg["model"]
    mode = args.mode or model_cfg["mode"]
    f = args.f if args.f is not None else int(model_cfg["f"])
    lam = args.lam if args.lam is not None else float(model_cfg["lam"])
    alpha = args.alpha if args.alpha is not None else float(model_cfg["alpha"])
    tau = args.tau if args.tau is not None else float(model_cfg["tau"])
    eps = args.eps if args.eps is not None else float(model_cfg["eps"])
    n_iter = args.n_iter if args.n_iter is not None else int(model_cfg["n_iter"])
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    topn = int(cfg["eval"]["N"])

    t_load_0 = perf_counter()
    processed_dir = REPO_ROOT / cfg["paths"]["processed"]
    events = load_events(args.split, processed_dir=processed_dir)
    id_maps = load_id_maps(processed_dir=processed_dir)
    n_users = int(id_maps["n_users"])
    n_items = int(id_maps["n_items"])

    t_conf_0 = perf_counter()
    C = compute_confidence(events, args.T, mode, alpha, tau, eps, n_users, n_items)
    t_conf_1 = perf_counter()

    active_users = int(np.sum(np.diff(C.indptr) > 0))
    active_items = int(np.sum(np.diff(C.tocsc().indptr) > 0))
    n_obs = int(C.nnz)

    print("=== ALS Training Configuration ===")
    print(
        f"split={args.split} | T={args.T} | mode={mode} | "
        f"f={f}, lam={lam}, alpha={alpha}, tau={tau}, eps={eps}, n_iter={n_iter}, "
        f"seed={seed}, workers={args.workers}"
    )
    print(
        f"matrix=({n_users:,} x {n_items:,}) | active_users={active_users:,} | "
        f"active_items={active_items:,} | observed_pairs={n_obs:,}"
    )
    print(
        f"load_time={t_conf_0 - t_load_0:.2f}s | confidence_time={t_conf_1 - t_conf_0:.2f}s"
    )

    iter_times: list[float] = []
    t_train_0 = perf_counter()
    X, Y, hist = train_als(
        C,
        f=f,
        lam=lam,
        n_iter=n_iter,
        seed=seed,
        n_workers=args.workers,
        timings_out=iter_times,
    )
    t_train_1 = perf_counter()

    monotonic_j, score_ok, score_time = _verify_sanity(
        C, X, Y, hist, topn=topn, score_limit=args.score_users_limit
    )

    rss = _process_memory_mb()

    total_train = t_train_1 - t_train_0
    avg_iter = float(np.mean(iter_times)) if iter_times else 0.0
    print("=== Benchmark & Sanity Results ===")
    print(
        f"train_total={total_train:.2f}s | avg_iter={avg_iter:.2f}s | "
        f"min_iter={min(iter_times, default=0.0):.2f}s | "
        f"max_iter={max(iter_times, default=0.0):.2f}s"
    )
    if rss is not None:
        print(f"process_rss={rss[0]:.1f} MB | process_peak_rss={rss[1]:.1f} MB")

    print(f"J_history={[round(v, 2) for v in hist]}")
    print(
        f"sanity_J_monotonic={monotonic_j} | sanity_score_users_ok={score_ok} "
        f"(checked {min(active_users, args.score_users_limit)} users in {score_time:.2f}s)"
    )

    if not args.no_save:
        out_path = args.output or (
            REPO_ROOT
            / cfg["paths"]["outputs"]
            / "models"
            / f"als_{args.split}_T{args.T}.npz"
        )
        params = {
            "f": f,
            "lam": lam,
            "alpha": alpha,
            "tau": tau,
            "eps": eps,
            "n_iter": n_iter,
        }
        save_als_model(
            out_path,
            X,
            Y,
            params=params,
            seed=seed,
            mode=mode,
            T=args.T,
            split=args.split,
        )
        print(f"saved_model={out_path}")

    if not (monotonic_j and score_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
