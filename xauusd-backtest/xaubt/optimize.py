"""Optimasi parameter dengan walk-forward supaya tidak overfit.

Data dibagi jadi beberapa jendela: optimasi di bagian "in-sample" (train), lalu parameter terbaik
diuji di bagian "out-of-sample" (test) berikutnya yang belum pernah dilihat. Yang dinilai adalah
gabungan hasil out-of-sample.
"""
from __future__ import annotations

import itertools

import pandas as pd

from .agent import RuleAgent
from .engine import BacktestConfig, run_backtest
from .metrics import compute_metrics
from .strategies import get_strategy


def _score(m: dict, min_trades: int) -> float:
    if m["trades"] < min_trades:
        return -1e9
    # Skor: Sharpe dihukum drawdown besar
    return m["sharpe"] - 0.02 * abs(m["max_dd_pct"])


def grid_search(df: pd.DataFrame, strategy: str, cfg: BacktestConfig, min_trades: int = 20, grid: dict | None = None):
    base = get_strategy(strategy)
    grid = grid or base.param_grid
    keys = list(grid)
    rows = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, combo))
        res = run_backtest(df, RuleAgent(get_strategy(strategy, **params)), cfg)
        m = compute_metrics(res)
        rows.append({**params, "params": params, **{k: m[k] for k in ("trades", "return_pct", "max_dd_pct", "sharpe", "profit_factor")}, "score": _score(m, min_trades)})
    return pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)


def walk_forward(
    df: pd.DataFrame,
    strategy: str,
    cfg: BacktestConfig,
    n_splits: int = 4,
    train_frac: float = 0.7,
    min_trades: int = 15,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Rolling walk-forward. Return: (tabel per fold, list trades out-of-sample)."""
    n = len(df)
    fold_len = n // n_splits
    folds, oos_trades = [], []
    for k in range(n_splits):
        seg = df.iloc[k * fold_len : (k + 1) * fold_len if k < n_splits - 1 else n]
        cut = int(len(seg) * train_frac)
        train = seg.iloc[:cut]
        # test diberi konteks warmup dari akhir train supaya indikator sudah "panas"
        test = seg.iloc[max(0, cut - cfg.warmup_bars) :]
        table = grid_search(train, strategy, cfg, min_trades=min_trades)
        best = table.iloc[0]
        params = best["params"]
        res = run_backtest(test, RuleAgent(get_strategy(strategy, **params)), cfg)
        m = compute_metrics(res)
        folds.append({
            "fold": k + 1,
            "train": f"{train.index[0]:%Y-%m-%d}..{train.index[-1]:%Y-%m-%d}",
            "test": f"{seg.index[cut]:%Y-%m-%d}..{seg.index[-1]:%Y-%m-%d}",
            "best_params": params,
            "is_sharpe": best["sharpe"],
            "oos_trades": m["trades"],
            "oos_return_pct": m["return_pct"],
            "oos_sharpe": m["sharpe"],
            "oos_max_dd_pct": m["max_dd_pct"],
            "oos_pf": m.get("profit_factor", 0),
        })
        if len(res.trades):
            oos_trades.append(res.trades.assign(fold=k + 1))
    return pd.DataFrame(folds), oos_trades
