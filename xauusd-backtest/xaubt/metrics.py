"""Statistik performa backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult


def compute_metrics(res: BacktestResult) -> dict:
    eq = res.equity.dropna()
    t = res.trades
    init = res.config.initial_balance
    final = float(eq.iloc[-1]) if len(eq) else init
    out: dict = {
        "agent": res.agent_name,
        "trades": int(len(t)),
        "final_balance": round(final, 2),
        "return_pct": round((final / init - 1) * 100, 2),
    }
    # drawdown
    peak = eq.cummax()
    dd = (eq / peak - 1) * 100
    out["max_dd_pct"] = round(float(dd.min()), 2) if len(dd) else 0.0

    # CAGR & Sharpe dari return harian
    days = (eq.index[-1] - eq.index[0]).days if len(eq) > 1 else 0
    years = days / 365.25 if days else 0
    out["cagr_pct"] = round(((final / init) ** (1 / years) - 1) * 100, 2) if years > 0 and final > 0 else 0.0
    daily = eq.resample("1D").last().dropna().pct_change().dropna()
    daily = daily[daily != 0] if len(daily) else daily
    out["sharpe"] = round(float(daily.mean() / daily.std() * np.sqrt(252)), 2) if len(daily) > 2 and daily.std() > 0 else 0.0
    out["calmar"] = round(out["cagr_pct"] / abs(out["max_dd_pct"]), 2) if out["max_dd_pct"] < 0 else 0.0

    if len(t):
        wins, losses = t[t.pnl > 0], t[t.pnl <= 0]
        gross_win, gross_loss = wins.pnl.sum(), -losses.pnl.sum()
        out["win_rate_pct"] = round(len(wins) / len(t) * 100, 1)
        out["profit_factor"] = round(gross_win / gross_loss, 2) if gross_loss > 0 else float("inf")
        out["avg_r"] = round(float(t.r_multiple.mean()), 3)
        out["expectancy_usd"] = round(float(t.pnl.mean()), 2)
        out["avg_win_r"] = round(float(wins.r_multiple.mean()), 2) if len(wins) else 0.0
        out["avg_loss_r"] = round(float(losses.r_multiple.mean()), 2) if len(losses) else 0.0
        out["avg_bars_held"] = round(float(t.bars_held.mean()), 1)
        streak = (t.pnl <= 0).astype(int)
        out["max_consec_losses"] = int(streak.groupby((streak != streak.shift()).cumsum()).sum().max())
        out["long_short"] = f"{int((t.direction > 0).sum())}/{int((t.direction < 0).sum())}"
        out["exit_reasons"] = t.exit_reason.value_counts().to_dict()
    else:
        out.update(win_rate_pct=0.0, profit_factor=0.0, avg_r=0.0, expectancy_usd=0.0)
    return out


SUMMARY_COLS = [
    "agent", "trades", "return_pct", "cagr_pct", "max_dd_pct", "sharpe", "calmar",
    "win_rate_pct", "profit_factor", "avg_r", "max_consec_losses",
]


def summary_table(metrics: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(metrics)
    cols = [c for c in SUMMARY_COLS if c in df.columns]
    return df[cols].sort_values("sharpe", ascending=False).reset_index(drop=True)
