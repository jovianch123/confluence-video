"""Simpan hasil: trades CSV, metrik JSON, grafik equity & drawdown."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .engine import BacktestResult  # noqa: E402


def save_result(res: BacktestResult, metrics: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir) / res.agent_name.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    res.trades.to_csv(out / "trades.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    return out


def plot_equity(results: list[BacktestResult], path: str | Path, title: str = "XAUUSD backtest") -> Path:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    for r in results:
        eq = r.equity.dropna()
        ax1.plot(eq.index, eq.values, lw=1.3, label=r.agent_name)
        dd = (eq / eq.cummax() - 1) * 100
        ax2.plot(dd.index, dd.values, lw=1.0)
    init = results[0].config.initial_balance
    ax1.axhline(init, color="#888", lw=0.8, ls="--")
    ax1.set_ylabel("Equity (USD)")
    ax1.set_title(title, loc="left", fontsize=12)
    ax1.legend(frameon=False, fontsize=9, loc="upper left")
    ax2.set_ylabel("Drawdown %")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
