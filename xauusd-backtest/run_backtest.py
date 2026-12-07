#!/usr/bin/env python3
"""CLI backtest XAUUSD.

Contoh:
  python run_backtest.py --source synthetic --strategy all
  python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --tz-offset 2 --strategy confluence
  python run_backtest.py --source yfinance --strategy session_breakout --walk-forward
  python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --strategy confluence --agent claude --max-calls 50
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from xaubt import (
    STRATEGIES, BacktestConfig, ClaudeAgent, RuleAgent, compute_metrics, fetch_yfinance, get_strategy,
    load_csv, resample, run_backtest, summary_table, synthetic_xauusd,
)
from xaubt.optimize import walk_forward
from xaubt.report import plot_equity, save_result


def load_data(a) -> pd.DataFrame:
    if a.source == "csv":
        if not a.csv:
            raise SystemExit("--csv wajib diisi untuk --source csv")
        df = load_csv(a.csv, tz_offset_hours=a.tz_offset)
    elif a.source == "yfinance":
        interval = {"M15": "15m", "M30": "30m", "H1": "1h", "D1": "1d"}.get(a.timeframe, "1h")
        df = fetch_yfinance(a.symbol, period="60d" if interval in ("15m", "30m") else "730d", interval=interval)
    else:
        df = synthetic_xauusd(timeframe=a.timeframe, seed=a.seed)
    if a.resample:
        df = resample(df, a.resample)
    if a.start:
        df = df[df.index >= a.start]
    if a.end:
        df = df[df.index <= a.end]
    return df


def main() -> None:
    p = argparse.ArgumentParser(description="Backtest metode trading XAUUSD")
    p.add_argument("--source", choices=["synthetic", "csv", "yfinance"], default="synthetic")
    p.add_argument("--csv", help="path CSV (MT5 export / CSV umum)")
    p.add_argument("--symbol", default="GC=F", help="ticker Yahoo (default GC=F gold futures)")
    p.add_argument("--timeframe", default="H1", help="timeframe data sintetis / yfinance")
    p.add_argument("--resample", help="resample ke timeframe lain, misal H4")
    p.add_argument("--tz-offset", type=float, default=0.0, help="offset jam data broker dari UTC (MT5 biasanya 2/3)")
    p.add_argument("--start"), p.add_argument("--end")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--strategy", default="all", help=f"all atau salah satu: {', '.join(STRATEGIES)}")
    p.add_argument("--params", default="{}", help='override parameter JSON, misal \'{"rr": 3}\'')
    p.add_argument("--agent", choices=["rule", "claude"], default="rule")
    p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--max-calls", type=int, default=100, help="batas panggilan Claude per run (kontrol biaya)")
    p.add_argument("--min-confidence", type=float, default=0.55)
    p.add_argument("--balance", type=float, default=10_000)
    p.add_argument("--risk", type=float, default=1.0, help="risk per trade dalam persen")
    p.add_argument("--spread", type=float, default=0.25)
    p.add_argument("--commission", type=float, default=7.0)
    p.add_argument("--max-hold", type=int, default=48)
    p.add_argument("--walk-forward", action="store_true", help="optimasi parameter + uji out-of-sample")
    p.add_argument("--splits", type=int, default=4)
    p.add_argument("--out", default="results")
    a = p.parse_args()

    df = load_data(a)
    print(f"Data: {len(df):,} bar  {df.index[0]} -> {df.index[-1]}  (sumber: {a.source})")
    if a.source == "synthetic":
        print("PERINGATAN: data sintetis hanya untuk uji pipeline, hasilnya tidak bermakna untuk trading nyata.\n")

    cfg = BacktestConfig(
        initial_balance=a.balance, risk_per_trade=a.risk / 100, spread=a.spread,
        commission_per_lot=a.commission, max_hold_bars=a.max_hold or None,
    )
    names = list(STRATEGIES) if a.strategy == "all" else [a.strategy]
    overrides = json.loads(a.params)
    out = Path(a.out)

    if a.walk_forward:
        for name in names:
            print(f"=== Walk-forward: {name} ===")
            folds, oos = walk_forward(df, name, cfg, n_splits=a.splits)
            print(folds.to_string(index=False))
            if oos:
                allt = pd.concat(oos)
                pf = allt[allt.pnl > 0].pnl.sum() / max(-allt[allt.pnl <= 0].pnl.sum(), 1e-9)
                print(f"OOS gabungan: {len(allt)} trade, win {100 * (allt.pnl > 0).mean():.1f}%, "
                      f"PF {pf:.2f}, avg R {allt.r_multiple.mean():.3f}\n")
            out.mkdir(parents=True, exist_ok=True)
            folds.to_csv(out / f"walkforward_{name}.csv", index=False)
        return

    results, metrics = [], []
    for name in names:
        strat = get_strategy(name, **overrides)
        if a.agent == "claude":
            agent = ClaudeAgent(strat, model=a.model, effort=a.effort, max_calls=a.max_calls, min_confidence=a.min_confidence)
        else:
            agent = RuleAgent(strat)
        res = run_backtest(df, agent, cfg)
        m = compute_metrics(res)
        m["strategy"] = strat.describe()
        if isinstance(agent, ClaudeAgent):
            m["claude_calls"], m["claude_cache_hits"] = agent.calls, agent.cache_hits
        save_result(res, m, out)
        results.append(res)
        metrics.append(m)

    print(summary_table(metrics).to_string(index=False))
    chart = plot_equity(results, out / "equity.png", title=f"XAUUSD backtest ({a.source}, {a.agent})")
    print(f"\nHasil tersimpan di {out}/ (trades.csv, metrics.json per strategi, equity.png)")
    _ = chart


if __name__ == "__main__":
    main()
