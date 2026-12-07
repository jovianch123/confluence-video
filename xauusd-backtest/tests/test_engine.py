import numpy as np
import pandas as pd
import pytest

from xaubt import BacktestConfig, Decision, RuleAgent, compute_metrics, get_strategy, run_backtest, synthetic_xauusd, STRATEGIES
from xaubt.agent import Agent, build_snapshot


def _bars(prices_ohlc, start="2024-01-01 00:00"):
    idx = pd.date_range(start, periods=len(prices_ohlc), freq="1h")
    df = pd.DataFrame(prices_ohlc, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    return df


class OneShot(Agent):
    """Buka satu posisi di bar `at` dengan SL/TP tetap."""

    name = "oneshot"

    def __init__(self, at, direction, sl, tp):
        self.at, self.direction, self.sl, self.tp = at, direction, sl, tp

    def decide(self, df, i):
        return Decision(self.direction, self.sl, self.tp) if i == self.at else None


CFG = BacktestConfig(spread=0.0, slippage=0.0, commission_per_lot=0.0, warmup_bars=1, max_hold_bars=None, close_on_friday=False)


def test_long_hits_tp_with_correct_pnl():
    df = _bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 100.5, 99.5, 100], [100, 103, 99.8, 102.5]])
    res = run_backtest(df, OneShot(1, +1, 1.0, 2.0), CFG, prepared=True)
    t = res.trades.iloc[0]
    assert t.exit_reason == "tp"
    # risk 1% of 10k = 100 USD; SL 1 USD * 100 oz -> 1 lot; TP 2 USD -> +200
    assert t.lots == pytest.approx(1.0)
    assert t.pnl == pytest.approx(200.0)
    assert t.r_multiple == pytest.approx(2.0)


def test_same_bar_sl_and_tp_counts_as_sl():
    df = _bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 103, 98, 100]])
    res = run_backtest(df, OneShot(1, +1, 1.0, 2.0), CFG, prepared=True)
    assert res.trades.iloc[0].exit_reason == "sl"
    assert res.trades.iloc[0].pnl == pytest.approx(-100.0)


def test_short_gap_through_stop_fills_at_open():
    df = _bars([[100, 100, 100, 100], [100, 100, 100, 100], [100, 100.2, 99.9, 100], [103, 104, 102.5, 103.5]])
    res = run_backtest(df, OneShot(1, -1, 1.0, 2.0), CFG, prepared=True)
    t = res.trades.iloc[0]
    assert t.exit_reason == "sl_gap"
    assert t.pnl == pytest.approx(-300.0)  # gap lebih buruk dari SL


def test_spread_costs_money():
    df = _bars([[100, 100, 100, 100]] * 6)
    cfg = BacktestConfig(spread=0.3, slippage=0.0, commission_per_lot=0.0, warmup_bars=1, max_hold_bars=2, close_on_friday=False)
    res = run_backtest(df, OneShot(1, +1, 1.0, 2.0), cfg, prepared=True)
    assert res.trades.iloc[0].pnl == pytest.approx(-0.3 * 100)


def test_no_lookahead_in_signals():
    """Sinyal di bar i tidak boleh berubah ketika data masa depan dihapus."""
    df = synthetic_xauusd(n_bars=2000, seed=1)
    for name in STRATEGIES:
        full = get_strategy(name).prepare(df)
        cut = get_strategy(name).prepare(df.iloc[:1500])
        a, b = full["signal"].iloc[:1500], cut["signal"]
        assert (a.values == b.values).all(), name


def test_all_strategies_run_and_metrics():
    df = synthetic_xauusd(n_bars=3000, seed=3)
    for name in STRATEGIES:
        res = run_backtest(df, RuleAgent(get_strategy(name)), BacktestConfig())
        m = compute_metrics(res)
        assert np.isfinite(res.equity.dropna()).all()
        assert m["trades"] >= 0


def test_snapshot_is_anonymized():
    df = synthetic_xauusd(n_bars=600, seed=2)
    prep = get_strategy("ema_cross").prepare(df)
    i = int(np.flatnonzero(prep["signal"].to_numpy() != 0)[0])
    snap = build_snapshot(prep, i)
    assert snap["bars_ohlc_oldest_first"][-1][3] == pytest.approx(100.0)
    assert "time" not in str(snap).lower() or "hour_utc" in snap
