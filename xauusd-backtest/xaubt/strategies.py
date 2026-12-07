"""Strategi/metode XAUUSD.

Setiap strategi menghasilkan kolom:
  signal  : +1 buy, -1 sell, 0 tidak ada (dinilai saat bar i CLOSE, eksekusi di OPEN bar i+1)
  sl_dist : jarak stop loss dalam USD (harga)
  tp_dist : jarak take profit dalam USD

Tambah strategi baru: subclass `Strategy`, isi `name`, `default_params`, `param_grid`, dan `generate()`,
lalu daftarkan di `STRATEGIES`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import indicators as ta


@dataclass
class Strategy:
    params: dict[str, Any] = field(default_factory=dict)

    name: str = "base"
    default_params: dict[str, Any] = field(default_factory=dict)
    param_grid: dict[str, list] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.params = {**self.default_params, **(self.params or {})}

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        p = self.params
        out["atr"] = ta.atr(out, p.get("atr_n", 14))
        out = self.generate(out)
        sl = out["atr"] * p.get("sl_atr", 1.5)
        out["sl_dist"] = sl
        out["tp_dist"] = sl * p.get("rr", 2.0)
        out["signal"] = out["signal"].fillna(0).astype(int)
        out.loc[out["atr"].isna(), "signal"] = 0
        return out

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> str:
        return f"{self.name}({', '.join(f'{k}={v}' for k, v in self.params.items())})"


def _cross_up(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift() <= b.shift())


def _cross_dn(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift() >= b.shift())


@dataclass
class EmaCrossTrend(Strategy):
    """EMA fast/slow cross searah trend EMA panjang."""

    name: str = "ema_cross"
    default_params: dict = field(default_factory=lambda: dict(fast=20, slow=50, trend=200, sl_atr=1.5, rr=2.0))
    param_grid: dict = field(
        default_factory=lambda: dict(fast=[9, 20], slow=[50, 100], sl_atr=[1.0, 1.5, 2.0], rr=[1.5, 2.0, 3.0])
    )

    def generate(self, df):
        p = self.params
        f, s, t = ta.ema(df.close, p["fast"]), ta.ema(df.close, p["slow"]), ta.ema(df.close, p["trend"])
        df["ema_fast"], df["ema_slow"], df["ema_trend"] = f, s, t
        long = _cross_up(f, s) & (df.close > t)
        short = _cross_dn(f, s) & (df.close < t)
        df["signal"] = np.where(long, 1, np.where(short, -1, 0))
        return df


@dataclass
class DonchianBreakout(Strategy):
    """Breakout high/low N bar terakhir (turtle-style) dengan filter ADX."""

    name: str = "donchian"
    default_params: dict = field(default_factory=lambda: dict(n=20, adx_min=20, sl_atr=2.0, rr=2.0))
    param_grid: dict = field(
        default_factory=lambda: dict(n=[20, 40, 55], adx_min=[0, 20, 25], sl_atr=[1.5, 2.0], rr=[1.5, 2.0, 3.0])
    )

    def generate(self, df):
        p = self.params
        hi, lo = ta.donchian(df, p["n"])
        df["dc_high"], df["dc_low"], df["adx"] = hi, lo, ta.adx(df)
        trend_ok = df["adx"] >= p["adx_min"]
        long = (df.close > hi) & (df.close.shift() <= hi.shift()) & trend_ok
        short = (df.close < lo) & (df.close.shift() >= lo.shift()) & trend_ok
        df["signal"] = np.where(long, 1, np.where(short, -1, 0))
        return df


@dataclass
class RsiPullback(Strategy):
    """Buy the dip di uptrend / sell the rally di downtrend: RSI keluar dari zona ekstrem searah EMA trend."""

    name: str = "rsi_pullback"
    default_params: dict = field(default_factory=lambda: dict(rsi_n=14, low=30, trend=200, sl_atr=1.5, rr=1.5))
    param_grid: dict = field(
        default_factory=lambda: dict(low=[25, 30, 35], trend=[100, 200], sl_atr=[1.0, 1.5, 2.0], rr=[1.0, 1.5, 2.0])
    )

    def generate(self, df):
        p = self.params
        r, t = ta.rsi(df.close, p["rsi_n"]), ta.ema(df.close, p["trend"])
        df["rsi"], df["ema_trend"] = r, t
        lo, hi = p["low"], 100 - p["low"]  # simetris: low=30 -> high=70
        long = (r > lo) & (r.shift() <= lo) & (df.close > t)
        short = (r < hi) & (r.shift() >= hi) & (df.close < t)
        df["signal"] = np.where(long, 1, np.where(short, -1, 0))
        return df


@dataclass
class SessionBreakout(Strategy):
    """Breakout range sesi Asia (00:00-07:00 UTC) saat London/NY. Maks 1 trade per hari."""

    name: str = "session_breakout"
    default_params: dict = field(
        default_factory=lambda: dict(asia_start=0, asia_end=7, trade_end=13, buffer_atr=0.1, sl_atr=1.5, rr=2.0)
    )
    param_grid: dict = field(
        default_factory=lambda: dict(trade_end=[11, 13, 16], buffer_atr=[0.0, 0.1, 0.3], sl_atr=[1.0, 1.5], rr=[1.5, 2.0, 3.0])
    )

    def generate(self, df):
        p = self.params
        h = df.index.hour
        day = df.index.normalize()
        in_asia = (h >= p["asia_start"]) & (h < p["asia_end"])
        asia_hi = df.high.where(in_asia).groupby(day).transform("max")
        asia_lo = df.low.where(in_asia).groupby(day).transform("min")
        window = (h >= p["asia_end"]) & (h < p["trade_end"])  # setelah Asia selesai -> tidak ada look-ahead
        buf = df["atr"] * p["buffer_atr"]
        long = window & (df.close > asia_hi + buf)
        short = window & (df.close < asia_lo - buf)
        any_sig = (long | short).astype(int)
        first = any_sig.groupby(day).cumsum() == 1
        df["asia_high"], df["asia_low"] = asia_hi, asia_lo
        df["signal"] = np.where(long & first, 1, np.where(short & first, -1, 0))
        return df


@dataclass
class Confluence(Strategy):
    """Confluence: trend EMA50>EMA200 + pullback menyentuh EMA50 + RSI kembali > 50 + sesi London/NY."""

    name: str = "confluence"
    default_params: dict = field(
        default_factory=lambda: dict(mid=50, trend=200, rsi_n=14, touch_atr=0.5, sessions_only=True, sl_atr=1.5, rr=2.0)
    )
    param_grid: dict = field(
        default_factory=lambda: dict(touch_atr=[0.3, 0.5, 1.0], sessions_only=[True, False], sl_atr=[1.0, 1.5, 2.0], rr=[1.5, 2.0, 3.0])
    )

    def generate(self, df):
        p = self.params
        m, t, r = ta.ema(df.close, p["mid"]), ta.ema(df.close, p["trend"]), ta.rsi(df.close, p["rsi_n"])
        df["ema_mid"], df["ema_trend"], df["rsi"] = m, t, r
        tol = df["atr"] * p["touch_atr"]
        touched_lo = (df.low.rolling(5).min() <= m + tol)
        touched_hi = (df.high.rolling(5).max() >= m - tol)
        sess = ta.session_of(df.index).isin(["london", "newyork"]) if p["sessions_only"] else True
        long = (m > t) & (df.close > m) & touched_lo & _cross_up(r, pd.Series(50.0, index=df.index)) & sess
        short = (m < t) & (df.close < m) & touched_hi & _cross_dn(r, pd.Series(50.0, index=df.index)) & sess
        df["signal"] = np.where(long, 1, np.where(short, -1, 0))
        return df


STRATEGIES: dict[str, type[Strategy]] = {
    cls().name: cls for cls in (EmaCrossTrend, DonchianBreakout, RsiPullback, SessionBreakout, Confluence)
}


def get_strategy(name: str, **params) -> Strategy:
    if name not in STRATEGIES:
        raise KeyError(f"Strategi '{name}' tidak ada. Pilihan: {', '.join(STRATEGIES)}")
    return STRATEGIES[name](params=params)
