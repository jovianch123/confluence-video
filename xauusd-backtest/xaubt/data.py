"""Loader data XAUUSD: CSV (MT5 / umum), Yahoo Finance, atau data sintetis untuk testing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OHLC = ["open", "high", "low", "close"]

_TF_RULE = {"M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h", "D1": "1D"}


def _finalize(df: pd.DataFrame, tz_offset_hours: float = 0.0) -> pd.DataFrame:
    df = df[[c for c in OHLC + ["volume"] if c in df.columns]].copy()
    if "volume" not in df.columns:
        df["volume"] = 0.0
    df = df.astype(float)
    if tz_offset_hours:
        df.index = df.index - pd.Timedelta(hours=tz_offset_hours)
    df.index.name = "time"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=OHLC)
    # perbaiki bar rusak (high < max(open, close) dsb.)
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    return df


def load_csv(path: str | Path, tz_offset_hours: float = 0.0) -> pd.DataFrame:
    """Baca CSV export MT5 atau CSV umum. Hasil: index waktu UTC, kolom open/high/low/close/volume."""
    path = Path(path)
    with open(path, "r", encoding="utf-8-sig") as f:
        head = f.readline()
    sep = "\t" if "\t" in head else ("," if "," in head else ";")
    raw = pd.read_csv(path, sep=sep)
    raw.columns = [c.strip().strip("<>").lower() for c in raw.columns]

    if "date" in raw.columns and "time" in raw.columns:
        ts = pd.to_datetime(raw["date"].astype(str) + " " + raw["time"].astype(str))
    else:
        tcol = next((c for c in ("time", "datetime", "date", "timestamp", "gmt time") if c in raw.columns), None)
        if tcol is None:
            raise ValueError(f"Kolom waktu tidak ditemukan di {path}: {list(raw.columns)}")
        ts = pd.to_datetime(raw[tcol], dayfirst=tcol == "gmt time")
    raw.index = pd.DatetimeIndex(ts).tz_localize(None)
    if "volume" not in raw.columns:
        for alt in ("tickvol", "tick_volume", "vol"):
            if alt in raw.columns:
                raw["volume"] = raw[alt]
                break
    return _finalize(raw, tz_offset_hours)


def fetch_yfinance(symbol: str = "GC=F", period: str = "730d", interval: str = "1h") -> pd.DataFrame:
    """Ambil data dari Yahoo Finance. GC=F = gold futures (proxy XAUUSD, beda harga ~ basis futures).

    Batas Yahoo: interval 1h maksimal ~730 hari, 15m/5m maksimal 60 hari.
    """
    import yfinance as yf

    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Yahoo Finance tidak mengembalikan data untuk {symbol}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
    return _finalize(df)


def synthetic_xauusd(
    n_bars: int = 24 * 260 * 2,
    start: str = "2023-01-02",
    timeframe: str = "H1",
    start_price: float = 1850.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Data sintetis mirip XAUUSD (regime trend + volatility clustering + pola volatilitas per sesi).

    HANYA untuk menguji engine/pipeline. Hasil strategi di data ini TIDAK bermakna untuk trading nyata.
    """
    rng = np.random.default_rng(seed)
    freq = _TF_RULE[timeframe]
    idx = pd.date_range(start, periods=int(n_bars * 1.45), freq=freq)
    idx = idx[idx.dayofweek < 5][:n_bars]  # buang weekend
    n = len(idx)

    hours = idx.hour.to_numpy()
    session_vol = np.where((hours >= 7) & (hours < 11), 1.4, 1.0)  # London
    session_vol = np.where((hours >= 12) & (hours < 17), 1.7, session_vol)  # NY overlap
    session_vol = np.where((hours >= 21) | (hours < 1), 0.6, session_vol)  # rollover sepi

    bars_per_day = {"M5": 288, "M15": 96, "M30": 48, "H1": 24, "H4": 6, "D1": 1}[timeframe]
    base_sigma = 0.0085 / np.sqrt(bars_per_day)  # ~0.85% per hari

    # regime drift: berganti tiap beberapa minggu
    drift = np.zeros(n)
    i = 0
    while i < n:
        length = int(rng.integers(bars_per_day * 10, bars_per_day * 40))
        drift[i : i + length] = rng.normal(0.00025, 0.0012) / bars_per_day
        i += length

    # GARCH(1,1)-like volatility clustering
    rets = np.zeros(n)
    var = base_sigma**2
    for t in range(n):
        shock = rng.standard_t(5) / np.sqrt(5 / 3)
        rets[t] = drift[t] + np.sqrt(var) * session_vol[t] * shock
        var = base_sigma**2 * 0.05 + 0.10 * (rets[t] / session_vol[t]) ** 2 + 0.85 * var

    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    wick = np.abs(rng.normal(0, base_sigma * session_vol, size=(2, n))) * close
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    vol = (rng.gamma(2.0, 500, n) * session_vol).round()
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    return _finalize(df)


def resample(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Ubah timeframe, misal M15 -> H1."""
    rule = _TF_RULE[timeframe]
    out = df.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return out.dropna(subset=OHLC)
