"""Engine backtest berbasis bar untuk XAUUSD.

Model eksekusi (sengaja konservatif):
- Keputusan di CLOSE bar i, entry di OPEN bar i+1 (tidak ada look-ahead).
- Harga OHLC dianggap BID. Buy masuk di ask (= bid + spread), keluar di bid.
  Sell masuk di bid, keluar di ask (SL/TP sell tersentuh saat high + spread >= level).
- Kalau SL dan TP tersentuh di bar yang sama -> dianggap kena SL dulu (worst case).
- Gap melewati SL/TP -> diisi di harga open (bisa lebih buruk dari SL).
- Ukuran posisi: risk % dari balance / (jarak SL x 100 oz per lot), dibulatkan ke 0.01 lot.
- Satu posisi pada satu waktu.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .agent import Agent, Decision


@dataclass
class BacktestConfig:
    initial_balance: float = 10_000.0
    risk_per_trade: float = 0.01  # 1% balance per trade
    spread: float = 0.25  # USD (25 point; XAUUSD standard ~0.15-0.35)
    slippage: float = 0.05  # USD per sisi
    commission_per_lot: float = 7.0  # USD round-turn per 1 lot
    contract_size: float = 100.0  # 1 lot XAUUSD = 100 oz
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 50.0
    max_hold_bars: int | None = 48  # tutup paksa setelah N bar; None = tanpa batas
    close_on_friday: bool = True  # tutup posisi di bar terakhir Jumat (hindari gap weekend)
    warmup_bars: int = 210


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int
    entry: float
    exit: float
    sl: float
    tp: float
    lots: float
    pnl: float
    r_multiple: float
    bars_held: int
    exit_reason: str
    meta: dict = field(default_factory=dict)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    config: BacktestConfig
    agent_name: str


def _round_lot(x: float, cfg: BacktestConfig) -> float:
    lots = np.floor(x / cfg.lot_step) * cfg.lot_step
    return float(np.clip(round(lots, 2), 0.0, cfg.max_lot))


def run_backtest(df: pd.DataFrame, agent: Agent, cfg: BacktestConfig | None = None, prepared: bool = False) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    data = df if prepared else agent.prepare(df)
    o, h, l, c = (data[k].to_numpy() for k in ("open", "high", "low", "close"))
    idx = data.index
    n = len(data)
    # bar terakhir minggu ini (sebelum gap weekend)
    week_end = np.zeros(n, dtype=bool)
    if cfg.close_on_friday and n > 1:
        gaps = (idx[1:] - idx[:-1]) > pd.Timedelta(hours=36)
        week_end[:-1] = gaps

    balance = cfg.initial_balance
    equity = np.full(n, np.nan)
    trades: list[Trade] = []
    pos = None  # dict
    pending: Decision | None = None
    half_cost = cfg.spread  # ask - bid

    def close_pos(i: int, price_bid: float, reason: str) -> None:
        nonlocal balance, pos
        d = pos["dir"]
        exit_px = price_bid - cfg.slippage if d > 0 else price_bid + half_cost + cfg.slippage
        pnl = (exit_px - pos["entry"]) * d * pos["lots"] * cfg.contract_size - cfg.commission_per_lot * pos["lots"]
        risk_usd = pos["risk_usd"]
        balance += pnl
        trades.append(
            Trade(
                entry_time=idx[pos["i"]], exit_time=idx[i], direction=d, entry=pos["entry"], exit=exit_px,
                sl=pos["sl"], tp=pos["tp"], lots=pos["lots"], pnl=pnl,
                r_multiple=pnl / risk_usd if risk_usd > 0 else 0.0, bars_held=i - pos["i"],
                exit_reason=reason, meta=pos["meta"],
            )
        )
        pos = None

    start = max(cfg.warmup_bars, 1)
    for i in range(n):
        if i < start:
            equity[i] = balance
            continue

        # 1) eksekusi order pending di open bar ini
        if pending is not None and pos is None and balance > 0:
            d = pending.direction
            entry = o[i] + half_cost + cfg.slippage if d > 0 else o[i] - cfg.slippage
            sl = entry - d * pending.sl_dist
            tp = entry + d * pending.tp_dist
            risk_amt = balance * cfg.risk_per_trade
            lots = _round_lot(risk_amt / (pending.sl_dist * cfg.contract_size), cfg)
            if lots >= cfg.min_lot:
                pos = dict(i=i, dir=d, entry=entry, sl=sl, tp=tp, lots=lots, meta=pending.meta,
                           risk_usd=pending.sl_dist * lots * cfg.contract_size)
        pending = None

        # 2) cek exit di bar ini
        if pos is not None:
            d = pos["dir"]
            if d > 0:  # long: trigger di bid
                if o[i] <= pos["sl"]:
                    close_pos(i, o[i], "sl_gap")
                elif o[i] >= pos["tp"]:
                    close_pos(i, o[i], "tp_gap")
                elif l[i] <= pos["sl"]:
                    close_pos(i, pos["sl"], "sl")
                elif h[i] >= pos["tp"]:
                    close_pos(i, pos["tp"], "tp")
            else:  # short: trigger di ask = bid + spread
                if o[i] + half_cost >= pos["sl"]:
                    close_pos(i, o[i], "sl_gap")
                elif o[i] + half_cost <= pos["tp"]:
                    close_pos(i, o[i], "tp_gap")
                elif h[i] + half_cost >= pos["sl"]:
                    close_pos(i, pos["sl"] - half_cost, "sl")
                elif l[i] + half_cost <= pos["tp"]:
                    close_pos(i, pos["tp"] - half_cost, "tp")
            if pos is not None:
                if cfg.max_hold_bars and i - pos["i"] >= cfg.max_hold_bars:
                    close_pos(i, c[i], "time")
                elif week_end[i]:
                    close_pos(i, c[i], "weekend")
                elif i == n - 1:
                    close_pos(i, c[i], "end")

        # 3) mark-to-market
        if pos is not None:
            d = pos["dir"]
            mark = c[i] if d > 0 else c[i] + half_cost
            equity[i] = balance + (mark - pos["entry"]) * d * pos["lots"] * cfg.contract_size
        else:
            equity[i] = balance

        # 4) keputusan baru di close bar ini -> eksekusi bar berikutnya
        if pos is None and i < n - 1 and not week_end[i]:
            pending = agent.decide(data, i)

    tdf = pd.DataFrame([asdict(t) for t in trades])
    return BacktestResult(trades=tdf, equity=pd.Series(equity, index=idx, name="equity"), config=cfg, agent_name=agent.name)
