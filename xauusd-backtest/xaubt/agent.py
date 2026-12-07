"""Lapisan "agent": yang memutuskan entry. Engine backtest hanya bicara dengan Agent.

- RuleAgent   : ambil sinyal strategi apa adanya (baseline).
- ClaudeAgent : strategi jadi pre-filter kandidat setup, lalu Claude menilai setiap kandidat
                (ambil/lewati + atur SL/RR). Supaya hemat biaya, Claude hanya dipanggil saat ada kandidat
                dan hasilnya di-cache ke disk, jadi backtest ulang tidak bayar dua kali.

Bikin agent sendiri (ML model, RL policy, dll.): subclass `Agent` dan implementasikan `decide()`.
Aturannya cuma satu: di bar i hanya boleh melihat df.iloc[: i + 1] (tidak ada look-ahead).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .strategies import Strategy


@dataclass
class Decision:
    direction: int  # +1 buy, -1 sell
    sl_dist: float  # USD
    tp_dist: float  # USD
    meta: dict[str, Any] = field(default_factory=dict)


class Agent:
    name = "agent"

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        return df

    def decide(self, df: pd.DataFrame, i: int) -> Decision | None:
        raise NotImplementedError


class RuleAgent(Agent):
    def __init__(self, strategy: Strategy):
        self.strategy = strategy
        self.name = f"rule:{strategy.name}"

    def prepare(self, df):
        return self.strategy.prepare(df)

    def decide(self, df, i):
        row = df.iloc[i]
        if row["signal"] == 0 or not np.isfinite(row["sl_dist"]) or row["sl_dist"] <= 0:
            return None
        return Decision(int(row["signal"]), float(row["sl_dist"]), float(row["tp_dist"]))


# --------------------------------------------------------------------------------------------
# Claude agent
# --------------------------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a disciplined discretionary gold (XAUUSD) trader reviewing setups flagged by a \
mechanical strategy. For each candidate you receive an anonymized market snapshot: prices are rescaled so the \
latest close = 100.0, and no dates are given. Judge only from the data shown; do not try to guess the real \
date or price level.

Decide whether to TAKE or SKIP the trade. Prefer skipping low-quality setups: entries extended far from value, \
against higher-timeframe structure, into nearby swing highs/lows, or during choppy/low-volatility conditions. \
If you take it, you may adjust the stop (in ATR multiples, 0.5-4.0) and reward:risk (1.0-5.0).

Keep `reason` to one short sentence."""

DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["take", "skip"]},
        "confidence": {"type": "number"},
        "sl_atr": {"type": "number"},
        "rr": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["action", "confidence", "sl_atr", "rr", "reason"],
    "additionalProperties": False,
}


def build_snapshot(df: pd.DataFrame, i: int, lookback: int = 48) -> dict[str, Any]:
    """Snapshot teranonimisasi (tanpa tanggal, harga diskalakan) dari data s/d bar i saja."""
    window = df.iloc[max(0, i - lookback + 1) : i + 1]
    ref = float(df["close"].iloc[i])
    scale = 100.0 / ref

    def r(x: float) -> float:
        return round(float(x) * scale, 3)

    bars = [[r(o), r(h), r(l), r(c)] for o, h, l, c in window[["open", "high", "low", "close"]].to_numpy()]
    row = df.iloc[i]
    ind = {}
    for col in df.columns:
        if col in ("open", "high", "low", "close", "volume", "signal", "sl_dist", "tp_dist"):
            continue
        val = row[col]
        if isinstance(val, (int, float, np.floating, np.integer)) and np.isfinite(val):
            # indikator berbasis harga ikut diskalakan; oscillator (rsi/adx) dibiarkan
            ind[col] = round(float(val), 2) if col in ("rsi", "adx") else (
                round(float(val) * scale, 3) if col != "atr" else round(float(val) * scale, 4)
            )
    hi20, lo20 = df["high"].iloc[max(0, i - 99) : i + 1].max(), df["low"].iloc[max(0, i - 99) : i + 1].min()
    return {
        "candidate": "BUY" if row["signal"] > 0 else "SELL",
        "hour_utc": int(df.index[i].hour),
        "default_sl_atr": round(float(row["sl_dist"] / row["atr"]), 2) if row["atr"] else None,
        "default_rr": round(float(row["tp_dist"] / row["sl_dist"]), 2) if row["sl_dist"] else None,
        "indicators": ind,
        "range_100_bars": {"high": r(hi20), "low": r(lo20)},
        "bars_ohlc_oldest_first": bars,
    }


class ClaudeAgent(Agent):
    """Claude sebagai filter/penilai setup. Butuh `pip install anthropic` dan kredensial
    (`ant auth login`, atau env ANTHROPIC_API_KEY)."""

    def __init__(
        self,
        strategy: Strategy,
        model: str = "claude-opus-5-5",
        effort: str = "low",
        min_confidence: float = 0.55,
        max_calls: int = 200,
        cache_dir: str | Path = ".cache/claude",
        lookback: int = 48,
        dry_run: bool = False,
    ):
        self.strategy = strategy
        self.model = model
        self.effort = effort
        self.min_confidence = min_confidence
        self.max_calls = max_calls
        self.lookback = lookback
        self.dry_run = dry_run
        self.calls = 0
        self.cache_hits = 0
        self.cache_path = Path(cache_dir) / f"{model}.jsonl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["decision"]
        self._client = None
        self.name = f"claude:{strategy.name}"

    def prepare(self, df):
        return self.strategy.prepare(df)

    def _client_or_none(self):
        if self._client is None and not self.dry_run:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _ask(self, snapshot: dict) -> dict | None:
        import anthropic

        client = self._client_or_none()
        user = "Candidate setup:\n" + json.dumps(snapshot, separators=(",", ":"))
        try:
            resp = client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": DECISION_SCHEMA}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.AuthenticationError as e:
            raise SystemExit(f"[claude] kredensial tidak valid: jalankan `ant auth login` atau set ANTHROPIC_API_KEY ({e.message})")
        except anthropic.RateLimitError as e:
            print(f"[claude] rate limited: {e}")
            return None
        except anthropic.APIStatusError as e:
            print(f"[claude] API error {e.status_code}: {e.message}")
            return None
        except anthropic.APIConnectionError as e:
            print(f"[claude] connection error: {e}")
            return None

        if resp.stop_reason == "refusal":
            return {"action": "skip", "confidence": 0.0, "sl_atr": 0, "rr": 0, "reason": "refusal"}
        text = "".join(b.text for b in resp.content if b.type == "text")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            print(f"[claude] JSON tidak valid: {text[:200]}")
            return None

    def decide(self, df, i):
        row = df.iloc[i]
        if row["signal"] == 0 or not np.isfinite(row["atr"]) or row["atr"] <= 0:
            return None
        snap = build_snapshot(df, i, self.lookback)
        key = hashlib.sha256(
            (self.strategy.describe() + SYSTEM_PROMPT + json.dumps(snap, sort_keys=True)).encode()
        ).hexdigest()

        if key in self._cache:
            self.cache_hits += 1
            dec = self._cache[key]
        elif self.dry_run or self.calls >= self.max_calls:
            return None  # di luar budget: lewati (konservatif)
        else:
            self.calls += 1
            dec = self._ask(snap)
            if dec is None:
                return None
            self._cache[key] = dec
            with open(self.cache_path, "a") as f:
                f.write(json.dumps({"key": key, "decision": dec}) + "\n")

        if dec.get("action") != "take" or float(dec.get("confidence", 0)) < self.min_confidence:
            return None
        sl_atr = float(np.clip(dec.get("sl_atr") or 1.5, 0.5, 4.0))
        rr = float(np.clip(dec.get("rr") or 2.0, 1.0, 5.0))
        sl = sl_atr * float(row["atr"])
        return Decision(int(row["signal"]), sl, sl * rr, meta={"confidence": dec.get("confidence"), "reason": dec.get("reason", "")})
