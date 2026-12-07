# xauusd-backtest

Framework backtest metode trading **XAUUSD (gold)** sebagai fondasi **AI trading agent**.

Idenya: setiap metode diuji dulu secara mekanis dengan biaya realistis (spread, slippage, komisi, gap),
baru setelah itu "otak" agent (Claude, model ML, atau aturan kamu sendiri) dipasang di atasnya dan
dibandingkan dengan baseline di data yang sama.

```
data (CSV MT5 / Yahoo / sintetis)
   └─> Strategy.prepare()   indikator + kandidat sinyal (tanpa look-ahead)
         └─> Agent.decide()  RuleAgent (baseline) | ClaudeAgent (filter AI) | agent buatanmu
               └─> engine    eksekusi bar-by-bar, sizing risk %, SL/TP, biaya
                     └─> metrics + walk-forward + grafik equity
```

## Instalasi

```bash
cd xauusd-backtest
pip install -r requirements.txt
python -m pytest -q          # 8 test: engine, anti look-ahead, ClaudeAgent (mock)
```

## Pakai cepat

```bash
# uji pipeline dengan data sintetis (hasilnya TIDAK bermakna untuk trading nyata)
python run_backtest.py --source synthetic --strategy all

# data asli dari MT5 (History Center -> export H1). Server broker biasanya GMT+2/+3
python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --tz-offset 2 --strategy all

# Yahoo Finance gold futures GC=F (proxy XAUUSD; ada selisih basis futures)
python run_backtest.py --source yfinance --strategy session_breakout

# override parameter
python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --strategy confluence --params '{"rr": 3, "sl_atr": 1.0}'

# walk-forward: optimasi di in-sample, uji di out-of-sample (lawan overfitting)
python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --strategy donchian --walk-forward --splits 4
```

Output ada di `results/`: `equity.png`, lalu per strategi `trades.csv` dan `metrics.json`.

## Metode yang tersedia

| Nama | Ide | Parameter utama |
|---|---|---|
| `ema_cross` | EMA fast/slow cross searah EMA200 | `fast, slow, trend` |
| `donchian` | Breakout high/low N bar + filter ADX | `n, adx_min` |
| `rsi_pullback` | Buy dip / sell rally: RSI keluar zona ekstrem searah trend | `low, trend` |
| `session_breakout` | Breakout range Asia (00-07 UTC) saat London/NY, maks 1x/hari | `trade_end, buffer_atr` |
| `confluence` | EMA50>EMA200 + pullback ke EMA50 + RSI cross 50 + sesi London/NY | `touch_atr, sessions_only` |

Semua strategi memakai `sl_atr` (SL = ATR × k) dan `rr` (TP = SL × rr).
Tambah metode baru: subclass `Strategy` di `xaubt/strategies.py` lalu daftarkan di `STRATEGIES`.

## Asumsi eksekusi (konservatif)

- Keputusan di **close** bar i, entry di **open** bar i+1.
- OHLC = harga bid; buy masuk di ask (bid + spread). Default spread 0.25 USD, slippage 0.05, komisi 7 USD/lot.
- SL dan TP kena di bar yang sama → dianggap **SL** (worst case). Gap melewati SL diisi di harga open.
- Sizing: risk 1% balance per trade, 1 lot = 100 oz, step 0.01 lot.
- Posisi ditutup paksa setelah 48 bar dan sebelum gap weekend (bisa diatur di `BacktestConfig`).
- Swap/overnight fee belum dihitung.

Metrik: return, CAGR, max drawdown, Sharpe (harian), Calmar, win rate, profit factor, rata-rata R,
losing streak terpanjang.

## AI agent dengan Claude

`ClaudeAgent` memakai strategi sebagai **pre-filter** kandidat setup. Untuk tiap kandidat, Claude
menerima snapshot pasar lalu menjawab JSON terstruktur: `take/skip`, `confidence`, `sl_atr`, `rr`, alasan.

```bash
pip install anthropic
ant auth login            # atau set ANTHROPIC_API_KEY
python run_backtest.py --source csv --csv data/XAUUSD_H1.csv --strategy confluence --agent claude --max-calls 50
```

Lalu bandingkan dengan `--agent rule` di data yang sama: kalau Claude tidak menaikkan profit factor /
Sharpe secara konsisten di beberapa periode, filter AI belum memberi nilai tambah.

Desainnya:
- **Anti-bocoran data:** snapshot dikirim tanpa tanggal dan harga diskalakan (close terakhir = 100).
  Tanpa ini, model bisa saja "ingat" pergerakan emas historis dari data latihnya dan hasil backtest jadi palsu.
- **Kontrol biaya:** Claude hanya dipanggil saat ada kandidat sinyal, dibatasi `--max-calls`, dan setiap
  keputusan di-cache di `.cache/claude/` jadi run ulang di data yang sama gratis. Default model
  `claude-opus-5-5` dengan effort `low` (ubah dengan `--model` / `--effort`).
- **Refusal fallback** server-side diaktifkan (`fallbacks: "default"`), jadi kalau model menolak satu
  request, API otomatis mencoba model cadangan.
- Kalau budget panggilan habis, kandidat di-skip (konservatif), jadi hasil tetap bisa dibandingkan.

### Bikin agent sendiri

```python
from xaubt import Agent, Decision, BacktestConfig, get_strategy, load_csv, run_backtest, compute_metrics

class MyAgent(Agent):
    name = "my_agent"
    def prepare(self, df):
        return get_strategy("confluence").prepare(df)
    def decide(self, df, i):            # hanya boleh pakai df.iloc[:i+1]
        row = df.iloc[i]
        if row.signal and row.rsi < 65:
            return Decision(int(row.signal), row.sl_dist, row.tp_dist)
        return None

df = load_csv("data/XAUUSD_H1.csv", tz_offset_hours=2)
res = run_backtest(df, MyAgent(), BacktestConfig(risk_per_trade=0.005))
print(compute_metrics(res))
```

## Langkah berikutnya yang disarankan

1. Masukkan data XAUUSD asli minimal 3–5 tahun (M15/H1) dari broker yang akan dipakai.
2. Jalankan `--walk-forward` untuk tiap metode; pilih yang out-of-sample-nya stabil, bukan yang in-sample-nya paling tinggi.
3. Uji `ClaudeAgent` di atas 1–2 metode terbaik, bandingkan dengan baseline.
4. Forward test di akun demo sebelum uang sungguhan.

> Backtest bukan jaminan hasil di masa depan. Framework ini untuk riset, bukan saran investasi.
