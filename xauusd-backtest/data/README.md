Taruh file CSV data XAUUSD di sini (tidak ikut di-commit).

Format yang didukung otomatis:
- Export MetaTrader 5 (History Center / Copy Rates): kolom `<DATE> <TIME> <OPEN> <HIGH> <LOW> <CLOSE> <TICKVOL> ...` (tab-separated)
- CSV umum: kolom `time` / `datetime` / `date`, lalu `open, high, low, close`, opsional `volume`

Asumsi zona waktu: UTC. Kalau data broker kamu GMT+2/+3, pakai `--tz-offset 2` (atau 3) supaya filter sesi London/NY benar.
