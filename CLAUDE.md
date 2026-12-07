# confluence-video

Repo transit video Reels harian **Confluence Gold** (@confluence.gold.id) sebelum dijadwalkan lewat Metricool. Isinya cuma video, tanpa kode. Jangan scan atau baca file di `videos/`: semua yang perlu diketahui ada di file ini dan `README.md`.

## Struktur
- `videos/YYYY-MM-DD-judul-pakai-strip.mp4`: satu file per video. Judulnya slug huruf kecil, contoh `2026-12-07-fed-cpi-hari-yang-sama.mp4`.
- `README.md`: penjelasan singkat repo.

## Alur
- Video di-upload oleh scheduled task "Riset Pagi Lisa", **hanya setelah owner ACC**. Jangan upload video yang belum di-ACC.
- Link publik buat Metricool diambil dari branch `main`:
  `https://raw.githubusercontent.com/jovianch123/confluence-video/main/videos/<file>.mp4`
  Jadi videonya harus sudah ada di `main` sebelum link dipakai.
- Video yang sudah tayang lebih dari 7 hari dihapus supaya repo tetap kecil.

## Commit
- Satu video, satu commit. Pesan commit: `Video YYYY-MM-DD: <judul singkat>`.
