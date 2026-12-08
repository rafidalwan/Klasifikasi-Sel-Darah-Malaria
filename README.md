# Skrining Awal Malaria dari Citra Sel (MVP Riset)

Aplikasi web prototipe riset untuk mengklasifikasikan satu citra mikroskopis sel darah terpotong ke kelas **`Parasitized`** atau **`Uninfected`** beserta skor keyakinan terkalibrasi, status **`Tidak meyakinkan — perlu peninjauan manusia`**, dan waktu inferensi.

> **Peringatan penggunaan:** Hasil ini adalah prediksi model untuk citra, bukan diagnosis. Jangan gunakan sendiri untuk menentukan status kesehatan atau pengobatan. Ikuti prosedur pemeriksaan dan konsultasikan dengan tenaga kesehatan.

---

## Menjalankan Aplikasi

1. Pastikan dependensi terpasang (`flask`, `torch`, `numpy`, `pillow`, `scikit-learn`):
   ```powershell
   pip install -r requirements.txt
   ```
2. Jalankan server aplikasi:
   ```powershell
   python run.py
   # atau:
   python -m app.server
   ```
3. Buka `http://127.0.0.1:8000` di peramban.

### Konfigurasi (Variabel Lingkungan)

| Variabel | Default | Keterangan |
|---|---|---|
| `MODEL_DIR` | `models/malaria-cnn-1.0.0` | Direktori bobot (`model.pt`) dan kartu model (`model_card.json`) |
| `MAX_UPLOAD_MB` | `5` | Batas ukuran berkas unggahan (MB) |
| `RATE_LIMIT_PER_MIN` | `30` | Batas permintaan analisis per klien per menit |
| `UNINFECTED_MAX_SCORE` | *(dari kartu model)* | Ambang atas skor `P(Parasitized)` untuk keputusan `Uninfected` |
| `PARASITIZED_MIN_SCORE` | *(dari kartu model)* | Ambang bawah skor `P(Parasitized)` untuk keputusan `Parasitized` |
| `DEMO_SAMPLES` | `1` | `1` mengaktifkan pemilih citra contoh dari test set; `0` menonaktifkan |
| `OPS_LOG` | `logs/operational.jsonl` | Berkas log metrik operasional (kosongkan `""` untuk menonaktifkan) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Alamat dan port HTTP |

---

## Melatih Ulang & Mengevaluasi Model

Seluruh pipeline data dan pelatihan dapat direproduksi dari awal:

```powershell
# 1. Audit dataset, deduplikasi, pembagian per pasien (C<n>), dan cache 64x64
python -m ml.prepare_data

# 2. Pelatihan CNN, kalibrasi suhu pada validation set, pemilihan ambang, dan evaluasi test set
python -m ml.train

# 3. Ekspor citra contoh dari test set dengan nama berkas netral untuk mode demo
python -m ml.export_samples
```

Artefak yang dihasilkan:
- [`data/manifest.csv`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/data/manifest.csv) — daftar berkas, label, ID pasien (`C<n>`), split (`train`/`val`/`test`), MD5, dan dimensi.
- [`reports/data_audit.json`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/reports/data_audit.json) — hasil pemeriksaan 27.558 berkas PNG (mengabaikan `Thumbs.db`), pemeriksaan duplikasi byte, dan distribusi ukuran/rasio/tepi gelap.
- `models/malaria-cnn-1.0.0/model.pt` & `model_card.json` — bobot model, parameter prapemrosesan, suhu kalibrasi, ambang keputusan, dan metrik lengkap.
- `reports/evaluation_malaria-cnn-1.0.0.md` & `reports/failures_test.png` — laporan evaluasi independen (termasuk interval kepercayaan bootstrap per pasien 95%) dan montase kasus salah negatif/salah positif.

---

## Pengujian

```powershell
python -m unittest discover -s tests -t . -v
```

Cakupan pengujian di [`tests/test_app.py`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/tests/test_app.py):
- Citra PNG dan JPEG valid menghasilkan prediksi lengkap beserta skor dan waktu proses.
- Format tidak didukung (GIF, teks), berkas rusak/terpotong, berkas kosong, dan berkas melebihi batas ukuran ditolak dengan kode status dan pesan bahasa Indonesia yang dapat ditindaklanjuti tanpa mengeluarkan prediksi.
- Skor di antara ambang bawah dan atas menghasilkan status `inconclusive` (`Tidak meyakinkan — perlu peninjauan manusia`).
- Citra di luar karakteristik domain pelatihan (latar putih, dimensi di luar rentang, rasio ekstrem) otomatis menghasilkan status `inconclusive` beserta alasan spesifik.
- Pembatasan laju (*rate limiting*) mengembalikan HTTP 429 beserta header `Retry-After`.
- Log operasional hanya mencatat waktu, ID permintaan acak, status hasil, kode HTTP, waktu proses, dan versi model — tanpa menyimpan citra, nama berkas, atau alamat IP.

---

## Keputusan Desain & Penjawaban Pertanyaan Terbuka PRD

1. **Arsitektur & kerangka inferensi:** Web lokal berbasis Flask ([`app/server.py`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/app/server.py)) dan PyTorch CPU ([`app/inference.py`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/app/inference.py)) dengan prapemrosesan tunggal yang dibagi antara pelatihan dan inferensi di [`ml/common.py`](file:///d:/project/Project%20Pengolahan%20CItra%20Klasifikasi%20Sel%20Darah/ml/common.py).
2. **Pemisahan data tingkat pasien/slide:** Nama berkas mengikuti pola `C<n>P<m>..._cell_<k>.png` dengan 200 grup `C<n>` (150 memiliki sel `Parasitized`, 50 hanya `Uninfected`, sesuai struktur dataset NIH Malaria). Pembagian `train`/`val`/`test` (70%/15%/15%, yaitu 140/30/30 pasien) dilakukan per grup `C<n>` sehingga tidak ada kebocoran sel dari pasien yang sama antar-split.
3. **Karakteristik citra yang didukung:** Satu sel darah terpotong berlatar gelap (sisi 32–492 px, rasio sisi ≤ 2,85, fraksi piksel gelap di tepi ≥ 0,48) sesuai distribusi data pelatihan. Citra apusan penuh atau berlatar terang ditandai sebagai di luar domain dan diberi status `Tidak meyakinkan`.
4. **Kalibrasi & ambang keputusan:** Logit model dikalibrasi dengan *temperature scaling* pada *validation set*. Ambang keputusan ditetapkan secara asimetris untuk meminimalkan salah negatif yang yakin:
   - `Parasitized` bila skor terkalibrasi $\ge 0{,}80$.
   - `Uninfected` bila skor terkalibrasi $\le \min(0{,}20,\; Q_{0{,}03}(\text{skor Parasitized pada val}))$.
   - `Tidak meyakinkan — perlu peninjauan manusia` untuk seluruh skor di antaranya atau bila input di luar domain.
5. **Privasi default:** Citra dibaca langsung ke memori (`request.get_data(cache=False)`), didekode dengan verifikasi header magic byte dan batas piksel (`Image.MAX_IMAGE_PIXELS`), diinferensi, lalu ditutup tanpa pernah ditulis ke disk.

