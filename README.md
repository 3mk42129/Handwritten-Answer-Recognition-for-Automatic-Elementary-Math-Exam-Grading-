# Handwritten Answer Recognition for Automatic Elementary Math Exam Grading

Membaca persamaan aritmetika tulisan tangan siswa SD (contoh `19+20=39`) dari gambar, lalu menilai benar atau salahnya per soal.

Model hanya membaca teks persamaan. Penilaian benar atau salah dilakukan terpisah dengan aturan yang pasti, bukan oleh model.

## Pendekatan

Tiga model dibandingkan pada test set yang sama:

- **CNN-CTC**: CNN dari nol dengan loss CTC
- **CRNN-CTC**: CNN + BiLSTM dari nol dengan loss CTC
- **TrOCR-small-handwritten**: model transformer pretrained yang di-fine-tune

Charset: `0123456789+-*/=`. Simbol `x` dan `×` dibaca sebagai `*`, sedangkan `:` dan `÷` dibaca sebagai `/`.

## Notebook

Jalankan berurutan:

| Notebook | Isi |
|---|---|
| `notebooks/[01] Data-Preprocessing.ipynb` | Menggabungkan dataset publik digit dan simbol tulisan tangan menjadi gambar karakter 48x48 yang bersih |
| `notebooks/[02] Synthetic-Lines.ipynb` | Menyusun karakter menjadi baris persamaan sintetis (train 60.000, val 3.000, test 3.000) |
| `notebooks/[03] Train-CTC-Transformer.ipynb` | Training, evaluasi di test set, dan export ketiga model |

`notebooks/legacy/` berisi notebook lama sebagai arsip.

## Menjalankan

Training dilakukan di Kaggle Notebook (GPU T4 x2):

1. Upload dataset baris persamaan (folder `train/`, `val/`, `test/`, `labels.csv`, `info.json`) sebagai Kaggle Dataset.
2. Pasang dataset itu di notebook `[03]`, pilih GPU T4 x2, dan nyalakan Internet.
3. Jalankan **Save & Run All**.

Untuk lokal:

```bash
pip install -r requirements.txt
```

Dataset dan checkpoint tidak disimpan di repo ini.

## Status

Run penuh notebook `[03]` setelah perbaikan terakhir: belum dijalankan.
