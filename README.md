# Sistem Watermarking Provenance untuk Gambar Hasil GAI

Kode program Tugas Akhir *Pengembangan Sistem Digital Watermarking Berbasis PixelSeal untuk Penyisipan Informasi Provenance pada Gambar Hasil Generative Artificial Intelligence* (Tubagus Baraka Kautsar Sofiuddin, Institut Teknologi Bandung).

Sistem ini menyisipkan informasi asal-usul (*provenance*) langsung ke dalam gambar hasil GAI:

| Field | Bit | Isi |
|---|---|---|
| Versi | 4 | Versi format payload |
| Creator hash | 24 | 24 bit pertama SHA-256 dari identitas pembuat |
| Model ID | 10 | Penyedia (6 bit) dan varian model (4 bit) |
| Timestamp | 24 | Menit sejak 2020-01-01 UTC |
| Kata kunci | 42 | Tiga kata kunci *prompt* (KeyBERT, kamus 16.383 kata DiffusionDB) |

Payload 104 bit ditambah CRC-24C, dikodekan dengan kode polar (256, 128), di-*scramble*, lalu disisipkan dengan PixelSeal. Saat ekstraksi, *decoder* SCL (L = 8) dan pemeriksaan CRC memastikan sistem hanya mengembalikan payload yang valid.

## Instalasi

Membutuhkan Python 3.11 atau lebih baru.

```bash
git clone https://github.com/BarakaKautsar/TA-Provenance-Watermarking-System.git
cd TA-Provenance-Watermarking-System
pip install -r requirements-local.txt
pip install -e .
```

PixelSeal dijalankan melalui repositori [videoseal](https://github.com/facebookresearch/videoseal).

```bash
git clone https://github.com/facebookresearch/videoseal.git ~/Documents/videoseal
export VIDEOSEAL_DIR=~/Documents/videoseal
```
 
Unduh *checkpoint* PixelSeal sesuai petunjuk pada repositori videoseal, lalu simpan di folder `ckpts` dengan nama berikut:
 
```
~/Documents/videoseal/ckpts/pixelseal_checkpoint.pth
```

## Penggunaan

### Antarmuka

```bash
python app.py
```
