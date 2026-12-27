# 🛵 Klasifikasi Sentimen Ulasan Maxim Indonesia
### BiLSTM vs IndoBERT dengan Explainable AI (LIME)

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-red) ![Flask](https://img.shields.io/badge/Flask-black)

<div align="center">
<img src="https://img.shields.io/badge/Accuracy-91.21%25-brightgreen"> <img src="https://img.shields.io/badge/Model-2-blue"> <img src="https://img.shields.io/badge/Kelas-3-purple">
</div>

---
## 📋 Daftar Isi
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Arsitektur Model](#%EF%B8%8F-arsitektur-model)
- [Perbandingan Performa](#-perbandingan-performa-data-uji-6812)
- [Analisis Error](#-analisis-error)
- [LIME](#-explainable-ai-lime)
- [Instalasi](#-instalasi)
- [Live Demo](#-live-demo)
- [Struktur Proyek](#-struktur-proyek)
---

## 🎯 Overview
Proyek ini mengklasifikasikan ulasan aplikasi ride-hailing Maxim menjadi **negatif**, **netral**, atau **positif**, membandingkan dua model deep learning, dan menjelaskan prediksinya dengan LIME.

- **Mata kuliah:** Machine Learning (Ujian Akhir Praktikum)
- **Institusi:** Universitas Muhammadiyah Malang

---

## 📊 Dataset
- **Aplikasi:** [Maxim di Google Play](https://play.google.com/store/apps/details?id=com.taxsee.taxsee)
- **Sumber unduhan CSV:** [https://www.kaggle.com/datasets/pandaa12/maxim-app-reviews-indonesia-google-play-store]
- **Label:** rating 1–2 negatif, 3 netral, 4–5 positif

| Tahap | Jumlah |
|---|---|
| Data mentah | 100.000 |
| Unik setelah dibersihkan | 45.408 |
| Total setelah augmentasi data latih | 54.349 |

**Preprocessing:** huruf kecil, hapus URL/angka/tanda baca/emoji, normalisasi slang, hapus duplikat. Kata negasi dipertahankan.
**Pembagian:** 70% latih, 15% validasi, 15% uji. Augmentasi (tukar, hapus, sinonim) hanya pada kelas minoritas data latih, dalam batas 1:4.

---

## 🏗️ Arsitektur Model

### 1️⃣ BiLSTM
```
Token (maks. 64)
  ↓ Embedding(128)
  ↓ BiLSTM(128 × 2 arah)
  ↓ Dropout(0.4)
  ↓ Dense(3)
```
Adam (lr 0.001), batch 64, class weight dan early stopping pada model awal.

### 2️⃣ IndoBERT
```
Token (maks. 96)
  ↓ indobenchmark/indobert-base-p1 (pretrained)
  ↓ Classification head(3)
```
AdamW (lr 3e-5 terpilih dari 2e-5 dan 3e-5), batch 32, 4 epoch.

---

## 🏆 Perbandingan Performa (Data Uji: 6.812)

| Model | Accuracy | Precision macro | Recall macro | F1 macro | F1 weighted |
|---|---|---|---|---|---|
| BiLSTM | 85,69% | 0,6099 | 0,5982 | 0,6022 | 0,8575 |
| **IndoBERT** | **91,21%** | **0,6550** | **0,6749** | **0,6637** | **0,9125** |
| Ensemble | 91,21% | 0,6531 | 0,6725 | 0,6615 | 0,9123 |

![Perbandingan metrik](assets/perbandingan_metrik.png)

| F1 per kelas | Negatif | Netral | Positif |
|---|---|---|---|
| BiLSTM | 0,6962 | 0,1818 | 0,9286 |
| IndoBERT | 0,8389 | 0,1880 | 0,9643 |

---

## 🔍 Analisis Error
![Confusion matrix](assets/confusion_matrix.png)

| Label asli → prediksi | BiLSTM | IndoBERT |
|---|---|---|
| Negatif → positif | 330 | 54 |
| Netral → negatif | 93 | 144 |
| Netral → positif | 101 | 56 |
| Positif → negatif | 195 | 165 |

- IndoBERT jauh lebih jarang menganggap keluhan sebagai pujian.
- **Kelas netral lemah:** IndoBERT hanya benar 44 dari 244. Kemungkinan karena datanya sedikit dan isi ulasan rating 3 bercampur.
- Ensemble tidak meningkatkan hasil, sehingga IndoBERT dipilih.

**Keterbatasan:** label berasal dari rating, dan class weight tidak dipakai pada IndoBERT sehingga perlakuan latih kedua model tidak sama.

---

## 💡 Explainable AI (LIME)
Contoh: _"driver nya ramah tapi aplikasinya sering error dan lama sekali"_. Kedua model memprediksi netral. Hijau mendukung prediksi, merah melawan.

| BiLSTM | IndoBERT |
|---|---|
| ![LIME BiLSTM](assets/lime_bilstm.png) | ![LIME IndoBERT](assets/lime_indobert.png) |

---

## 🎨 Fitur Web
Input ulasan, pilihan model, probabilitas tiap kelas, penjelasan LIME, dan dasbor pastel yang responsif.

## 🚀 Instalasi
```bash
git clone URL_REPOSITORI_KAMU
cd NAMA_FOLDER
pip install -r requirements.txt
python app.py
```
Buka `http://localhost:7860`. Letakkan `bilstm.pt` dan folder `indobert_maxim/` di folder proyek (tidak disimpan di GitHub karena ukurannya).

## ☁️ Deploy (Streamlit Community Cloud)
1. Unggah isi folder `indobert_maxim/` ke repositori model di Hugging Face.
2. Ganti `USERNAME/indobert-maxim` di `deploy/streamlit_app.py`.
3. Di share.streamlit.io pilih repositori ini, main file `deploy/streamlit_app.py`, Python 3.12.

## 🌐 Live Demo
_tautan demo :_https://uap-ml-066-ccwfrop8gtvxfvcaprcnsy.streamlit.app/

## 📁 Struktur Proyek
```
├── assets/            # grafik untuk README
├── deploy/            # versi Streamlit
├── indobert_maxim/    # file model IndoBERT
├── source_code/       # notebook pelatihan
├── templates/         # index.html (tampilan web)
├── .gitignore
├── README.md
├── app.py             # backend Flask
├── bilstm.pt          # model BiLSTM
├── preprocess.py      # pembersihan teks
└── requirements.txt
```

## 🛠️ Teknologi
Python, PyTorch, Transformers, LIME, scikit-learn, pandas, Flask

## 👤 Penyusun
Fany Fauzah – 202310370311066 – @Fanyfauzah
