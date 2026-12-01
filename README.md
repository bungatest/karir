# 🎯 AI Career Planner
### Intelligent Job Title Prediction, Skill Gap Analyzer & Personalized Career Navigator

AI Career Planner adalah platform cerdas berbasis **Machine Learning (NLP)** dan **Generative AI** yang dirancang untuk membantu mahasiswa, fresh graduates, dan pencari kerja memetakan jalur karier masa depan berdasarkan **pencapaian, portofolio nyata, dan aktivitas di luar kelas**, bukan sekadar program studi secara generik.

---

## 🌟 5 Peningkatan Fitur Utama (Paling Berdampak)

### 1. 📋 Input Berbasis Pencapaian & Portofolio (Bukan Hanya Jurusan)
- **Problem**: Dua mahasiswa dari jurusan yang sama (misal *Teknik Informatika*) sering kali punya arah karier bertolak belakang tergantung aktivitas di luar kelas.
- **Solusi**: Sistem menyediakan form komprehensif untuk:
  - Latar Belakang Akademik (Jurusan, Jenjang, Institusi)
  - Pengalaman Organisasi & Kepemimpinan
  - Proyek Pribadi & Portofolio (Tools, peran, deskripsi solusi)
  - Sertifikasi & Pelatihan Industri
  - Hard Skills & Soft Skills
  - Preferensi Target (Tingkat Pengalaman, Tipe Kerja, Lokasi)
- **Dampak**: Model Machine Learning menyintesis seluruh portofolio menjadi vektor berbobot tinggi sehingga menghasilkan rekomendasi yang sangat personal dan relevan.

### 2. 🔍 Analisis Skill Gap & Roadmap Belajar 3 Bulan
- **Fitur**: Membandingkan skill yang dimiliki pengguna dengan standar benchmark industri (*Core Technical*, *Tools & Frameworks*, dan *Soft Skills*) untuk role target.
- **Visualisasi**: 
  - Skor Kesiapan Skill (Persentase Match)
  - Badge *Skill yang Sudah Dimiliki* vs *Skill Gap yang Perlu Dikejar*
- **Actionable Roadmap**: Jadwal belajar terstruktur 3 bulan (12 minggu) dengan milestone mingguan dan checklist progres belajar.

### 3. 🤖 Integrasi Generative AI (Career Fit Explainer & CV Drafter)
- **Career Fit Explainer**: Menjelaskan secara naratif *"Mengapa karier ini cocok untukmu?"* dengan mengaitkan proyek dan kepanitiaan pengguna dengan kebutuhan industri.
- **AI CV / LinkedIn Summary Drafter**: Menghasilkan 3 variasi ringkasan profil profesional (Profesional, Berorientasi Dampak, dan Berfokus Keahlian Teknis) sepanjang 3-4 kalimat siap pakai.
- **Interactive Career Coach**: Asisten chat interaktif untuk persiapan interview, review portofolio, dan strategi karier.
- **Dual Mode**: Mendukung **Gemini API** langsung, serta memiliki *Intelligent Offline Generator* otomatis saat berjalan tanpa API key.

### 4. 💼 Pencarian Lowongan Kerja Dinamis & Terfilter
- Menampilkan kartu lowongan kerja yang relevan dengan target karier.
- **Filter Interaktif**:
  - Tingkat Pengalaman (*Internship / Magang*, *Fresh Graduate*, *Entry-Level*, *Mid-Level*)
  - Tipe Kerja (*Remote*, *Hybrid*, *On-site*)
  - Lokasi (*Jakarta*, *Bandung*, *Surabaya*, *Bali*, *Remote Global*)
- **Fitur Live Match**: Menghitung persentase kecocokan skill kandidat terhadap lowongan.
- **Tautan Langsung**: Tombol pencarian langsung ke **LinkedIn Jobs**, **Google Jobs**, dan **JobStreet** dengan kata kunci dan filter yang telah disesuaikan secara otomatis.

### 5. 📥 Ekspor Hasil (Career Plan Summary PDF)
- Tombol 1-klik untuk mengunduh dokumen **Career Plan Summary (PDF)** resmi dan rapi.
- Berisi: Ringkasan Profil Pengguna, Rekomendasi Jalur Karier & Skor ML, Analisis Skill Gap, Roadmap Belajar 3 Bulan, dan Lowongan Pekerjaan Rekomendasi.
- Dibuat menggunakan library **ReportLab** berstandar industri.

---

## 🏗️ Arsitektur & Cara Kerja Sistem

```
                                [ User Input ]
             (Jurusan, Organisasi, Proyek, Sertifikasi, Skills)
                                      │
                                      ▼
                      [ Profile Synthesis Engine ]
                   (career_engine.synthesize_profile)
                                      │
               ┌──────────────────────┴──────────────────────┐
               ▼                                             ▼
    [ TF-IDF Vectorizer ]                          [ Cosine Similarity ]
               │                                             │
               ▼                                             ▼
 [ Calibrated Linear SVM Classifier ]                [ Skill Matrix Matching ]
     (Akurasi: 87.3% - 401 Kelas)                            │
               │                                             │
               ▼                                             ▼
   [ Top Career Recommendations ]                  [ In-Demand Skill Analysis ]
               │                                             │
               └──────────────────────┬──────────────────────┘
                                      ▼
                        [ Interactive Capabilities ]
         ┌────────────────────────────┼────────────────────────────┐
         ▼                            ▼                            ▼
 [ Skill Gap Analyzer ]      [ Generative AI Coach ]      [ Dynamic Jobs Board ]
   & 3-Month Roadmap           (Gemini + CV Drafter)         (Filtered + URLs)
         │                            │                            │
         └────────────────────────────┼────────────────────────────┘
                                      ▼
                         [ Export Career Plan PDF ]
                             (ReportLab Engine)
```

---

## 📂 Struktur Direktori Proyek

```
AI_Career_Planner-main/
│
├── app/
│   ├── career_engine.py       # Core Engine: Profil, ML Predict, Gap Analysis, Roadmap, Jobs, PDF
│   ├── inference.py           # Backwards-compatible CareerAI wrapper
│   ├── streamlit_app.py       # Streamlit Web Application (6 Tabs Interaktif)
│   └── style/
│       └── style_streamlit.css# Desain CSS responsif, card UI, skill badges
│
├── data/
│   ├── processed/
│   │   └── Clean Dataset/
│   │       └── cleaned_data.csv   # Dataset pasar kerja teroptimasi (~8.8 MB)
│   └── raw/
│
├── models/
│   ├── best_model.joblib          # Calibrated Linear SVM Classifier (167 MB)
│   ├── label_encoder.joblib       # Label Encoder kelas pekerjaan
│   ├── tfidf_vectorizer.joblib    # TF-IDF Feature Extractor
│   ├── skill_vectorizer.joblib    # Skill Feature Extractor (Vocab 15.000)
│   └── model_logistic_regression.joblib
│
├── requirements.txt           # Dependensi Python
└── README.md                  # Dokumentasi Proyek
```

---

## 🚀 Panduan Menjalankan Aplikasi

### 1. Prasyarat
Pastikan Python 3.10 - 3.12 telah terpasang di sistem operasi Anda.

### 2. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 3. Menjalankan Aplikasi Streamlit
Jalankan perintah berikut dari root folder proyek:
```bash
streamlit run app/streamlit_app.py
```

Aplikasi akan otomatis terbuka di browser pada alamat: `http://localhost:8501`.

---

## 💡 Quick Demo (Contoh Penggunaan)
1. Buka aplikasi, lalu di **Sidebar kiri**, pilih salah satu contoh profil pada menu **"⚡ Coba Contoh Profil Instan"**:
   - *Bunga - AI/ML & RAG Developer (Teknik Informatika)*
   - *Andi - Data & Business Analyst (Sistem Informasi)*
   - *Siti - UI/UX & Web Developer (Ilmu Komputer)*
2. Klik tombol **"📥 Muat Data Contoh Ini"**.
3. Di **Tab 1: Profil & Portofolio**, klik **"🚀 Analisis Profil & Jalankan Machine Learning"**.
4. Jelajahi hasil di:
   - **Tab 2: Rekomendasi Karier**: Lihat skor kecocokan ML dan pilih target peran.
   - **Tab 3: Skill Gap & Roadmap**: Pelajari skill yang kurang dan ikuti rencana 3 bulan.
   - **Tab 4: Lowongan Terfilter**: Filter lowongan berdasarkan magang/fresh grad dan tipe kerja.
   - **Tab 5: AI Career Coach**: Baca ulasan kecocokan, salin draf CV, dan ajukan pertanyaan.
   - **Sidebar**: Klik **"📥 Download Career Plan (PDF)"** untuk mengunduh laporan rapi.

---
© 2026 AI Career Planner — Built with Streamlit, Scikit-Learn Machine Learning & Generative AI.
