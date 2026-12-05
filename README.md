# ErgoDesk — AI-Based Office Sitting Posture Monitoring Software

**ErgoDesk** adalah platform web berbasis **Python (Flask)** dan **HTML + CSS + Vanilla JavaScript** dengan desain bergaya Apple (*Cupertino aesthetic*) untuk memantau postur duduk kerja secara *real-time* dari sudut pandang samping (*side view* / profil kiri). Sistem mendeteksi *keypoints* tubuh menggunakan **MediaPipe Pose**, menghitung sudut biomekanis sendi, mengklasifikasikan postur duduk dengan model *Machine Learning* terbaik, mencatat durasi serta pengingat postur secara adaptif, dan menyusun ringkasan ergonomis harian lengkap dengan rekomendasi relevan yang dianalisis oleh **Groq LLM**.

---

## 1. Research Flow (Alur Penelitian & Pengembangan)

```text
[1. Audit & Sinkronisasi Data]
   Pictures_raw + Pictures_with_markers + angles CSV (85 subjek bersih, 170 sampel P5 & P6)
        │
        ▼
[2. Subject-Based Train/Test Split (80:20)]
   68 subjek Train (136 sampel)  |  17 subjek Test (34 sampel) — bebas subject leakage
        │
        ├──► [3A. Eksperimen Baseline Tabular] (models/tabular_best_model/experiment_results.json)
        │       12 fitur sudut CSV → StandardScaler + 5 model ML (RF terbaik: Acc 76,47%)
        │
        └──► [3B. Eksperimen Fitur MediaPipe Pose] (models/mediapipe_sitting_features.csv)
                Ekstraksi 170 foto side-view via MediaPipe PoseLandmarker (170/170 terdeteksi)
                → 13 fitur sudut & rasio ergonomis → StandardScaler + 4 model ML
                → RandomForest terbaik (Acc 85,29% · Macro-F1 0,8528 · ROC-AUC 0,8754)
                        │
                        ▼
[4. Integrasi & Deployment Platform ErgoDesk]
   Flask Backend (app.py, posture_engine.py, llm_analyzer.py) + Vanilla Web UI + Groq LLM
```

---

## 2. Metodologi Pemodelan Machine Learning

### 2.1 Dataset & Distribusi Kelas

Dataset difokuskan pada klasifikasi biner kualitas postur duduk tampak samping (`Y = is_ergonomic`), membandingkan pose duduk tidak ergonomis (`P5` / *uncorrected*) dan pose duduk ergonomis (`P6` / *corrected*):

| Variabel Target (`is_ergonomic`) | Label Postur | Kode Pose | Jumlah Total | Data Train | Data Test |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`0`** | `Habitual / Uncorrected` | `P5` | 85 | 68 | 17 |
| **`1`** | `Ergonomically Adjusted` | `P6` | 85 | 68 | 17 |
| **Total** | **85 Subjek Lengkap** | **`P5` & `P6`** | **170** | **136** | **34** |

- **Distribusi seimbang (50% : 50%)** baik pada data latih maupun data uji.

### 2.2 Strategi Split Data

- **Metode:** *Subject-ID-based Train/Test Split* (**80% Train : 20% Test**, `RANDOM_SEED = 42`), tanpa membagi sampel dari subjek yang sama ke dua set sekaligus (*zero data leakage*).
- **Train:** 68 subjek (`136` baris).
- **Test:** 17 subjek (`34` baris), dengan `test_subject_ids`: `[2, 3, 4, 9, 14, 15, 19, 32, 44, 45, 47, 70, 73, 77, 83, 87, 89]`.

### 2.3 Preprocessing & Ekstraksi Fitur ($X$)

1. **Sinkronisasi & Pembersihan Data:**
   - Memperbaiki urutan penamaan foto mentah dan ber-marker, menghapus koma berlebih serta typo kolom (`agnle_2` → `angle_2`), serta memvalidasi `0` nilai hilang (`NaN`).
   - Mengeluarkan subjek dengan foto ter-*crop*/label tidak lengkap dan 13 subjek *outlier* ekstrem (`|z| > 4,1`), menyisakan **85 subjek bersih**.
2. **Ekstraksi Fitur $X$ Berbasis MediaPipe Pose (`13` Fitur — Digunakan di Platform ErgoDesk):**
   Seluruh 170 foto duduk *side-view* diproses menggunakan `pose_landmarker_lite.task` (170/170 berhasil terdeteksi) untuk mengekstrak *keypoints* anatomis (`nose`, `ear`, `eye`, `shoulder`, `elbow`, `wrist`, `hip`, `knee`, `ankle`) dan menghitung **13 fitur**:
   - **9 Sudut Sendi & Orientasi (derajat):** `head_angle`, `cva_angle` (*craniovertebral angle*), `neck_angle`, `shoulder_angle`, `trunk_angle`, `lower_back_angle`, `knee_angle`, `shin_angle`, `elbow_angle`.
   - **4 Fitur Rasio & Selisih Ergonomis:** `ear_forward_norm`, `shoulder_forward_norm`, `neck_trunk_diff`, `head_neck_diff`.
3. **Fitur $X$ Tabular Pembanding (`12` Fitur — `models/tabular_best_model/experiment_results.json`):**
   - 7 sudut asli (`angle_1` s.d. `angle_7`) + 5 fitur turunan (`spine_curve_sum`, `neck_head_diff`, `hip_knee_diff`, `hip_knee_ratio`, `trunk_neck_ratio`).
4. **Standarisasi:** Seluruh fitur diskalakan menggunakan `StandardScaler()` di dalam `sklearn.pipeline.Pipeline` (di-*fit* hanya pada data `train`).

---

## 3. Model Pelatihan, Hasil Evaluasi, & Diskusi

### 3.1 Hasil Evaluasi Model Fitur MediaPipe Pose (`13` Fitur $X$ — Model Aktif)

Evaluasi dilakukan pada **34 sampel uji (17 subjek baru)**:

| Model | Accuracy | Macro-F1 | ROC-AUC | Keterangan |
| :--- | :---: | :---: | :---: | :--- |
| **RandomForest** *(n_estimators=300)* ★ | **0,8529 (85,29%)** | **0,8528** | **0,8754** | **Model terbaik (aktif di ErgoDesk)** |
| **MLP** *(hidden_layer_sizes=(64, 32))* | 0,8529 | 0,8528 | 0,9135 | Performa seimbang |
| **SVM-RBF** | 0,8235 | 0,8229 | 0,9308 | ROC-AUC tertinggi |
| **LogisticRegression** | 0,7941 | 0,7939 | 0,8339 | Baseline linear kuat |

**Detail Per-Kelas Model Terbaik (`RandomForest` — MediaPipe Pose):**

| Kelas | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `uncorrected (0)` | 0,88 | 0,82 | 0,85 | 17 |
| `corrected (1)` | 0,83 | 0,88 | 0,86 | 17 |

### 3.2 Hasil Evaluasi Baseline Tabular Sudut (`models/tabular_best_model/experiment_results.json`, `12` Fitur $X$)

Evaluasi 5 model pada *split* subjek yang sama (`136` train / `34` test):

| Model | Accuracy | Precision | Recall | F1-Score | Macro-F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RandomForest** *(n_estimators=300)* ★ | **0,7647** | **0,7368** | **0,8235** | **0,7778** | **0,7639** | **0,8564** |
| **SVM-RBF** | 0,7353 | 0,6667 | 0,9412 | 0,7805 | 0,7236 | 0,8201 |
| **MLP** *(128, 64)* | 0,7059 | 0,6842 | 0,7647 | 0,7222 | 0,7049 | 0,7232 |
| **LogisticRegression** | 0,7059 | 0,6522 | 0,8824 | 0,7500 | 0,6964 | 0,8443 |
| **DecisionTree** | 0,6176 | 0,5909 | 0,7647 | 0,6667 | 0,6092 | 0,6176 |

*Confusion Matrix `RandomForest` Tabular:* `TP = 14`, `TN = 12`, `FP = 5`, `FN = 3`.

### 3.3 Hasil Diskusi

1. **Keselarasan Fitur Latih & Webcam (*Zero Domain Mismatch*):** Dataset CSV sumber menggunakan penanda stiker tulang belakang khusus yang tidak dideteksi secara langsung oleh MediaPipe Pose. Dengan melatih model langsung pada **13 fitur sudut hasil ekstraksi MediaPipe Pose** dari foto asli, akurasi meningkat dari **76,47% → 85,29%** (+8,82%) dan Macro-F1 meningkat dari **0,7639 → 0,8528**, sekaligus memastikan fitur saat *training* dan *live webcam* identik.
2. **Validasi Bebas Kebocoran Data:** Pemisahan berbasis `subject_id` menjamin performa yang dilaporkan mencerminkan kemampuan generalisasi pada pengguna baru.
3. **Stabilitas Deteksi *Real-Time*:** Pada pemantauan langsung, sistem menerapkan *temporal hysteresis* (transisi status baru dihitung setelah konsisten) sehingga gerakan sesaat tidak langsung dianggap sebagai postur berbahaya.

---

## 4. Arsitektur Sistem & Fitur Platform ErgoDesk

### 4.1 Arsitektur Sistem

```text
[Frontend: Vanilla HTML + CSS + JS (Apple-Style UI)]
   ├── Webcam Stream (Side-View) / Sample Photo / Upload Image
   └── Canvas Skeleton & Angle Overlay + Duration Timers + Daily Summary UI
            │  (HTTP POST /api/analyze_frame, /api/daily_summary/recommendations)
            ▼
[Backend: Python Flask (app.py)]
   ├── posture_engine.py
   │     ├── MediaPipe PoseLandmarker (pose_landmarker_lite.task)
   │     ├── Kalkulasi 13 Fitur Sudut & Rasio Biomekanis
   │     └── Inferensi RandomForest Pipeline (ergodesk_mediapipe_pipeline.joblib)
   └── llm_analyzer.py
         ├── Groq LLM API (openai/gpt-oss-20b) via .env GROQ_API_KEY
         └── Fallback Biomechanical Rule Engine (jika offline)
```

### 4.2 Struktur Direktori `website/`

```text
website/
├── app.py                     # Server Flask & REST API endpoints
├── posture_engine.py          # MediaPipe Pose + kalkulasi 13 fitur + inferensi RandomForest
├── llm_analyzer.py            # Analisis ringkasan harian via Groq LLM (+ rule fallback)
├── .env                       # Konfigurasi GROQ_API_KEY & GROQ_MODEL
├── requirements.txt           # Daftar dependensi Python
├── models/
│   ├── pose_landmarker_lite.task
│   ├── ergodesk_mediapipe_pipeline.joblib
│   ├── ergodesk_mediapipe_metadata.joblib
│   ├── mediapipe_sitting_features.csv
│   └── tabular_best_model/    # Artefak eksperimen baseline tabular & experiment_results.json
├── templates/index.html       # Antarmuka utama ErgoDesk
└── static/
    ├── css/style.css          # Desain Apple-style, glassmorphism, & animasi spring
    ├── js/app.js              # Kontrol webcam, overlay skeleton, timer, & Groq summary
    └── samples/               # Foto sampel side-view untuk uji coba tanpa webcam
```

### 4.3 Fitur-Fitur Utama Platform

1. **Real-Time Sitting Posture Detection**
   - Mengakses webcam (disarankan posisi **tampak samping / profil kiri** agar selaras dengan data latih), serta menyediakan mode **Sample** dan **Upload** untuk pengujian tanpa kamera.
   - Menampilkan *overlay* skeleton MediaPipe Pose, indikator posisi *side-view*, status postur (*Ergonomically Adjusted* vs *Habitual / Uncorrected*), skor *confidence*, dan sudut langsung (*Head Angle / CVA*, *Neck Angle*, *Trunk Angle*, *Lower Back / Shoulder*).
2. **Sitting Duration Monitoring & Reminder**
   - Menghitung akumulasi waktu **Ergonomically adjusted**, **Habitual / uncorrected**, **Total monitoring**, serta frekuensi perubahan postur.
   - Dilengkapi *habitual streak progress bar* dan ambang waktu pengingat yang dapat dikonfigurasi (`15 detik` demo hingga `30 menit`) dengan notifikasi *Dynamic-Island* dan nada pengingat lembut.
3. **Daily Ergonomic Summary (Groq LLM)**
   - Menampilkan grafik distribusi donat harian, tabel rekap durasi, frekuensi postur yang perlu diperbaiki, dan rata-rata sudut *neck/trunk*.
   - Mengirimkan metrik aktual ke **Groq LLM** (`openai/gpt-oss-20b`) untuk menghasilkan **hanya rekomendasi yang relevan** dengan kondisi data pengguna (tanpa chatbot maupun prediksi penyakit).

---

## 5. Cara Menjalankan Website di Lokal

1. Buka **Command Prompt (CMD)** atau **PowerShell**, lalu masuk ke folder `website`:

```powershell
cd "c:\Users\Michael Angello\Documents\Michael\Lomba\ICIIC\website"
```

2. Jalankan server Flask menggunakan virtual environment `.venv`:

```powershell
.\.venv\Scripts\python.exe app.py
```

3. Setelah muncul `* Running on http://127.0.0.1:5000`, buka **`http://127.0.0.1:5000`** di browser. Tekan **`Ctrl + C`** di terminal untuk menghentikan server.
