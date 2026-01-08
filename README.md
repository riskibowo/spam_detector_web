# Spam Detector Web App 🛡️

Aplikasi web cerdas untuk mendeteksi pesan spam menggunakan Deep Learning (BiLSTM).

## 🚀 Cara Menjalankan

Ikuti langkah-langkah berikut untuk menjalankan project di Windows:

### 1. Persiapan Environment
Buka terminal (PowerShell atau Command Prompt) di folder project ini, lalu aktifkan Virtual Environment:

**PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Command Prompt (CMD):**
```cmd
.\.venv\Scripts\activate.bat
```

### 2. Instalasi Dependensi (Jika belum)
Jika dependensi belum terinstall, jalankan:
```bash
pip install flask tensorflow pandas scikit-learn nltk
```

### 3. Jalankan Aplikasi
Jalankan file `app.py`:
```bash
python app.py
```

### 4. Buka di Browser
Setelah server berjalan, buka browser dan akses link berikut:
`http://127.0.0.1:5000`

## 🛠️ Teknologi yang Digunakan
- **Backend**: Flask (Python)
- **AI Model**: TensorFlow/Keras (BiLSTM)
- **Frontend**: HTML/CSS
- **Data**: Pandas & Scikit-learn

## 📂 Struktur Folder Utama
- `app.py`: Server Flask & API Prediksi.
- `train_model.py`: Script untuk melatih ulang model.
- `model.h5`: Model AI yang sudah dilatih.
- `tokenizer.pickle`: Tokenizer untuk memproses teks.
- `templates/`: Folder berisi file tampilan web (`index.html`).
