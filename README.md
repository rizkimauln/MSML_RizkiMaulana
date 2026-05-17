# Dicoding - Membangun Sistem Machine Learning

Proyek akhir kelas **Membangun Sistem Machine Learning (MSML)** di Dicoding. Proyek ini membangun sistem ML end-to-end untuk prediksi diabetes menggunakan dataset [Pima Indians Diabetes](https://www.kaggle.com/datasets/mathchi/diabetes-data-set), mencakup seluruh tahapan MLOps: eksperimen & preprocessing otomatis, training model dengan tracking MLflow, CI workflow dengan Docker, hingga monitoring & alerting menggunakan Prometheus dan Grafana.

## 📂 Struktur Proyek

```
SMSML_NamaAnda/
├── Eksperimen_SML_NamaAnda.txt           # Link repo GitHub
├── Workflow-CI.txt                       # Link repo GitHub
│
├── Membangun_model/
│   ├── modelling.py                      # Training model + MLflow autolog
│   ├── modelling_tuning.py               # Hyperparameter tuning + manual logging + DagsHub
│   ├── diabetes_preprocessing/           # Dataset hasil preprocessing
│   ├── screenshoot_dashboard.jpg         # Bukti MLflow tracking UI
│   ├── screenshoot_artifak.jpg           # Bukti artefak MLflow
│   ├── requirements.txt
│   └── DagsHub.txt                       # Link MLflow di DagsHub
│
├── Monitoring dan Logging/
│   ├── 1.bukti_serving.jpg               # Bukti model serving berjalan
│   ├── 2.prometheus.yml                  # Konfigurasi Prometheus
│   ├── 3.prometheus_exporter.py          # Custom exporter (10+ metrik)
│   ├── 4.bukti monitoring Prometheus/    # 10 screenshot metrik Prometheus
│   ├── 5.bukti monitoring Grafana/       # 10 screenshot metrik Grafana
│   ├── 6.bukti alerting Grafana/         # 3 rules + 3 notifikasi alert
│   └── 7.inference.py                    # Script generate traffic untuk testing
│
└── File Lain..

**Repository GitHub terkait:**
- `Eksperimen_SML_NamaAnda` — Notebook eksperimen + script preprocessing otomatis + GitHub Actions
- `Workflow-CI` — MLProject + workflow CI untuk re-training dan build Docker image

## 🛠️ Tech Stack

| Kategori | Tools |
|----------|-------|
| **Language** | Python 3.12.7 |
| **ML Library** | Scikit-Learn, Pandas, NumPy |
| **Experiment Tracking** | MLflow 2.19.0, DagsHub |
| **Visualization** | Matplotlib, Seaborn |
| **Serving** | MLflow Models, Flask |
| **CI/CD** | GitHub Actions |
| **Containerization** | Docker, Docker Hub |
| **Monitoring** | Prometheus, Grafana |
| **Notebook** | Jupyter |

## ⚙️ Instalasi & Cara Menjalankan

### 1. Clone Repository
```bash
git clone <link-repo-eksperimen>
git clone <link-repo-workflow-ci>
```

### 2. Setup Environment
```bash
conda create -n msml python=3.12.7
conda activate msml
pip install -r Membangun_model/requirements.txt
```

### 3. Jalankan Preprocessing Otomatis
```bash
cd Eksperimen_SML_NamaAnda/preprocessing
python automate_NamaAnda.py
```

### 4. Training Model + MLflow Tracking
```bash
# Terminal 1 — Jalankan MLflow UI (MLflowserve)
mlflow ui --host 127.0.0.1 --port 5000

# Atau menggunakan Pull image Docker
docker pull rizkimauln/diabetes-model:latest
docker run -p 5002:8080 --name diabetes-container-lokal username/diabetes-model:latest

# Terminal 2 — Training
cd Membangun_model
python modelling_tuning.py
```
Buka MLflow UI di http://127.0.0.1:5000

### 5. Serving Model
```bash
mlflow models serve -m "runs:/<RUN_ID>/model" --port 5002 --no-conda
```
Atau pakai Docker image dari hasil CI:
```bash
docker pull <username>/diabetes-model:latest
docker run -p 5005:8080 <username>/diabetes-model:latest
```

### 6. Monitoring Stack
```bash
# Terminal 1 — Exporter
python "Monitoring dan Logging/3.prometheus_exporter.py"

# Terminal 2 — Prometheus
prometheus --config.file="Monitoring dan Logging/2.prometheus.yml"

# Terminal 3 — Grafana
grafana-server
```
- Prometheus → http://localhost:9090
- Grafana → http://localhost:3000 (admin/admin)

### 7. Generate Traffic untuk Testing
```bash
python "Monitoring dan Logging/7.inference.py"
```

## 📊 Highlights

- ✅ Preprocessing otomatis via GitHub Actions (trigger on push)
- ✅ Hyperparameter tuning dengan GridSearchCV + manual logging MLflow
- ✅ Tracking online di DagsHub dengan 4+ artefak tambahan (confusion matrix, ROC curve, metric JSON, estimator HTML)
- ✅ CI pipeline yang otomatis train model dan push Docker image ke Docker Hub
- ✅ 10 metrik monitoring berbeda (API performance + system resource)
- ✅ 3 alerting rules di Grafana (latency, CPU, error rate)

## 👤 Credit

**Created by [rizki.mauln](https://github.com/rizki-mauln)**