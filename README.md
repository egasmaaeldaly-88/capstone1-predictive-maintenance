<div align="center">

# 🛠️ Predictive Maintenance 24h API

**End-to-End Machine Learning System for 24-Hour Industrial Equipment Failure Prediction**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-EB6E23?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![pytest](https://img.shields.io/badge/Tests-2%20Passed-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](https://kubernetes.io/)

**Val ROC-AUC:** `1.0000` &nbsp;|&nbsp; **Test ROC-AUC:** `0.9999` &nbsp;|&nbsp; **Test PR-AUC:** `0.9946` &nbsp;|&nbsp; **ML Zoomcamp Capstone 1**

</div>

---

## 📑 Table of Contents
- [Problem Statement & Business Impact](#-problem-statement--business-impact)
- [Project Objective](#-project-objective)
- [Solution Architecture & Workflow](#-solution-architecture--workflow)
- [Key Results](#-key-results)
- [Proof & Visual Verification](#-proof--visual-verification)
- [Repository Structure](#-repository-structure)
- [How to Run Locally](#-how-to-run-locally)
- [Automated API Testing](#-automated-api-testing)
- [Configurable Alert Threshold](#-configurable-alert-threshold)
- [Data Drift Monitoring (PSI)](#-data-drift-monitoring-psi)
- [Docker Deployment](#-docker-deployment)
- [Kubernetes Deployment (kind)](#-kubernetes-deployment-kind)
- [Testing the API](#-testing-the-api)
- [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 🚨 Problem Statement & Business Impact
Unplanned downtime in industrial machinery is costly and disruptive. When critical equipment fails without warning, operations face:
- Production halts and missed delivery commitments.
- Emergency maintenance costs and expedited spare-part shipping.
- Safety risks for on-site operators.

Reactive maintenance (fixing equipment only after failure) is expensive, while rigid calendar-based schedules can waste healthy component life.

---

## 🎯 Project Objective
Build a reproducible **Predictive Maintenance** pipeline that predicts whether industrial equipment will fail within the **next 24 hours** (`target_fail_24h`), exports the training logic to a standalone script with a **time-based 3-way split (`train` / `val` / `test`)**, and serves predictions through a **FastAPI** service with a **configurable alert threshold**, **automated tests**, and **PSI drift monitoring**, packaged with **Docker** and deployed on **Kubernetes (with HPA)**.

---

## 🏗️ Solution Architecture & Workflow
```text
[Telemetry + Error Logs + Maintenance Records]
                     |
                     v
1. EDA & Feature Engineering (notebook.ipynb)
  - Checked value ranges, missingness, and target imbalance
  - Built rolling 24h error signals & time since maintenance
                     |
                     v
2. Model Training & Tuning (src/train.py)
  - Strict time-based 3-way split (train / val / test)
  - Compared candidate models & tuned hyperparameters
  - Saved XGBClassifier artifact -> models/xgb_pdm_24h.bin
                     |
                     v
3. API, Tests & Monitoring (src/predict.py + tests/ + scripts/)
  - FastAPI endpoints: /health, /predict (ALERT_THRESHOLD), /docs
  - Automated pytest suite (2 passed) & PSI drift check script
                     |
                     v
4. Containerization & Kubernetes Rollout (Dockerfile + k8s/)
  - Containerized on port 8000 (pdm-api:24h)
  - Deployed on local kind cluster (kind-pdm-cluster) with HPA (1 to 3 replicas)
  - Verified pod status & live /health and /predict responses
```

---

## 📊 Key Results
| Split / Metric | ROC-AUC | PR-AUC | Notes |
| :--- | :---: | :---: | :--- |
| **Validation** | `1.0000` | `0.9983` | Time-based validation split |
| **Test (held-out)** | `0.9999` | `0.9946` | Final unseen time window |
| **Model Artifact** | — | — | `models/xgb_pdm_24h.bin` (`XGBClassifier`) |

---

## 📸 Proof & Visual Verification

### 1. Kubernetes Cluster, Image Load & Running Pod
![Kubernetes Pods and Rollout](docs/kunernetes-pods.png)
- Verified `pdm-api-24h` rollout and pod status on `kind-pdm-cluster`.

### 2. Live API Verification (`/health` & `/predict`)
![API Verification Output](docs/kurbernetes%20deployment.png)
- Verified `/health` returns `ok` and `/predict` returns `fail_prob_24h` and `alert_24h`.

---

## 📁 Repository Structure
```text
capstone1-predictive-maintenance/
├── data/
│   ├── features_pdm.parquet
│   ├── PdM_errors.csv
│   ├── PdM_failures.csv
│   ├── PdM_machines.csv
│   ├── PdM_maint.csv
│   └── PdM_telemetry.csv
├── docs/
│   ├── kunernetes-pods.png
│   └── kurbernetes deployment.png
├── k8s/
│   ├── deployment.yaml
│   ├── hpa.yaml
│   └── service.yaml
├── models/
│   └── xgb_pdm_24h.bin
├── scripts/
│   └── check_drift.py
├── src/
│   ├── train.py
│   └── predict.py
├── tests/
│   └── test_api.py
├── Dockerfile
├── notebook.ipynb
├── requirements.txt
└── README.md
```

---

## 💻 How to Run Locally
```powershell
git clone https://github.com/egasmaaeldaly-88/capstone1-predictive-maintenance.git
cd capstone1-predictive-maintenance

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

python -m src.train
uvicorn src.predict:app --reload --host 127.0.0.1 --port 8000
```

---

## ✅ Automated API Testing
Run the automated `pytest` suite inside the activated `.venv`:
```powershell
python -m pytest -q
```
Verified output:
```text
2 passed
```

---

## 🎚️ Configurable Alert Threshold
`src/predict.py` supports dynamic alert thresholding via the `ALERT_THRESHOLD` environment variable (and returns `threshold_used` in the `/predict` response):
```powershell
$env:ALERT_THRESHOLD="0.25"
uvicorn src.predict:app --host 127.0.0.1 --port 8000
```

---

## 📉 Data Drift Monitoring (PSI)
`scripts/check_drift.py` computes the Population Stability Index (PSI) between a reference and current feature JSON snapshot:
```powershell
python scripts/check_drift.py ref.json cur.json
```
Example output on synthetic shifted distributions:
```json
{
  "err_roll24_sum": {
    "psi": 8.0987,
    "status": "high_drift"
  },
  "hours_since_maint": {
    "psi": 5.8746,
    "status": "high_drift"
  }
}
```

---

## 🐳 Docker Deployment
```powershell
docker build -t pdm-api:24h .
docker run --rm -p 8000:8000 pdm-api:24h
```

---

## ☸️ Kubernetes Deployment (kind)
```powershell
kind create cluster --name pdm-cluster
kind load docker-image pdm-api:24h --name pdm-cluster
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
kubectl rollout status deployment/pdm-api-24h
kubectl get pods -o wide
kubectl port-forward svc/pdm-api-24h-svc 8000:8000
```
- `k8s/hpa.yaml` defines `autoscaling/v2` `HorizontalPodAutoscaler` (`pdm-api-24h-hpa`) scaling from `1` to `3` replicas.

---

## 🧪 Testing the API
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

$body = @{
    model_name = "model1"
    features = @{
        err_roll24_sum    = 2.0
        hours_since_maint = 180.0
    }
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

---

## 🔭 Limitations & Future Improvements
- **Completed in this repository:** time-based 3-way split (`train` / `val` / `test`), configurable `ALERT_THRESHOLD`, automated API tests (`pytest`), PSI drift monitoring script (`scripts/check_drift.py`), and Kubernetes HPA manifest (`k8s/hpa.yaml`).
- **Production follow-ups:** calibrate alert thresholds against plant-specific downtime and false-alarm costs, wire automated retraining triggers on drift alerts, and configure ingress, TLS, and authentication for multi-replica production traffic.