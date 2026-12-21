<div align="center">

# Predictive Maintenance 24h API

**End-to-End Machine Learning System for 24-Hour Industrial Equipment Failure Prediction**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost-EB6E23?style=for-the-badge)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Kubernetes](https://img.shields.io/badge/Orchestration-Kubernetes-326CE5?style=for-the-badge&logo=kubernetes&logoColor=white)](https://kubernetes.io/)

**ROC-AUC:** `0.9999` &nbsp;|&nbsp; **PR-AUC:** `0.9949` &nbsp;|&nbsp; **ML Zoomcamp Capstone 1**

</div>

---

## Table of Contents
- [Problem Statement & Business Impact](#problem-statement--business-impact)
- [Project Objective](#project-objective)
- [Solution Architecture & Workflow](#solution-architecture--workflow)
- [Key Results](#key-results)
- [Proof & Visual Verification](#proof--visual-verification)
- [Repository Structure](#repository-structure)
- [How to Run Locally](#how-to-run-locally)
- [Docker Deployment](#docker-deployment)
- [Kubernetes Deployment (kind)](#kubernetes-deployment-kind)
- [Testing the API](#testing-the-api)
- [Limitations & Future Improvements](#limitations--future-improvements)

---

## Problem Statement & Business Impact
Unplanned downtime in industrial machinery is costly and disruptive. When critical equipment fails without warning, operations face:
- Production halts and missed delivery commitments.
- Emergency maintenance costs and expedited spare-part shipping.
- Safety risks for on-site operators.

Reactive maintenance (fixing equipment only after failure) is expensive, while rigid calendar-based schedules can waste healthy component life.

---

## Project Objective
Build a reproducible **Predictive Maintenance** pipeline that predicts whether industrial equipment will fail within the **next 24 hours** (`target_fail_24h`), exports the training logic to a standalone script, and serves predictions through a **FastAPI** service packaged with **Docker** and deployed on **Kubernetes**.

---

## Solution Architecture & Workflow
[Telemetry + Error Logs + Maintenance Records]
                     |
                     v
    1. EDA & Feature Engineering (notebook.ipynb)
       - Checked value ranges, missingness, and target imbalance
       - Built rolling 24h error signals & time since maintenance
                     |
                     v
    2. Model Training & Tuning (src/train.py)
       - Compared candidate models & tuned hyperparameters
       - Saved XGBClassifier artifact -> models/xgb_pdm_24h.bin
                     |
                     v
    3. API & Containerization (src/predict.py + Dockerfile)
       - FastAPI endpoints: /health, /predict, /docs
       - Containerized on port 8000 (pdm-api:24h)
                     |
                     v
    4. Kubernetes Rollout (k8s/deployment.yaml + k8s/service.yaml)
       - Deployed on local kind cluster (kind-pdm-cluster)
       - Verified pod status & live /health and /predict responses

---

## Key Results
| Metric | Value | Notes |
| :--- | :---: | :--- |
| **ROC-AUC** | `0.9999` | Discrimination between failure and non-failure windows |
| **PR-AUC** | `0.9949` | Precision-recall performance under class imbalance |
| **Model Artifact** | `models/xgb_pdm_24h.bin` | Trained `XGBClassifier` |

---

## Proof & Visual Verification

### 1. Kubernetes Cluster, Image Load & Running Pod
![Kubernetes Pods and Rollout](docs/kunernetes-pods.png)
- Verified `pdm-api-24h` rollout and pod status on `kind-pdm-cluster`.

### 2. Live API Verification (`/health` & `/predict`)
![API Verification Output](docs/kurbernetes%20deployment.png)
- Verified `/health` returns `ok` and `/predict` returns `fail_prob_24h` and `alert_24h`.

---

## Repository Structure
capstone1-predictive-maintenance/
├── docs/
│   ├── kubernetes-pods.png
│   └── kubernetes-deployment.png
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── models/
│   └── xgb_pdm_24h.bin
├── src/
│   ├── train.py
│   └── predict.py
├── Dockerfile
├── notebook.ipynb
├── requirements.txt
└── README.md

---

## How to Run Locally
git clone https://github.com/egasmaaeldaly-88/capstone1-predictive-maintenance.git
cd capstone1-predictive-maintenance

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python src/train.py
uvicorn src.predict:app --reload --host 127.0.0.1 --port 8000

---

## Docker Deployment
docker build -t pdm-api:24h .
docker run --rm -p 8000:8000 pdm-api:24h

---

## Kubernetes Deployment (kind)
kind create cluster --name pdm-cluster
kind load docker-image pdm-api:24h --name pdm-cluster
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl rollout status deployment/pdm-api-24h
kubectl get pods -o wide
kubectl port-forward svc/pdm-api-24h-svc 8000:8000

---

## Testing the API
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"

$body = @{
    model_name = "model1"
    features = @{
        err_roll24_sum    = 2.0
        hours_since_maint = 180.0
    }
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body

---

## Limitations & Future Improvements
- Calibrate alert thresholds against plant-specific downtime and false-alarm costs.
- Add automated data/prediction drift monitoring and retraining triggers.
- Configure ingress, TLS, authentication, and HPA for multi-replica production traffic.