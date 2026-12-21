# Predictive Maintenance 24h API (Capstone 1)

Predicts 24-hour industrial equipment failure (`target_fail_24h`) using `XGBClassifier` (`ROC-AUC = 0.9999`, `PR-AUC = 0.9949`) served via FastAPI.

## Problem Description
Industrial equipment downtime is costly when failures occur unexpectedly. This project builds a supervised 24-hour failure prediction pipeline from historical telemetry, error logs, and maintenance records, exports a reproducible training script, and serves predictions through a FastAPI inference service.

## Repository Structure
- `notebook.ipynb` — EDA, feature engineering, model comparison, and hyperparameter tuning
- `src/train.py` — trains and exports `models/xgb_pdm_24h.bin`
- `src/predict.py` — FastAPI service (`/health`, `/predict`, `/docs`)
- `Dockerfile` — container build on port `8000`
- `k8s/deployment.yaml` — Kubernetes Deployment manifest (`pdm-api-24h`)
- `k8s/service.yaml` — Kubernetes ClusterIP Service manifest (`pdm-api-24h-svc`)
- `docs/kubernetes-pods.png` — `kind` cluster load, rollout, pods status, and `port-forward` proof
- `docs/kubernetes-deployment.png` — `/health` and `/predict` verification output
- `requirements.txt` — pinned Python dependencies

## Environment Setup & Local Run
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/train.py
    uvicorn src.predict:app --reload --host 127.0.0.1 --port 8000

## Docker
    docker build -t pdm-api:24h .
    docker run --rm -p 8000:8000 pdm-api:24h

## Kubernetes (`kind` + `kubectl`)
    kind create cluster --name pdm-cluster
    kind load docker-image pdm-api:24h --name pdm-cluster
    kubectl apply -f k8s/deployment.yaml
    kubectl apply -f k8s/service.yaml
    kubectl rollout status deployment/pdm-api-24h
    kubectl get pods -o wide
    kubectl port-forward svc/pdm-api-24h-svc 8000:8000

## Test Requests & Expected Responses
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/health"
    # Expected:
    # status
    # ------
    # ok

    $body = @{ model_name = "model1"; features = @{ err_roll24_sum = 2.0; hours_since_maint = 180.0 } } | ConvertTo-Json
    Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
    # Expected:
    # fail_prob_24h alert_24h
    # ------------- ---------
    #        0.3137     False

## Proof Screenshots
- Pods & rollout (`docs/kubernetes-pods.png`): `pdm-api-24h-544c69d968-j2vrv` in `Running` (`1/1`) state on `kind-pdm-cluster`.
- API verification (`docs/kubernetes-deployment.png`): `/health` returned `ok` and `/predict` returned `fail_prob_24h: 0.3137`, `alert_24h: False`.