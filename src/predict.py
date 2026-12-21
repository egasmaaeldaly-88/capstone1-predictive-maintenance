import os
import pickle
from pathlib import Path
from typing import Any
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict

ARTIFACT_PATH = Path("models/xgb_pdm_24h.bin")
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.5"))

with ARTIFACT_PATH.open("rb") as f:
    bundle: dict[str, Any] = pickle.load(f)

model = bundle["model"]
feature_cols: list[str] = bundle["feature_cols"]
dummy_cols: list[str] = bundle["dummy_cols"]
all_columns: list[str] = bundle["all_columns"]

app = FastAPI(title="Predictive Maintenance 24h API")


class TelemetryPayload(BaseModel):
    model_config = ConfigDict(extra="allow")
    model_name: str = "model1"
    features: dict[str, float]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: TelemetryPayload) -> dict[str, Any]:
    row = {col: float(payload.features.get(col, 0.0)) for col in feature_cols}
    df_row = pd.DataFrame([row])

    dummy_col_name = f"model_{payload.model_name}"
    for col in dummy_cols:
        df_row[col] = 1.0 if col == dummy_col_name else 0.0

    df_row = df_row.reindex(columns=all_columns, fill_value=0.0)
    prob = float(model.predict_proba(df_row)[:, 1][0])

    return {
        "fail_prob_24h": round(prob, 4),
        "alert_24h": bool(prob >= ALERT_THRESHOLD),
        "threshold_used": ALERT_THRESHOLD,
    }