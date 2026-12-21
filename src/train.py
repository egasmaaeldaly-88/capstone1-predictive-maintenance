import pickle
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = Path("data/features_pdm.parquet")
ARTIFACT_PATH = Path("models/xgb_pdm_24h.bin")
CUTOFF_DATE = pd.Timestamp("2015-10-01 00:00:00")
DROP_COLS = {"datetime", "machineID", "fail_type", "target_fail_24h", "last_maint_dt", "model"}


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])

    train_df = df[df["datetime"] < CUTOFF_DATE].copy()
    val_df = df[df["datetime"] >= CUTOFF_DATE].copy()

    train_dummies = pd.get_dummies(train_df["model"], prefix="model", dtype=float)
    val_dummies = pd.get_dummies(val_df["model"], prefix="model", dtype=float).reindex(
        columns=train_dummies.columns, fill_value=0.0
    )

    feature_cols = [
        c for c in df.columns if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]

    X_train = pd.concat(
        [train_df[feature_cols].reset_index(drop=True), train_dummies.reset_index(drop=True)],
        axis=1,
    )
    y_train = train_df["target_fail_24h"].to_numpy()

    X_val = pd.concat(
        [val_df[feature_cols].reset_index(drop=True), val_dummies.reset_index(drop=True)],
        axis=1,
    )
    y_val = val_df["target_fail_24h"].to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)

    val_probs = model.predict_proba(X_val)[:, 1]
    roc_auc = float(roc_auc_score(y_val, val_probs))
    pr_auc = float(average_precision_score(y_val, val_probs))

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "dummy_cols": list(train_dummies.columns),
        "all_columns": list(X_train.columns),
        "cutoff_date": str(CUTOFF_DATE),
        "metrics": {"val_roc_auc": round(roc_auc, 4), "val_pr_auc": round(pr_auc, 4)},
    }
    with ARTIFACT_PATH.open("wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved artifact to {ARTIFACT_PATH}")
    print(f"Validation ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")


if __name__ == "__main__":
    main()
