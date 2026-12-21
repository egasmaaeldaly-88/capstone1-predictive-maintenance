import pickle
from pathlib import Path
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = Path("data/features_pdm.parquet")
ARTIFACT_PATH = Path("models/xgb_pdm_24h.bin")

# Adjust these cutoffs to match the actual datetime range of features_pdm.parquet
TRAIN_END_DATE = pd.Timestamp("2015-08-01 00:00:00")
VAL_END_DATE = pd.Timestamp("2015-10-01 00:00:00")

DROP_COLS = {"datetime", "machineID", "fail_type", "target_fail_24h", "last_maint_dt", "model"}


def build_features(
    split_df: pd.DataFrame,
    feature_cols: list[str],
    dummy_columns: list[str] | None = None,
    all_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    dummies = pd.get_dummies(split_df["model"], prefix="model", dtype=float)
    if dummy_columns is None:
        dummy_columns = list(dummies.columns)
    dummies = dummies.reindex(columns=dummy_columns, fill_value=0.0)

    X = pd.concat(
        [split_df[feature_cols].reset_index(drop=True), dummies.reset_index(drop=True)],
        axis=1,
    )
    if all_columns is None:
        all_columns = list(X.columns)
    X = X.reindex(columns=all_columns, fill_value=0.0)
    return X, dummy_columns, all_columns


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    train_df = df[df["datetime"] < TRAIN_END_DATE].copy()
    val_df = df[(df["datetime"] >= TRAIN_END_DATE) & (df["datetime"] < VAL_END_DATE)].copy()
    test_df = df[df["datetime"] >= VAL_END_DATE].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "One of train/val/test splits is empty. Check TRAIN_END_DATE and VAL_END_DATE "
            f"against data range: {df['datetime'].min()} -> {df['datetime'].max()}"
        )

    feature_cols = [
        c for c in df.columns if c not in DROP_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]

    X_train, dummy_cols, all_columns = build_features(train_df, feature_cols)
    y_train = train_df["target_fail_24h"].to_numpy()

    X_val, _, _ = build_features(val_df, feature_cols, dummy_cols, all_columns)
    y_val = val_df["target_fail_24h"].to_numpy()

    X_test, _, _ = build_features(test_df, feature_cols, dummy_cols, all_columns)
    y_test = test_df["target_fail_24h"].to_numpy()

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
    test_probs = model.predict_proba(X_test)[:, 1]

    val_roc_auc = float(roc_auc_score(y_val, val_probs))
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "dummy_cols": dummy_cols,
        "all_columns": all_columns,
        "train_end_date": str(TRAIN_END_DATE),
        "val_end_date": str(VAL_END_DATE),
        "metrics": {
            "val_roc_auc": round(val_roc_auc, 4),
            "val_pr_auc": round(val_pr_auc, 4),
            "test_roc_auc": round(test_roc_auc, 4),
            "test_pr_auc": round(test_pr_auc, 4),
        },
    }
    with ARTIFACT_PATH.open("wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved artifact to {ARTIFACT_PATH}")
    print(f"Val  ROC-AUC: {val_roc_auc:.4f} | PR-AUC: {val_pr_auc:.4f}")
    print(f"Test ROC-AUC: {test_roc_auc:.4f} | PR-AUC: {test_pr_auc:.4f}")


if __name__ == "__main__":
    main()