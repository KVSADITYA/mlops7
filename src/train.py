"""Task 3: model development, evaluation, MLflow registry.

Design
- Features are READ from the feature store (features/*.csv) -> feature reuse.
- Common validation set = 20% of regular rows + 20% of festival rows (stratified), used for tuning
  and production-model selection. Held-out set (features_holdout.csv) is only REPORTED.
- V1 model (baseline): Logistic Regression trained on regular training rows (V1).
- V2 model: Random Forest trained on V1 + festival training rows (V2); small tuning on validation F1.
"""
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.pipeline import MODEL_COLUMNS, TARGET, build_preprocessor

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "ecommerce-return-prediction"
MODEL_NAME = "return_model"
FEATURE_DIR = Path("features")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
SEED = 42


# ---------------------------------------------------------------- data
def load_data():
    """Read engineered features from the feature store and build train/validation/holdout sets."""
    f_v1 = pd.read_csv(FEATURE_DIR / "features_v1.csv")
    f_v2 = pd.read_csv(FEATURE_DIR / "features_v2.csv")
    holdout = pd.read_csv(FEATURE_DIR / "features_holdout.csv")

    assert not set(holdout.order_id) & set(f_v2.order_id), "held-out leakage!"

    # stratify on condition x target so validation covers both shopping conditions
    strat = f_v2["is_festival"].astype(str) + f_v2[TARGET]
    train_ids, val_ids = train_test_split(f_v2["order_id"], test_size=0.2, stratify=strat, random_state=SEED)
    val = f_v2[f_v2.order_id.isin(val_ids)]
    train_v2 = f_v2[f_v2.order_id.isin(train_ids)]
    train_v1 = f_v1[f_v1.order_id.isin(train_ids)]          # V1 data only (regular), same split
    return train_v1, train_v2, val, holdout


def xy(df):
    return df[MODEL_COLUMNS], (df[TARGET] == "Yes").astype(int)


# ---------------------------------------------------------------- metrics
def metrics_for(model, df):
    X, y = xy(df)
    pred = model.predict(X)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "n": int(len(df)),
    }


def full_report(model, df):
    return {"overall": metrics_for(model, df),
            "regular": metrics_for(model, df[df.is_festival == 0]),
            "festival": metrics_for(model, df[df.is_festival == 1])}


# ---------------------------------------------------------------- models
def train_baseline(train_v1):
    model = Pipeline([("prep", build_preprocessor()),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])
    X, y = xy(train_v1)
    return model.fit(X, y)


RF_GRID = [dict(n_estimators=200, max_depth=6, min_samples_leaf=3),
           dict(n_estimators=300, max_depth=10, min_samples_leaf=2),
           dict(n_estimators=300, max_depth=None, min_samples_leaf=1)]


def train_v2_model(train_v2, val):
    """Random Forest on V2; pick params by VALIDATION F1 (held-out never touched)."""
    X, y = xy(train_v2)
    Xv, yv = xy(val)
    best, best_f1, best_params = None, -1, None
    for params in RF_GRID:
        m = Pipeline([("prep", build_preprocessor()),
                      ("clf", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1, **params))])
        m.fit(X, y)
        f1 = f1_score(yv, m.predict(Xv))
        print(f"  RF {params} -> val F1 {f1:.3f}")
        if f1 > best_f1:
            best, best_f1, best_params = m, f1, params
    return best, best_params


# ---------------------------------------------------------------- MLflow
def log_and_register(model, run_name, params, val_rep, hold_rep, data_version):
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({**params, "data_version": data_version})
        mlflow.log_metric("val_f1", val_rep["overall"]["f1"])
        for cond in ["overall", "regular", "festival"]:
            for k in ["precision", "recall", "f1"]:
                mlflow.log_metric(f"holdout_{cond}_{k}", hold_rep[cond][k])
        mlflow.log_dict(hold_rep, "holdout_report.json")
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", MODEL_NAME)
    return mv.version


def run_training():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    train_v1, train_v2, val, holdout = load_data()
    print(f"train_v1={len(train_v1)} train_v2={len(train_v2)} val={len(val)} holdout={len(holdout)}")

    # ----- V1 baseline
    base = train_baseline(train_v1)
    base_val, base_hold = full_report(base, val), full_report(base, holdout)
    v_base = log_and_register(base, "baseline_logreg_v1", {"model": "LogisticRegression", "class_weight": "balanced"},
                              base_val, base_hold, "v1")

    # ----- V2 model
    print("Tuning Random Forest on validation set:")
    rf, rf_params = train_v2_model(train_v2, val)
    rf_val, rf_hold = full_report(rf, val), full_report(rf, holdout)
    v_rf = log_and_register(rf, "rf_v2", {"model": "RandomForest", "class_weight": "balanced", **{k: str(v) for k, v in rf_params.items()}},
                            rf_val, rf_hold, "v2")

    # ----- production selection: VALIDATION F1 only
    candidates = {v_base: (base, base_val["overall"]["f1"]), v_rf: (rf, rf_val["overall"]["f1"])}
    prod_version = max(candidates, key=lambda v: candidates[v][1])
    prod_model = candidates[prod_version][0]

    client = MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, "production", prod_version)
    client.set_registered_model_alias(MODEL_NAME, "baseline", v_base)
    joblib.dump(prod_model, MODEL_DIR / "production_model.joblib")      # served by FastAPI
    joblib.dump(base, MODEL_DIR / "baseline_v1.joblib")
    joblib.dump(rf, MODEL_DIR / "rf_v2.joblib")

    summary = {
        "registry": {"model_name": MODEL_NAME, "baseline_version": v_base, "v2_version": v_rf, "production_version": prod_version},
        "selection_rule": "highest validation F1 (positive class); held-out used for reporting only",
        "baseline_v1": {"validation": base_val, "holdout": base_hold},
        "random_forest_v2": {"validation": rf_val, "holdout": rf_hold, "best_params": {k: str(v) for k, v in rf_params.items()}},
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    write_comparison_table(summary)
    return summary


def write_comparison_table(s):
    rows = []
    for name, key in [("V1 Logistic Regression (baseline)", "baseline_v1"), ("V2 Random Forest", "random_forest_v2")]:
        for part in ["validation", "holdout"]:
            for cond in ["overall", "regular", "festival"]:
                m = s[key][part][cond]
                rows.append({"model": name, "set": part, "condition": cond, "n": m["n"],
                             "precision": round(m["precision"], 3), "recall": round(m["recall"], 3), "f1": round(m["f1"], 3),
                             "confusion_matrix [[TN,FP],[FN,TP]]": m["confusion_matrix"]})
    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n", df.to_string(index=False))
    print("\nRegistry:", s["registry"])


if __name__ == "__main__":
    run_training()
