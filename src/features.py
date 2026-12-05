"""Task 2: engineered features (single source of truth).

`add_features` is used by (a) the feature-store builder below, (b) training (via the stored
feature files) and (c) the FastAPI service at inference -> identical feature logic everywhere.
Only information available at order placement is used.
"""
from pathlib import Path

import pandas as pd

ENGINEERED = ["order_value", "is_high_discount", "discount_x_past_return"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["order_value"] = out["order_quantity"] * out["unit_price"] * (1 - out["discount_pct"] / 100)
    out["is_high_discount"] = (out["discount_pct"] > 30).astype(int)
    out["discount_x_past_return"] = out["discount_pct"] * out["customer_past_return_rate"]  # NaN stays NaN -> imputed later
    return out


def build_feature_store(data_dir="data", feature_dir="features"):
    Path(feature_dir).mkdir(exist_ok=True)
    for name in ["v1", "v2", "holdout"]:
        raw = pd.read_csv(Path(data_dir) / f"{name}.csv")
        feats = add_features(raw)
        feats.to_csv(Path(feature_dir) / f"features_{name}.csv", index=False)
        print(f"features_{name}.csv  rows={len(feats)}  engineered={ENGINEERED}")


if __name__ == "__main__":
    build_feature_store()
