"""Task 1: synthetic data generation + dataset versioning.

Creates:
  data/holdout.csv  - common held-out records (regular + festival), never used for fitting
  data/v1.csv       - regular shopping conditions (300 rows)
  data/festival.csv - festival-only records (120 rows)
  data/v2.csv       - V1 + festival records (420 rows)
  data/CHANGELOG.md - documentation of V1 -> V2 changes
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
CATEGORIES = ["Fashion", "Electronics", "Home", "Beauty", "Books", "Grocery"]
PAYMENTS = ["COD", "Card", "UPI", "Wallet"]

# Product-category effect on return probability (logit scale)
CATEGORY_EFFECT = {"Fashion": 0.9, "Electronics": 0.3, "Home": 0.0,
                   "Beauty": -0.1, "Books": -0.6, "Grocery": -1.0}


def _make_orders(n: int, festival: bool, rng: np.random.Generator, start_id: int) -> pd.DataFrame:
    if festival:
        # Festival: more electronics/fashion/home, bigger baskets, deeper discounts
        cat_p = [0.28, 0.27, 0.20, 0.10, 0.05, 0.10]
        qty = rng.choice([1, 2, 3, 4, 5, 6], size=n, p=[0.25, 0.25, 0.20, 0.15, 0.10, 0.05])
        disc = np.clip(rng.normal(38, 14, n), 5, 80)
        pay_p = [0.20, 0.30, 0.35, 0.15]
        past_ret = np.clip(rng.beta(2, 6, n), 0, 1)          # more new / casual shoppers
        orders = rng.poisson(4, n) + 1
    else:
        cat_p = [0.20, 0.18, 0.17, 0.15, 0.15, 0.15]
        qty = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.50, 0.28, 0.12, 0.07, 0.03])
        disc = np.clip(rng.normal(15, 9, n), 0, 60)
        pay_p = [0.30, 0.25, 0.35, 0.10]
        past_ret = np.clip(rng.beta(2, 8, n), 0, 1)
        orders = rng.poisson(9, n) + 1

    category = rng.choice(CATEGORIES, size=n, p=cat_p)
    base_price = {"Fashion": 1200, "Electronics": 8000, "Home": 2500,
                  "Beauty": 600, "Books": 350, "Grocery": 400}
    unit_price = np.array([base_price[c] for c in category]) * rng.lognormal(0, 0.35, n)

    df = pd.DataFrame({
        "order_id": np.arange(start_id, start_id + n),
        "order_quantity": qty,
        "unit_price": unit_price.round(2),
        "discount_pct": disc.round(1),
        "product_category": category,
        "product_rating": np.clip(rng.normal(3.9, 0.7, n), 1, 5).round(1),
        "payment_method": rng.choice(PAYMENTS, size=n, p=pay_p),
        "customer_past_return_rate": past_ret.round(3),
        "customer_order_count": orders,
        "is_festival": int(festival),
    })

    # ---- target: meaningful relationships + random variation ----
    logit = (
        -2.0
        + 0.03 * df["discount_pct"]
        + 3.0 * df["customer_past_return_rate"]
        - 0.6 * (df["product_rating"] - 3.5)
        + df["product_category"].map(CATEGORY_EFFECT)
        + 0.12 * df["order_quantity"]
        + np.where(df["payment_method"] == "COD", 0.5, 0.0)
        - 0.03 * df["customer_order_count"]
        + rng.normal(0, 0.5, n)                       # random variation
    )
    if festival:
        # concept drift: impulse buying -> deep discounts raise returns non-linearly
        logit = logit + 0.9 * (df["discount_pct"] > 35) + 0.015 * df["discount_pct"] * (df["order_quantity"] > 2)
    df["return_probability_true"] = 1 / (1 + np.exp(-logit))
    df["returned"] = np.where(rng.random(n) < df["return_probability_true"], "Yes", "No")

    # ---- realistic missing values ----
    df["payment_method"] = df["payment_method"].astype(object)
    for col, frac in [("product_rating", 0.04), ("customer_past_return_rate", 0.03), ("payment_method", 0.02)]:
        idx = rng.choice(n, size=int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    return df


def main(seed: int = 42):
    DATA_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1) Held-out evaluation set FIRST (both conditions), unique ids, never used for fitting
    hold = pd.concat([_make_orders(60, False, rng, 90000), _make_orders(40, True, rng, 90100)], ignore_index=True)
    # 2) V1: regular shopping
    v1 = _make_orders(300, False, rng, 1)
    # 3) Festival records and V2 = V1 + festival
    fest = _make_orders(120, True, rng, 1001)
    v2 = pd.concat([v1, fest], ignore_index=True)

    drop = ["return_probability_true"]          # hidden ground-truth, not a feature
    for name, d in [("holdout", hold), ("v1", v1), ("festival", fest), ("v2", v2)]:
        d.drop(columns=drop).to_csv(DATA_DIR / f"{name}.csv", index=False)

    assert not set(hold.order_id) & set(v2.order_id), "held-out leaked into training data"

    changelog = f"""# Dataset Changelog

## V1 (data/v1.csv) - regular shopping
- {len(v1)} records, is_festival = 0
- Return rate: {(v1.returned == 'Yes').mean():.1%}
- Mean discount: {v1.discount_pct.mean():.1f}%, mean quantity: {v1.order_quantity.mean():.2f}

## V2 (data/v2.csv) = V1 + festival shopping
- Added {len(fest)} festival records (data/festival.csv), is_festival = 1 -> total {len(v2)} records
- Changed order mix: more Electronics / Fashion / Home
- Changed discount pattern: mean discount {fest.discount_pct.mean():.1f}% (V1: {v1.discount_pct.mean():.1f}%)
- Larger baskets: mean quantity {fest.order_quantity.mean():.2f} (V1: {v1.order_quantity.mean():.2f})
- Festival return rate: {(fest.returned == 'Yes').mean():.1%} (V1: {(v1.returned == 'Yes').mean():.1%})
- New relationship: very deep discounts (>35%) and bigger baskets raise return probability (impulse buying)

## Held-out set (data/holdout.csv)
- {len(hold)} records ({(hold.is_festival == 0).sum()} regular + {(hold.is_festival == 1).sum()} festival), generated before V1/V2
- Common evaluation set for both models; excluded from all model fitting, tuning and selection
- Return rate: {(hold.returned == 'Yes').mean():.1%}

## Notes
- Missing values injected deliberately in product_rating, customer_past_return_rate, payment_method
- Seed = {seed}
"""
    (DATA_DIR / "CHANGELOG.md").write_text(changelog)
    print(changelog)


if __name__ == "__main__":
    main()
