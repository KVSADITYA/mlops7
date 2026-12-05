import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.features import add_features

client = TestClient(app)

REGULAR = {"order_quantity": 1, "unit_price": 500.0, "discount_pct": 10, "product_category": "Books",
           "product_rating": 4.5, "payment_method": "UPI", "customer_past_return_rate": 0.05,
           "customer_order_count": 20, "is_festival": 0}
FESTIVAL = {"order_quantity": 4, "unit_price": 3000.0, "discount_pct": 55, "product_category": "Fashion",
            "product_rating": 3.0, "payment_method": "COD", "customer_past_return_rate": 0.5,
            "customer_order_count": 2, "is_festival": 1}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_valid_regular_order():
    r = client.post("/predict", json=REGULAR)
    assert r.status_code == 200
    body = r.json()
    assert body["return_risk_class"] in {"High Risk", "Low Risk"}
    assert 0 <= body["return_probability"] <= 1


def test_predict_festival_order_is_riskier_than_regular():
    reg, fest = client.post("/predict", json=REGULAR).json(), client.post("/predict", json=FESTIVAL).json()
    assert fest["return_probability"] > reg["return_probability"]


def test_predict_handles_missing_optional_fields():
    payload = {k: v for k, v in REGULAR.items() if k not in ("product_rating", "payment_method")}
    assert client.post("/predict", json=payload).status_code == 200


def test_negative_quantity_rejected():
    assert client.post("/predict", json={**REGULAR, "order_quantity": -2}).status_code == 422


def test_discount_above_100_rejected():
    assert client.post("/predict", json={**REGULAR, "discount_pct": 150}).status_code == 422


def test_discount_below_0_rejected():
    assert client.post("/predict", json={**REGULAR, "discount_pct": -5}).status_code == 422


def test_feature_engineering_consistent():
    out = add_features(pd.DataFrame([REGULAR]))
    assert abs(out.loc[0, "order_value"] - 1 * 500 * 0.9) < 1e-6
    assert out.loc[0, "is_high_discount"] == 0
