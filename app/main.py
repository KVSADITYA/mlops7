"""Task 4: FastAPI model serving. Uses the SAME add_features() as training."""
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.features import add_features
from src.pipeline import MODEL_COLUMNS

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "production_model.joblib"
model = joblib.load(MODEL_PATH)            # loaded once at startup

app = FastAPI(title="E-Commerce Return Risk API", version="1.0")


class Order(BaseModel):
    order_quantity: int = Field(ge=1, le=100, description="items in the order (>=1)")
    unit_price: float = Field(gt=0)
    discount_pct: float = Field(ge=0, le=100, description="discount percentage 0-100")
    product_category: Literal["Fashion", "Electronics", "Home", "Beauty", "Books", "Grocery"]
    product_rating: Optional[float] = Field(default=None, ge=1, le=5)
    payment_method: Optional[Literal["COD", "Card", "UPI", "Wallet"]] = None
    customer_past_return_rate: Optional[float] = Field(default=None, ge=0, le=1)
    customer_order_count: int = Field(ge=0)
    is_festival: Literal[0, 1] = 0


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(order: Order):
    df = pd.DataFrame([order.model_dump()])
    df = add_features(df)                                   # identical feature logic to training
    proba = float(model.predict_proba(df[MODEL_COLUMNS])[0, 1])
    returned = proba >= 0.5
    return {
        "return_prediction": "Yes" if returned else "No",
        "return_probability": round(proba, 4),
        "return_risk_class": "High Risk" if returned else "Low Risk",
    }
