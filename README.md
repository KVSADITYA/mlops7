# E-Commerce Product Return Prediction – MLOps Lab (Set 07)

Predicts at order placement whether an order will be returned (Yes/No) and serves a risk class via FastAPI.

## Architecture
```mermaid
flowchart LR
  A[generate_data.py<br/>V1 regular + Festival -> V2 + Held-out] --> B[features.py<br/>add_features + Feature Store CSVs]
  B --> C[train.py<br/>Preprocessing pipeline + LogReg V1 / RandomForest V2]
  C --> D[(MLflow Tracking + Registry<br/>return_model v1, v2, alias production)]
  D --> E[models/production_model.joblib]
  E --> F[FastAPI app/main.py<br/>/health  /predict]
  G[Prefect flow.py] -. orchestrates .-> A & B & C
  H[GitHub Actions ci.yml] -. pytest .-> F
```

## Run order (from repo root)
```bash
pip install -r requirements.txt            # skip if the lab env already has them
python src/generate_data.py                # Task 1  -> data/*.csv + CHANGELOG.md
python src/features.py                     # Task 2  -> features/*.csv (feature store)
python -m src.train                        # Task 3  -> MLflow runs, registry, models/, reports/
python -m src.flow                         # Task 4  -> Prefect flow (re-runs all of the above)
python -m pytest -v                        # tests
uvicorn app.main:app --port 8000           # API (new terminal)
python demo_api.py                         # API demo (regular, festival, invalid)
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # registry screenshots
```
curl examples:
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"order_quantity":4,"unit_price":3000,"discount_pct":55,"product_category":"Fashion","product_rating":3.0,"payment_method":"COD","customer_past_return_rate":0.5,"customer_order_count":2,"is_festival":1}'
```

## Key design decisions
- Held-out set (60 regular + 40 festival) generated first; asserted disjoint from V1/V2; never fitted or tuned on.
- Common validation set = 20% of regular + 20% of festival rows; used for RF tuning and production selection (highest validation F1).
- Only order-time features used (no delivery/post-order info). `add_features()` is shared by feature store, training and API.
- Baseline = Logistic Regression (V1). V2 = Random Forest (captures non-linear discount x basket x category effects seen in festival data).
- Inputs validated with Pydantic (quantity >= 1, discount 0-100) -> HTTP 422 on bad input.

## Screenshots to capture for the report
1. `python src/generate_data.py` output + `data/CHANGELOG.md`
2. `python src/features.py` output + head of `features/features_v2.csv`
3. `python -m src.train` output (model comparison table)
4. MLflow UI: experiment runs, registered model `return_model` (v1, v2, `production` alias)
5. Prefect flow run (terminal log, or `prefect server start` UI)
6. GitHub Actions green run
7. `uvicorn` running + `demo_api.py` output (health, regular, festival, invalid 422)
