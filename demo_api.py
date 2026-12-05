"""Demonstrates API calls (regular, festival, invalid). Start the server first:
   uvicorn app.main:app --port 8000
"""
import json
import requests

BASE = "http://127.0.0.1:8000"

regular = {"order_quantity": 1, "unit_price": 500.0, "discount_pct": 10, "product_category": "Books",
           "product_rating": 4.5, "payment_method": "UPI", "customer_past_return_rate": 0.05,
           "customer_order_count": 20, "is_festival": 0}
festival = {"order_quantity": 4, "unit_price": 3000.0, "discount_pct": 55, "product_category": "Fashion",
            "product_rating": 3.0, "payment_method": "COD", "customer_past_return_rate": 0.5,
            "customer_order_count": 2, "is_festival": 1}
invalid = {**regular, "order_quantity": -3, "discount_pct": 150}

print("GET /health ->", requests.get(f"{BASE}/health").json())
for name, payload in [("REGULAR", regular), ("FESTIVAL", festival), ("INVALID", invalid)]:
    r = requests.post(f"{BASE}/predict", json=payload)
    print(f"\n{name} order -> HTTP {r.status_code}")
    print(json.dumps(r.json(), indent=2)[:600])
