"""Task 2: reusable preprocessing (imputation, encoding, scaling)."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["order_quantity", "unit_price", "discount_pct", "product_rating",
           "customer_past_return_rate", "customer_order_count", "is_festival",
           "order_value", "is_high_discount", "discount_x_past_return"]
CATEGORICAL = ["product_category", "payment_method"]
MODEL_COLUMNS = NUMERIC + CATEGORICAL
TARGET = "returned"


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])
