"""Shared test helpers: a tiny model in a temporary registry, so the tests need no data files."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.churn import registry
from src.churn.api import create_app
from src.churn.features import build_preprocess
from src.churn.schemas import ADDONS, Customer, to_frame


def pick(rng, options):
    return str(rng.choice(options))
def make_customers(n, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        phone = pick(rng, ["Yes", "No"])
        net = pick(rng, ["DSL", "Fiber optic", "No"])
        addon = "No internet service" if net == "No" else pick(rng, ["Yes", "No"])
        rows.append({
            "gender": pick(rng, ["Female", "Male"]),
            "SeniorCitizen": int(rng.integers(0, 2)),
            "Partner": pick(rng, ["Yes", "No"]),
            "Dependents": pick(rng, ["Yes", "No"]),
            "tenure": int(rng.integers(0, 73)),
            "PhoneService": phone,
            "MultipleLines": "No phone service" if phone == "No" else pick(rng, ["Yes", "No"]),
            "InternetService": net,
            **{a: addon for a in ADDONS},
            "Contract": pick(rng, ["Month-to-month", "One year", "Two year"]),
            "PaperlessBilling": pick(rng, ["Yes", "No"]),
            "PaymentMethod": pick(rng, ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]),
            "MonthlyCharges": round(float(rng.uniform(18, 119)), 2),
            "TotalCharges": round(float(rng.uniform(18, 8000)), 2),
        })
    return rows


@pytest.fixture
def registry_dir(tmp_path):
    rows = make_customers(300)
    X = to_frame([Customer(**r) for r in rows])
    y = [int(r["Contract"] == "Month-to-month" and r["tenure"] < 24) for r in rows]
    model = Pipeline([("prep", build_preprocess()), ("model", LogisticRegression(max_iter=1000))]).fit(X, y)
    root = tmp_path / "registry"
    registry.register(root, {"model": model, "threshold": 0.4}, {"test_auc": 0.5, "flag_rate_test": 0.2}, notes="test model")
    return root


@pytest.fixture
def client(registry_dir, tmp_path):
    to_frame([Customer(**r) for r in make_customers(300, seed=1)]).to_parquet(tmp_path / "ref.parquet")
    app = create_app(registry_dir, tmp_path / "log.jsonl", tmp_path / "ref.parquet")
    with TestClient(app) as c:
        yield c
