"""Tests for the API: good requests, bad requests, logging and monitoring."""
import json
from pathlib import Path

import joblib
import pandas as pd
import pytest
from conftest import make_customers
from fastapi.testclient import TestClient

from src.churn import registry
from src.churn.api import create_app
from src.churn.features import load_telco
from src.churn.schemas import Customer

REAL = Path("data/raw/telco_churn.csv").exists() and Path("models/registry/CURRENT").exists()


def body_of(row):
    return {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def test_health_reports_the_model_version(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_version"] == "v1"


def test_version_exposes_metadata(client):
    body = client.get("/version").json()
    assert body["version"] == "v1" and body["threshold"] == 0.4 and len(body["sha256"]) == 12


def test_predict_returns_probability_and_flag(client):
    r = client.post("/predict", json={**make_customers(1)[0], "customer_id": "abc"})
    out = r.json()
    assert r.status_code == 200 and 0 <= out["churn_probability"] <= 1
    assert out["flagged"] == (out["churn_probability"] >= out["threshold"]) and out["customer_id"] == "abc"


def test_missing_field_is_422_and_names_the_field(client):
    body = make_customers(1)[0]
    del body["tenure"]
    r = client.post("/predict", json=body)
    assert r.status_code == 422 and r.json()["problems"][0]["field"] == "tenure"


def test_bad_category_is_refused_and_value_not_echoed(client):
    r = client.post("/predict", json={**make_customers(1)[0], "Contract": "Secret-Value-123"})
    assert r.status_code == 422 and "Secret-Value-123" not in r.text


def test_inconsistent_services_are_refused(client):
    body = {**make_customers(1)[0], "PhoneService": "No", "MultipleLines": "Yes"}
    assert client.post("/predict", json=body).status_code == 422


def test_extra_field_is_refused(client):
    r = client.post("/predict", json={**make_customers(1)[0], "tenur": 3})
    assert r.status_code == 422


def test_missing_total_charges_is_accepted(client):
    r = client.post("/predict", json={**make_customers(1)[0], "TotalCharges": None})
    assert r.status_code == 200


def test_batch_scores_every_customer_in_order(client):
    rows = [{**r, "customer_id": f"id{i}"} for i, r in enumerate(make_customers(5))]
    out = client.post("/predict/batch", json={"customers": rows}).json()["predictions"]
    assert [p["customer_id"] for p in out] == ["id0", "id1", "id2", "id3", "id4"]


def test_batch_limits_are_enforced(client):
    assert client.post("/predict/batch", json={"customers": make_customers(101)}).status_code == 422
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_log_has_features_but_no_customer_id(client, tmp_path):
    client.post("/predict", json={**make_customers(1)[0], "customer_id": "abc"})
    text = (tmp_path / "log.jsonl").read_text(encoding="utf-8")
    row = json.loads(text.splitlines()[0])
    assert "tenure" in row and "customer_id" not in row and "abc" not in text


def test_monitor_waits_for_enough_data(client):
    client.post("/predict", json=make_customers(1)[0])
    assert client.get("/monitor").json()["status"] == "not enough data"


def test_monitor_detects_a_shifted_month(client):
    rows = [{**r, "tenure": 1, "MonthlyCharges": 117.0} for r in make_customers(200, seed=5)]
    for i in (0, 100):
        client.post("/predict/batch", json={"customers": rows[i:i + 100]})
    out = client.get("/monitor").json()
    assert out["rows"] == 200 and out["status"] == "drift"
    assert out["worst_feature"] in ("tenure", "MonthlyCharges")


@pytest.mark.skipif(not REAL, reason="needs the real data and a registered model")
def test_every_real_row_passes_validation():
    df = load_telco().drop(columns="churned")
    for i in range(len(df)):
        Customer(**body_of(df.iloc[i]))


@pytest.mark.skipif(not REAL, reason="needs the real data and a registered model")
def test_api_matches_the_model_called_directly(tmp_path):
    df = load_telco().drop(columns="churned").iloc[:50]
    bundle, _ = registry.load("models/registry")
    direct = bundle["model"].predict_proba(df)[:, 1]
    with TestClient(create_app(log_path=tmp_path / "log.jsonl")) as c:
        r = c.post("/predict/batch", json={"customers": [body_of(df.iloc[i]) for i in range(len(df))]})
    served = [p["churn_probability"] for p in r.json()["predictions"]]
    assert max(abs(a - b) for a, b in zip(served, direct)) < 1e-4
