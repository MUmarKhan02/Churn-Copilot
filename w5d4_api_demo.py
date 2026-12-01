"""Call the API in-process (no server needed): good answers, refused answers and speed."""
import time

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from src.churn.api import create_app
from src.churn.features import load_telco

df = load_telco().drop(columns="churned")


def payload(i):
    row = df.iloc[i]
    body = {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    body["customer_id"] = f"row-{i}"
    return body


with TestClient(create_app(log_path="reports/demo_predictions.jsonl")) as client:


    # ---- Step 1: is it alive, and which model is it?
    print("health :", client.get("/health").json())
    v = client.get("/version").json()
    print("version:", v["version"], "| threshold", v["threshold"], "| test AUC", v["metrics"]["test_auc"], "| sha", v["sha256"])

    # ---- Step 2: three real customers
    for i in (0, 1, 2):
        r = client.post("/predict", json=payload(i))
        print(r.status_code, r.json())

    # ---- Step 3: the API must agree exactly with calling the model directly
    direct = joblib.load("models/churn_xgb.joblib")["model"].predict_proba(df.iloc[:100])[:, 1]
    r = client.post("/predict/batch", json={"customers": [payload(i) for i in range(100)]})
    api = [p["churn_probability"] for p in r.json()["predictions"]]
    print("largest difference between API and direct call:", max(abs(a - b) for a, b in zip(api, direct)))


    # ---- Step 4: bad requests must be refused with a clear reason
    missing = payload(0)
    del missing["tenure"]
    wrong_value = {**payload(0), "Contract": "Lifetime"}
    inconsistent = {**payload(0), "PhoneService": "Yes"}
    typo = {**payload(0), "tenur": 3}
    for name, body in [("missing field", missing), ("unknown category", wrong_value), ("services disagree", inconsistent), ("extra field", typo)]:
        r = client.post("/predict", json=body)
        print(name, "->", r.status_code, r.json()["problems"])

    # ---- Step 5: how fast is it?
    times = []
    for i in range(200):
        t0 = time.perf_counter()
        client.post("/predict", json=payload(i))
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    print(f"single request: median {times[100]:.1f} ms, 95th percentile {times[189]:.1f} ms")
    t0 = time.perf_counter()
    client.post("/predict/batch", json={"customers": [payload(i) for i in range(100)]})
    print(f"batch of 100: {(time.perf_counter() - t0) * 1000:.1f} ms")



