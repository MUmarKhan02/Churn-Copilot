"""Versioning in practice: register a second model, switch to it, compare answers, roll back."""
import shutil
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import yaml
from fastapi.testclient import TestClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.churn import registry
from src.churn.api import create_app
from src.churn.features import load_telco

ROOT = "models/registry"
cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
df = load_telco()
y = df.pop("churned")
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=cfg["modelling"]["seed"])

# ---- Step 1: register a second model (the Week 3 baseline stands in for "a retrained model")
if "v2" not in registry.list_versions(ROOT):
    base = joblib.load("models/churn_baseline.joblib")
    auc = round(float(roc_auc_score(y_test, base["model"].predict_proba(X_test)[:, 1])), 4)
    registry.register(ROOT, base, {"test_auc": auc}, notes="Week 3 logistic regression baseline: a stand-in for a retrained model")
for v in registry.list_versions(ROOT):
    m = registry.load(ROOT, v)[1]
    print(v, "| AUC", m["metrics"]["test_auc"], "| threshold", m["threshold"], "|", m["notes"])
print("current:", registry.current_version(ROOT))


def payload(i):
    row = df.iloc[i]
    body = {k: (None if pd.isna(v) else v.item() if hasattr(v, "item") else v) for k, v in row.items()}
    return body


# ---- Step 2: switch versions and watch the answers change
for v in ("v2", "v1"):
    registry.promote(ROOT, v)
    with TestClient(create_app(log_path="reports/demo_predictions.jsonl")) as client:
        r = client.post("/predict", json=payload(0)).json()
        print(f"serving {r['model_version']}: probability {r['churn_probability']}, flagged {r['flagged']} (threshold {r['threshold']})")
print("current after rollback:", registry.current_version(ROOT))

# ---- Step 3: a changed model file is refused
tmp = tempfile.mkdtemp()
shutil.copytree(f"{ROOT}/v1", f"{tmp}/v1")
Path(tmp, "CURRENT").write_text("v1", encoding="utf-8")
with open(f"{tmp}/v1/model.joblib", "ab") as f:
    f.write(b"x")
try:
    registry.load(tmp)
except ValueError as e:
    print("damaged copy refused:", e)



