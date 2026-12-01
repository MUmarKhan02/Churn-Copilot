"""Drift monitoring: clean traffic, simulated drift, and how noisy a small window is."""
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.churn.features import load_telco
from src.churn.monitor import drift_report, psi_numeric

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
ref = pd.read_parquet("models/reference.parquet")
df = load_telco()
y = df.pop("churned")
_, X_test, _, _ = train_test_split(df, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=cfg["modelling"]["seed"])
bundle = joblib.load("models/churn_xgb.joblib")


def traffic_stats(X):
    p = bundle["model"].predict_proba(X)[:, 1]
    return round(float(p.mean()), 3), round(float((p >= bundle["threshold"]).mean()), 3)


# ---- Step 1: normal traffic should look stable
clean = drift_report(ref, X_test)
print(clean.head(5).to_string(index=False))
print("features by status:", clean["status"].value_counts().to_dict())
print("mean probability / flagged share, training vs normal traffic:", traffic_stats(ref), traffic_stats(X_test))


# ---- Step 2: simulate a bad month
drifted = X_test.copy()
drifted["MonthlyCharges"] = drifted["MonthlyCharges"] * 1.25
drifted["tenure"] = (drifted["tenure"] * 0.6).astype(int)
rng = np.random.default_rng(0)
switch = drifted["Contract"].ne("Month-to-month") & (rng.random(len(drifted)) < 0.3)
drifted.loc[switch, "Contract"] = "Month-to-month"
bad = drift_report(ref, drifted)
print(bad.head(5).to_string(index=False))
print("features by status:", bad["status"].value_counts().to_dict())
print("mean probability / flagged share, simulated month:", traffic_stats(drifted))

# ---- Step 3: small windows are noisy
for n in (50, 100, 200, 500, 1400):
    vals = [psi_numeric(ref["MonthlyCharges"], X_test["MonthlyCharges"].sample(n, random_state=s)) for s in range(200)]
    print(f"window of {n:4d} requests: median PSI {np.percentile(vals, 50):.3f}, 95th percentile {np.percentile(vals, 95):.3f}")


