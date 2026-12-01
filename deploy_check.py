"""Smoke test for a running churn service: python deploy_check.py http://127.0.0.1:8000"""
import sys
import time
import requests
BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
GOOD = {
    "customer_id": "check-1", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service", "InternetService": "DSL",
    "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (" | " + detail if detail else ""))
    if not ok:
        failures.append(name)


t0 = time.perf_counter()
try:
    r = requests.get(BASE + "/health", timeout=10)
except requests.RequestException as e:
    raise SystemExit(f"cannot reach {BASE}: {type(e).__name__}")
check("health answers 200", r.status_code == 200, r.text[:120])
r = requests.post(BASE + "/predict", json=GOOD, timeout=10)
body = r.json() if r.status_code == 200 else {}
check("valid customer scores", r.status_code == 200 and 0 <= body.get("churn_probability", -1) <= 1, str(body)[:120])
bad = dict(GOOD, tenure=-5)
r = requests.post(BASE + "/predict", json=bad, timeout=10)
check("impossible tenure is refused with 422", r.status_code == 422, str(r.json())[:120])
check("refusal does not echo the sent value", "-5" not in r.text, "")
typo = {k: v for k, v in GOOD.items() if k != "tenure"}
typo["tenur"] = 1
r = requests.post(BASE + "/predict", json=typo, timeout=10)
check("misspelt or missing field is refused with 422", r.status_code == 422, "")
print(f"total time {time.perf_counter() - t0:.2f} s (includes network)")
raise SystemExit(1 if failures else 0)


