"""Register the Week 3 model in the registry and save a sample of the training data for drift checks."""
import joblib
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.churn import registry
from src.churn.features import load_telco

ROOT = "models/registry"

if registry.list_versions(ROOT):
    print("registry already holds", registry.list_versions(ROOT), "- nothing to do")
    raise SystemExit

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
bundle = joblib.load("models/churn_xgb.joblib")
df = load_telco()
y = df.pop("churned")
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=cfg["modelling"]["seed"])
proba = bundle["model"].predict_proba(X_test)[:, 1]
metrics = {"test_auc": round(float(roc_auc_score(y_test, proba)), 4), "flag_rate_test": round(float((proba >= bundle["threshold"]).mean()), 4), "n_train": len(X_train), "n_test": len(X_test)}
version = registry.register(ROOT, bundle, metrics, notes="Week 3 tuned XGBoost; threshold from the Week 3 cost curve")
X_train.to_parquet("models/reference.parquet")
print("registered", version, metrics)
print("current version:", registry.current_version(ROOT))



