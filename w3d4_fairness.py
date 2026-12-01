import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.churn.evaluate import load_config, net_value
from src.churn.fairness import bootstrap_gap, gap_summary, group_table
from src.churn.features import build_preprocess, load_telco
from src.churn.model_card import write_model_card

pd.set_option("display.width", 140)
cfg = load_config()
biz = cfg["business"]

# ---- Step 2: out-of-fold predictions for every customer, from the production model
df = load_telco()
X, y = df.drop(columns="churned"), df["churned"]
bundle = joblib.load("models/churn_xgb.joblib")
threshold = bundle["threshold"]
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
oof = cross_val_predict(clone(bundle["model"]), X, y, cv=cv, method="predict_proba")[:, 1]
flagged = oof >= threshold
print(f"threshold {threshold} | customers {len(y)} | flagged {flagged.mean():.1%} | recall {flagged[y == 1].mean():.1%} | precision {y[flagged].mean():.1%}")
print(f"overall ROC-AUC {roc_auc_score(y, oof):.3f} | PR-AUC {average_precision_score(y, oof):.3f}")

# ---- Step 3: audit by group
groups = {
    "gender": X["gender"],
    "senior": X["SeniorCitizen"].map({0: "Not senior", 1: "Senior"}),
    "partner": X["Partner"].map({"Yes": "Has partner", "No": "No partner"}),
}
tables = {}
for name, g in groups.items():
    tables[name] = group_table(y, oof, flagged, X["MonthlyCharges"], g, biz)
    print(f"\n--- {name} ---")
    print(tables[name].round(3).to_string())

# ---- Step 4: gaps, four-fifths rule and uncertainty
rows = []
for name, t in tables.items():
    s = gap_summary(t)
    rows.append({"attribute": name, **s})
print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
pairs = {"gender": ("Female", "Male"), "senior": ("Senior", "Not senior"), "partner": ("No partner", "Has partner")}
for name, (a, b) in pairs.items():
    for kind in ("flag_rate", "recall", "false_pos_rate"):
        pt, lo, hi = bootstrap_gap(y, flagged, groups[name], a, b, kind)
        print(f"{name:<8} {a} minus {b} | {kind:<14} gap {pt:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

# ---- Step 5: mitigation A, drop the sensitive columns ("fairness through unawareness")
SENSITIVE = ["gender", "SeniorCitizen", "Partner"]
blind = Pipeline([("prep", build_preprocess(drop=SENSITIVE)), ("model", clone(bundle["model"].named_steps["model"]))])
oof_b = cross_val_predict(blind, X, y, cv=cv, method="predict_proba")[:, 1]
flag_b = oof_b >= threshold
rows = []
for label, p, fl in [("With sensitive columns", oof, flagged), ("Without sensitive columns", oof_b, flag_b)]:
    row = {"model": label, "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
           "net value": net_value(y, fl, X["MonthlyCharges"], biz)}
    for name, g in groups.items():
        t = group_table(y, p, fl, X["MonthlyCharges"], g, biz)
        row[f"{name} flag ratio"] = gap_summary(t)["flag_rate_ratio"]
        row[f"{name} recall gap"] = gap_summary(t)["recall_gap"]
    rows.append(row)
print("\n" + pd.DataFrame(rows).round(3).T.to_string(header=False))

# ---- Step 6: mitigation B, a separate threshold per group (post-processing)
t_sen = group_table(y, oof, flagged, X["MonthlyCharges"], groups["senior"], biz)
target = t_sen.loc["Senior", "recall"]
mask_ns = (groups["senior"] == "Not senior").to_numpy()
grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
rec_ns = np.array([(oof[mask_ns & (y.to_numpy() == 1)] >= t).mean() for t in grid])
t_equal = float(grid[np.abs(rec_ns - target).argmin()])
flag_equal = np.where(mask_ns, oof >= t_equal, oof >= threshold)
t_eq = group_table(y, oof, flag_equal, X["MonthlyCharges"], groups["senior"], biz)
print(f"\nSenior recall {target:.3f}; threshold for Not senior that matches it: {t_equal}")
print(t_eq[["customers", "flag_rate", "recall", "false_pos_rate", "precision", "net_value_per_customer"]].round(3).to_string())
print(f"net value: one threshold ${net_value(y, flagged, X['MonthlyCharges'], biz):,.0f} | two thresholds ${net_value(y, flag_equal, X['MonthlyCharges'], biz):,.0f}")

# ---- Step 7: write the model card from real numbers
comparison = pd.read_csv("reports/model_comparison.csv").set_index("model")
facts = {"threshold": threshold, "flag_rate": flagged.mean(), "recall": flagged[y == 1].mean(),
         "precision": y[flagged].mean(), "oof_roc_auc": roc_auc_score(y, oof), "oof_pr_auc": average_precision_score(y, oof),
         "test_pr_auc": comparison.loc["XGBoost (tuned)", "test PR-AUC"],
         "test_roc_auc": comparison.loc["XGBoost (tuned)", "test ROC-AUC"],
         "test_net_value": comparison.loc["XGBoost (tuned)", "net value"],
         "n": len(y), "churn_rate": y.mean(), "biz": biz}
write_model_card("reports/MODEL_CARD_draft.md", facts, tables)
for name, t in tables.items():
    t.to_csv(f"reports/fairness_{name}.csv")
print("wrote reports/MODEL_CARD_draft.md and reports/fairness_*.csv")

# ---- Exercises (solutions)
worst_ratio_attr = min(tables, key=lambda n: gap_summary(tables[n])["flag_rate_ratio"])
assert worst_ratio_attr == "senior"

senior_recall_gap = tables["senior"].loc["Senior", "recall"] - tables["senior"].loc["Not senior", "recall"]
assert senior_recall_gap > 0.1

pt, lo, hi = bootstrap_gap(y, flagged, groups["gender"], "Female", "Male", "recall")
gender_gap_significant = not (lo <= 0 <= hi)
assert not gender_gap_significant

no_gender = Pipeline([("prep", build_preprocess(drop=["gender"])), ("model", clone(bundle["model"].named_steps["model"]))])
oof_g = cross_val_predict(no_gender, X, y, cv=cv, method="predict_proba")[:, 1]
cost_drop_gender = net_value(y, flagged, X["MonthlyCharges"], biz) - net_value(y, oof_g >= threshold, X["MonthlyCharges"], biz)
assert abs(cost_drop_gender) < 5000

cost_of_equal = net_value(y, flagged, X["MonthlyCharges"], biz) - net_value(y, flag_equal, X["MonthlyCharges"], biz)
assert cost_of_equal > 0
print(f"lowest flag-rate ratio: {worst_ratio_attr} | senior recall gap {senior_recall_gap:+.3f} | gender recall gap significant: {gender_gap_significant}")
print(f"cost of dropping gender ${cost_drop_gender:,.0f} | cost of equal recall by age group ${cost_of_equal:,.0f}")
print("All exercises passed!")

