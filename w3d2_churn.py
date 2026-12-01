import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.churn.evaluate import best_threshold, lift_table, load_config, net_value
from src.churn.features import build_preprocess, load_telco

pd.set_option("display.width", 120)
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]

# ---- Step 2: load, look, split
df = load_telco()
print("customers:", len(df), "| churn rate:", f"{df['churned'].mean():.1%}", "| missing TotalCharges:", df["TotalCharges"].isna().sum())
print("churn rate by contract:", (df.groupby("Contract")["churned"].mean() * 100).round(1).to_dict())
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
print("train/test rows:", len(X_train), len(X_test), "| churn rate train/test:", f"{y_train.mean():.3f} {y_test.mean():.3f}")
preprocess = build_preprocess()




# ---- Step 3: accuracy lies
dummy = Pipeline([("prep", preprocess), ("model", DummyClassifier(strategy="most_frequent"))]).fit(X_train, y_train)
d_pred = dummy.predict(X_test)
print(f"Do-nothing model: accuracy {accuracy_score(y_test, d_pred):.1%} | recall {recall_score(y_test, d_pred):.0%} | churners caught: {int(d_pred.sum())}")
logit = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))]).fit(X_train, y_train)
p_test = logit.predict_proba(X_test)[:, 1]
pred = (p_test >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
print(f"Logistic @0.5: TN {tn} FP {fp} FN {fn} TP {tp}")
print(f"accuracy {accuracy_score(y_test, pred):.1%} | precision {precision_score(y_test, pred):.1%} | recall {recall_score(y_test, pred):.1%} | F1 {f1_score(y_test, pred):.3f} | ROC-AUC {roc_auc_score(y_test, p_test):.3f} | PR-AUC {average_precision_score(y_test, p_test):.3f}")


# ---- Step 4: compare models by CV
models = {
    "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=0),
    "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, random_state=0),
}
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
rows = []
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    s = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=-1,
                       scoring={"acc": "accuracy", "roc": "roc_auc", "pr": "average_precision"})
    rows.append({"model": name, "accuracy": s["test_acc"].mean(), "ROC-AUC": s["test_roc"].mean(),
                 "PR-AUC": s["test_pr"].mean(), "PR-AUC std": s["test_pr"].std()})
results = pd.DataFrame(rows).sort_values("PR-AUC", ascending=False)
print(results.round(3).to_string(index=False))


# ---- Step 5: imbalance
def eval_cv(model, name):
    pipe = model if isinstance(model, ImbPipeline) else Pipeline([("prep", preprocess), ("model", model)])
    s = cross_validate(pipe, X_train, y_train, cv=cv, n_jobs=-1,
                       scoring={"prec": "precision", "rec": "recall", "roc": "roc_auc", "pr": "average_precision"})
    return {"approach": name, "precision@0.5": s["test_prec"].mean(), "recall@0.5": s["test_rec"].mean(),
            "ROC-AUC": s["test_roc"].mean(), "PR-AUC": s["test_pr"].mean()}

imb_rows = [
    eval_cv(LogisticRegression(max_iter=1000), "Plain"),
    eval_cv(LogisticRegression(max_iter=1000, class_weight="balanced"), "class_weight=balanced"),
    eval_cv(ImbPipeline([("prep", preprocess), ("smote", SMOTE(random_state=0)),
                         ("model", LogisticRegression(max_iter=1000))]), "SMOTE (inside pipeline)"),
]
print(pd.DataFrame(imb_rows).round(3).to_string(index=False))

# the classic bug: oversample BEFORE cross-validation
Xt = preprocess.fit_transform(X_train)
Xs, ys = SMOTE(random_state=0).fit_resample(Xt, y_train)
leaky = cross_validate(LogisticRegression(max_iter=1000), Xs, ys, cv=cv, scoring="recall")["test_score"].mean()
print(f"recall with SMOTE BEFORE the split (leaky): {leaky:.3f} vs honest SMOTE-in-pipeline: {imb_rows[2]['recall@0.5']:.3f}")

# ---- Step 6: calibration
def calib_report(name, p, y_true):
    return f"{name:<28} mean predicted {p.mean():.3f} | actual rate {y_true.mean():.3f} | Brier {brier_score_loss(y_true, p):.4f}"

bal = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]).fit(X_train, y_train)
p_bal = bal.predict_proba(X_test)[:, 1]
fixed = Pipeline([("prep", preprocess), ("model", CalibratedClassifierCV(
    LogisticRegression(max_iter=1000, class_weight="balanced"), method="isotonic", cv=5))]).fit(X_train, y_train)
p_fix = fixed.predict_proba(X_test)[:, 1]
print(calib_report("Plain logistic", p_test, y_test))
print(calib_report("Balanced (uncalibrated)", p_bal, y_test))
print(calib_report("Balanced + isotonic calib.", p_fix, y_test))
bins = pd.cut(p_test, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
tab = pd.DataFrame({"p": p_test, "y": y_test.to_numpy()}).groupby(bins, observed=True).agg(
    customers=("y", "size"), avg_predicted=("p", "mean"), actual_rate=("y", "mean"))
print(tab.round(3).to_string())


# ---- Step 7: threshold from the cost model in config.yaml
avg_monthly = X_train["MonthlyCharges"].mean()
saved_value = avg_monthly * biz["retained_months"] * biz["gross_margin"] * biz["success_rate"]
print(f"average monthly bill ${avg_monthly:.2f} | expected gain per contacted churner ${saved_value:.0f} | offer cost ${biz['offer_cost']}")
print(f"break-even precision = {biz['offer_cost'] / (saved_value):.1%}")
best_model = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))])
oof = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
best_t, best_val = best_threshold(y_train, oof, X_train["MonthlyCharges"], biz)
print(f"best threshold from out-of-fold predictions: {best_t} | train net value ${best_val:,.0f}")

grid = np.round(np.arange(0.05, 0.95, 0.01), 2)
curve = np.array([net_value(y_train, oof >= t, X_train["MonthlyCharges"], biz) for t in grid])
plateau = grid[curve >= 0.97 * curve.max()]
print("net value (train, out-of-fold) at thresholds:", {t: int(curve[list(grid).index(t)]) for t in (0.25, 0.30, 0.35, 0.41, 0.45, 0.50, 0.55, 0.60)})
print(f"thresholds within 3% of the best value: {plateau.min()} to {plateau.max()}")
plt.figure(figsize=(6, 4))
plt.plot(grid, curve, color="#1F4E79")
plt.axvline(best_t, color="#C00000", ls="--", label=f"best = {best_t}")
plt.axhline(0, color="grey", lw=0.8)
plt.title("Net value vs threshold (out-of-fold)"); plt.xlabel("Threshold"); plt.ylabel("Net value ($)"); plt.legend()
plt.tight_layout(); plt.savefig("reports/threshold_curve.png", dpi=150); plt.close()


final = best_model.fit(X_train, y_train)
p_test = final.predict_proba(X_test)[:, 1]
monthly_test = X_test["MonthlyCharges"].to_numpy()
policy_rows = []
def summarize(label, flagged):
    flagged = np.asarray(flagged).astype(bool)
    prec = y_test.to_numpy()[flagged].mean() if flagged.any() else 0.0
    rec = y_test.to_numpy()[flagged].sum() / y_test.sum()
    val = net_value(y_test, flagged, monthly_test, biz)
    policy_rows.append({"policy": label, "contacted": int(flagged.sum()), "precision": prec, "recall": rec, "net_value": val})
    print(f"{label:<26} contacted {flagged.sum():>4} | precision {prec:.1%} | recall {rec:.1%} | net value ${val:>9,.0f}")
n_test = len(y_test)
summarize("Contact nobody", np.zeros(n_test))
summarize("Contact everyone", np.ones(n_test))
summarize("Default threshold 0.50", p_test >= 0.5)
summarize(f"Cost-based threshold {best_t}", p_test >= best_t)
pd.DataFrame(policy_rows).to_csv("reports/policy_comparison.csv", index=False)


# ---- Step 8: lift table and chart
lift = lift_table(y_test, p_test)
print(lift.round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(lift.index, lift["lift"], color="#2E75B6")
ax[0].axhline(1, color="grey", ls="--")
ax[0].set(title="Lift by risk decile", xlabel="Decile (1 = riskiest)", ylabel="Churn rate / average")
ax[1].plot([0] + list(lift.index), [0] + list(lift["cum_captured"]), marker="o", color="#1F4E79", label="Model")
ax[1].plot([0, 10], [0, 1], ls="--", color="grey", label="Random")
ax[1].set(title="Cumulative churners captured", xlabel="Deciles contacted", ylabel="Share of churners")
ax[1].legend()
plt.tight_layout()
plt.savefig("reports/lift_chart.png", dpi=150)
lift.to_csv("reports/lift_table.csv")


# ---- Step 9: ship the model together with its threshold
joblib.dump({"model": final, "threshold": best_t}, "models/churn_baseline.joblib")
bundle = joblib.load("models/churn_baseline.joblib")
cust = X_test.iloc[[0]].copy()
cust["tenure"], cust["Contract"], cust["InternetService"], cust["PaymentMethod"] = 2, "Month-to-month", "Fiber optic", "Electronic check"
pr = bundle["model"].predict_proba(cust)[0, 1]
print(f"example customer churn probability {pr:.1%} -> {'CONTACT' if pr >= bundle['threshold'] else 'skip'} (threshold {bundle['threshold']})")


# ---- Exercises (solutions)
flag = p_test >= best_t
precision_best = y_test.to_numpy()[flag].mean()
recall_best = y_test.to_numpy()[flag].sum() / y_test.sum()
assert recall_best > 0.5

import copy
expensive = copy.deepcopy(biz)
expensive["offer_cost"] = 120
t_expensive, _ = best_threshold(y_train, oof, X_train["MonthlyCharges"], expensive)
assert t_expensive > best_t

top20 = lift.loc[lift.index <= 2, "churners"].sum() / lift["churners"].sum()
assert top20 > 0.4

weak = copy.deepcopy(biz)
weak["success_rate"] = 0.20
t_weak, v_weak = best_threshold(y_train, oof, X_train["MonthlyCharges"], weak)
assert t_weak > best_t
print(f"precision {precision_best:.1%} recall {recall_best:.1%} | t at $120 offer: {t_expensive} | top-20% capture {top20:.1%} | success rate 20%: t={t_weak}, train value ${v_weak:,.0f}")
print("All exercises passed!")


