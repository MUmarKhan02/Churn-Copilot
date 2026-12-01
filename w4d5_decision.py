import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.churn.evaluate import best_threshold, load_config, net_value
from src.churn.features import CATEGORICAL, NUMERIC, build_preprocess, load_telco
from src.churn.tickets import make_tickets

pd.set_option("display.width", 120)
money = lambda x: f"{'-' if x < 0 else '+'}${abs(x):,.0f}"
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]
TAB = NUMERIC + CATEGORICAL


# ---- Step 2: the two candidates, identical except for one extra column
df = load_telco()
df["ticket_text"] = make_tickets(df, seed=0)
df["n_tickets"] = df["ticket_text"].map(lambda t: 0 if not t else t.count(" . ") + 1)
X, y = df.drop(columns="churned"), df["churned"]

def build(use_count):
    parts = [("tab", build_preprocess(), TAB)]
    if use_count:
        parts.append(("cnt", "passthrough", ["n_tickets"]))
    model = XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=0)
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
out = {}
for name, use in (("A: numbers only", False), ("B: numbers + ticket count", True)):
    pipe = build(use)
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    thr, _ = best_threshold(y_train, oof, X_train["MonthlyCharges"], biz)
    p = pipe.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    out[name] = dict(p=p, thr=thr)
    print(f"{name}: test PR-AUC {average_precision_score(y_test, p):.3f} | ROC-AUC {roc_auc_score(y_test, p):.3f} | Brier {brier_score_loss(y_test, p):.3f} | "
          f"threshold {thr} | net value ${net_value(y_test, p >= thr, X_test['MonthlyCharges'], biz):,.0f}")


# ---- Step 3: is the difference bigger than noise? A paired bootstrap on the test customers
pa, pb = out["A: numbers only"]["p"], out["B: numbers + ticket count"]["p"]
ta, tb = out["A: numbers only"]["thr"], out["B: numbers + ticket count"]["thr"]
yt, mc = y_test.to_numpy(), X_test["MonthlyCharges"].to_numpy()
rng = np.random.default_rng(0)
d_pr, d_nv = [], []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt))                     # resample customers WITH replacement, same rows for both models
    d_pr.append(average_precision_score(yt[i], pb[i]) - average_precision_score(yt[i], pa[i]))
    d_nv.append(net_value(yt[i], pb[i] >= tb, mc[i], biz) - net_value(yt[i], pa[i] >= ta, mc[i], biz))
lo, hi = np.percentile(d_pr, [2.5, 97.5])
nlo, nhi = np.percentile(d_nv, [2.5, 97.5])
print(f"PR-AUC gain of B over A: {np.mean(d_pr):+.3f} (95% interval {lo:+.3f} to {hi:+.3f})")
print(f"net value gain of B over A: {money(np.mean(d_nv))} (95% interval {money(nlo)} to {money(nhi)})")


# ---- Step 4: is it the same on other train/test splits?
gains = []
for seed in range(5):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=100 + seed)
    ga = average_precision_score(yte, build(False).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    gb = average_precision_score(yte, build(True).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    gains.append(gb - ga)
print("PR-AUC gain of B over A on 5 other splits:", [f"{g:+.3f}" for g in gains], "| B better in", sum(g > 0 for g in gains), "of 5")


# ---- Step 5: write the decision, with the numbers, to a file the README can quote
adopt = lo > 0 and all(g > 0 for g in gains)
text = f"""# Model decision (Week 4, Day 5)

Candidate B (numbers + ticket count) vs production A (numbers only), test set of {len(yt):,} customers.

- PR-AUC gain: {np.mean(d_pr):+.3f} (95% bootstrap interval {lo:+.3f} to {hi:+.3f})
- Net value gain: {money(np.mean(d_nv))} (95% interval {money(nlo)} to {money(nhi)}); the interval includes zero: {nlo < 0 < nhi}
- B better than A on {sum(g > 0 for g in gains)} of 5 other random splits

Statistical evidence favours B: {adopt}.

Caveat: the tickets are SIMULATED and undated. Production stays on A until B is
re-validated on real tickets written before the prediction date.
"""
open("reports/model_decision.md", "w", encoding="utf-8").write(text)
print("wrote reports/model_decision.md | statistical rule says adopt B:", adopt)


# ---- Exercises (solutions)
assert len(d_pr) == 1000 and lo < np.mean(d_pr) < hi
width_pr, width_nv = hi - lo, nhi - nlo
print(f"interval widths: PR-AUC {width_pr:.3f} | net value ${width_nv:,.0f}")
print("All exercises passed!")


