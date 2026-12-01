import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import loguniform, randint, uniform
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, silhouette_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.churn.evaluate import best_threshold, load_config, net_value
from src.churn.explain import pretty_feature_names, to_dense, top_reasons
from src.churn.features import build_preprocess, load_telco

pd.set_option("display.width", 120)
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]



# ---- Step 2: same data, same split, same baseline as Day 2
df = load_telco()
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
preprocess = build_preprocess()

logit = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))])
s = cross_validate(logit, X_train, y_train, cv=cv, n_jobs=-1, scoring={"roc": "roc_auc", "pr": "average_precision"})
print(f"Logistic baseline (CV): ROC-AUC {s['test_roc'].mean():.3f} | PR-AUC {s['test_pr'].mean():.3f} (±{s['test_pr'].std():.3f})")
default_xgb = Pipeline([("prep", preprocess), ("model", XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=6,
                                                                       tree_method="hist", n_jobs=-1, random_state=0))])
s = cross_validate(default_xgb, X_train, y_train, cv=cv, n_jobs=-1, scoring={"roc": "roc_auc", "pr": "average_precision"})
print(f"XGBoost with default-ish settings (CV): ROC-AUC {s['test_roc'].mean():.3f} | PR-AUC {s['test_pr'].mean():.3f} (±{s['test_pr'].std():.3f})")





# ---- Step 3: overfitting and early stopping
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=1)
prep_es = build_preprocess().fit(X_fit)
Xf, Xv = prep_es.transform(X_fit), prep_es.transform(X_val)
early_rows = []
for depth in (2, 3, 6):
    m = XGBClassifier(n_estimators=1000, learning_rate=0.05, max_depth=depth, tree_method="hist", n_jobs=-1,
                      random_state=0, eval_metric="logloss", early_stopping_rounds=30)
    m.fit(Xf, y_fit, eval_set=[(Xf, y_fit), (Xv, y_val)], verbose=False)
    hist = m.evals_result()
    b = m.best_iteration
    early_rows.append({"max_depth": depth, "best_iteration": b, "train_logloss": hist["validation_0"]["logloss"][b],
                 "val_logloss": hist["validation_1"]["logloss"][b],
                 "val_logloss_at_stop": hist["validation_1"]["logloss"][-1],
                 "val PR-AUC": average_precision_score(y_val, m.predict_proba(Xv)[:, 1])})
print(pd.DataFrame(early_rows).round(3).to_string(index=False))





# ---- Step 4: tuning with a fixed budget
base = Pipeline([("prep", preprocess), ("model", XGBClassifier(tree_method="hist", n_jobs=-1, random_state=0))])
space = {
    "model__n_estimators": randint(100, 500),
    "model__learning_rate": loguniform(0.01, 0.2),
    "model__max_depth": randint(2, 6),
    "model__min_child_weight": randint(1, 20),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.5, 0.5),
    "model__reg_lambda": loguniform(0.1, 20),
}
search = RandomizedSearchCV(base, space, n_iter=25, scoring="average_precision", cv=cv, n_jobs=-1, random_state=0, refit=True)
search.fit(X_train, y_train)
print(f"best CV PR-AUC after 25 tries: {search.best_score_:.3f}")
print({k.replace("model__", ""): (round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v)) for k, v in search.best_params_.items()})
tuned = search.best_estimator_


# ---- Step 5: compare on the test set, same cost model as Day 2
rows = []
for name, pipe in [("Logistic regression", logit), ("XGBoost (tuned)", tuned)]:
    oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    t, _ = best_threshold(y_train, oof, X_train["MonthlyCharges"], biz)
    fitted = pipe.fit(X_train, y_train)
    p = fitted.predict_proba(X_test)[:, 1]
    flag = p >= t
    rows.append({"model": name, "threshold": t, "test ROC-AUC": roc_auc_score(y_test, p),
                 "test PR-AUC": average_precision_score(y_test, p), "Brier": brier_score_loss(y_test, p),
                 "contacted": int(flag.sum()), "recall": y_test.to_numpy()[flag].sum() / y_test.sum(),
                 "net value": net_value(y_test, flag, X_test["MonthlyCharges"], biz)})
comparison = pd.DataFrame(rows)
print(comparison.round(3).to_string(index=False))
comparison.to_csv("reports/model_comparison.csv", index=False)


# ---- Step 6: SHAP, global view
prep_t = tuned.named_steps["prep"]
xgb_model = tuned.named_steps["model"]
Xt = to_dense(prep_t.transform(X))
names = list(prep_t.get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
sv = explainer.shap_values(Xt)
p_all = xgb_model.predict_proba(Xt)[:, 1]
margin = np.log(p_all / (1 - p_all))
print("additivity check (max abs error):", float(np.abs(explainer.expected_value + sv.sum(axis=1) - margin).max()) < 1e-3)
glob = pd.Series(np.abs(sv).mean(axis=0), index=pretty_feature_names(names)).sort_values(ascending=False)
print("top 8 features by mean |SHAP|:")
print(glob.head(8).round(3).to_string())
shap.summary_plot(sv, Xt, feature_names=pretty_feature_names(names), max_display=12, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=150, bbox_inches="tight")
plt.close()


# ---- Step 7: top-3 reasons for every customer
reasons = top_reasons(sv, names, X, k=3)
ids = pd.read_csv("data/raw/telco_churn.csv")["customerID"]
reasons.insert(0, "customerID", ids.to_numpy())
reasons.insert(1, "churn_probability", p_all.round(3))
reasons.insert(2, "churned", y.to_numpy())
reasons.to_parquet("reports/reasons.parquet", index=False)
worst = reasons.sort_values("churn_probability", ascending=False).iloc[0]
print(f"riskiest customer: {worst['customerID']} | probability {worst['churn_probability']:.2f}")
print("  1.", worst["reason_1"], "| 2.", worst["reason_2"], "| 3.", worst["reason_3"])
print("most common #1 reason among customers with probability >= 0.5:")
print(reasons.loc[reasons["churn_probability"] >= 0.5, "reason_1"].value_counts().head(4).to_string())


# ---- Step 8: customer segments with k-means (no churn label used)
seg_prep = build_preprocess()
Z = to_dense(seg_prep.fit_transform(X))
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Z)
    rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
K = 4
labels = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(Z)
seg = X.assign(segment=labels, churned=y.to_numpy())
profile = seg.groupby("segment").agg(customers=("churned", "size"), churn_rate=("churned", "mean"),
                                     avg_tenure=("tenure", "mean"), avg_monthly=("MonthlyCharges", "mean"),
                                     top_contract=("Contract", lambda s: s.mode()[0]),
                                     top_internet=("InternetService", lambda s: s.mode()[0]))
print(profile.round(2).to_string())
seg.to_csv("reports/segments.csv", index_label="row")


# ---- Step 9: a tiny recommender for add-on services
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
net = X[X["InternetService"] != "No"]
M = (net[addons] == "Yes").astype(int).to_numpy()
norms = np.linalg.norm(M, axis=0)
sim = (M.T @ M) / np.outer(norms, norms)
np.fill_diagonal(sim, 0)
print("item-item cosine similarity:")
print(pd.DataFrame(sim, index=addons, columns=addons).round(2).to_string())
popularity = M.sum(axis=0)

def recommend(owned_mask, k, method):
    score = sim[:, owned_mask].sum(axis=1) if method == "similarity" else popularity.astype(float).copy()
    score[owned_mask] = -np.inf
    return np.argsort(-score)[:k]

def hit_rate(method, k):
    """Hide one owned add-on per customer (2+ add-ons only); is it among the top-k recommendations?"""
    rng = np.random.default_rng(0)
    hits = n = 0
    for row in M:
        owned = np.flatnonzero(row)
        if len(owned) < 2:
            continue
        hidden = rng.choice(owned)
        mask = row.astype(bool).copy()
        mask[hidden] = False
        hits += hidden in recommend(mask, k, method)
        n += 1
    return hits / n

print(f"leave-one-out on {int((M.sum(axis=1) >= 2).sum())} customers with 2+ add-ons:")
for method in ("popularity", "similarity"):
    print(f"  {method:<11} hit@1 {hit_rate(method, 1):.3f} | hit@2 {hit_rate(method, 2):.3f}")



# ---- Step 10: save the production bundle
joblib.dump({"model": tuned, "threshold": float(comparison.loc[comparison["model"] == "XGBoost (tuned)", "threshold"].iloc[0])},
            "models/churn_xgb.joblib")
print("saved models/churn_xgb.joblib | reasons rows:", len(reasons))



# ---- Exercises (solutions)
earliest_depth = min(early_rows, key=lambda r: r["best_iteration"])["max_depth"]
assert earliest_depth in (2, 3, 6)

top_feature = glob.index[0]
assert top_feature in pretty_feature_names(names)

high = reasons[reasons["churn_probability"] >= 0.5]
share_contract = high[["reason_1", "reason_2", "reason_3"]].eq("Contract = Month-to-month").any(axis=1).mean()
assert share_contract > 0.5

rates = profile["churn_rate"]
riskiest_segment = int(rates.idxmax())
assert rates.max() > 0.4

gain_at_3 = hit_rate("similarity", 3) - hit_rate("popularity", 3)
assert gain_at_3 >= 0
print(f"earliest stop: depth {earliest_depth} | top SHAP feature: {top_feature} | Month-to-month in top-3 reasons for {share_contract:.0%} of high-risk customers")
print(f"riskiest segment: {riskiest_segment} ({rates.max():.1%} churn vs {y.mean():.1%} overall) | similarity beats popularity at hit@3 by {gain_at_3:.3f}")
print("All exercises passed!")
