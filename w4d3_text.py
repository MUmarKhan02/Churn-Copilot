import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.churn.evaluate import best_threshold, load_config, net_value
from src.churn.features import CATEGORICAL, NUMERIC, build_preprocess, load_telco
from src.churn.tickets import LEAKY, make_tickets

pd.set_option("display.width", 120)
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]
TAB = NUMERIC + CATEGORICAL




# ---- Step 2: synthetic tickets, and the first look at them
df = load_telco()
df["ticket_text"] = make_tickets(df, seed=0)
df["n_tickets"] = df["ticket_text"].map(lambda t: 0 if not t else t.count(" . ") + 1)
has = df["ticket_text"].str.len() > 0
print("customers with at least one ticket:", f"{has.mean():.1%}", "| churners:", f"{has[df.churned == 1].mean():.1%}", "| stayers:", f"{has[df.churned == 0].mean():.1%}")
print("average tickets per customer: churners", round(df.loc[df.churned == 1, "n_tickets"].mean(), 2), "| stayers", round(df.loc[df.churned == 0, "n_tickets"].mean(), 2))
print("average words per customer's text:", round(df["ticket_text"].str.split().str.len().mean(), 1))
for label in (1, 0):
    print(f"example text, churned={label}:", repr(df.loc[(df.churned == label) & has, "ticket_text"].iloc[3]))
df.assign(customerID=pd.read_csv("data/raw/telco_churn.csv")["customerID"])[["customerID", "churned", "ticket_text"]].to_csv("data/tickets.csv", index=False)



# ---- Step 3: bag of words and TF-IDF by hand, checked against scikit-learn
docs = ["slow internet slow", "internet bill", "cancel my bill"]
cv_ = CountVectorizer()
counts = cv_.fit_transform(docs).toarray()
vocab = list(cv_.get_feature_names_out())
print("vocabulary:", vocab)
print("word counts per document:\n", counts)
n_docs = len(docs)
df_count = (counts > 0).sum(axis=0)
idf = np.log((1 + n_docs) / (1 + df_count)) + 1            # scikit-learn's smoothed idf
tfidf_hand = counts * idf
tfidf_hand = tfidf_hand / np.linalg.norm(tfidf_hand, axis=1, keepdims=True)
tfidf_sk = TfidfVectorizer().fit_transform(docs).toarray()
print("idf:", dict(zip(vocab, idf.round(3).tolist())))
print("hand-made TF-IDF equals scikit-learn:", bool(np.allclose(tfidf_hand, tfidf_sk)))
print("TF-IDF of document 0:", dict(zip(vocab, tfidf_hand[0].round(3).tolist())))

# ---- Step 4: split, then a text-only model
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True)
text_only = Pipeline([("tfidf", tfidf()), ("lr", LogisticRegression(max_iter=1000))])
s = cross_validate(text_only, X_train["ticket_text"], y_train, cv=cv, scoring={"roc": "roc_auc", "pr": "average_precision"})
print(f"text only (CV): ROC-AUC {s['test_roc'].mean():.3f} | PR-AUC {s['test_pr'].mean():.3f} | base rate {y_train.mean():.3f}")
vec = tfidf().fit(X_train["ticket_text"])
print("features learned from the text:", len(vec.get_feature_names_out()), "| examples:", list(vec.get_feature_names_out()[100:106]))


# ---- Step 5: numbers only vs numbers + text, same models, same folds, same cost model
def build(kind, use_text, drop_words=(), ngram=(1, 2), count_only=False):
    parts = [("tab", build_preprocess(), TAB)]
    if count_only:
        parts.append(("cnt", "passthrough", ["n_tickets"]))
    if use_text:
        stop = list(drop_words) or None
        parts.append(("txt", TfidfVectorizer(ngram_range=ngram, min_df=5, sublinear_tf=True, stop_words=stop), "ticket_text"))
    prep = ColumnTransformer(parts)
    model = (LogisticRegression(max_iter=2000) if kind == "logistic" else
             XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8,
                           colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=0))
    return Pipeline([("prep", prep), ("model", model)])

def evaluate(pipe, Xtr, Xte):
    folds = cross_validate(pipe, Xtr, y_train, cv=cv, scoring="average_precision")["test_score"]
    oof = cross_val_predict(pipe, Xtr, y_train, cv=cv, method="predict_proba")[:, 1]
    t, _ = best_threshold(y_train, oof, X_train["MonthlyCharges"], biz)
    p = pipe.fit(Xtr, y_train).predict_proba(Xte)[:, 1]
    return {"CV PR-AUC": f"{folds.mean():.3f} ± {folds.std():.3f}", "test PR-AUC": average_precision_score(y_test, p),
            "test ROC-AUC": roc_auc_score(y_test, p), "threshold": t, "net value": net_value(y_test, p >= t, X_test["MonthlyCharges"], biz)}

rng = np.random.default_rng(0)
X_train_shuf, X_test_shuf = X_train.copy(), X_test.copy()
X_train_shuf["ticket_text"] = rng.permutation(X_train["ticket_text"].to_numpy())
X_test_shuf["ticket_text"] = rng.permutation(X_test["ticket_text"].to_numpy())
rows = []
for kind in ("logistic", "xgboost"):
    rows.append({"model": f"{kind}: numbers only", **evaluate(build(kind, False), X_train, X_test)})
    rows.append({"model": f"{kind}: numbers + ticket COUNT only", **evaluate(build(kind, False, count_only=True), X_train, X_test)})
    rows.append({"model": f"{kind}: numbers + text", **evaluate(build(kind, True), X_train, X_test)})
    rows.append({"model": f"{kind}: numbers + SHUFFLED text", **evaluate(build(kind, True), X_train_shuf, X_test_shuf)})
    rows.append({"model": f"{kind}: numbers + text without leaky words", **evaluate(build(kind, True, LEAKY), X_train, X_test)})
results = pd.DataFrame(rows)
print(results.round(3).to_string(index=False))
results.to_csv("reports/text_feature_comparison.csv", index=False)



# ---- Step 6: which words push the prediction toward churn?
final = build("logistic", True, ngram=(1, 1)).fit(X_train, y_train)
names = final.named_steps["prep"].get_feature_names_out()
coef = pd.Series(final.named_steps["model"].coef_[0], index=names)
words = coef[[n.startswith("txt__") for n in names]]
words.index = [n.replace("txt__", "") for n in words.index]
print("words most linked to churn:", list(words.sort_values(ascending=False).head(8).round(2).items()))
print("words most linked to staying:", list(words.sort_values().head(6).round(2).items()))



# ---- Step 7: save the text-aware model
joblib.dump(build("xgboost", True).fit(X_train, y_train), "models/churn_text_xgb.joblib")
print("saved models/churn_text_xgb.joblib")



# ---- Exercises (solutions)
assert abs(idf[vocab.index("internet")] - (np.log(4 / 3) + 1)) < 1e-9
assert "cancel" in vocab and idf[vocab.index("cancel")] > idf[vocab.index("internet")]
leaky_share = float(X["ticket_text"].str.contains("cancel|close my|switching").mean())
no_ticket = float((~has).mean())
print(f"idf('internet') = {idf[vocab.index('internet')]:.3f} | idf('cancel') = {idf[vocab.index('cancel')]:.3f} | share of customers whose text contains a leaky phrase: {leaky_share:.1%} | customers with no ticket: {no_ticket:.1%}")
print("All exercises passed!")



