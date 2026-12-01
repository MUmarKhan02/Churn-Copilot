import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.churn.embeddings import (TicketEmbedder, build_vocab, cooccurrence, nearest, ppmi, sentences,
                                  svd_vectors, tokenize)
from src.churn.evaluate import best_threshold, load_config, net_value
from src.churn.features import CATEGORICAL, NUMERIC, build_preprocess, load_telco
from src.churn.tickets import TOPICS, make_tickets

pd.set_option("display.width", 130)
cfg = load_config()
biz, SEED = cfg["business"], cfg["modelling"]["seed"]
TAB = NUMERIC + CATEGORICAL


# ---- Step 2: "you shall know a word by the company it keeps" - co-occurrence by hand
toy = [["slow", "internet"], ["slow", "internet", "bill"], ["cheap", "bill"]]
vocab_toy = build_vocab(toy, min_count=1)
C = cooccurrence(toy, vocab_toy, window=1)
words = list(vocab_toy)
print("toy vocabulary:", words)
print("co-occurrence counts (window 1):\n", C.astype(int))
P = ppmi(C, alpha=1.0)
i, j = vocab_toy["slow"], vocab_toy["internet"]
total, pw, pc = C.sum(), C[i].sum() / C.sum(), C[:, j].sum() / C.sum()
by_hand = max(0.0, float(np.log((C[i, j] / total) / (pw * pc))))
print(f"PPMI(slow, internet) by hand {by_hand:.3f} | from the function {P[i, j]:.3f}")
print("PPMI(slow, bill) =", round(float(P[vocab_toy['slow'], vocab_toy['bill']]), 3), "(they never share a ticket window)")


# ---- Step 3: learn word vectors from the training tickets
df = load_telco()
df["ticket_text"] = make_tickets(df, seed=0)
df["n_tickets"] = df["ticket_text"].map(lambda t: 0 if not t else t.count(" . ") + 1)
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"], stratify=y, random_state=SEED)
sents = sentences(X_train["ticket_text"])
vocab = build_vocab(sents, min_count=5)
V = svd_vectors(ppmi(cooccurrence(sents, vocab, window=3)), dim=16)
print("tickets:", len(sents), "| vocabulary:", len(vocab), "words | vector size:", V.shape[1])
for w in ("slow", "price", "cancel", "support"):
    print(f"nearest to '{w}':", nearest(w, vocab, V, k=4))



# ---- Step 4: one vector per customer, inside the pipeline, compared on the churn task
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)

def build(kind, text):
    parts = [("tab", build_preprocess(), TAB)]
    if text == "count":
        parts.append(("cnt", "passthrough", ["n_tickets"]))
    elif text == "tfidf":
        parts.append(("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=5, sublinear_tf=True), "ticket_text"))
    elif text == "embed":
        parts.append(("emb", TicketEmbedder(dim=16), "ticket_text"))
    model = (LogisticRegression(max_iter=2000) if kind == "logistic" else
             XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=3, min_child_weight=5, subsample=0.8,
                           colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=0))
    return Pipeline([("prep", ColumnTransformer(parts)), ("model", model)])

def evaluate(pipe, Xtr, Xte):
    folds = cross_validate(pipe, Xtr, y_train, cv=cv, scoring="average_precision")["test_score"]
    oof = cross_val_predict(pipe, Xtr, y_train, cv=cv, method="predict_proba")[:, 1]
    t, _ = best_threshold(y_train, oof, X_train["MonthlyCharges"], biz)
    p = pipe.fit(Xtr, y_train).predict_proba(Xte)[:, 1]
    return {"CV PR-AUC": f"{folds.mean():.3f} ± {folds.std():.3f}", "test PR-AUC": average_precision_score(y_test, p),
            "test ROC-AUC": roc_auc_score(y_test, p), "net value": net_value(y_test, p >= t, X_test["MonthlyCharges"], biz)}

rng = np.random.default_rng(0)
Xs_train, Xs_test = X_train.copy(), X_test.copy()
Xs_train["ticket_text"] = rng.permutation(X_train["ticket_text"].to_numpy())
Xs_test["ticket_text"] = rng.permutation(X_test["ticket_text"].to_numpy())
rows = []
for kind in ("logistic", "xgboost"):
    rows.append({"model": f"{kind}: numbers only", **evaluate(build(kind, None), X_train, X_test)})
    rows.append({"model": f"{kind}: + ticket COUNT", **evaluate(build(kind, "count"), X_train, X_test)})
    rows.append({"model": f"{kind}: + TF-IDF text", **evaluate(build(kind, "tfidf"), X_train, X_test)})
    rows.append({"model": f"{kind}: + 16-number embedding", **evaluate(build(kind, "embed"), X_train, X_test)})
    rows.append({"model": f"{kind}: + SHUFFLED embedding", **evaluate(build(kind, "embed"), Xs_train, Xs_test)})
results = pd.DataFrame(rows)
print(results.round(3).to_string(index=False))
results.to_csv("reports/embedding_comparison.csv", index=False)



# ---- Step 5: semantic search over single tickets, TF-IDF against embeddings
tickets = [t for txt in X_test["ticket_text"] for t in txt.split(" . ") if t.strip()]
topic_of = {phrase: topic for topic, phrases in TOPICS.items() for phrase in phrases}
truth = [next((topic_of[p] for p in topic_of if p in t), None) for t in tickets]
embedder = TicketEmbedder(dim=16).fit(X_train["ticket_text"])
E = embedder.transform(tickets)
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
tfidf = TfidfVectorizer(sublinear_tf=True).fit(X_train["ticket_text"])
T = tfidf.transform(tickets)
queries = {"my connection is really bad": "slow", "the line is down": "outage", "why is my invoice so high": "billing",
           "this costs too much": "price", "nobody helped me on the phone": "support", "i want to leave": "cancel"}
def precision_at_5(scores, topic):
    top = np.argsort(-scores)[:5]
    return float(np.mean([truth[k] == topic for k in top]))
res = []
for q, topic in queries.items():
    e = embedder.transform([q])[0]; e = e / (np.linalg.norm(e) + 1e-12)
    res.append({"query": q, "topic": topic, "TF-IDF P@5": precision_at_5((T @ tfidf.transform([q]).T).toarray().ravel(), topic),
                "embedding P@5": precision_at_5(E @ e, topic)})
res = pd.DataFrame(res)
print(f"{len(tickets)} test tickets")
print(res.round(2).to_string(index=False))
print("mean P@5 | TF-IDF", round(res["TF-IDF P@5"].mean(), 2), "| embedding", round(res["embedding P@5"].mean(), 2))



"""Optional extension: pretrained sentence embeddings for the support tickets.

Needs internet the first time (downloads about 90 MB) and: uv pip install sentence-transformers
Run from the repo root: python w4d4_sbert.py
"""
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.churn.evaluate import load_config
from src.churn.features import build_preprocess, load_telco
from src.churn.tickets import make_tickets

cfg = load_config()
df = load_telco()
df["ticket_text"] = make_tickets(df, seed=0)
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=cfg["modelling"]["test_size"],
                                                     stratify=y, random_state=cfg["modelling"]["seed"])

# 1. Encode every customer's text once. The model is pretrained, so nothing here is fitted on our labels.
model = SentenceTransformer("all-MiniLM-L6-v2")                    # 384 numbers per text
emb = lambda texts: model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
E_train, E_test = emb(X_train["ticket_text"]), emb(X_test["ticket_text"])
has_text = lambda s: (s.str.len() > 0).to_numpy()[:, None].astype(float)
E_train, E_test = E_train * has_text(X_train["ticket_text"]), E_test * has_text(X_test["ticket_text"])  # empty text -> zeros
print("embedding matrix:", E_train.shape)

# 2. numbers only vs numbers + embedding, same folds
prep = build_preprocess().fit(X_train)
dense = lambda m: m.toarray() if hasattr(m, "toarray") else np.asarray(m)
A_train, A_test = dense(prep.transform(X_train)), dense(prep.transform(X_test))
cv = StratifiedKFold(n_splits=cfg["modelling"]["cv_folds"], shuffle=True, random_state=0)
for name, (tr, te) in {"numbers only": (A_train, A_test),
                       "numbers + sentence embedding": (np.hstack([A_train, E_train]), np.hstack([A_test, E_test]))}.items():
    clf = LogisticRegression(max_iter=3000)
    cvs = cross_val_score(clf, tr, y_train, cv=cv, scoring="average_precision")
    test = average_precision_score(y_test, clf.fit(tr, y_train).predict_proba(te)[:, 1])
    print(f"{name}: CV PR-AUC {cvs.mean():.3f} ± {cvs.std():.3f} | test PR-AUC {test:.3f}")

# 3. semantic search: a query that shares NO words with the ticket it should find
tickets = [t for txt in X_test["ticket_text"] for t in txt.split(" . ") if t.strip()]
T = emb(tickets)
for q in ("why is my invoice so high", "my wifi is terrible"):
    top = np.argsort(-(T @ emb([q])[0]))[:3]
    print(q, "->", [tickets[i] for i in top])



# ---- Exercises (solutions)
assert abs(by_hand - P[i, j]) < 1e-9
v = V[vocab["slow"]]
assert abs(np.linalg.norm(v) - 1.0) < 1e-6
cos_slow_price = float(V[vocab["slow"]] @ V[vocab["price"]])
cos_slow_internet = float(V[vocab["slow"]] @ V[vocab["internet"]])
print(f"cosine(slow, internet) = {cos_slow_internet:.2f} | cosine(slow, price) = {cos_slow_price:.2f} | unit length: {np.linalg.norm(v):.1f}")
print("All exercises passed!")



