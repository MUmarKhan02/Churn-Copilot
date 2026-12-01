import numpy as np
import pandas as pd

from src.churn.rag import VectorStore, chunk_tickets, ppmi_embedder, precision_at_k, tfidf_embedder, topic_of, window_chunks

tickets = pd.read_csv("data/tickets.csv").fillna("")
chunks = chunk_tickets(tickets)
texts = [c["text"] for c in chunks]


# ---- Step 1: chunking
print("chunks:", len(chunks), "| example:", chunks[1])
long_text = " ".join(texts[:30])
windows = window_chunks(long_text.split(), size=40, overlap=10)
print("window chunks:", len(windows), "| last 10 words of window 0 == first 10 of window 1:", windows[0].split()[-10:] == windows[1].split()[:10])


# ---- Step 2: two indexes over the same chunks
tfidf_store, ppmi_store = VectorStore(tfidf_embedder(texts)), VectorStore(ppmi_embedder(texts))
tfidf_store.add(chunks)
ppmi_store.add(chunks)
print("matrix shapes:", tfidf_store.matrix.shape, ppmi_store.matrix.shape)


# ---- Step 3: search
for name, store in (("TF-IDF", tfidf_store), ("PPMI", ppmi_store)):
    hits = store.search("my internet is very slow", k=3)
    print(name, [(item["text"][:45], round(score, 2)) for item, score in hits])
some_customer = chunks[5]["customer"]
mine = tfidf_store.search("billing problem", k=3, where=lambda item: item["customer"] == some_customer)
print("filtered to one customer:", [item["id"] for item, _ in mine])


# ---- Step 4: measure retrieval quality
QUERIES = {
    "slow": ["internet very slow", "connection keeps dropping", "speed is terrible"],
    "outage": ["service is down", "network outage in my area", "no connection at all"],
    "billing": ["extra charge on my bill", "do not understand the fee", "invoice looks wrong"],
    "price": ["too expensive", "price keeps going up", "found a cheaper plan"],
    "support": ["waited for support", "nobody called back", "agent could not help"],
    "howto": ["how do i change my password", "where can i see usage", "add a line"],
    "cancel": ["i want to cancel", "close my account", "leaving for another provider"],
}
share = {t: float(np.mean([topic_of(x) == t for x in texts])) for t in QUERIES}
random_baseline = float(np.mean(list(share.values())))
for name, store in (("TF-IDF", tfidf_store), ("PPMI", ppmi_store)):
    per_topic = precision_at_k(store, QUERIES, k=5)
    print(f"{name}: mean precision@5 {np.mean(list(per_topic.values())):.2f} | per topic", {t: round(v, 2) for t, v in per_topic.items()})
print(f"random baseline: {random_baseline:.2f}")



million = cost(64, 17, cfg) * 1_000_000
assert round(million) == 447

n_windows = len(window_chunks([str(i) for i in range(100)], size=20, overlap=5))
assert n_windows == 7

# in tests/test_llm.py
def test_extract_json_needs_braces():
    with pytest.raises(ValueError):
        extract_json("no json here")

# Exercise 4 in code, inside VectorStore.search before returning:
# if scores.size and scores.max() == 0: warn the caller "query has no known words"
