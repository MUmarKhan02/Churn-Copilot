"""Retrieval over support tickets: chunking, embedders, and a small vector store."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.churn.embeddings import TicketEmbedder
from src.churn.tickets import TOPICS


PHRASE_TO_TOPIC = {phrase: topic for topic, phrases in TOPICS.items() for phrase in phrases}


def topic_of(chunk):
    return next((topic for phrase, topic in PHRASE_TO_TOPIC.items() if phrase in chunk), None)


def chunk_tickets(df):
    chunks = []
    for customer, text in zip(df["customerID"], df["ticket_text"]):
        for k, part in enumerate(p.strip() for p in text.split(" . ")):
            if part:
                chunks.append({"id": f"{customer}-{k}", "customer": customer, "text": part})
    return chunks


def window_chunks(words, size=40, overlap=10):
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(1, len(words) - overlap), step)]


def tfidf_embedder(texts):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
    return lambda batch: tfidf.transform(batch).toarray()


def ppmi_embedder(texts, dim=16):
    embedder = TicketEmbedder(dim=dim, min_count=5).fit(texts)
    return embedder.transform


class VectorStore:
    def __init__(self, embed):
        self.embed = embed
        self.items = []
        self.matrix = None

    def add(self, items):
        matrix = self.embed([item["text"] for item in items])
        self.matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
        self.items = list(items)

    def search(self, query, k=5, where=None):
        q = self.embed([query])[0]
        q = q / (np.linalg.norm(q) + 1e-12)
        idx = np.array([i for i, item in enumerate(self.items) if where is None or where(item)], dtype=int)
        scores = self.matrix[idx] @ q
        order = np.argsort(-scores)[:k]
        return [(self.items[idx[j]], float(scores[j])) for j in order]


def precision_at_k(store, queries, k=5):
    result = {}
    for topic, texts in queries.items():
        per_query = [np.mean([topic_of(item["text"]) == topic for item, _ in store.search(q, k)]) for q in texts]
        result[topic] = float(np.mean(per_query))
    return result
