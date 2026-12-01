import numpy as np

from src.churn.rag import VectorStore, window_chunks


def toy_embed(texts):
    return np.array([[t.count("a"), t.count("b"), t.count("c")] for t in texts], dtype=float)


def test_window_chunks_cover_every_word_with_overlap():
    words = [f"w{i}" for i in range(100)]
    windows = window_chunks(words, size=40, overlap=10)
    assert set(" ".join(windows).split()) == set(words)
    assert windows[0].split()[-10:] == windows[1].split()[:10]


def test_vector_store_returns_the_closest_item_first():
    items = [{"id": 0, "customer": "x", "text": "aaa"}, {"id": 1, "customer": "y", "text": "bbb"}]
    store = VectorStore(toy_embed)
    store.add(items)
    assert store.search("aa", k=1)[0][0]["id"] == 0


def test_filter_limits_results_to_matching_items():
    items = [{"id": 0, "customer": "x", "text": "aaa"}, {"id": 1, "customer": "y", "text": "aab"}]
    store = VectorStore(toy_embed)
    store.add(items)
    hits = store.search("aaa", k=5, where=lambda item: item["customer"] == "y")
    assert [item["id"] for item, _ in hits] == [1]
