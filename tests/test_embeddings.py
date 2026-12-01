import numpy as np

from src.churn.embeddings import TicketEmbedder, build_vocab, cooccurrence, ppmi, sentences

TEXTS = ["my internet is very slow . the price keeps going up", "i want to cancel my service", "", "my bill is higher than last month"] * 30


def test_ppmi_is_never_negative():
    s = sentences(TEXTS)
    P = ppmi(cooccurrence(s, build_vocab(s, 1), window=2))
    assert (P >= 0).all()


def test_empty_text_gives_a_zero_vector():
    out = TicketEmbedder(dim=4, min_count=1).fit(TEXTS).transform(["", "my internet is slow"])
    assert np.allclose(out[0], 0) and not np.allclose(out[1], 0)


def test_same_texts_give_same_vectors():
    a = TicketEmbedder(dim=4, min_count=1).fit(TEXTS).transform(TEXTS[:5])
    b = TicketEmbedder(dim=4, min_count=1).fit(TEXTS).transform(TEXTS[:5])
    assert np.allclose(a, b)
