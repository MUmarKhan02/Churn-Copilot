"""Word and document embeddings learned from the tickets themselves (PPMI + SVD).

A tiny, transparent cousin of word2vec: count which words appear near each other, turn the counts into
positive pointwise mutual information (PPMI), and compress with an SVD. Words used in similar
contexts end up with similar vectors.
"""
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def sentences(texts):
    """Split each customer's text into single tickets so context windows never cross a ticket border."""
    return [tokenize(part) for t in texts for part in t.split(" . ") if part.strip()]


def build_vocab(sents, min_count=5):
    counts = Counter(w for s in sents for w in s)
    words = sorted(w for w, c in counts.items() if c >= min_count)
    return {w: i for i, w in enumerate(words)}


def cooccurrence(sents, vocab, window=3):
    C = np.zeros((len(vocab), len(vocab)))
    for s in sents:
        ids = [vocab[w] for w in s if w in vocab]
        for i, a in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    C[a, ids[j]] += 1
    return C


def ppmi(C, alpha=0.75):
    """Positive PMI with context smoothing: max(0, log(P(w,c) / (P(w) P(c)^alpha)))."""
    total = C.sum()
    pw = C.sum(axis=1, keepdims=True) / total
    pc = C.sum(axis=0, keepdims=True) ** alpha
    pc = pc / pc.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log((C / total) / (pw * pc))
    pmi[~np.isfinite(pmi)] = 0.0
    return np.maximum(pmi, 0.0)


def svd_vectors(P, dim=16):
    U, S, _ = np.linalg.svd(P, full_matrices=False)
    V = U[:, :dim] * np.sqrt(S[:dim])
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)


def nearest(word, vocab, V, k=5):
    inv = {i: w for w, i in vocab.items()}
    sims = V @ V[vocab[word]]
    order = [i for i in np.argsort(-sims) if inv[i] != word][:k]
    return [(inv[i], round(float(sims[i]), 2)) for i in order]


class TicketEmbedder(BaseEstimator, TransformerMixin):
    """Learns word vectors from the TRAINING texts only, then maps each customer's text to one vector
    (the idf-weighted average of its word vectors; all zeros when there is no text)."""

    def __init__(self, dim=16, window=3, min_count=5):
        self.dim, self.window, self.min_count = dim, window, min_count

    def fit(self, texts, y=None):
        sents = sentences(texts)
        self.vocab_ = build_vocab(sents, self.min_count)
        self.vectors_ = svd_vectors(ppmi(cooccurrence(sents, self.vocab_, self.window)), self.dim)
        df = Counter(w for s in sents for w in set(s) if w in self.vocab_)
        n = len(sents)
        self.idf_ = {w: np.log((1 + n) / (1 + df[w])) + 1 for w in self.vocab_}
        return self

    def transform(self, texts):
        out = np.zeros((len(texts), self.vectors_.shape[1]))
        for r, t in enumerate(np.asarray(texts)):
            ws = [w for w in tokenize(t) if w in self.vocab_]
            if ws:
                wts = np.array([self.idf_[w] for w in ws])
                out[r] = (self.vectors_[[self.vocab_[w] for w in ws]] * wts[:, None]).sum(axis=0) / wts.sum()
        return out



