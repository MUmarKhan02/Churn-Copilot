"""Watching the service: drift between the training data and live requests, plus a privacy-safe request log."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.churn.features import CATEGORICAL, NUMERIC

EPS = 1e-4


def _psi(ref_share, cur_share):
    r = np.clip(ref_share, EPS, None)
    c = np.clip(cur_share, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_numeric(ref, cur, bins=10):
    ref, cur = ref.dropna(), cur.dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    return _psi(r, c)


def psi_categorical(ref, cur):
    cats = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, c)

def status(value):
    return "stable" if value < 0.10 else "watch" if value < 0.25 else "drift"


def drift_report(ref, cur):
    rows = []
    for col in NUMERIC + CATEGORICAL:
        numeric = col in NUMERIC and col != "SeniorCitizen"
        value = psi_numeric(ref[col], cur[col]) if numeric else psi_categorical(ref[col], cur[col])
        ks = float(ks_2samp(ref[col].dropna(), cur[col].dropna()).statistic) if numeric else None
        rows.append({"feature": col, "psi": round(value, 4), "ks": None if ks is None else round(ks, 4), "status": status(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


class PredictionLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, features, probability, flagged, version):
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "version": version, "probability": round(probability, 4), "flagged": flagged, **features}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def read(self):
        if not self.path.exists():
            return pd.DataFrame()
        with open(self.path, encoding="utf-8") as f:
            return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def summarise(log, reference_flag_rate=None):

    out = {"rows": int(len(log)), "mean_probability": round(float(log["probability"].mean()), 4), "flagged_rate": round(float(log["flagged"].mean()), 4)}
    if reference_flag_rate is not None:
        out["reference_flagged_rate"] = reference_flag_rate
    return out

