import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.churn.evaluate import net_value


def group_table(y_true, proba, flagged, monthly, group, biz):
    """One row per group: how often it is flagged, who we catch, who we wrongly flag, and how well calibrated."""
    y_true, proba, monthly, group = map(np.asarray, (y_true, proba, monthly, group))
    flagged = np.asarray(flagged).astype(bool)
    rows = []
    for g in pd.unique(group):
        m = group == g
        yt, fl = y_true[m], flagged[m]
        rows.append({"group": g, "customers": int(m.sum()), "base_rate": yt.mean(), "flag_rate": fl.mean(),
                     "recall": fl[yt == 1].mean(), "false_pos_rate": fl[yt == 0].mean(),
                     "precision": yt[fl].mean() if fl.any() else np.nan,
                     "avg_predicted": proba[m].mean(), "roc_auc": roc_auc_score(yt, proba[m]),
                     "net_value_per_customer": net_value(yt, fl, monthly[m], biz) / m.sum()})
    return pd.DataFrame(rows).set_index("group")


def gap_summary(table):
    """Worst-case differences between groups, plus the four-fifths (80%) rule on flag rates."""
    return {"flag_rate_ratio": table["flag_rate"].min() / table["flag_rate"].max(),
            "recall_gap": table["recall"].max() - table["recall"].min(),
            "fpr_gap": table["false_pos_rate"].max() - table["false_pos_rate"].min()}


def _metric(y, fl, kind):
    if kind == "flag_rate":
        return fl.mean()
    if kind == "recall":
        return fl[y == 1].mean()
    return fl[y == 0].mean()  # false_pos_rate


def bootstrap_gap(y_true, flagged, group, a, b, kind, n_boot=1000, seed=0):
    """Gap in a metric between group a and group b with a 95% bootstrap interval."""
    y_true, group = np.asarray(y_true), np.asarray(group)
    flagged = np.asarray(flagged).astype(bool)
    rng = np.random.default_rng(seed)
    ia, ib = np.flatnonzero(group == a), np.flatnonzero(group == b)
    point = _metric(y_true[ia], flagged[ia], kind) - _metric(y_true[ib], flagged[ib], kind)
    gaps = []
    for _ in range(n_boot):
        sa, sb = rng.choice(ia, len(ia)), rng.choice(ib, len(ib))
        gaps.append(_metric(y_true[sa], flagged[sa], kind) - _metric(y_true[sb], flagged[sb], kind))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return float(point), float(lo), float(hi)
