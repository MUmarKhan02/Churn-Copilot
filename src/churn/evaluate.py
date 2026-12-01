import numpy as np
import pandas as pd
import yaml


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def value_per_save(monthly_charges, biz):
    """Profit we keep when a churner is saved: monthly bill x months retained x margin."""
    return np.asarray(monthly_charges) * biz["retained_months"] * biz["gross_margin"]


def net_value(y_true, flagged, monthly_charges, biz):
    """Expected profit of a policy: saved churners minus the cost of every offer made."""
    y_true, flagged = np.asarray(y_true), np.asarray(flagged).astype(bool)
    gain = (value_per_save(monthly_charges, biz) * biz["success_rate"])[flagged & (y_true == 1)].sum()
    return gain - flagged.sum() * biz["offer_cost"]


def best_threshold(y_true, proba, monthly_charges, biz, grid=None):
    grid = np.round(np.arange(0.05, 0.95, 0.01), 2) if grid is None else grid
    values = np.array([net_value(y_true, proba >= t, monthly_charges, biz) for t in grid])
    return float(grid[values.argmax()]), float(values.max())


def lift_table(y_true, proba):
    d = pd.DataFrame({"p": proba, "y": np.asarray(y_true)}).sort_values("p", ascending=False).reset_index(drop=True)
    d["decile"] = np.arange(len(d)) * 10 // len(d) + 1
    g = d.groupby("decile")["y"].agg(churners="sum", customers="size", churn_rate="mean")
    g["lift"] = g["churn_rate"] / d["y"].mean()
    g["cum_captured"] = g["churners"].cumsum() / d["y"].sum()
    return g
