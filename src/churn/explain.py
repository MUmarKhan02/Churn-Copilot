import numpy as np
import pandas as pd

from src.churn.features import NUMERIC


def to_dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def top_reasons(shap_values, feature_names, raw_X, k=3):
    """For every customer: the k statements that push churn risk UP the most.

    A statement is only used if it is true for that customer: a numeric feature
    (tenure, MonthlyCharges ...) or a category the customer really has (Contract = Month-to-month).
    """
    names = [f.split("__", 1)[1] for f in feature_names]
    is_cat = np.array([f.startswith("cat__") for f in feature_names])
    raw = raw_X.reset_index(drop=True)
    out = {f"reason_{i + 1}": [] for i in range(k)}
    out.update({f"reason_{i + 1}_shap": [] for i in range(k)})
    for row in range(len(raw)):
        s = shap_values[row].copy()
        for j, name in enumerate(names):  # hide "not X" dummies: they are not a true statement
            if is_cat[j]:
                col, val = name.split("_", 1)
                if str(raw.loc[row, col]) != val:
                    s[j] = -np.inf
        for rank, j in enumerate(np.argsort(-s)[:k]):
            if is_cat[j]:
                col, val = names[j].split("_", 1)
                text = f"{col} = {val}"
            else:
                text = f"{names[j]} = {raw.loc[row, names[j]]:g}"
            out[f"reason_{rank + 1}"].append(text)
            out[f"reason_{rank + 1}_shap"].append(round(float(shap_values[row, j]), 3))
    return pd.DataFrame(out)


def pretty_feature_names(feature_names):
    """'cat__Contract_Month-to-month' -> 'Contract = Month-to-month'; 'num__tenure' -> 'tenure'."""
    pretty = []
    for f in feature_names:
        kind, name = f.split("__", 1)
        pretty.append(name.replace("_", " = ", 1) if kind == "cat" else name)
    return pretty
