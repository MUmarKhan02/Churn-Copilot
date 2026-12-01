from datetime import date

import numpy as np
import pandas as pd


def md_table(df, float_format="{:.3f}"):
    cols = ["group"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx in df.index:
        cells = [str(idx)]
        for c in df.columns:
            v = df.at[idx, c]
            cells.append(float_format.format(v) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_model_card(path, f, tables):
    biz = f["biz"]
    show = ["customers", "base_rate", "flag_rate", "recall", "false_pos_rate", "precision", "avg_predicted"]
    group_md = "\n\n".join(f"**{name}**\n\n{md_table(t[show])}" for name, t in tables.items())
    text = f"""# Model Card: Churn Copilot churn predictor

Version 0.3 · {date.today().isoformat()} · Author: <your name>

## Model details
- Gradient-boosted trees (XGBoost) inside a scikit-learn pipeline (imputing, scaling, one-hot encoding), tuned with a 25-try random search.
- Output: a churn probability for each customer. Decision rule: flag customers with probability >= {f["threshold"]}.
- The threshold comes from a cost model (see config.yaml): ${biz["offer_cost"]} offer, {biz["success_rate"]:.0%} save rate, {biz["retained_months"]} months retained, {biz["gross_margin"]:.0%} margin. These are assumptions, not measured facts.

## Intended use
- Rank existing subscribers by churn risk so a retention team can prioritize offers, with a person reviewing every campaign list.
- Supply the top reasons per customer (SHAP) to a copilot that drafts policy-cited messages for human approval.

## Out-of-scope uses
- Denying service, changing prices, credit or any decision that disadvantages a customer.
- Fully automatic action on a single customer without review.
- Targeting or excluding customers by gender, age group or family status.
- Use on another company, country or product without re-validation.

## Training and evaluation data
- IBM Telco Customer Churn sample dataset: {f["n"]:,} customers, one snapshot, churn rate {f["churn_rate"]:.1%}. A public sample dataset, not a real production system, with no time dimension.
- Stratified 80/20 train/test split; tuning and thresholding used the training part only; the test set was used once.

## Metrics
| Measure | Value |
|---|---|
| Test PR-AUC | {f["test_pr_auc"]:.3f} |
| Test ROC-AUC | {f["test_roc_auc"]:.3f} |
| Test net value (1,409 customers) | ${f["test_net_value"]:,.0f} |
| Out-of-fold PR-AUC, all customers | {f["oof_pr_auc"]:.3f} |
| Out-of-fold ROC-AUC, all customers | {f["oof_roc_auc"]:.3f} |
| Flag rate / recall / precision at threshold | {f["flag_rate"]:.1%} / {f["recall"]:.1%} / {f["precision"]:.1%} |

## Performance by group (out-of-fold predictions, all customers)
{group_md}

## Fairness findings and decisions
- Replace this section with your own reading of the tables above: which gaps are large, which are within noise (see the bootstrap intervals), and what you decided.
- Record each mitigation you tried and why you did or did not adopt it.

## Ethical considerations
- Retention offers are a benefit. Being flagged more or less often changes who receives discounts.
- Gender, senior-citizen status and partner status are in the training features. Review whether they should stay.
- SHAP reasons describe the model, not the causes of churn. Do not present them to customers as facts.

## Caveats and recommendations
- Re-run the fairness audit and this card whenever the model, data or threshold changes.
- Monitor drift and the flag rate by group in production (Week 6).
- Re-estimate the cost assumptions from real campaign results before using the net-value numbers for decisions.
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
