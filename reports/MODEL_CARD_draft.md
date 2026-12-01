# Model Card: Churn Copilot churn predictor

Version 0.3 · 2026-11-30 · Author: <your name>

## Model details
- Gradient-boosted trees (XGBoost) inside a scikit-learn pipeline (imputing, scaling, one-hot encoding), tuned with a 25-try random search.
- Output: a churn probability for each customer. Decision rule: flag customers with probability >= 0.37.
- The threshold comes from a cost model (see config.yaml): $60 offer, 40% save rate, 12 months retained, 50% margin. These are assumptions, not measured facts.

## Intended use
- Rank existing subscribers by churn risk so a retention team can prioritize offers, with a person reviewing every campaign list.
- Supply the top reasons per customer (SHAP) to a copilot that drafts policy-cited messages for human approval.

## Out-of-scope uses
- Denying service, changing prices, credit or any decision that disadvantages a customer.
- Fully automatic action on a single customer without review.
- Targeting or excluding customers by gender, age group or family status.
- Use on another company, country or product without re-validation.

## Training and evaluation data
- IBM Telco Customer Churn sample dataset: 7,043 customers, one snapshot, churn rate 26.5%. A public sample dataset, not a real production system, with no time dimension.
- Stratified 80/20 train/test split; tuning and thresholding used the training part only; the test set was used once.

## Metrics
| Measure | Value |
|---|---|
| Test PR-AUC | 0.668 |
| Test ROC-AUC | 0.850 |
| Test net value (1,409 customers) | $20,649 |
| Out-of-fold PR-AUC, all customers | 0.668 |
| Out-of-fold ROC-AUC, all customers | 0.850 |
| Flag rate / recall / precision at threshold | 30.7% / 69.0% / 59.6% |

## Performance by group (out-of-fold predictions, all customers)
**gender**

| group | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
|---|---|---|---|---|---|---|---|
| Female | 3488 | 0.269 | 0.312 | 0.692 | 0.171 | 0.598 | 0.268 |
| Male | 3555 | 0.262 | 0.303 | 0.687 | 0.167 | 0.593 | 0.263 |

**senior**

| group | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
|---|---|---|---|---|---|---|---|
| Not senior | 5901 | 0.236 | 0.264 | 0.650 | 0.145 | 0.581 | 0.239 |
| Senior | 1142 | 0.417 | 0.531 | 0.807 | 0.333 | 0.634 | 0.402 |

**partner**

| group | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
|---|---|---|---|---|---|---|---|
| Has partner | 3402 | 0.197 | 0.201 | 0.593 | 0.105 | 0.580 | 0.196 |
| No partner | 3641 | 0.330 | 0.406 | 0.743 | 0.240 | 0.603 | 0.330 |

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
