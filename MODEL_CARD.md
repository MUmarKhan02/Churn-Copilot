# Model Card: Churn Copilot churn predictor

Version 0.3 · 2026-10-28 · Author: Muhammad Umar Khanv

## Model details

- Gradient-boosted trees (XGBoost) inside a scikit-learn pipeline (imputing, scaling, one-hot encoding), tuned with a 25-try random search.
- Output: a churn probability for each customer. Decision rule: flag customers with probability >= 0.37.
- The threshold comes from a cost model (see config.yaml): $60 offer, 40% save rate, 12 months retained, 50% margin. These are assumptions, not measured facts.
- Compared against a logistic regression baseline (its own best threshold, 0.41). On the test set XGBoost scored higher on every measure: PR-AUC 0.668 vs 0.633, ROC-AUC 0.850 vs 0.842, Brier 0.134 vs 0.138, recall 71.1% vs 65.8%, and net value $20,649 vs $19,873 (+3.9%). The gain is modest, so the simpler baseline is a reasonable fallback if explainability or maintenance cost matters more.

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

| Measure                                     | Value                 |
| ------------------------------------------- | --------------------- |
| Test PR-AUC                                 | 0.668                 |
| Test ROC-AUC                                | 0.850                 |
| Test net value (1,409 customers)            | $20,649               |
| Out-of-fold PR-AUC, all customers           | 0.668                 |
| Out-of-fold ROC-AUC, all customers          | 0.850                 |
| Flag rate / recall / precision at threshold | 30.7% / 69.0% / 59.6% |

## Performance by group (out-of-fold predictions, all customers)

**gender**

| group  | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
| ------ | --------- | --------- | --------- | ------ | -------------- | --------- | ------------- |
| Female | 3488      | 0.269     | 0.312     | 0.692  | 0.171          | 0.598     | 0.268         |
| Male   | 3555      | 0.262     | 0.303     | 0.687  | 0.167          | 0.593     | 0.263         |

**senior**

| group      | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
| ---------- | --------- | --------- | --------- | ------ | -------------- | --------- | ------------- |
| Not senior | 5901      | 0.236     | 0.264     | 0.650  | 0.145          | 0.581     | 0.239         |
| Senior     | 1142      | 0.417     | 0.531     | 0.807  | 0.333          | 0.634     | 0.402         |

**partner**

| group       | customers | base_rate | flag_rate | recall | false_pos_rate | precision | avg_predicted |
| ----------- | --------- | --------- | --------- | ------ | -------------- | --------- | ------------- |
| Has partner | 3402      | 0.197     | 0.201     | 0.593  | 0.105          | 0.580     | 0.196         |
| No partner  | 3641      | 0.330     | 0.406     | 0.743  | 0.240          | 0.603     | 0.330         |

## Fairness findings and decisions

- Audited gender, senior-citizen status and partner status on out-of-fold predictions for all 7,043 customers.
- Gender: no meaningful gaps (flag rate 31.2% vs 30.3%, ratio 0.97; recall gap +0.5 points; false-positive rate 17.1% vs 16.7%). The differences are within sampling noise.
- Senior citizens and customers without a partner are flagged about twice as often as their counterparts (senior 53.1% vs 26.4%; no partner 40.6% vs 20.1%). Part of this reflects genuinely higher churn (41.7% vs 23.6% for seniors; 33.0% vs 19.7% without a partner), and predicted probabilities are well calibrated within each group (e.g. average predicted 0.402 vs actual 0.417 for seniors).
- The model still over-flags these groups beyond their churn rate: false-positive rates are 33.3% for seniors (vs 14.5%) and 24.0% for customers without a partner (vs 10.5%), so more of their offers are wasted. Ranking quality is also somewhat lower in these groups (ROC-AUC 0.809 for seniors vs 0.851; 0.831 without a partner vs 0.858).
- The flip side is under-service of the other groups: recall is 65.0% for non-seniors vs 80.7% for seniors, and 59.3% for customers with a partner vs 74.3% without. Churners who are non-senior or partnered are missed more often.
- The three attributes do not appear among the 12 most important features in the SHAP summary. The model relies mainly on contract type, tenure, online security, internet service type and monthly charges, which differ between these groups. This suggests the gaps come from correlated features rather than from the attributes themselves.
- Mitigation 1, removing the three columns: [TODO: copy the result from your script output: senior flag-rate ratio before → after, and net value change]. Because the gaps are driven by correlated features, this is not relied on as a fix.
- Mitigation 2, separate thresholds per group to equalize recall: [TODO: copy the net value cost from your script output]. It would narrow the recall gap but costs net value and uses senior status or partner status directly in the decision. Not adopted.
- Decision: keep one threshold (0.37) for everyone and keep the model as is. A flag triggers a discount, which is a benefit, so the main risks are wasted offers and under-service of non-senior and partnered churners. Both are documented here and the campaign list is reviewed by a person. Flag rate and recall by group will be monitored monthly once the model is deployed.

## Ethical considerations

- Retention offers are a benefit. Being flagged more or less often changes who receives discounts.
- Gender, senior-citizen status and partner status remain in the training features; removing them did not close the gaps (see above). They must not be used to target or exclude customers.
- The groups with the highest flag rates (seniors, customers without a partner) also have the highest false-positive rates, so reviewers should not treat a flag as proof that a customer is about to leave.
- SHAP reasons describe the model, not the causes of churn. Do not present them to customers as facts.

## Caveats and recommendations

- Re-run the fairness audit and this card whenever the model, data or threshold changes.
- Monitor drift and the flag rate and recall by group (gender, senior, partner) monthly in production.
- Re-estimate the cost assumptions from real campaign results before using the net-value numbers for decisions.
- Results come from one public snapshot dataset with no time dimension, and the senior group is small (1,142 customers), so group-level numbers are less precise than the overall ones.
