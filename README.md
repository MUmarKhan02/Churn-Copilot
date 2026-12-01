# Churn Copilot

![CI](https://github.com/MUmarKhan02/Churn-Copilot/actions/workflows/ci.yml/badge.svg)

Predict which telecom customers are likely to leave, decide who is worth a retention offer using a dollar cost model, and explain every prediction. Built as the Week 3 project of my AI/ML course.

**Production model:** tuned XGBoost, explained with SHAP, audited for fairness, documented in the [model card](MODEL_CARD.md).

<br>

## Progress

- [x] Week 3: cost-based churn model, SHAP reasons, fairness audit, model card, model comparison
- [x] Week 4: support-ticket text features, embeddings, model decision with bootstrap
- [x] Week 5: LLM retention assistant (RAG, grounded answers, guardrails, agent, evaluation)
- [x] Week 6 (compressed into Week 5): FastAPI service, model versions, Docker, CI, drift monitoring
- [ ] Public deployment (checklist only, not done)

<br>

## Results so far

Baseline: logistic regression, test set of 1,409 customers.

| Policy | Contacted | Precision | Recall | Net value |
|---|---|---|---|---|
| Contact nobody | 0 | -- | 0% | $0 |
| Contact everyone | 1,409 | 26.5% | 100% | -$19,224 |
| Default threshold 0.50 | 318 | 65.7% | 55.9% | $20,367 |
| Cost-based threshold 0.41 | 431 | 57.1% | 65.8% | $19,873 |

**Assumptions** ([config.yaml](config.yaml)): $60 offer, 40% save rate, 12 months retained, 50% margin. These are assumptions, not measured facts.

**Finding:** the model turns a -$19k contact-everyone policy into about +$20k. Net value is flat for thresholds 0.29 to 0.44, so the exact threshold matters less than using the model at all. The cost-based threshold only ties the default 0.50. The top 20% riskiest customers contain 49.7% of all churners.

<br>

## Model comparison

Test set, 1,409 customers, same cost model for every model.

| Model | Test PR-AUC | Test ROC-AUC | Brier | Net value |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.633 | 0.842 | 0.138 | $19,873 |
| **XGBoost (tuned, 25-try random search)** | **0.668** | **0.850** | **0.134** | **$20,649** |
| PyTorch MLP (mean of 5 seeds) | 0.628 | 0.840 | 0.139 | $19,629 |
| PyTorch MLP (average of 5 networks) | 0.631 | 0.841 | 0.138 | $20,141 |

**Decision:** tuned XGBoost is the production model (threshold 0.37, flags 455 customers, recall 71.1%). The gain over logistic regression is modest but consistent across every measure, so logistic regression stays as the simple fallback. A small PyTorch MLP (5,057 parameters, dropout, weight decay, early stopping) was no better than logistic regression on this 7,043-row tabular dataset. Net value differences under about $1,000 are within seed noise.

Source files: [model_comparison.csv](reports/model_comparison.csv), [final_model_comparison.csv](reports/final_model_comparison.csv).

![MLP learning curves](reports/mlp_learning_curves.png)

*An unregularized network memorizes the training data (validation loss rises after its best epoch); the small regularized one stays flat.*

<br>

## Explanations (SHAP)

Top drivers of churn risk: month-to-month contract, short tenure, no online security, fibre optic internet, higher monthly charges.

Every customer with churn probability of 0.5 or more is on a month-to-month contract. The top 3 reasons for all 7,043 customers are saved in [reasons.parquet](reports/reasons.parquet) for the Week 5 copilot.

![SHAP summary](reports/shap_summary.png)

<br>

## Customer segments

K-means with k=4, no churn labels used. Full assignments in [segments.csv](reports/segments.csv).

| Segment | Customers | Churn rate | Profile |
|---|---|---|---|
| 3 | 13% | 48.8% | Senior citizens on fibre, almost all month-to-month |
| 1 | 37% | 40.0% | Newer non-senior customers, mostly month-to-month, avg tenure 16 months |
| 0 | 28% | 13.1% | Loyal high-value customers, avg tenure 59 months, mostly 1-2 year contracts |
| 2 | 22% | 7.4% | Low-spend phone-only customers (no internet), about $21/month |

Overall churn rate is 26.5%.

<br>

## Responsible AI

Fairness audit by gender, senior-citizen status and partner status, using out-of-fold predictions for all 7,043 customers.

- **Gender:** no meaningful gap (flag rate 31.2% vs 30.3%).
- **Senior citizens and customers without a partner** are flagged about twice as often. Part of this is real (higher churn rates), and probabilities are calibrated within each group, but false-positive rates are also higher, so more of their offers are wasted.
- **Decision:** one threshold (0.37) for everyone, with a person reviewing every campaign list. Flag rate and recall by group should be monitored monthly in production.

Tables: [gender](reports/fairness_gender.csv), [senior](reports/fairness_senior.csv), [partner](reports/fairness_partner.csv). Full details, limits and out-of-scope uses are in [MODEL_CARD.md](MODEL_CARD.md).

<br>

## Project structure

```
churn-copilot/
├── config.yaml              business assumptions and modelling settings
├── make_requirements.py     pins installed library versions to requirements.txt
├── requirements.txt         pinned dependencies (generated)
├── MODEL_CARD.md            intended use, metrics, fairness findings
├── src/churn/
│   ├── features.py          loading and preprocessing
│   ├── evaluate.py          net_value, best_threshold, lift_table
│   ├── explain.py           SHAP top-3 reasons per customer
│   ├── fairness.py          group metrics and bootstrap gaps
│   ├── model_card.py        fills the model card template
│   └── mlp.py               PyTorch MLP and training loop
├── w3d2_churn.py            classification, cost model, lift
├── w3d3_boosting.py         XGBoost, SHAP, segments, add-on recommender
├── w3d4_fairness.py         fairness audit
├── w3d5_pytorch.py          MLP benchmark and final comparison
├── reports/                 tables and charts
├── models/                  saved models (not committed)
└── data/raw/                Telco dataset (not committed)
```

<br>

## Reproduce

```
uv pip install -r requirements.txt
```

Then run each script from the repo root, in order:

```
python w3d2_churn.py
python w3d3_boosting.py
python w3d4_fairness.py
python w3d5_pytorch.py
```

Each script needs the outputs of the one before it (Day 3 needs the Day 2 setup, Day 4 needs `models/churn_xgb.joblib`, Day 5 needs `reports/model_comparison.csv`). Seeds are fixed, but the last digit can differ across library versions.

Put the IBM Telco Customer Churn CSV at `data/raw/telco_churn.csv`. To regenerate the pinned versions from your own environment, run `python make_requirements.py`.

<br>

## Limitations

- One public snapshot dataset (IBM Telco sample, 7,043 customers) with no time dimension, not a real production system.
- The test set has only 374 churners, so small differences between models can shrink on another split.
- Cost assumptions are placeholders and should be re-estimated from real campaign results before using net-value numbers for decisions.
- The senior group is small (1,142 customers), so group-level numbers are less precise.

## Text features (simulated support tickets)

Tickets are SIMULATED from plan details and the churn label (src/churn/tickets.py),
so the gain below is built in and is not evidence about real customers.

| Model (test set, 1,409 customers) | CV PR-AUC | Test PR-AUC |
|---|---|---|
| XGBoost, numbers only | 0.667 | 0.662 |
| XGBoost, numbers + TF-IDF text | 0.729 | 0.686 |
| XGBoost, numbers + shuffled text (control) | 0.653 | 0.656 |
| XGBoost, numbers + ticket count only | 0.723 | 0.704 |

**Findings:** text helps only through who wrote in and how often; ticket count alone
matches the full TF-IDF model. Net-value differences under about $2,000 are noise
(the shuffled-text control scored $1,750 above numbers-only). Real tickets must be
restricted to those written before the prediction date to avoid leakage.

**Decision:** production model stays the numbers-only tuned XGBoost until real, dated
tickets are available. Ticket text is used by the retention assistant in Week 5.

### Embeddings (Week 4, Day 4)

Word vectors learned from the (simulated) tickets by PPMI + SVD, 16 dimensions,
fitted on training texts only inside the pipeline.

| Model | CV PR-AUC |
|---|---|
| XGBoost, numbers only | 0.667 |
| + ticket count only | 0.723 |
| + TF-IDF text | 0.729 |
| + 16-number embedding | 0.703 |
| + shuffled embedding (control) | 0.660 |

**Finding:** the embedding carries real signal (the shuffled control does not) but is
no better than the plain ticket count. A 101-word home-made vocabulary cannot find
synonyms (e.g. invoice vs bill); that is what pretrained sentence embeddings are for.

**Decision:** production model unchanged. The ticket count is the text-derived feature
to keep. Sentence embeddings are reserved for ticket retrieval in the Week 5 assistant.

<br>

## Week 4 summary
- Vision and language foundations (CNNs, transfer learning, attention, a mini GPT) are in the course repo.
- Support tickets are SIMULATED (src/churn/tickets.py); text features were tested with TF-IDF and
  embeddings against shuffled-text and ticket-count controls.
- Decision (reports/model_decision.md): adding the ticket count improves PR-AUC by +0.041
  (95% interval +0.015 to +0.070, better on 5 of 5 other splits), but the dollar gain is not
  provable (interval -$1,320 to +$3,328). Production stays on the numbers-only model until real,
  dated tickets confirm it.

<br>

## Retention assistant (Week 5)

The LLM layer runs offline by default: without an API key it uses a keyword-rule stub model, so everything is free and repeatable. Prices in the `llm` section of [config.yaml](config.yaml) are examples, not real quotes; check your provider's pricing page.

## Known limitations (Week 5 Day 3 evaluation)

- Evaluated on 24 labelled cases with an offline keyword planner and simulated tickets: 22 of 24
pass (92%, 95% interval 79% to 100%); one case is worth about 4 points, so this is indicative only.
- Two rephrased questions are refused because the stub planner only knows fixed keywords; a real
model must be evaluated with the same cases before any claim.
- Guardrails (allow-list, one-customer rule, number and citation checks, step limit) turned 180 of 300
rule-breaking texts from a deliberately faulty writer into 0 delivered; the 180 is set by the
test's failure schedule.
- Churn probabilities come from a model fitted on 80% of customers, so most are in-sample.
- The audit log holds customer IDs and questions: treat it as personal data.

<br>

## Run the service

```
python w5d4_register.py
uvicorn src.churn.api:app --port 8000
```

Open http://127.0.0.1:8000/docs to try it.

| Endpoint | Purpose |
|---|---|
| GET /health | is the service up, which model version |
| GET /version | model details, threshold, held-out metrics, checksum |
| POST /predict | one customer: probability and flag |
| POST /predict/batch | up to 100 customers |
| GET /monitor | drift of live traffic against the training sample |

## Docker

```
docker build -t churn-api .
docker run -d -p 8000:8000 --name churn-api churn-api
```

## Model versions

Each model is a folder under models/registry with meta.json and a checksum.
A new version is registered but not promoted until chosen on purpose.
Rollback = promote the previous version.

## Service limitations

- Drift results come from simulated shifts; no real labels were available.
- PSI thresholds (0.10 / 0.25) are conventions and can miss a real shift.
- No authentication, rate limiting or encryption is built in.
- The request log holds model inputs: h treat it as sensitive data.
- Only load model files you created: joblib files can run code.