# Model decision (Week 4, Day 5)

Candidate B (numbers + ticket count) vs production A (numbers only), test set of 1,409 customers.

- PR-AUC gain: +0.037 (95% bootstrap interval +0.011 to +0.067)
- Net value gain: +$2,896 (95% interval +$584 to +$5,166); the interval includes zero: False
- B better than A on 5 of 5 other random splits

Statistical evidence favours B: True.

Caveat: the tickets are SIMULATED and undated. Production stays on A until B is
re-validated on real tickets written before the prediction date.
