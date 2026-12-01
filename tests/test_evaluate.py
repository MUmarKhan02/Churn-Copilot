import numpy as np

from src.churn.evaluate import best_threshold, load_config, net_value, value_per_save

BIZ = load_config()["business"]


def test_value_per_save():
    assert value_per_save(100.0, BIZ) == 100.0 * BIZ["retained_months"] * BIZ["gross_margin"]


def test_contacting_nobody_is_worth_zero():
    y = np.array([1, 0, 1])
    assert net_value(y, np.zeros(3, dtype=bool), np.array([50.0, 60.0, 70.0]), BIZ) == 0


def test_contacting_a_non_churner_costs_one_offer():
    y = np.array([0])
    assert net_value(y, np.array([True]), np.array([80.0]), BIZ) == -BIZ["offer_cost"]


def test_best_threshold_is_inside_the_grid():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.clip(0.3 * y + rng.random(200) * 0.7, 0, 1)
    thr, value = best_threshold(y, proba, np.full(200, 70.0), BIZ)
    assert 0.05 <= thr <= 0.94 and value >= 0
