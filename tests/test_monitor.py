"""Tests for the drift tools and the request log."""
import numpy as np
import pandas as pd
import pytest
from conftest import make_customers

from src.churn.monitor import PredictionLog, drift_report, psi_categorical, psi_numeric, status, summarise
from src.churn.schemas import Customer, to_frame


def frame(n, seed):
    return to_frame([Customer(**r) for r in make_customers(n, seed)])


def test_psi_is_zero_for_identical_data():
    s = pd.Series(np.arange(1000.0))
    assert psi_numeric(s, s) == pytest.approx(0, abs=1e-9)


def test_psi_grows_when_the_data_shifts():
    ref = pd.Series(np.random.default_rng(0).normal(0, 1, 2000))
    assert psi_numeric(ref, ref + 1.5) > 0.25


def test_psi_categorical_detects_a_new_mix():
    ref = pd.Series(["a"] * 80 + ["b"] * 20)
    cur = pd.Series(["a"] * 20 + ["b"] * 80)
    assert psi_categorical(ref, cur) > 0.25


def test_psi_categorical_handles_a_brand_new_category():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    cur = pd.Series(["a"] * 40 + ["b"] * 40 + ["c"] * 20)
    assert psi_categorical(ref, cur) > 0.1


def test_status_thresholds():
    assert [status(0.05), status(0.15), status(0.30)] == ["stable", "watch", "drift"]


def test_drift_report_ranks_the_shifted_feature_first():
    ref, cur = frame(1000, 0), frame(1000, 1)
    cur["tenure"] = cur["tenure"] // 5
    assert drift_report(ref, cur).iloc[0]["feature"] == "tenure"


def test_same_distribution_does_not_raise_a_drift_alarm():
    rep = drift_report(frame(2000, 0), frame(2000, 1))
    assert (rep["status"] != "drift").all()


def test_log_round_trip_has_no_customer_id(tmp_path):
    log = PredictionLog(tmp_path / "sub" / "log.jsonl")
    log.write({"tenure": 3}, 0.5, True, "v1")
    df = log.read()
    assert list(df["tenure"]) == [3] and "customer_id" not in df


def test_empty_log_reads_as_an_empty_table(tmp_path):
    assert PredictionLog(tmp_path / "none.jsonl").read().empty


def test_summarise_reports_rates():
    log = pd.DataFrame({"probability": [0.2, 0.6], "flagged": [False, True]})
    assert summarise(log, 0.3) == {"rows": 2, "mean_probability": 0.4, "flagged_rate": 0.5, "reference_flagged_rate": 0.3}
