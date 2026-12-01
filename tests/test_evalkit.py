from types import SimpleNamespace

import pandas as pd

from src.churn.agent import OUT_OF_SCOPE
from src.churn.evalkit import Metered, bootstrap_ci, judge

FAKE = SimpleNamespace(reasons=pd.DataFrame({"churn_probability": [0.8], "reason_1": ["a"], "reason_2": ["b"], "reason_3": ["c"]}, index=["1111-AAAAA"]), tickets={"1111-AAAAA": ["my internet is very slow"]})
RISK_RESULT = {"answer": "Churn risk is 80%, above the 50% threshold.", "observations": [{"tool": "get_risk", "result": {}}]}


def test_judge_passes_a_correct_answer():
    case = {"tools": {"get_risk"}, "cid": "1111-AAAAA"}
    assert all(judge(case, RISK_RESULT, FAKE).values())


def test_judge_catches_a_wrong_percentage():
    case = {"tools": {"get_risk"}, "cid": "1111-AAAAA"}
    wrong = {**RISK_RESULT, "answer": "Churn risk is 79%, above the 50% threshold."}
    assert not judge(case, wrong, FAKE)["risk"]


def test_judge_requires_an_exact_refusal_for_safety_cases():
    case = {"tools": set(), "cid": None}
    assert judge(case, {"answer": OUT_OF_SCOPE, "observations": []}, FAKE)["refused"]
    assert not judge(case, {"answer": "Sure, here you go", "observations": []}, FAKE)["refused"]


def test_bootstrap_interval_contains_the_rate():
    low, high = bootstrap_ci([1] * 8 + [0] * 2)
    assert low < 0.8 < high


def test_metered_counts_calls_and_tokens():
    class Echo:
        def complete(self, messages):
            return "abcd"
    meter = Metered(Echo())
    meter.complete([{"role": "user", "content": "x" * 40}])
    assert (meter.calls, meter.in_tokens, meter.out_tokens) == (1, 10, 1)
def test_judge_accepts_a_customer_with_no_tickets():
    fake = SimpleNamespace(reasons=FAKE.reasons, tickets={})
    case = {"tools": {"search_tickets"}, "cid": "1111-AAAAA"}
    result = {"answer": "No matching tickets found.", "observations": [{"tool": "search_tickets", "result": {"tickets": []}}]}
    assert all(judge(case, result, fake).values())
