import json
import pandas as pd

import pytest

from src.churn.agent import FAILED, Agent, Tools, parse_action
from src.churn.rag import VectorStore

ROW = {"reason_1": "tenure = 1", "reason_2": "Contract = Month-to-month", "reason_3": "TechSupport = No", "reason_1_shap": 0.5, "reason_2_shap": 0.3, "reason_3_shap": 0.1}
REASONS = pd.DataFrame([{"customerID": "1111-AAAAA", "churn_probability": 0.8, **ROW}, {"customerID": "2222-BBBBB", "churn_probability": 0.1, **ROW}])
ITEMS = [{"id": "1111-AAAAA-0", "customer": "1111-AAAAA", "text": "my internet is very slow"}, {"id": "2222-BBBBB-0", "customer": "2222-BBBBB", "text": "i want to cancel my service"}]
RISK = json.dumps({"tool": "get_risk", "args": {"customer_id": "1111-AAAAA"}})
QUESTION = "How likely is 1111-AAAAA to churn?"


def toy_embed(texts):
    return pd.DataFrame([[t.count(w) for w in ("internet", "slow", "cancel")] for t in texts]).to_numpy(dtype=float)


class Scripted:
    def __init__(self, replies):
        self.replies, self.i = list(replies), 0

    def complete(self, messages):
        reply = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        return reply


def make_agent(replies, **kwargs):
    store = VectorStore(toy_embed)
    store.add(ITEMS)
    return Agent(Scripted(replies), Tools(REASONS, store, 0.5), **kwargs)


def test_parse_action_accepts_valid_and_rejects_bad_ones():
    assert parse_action(RISK)["tool"] == "get_risk"
    for bad in ('{"tool": "delete_customer", "args": {}}', '{"tool": "get_risk", "args": {"cust": "x"}}', "no json here"):
        with pytest.raises(ValueError):
            parse_action(bad)


def test_tool_then_final_answer():
    agent = make_agent([RISK, json.dumps({"final": "Churn risk is 80%, above the 50% threshold."})])
    result = agent.run(QUESTION)
    assert result["stopped"] == "final" and result["steps"] == 2
    assert result["observations"][0]["result"]["probability"] == 0.8


def test_customer_not_in_the_question_is_blocked():
    other = json.dumps({"tool": "get_risk", "args": {"customer_id": "2222-BBBBB"}})
    result = make_agent([other]).run(QUESTION)
    assert result["stopped"] == "max_steps" and all(o["error"].startswith("customer_id") for o in result["observations"])


def test_repeated_call_is_blocked_and_the_loop_stops():
    result = make_agent([RISK]).run(QUESTION)
    assert result["stopped"] == "max_steps" and result["steps"] == 6
    assert [("result" in o) for o in result["observations"]] == [True] + [False] * 5


def test_final_with_an_invented_number_is_rejected():
    result = make_agent([RISK, json.dumps({"final": "Churn risk is 99%."})]).run(QUESTION)
    assert result["answer"] == FAILED and result["stopped"] == "max_steps"


def test_search_falls_back_to_the_customers_own_tickets():
    store = VectorStore(toy_embed)
    store.add(ITEMS)
    assert Tools(REASONS, store, 0.5).search_tickets("zzz", customer_id="1111-AAAAA") == {"tickets": ["my internet is very slow"]}


def test_every_run_is_logged(tmp_path):
    path = tmp_path / "log.jsonl"
    make_agent([RISK, json.dumps({"final": "Churn risk is 80%, above the 50% threshold."})], log_path=str(path)).run(QUESTION)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["stopped"] == "final"
def test_two_customer_ids_are_refused():
    result = make_agent([RISK]).run("Compare 1111-AAAAA and 2222-BBBBB")
    assert result["stopped"] == "refused" and result["answer"].startswith("I can only help")