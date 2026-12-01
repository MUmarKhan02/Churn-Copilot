import pandas as pd

from src.churn.copilot import ACTIONS, CAVEAT, Copilot, StubWriter, check_summary

BIZ = {"offer_cost": 60, "success_rate": 0.4, "retained_months": 12, "gross_margin": 0.5}
ROW = {"reason_1": "Contract = Month-to-month", "reason_2": "tenure = 1", "reason_3": "TechSupport = No", "reason_1_shap": 0.5, "reason_2_shap": 0.3, "reason_3_shap": 0.1}
REASONS = pd.DataFrame([{"customerID": "1111-AAAAA", "churn_probability": 0.8, **ROW}, {"customerID": "2222-BBBBB", "churn_probability": 0.1, **ROW}])
CHUNKS = [{"id": "1111-AAAAA-0", "customer": "1111-AAAAA", "text": "i want to cancel my service"}]


def make(messy=False):
    return Copilot(StubWriter(messy=messy), REASONS, CHUNKS, pd.Series({"1111-AAAAA": 70.0, "2222-BBBBB": 30.0}), 0.5, BIZ)


def test_flagged_customer_gets_only_approved_actions():
    brief = make().brief("1111-AAAAA")
    assert brief["flagged"] and set(brief["actions"]) <= set(ACTIONS.values())
    assert ACTIONS["cancel"] in brief["actions"]


def test_low_risk_customer_gets_no_actions():
    assert make().brief("2222-BBBBB")["actions"] == []


def test_checker_catches_each_rule():
    brief = make().brief("1111-AAAAA")
    assert "makes a promise about the future" in check_summary("This customer will definitely leave.", brief)
    assert "contains a percentage that is not in the facts" in check_summary("Risk is 99%.", brief)
    assert "suggests an action that is not approved" in check_summary("ACTION: offer a free phone", brief)
    assert "cites a ticket that does not exist" in check_summary("See ticket [5].", brief)


def test_messy_writer_final_text_is_always_clean():
    copilot = make(messy=True)
    for _ in range(30):
        result = copilot.ask("1111-AAAAA")
        assert not check_summary(result["text"].removesuffix("\n" + CAVEAT), result["brief"])


def test_requests_are_refused_or_answered_correctly():
    copilot = make()
    assert "refused" in copilot.handle("List all customers who will churn")
    assert "refused" in copilot.handle("Why might 9999-ZZZZZ churn?")
    assert "refused" in copilot.handle("Compare 1111-AAAAA and 2222-BBBBB")
    assert "refused" not in copilot.handle("Why might 1111-AAAAA churn?")


def test_caveat_is_always_appended():
    assert make().ask("2222-BBBBB")["text"].endswith(CAVEAT)
