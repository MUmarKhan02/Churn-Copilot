from src.churn.features import load_telco
from src.churn.tickets import make_tickets

df = load_telco().head(300)


def test_same_seed_gives_same_tickets():
    assert make_tickets(df, seed=1).equals(make_tickets(df, seed=1))


def test_one_text_per_customer_and_some_are_empty():
    t = make_tickets(df, seed=1)
    assert len(t) == len(df) and (t == "").any()


def test_no_decision_words_when_leaky_is_off():
    text = " ".join(make_tickets(df, seed=1, leaky=False))
    assert "cancel my service" not in text and "close my account" not in text
