import numpy as np

from src.churn.grounding import ABSTAIN, StubGenerator, answer_question, check_answer
from src.churn.rag import VectorStore

ITEMS = [{"id": 0, "customer": "a", "text": "my internet is very slow"}, {"id": 1, "customer": "b", "text": "i want to cancel my service"}]


def toy_embed(texts):
    return np.array([[t.count(w) for w in ("internet", "slow", "cancel")] for t in texts], dtype=float)


def make_store():
    store = VectorStore(toy_embed)
    store.add(ITEMS)
    return store


def test_check_answer_accepts_good_form_and_rejects_bad_citations():
    assert check_answer("Slow [1].", 2)["valid"]
    assert not check_answer("Slow [9].", 2)["valid"]
    assert not check_answer("Slow.", 2)["valid"]
    assert check_answer(ABSTAIN, 0)["valid"]


def test_answer_cites_the_supporting_ticket():
    result = answer_question(StubGenerator(), make_store(), "What about slow internet?")
    assert result["check"]["cited"] == [1]


def test_refuses_without_calling_the_model_when_nothing_is_close():
    llm = StubGenerator()
    result = answer_question(llm, make_store(), "capital of France")
    assert result["answer"] == ABSTAIN and llm.calls == 0


def test_messy_generator_never_leaks_a_bad_answer():
    llm = StubGenerator(messy=True)
    store = make_store()
    assert all(answer_question(llm, store, "What about slow internet?")["check"]["valid"] for _ in range(20))


