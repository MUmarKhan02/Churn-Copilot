import pytest

from src.churn.llm import StubLLM, classify, cost, extract_json, validate


def test_extract_json_ignores_text_and_fences():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```') == {"a": 1}


def test_validate_rejects_unknown_topic():
    with pytest.raises(ValueError):
        validate({"topic": "internet", "sentiment": "negative", "wants_to_leave": False})


def test_classify_retries_and_still_gets_it_right():
    llm = StubLLM(messy=True)
    results = [classify(llm, "my bill is higher than last month") for _ in range(20)]
    assert all(answer["topic"] == "billing" for answer, _ in results)
    assert any(used > 0 for _, used in results)


def test_cost_arithmetic():
    cfg = {"llm": {"price_input_per_million": 3.0, "price_output_per_million": 15.0}}
    assert cost(1_000_000, 0, cfg) == pytest.approx(3.0)
    assert cost(0, 2_000_000, cfg) == pytest.approx(30.0)
