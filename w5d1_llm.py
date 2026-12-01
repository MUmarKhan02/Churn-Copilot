import numpy as np
import pandas as pd
import pytest

from src.churn.evaluate import load_config
from src.churn.llm import StubLLM, build_messages, classify, cost, count_tokens, extract_json, get_llm, validate
from src.churn.rag import chunk_tickets, topic_of, window_chunks

cfg = load_config()
tickets = pd.read_csv("data/tickets.csv").fillna("")
chunks = chunk_tickets(tickets)
print("chunks:", len(chunks), "| customers:", len(tickets))



# ---- Step 1: tokens and cost
example = chunks[0]["text"]
zero_shot = build_messages(example)
few_shot = build_messages(example, examples=[("my bill is higher than last month", {"topic": "billing", "sentiment": "negative", "wants_to_leave": False}), ("i want to cancel my service", {"topic": "cancel", "sentiment": "negative", "wants_to_leave": True}), ("how can i add a line", {"topic": "howto", "sentiment": "neutral", "wants_to_leave": False})])
out_tokens = count_tokens('{"topic": "slow", "sentiment": "negative", "wants_to_leave": false}')
for name, msgs in (("zero-shot", zero_shot), ("3-shot", few_shot)):
    in_tokens = sum(count_tokens(m["content"]) for m in msgs)
    per_call = cost(in_tokens, out_tokens, cfg)
    print(f"{name}: {in_tokens} input tokens | one call ${per_call:.5f} | all {len(chunks):,} tickets ${per_call * len(chunks):,.2f}")


# ---- Step 2: reading messy model output
fenced = 'Sure! Here is the JSON:\n```json\n{"topic": "slow", "sentiment": "negative", "wants_to_leave": false}\n```'
print("extracted:", extract_json(fenced))
try:
    validate({"topic": "internet", "sentiment": "negative", "wants_to_leave": False})
except ValueError as error:
    print("validation caught:", error)


# ---- Step 3: classify 300 tickets with a deliberately messy model
llm = get_llm(messy=True)
sample = chunks[:300]
attempts, correct = [], []
for chunk in sample:
    answer, used = classify(llm, chunk["text"])
    attempts.append(used)
    correct.append(answer["topic"] == topic_of(chunk["text"]))
print("needed a retry:", int(np.sum(np.array(attempts) > 0)), "of", len(sample), "| accuracy:", round(float(np.mean(correct)), 3), "| model calls:", getattr(llm, "calls", "see API dashboard"))






million = cost(64, 17, cfg) * 1_000_000
assert round(million) == 447

n_windows = len(window_chunks([str(i) for i in range(100)], size=20, overlap=5))
assert n_windows == 7

# in tests/test_llm.py
def test_extract_json_needs_braces():
    with pytest.raises(ValueError):
        extract_json("no json here")

# Exercise 4 in code, inside VectorStore.search before returning:
# if scores.size and scores.max() == 0: warn the caller "query has no known words"
