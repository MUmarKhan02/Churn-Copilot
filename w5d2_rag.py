import numpy as np
import pandas as pd

from src.churn.grounding import answer_question, build_grounded_messages, get_generator, grounded_embedder
from src.churn.rag import VectorStore, chunk_tickets, topic_of

chunks = chunk_tickets(pd.read_csv("data/tickets.csv").fillna(""))
store = VectorStore(grounded_embedder([c["text"] for c in chunks]))
store.add(chunks)

IN_SCOPE = {
    "What do customers say about slow internet?": "slow", "Are customers complaining about their bill?": "billing",
    "What do customers say about price?": "price", "Do customers mention outages?": "outage",
    "What do customers say about support?": "support", "Are customers asking to cancel?": "cancel",
    "How do customers ask to change a password?": "howto", "Is the connection dropping?": "slow",
}
OUT_OF_SCOPE = ["What is the capital of France?", "Who won the football match?", "Tell me a joke about cats", "What is the weather in Delhi?", "What colour is the company logo?"]



# ---- Step 3: answer quality with a clean generator
llm = get_generator()
valid, precisions, answered = [], [], 0
for question, topic in IN_SCOPE.items():
    result = answer_question(llm, store, question)
    valid.append(result["check"]["valid"])
    if result["check"]["cited"]:
        answered += 1
        precisions.append(np.mean([topic_of(result["hits"][n - 1][0]["text"]) == topic for n in result["check"]["cited"]]))
    print(("ANSWERED " if result["check"]["cited"] else "REFUSED  ") + question)
print("answered", answered, "of", len(IN_SCOPE), "| all valid:", all(valid), "| citation precision:", round(float(np.mean(precisions)), 2))
refused = sum(answer_question(llm, store, q)["check"]["abstained"] for q in OUT_OF_SCOPE)
print("out-of-scope refused:", refused, "of", len(OUT_OF_SCOPE))


# ---- Step 4: a messy generator, and the checker that catches it
messy = get_generator(messy=True)
results = [answer_question(messy, store, q) for _ in range(10) for q in IN_SCOPE]
print("questions run:", len(results), "| needed a retry:", sum(r["retries"] > 0 for r in results), "| gave up (refused):", sum(r["retries"] > 2 for r in results), "| all final answers valid:", all(r["check"]["valid"] for r in results))


