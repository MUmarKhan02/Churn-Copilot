"""Grounded answers: reply only from retrieved tickets, cite them, and check the citations."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from src.churn.llm import KEYWORDS, AnthropicLLM


GROUND_SYSTEM = "Answer ONLY from the numbered tickets. Cite every claim like [1]. If the tickets do not contain the answer, reply exactly: I don't know from these tickets."
ABSTAIN = "I don't know from these tickets."
TOPIC_WORDS = {**KEYWORDS, "howto": ["password", "add a line", "usage"]}
STOP = sorted(ENGLISH_STOP_WORDS - {"bill", "down"})


def grounded_embedder(texts):
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=STOP).fit(texts)
    return lambda batch: tfidf.transform(batch).toarray()


def format_sources(hits):
    return "\n".join(f"[{n}] {item['text']}" for n, (item, _) in enumerate(hits, start=1))


def build_grounded_messages(question, hits):
    return [{"role": "system", "content": GROUND_SYSTEM}, {"role": "user", "content": f"Tickets:\n{format_sources(hits)}\n\nQuestion: {question}"}]


class StubGenerator:
    def __init__(self, messy=False):
        self.messy = messy
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        content = messages[-1]["content"]
        question = content.split("Question:")[-1].lower()
        tickets = re.findall(r"\[(\d+)\] (.*)", content.split("Question:")[0])
        topic = next((t for t, words in TOPIC_WORDS.items() if t in question or any(w in question for w in words)), None)
        cites = [n for n, text in tickets if topic and any(w in text.lower() for w in TOPIC_WORDS[topic])]
        if not cites:
            return ABSTAIN
        answer = f"Customers report {topic} problems, for example " + ", ".join(f"[{n}]" for n in cites[:3]) + "."
        if self.messy and self.calls % 4 == 0:
            answer += " Also see [9]."
        if self.messy and self.calls % 6 == 0:
            answer = f"Customers report {topic} problems."
        return answer


def get_generator(messy=False):
    return AnthropicLLM() if __import__("os").environ.get("ANTHROPIC_API_KEY") else StubGenerator(messy=messy)



def check_answer(answer, n_sources):
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
    abstained = answer.strip() == ABSTAIN
    valid = abstained or (bool(cited) and all(1 <= n <= n_sources for n in cited))
    return {"cited": cited, "abstained": abstained, "valid": valid}


def answer_question(llm, store, question, k=5, min_score=0.1, retries=2):
    hits = [(item, score) for item, score in store.search(question, k) if score >= min_score]
    if not hits:
        return {"answer": ABSTAIN, "hits": [], "check": check_answer(ABSTAIN, 0), "retries": 0}
    messages = build_grounded_messages(question, hits)
    for attempt in range(retries + 1):
        answer = llm.complete(messages)
        check = check_answer(answer, len(hits))
        if check["valid"]:
            return {"answer": answer, "hits": hits, "check": check, "retries": attempt}
    return {"answer": ABSTAIN, "hits": hits, "check": check_answer(ABSTAIN, len(hits)), "retries": retries + 1}



