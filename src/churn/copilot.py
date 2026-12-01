"""Churn Copilot v1: one brief per customer from the model's number, its reasons and the tickets, with guardrails."""
import json
import re

import joblib
import pandas as pd

from src.churn.evaluate import load_config, value_per_save
from src.churn.llm import KEYWORDS, AnthropicLLM
from src.churn.rag import chunk_tickets


ACTIONS = {
    "Contract = Month-to-month": "offer a discounted 12-month contract",
    "TechSupport = No": "offer a free tech-support trial",
    "slow": "book a technical follow-up call",
    "outage": "send an outage apology and a status update",
    "billing": "review the bill with the customer",
    "price": "review whether a cheaper plan fits",
    "support": "arrange a senior-agent callback",
    "cancel": "start a retention call within 24 hours",
}
WRITER_SYSTEM = "Write a short customer brief from the JSON facts. Use only these facts and the numbers in them. Cite tickets as [n]. Put each suggested action on its own line starting with ACTION: and use only actions from the facts. Do not promise outcomes."
CAVEAT = "Note: probabilities are model estimates; reasons show what the model used, not proven causes; tickets in this project are simulated."
ID = re.compile(r"\b\d{4}-[A-Z]{5}\b")
BULK = re.compile(r"\b(all|every|each|everyone|list)\b.*\bcustomers?\b", re.I)


def topic_guess(text):
    lowered = text.lower()
    return next((topic for topic, words in KEYWORDS.items() if any(w in lowered for w in words)), "howto")


def template_summary(f):
    pct, thr = round(f["probability"] * 100), round(f["threshold"] * 100)
    side = "above" if f["flagged"] else "below"
    lines = [f"Churn risk is {pct}%, {side} the {thr}% contact threshold.", "Main reasons: " + "; ".join(r for r, _ in f["reasons"]) + "."]
    lines += [f"Ticket [{n}] is about {topic_guess(t)}." for n, t in enumerate(f["tickets"][:3], start=1)]
    lines += ["ACTION: " + a for a in f["actions"]]
    return "\n".join(lines)


class StubWriter:
    def __init__(self, messy=False):
        self.messy, self.calls = messy, 0

    def complete(self, messages):
        self.calls += 1
        text = template_summary(json.loads(messages[-1]["content"]))
        if self.messy and self.calls % 3 == 0:
            text += "\nThis customer will definitely leave."
        if self.messy and self.calls % 4 == 0:
            text += "\nACTION: offer a free phone"
        if self.messy and self.calls % 5 == 0:
            text += "\nRisk could reach 99%."
        return text


def get_writer(messy=False):
    return AnthropicLLM() if __import__("os").environ.get("ANTHROPIC_API_KEY") else StubWriter(messy=messy)


def check_summary(text, brief):
    problems = []
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    if any(not 1 <= n <= len(brief["tickets"]) for n in cited):
        problems.append("cites a ticket that does not exist")
    if re.search(r"guarantee|definitely|certainly|will (?:churn|leave|cancel)", text, flags=re.I):
        problems.append("makes a promise about the future")
    allowed = {round(brief["probability"] * 100), round(brief["threshold"] * 100)}
    if any(int(n) not in allowed for n in re.findall(r"(\d+)%", text)):
        problems.append("contains a percentage that is not in the facts")
    for line in text.splitlines():
        if line.startswith("ACTION:") and line[7:].strip() not in ACTIONS.values():
            problems.append("suggests an action that is not approved")
    return problems


class Copilot:
    def __init__(self, llm, reasons, chunks, monthly, threshold, biz):
        self.llm, self.threshold, self.biz, self.monthly = llm, threshold, biz, monthly
        self.reasons = reasons.set_index("customerID")
        self.tickets = {}
        for chunk in chunks:
            self.tickets.setdefault(chunk["customer"], []).append(chunk["text"])

    def brief(self, customer_id):
        row = self.reasons.loc[customer_id]
        p = float(row["churn_probability"])
        reasons = [(row[f"reason_{k}"], float(row[f"reason_{k}_shap"])) for k in (1, 2, 3)]
        tickets = self.tickets.get(customer_id, [])
        topics = sorted({topic_guess(t) for t in tickets} - {"howto"})
        flagged = p >= self.threshold
        actions = [ACTIONS[r] for r, _ in reasons if r in ACTIONS] + [ACTIONS[t] for t in topics] if flagged else []
        value = p * float(value_per_save(self.monthly[customer_id], self.biz)) * self.biz["success_rate"] - self.biz["offer_cost"]
        return {"id": customer_id, "probability": p, "threshold": self.threshold, "flagged": flagged, "reasons": reasons, "tickets": tickets, "actions": list(dict.fromkeys(actions)), "value": value}

    def summarise(self, brief, retries=2):
        messages = [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": json.dumps(brief)}]
        caught = []
        for attempt in range(retries + 1):
            text = self.llm.complete(messages)
            problems = check_summary(text, brief)
            caught += problems
            if not problems:
                return {"text": text, "retries": attempt, "caught": caught, "fallback": False}
        return {"text": template_summary(brief), "retries": retries + 1, "caught": caught, "fallback": True}

    def ask(self, customer_id):
        brief = self.brief(customer_id)
        result = self.summarise(brief)
        result["text"] += "\n" + CAVEAT
        return {**result, "brief": brief}

    def handle(self, question):
        if BULK.search(question):
            return {"refused": "I only answer about one customer at a time."}
        found = ID.findall(question)
        if len(found) != 1:
            return {"refused": "Please mention exactly one customer ID, like 7590-VHVEG."}
        if found[0] not in self.reasons.index:
            return {"refused": f"No customer {found[0]} in the data."}
        return self.ask(found[0])


def build_copilot(llm):
    cfg = load_config()
    chunks = chunk_tickets(pd.read_csv("data/tickets.csv").fillna(""))
    monthly = pd.read_csv("data/raw/telco_churn.csv").set_index("customerID")["MonthlyCharges"]
    threshold = joblib.load("models/churn_xgb.joblib")["threshold"]
    return Copilot(llm, pd.read_parquet("reports/reasons.parquet"), chunks, monthly, threshold, cfg["business"])
