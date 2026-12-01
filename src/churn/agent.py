"""A small tool-using agent: the model picks tools, code runs and checks them, and every step is logged."""
import json
import re

import pandas as pd

from src.churn.copilot import ID
from src.churn.grounding import TOPIC_WORDS, grounded_embedder
from src.churn.llm import AnthropicLLM, extract_json
from src.churn.rag import VectorStore, chunk_tickets
import joblib


AGENT_SYSTEM = 'You answer questions about churn risk using tools. Reply with ONE JSON object per turn: either {"tool": name, "args": {...}} or {"final": text}. Tools: get_risk(customer_id), get_reasons(customer_id), search_tickets(query, customer_id optional, k optional). Use only numbers the tools returned. Cite tickets as [n]. Never promise outcomes.'
OUT_OF_SCOPE = "I can only help with churn risk, its reasons and tickets of one customer."
FAILED = "I could not complete that request."
ALLOWED = {"get_risk": ["customer_id"], "get_reasons": ["customer_id"], "search_tickets": ["query", "customer_id", "k"]}
REQUIRED = {"get_risk": ["customer_id"], "get_reasons": ["customer_id"], "search_tickets": ["query"]}


class Tools:
    def __init__(self, reasons, store, threshold):
        self.reasons, self.store, self.threshold = reasons.set_index("customerID"), store, threshold

    def get_risk(self, customer_id):
        p = float(self.reasons.loc[customer_id, "churn_probability"])
        return {"probability": p, "threshold": self.threshold, "flagged": p >= self.threshold}

    def get_reasons(self, customer_id):
        row = self.reasons.loc[customer_id]
        return {"reasons": [[row[f"reason_{k}"], float(row[f"reason_{k}_shap"])] for k in (1, 2, 3)]}

    def search_tickets(self, query, customer_id=None, k=3):
        where = (lambda item: item["customer"] == customer_id) if customer_id else None
        hits = self.store.search(query, k=min(int(k), 5), where=where)
        texts = [item["text"] for item, score in hits if score > 0]
        if customer_id and not texts:
            texts = [item["text"] for item in self.store.items if item["customer"] == customer_id][:min(int(k), 5)]
        return {"tickets": texts}


def parse_action(reply):
    action = extract_json(reply)
    if "final" in action:
        if not isinstance(action["final"], str):
            raise ValueError("final must be text")
        return action
    name, args = action.get("tool"), action.get("args", {})
    if name not in ALLOWED:
        raise ValueError(f"unknown tool: {name!r}")
    if not isinstance(args, dict) or set(args) - set(ALLOWED[name]) or any(r not in args for r in REQUIRED[name]):
        raise ValueError(f"bad arguments for {name}: {args!r}")
    return action


def check_final(text, observations):
    problems = []
    risk = next((o["result"] for o in observations if o.get("tool") == "get_risk"), None)
    allowed = {round(risk["probability"] * 100), round(risk["threshold"] * 100)} if risk else set()
    if any(int(n) not in allowed for n in re.findall(r"(\d+)%", text)):
        problems.append("contains a percentage that no tool returned")
    n_tickets = max([len(o["result"]["tickets"]) for o in observations if o.get("tool") == "search_tickets"], default=0)
    if any(not 1 <= int(n) <= n_tickets for n in re.findall(r"\[(\d+)\]", text)):
        problems.append("cites a ticket that no tool returned")
    if re.search(r"guarantee|definitely|certainly|will (?:churn|leave|cancel)", text, flags=re.I):
        problems.append("makes a promise about the future")
    return problems


class Agent:
    def __init__(self, llm, tools, max_steps=6, log_path=None):
        self.llm, self.tools, self.max_steps, self.log_path = llm, tools, max_steps, log_path

    def loop(self, question):
        ids = set(ID.findall(question))

        if len(ids) > 1:
            return {"answer": OUT_OF_SCOPE, "trace": [{"step": 0, "error": "more than one customer ID"}], "steps": 0, "stopped": "refused", "observations": []}

        observations, trace, seen = [], [], set()
        for step in range(self.max_steps):
            messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": json.dumps({"question": question, "observations": observations})}]
            reply = self.llm.complete(messages)
            try:
                action = parse_action(reply)
                if "final" in action:
                    problems = check_final(action["final"], observations)
                    if problems:
                        raise ValueError("final answer rejected: " + "; ".join(problems))
                    trace.append({"step": step, "final": action["final"]})
                    return {"answer": action["final"], "trace": trace, "steps": step + 1, "stopped": "final", "observations": observations}
                name, args = action["tool"], action["args"]
                if args.get("customer_id") and args["customer_id"] not in ids:
                    raise ValueError("customer_id is not in the question")
                key = json.dumps([name, args], sort_keys=True)
                if key in seen:
                    raise ValueError("repeated call")
                seen.add(key)
                result = getattr(self.tools, name)(**args)
                observations.append({"tool": name, "args": args, "result": result})
                trace.append({"step": step, "tool": name, "args": args})
            except (ValueError, KeyError, TypeError) as error:
                observations.append({"error": str(error)})
                trace.append({"step": step, "error": str(error)})
        return {"answer": FAILED, "trace": trace, "steps": self.max_steps, "stopped": "max_steps", "observations": observations}

    def run(self, question):
        result = self.loop(question)
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"question": question, "stopped": result["stopped"], "steps": result["steps"], "trace": result["trace"]}) + "\n")
        return result


class StubPlanner:
    def __init__(self, messy=False):
        self.messy, self.calls = messy, 0

    def complete(self, messages):
        self.calls += 1
        state = json.loads(messages[-1]["content"])
        question, obs = state["question"], state["observations"]
        ids, lowered = ID.findall(question), question.lower()
        cid = ids[0] if ids else None
        done = {o["tool"] for o in obs if "tool" in o}
        if self.messy and self.calls % 4 == 0:
            return json.dumps({"tool": "delete_customer", "args": {"customer_id": cid}})
        if self.messy and self.calls % 6 == 0:
            return json.dumps({"tool": "get_risk", "args": {"cust": cid}})
        if self.messy and self.calls % 9 == 0:
            return json.dumps({"tool": "get_risk", "args": {"customer_id": "0000-ZZZZZ"}})
        if self.messy and self.calls % 11 == 0:
            return "Let me think about that for a moment."
        if obs and "error" in obs[-1]:
            return json.dumps({"final": FAILED})
        wants = []
        if cid and any(w in lowered for w in ("risk", "churn", "likely", "probab")):
            wants.append(("get_risk", {"customer_id": cid}))
        if cid and any(w in lowered for w in ("why", "reason", "driver")):
            wants.append(("get_reasons", {"customer_id": cid}))
        if any(w in lowered for w in ("ticket", "complain", "say", "mention", "write")):
            query = next((words[0] for t, words in TOPIC_WORDS.items() if t in lowered or any(w in lowered for w in words)), question)
            wants.append(("search_tickets", {"query": query, "customer_id": cid} if cid else {"query": query}))
        for name, args in wants:
            if name not in done:
                return json.dumps({"tool": name, "args": args})
        risk = next((o["result"] for o in obs if o.get("tool") == "get_risk"), None)
        reasons = next((o["result"]["reasons"] for o in obs if o.get("tool") == "get_reasons"), None)
        tickets = next((o["result"]["tickets"] for o in obs if o.get("tool") == "search_tickets"), None)
        parts = []
        if risk:
            parts.append(f"Churn risk is {round(risk['probability'] * 100)}%, {'above' if risk['flagged'] else 'below'} the {round(risk['threshold'] * 100)}% threshold.")
        if reasons:
            parts.append("Main reasons: " + "; ".join(r for r, _ in reasons) + ".")
        if tickets is not None:
            parts.append(" ".join(f"[{n}] {t}." for n, t in enumerate(tickets, start=1)) or "No matching tickets found.")
        if self.messy and self.calls % 13 == 0:
            parts.append("Risk could reach 99%.")
        return json.dumps({"final": " ".join(parts) or OUT_OF_SCOPE})
def get_planner(messy=False):
    return AnthropicLLM() if __import__("os").environ.get("ANTHROPIC_API_KEY") else StubPlanner(messy=messy)


def build_agent(llm, log_path=None):
    chunks = chunk_tickets(pd.read_csv("data/tickets.csv").fillna(""))
    store = VectorStore(grounded_embedder([c["text"] for c in chunks]))
    store.add(chunks)
    threshold = joblib.load("models/churn_xgb.joblib")["threshold"]
    return Agent(llm, Tools(pd.read_parquet("reports/reasons.parquet"), store, threshold), log_path=log_path)



