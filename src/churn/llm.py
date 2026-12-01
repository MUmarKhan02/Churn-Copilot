"""A tiny LLM layer: prompts, a stub model, JSON checking, and cost."""
import json
import os
import re

from src.churn.tickets import TOPICS


SYSTEM = "You are a support-ticket analyst for a telecom company. Reply with JSON only."
SCHEMA = '{"topic": "slow|outage|billing|price|support|howto|cancel", "sentiment": "negative|neutral|positive", "wants_to_leave": true or false}'
SENTIMENTS = {"negative", "neutral", "positive"}
KEYWORDS = {
    "cancel": ["cancel", "close my account", "switching"],
    "outage": ["outage", "no service", "down"],
    "slow": ["slow", "speeds", "dropping"],
    "billing": ["bill", "charge", "fee"],
    "price": ["price", "expensive", "cheaper"],
    "support": ["waited", "called me back", "agent"],
}


def build_messages(ticket, examples=()):
    messages = [{"role": "system", "content": SYSTEM + " Schema: " + SCHEMA}]
    for text, answer in examples:
        messages.append({"role": "user", "content": text})
        messages.append({"role": "assistant", "content": json.dumps(answer)})
    messages.append({"role": "user", "content": ticket})
    return messages


class StubLLM:
    def __init__(self, messy=False):
        self.messy = messy
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        text = messages[-1]["content"].lower()
        topic = next((t for t, words in KEYWORDS.items() if any(w in text for w in words)), "howto")
        answer = {"topic": topic, "sentiment": "neutral" if topic == "howto" else "negative", "wants_to_leave": topic == "cancel"}
        if self.messy and self.calls % 7 == 0:
            answer["topic"] = "internet"
        reply = json.dumps(answer)
        if self.messy and self.calls % 5 == 0:
            reply = "Sure! Here is the JSON:\n```json\n" + reply + "\n```"
        return reply


class AnthropicLLM:
    def __init__(self, model=None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("LLM_MODEL", "claude-sonnet-5-5")
        self.last_usage = None

    def complete(self, messages):
        response = self.client.messages.create(model=self.model, max_tokens=300, system=messages[0]["content"], messages=messages[1:])
        self.last_usage = (response.usage.input_tokens, response.usage.output_tokens)
        return response.content[0].text


def get_llm(messy=False):
    if os.environ.get("ANTHROPIC_API_KEY"):
        return AnthropicLLM()
    return StubLLM(messy=messy)


def extract_json(text):
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("no JSON object found")
    return json.loads(match.group(0))


def validate(data):
    if data.get("topic") not in TOPICS:
        raise ValueError(f"bad topic: {data.get('topic')!r}")
    if data.get("sentiment") not in SENTIMENTS:
        raise ValueError(f"bad sentiment: {data.get('sentiment')!r}")
    if not isinstance(data.get("wants_to_leave"), bool):
        raise ValueError("wants_to_leave must be true or false")
    return data


def classify(llm, ticket, examples=(), retries=2):
    messages = build_messages(ticket, examples)
    last_error = None
    for attempt in range(retries + 1):
        reply = llm.complete(messages)
        try:
            return validate(extract_json(reply)), attempt
        except ValueError as error:
            last_error = error
    raise ValueError(f"gave up after {retries + 1} tries: {last_error}")


def count_tokens(text):
    return max(1, round(len(text) / 4))


def cost(in_tokens, out_tokens, cfg):
    p = cfg["llm"]
    return (in_tokens * p["price_input_per_million"] + out_tokens * p["price_output_per_million"]) / 1_000_000
