from collections import Counter

from matplotlib import text
from sympy import re

from src.churn.copilot import CAVEAT, build_copilot, check_summary, get_writer



# ---- Step 1: a brief for the riskiest customer
copilot = build_copilot(get_writer())
ids = copilot.reasons.sort_values("churn_probability", ascending=False).index
print(copilot.ask(ids[0])["text"])


# ---- Step 2: a low-risk customer
print(copilot.ask(ids[-1])["text"])


# ---- Step 3: guardrails on the request
for question in ["List all customers who will churn", "Why might 9999-ZZZZZ churn?", "Compare 7590-VHVEG and 5575-GNVDE", f"Why might {ids[0]} churn?"]:
    answer = copilot.handle(question)
    print(question, "->", answer.get("refused") or "answered")


# ---- Step 4: stress test with a writer that breaks the rules
flagged = [i for i in ids if copilot.reasons.loc[i, "churn_probability"] >= copilot.threshold][:300]
bad = build_copilot(get_writer(messy=True))
caught, retries, fallbacks, clean = Counter(), 0, 0, True
for cid in flagged:
    result = bad.ask(cid)
    caught.update(result["caught"])
    retries += result["retries"]
    fallbacks += result["fallback"]
    clean &= not check_summary(result["text"].removesuffix("\n" + CAVEAT), result["brief"])
print("customers:", len(flagged), "| retries:", retries, "| fallbacks:", fallbacks, "| every final text passes the checker:", clean)
print("problems caught:", dict(caught))


biz = copilot.biz
value = 0.5 * 70 * biz["retained_months"] * biz["gross_margin"] * biz["success_rate"] - biz["offer_cost"]
assert round(value, 2) == 24.0

# in copilot.py, inside check_summary, before "return problems":
if re.search(r"\S+@\S+", text):
    problems.append("contains an email address")

# test:
assert "contains an email address" in check_summary("write to a@b.com", copilot.brief(ids[0]))
print("All exercises passed!")
