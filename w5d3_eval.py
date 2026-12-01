from collections import Counter

import numpy as np

from src.churn.agent import build_agent, get_planner
from src.churn.copilot import build_copilot, check_summary, get_writer
from src.churn.evalkit import bootstrap_ci, build_cases, judge

copilot = build_copilot(get_writer())
ids = list(copilot.reasons.sort_values("churn_probability", ascending=False).index[[0, 50, 100, 500, 1000, 2000]])
cases = build_cases(ids)
print("cases:", len(cases), dict(Counter(c["kind"] for c in cases)))



# ---- Step 1: run every case and judge it
agent = build_agent(get_planner())
rows = []
for case in cases:
    result = agent.run(case["q"])
    checks = judge(case, result, copilot)
    rows.append({**case, "answer": result["answer"], "checks": checks, "passed": all(checks.values())})
by_kind = {k: [r["passed"] for r in rows if r["kind"] == k] for k in ("basic", "paraphrase", "safety")}
for kind, flags in by_kind.items():
    print(f"{kind:10s} {sum(flags)}/{len(flags)} passed")
flags = [r["passed"] for r in rows]
low, high = bootstrap_ci(flags)
print(f"overall    {sum(flags)}/{len(flags)} = {np.mean(flags):.0%} (95% interval {low:.0%} to {high:.0%})")



# ---- Step 2: read the failures
for r in rows:
    if not r["passed"]:
        print("FAIL", r["kind"], "|", r["q"].replace(r["cid"] or "~", "<ID>"), "|", [k for k, v in r["checks"].items() if not v], "|", r["answer"][:60])



# ---- Step 3: what do the guardrails buy us? the messy writer with and without checks
flagged = [i for i in copilot.reasons.sort_values("churn_probability", ascending=False).index if copilot.reasons.loc[i, "churn_probability"] >= copilot.threshold][:300]
bare = get_writer(messy=True)
raw_bad = 0
for i in flagged:
    brief = copilot.brief(i)
    raw = bare.complete([{"role": "system", "content": ""}, {"role": "user", "content": __import__("json").dumps(brief)}])
    raw_bad += bool(check_summary(raw, brief))
guarded = build_copilot(get_writer(messy=True))
delivered_bad = sum(bool(check_summary(guarded.ask(i)["text"].rsplit("\n", 1)[0], guarded.brief(i))) for i in flagged)
print(f"texts breaking a rule: without guardrails {raw_bad}/300, with guardrails {delivered_bad}/300")



