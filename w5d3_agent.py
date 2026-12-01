import json
import os

from src.churn.agent import build_agent, get_planner
from src.churn.copilot import build_copilot, get_writer
from src.churn.evaluate import load_config
from src.churn.evalkit import Metered
from src.churn.llm import cost

cfg = load_config()
LOG = "reports/agent_log.jsonl"
if os.path.exists(LOG):
    os.remove(LOG)
ids = build_copilot(get_writer()).reasons.sort_values("churn_probability", ascending=False).index
cid = ids[0]


# ---- Step 1: three questions, three different paths
for question in [f"How likely is {cid} to churn?", f"Why might {cid} churn? What tickets did the customer write?", "What is the weather in Delhi?"]:
    meter = Metered(get_planner())
    result = build_agent(meter, LOG).run(question)
    print(question, "->", result["stopped"], "after", result["steps"], "step(s)")
    for step in result["trace"]:
        print("   ", step)
    print("    cost:", meter.in_tokens, "input tokens,", meter.out_tokens, "output tokens, $" + format(cost(meter.in_tokens, meter.out_tokens, cfg), ".5f"))


# ---- Step 2: a planner that misbehaves, and the guards that stop it
tally = {}
stopped = {}
messy = get_planner(messy=True)
agent = build_agent(messy)
for _ in range(40):
    result = agent.run(f"How likely is {cid} to churn? What tickets did the customer write?")
    stopped[result["stopped"]] = stopped.get(result["stopped"], 0) + 1
    for step in result["trace"]:
        if "error" in step:
            kind = step["error"].split(":")[0]
            tally[kind] = tally.get(kind, 0) + 1
print("runs ended:", stopped)
for kind, n in sorted(tally.items(), key=lambda kv: -kv[1]):
    print(f"  {n:3d} blocked: {kind}")


# ---- Step 3: the audit log
lines = [json.loads(line) for line in open(LOG, encoding="utf-8")]
print("log lines:", len(lines), "| questions:", [line["question"][:30] for line in lines])

