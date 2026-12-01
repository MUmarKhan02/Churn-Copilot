"""Synthetic support tickets for the Telco customers.

IMPORTANT: these tickets are SIMULATED. They are generated from each customer's plan details and from
the churn label, with noise, so that we can practise the text pipeline. Any gain they give the model is
built in by us and is NOT evidence about real churn.
"""
import numpy as np
import pandas as pd

TOPICS = {
    "slow":    ["my internet is very slow", "speeds are far below what i pay for", "the connection keeps dropping"],
    "outage":  ["there was an outage again", "no service since last night", "the network is down in my area"],
    "billing": ["my bill is higher than last month", "i do not understand this charge", "why was i charged an extra fee"],
    "price":   ["the price keeps going up", "this plan is too expensive for me", "i found a cheaper deal elsewhere"],
    "support": ["i waited an hour for support", "nobody called me back", "the agent could not fix my problem"],
    "howto":   ["how do i change my password", "how can i add a line", "where can i see my usage"],
    "cancel":  ["i want to cancel my service", "please close my account", "i am switching to another provider"],
}
OPEN = ["hello", "hi", "good morning", "hi team", "hello support", ""]
FILLER = ["please help", "thanks", "this is urgent", "any update", "i called before", "waiting for a reply", ""]
CLOSE = ["thank you", "regards", "", ""]
LEAKY = ("cancel", "close", "switching", "provider")   # words that only appear once the decision is made


def make_tickets(df, seed=0, leaky=True):
    """Return one text per customer (the customer's tickets joined together; "" if none)."""
    rng = np.random.default_rng(seed)
    out = []
    names = list(TOPICS)
    for _, r in df.iterrows():
        churn = r["churned"] == 1
        lam = 1.6 if churn else 0.8
        if r["Contract"] == "Month-to-month":
            lam += 0.3
        n = rng.poisson(lam)
        w = np.ones(len(names))
        if r["InternetService"] == "Fiber optic":
            w[[0, 1]] += 1.5
        if r["MonthlyCharges"] > 80:
            w[[2, 3]] += 1.5
        if r["TechSupport"] == "No":
            w[4] += 1.0
        w[5] += 1.5                                  # how-to questions are common for everybody
        if churn:
            w[[3, 4]] += 1.2                         # churners complain a little more about price and support
            w[6] += 1.5                           # ...and some of them say they will leave
        if not leaky:
            w[6] = 0.0                               # no "cancel" topic for anyone
        w = w / w.sum()
        parts = []
        for _ in range(n):
            topic = names[rng.choice(len(names), p=w)]
            parts.append(" ".join(p for p in [rng.choice(OPEN), rng.choice(TOPICS[topic]), rng.choice(FILLER), rng.choice(CLOSE)] if p))
        out.append(" . ".join(parts))
    return pd.Series(out, index=df.index, name="ticket_text")
