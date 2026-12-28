"""The contact decision, built from the plan and from how the past campaign's held-out customers really behaved."""
from __future__ import annotations

import numpy as np

from agent import core
from agent.decide import EDGE, Choice, Decision, Input, Test

ENOUGH = 100                       # customers needed in each group before a measured effect is used


def measured_lift(result: dict, planned: int) -> tuple[float, float, float, int] | None:
    """Real extra sales against forecast, among customers planned for one action: low, usual, high and how many were compared.

    The past campaign was random, so those who happened to get the action can be compared with those who got nothing."""
    test, plan = result["test"], result["policies"]["Model's next best action"]
    people, mine = result["customers"], plan == planned
    sales = (test["bought"] * test["avg_order"]).to_numpy(float)
    got, none = mine & (test["action"] == core.ACTIONS[planned]).to_numpy(), mine & (test["action"] == "none").to_numpy()
    if min(got.sum(), none.sum()) < ENOUGH:
        return None
    base, chance = probabilities(people)[:, 0], probabilities(people)[:, planned]
    forecast = float(((chance - base) * people["avg_order"].to_numpy(float))[mine].mean())
    if forecast <= 0:
        return None
    lift = (sales[got].mean() - sales[none].mean()) / forecast
    noise = EDGE * np.hypot(sales[got].std(ddof=1) / np.sqrt(got.sum()), sales[none].std(ddof=1) / np.sqrt(none.sum())) / forecast
    return max(0.0, lift - noise), max(0.0, lift), max(0.0, lift + noise), int(got.sum() + none.sum())


def probabilities(people) -> np.ndarray:
    """The chance of buying under each action, read back from the expected margins."""
    order = np.maximum(people["avg_order"].to_numpy(float), 1e-9)
    rates, costs = (core.MARGIN, core.MARGIN, core.MARGIN - core.DISCOUNT), (0.0, core.SEND_COST, core.SEND_COST)
    return np.column_stack([(people["value_" + a].to_numpy(float) + cost) / (order * rate) for a, rate, cost in zip(core.ACTIONS, rates, costs)])


def build(result: dict, cap: float) -> Decision:
    people, plan = result["customers"], result["policies"]["Model's next best action"]
    order, chance = people["avg_order"].to_numpy(float), probabilities(people)
    gain = [np.zeros(len(people)), (chance[:, 1] - chance[:, 0]) * order, (chance[:, 2] - chance[:, 0]) * order]

    def choice(key, name, action, breaks=""):
        remind, offer = action == 1, action == 2
        extra = float(gain[1][remind].sum()), float(gain[2][offer].sum())
        anyway, sent = float((chance[:, 0] * order)[offer].sum()), int((action > 0).sum())     # discounts to people buying anyway
        return Choice(key, f"{name}: {sent:,} people", lambda d: extra[0] * d.remind * d.margin + extra[1] * d.offer * (d.margin - core.DISCOUNT)
                      - anyway * core.DISCOUNT - sent * (core.SEND_COST + d.leave * d.worth), sent * core.SEND_COST, 14, "Not once sent", breaks)

    size = int(cap * len(people))
    worth = np.column_stack([people["value_" + a] for a in core.ACTIONS])
    strongest = np.where(np.isin(np.arange(len(plan)), np.argsort(-(worth.max(axis=1) - worth[:, 0]))[: size // 2]), plan, 0)
    reminders = core.choose(worth[:, :2], cap)
    names = (("remind", 1, "a reminder"), ("offer", 2, "a discount"))
    inputs = []
    for key, action, label in names:
        found = measured_lift(result, action)
        low, mid, high = found[:3] if found else (0.4, 1.0, 1.4)
        inputs.append(Input(key, f"Extra sales from {label}, against forecast", low, mid, high, "times",
                            f"Random past campaign: {found[3]:,} held-out customers compared" if found else "Too few customers to measure", 3 if found else 1))
    inputs += [Input("leave", "Unsubscribe after a message", 0.002, 0.005, 0.012, "share", ceiling=1.0),
               Input("worth", "Yearly profit lost per unsubscribe", 25, 45, 80, "money"),
               Input("margin", "Profit in each $1 of sales", 0.42, core.MARGIN, 0.48, "share", ceiling=1.0)]
    return Decision(
        "retention", "Who should we contact this week, and with what?", "Customer Marketing Manager", "Before this week's list closes", "for this campaign",
        "Most extra profit without wearing customers out", inputs,
        [Choice("keep", "Contact nobody", lambda d: 0.0), choice("plan", "Best action for each", plan),
         choice("top", "Only the strongest half", strongest), choice("remind", "Reminders only", reminders),
         choice("risk", "Discount those most likely to leave", result["policies"]["Discount for highest churn risk"]),
         choice("all", "Discount for everyone", np.full(len(people), 2), "Over the contact limit" if cap < 1 else "")],
        [Test("offer", "Hold back 10% of the discount list and compare", 300, 14), Test("remind", "Hold back 10% of the reminder list and compare", 150, 14),
         Test("leave", "Read last quarter's unsubscribes", 100, 2), Test("worth", "Value a year of orders after an unsubscribe", 300, 5)],
        [("Discounts work less well than measured", {"offer": -1.8}), ("More people unsubscribe", {"leave": 2}),
         ("Reminders get lost in busy inboxes", {"remind": -1.8}), ("A strong season", {"remind": 1.3, "offer": 1.3})],
        ["Who is contacted", "Reminder or discount"], ["Orders that would not have happened", "Discounts to people buying anyway"], "Extra profit",
        ["Season", "rival offers", "inbox filters"],
        [f"Contact at most {cap:.0%} of customers", "Opted-out customers are never included"],
        ["Repeated discounts teach customers to wait for the next one.", "Customer care should expect more questions for two days."],
        ["Orders in a group left out on purpose", "Unsubscribes per message"])
