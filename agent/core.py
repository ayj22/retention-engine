"""Next best action: who to send a reminder, a discount or nothing, learned from a randomised past campaign."""
from __future__ import annotations

import numpy as np
import pandas as pd

from agent.common import DataError, require

NAME = "Retention Engine"
ACTIONS = ("none", "reminder", "discount")
COLUMNS = ("customer_id", "weeks_since_order", "orders_12m", "avg_order", "email_engagement", "action", "bought")
MARGIN, DISCOUNT, SEND_COST = 0.45, 0.15, 0.5
BANDS = (4, 12, 24, 36)


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def true_probability(f: pd.DataFrame, action: str) -> np.ndarray:
    """Truth behind the generated data. The model never sees it."""
    logit = -1.2 - 0.04 * f["weeks_since_order"] + 0.25 * f["orders_12m"] + 0.8 * f["email_engagement"]
    if action == "reminder":
        logit = logit + 0.9 * f["email_engagement"] - 0.3
    elif action == "discount":
        lapsing = f["weeks_since_order"].between(12, 36)
        logit = logit + np.where(lapsing, 1.2, 0.1)
    return _sigmoid(logit.to_numpy(dtype=float))


def generate(seed: int = 7, n: int = 30_000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "weeks_since_order": rng.integers(0, 53, n),
        "orders_12m": 1 + rng.poisson(1.2, n),
        "avg_order": rng.uniform(40, 200, n).round(2),
        "email_engagement": rng.beta(2, 3, n).round(3),
        "action": rng.choice(ACTIONS, n),
    })
    p = np.select([f["action"] == a for a in ACTIONS], [true_probability(f, a) for a in ACTIONS])
    f["bought"] = (rng.random(n) < p).astype(int)
    return f


def _design(f: pd.DataFrame) -> np.ndarray:
    band = np.digitize(f["weeks_since_order"], BANDS)
    cols = [np.ones(len(f))] + [(band == b).astype(float) for b in range(1, len(BANDS) + 1)]
    cols += [np.log(f["orders_12m"].to_numpy(dtype=float) + 1), f["email_engagement"].to_numpy(dtype=float)]
    return np.column_stack(cols)


def _logistic(X: np.ndarray, y: np.ndarray, ridge: float = 1.0) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = _sigmoid(X @ w)
        hessian = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(w))
        step = np.linalg.solve(hessian, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return w


def values(prob: np.ndarray, avg_order: np.ndarray) -> np.ndarray:
    """Expected margin per customer for each action; `prob` has one column per action."""
    rate = np.array([MARGIN, MARGIN, MARGIN - DISCOUNT])
    cost = np.array([0.0, SEND_COST, SEND_COST])
    return prob * avg_order[:, None] * rate - cost


def choose(value: np.ndarray, cap: float) -> np.ndarray:
    """Best action per customer, contacting at most `cap` of them, those with most to gain first."""
    best = value.argmax(axis=1)
    gain = value.max(axis=1) - value[:, 0]
    order = np.argsort(-gain)
    keep = order[: int(cap * len(value))]
    action = np.zeros(len(value), dtype=int)
    action[keep] = best[keep]
    return action


def run(frame: pd.DataFrame, cap: float = 0.4, seed: int = 0) -> dict:
    """Learn on half the customers, plan and measure on the other half."""
    f = require(frame, COLUMNS, ("weeks_since_order", "orders_12m", "avg_order", "email_engagement", "bought"), 3_000)
    if not f["action"].isin(ACTIONS).all() or not f["bought"].isin([0, 1]).all():
        raise DataError(f"action must be one of {', '.join(ACTIONS)} and bought must be 0 or 1.")
    if f["customer_id"].duplicated().any():
        raise DataError("Each customer may appear once.")
    share = f["action"].value_counts(normalize=True).reindex(ACTIONS, fill_value=0)
    if share.min() < 0.1:
        raise DataError("Every action needs at least 10% of customers, assigned at random.")
    train = np.random.default_rng(seed).random(len(f)) < 0.5
    X = _design(f)
    weights = [_logistic(X[train & (f["action"] == a)], f.loc[train & (f["action"] == a), "bought"].to_numpy(float))
               for a in ACTIONS]
    test = f[~train].reset_index(drop=True)
    prob = np.column_stack([_sigmoid(X[~train] @ w) for w in weights])
    order_value = test["avg_order"].to_numpy(float)
    plan = choose(values(prob, order_value), cap)

    # measured on customers whose random action happened to match the policy, weighted by how often that happens
    realised = test["bought"] * order_value * np.where(test["action"] == "discount", MARGIN - DISCOUNT, MARGIN)
    realised = (realised - np.where(test["action"] == "none", 0, SEND_COST)).to_numpy(float)
    propensity = test["action"].map(share).to_numpy(float)
    assigned = test["action"].map({a: i for i, a in enumerate(ACTIONS)}).to_numpy()

    def measured(policy):
        matched = assigned == policy
        score = np.where(matched, realised / propensity, 0)
        return float(score.sum() / (matched / propensity).sum())

    risk = np.zeros(len(test), dtype=int)
    risk[np.argsort(prob[:, 0])[: int(cap * len(test))]] = 2
    policies = {"Contact nobody": np.zeros(len(test), dtype=int), "Discount for highest churn risk": risk,
                "Model's next best action": plan}
    table = pd.DataFrame([{"policy": name, "margin_per_customer": measured(p),
                           "contacted": float((p > 0).mean())} for name, p in policies.items()])
    actions = test[["customer_id"]].assign(action=[ACTIONS[i] for i in plan])
    counts = actions["action"].value_counts().reindex(ACTIONS, fill_value=0)
    facts = [f"Next best action plan for {len(test):,} customers",
             f"Reminder: {counts['reminder']:,}. Discount: {counts['discount']:,}. No contact: {counts['none']:,}."]
    facts += [f"{r.policy}: measured margin ${r.margin_per_customer:.2f} per customer" for r in table.itertuples()]
    worth = values(prob, order_value)
    customers = test.drop(columns=["action", "bought"]).assign(
        action=actions["action"], value_none=worth[:, 0], value_reminder=worth[:, 1], value_discount=worth[:, 2])
    return {"table": table, "actions": actions, "customers": customers, "facts": facts, "test": test, "policies": policies,
            "item": f"Contact plan: {counts['reminder']:,} reminders, {counts['discount']:,} discounts"}


def true_value(result: dict, name: str) -> float:
    test, policy = result["test"], result["policies"][name]
    prob = np.column_stack([true_probability(test, a) for a in ACTIONS])
    return float(values(prob, test["avg_order"].to_numpy(float))[np.arange(len(test)), policy].mean())


def evaluate(seeds) -> list[tuple[str, str]]:
    model, risk, nobody = [], [], []
    for seed in seeds:
        r = run(generate(seed))
        model.append(true_value(r, "Model's next best action"))
        risk.append(true_value(r, "Discount for highest churn risk"))
        nobody.append(true_value(r, "Contact nobody"))
    n = len(model)
    return [("Plan beats contacting nobody (true margin)", f"{sum(m > o for m, o in zip(model, nobody))} of {n}"),
            ("Plan beats discounting the highest churn risk", f"{sum(m > o for m, o in zip(model, risk))} of {n}"),
            ("Mean true margin per customer: nobody / churn risk / plan",
             f"${np.mean(nobody):.2f} / ${np.mean(risk):.2f} / ${np.mean(model):.2f}")]
