"""The contact decision must agree with the plan and with the past campaign."""
from types import SimpleNamespace

import numpy as np
import pytest

from agent import core, decide, decision


@pytest.fixture(scope="module")
def result():
    return core.run(core.generate(7), 0.4)


def test_the_plan_is_worth_what_the_model_expects_when_forecasts_come_true(result):
    d = decision.build(result, 0.4)
    exact = SimpleNamespace(remind=1.0, offer=1.0, leave=0.0, worth=0.0, margin=core.MARGIN)
    people = result["customers"]
    worth = np.column_stack([people["value_" + a] for a in core.ACTIONS])
    plan = result["policies"]["Model's next best action"]
    expected = (worth[np.arange(len(plan)), plan] - worth[:, 0]).sum()
    assert next(c for c in d.choices if c.key == "plan").value(exact) == pytest.approx(expected, rel=1e-6)


def test_the_lift_is_measured_on_the_random_campaign_and_covers_the_truth(result):
    low, usual, high, compared = decision.measured_lift(result, 2)
    assert compared > 1_000 and low < usual < high and low < 1.2 and high > 0.8


def test_too_few_customers_falls_back_to_a_weak_assumption(result):
    small = core.run(core.generate(7, n=3_000), 0.05)
    inputs = {i.key: i for i in decision.build(small, 0.05).inputs}
    assert inputs["remind"].strength == 1


def test_no_contacts_allowed_and_no_limit_both_work(result):
    for cap in (0.0, 1.0):
        d = decision.build(core.run(core.generate(7), cap), cap)
        assert decide.solve(d).verdict
    assert not next(c for c in d.choices if c.key == "all").breaks
