import pytest

from agent import common, core
from agent.common import DataError


def test_plan_respects_the_cap_and_beats_doing_nothing():
    r = core.run(core.generate(7), cap=0.2)
    assert (r["actions"]["action"] != "none").mean() <= 0.2
    assert core.true_value(r, "Model's next best action") > core.true_value(r, "Contact nobody")


def test_non_random_or_broken_data_is_refused():
    f = core.generate(7)
    for bad in (f.assign(action="none"), f.assign(bought=2), f.drop(columns="avg_order"), f.assign(customer_id="x")):
        with pytest.raises(DataError):
            core.run(bad)


class Fake:
    def __init__(self, headline):
        self.headline = headline

    def ask_json(self, *_):
        return {"headline": self.headline, "points": []}


def test_brief_rejects_invented_figures():
    assert common.brief(Fake("Sales rose 999%"), ["Sales were 5"])["source"] == "template"
    assert common.brief(Fake("Sales were 5"), ["Sales were 5"])["source"] == "model"


def test_a_decision_needs_a_name_and_a_reason_to_reject(tmp_path):
    log = tmp_path / "log.jsonl"
    for decision, who in (("approved", " "), ("rejected", "Sam")):
        with pytest.raises(ValueError):
            common.record("a", "item", decision, who, "", log)
    common.record("a", "item", "approved", "Sam", "", log)
    assert len(common.history("a", log)) == 1
