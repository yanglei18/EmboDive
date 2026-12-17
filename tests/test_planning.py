import json
import pytest

from embodive.planning import span_plan, task_plan
from embodive.planning.streaming import make_request


def test_candidate_request_keeps_qualifiers():
    text = "pick up the bowl next to the cup and put it on the plate"
    candidates = span_plan.candidates(text)
    assert "PLACE|bowl next to the cup|ON|plate" in candidates
    assert candidates == span_plan.candidates(text)
    req = make_request(text)
    assert req["messages"][1]["content"] == text + "\n" + "\n".join(candidates)
    assert req["grammar"] == "root ::= " + " | ".join(json.dumps(s) for s in candidates + ["NONE"])


def test_general_request_is_single_turn_text():
    text = "open the top drawer"
    req = make_request(text, model="test-model")
    assert req["model"] == "test-model"
    assert req["seed"] == 2026 and req["temperature"] == 0
    assert req["stream"] and not req["cache_prompt"] and req["max_tokens"] == 112
    assert req["messages"] == [{"role": "system", "content": task_plan.SYSTEM},
                               {"role": "user", "content": text}]
    assert req["grammar"] == task_plan.GRAMMAR
    plan = task_plan.parse_plan("OPEN|top drawer;PLACE|mitten|IN|top drawer")
    assert [step.op for step in plan] == ["OPEN", "PLACE"]
    assert plan[-1].destination == "top drawer"
    assert task_plan.parse_plan("NONE") == []


@pytest.mark.parametrize("raw", ["INVALID|cup", "OPEN|", "PLACE|cup|AROUND|plate",
                                  "CLOSE|top drawer;" * 4])
def test_malformed_plan(raw):
    with pytest.raises(ValueError):
        task_plan.parse_plan(raw)
