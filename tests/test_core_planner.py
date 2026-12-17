import json

import pytest

from embodive.core.planner import plan_events


def chunk(*tokens):
    choices = [{"delta": {"content": token}} for token in tokens]
    return b"data: " + json.dumps({"choices": choices}).encode()


def test_source_first_stream_is_incremental():
    def lines():
        yield b": heartbeat"
        yield chunk("12", "ignored")
        yield chunk("|MOVE|")
        assert seen[-1] == ("source", 2, "12")
        yield chunk("4|ON|NONE|BODY")
        yield b'data: {"timings":{"n":3}}'
        yield b"data: [DONE]"
        pytest.fail("read past [DONE]")

    seen = []
    seen.extend(plan_events(lines(), iter(range(1, 6)).__next__, syntax="source_first"))
    assert seen == [
        ("token", 1, "12"), ("token", 2, "|MOVE|"), ("source", 2, "12"),
        ("token", 3, "4|ON|NONE|BODY"), ("timings", 4, {"n": 3}),
        ("done", 5, "12|MOVE|4|ON|NONE|BODY"),
    ]


def test_operation_first_fields_share_chunk_timestamp():
    lines = [chunk("OPEN", "|drawer;"), chunk("CLOSE|drawer"), b"data: [DONE]"]
    events = plan_events(lines, iter([3, 5, 8]).__next__, syntax="operation_first")
    assert [event for event in events if event[0] != "token"] == [
        ("op", 3, "OPEN"), ("source", 3, "drawer"), ("done", 8, "OPEN|drawer;CLOSE|drawer"),
    ]


@pytest.mark.parametrize("lines", [
    [chunk("1|MOVE")],
    [b"data: [DONE]"],
    [b'data: {"error":{}}', b"data: [DONE]"],
    [b'data: {"choices":[{"finish_reason":"length"}]}', b"data: [DONE]"],
])
def test_source_first_rejects_incomplete_stream(lines):
    with pytest.raises((RuntimeError, ValueError)):
        list(plan_events(lines, lambda: 0, syntax="source_first"))
