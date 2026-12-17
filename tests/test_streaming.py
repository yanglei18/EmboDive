from types import SimpleNamespace
import json

import pytest

from embodive.planning import streaming as s


def chunk(text):
    return b"data: " + json.dumps({"choices": [{"delta": {"content": text}}]}).encode()


def test_split_stream_sends_once_only_at_field_boundary():
    events = []
    pipe = SimpleNamespace(send=events.append)
    def lines():
        yield b": heartbeat"
        yield chunk("PLA")
        assert not events
        yield chunk("CE|blue")
        assert [v for _, _, v in events] == ["PLACE"]
        yield chunk(" cup|IN|basket")
        assert [v for _, _, v in events] == ["PLACE", "blue cup"]
        yield b"data: [DONE]"
    timing = s.relay(pipe, lines(), s.now())
    assert [e for e, _, _ in events] == ["op", "source", "done"]
    assert events[-1][2] == "PLACE|blue cup|IN|basket"
    assert 0 <= timing["first_token_s"] <= timing["request_s"]


def test_second_operation_reveals_first_source():
    events = []
    s.relay(SimpleNamespace(send=events.append),
            [chunk("OPEN|top drawer;CLOSE|top drawer"), b"data: [DONE]"], s.now())
    assert events[1][2] == "top drawer"


@pytest.mark.parametrize("lines", [
    [chunk("OPEN|drawer")], [b"data: [DONE]"], [b'data: {"error":{}}'],
    [b'data: {"choices":[{"finish_reason":"length"}]}'], [b"data: invalid"],
])
def test_bad_stream_never_commits(lines):
    events = []
    with pytest.raises((RuntimeError, ValueError)):
        s.relay(SimpleNamespace(send=events.append), lines, s.now())
    assert all(event[0] != "done" for event in events)


def test_model_client_without_network(monkeypatch):
    events, calls = [], []
    class Reply:
        status = 200

        def __iter__(self):
            yield chunk("NONE")
            yield b"data: [DONE]"

    class FakeHTTP:
        def __init__(self, host, port, timeout):
            assert timeout == 45

        def request(self, method, route, body, headers):
            calls.append((method, route, json.loads(body)))

        def getresponse(self):
            return Reply()

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(s, "HTTPConnection", FakeHTTP)
    s.stream(SimpleNamespace(send=events.append), "move cup", "http://example.invalid/v1")
    assert calls[0] == ("POST", "/v1/chat/completions", s.make_request("move cup"))
    assert calls[1:] == ["closed"]
    assert [e[0] for e in events] == ["start", "done"]


def test_smoke_does_not_inspect_endpoint(monkeypatch):
    monkeypatch.setattr(s, "endpoint", lambda _: pytest.fail("unexpected model access"))
    events = []
    s.stream(SimpleNamespace(send=events.append), "example", None, smoke=True)
    assert events[-1][2] == "NONE"
