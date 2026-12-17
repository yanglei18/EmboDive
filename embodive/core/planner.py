"""Shared transport and incremental field boundaries for text planners."""
import json
from typing import Literal


def post_chat(client, body):
    """The caller owns the connection, including cleanup on early exit."""
    client.request("POST", "/v1/chat/completions", json.dumps(body),
                   {"Content-Type": "application/json"})
    response = client.getresponse()
    if response.status != 200:
        raise RuntimeError(f"Model HTTP status {response.status}")
    return response


def plan_events(lines, clock, *, syntax: Literal["operation_first", "source_first"]):
    """Yield (kind, timestamp, value) as fields close. Only [DONE] commits a plan.

    Operation-first plans delimit the first source with a pipe or a semicolon.
    Source-first plans bind the source index on the first pipe. In both cases
    the remainder stays opaque until the adapter parses the complete plan.
    """
    if syntax not in ("operation_first", "source_first"):
        raise ValueError("Unknown plan syntax")
    raw = ""
    first_closed = source_closed = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        ts = clock()
        payload = line[5:].strip()
        if payload == b"[DONE]":
            if not raw.strip():
                raise ValueError("Empty model response")
            yield "done", ts, raw
            return
        chunk = json.loads(payload)
        if "error" in chunk:
            raise RuntimeError("Model returned an SSE error")
        if "timings" in chunk:
            yield "timings", ts, chunk["timings"]
        choices = chunk.get("choices", [])
        if syntax == "source_first":
            choices = choices[:1]
        for choice in choices:
            if choice.get("finish_reason") not in (None, "stop"):
                raise RuntimeError("Incomplete generation")
            token = choice["delta"].get("content")
            if not token:
                continue
            raw += token
            yield "token", ts, token
            if not first_closed and "|" in raw:
                first_closed = True
                first = raw.partition("|")[0]
                if syntax == "source_first":
                    source_closed = True
                    yield "source", ts, first
                else:
                    yield "op", ts, first
            if first_closed and not source_closed:
                prefix = raw.partition(";")[0].split("|")
                if len(prefix) >= 3 or (";" in raw and len(prefix) == 2):
                    source_closed = True
                    yield "source", ts, prefix[1]
    raise RuntimeError("Missing SSE [DONE]")
