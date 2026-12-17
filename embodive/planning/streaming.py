"""The model sees one task instruction. All RGB-D stays in the simulation process."""
from http.client import HTTPConnection, HTTPSConnection
import json
from time import monotonic as now
from urllib.parse import urlsplit

from .. import MODEL
from ..core.planner import plan_events, post_chat
from . import span_plan, task_plan


def make_request(text, model=MODEL):
    variants = span_plan.candidates(text)
    if variants:
        system = ("Choose the faithful plan from the list. Copy it exactly, keeping all source "
                  "locations and qualifiers. Reply with just the plan, or NONE if no match.")
        user = text + "\n" + "\n".join(variants)
        grammar = "root ::= " + " | ".join(json.dumps(v) for v in variants + ["NONE"])
    else:
        system, user, grammar = task_plan.SYSTEM, text, task_plan.GRAMMAR
    return dict(model=model, seed=2026, temperature=0, stream=True, max_tokens=112,
                cache_prompt=False, grammar=grammar, messages=[dict(role="system", content=system),
                                                            dict(role="user", content=user)])


def endpoint(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment or parsed.path.rstrip("/") not in ("", "/v1")):
        raise ValueError("Use an HTTP(S) base URL, optionally ending in /v1, without credentials")
    client = HTTPSConnection if parsed.scheme == "https" else HTTPConnection
    return client, parsed.hostname, parsed.port


def relay(conn, lines, started):
    """Emit each field at the same delimiter as frozen v6. [DONE] gates contact."""
    first = None
    for kind, ts, value in plan_events(lines, now, syntax="operation_first"):
        if kind == "token" and first is None:
            first = ts - started
        if kind in ("op", "source", "done"):
            conn.send((kind, ts, value))
        if kind == "done":
            return {"request_s": ts - started, "first_token_s": first}


def stream(conn, text, url, *, model=MODEL, timeout=45, smoke=False):
    body = make_request(text, model)
    if smoke:
        # No sockets, stored responses, task actions or benchmark scoring.
        started = now()
        conn.send(("start", started, None))
        lines = [b'data: {"choices":[{"delta":{"content":"NONE"}}]}', b"data: [DONE]"]
        return relay(conn, lines, started)
    factory, host, port = endpoint(url)
    client = factory(host, port, timeout=timeout)
    started = now()
    conn.send(("start", started, None))
    try:
        return relay(conn, post_chat(client, body), started)
    finally:
        client.close()
