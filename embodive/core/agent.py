"""One streamed plan per episode. The caller owns its control clock and locks."""
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")


class EmboDiveAgent:
    """Bind partial fields for preview and admit exactly one completed plan.

    The input is the sequence of planner events, never a task ID, benchmark
    label, clock tick or simulator success flag.
    """

    def __init__(self):
        self.operation: str | None = None
        self.source: str | int | None = None
        self.reply: str | None = None
        self._committed = False
        self._failed = False

    def receive(self, kind, value):
        if self._failed or self.reply is not None:
            raise ValueError("Out-of-order stream")
        if kind == "op":
            self.operation = value
        elif kind == "source":
            self.source = value
        elif kind == "done" and isinstance(value, str) and value.strip():
            self.reply = value
        else:
            self._failed = True
            if kind == "error":
                raise RuntimeError(value)
            raise ValueError("Invalid stream event")

    @property
    def preview_source(self):
        """A switch is identifiable before its noun. Index zero is a valid source."""
        if self._failed or self.reply is not None:
            return None
        if self.operation in ("ON_SWITCH", "OFF_SWITCH"):
            return "switch"
        return self.source

    def run(self, execute: Callable[[str], T]) -> T:
        """Invoke contact-capable skills only after a nonempty SSE completion."""
        if self._failed or self.reply is None:
            raise ValueError("Missing SSE completion")
        if self._committed:
            raise RuntimeError("Plan already committed")
        self._committed = True
        return execute(self.reply)
