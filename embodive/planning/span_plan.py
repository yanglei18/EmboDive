"""Constrain a single transfer to complete noun phrases in the request."""
from hashlib import sha256
import re

BOUNDARY = re.compile(r"\s+and\s+(?:put|place|set|move|drop|lay)\s+(?:it\s+)?")
SOURCE = re.compile(r"^(?:pick up|pick|lift|take|grab|carry|move)\s+(?:the |a |an )?(.+)$")
LOC = re.compile(r"\s+(?:not between|between|from|next to|beside|on|in|under|above|behind)\s+")
GOAL = re.compile(r"(on top of|onto|on|into|inside|in|to the right of|to the left of) (?:the |a |an )?(.+)")


def candidates(text):
    """No scene names, task IDs, object dictionary or benchmark fields."""
    clean = " ".join(text.lower().strip(" .?!").split())
    pair = BOUNDARY.split(clean)
    if len(pair) != 2:
        return []
    source, goal = SOURCE.fullmatch(pair[0]), GOAL.fullmatch(pair[1])
    if not source or not goal:
        return []
    src, dest = source[1], goal[2]
    if " and " in dest:
        return []
    rel = {"into":"IN","inside":"IN","in":"IN","to the right of":"RIGHT",
           "to the left of":"LEFT"}.get(goal[1], "ON")
    # Retain alternate readings for the model, and avoid a fixed answer index.
    readings = {f"PLACE|{src}|{rel}|{dest}", f"PLACE|{dest}|{rel}|{src}"}
    span = LOC.split(src, maxsplit=1)
    if len(span) == 2:
        short, loc = span
        readings.update([f"PLACE|{short}|{rel}|{dest}",
                         f"PLACE|{short}|{rel}|{loc}",
                         f"PLACE|{loc}|{rel}|{dest}"])
    return sorted(readings, key=lambda x:sha256((text+"\n"+x).encode()).digest())
