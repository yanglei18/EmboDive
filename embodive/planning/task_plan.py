"""Grammar and parser used for general instructions."""
from dataclasses import dataclass
import re

SYSTEM = """Translate the instruction into an ordered manipulation plan. No explanations.
Use PLACE|object with its source qualifiers|relation|destination for each pick and place.
Use PUSH|object|relation|destination for horizontal displacement without lifting.
Relations are ON, IN, FRONT, LEFT, RIGHT. For a rack or shelf use ON.
Other steps use OPEN|object, CLOSE|object, ON_SWITCH|object, OFF_SWITCH|object.
Use ; between steps. Include all steps in order and resolve pronouns. Split two items
into two PLACE steps, even if identical. Keep all colors, source locations, ordinal,
spatial and negative modifiers. Retain nouns exactly. Do not guess missing details.
Use English lower case in object names. Use NONE if unsupported."""
GRAMMAR = r'''root ::= "NONE" | step (";" step)? (";" step)?
step ::= ("PLACE" | "PUSH") "|" name "|" ("ON" | "IN" | "FRONT" | "LEFT" | "RIGHT") "|" name | ("OPEN" | "CLOSE" | "ON_SWITCH" | "OFF_SWITCH") "|" name
name ::= [a-z] [a-z0-9 ',-]{0,84}'''


@dataclass(frozen=True)
class Step:
    op: str
    item: str
    relation: str = ""
    destination: str = ""


def parse_plan(raw: str) -> list[Step]:
    if raw == "NONE":
        return []
    parts = raw.split(";")
    if not 1 <= len(parts) <= 3:
        raise ValueError("invalid number of steps")
    steps = []
    for line in parts:
        f = [p.strip() for p in line.split("|")]
        if f[0] in {"PLACE", "PUSH"}:
            if len(f) != 4 or f[2] not in {"IN", "ON", "FRONT", "LEFT", "RIGHT"}:
                raise ValueError("malformed motion")
        elif f[0] not in {"OPEN", "CLOSE", "ON_SWITCH", "OFF_SWITCH"} or len(f) != 2:
            raise ValueError("unknown operation")
        if any(not re.fullmatch("[a-z][a-z0-9 ',-]{0,84}", text) for text in f[1::2]):
            raise ValueError("invalid noun phrase")
        steps.append(Step(*f))
    return steps
