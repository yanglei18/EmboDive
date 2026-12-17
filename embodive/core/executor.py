"""Ordered skill decisions. Robot-specific motion stays with the callbacks."""
from collections.abc import Callable, Sequence
from typing import NamedTuple


class Skill(NamedTuple):
    operation: str
    source: str
    relation: str
    destination: str


def execute_skills(
    plan: Sequence[Skill],
    transfer: Callable[[str, str, str, int, int], bool],
    interact: Callable[[str, str, str], bool],
) -> str:
    """Index placements independently of interactions, without skipping later skills."""
    if not plan:
        return "no_plan"
    total = sum(skill.operation == "PLACE" for skill in plan)
    index = 0
    results = []
    for op, item, relation, dst in plan:
        if op == "PLACE":
            ok = transfer(item, relation, dst, index, total)
            index += 1
        else:
            ok = interact(op, item, dst)
        results.append(ok)
    return "finished" if all(results) else "recovery_exhausted"
