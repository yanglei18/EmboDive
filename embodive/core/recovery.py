"""Shared two-attempt grasp policy for general pick/place and dual-arm lifts."""
from collections.abc import Callable


def retry_grasp(attempt: Callable[[int], bool], recover: Callable[[], None]) -> bool:
    """Use observed feedback, never a benchmark verdict, to trigger one recovery.

    Only a failed first attempt permits a second. Each robot defines its own
    evidence, reset motion and behavior after exhaustion. Budget exceptions
    must escape immediately, even in the middle of recovery.
    """
    if attempt(0):
        return True
    recover()
    return attempt(1)
