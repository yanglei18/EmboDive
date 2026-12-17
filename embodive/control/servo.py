"""Controller only sees XYZ object tracks, EE pose and a chronological command stream."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation

HOVER = .180
CARRY = .260
METHODS = ("wait", "eager", "hover", "midpoint", "balanced")
DOWN = Rotation.from_quat([1., 0., 0., 0.])


def waypoint(xy: np.ndarray, height: float) -> np.ndarray:
    return np.array([xy[0], xy[1], height])


def anchor(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Maximize the smaller absolute reduction in distance to either hover pose."""
    span = np.linalg.norm(b - a)
    if span < 1e-10:
        return a.copy()
    f = .5 + (np.linalg.norm(x-a) - np.linalg.norm(x-b)) / (2 * span)
    return a + np.clip(f, 0., 1.) * (b-a)


@dataclass
class Frame:
    eef: np.ndarray
    quat: np.ndarray
    items: dict[str, np.ndarray]
    basket: np.ndarray

    @classmethod
    def read(cls, obs: dict) -> Frame:
        items = {k[:-6]: v.copy() for k, v in obs.items()
                 if k.endswith("_1_pos") and k != "basket_1_pos"}
        return cls(obs["robot0_eef_pos"].copy(), obs["robot0_eef_quat"].copy(),
                   items, obs["basket_1_pos"].copy())


def servo(s: Frame, target: np.ndarray, closed: bool, limit: float = .049) -> np.ndarray:
    delta = 1.55 * (target - s.eef)
    delta *= min(1., limit / max(np.linalg.norm(delta), 1e-9))
    rot = (DOWN * Rotation.from_quat(s.quat).inv()).as_rotvec()
    return np.clip(np.r_[delta / .05, 2.5 * rot, 1. if closed else -1.], -1., 1.)


class Pilot:
    """An ordered pair arrives at start. A separate event resolves the target."""
    def __init__(self, s: Frame, pair: tuple[str, str], mode: str):
        if mode not in METHODS or len(set(pair)) != 2 or not set(pair) <= s.items.keys():
            raise ValueError("Invalid controller or candidate pair")
        self.mode, self.pair = mode, pair
        self.options = np.array([waypoint(s.items[k], HOVER) for k in pair])
        a, b = self.options
        self.prefix = {"wait": s.eef.copy(), "hover": a, "midpoint": (a+b)/2,
                       "balanced": anchor(s.eef, a, b), "eager": a}[mode]
        self.goal = pair[0]
        self.resolved = False
        self.phase, self.age = ("approach" if mode == "eager" else "listen"), 0
        self.grasp = self.pose(s)
        self.attempt = 0
        self.retreat = s.eef.copy()

    def pose(self, s: Frame) -> np.ndarray:
        v = s.items[self.goal]
        # Grasp cartons above the center to keep their top clear of the palm.
        dz = {"milk": .026, "orange_juice": .026, "ketchup": .017,
              "salad_dressing": .017}.get(self.goal, .004)
        return waypoint(v, max(.011, v[2] + dz))

    def enter(self, phase: str) -> None:
        self.phase, self.age = phase, 0

    def resolve(self, s: Frame, goal: str) -> None:
        if self.resolved or goal not in self.pair:
            raise ValueError("Expected one of the two pending objects")
        self.resolved = True
        if self.mode == "eager" and goal == self.goal:
            return
        self.goal = goal
        self.attempt = 0
        self.retreat = waypoint(s.eef, HOVER)
        if self.phase in ("close", "lift", "carry", "lower"):
            self.enter("replace")
        elif self.phase == "descend" or s.eef[2] < HOVER - .014:
            self.enter("retract")
        else:
            self.enter("approach")

    def act(self, s: Frame) -> np.ndarray:
        self.age += 1
        step, age = self.phase, self.age
        if step == "listen":
            return servo(s, self.prefix, False)
        if step == "replace":
            if np.linalg.norm(self.grasp-s.eef) < .009 or age >= 38:
                self.enter("ungrip")
            return servo(s, self.grasp, True, .032)
        if step == "ungrip":
            if age >= 8:
                self.retreat = waypoint(s.eef, HOVER)
                self.enter("retract")
            return servo(s, self.grasp, False)
        if step == "retract":
            if s.eef[2] >= HOVER-.012:
                self.enter("approach")
            return servo(s, self.retreat, False)
        if step == "approach":
            self.grasp = self.pose(s)
            target = waypoint(self.grasp, HOVER)
            if np.linalg.norm(s.eef-target) < .012:
                self.enter("descend")
            return servo(s, target, False)
        if step == "descend":
            if np.linalg.norm(s.eef-self.grasp) < .004 or age >= 24:
                self.enter("close")
            return servo(s, self.grasp, False, .038)
        if step == "close":
            if age >= 10:
                self.enter("lift")
            return servo(s, self.grasp, True)
        if step == "lift":
            if s.eef[2] > CARRY-.012:
                if s.items[self.goal][2] < .12 and self.attempt < 1:
                    self.attempt += 1
                    self.enter("approach")
                else:
                    self.enter("carry")
            return servo(s, waypoint(self.grasp, CARRY), True, .037)
        if step == "carry":
            target = waypoint(s.basket, CARRY)
            if np.linalg.norm(s.eef-target) < .009:
                self.enter("lower")
            return servo(s, target, True, .041)
        if step == "lower":
            if s.eef[2] < .219:
                self.enter("open")
            return servo(s, waypoint(s.basket, .208), True, .027)
        if step == "open":
            if age >= 13:
                self.enter("finish")
            return servo(s, waypoint(s.basket, .208), False)
        return servo(s, waypoint(s.basket, CARRY), False)
