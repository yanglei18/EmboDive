from types import SimpleNamespace

import numpy as np
import pytest

from embodive.effects import contact


class Robot:
    scene = SimpleNamespace(table=.9)

    def __init__(self, excess=.049, jaw=.017, budget=230, width=.20):
        self.excess, self.jaw, self.budget, self.width = excess, jaw, budget, width
        self.phases, self.effects = [], []
        self.views = 0

    def remaining(self):
        return self.budget

    def locate(self, name):
        return dict(xy=np.array([.02, -.25]), size=[.25, .18], height=.227)

    def event(self, name, **data):
        pass

    def effect(self, name, **data):
        self.effects.append((name, data))

    def move(self, phase, xy, z, closed=False, **kwargs):
        self.phases.append(phase)
        if phase == "align" or (phase == "engage" and "incline" not in self.phases):
            z += self.excess
        self.ee = (np.r_[xy, z], None, self.jaw if closed else .08)
        return True

    def observe(self, shift, distance):
        self.views += 1
        depth = np.full((400, 400), 1.25)
        half = int(self.width*200)
        depth[200-half:200+half, 196:204] = 1.165
        return None, depth, 2.15, 1.2, shift


@pytest.mark.parametrize("width,expected", [(.20, True), (.04, False), (0., False)])
def test_inclined_recovery_requires_broad_displaced_front(width, expected):
    c = Robot(width=width)
    assert contact.interact(c, "OPEN", "bottom drawer", "") is expected
    assert c.views == c.phases.count("incline") == c.phases.count("pull") == 1
    assert [name for name, _ in c.effects] == ["correction", "drawer_pull"]
    assert c.drawer_open is expected


@pytest.mark.parametrize("kwargs,pull", [(dict(excess=0.), True),
                                         (dict(jaw=.001), False),
                                         (dict(budget=100), False)])
def test_skip_unneeded_inspection(kwargs, pull):
    c = Robot(**kwargs)
    assert contact.interact(c, "OPEN", "bottom drawer", "") is pull
    assert ("pull" in c.phases) is pull
    assert c.views == 0
    if c.budget == 100 or not c.excess:
        assert "incline" not in c.phases


def test_other_skills_unchanged(monkeypatch):
    monkeypatch.setattr(contact.base, "interact", lambda *args: True)
    assert contact.interact(None, "OPEN", "top drawer", "")
    assert contact.interact(None, "PUSH", "plate", "stove")
