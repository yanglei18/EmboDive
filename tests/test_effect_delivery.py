import numpy as np
import pytest

from embodive.effects.delivery import check_delivery


@pytest.fixture
def scene(monkeypatch):
    from embodive.perception import vision
    monkeypatch.setattr(vision, "LABELS", ("milk", "orange juice"))
    parts = []
    monkeypatch.setattr(vision, "detect", lambda *args: parts)
    depth = np.ones((500, 500))
    frame = np.zeros((500, 500, 3)), depth, 1., 1., np.zeros(2)
    support = dict(name="basket", xy=np.zeros(2), score=0., height=.145, size=[.18,.17])
    piece = dict(name="milk", xy=np.array([.21,0]), score=.12, height=.14, size=[.06,.05])
    parts.extend([support, piece])
    depth[200:300,200:300] = .855
    depth[355:385,235:265] = .86

    def check(relation="IN", wrist=(-.3,0)):
        return check_delivery(frame, 0., piece, support, relation, [0.,0.], wrist)
    return check, parts, depth


def test_unique_product_and_conflicts(scene):
    check, parts, depth = scene
    assert check()["state"] == "misplaced"
    assert check(wrist=(.2,.04))["state"] == "unknown"
    assert check("RIGHT")["state"] == "unknown"
    parts.append(dict(parts[1], name="orange juice", score=.19))
    assert check()["state"] == "unknown"
    parts[-1] = dict(parts[1], xy=[-.2,0])
    assert check()["state"] == "unknown"
    parts.pop()
    depth[240:260,240:260] = .64
    assert check()["state"] == "unknown"


def test_bowl_requires_rim_and_clear_gap(scene):
    check, parts, depth = scene
    parts[0].update(name="plate", height=.019)
    parts[1].update(name="bowl", height=.051, size=[.11,.11])
    depth[200:300,200:300] = .981
    depth[345:385,235:265] = .949
    assert check("ON")["state"] == "unknown"
    parts.append(dict(parts[1], size=None, score=.22))
    assert check("ON")["state"] == "misplaced"
    parts[1]["xy"][0] = .145
    depth[315:345,235:265] = .949
    assert check("ON")["state"] == "unknown"
    parts[1]["xy"][0] = 0.
    depth[240:260,240:260] = .949
    assert check("ON")["state"] == "consistent"
