import json

import numpy as np
import pytest

from embodive.effects.vision import verify_pick


TABLE = .78
SOURCE = dict(name="milk", xy=np.array([.104, -.173]), height=.125,
              size=np.array([.054, .068, .124]))
WRIST = [.32, -.04, 1.04]


def frame(source=SOURCE, *, high=False, present=True, occluded=False,
          color=(200, 90, 30), shift=None):
    h, w, distance, f = (720, 900, 1.25, 1.3) if high else (360, 450, 1.12, 1.2)
    if shift is None:
        shift = (0., 0.) if high else (.07, -.12)
    rgb = np.zeros((h, w, 3), np.uint8)
    depth = np.full((h, w), distance, np.float32)
    if present:
        top = source["height"]
        pitch = (distance - top) / (h * f)
        x = (np.arange(h)[:, None] + .5 - h/2) * pitch + shift[0] - source["xy"][0]
        y = (np.arange(w) + .5 - w/2) * pitch + shift[1] - source["xy"][1]
        if source["name"] == "bowl":
            mask = np.abs(np.hypot(x, y) - .049) < .004
        else:
            mask = (abs(x) < .027) & (abs(y) < .034)
        depth[mask] -= top
        rgb[mask] = color
    if occluded:
        depth[:, w//2-26:w//2-18] = distance - .25
    return rgb, depth, TABLE + distance, f, np.asarray(shift)


@pytest.mark.parametrize("source", [
    SOURCE, dict(name="bowl", xy=SOURCE["xy"], height=.052, size=None)])
@pytest.mark.parametrize("present,expected", [(True, "retained"), (False, "departed")])
def test_reprojection(source, present, expected):
    result = verify_pick(frame(source, high=True), frame(source, present=present),
                         TABLE, source, WRIST)
    assert json.loads(json.dumps(result, allow_nan=False))["state"] == expected


@pytest.mark.parametrize("options", [
    dict(occluded=True), dict(occluded=True, present=False),
    dict(shift=(1., 0.)), dict(color=(10, 30, 225))])
def test_ambiguous_views(options):
    result = verify_pick(frame(high=True), frame(**options), TABLE, SOURCE, WRIST)
    assert result["state"] == "unknown"


def test_missing_evidence():
    image = frame()
    assert verify_pick(image, image, TABLE, SOURCE, [*SOURCE["xy"], 1.])["state"] == "unknown"
    assert verify_pick(frame(present=False), image, TABLE, SOURCE, WRIST)["state"] == "unknown"
    image[1][:] = np.nan
    assert verify_pick(frame(high=True), image, TABLE, SOURCE, WRIST)["state"] == "unknown"
