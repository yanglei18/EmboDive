import numpy as np
import pytest

from embodive.control import policy
from embodive.effects import controller
from embodive.perception import vision


def test_calibration_after_policy_import(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "LABELS", ())
    monkeypatch.setattr(vision, "TEMPLATES", None)
    monkeypatch.setattr(vision, "SIZES", None)
    with pytest.raises(RuntimeError, match="load_calibration"):
        vision.detect(None, 0.)
    path = tmp_path / "synthetic.npz"
    np.savez(path, names=["orange_juice"], patches=np.zeros((1, 14, 14, 3), np.uint8),
             sizes=[[.05, .05, .14]])
    vision.load_calibration(path)
    assert policy.noun("the orange-juice") == "orange juice"
    assert controller.vision.LABELS == ("orange juice",)
    assert vision.TEMPLATES.dtype == float
    assert vision.SIZES.shape == (1, 3)
