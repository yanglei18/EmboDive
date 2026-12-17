"""Independent geometric invariants, with no benchmark assets or simulator."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from embodive.adapters.robotwin.kinematics import ArmGeometry, tcp_to_link6_pose


def arm():
    rng = np.random.default_rng(30)
    chain = np.zeros((6, 3, 3))
    chain[:, 0] = rng.normal(0., .11, (6, 3))
    chain[:, 1] = rng.normal(0., .3, (6, 3))
    chain[:, 2] = np.eye(3)[[2, 1, 1, 1, 2, 0]]
    return ArmGeometry(chain)


def test_urdf_pin_is_required(tmp_path):
    fixture = tmp_path / "robot.urdf"
    fixture.write_bytes(b"<robot/>")
    with pytest.raises(ValueError, match="URDF SHA"):
        ArmGeometry.from_urdf(fixture)


def test_pinch_and_base_frame_transforms():
    a = arm()
    q = np.array([.2, 1.2, 1.3, .5, .1, -.9])
    frames, origins = a._frames(q)
    tcp, attitude = a.fk_tcp_base(q)
    assert np.linalg.norm(tcp - origins[-1]) == pytest.approx(.142)
    pos, rotation = tcp_to_link6_pose(tcp, attitude)
    np.testing.assert_allclose(pos, origins[-1], atol=1e-14)
    np.testing.assert_allclose(rotation, frames[-1], atol=1e-14)
    ok, error, result = a.solve_ik_link6_base(pos, rotation, q + .02, max_iters=24)
    assert ok and error < .0012
    assert np.all((a.qmin <= result) & (result <= a.qmax))


def test_geometric_jacobian_matches_finite_differences():
    a = arm()
    q = np.array([.2, 1.2, 1.3, .5, .1, -.9])
    frames, origins = a._frames(q)
    jacobian = a._jacobian(frames, origins)
    for i, dq in enumerate(np.eye(6) * 1e-6):
        positive, p = a._frames(q + dq)
        negative, n = a._frames(q - dq)
        spin = Rotation.from_matrix(positive[-1] @ negative[-1].T).as_rotvec()
        estimate = np.concatenate((p[-1] - n[-1], spin)) / 2e-6
        np.testing.assert_allclose(jacobian[:, i], estimate, atol=1e-8)


def test_unreachable_target_stays_bounded():
    a = arm()
    ok, error, result = a.solve_ik_link6_base(np.ones(3) * 100., np.eye(3), np.zeros(6), max_iters=24)
    assert not ok and error > 1.
    assert np.all((a.qmin <= result) & (result <= a.qmax))
