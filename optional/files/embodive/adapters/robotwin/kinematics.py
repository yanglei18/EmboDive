"""Six-axis arm geometry from the official ALOHA-AgileX URDF.

The controller works in each arm's own base frame. The pinch point, servo
bounds and numerical tolerances are the rt1 control calibration, independent
of the URDF's visual origin and nominal joint limits.
"""
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


URDF_SHA256 = "097c59fb19a7b482249c6097df8319586ea7cfd268c015516f103b289a7e761a"
PINCH_M = 0.142
# In the gripper frame +Z is approach, -Y is positive finger motion.
_TOOL_AXES = np.eye(3)[:, ::-1] * [1., -1., 1.]
_POSTURES = ((1.15, 1.35, .65), (.8, 1.05, .85), (1.55, 1.65, .30))


def tcp_to_link6_pose(point, attitude):
    return point - PINCH_M * attitude[:, 2], attitude @ _TOOL_AXES


def _chain(model, prefix):
    out = []
    for i in range(1, 7):
        node = model.find(f"joint[@name='{prefix}_joint{i}']")
        origin = node.find("origin")
        out.append([np.fromstring(s, sep=" ") for s in
                    (origin.get("xyz"), origin.get("rpy"), node.find("axis").get("xyz"))])
    return np.asarray(out)


def _initial_guesses(current, goal, rotation):
    yield current
    azimuth = np.clip(np.arctan2(goal[1], goal[0]), -2.6, 2.6)
    # Signed wrist roll about the approach axis using the arm's +Y as zero.
    y, z = rotation[1, 1:]
    roll = np.clip(np.arctan2(-z, y), -3., 3.) if np.hypot(y, z) > 1e-4 else 0.
    for posture in _POSTURES:
        yield np.array([azimuth, *posture, 0., roll])
    if abs(roll) > .5:
        yield np.array([azimuth, *_POSTURES[0], 0., 0.])


class ArmGeometry:
    qmin = np.array([-2.9, -.15, -.15, -1.8, -1.57, -3.14])
    qmax = np.array([2.9, 3.2, 3.1, 1.8, 1.57, 3.14])

    @classmethod
    def from_urdf(cls, path):
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != URDF_SHA256:
            raise ValueError("Unexpected ALOHA-AgileX URDF SHA-256")
        model = ElementTree.fromstring(raw)
        left = _chain(model, "fl")
        if not np.array_equal(left, _chain(model, "fr")):
            raise ValueError("Expected identical left/right serial chains")
        return cls(left)

    def __init__(self, chain):
        self.offsets, angles, self.axes = chain.transpose(1, 0, 2)
        self.mounts = Rotation.from_euler("xyz", angles).as_matrix()
        self.identity = np.eye(6)

    def _frames(self, q):
        # Fixed URDF joint frames precede the revolute transformations.
        steps = self.mounts @ Rotation.from_rotvec(self.axes * np.asarray(q)[:, None]).as_matrix()
        frames = np.empty((7, 3, 3))
        frames[0] = self.identity[:3, :3]
        for i in range(6):
            frames[i + 1] = frames[i] @ steps[i]
        shifts = (frames[:-1] @ self.offsets[..., None])[..., 0]
        return frames[1:], shifts.cumsum(axis=0)

    def fk_tcp_base(self, q):
        frame, origin = self._frames(q)
        return origin[-1] + PINCH_M * frame[-1, :, 0], frame[-1] @ _TOOL_AXES

    def _jacobian(self, frames, origins):
        axes = (frames @ self.axes[..., None])[..., 0]
        # Angular unit axes and moments at the last joint form the spatial Jacobian.
        return np.column_stack((np.cross(axes, origins[-1] - origins), axes)).T

    def solve_ik_link6_base(self, target, attitude, current, *, max_iters):
        """Bounded damped least squares with the same rt1 seed and stopping policy."""
        best = None
        for guess in _initial_guesses(current, target, attitude):
            q = np.clip(guess, self.qmin, self.qmax)
            for step in range(max_iters + 1):
                frames, origins = self._frames(q)
                delta = target - origins[-1]
                spin = Rotation.from_matrix(attitude @ frames[-1].T).as_rotvec()
                distance = float(np.linalg.norm(delta))
                angle = float(np.linalg.norm(spin))
                if step == max_iters:
                    break
                if distance < .0012 and angle < .018:
                    return True, distance, q
                J = self._jacobian(frames, origins)
                damping = .012 if distance < .025 else .035
                normal = J.T @ J + damping**2 * self.identity
                gradient = J.T @ np.concatenate((delta, .45 * spin))
                change = np.linalg.solve(normal, gradient)
                q = np.clip(q + np.clip(change, -.40, .40), self.qmin, self.qmax)
            valid = distance < .012 and angle < .22
            if valid and distance < .003:
                return True, distance, q
            rank = (not valid, distance)
            if best is None or rank < best[0]:
                best = rank, (valid, distance, q)
        return best[1]
