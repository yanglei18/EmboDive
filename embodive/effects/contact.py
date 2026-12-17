"""Feedback for low drawer handles. Keep other contact skills unchanged."""
import numpy as np
from scipy.spatial.transform import Rotation

from embodive.control import DOWN
from embodive.control import articulate as base


def _front_visible(frame, face, side, z, travel, width):
    """Look for a broad horizontal edge at the predicted displaced front."""
    if frame is None:
        return False
    _, depth, camera_z, f, shift = frame
    h, w = depth.shape
    # The top of the lower drawer front is approximately half a drawer pitch
    # above its handle. Count lateral coverage, so a narrow object cannot vote
    # for the whole front. Reject high clutter and the table by depth.
    rows, cols = np.nonzero((camera_z-depth > z+.012) & (camera_z-depth < z+.046))
    scale = depth[rows, cols] / (h*f)
    x = (rows+.5-h/2)*scale + shift[0] - face[0]
    y = ((cols+.5-w/2)*scale + shift[1] - face[1])*side[1]
    near = np.abs(y-travel) < .035
    coverage, _, _ = np.histogram2d(x[near], y[near]-travel, bins=(12, 7),
                                    range=((-width*.4, width*.4), (-.035, .035)))
    return bool(np.any((coverage >= 2).sum(axis=0) >= 9))


def _low_drawer(c):
    cabinet = base.get(c, "cabinet")
    if not cabinet:
        return False
    table = c.scene.table
    center = cabinet["xy"]
    side = np.array([0., -np.sign(center[1])])
    face = center + side*(cabinet["size"][1]/2)
    handle = face + side*.032
    z = table + cabinet["height"] - .172
    c.event("drawer_geometry", cabinet=cabinet, handle=handle, z=z)
    c.rot = Rotation.from_rotvec([-side[1]*np.pi/2, 0., 0.])*DOWN
    c.move("position", handle+side*.113, table+.233)
    c.move("align", handle+side*.10, z)
    excess = float(c.ee[0][2]-z)
    corrected = excess > .025 and c.remaining() >= 155
    if corrected:
        # Elevate the wrist while keeping the fingertips at handle height.
        c.effect("correction", reason="low_handle_vertical_stall", excess=excess)
        c.rot = Rotation.from_rotvec([-side[1]*(np.pi/2-.45), 0., 0.])*DOWN
        c.move("incline", handle+side*.070, z+.032, speed=.024, hold=12)
    c.move("engage", handle, z, eps=.004, speed=.023)
    error = float(np.linalg.norm(c.ee[0]-np.r_[handle, z]))
    travel = 0.
    coupled = False
    if error < .021:
        c.move("pinch", handle, z, True, hold=12)
        start = np.array(c.ee[0][:2])
        jaw = float(c.ee[2])
        if .007 < jaw < .032:
            c.move("pull", handle+side*.168, z, True, speed=.024, grip=True)
            travel = float((c.ee[0][:2]-start) @ side)
            coupled = travel >= .135 and abs(float(c.ee[2])-jaw) < .005
    # Release in place. A missed handle must not cause a blind sweep.
    c.move("release", c.ee[0][:2], c.ee[0][2], hold=10)
    c.move("retract", c.ee[0][:2]+side*.060, z+.074)
    c.rot = DOWN
    clear = handle+side*.16
    if corrected and coupled:
        clear = clear + np.array([-.20 if center[0] >= 0 else .20, 0.])
    c.move("clear", clear, table+.315, hold=28)
    visible = None
    if corrected and coupled and c.remaining() >= 16:
        visible = _front_visible(c.observe(tuple(face+side*travel), 1.25),
                                 face, side, z, travel, cabinet["size"][0])
    c.effect("drawer_pull", engage_error=error, travel=travel,
             coupled=coupled, front_visible=visible)
    c.drawer_open = coupled and visible is not False
    return c.drawer_open


def interact(c, op, item, dst):
    if op == "OPEN" and item == "bottom drawer":
        return _low_drawer(c)
    return base.interact(c, op, item, dst)
