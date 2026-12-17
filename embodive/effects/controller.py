"""Physical outcome checks for the streamed policy. No simulator or scoring API."""
import numpy as np

from embodive.control.policy import Controller
from embodive.perception import vision
from embodive.effects.contact import interact
from embodive.effects.delivery import check_delivery
from embodive.control.transfer import Transfer, ProgressError


class _Retry(Exception):
    """Return to the existing bounded search with a fresh observation."""


def upper_grasp(source, table, target, ee):
    """When a tall object blocks descent, use a reachable upper contact band."""
    if source["name"] not in (*vision.LABELS, "moka pot", "bottle"):
        return None
    h = source["height"]
    residual = ee[0] - target
    # Do not close on an obstruction above the object, or off its footprint.
    if (h < .105 or not .016 < residual[2] < .060 or ee[2] < .067 or
            np.linalg.norm(residual[:2]) > .023 or ee[0][2] > table + h - .006):
        return None
    return float(ee[0][2] - .002)


class Feedback:
    def _connect(self, monitor):
        self.monitor = monitor
        self.effect = monitor.log
        self.remaining = monitor.remaining
        forward = self.step

        def measured(phase, command):
            ee = forward(phase, command)
            monitor.update(phase, ee)
            return ee
        self.step = measured

    def _grip(self, phase):
        self.effect("jaw_check", phase=phase, aperture=float(self.ee[2]),
                    above_table=float(self.ee[0][2]-self.monitor.table))


class EffectController(Feedback, Controller):
    def __init__(self, ee, step, observe, monitor):
        super().__init__(ee, step, observe)
        self._connect(monitor)
        self.relocate = None

    def interact(self, op, item, dst):
        return interact(self, op, item, dst)

    def transfer(self, src, rel, dst, idx, total):
        self.relocate = None
        return super().transfer(src, rel, dst, idx, total)

    def locate(self, name, used=()):
        # An extra attempt must remain tied to the observed misplaced item.
        if self.relocate is not None and name == self.relocate[0]:
            anchor = self.relocate[1]
            found = self.scene.find(name, avoid=used, anchor=anchor)
            if found is None or np.linalg.norm(found["xy"]-anchor) > .045:
                return None
            return found
        return super().locate(name, used)

    def grasp_place(self, source, destination, relation, offset, attempt):
        self.monitor.begin(source, self.scene.table)
        self.adjust = 0.
        self.close_width = float(self.ee[2])
        self.near = False
        self.suspect = False
        self.destination_name = destination["name"]
        self.verified_release = False
        try:
            status = super().grasp_place(source, destination, relation, offset, attempt)
            if status != "released":
                return status
            # Reobserve only a risky release with time to act on the result.
            # Do not certify success from an open gripper or an empty source.
            supported = ((relation, self.destination_name) == ("IN", "basket")
                         and source["name"] in vision.LABELS and source.get("score", 1.) <= .72) or (
                         (relation, self.destination_name, source["name"]) == ("ON", "plate", "bowl"))
            if (not attempt and self.remaining() >= 130 and supported and
                    (self.suspect or not self.verified_release)):
                # Clear the support before inspecting it. A top-down view
                # through the wrist cannot establish whether the item landed.
                center = destination["xy"]
                toward = np.array([-.20, 0.]) - center
                away = center + .215*toward/max(.001, np.linalg.norm(toward))
                if not super().move("inspect_release", away, max(self.ee[0][2], self.scene.table+.28),
                                    speed=.049, eps=.015):
                    self.effect("delivery_check", state="unknown", reason="blocked_view")
                    return status
                frame = self.observe()
                verdict = check_delivery(frame, self.scene.table, source, destination,
                                         relation, destination["xy"]+offset, self.ee[0])
                self.effect("delivery_check", **verdict)
                if verdict["state"] == "misplaced" and self.remaining() >= 85:
                    self.relocate = source["name"], np.asarray(verdict["xy"])
                    self.effect("correction", reason="misplaced", new_xy=self.relocate[1])
                    return "misplaced"
            return status
        except _Retry as error:
            self.effect("interrupted", reason=str(error))
            return str(error)
        finally:
            self.monitor.end()

    def move(self, phase, xy, z, closed=False, eps=.009, speed=.045, hold=0, grip=False):
        source = self.monitor.source
        if source is None:
            return super().move(phase, xy, z, closed, eps, speed, hold, grip)
        if phase in ("close", "lower", "open"):
            z += self.adjust
        if phase in ("lower", "open") and self.monitor.state == "retained":
            # Surface remains in place. An empty jaw can be safely retracted.
            # A loaded jaw is ambiguous; never drop it to start another pick.
            self.suspect = True
            if self.ee[2] < .003:
                self.effect("correction", reason="retained_empty_jaw")
                raise _Retry("retained_empty_jaw")
        ok = super().move(phase, xy, z, closed, eps, speed, hold, grip)
        if phase in ("close", "lift", "carry"):
            self._grip(phase)
        if phase == "descend" and not ok:
            adjusted = upper_grasp(source, self.scene.table, np.r_[xy,z], self.ee)
            if adjusted is not None:
                self.adjust = adjusted-z
                self.suspect = True
                self.effect("correction", reason="upper_contact", dz=self.adjust)
                # The next lift must still pass the measured aperture test.
                return True
        if phase == "lift" and ok:
            self.suspect |= bool(self.ee[2] < .0035 or
                                 abs(self.ee[2] - self.close_width) > .007)
        if phase == "close":
            self.close_width = float(self.ee[2])
        if phase == "lower":
            error = self.ee[0]-np.r_[xy,z]
            if self.ee[2] < .0023:
                self.effect("correction", reason="slipped_during_lower")
                raise _Retry("slipped_during_lower")
            lateral = float(np.linalg.norm(error[:2]))
            self.effect("lower_check", residual=error, jaw=self.ee[2], reached=bool(ok))
            if not ok:
                self.suspect = True
                # A contacted surface can be higher than the nominal drop.
                # Only translate after lifting off it and checking the grip.
                if lateral > .021 and self.remaining() >= 35:
                    self.effect("correction", reason="recenter", xy_error=lateral)
                    here = self.ee[0].copy()
                    safe = here[2]+.036
                    for name, point, height in (("unload", here[:2], safe),
                                                ("recenter", xy, safe),
                                                ("reseat", xy, max(z, here[2]-.012))):
                        if not super().move(name, point, height, True, speed=.026, grip=True):
                            if self.ee[2] < .0023:
                                raise _Retry("slip_during_recenter")
                            break
                    error = self.ee[0]-np.r_[xy,z]
                    lateral = float(np.linalg.norm(error[:2]))
                    self.effect("recenter_check", xy_error=lateral)
                    if self.ee[2] < .0023:
                        raise _Retry("slip_during_recenter")
                if lateral > .032 or abs(self.ee[0][2]-z) > .135:
                    raise _Blocked("outside_release_region")
                # Release at measured support instead of pushing down further.
                self.adjust += float(self.ee[0][2]-z)
            self.near = lateral < .015 and abs(error[2]) < .025
        if phase == "open":
            if self.ee[2] < .055:
                self.effect("correction", reason="jaw_not_open", width=self.ee[2])
                super().move("unclamp", self.ee[0][:2], self.ee[0][2], hold=6)
                if self.ee[2] < .055:
                    raise _Blocked("release_obstructed")
            self.verified_release = self.near and self.ee[2] > .072
            self.effect("open_check", aperture=self.ee[2], pose_near=self.near)
        return ok

    def run(self, text, raw):
        try:
            return super().run(text, raw)
        except _Blocked as exc:
            self.effect("blocked", reason=str(exc))
            return "release_blocked"


class _Blocked(Exception):
    pass


class EffectTransfer(Feedback, Transfer):
    """Rim grasps need a much smaller aperture than a packaged object."""
    def __init__(self, ee, step, observe, monitor):
        super().__init__(ee, step, observe)
        self._connect(monitor)

    def move(self, phase, xy, z, closed, speed, eps):
        start_z = float(self.ee[0][2])
        if phase == "approach":
            pick = self.path[-1]
            bowl = pick["bowl"]
            source = dict(bowl, height=bowl["rim"]-pick["plane"])
            self.monitor.begin(source, pick["plane"])
            self.raised = False
            self.lift_verified = False
        if (phase == "lower" and self.raised and self.lift_verified and
                start_z-z > .24 and .0025 <= self.ee[2] < .016):
            # Only recover time added by an earlier obstacle clearance.
            speed = .044
        try:
            super().move(phase, xy, z, closed, speed, eps)
        except ProgressError as error:
            delta = self.ee[0]-np.r_[xy,z]
            if (str(error) == "pose_or_jaw_stalled_close" and .003 < self.ee[2] < .014
                    and np.linalg.norm(delta) < .019):
                # Verify with the normal lift rather than discarding a possible hold.
                self.effect("correction", reason="test_hold_on_lift", aperture=self.ee[2])
            elif (str(error) == "pose_or_jaw_stalled_carry" and
                  .0025 < self.ee[2] < .016 and self.remaining() >= 65 and
                  self.ee[0][2] - self.monitor.table < .302):
                # Recover a blocked horizontal carry without opening the hand.
                lifted = min(self.monitor.table+.34, max(self.ee[0][2]+.065, z+.115))
                self.effect("correction", reason="lift_over_obstruction", height=lifted)
                super().move("lift", self.ee[0][:2].copy(), lifted, True, .036, .012)
                super().move("carry", xy, lifted, True, .046, .012)
                self.raised = True
            elif (str(error) == "pose_or_jaw_stalled_lower" and
                  np.linalg.norm(delta[:2]) < .025 and abs(delta[2]) < .023):
                self.effect("correction", reason="supported_lower", residual=delta)
            else:
                raise
        if phase in ("close", "lift", "carry"):
            self._grip(phase)
        if phase == "lift":
            rise = float(self.ee[0][2])-start_z
            self.lift_verified = rise > .05 and .0025 <= self.ee[2] < .016
            self.effect("lift_check", rise=rise, narrow_hold=bool(self.lift_verified))
        if phase == "carry" and self.monitor.state == "retained" and self.ee[2] < .003:
            self.effect("correction", reason="retained_empty_jaw")
            raise ProgressError("retained_empty_jaw")
        if phase == "open":
            self.effect("open_check", aperture=self.ee[2])
            self.monitor.end()
