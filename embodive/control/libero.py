"""Shared single-arm grounding, preview and effect-aware skill execution."""
import numpy as np

from . import Frame, servo
from .policy import noun
from .transfer import extend, ground, preserve
from ..effects.controller import EffectController, EffectTransfer
from ..perception import vision


def uses_bowl_transfer(text):
    text = text.lower()
    return all(word in text for word in ("bowl", "plate", " and "))


def scan(frame, specialized):
    if specialized:
        visual = extend(*frame)
        points = [o["xy"] for o in visual["items"] if o["name"] == "bowl"]
    else:
        visual = vision.Scene(lambda *_: frame)
        visual.scan()
        points = [p["xy"] for p in visual.objects if p["name"] not in ("cabinet", "basket", "rack")]
    center = np.mean(np.unique(np.round(points, 4), axis=0), axis=0) if points else np.zeros(2)
    return visual, np.clip(center, -.28, .28), len(points)


def focus(visual, specialized, source):
    if not source:
        return None
    if specialized:
        pick = ground(visual, "PLACE|" + source + "|ON|plate") if "bowl" in source else None
        return pick["bowl"]["xy"] if pick else None
    obj = visual.find(noun(source))
    return obj["xy"] if obj else None


def preview(ee, xy, height, targeted):
    cmd = servo(Frame(ee[0], ee[1], {}, np.zeros(3)), np.r_[xy, height], False, .036)
    cmd[2] = max(0., cmd[2])
    return ("preview_target" if targeted else "preview_center", cmd)


class LiberoSkills:
    """Run the same controller on a captured frame or the Plus camera feed."""

    def __init__(self, text, specialized, visual, ee, step, observe, monitor):
        self.text, self.specialized, self.visual = text, specialized, visual
        self.ee, self.step, self.observe, self.monitor = ee, step, observe, monitor
        self.controller = self.plan = self.repair = None

    def execute(self, reply):
        visual = self.visual
        if self.specialized:
            self.plan, self.repair = preserve(self.text, reply)
            cached = [visual]

            def read_view(shift):
                return cached.pop() if cached else extend(*self.observe(shift))

            self.controller = EffectTransfer(self.ee, self.step, read_view, self.monitor)
            return self.controller.execute(self.plan) if "|" in self.plan else "no_plan"

        ctl = self.controller = EffectController(self.ee, self.step, self.observe, self.monitor)
        ctl.use_initial_view(visual)
        return ctl.run(self.text, reply)
