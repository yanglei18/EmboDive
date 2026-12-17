"""v6 fixed optics and RGB-D capture for the control and calibration cameras."""
import numpy as np
import mujoco
from mujoco import MjvCamera, MjvOption, Renderer

from ..simulation.runtime import check_renderer


class Camera:
    def __init__(self, scene, width: int = 900, height: int = 600):
        model = scene.env.sim.model._model
        self.data = scene.env.sim.data._data
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        model.vis.quality.offsamples = 2
        model.vis.headlight.ambient[:] = [.44,.45,.46]
        model.vis.headlight.diffuse[:] = [.60,.60,.60]
        self.renderer = Renderer(model, height, width)
        self.opt = MjvOption()
        self.opt.geomgroup[0] = 0
        self.cam = MjvCamera()
        self.cam.lookat[:] = [-.092, -.004, .125]
        self.cam.distance = 1.08
        self.cam.elevation = -39
        self.cam.azimuth = 152
        self.aspect = width / height
        self.f = .5 / np.tan(np.deg2rad(model.vis.global_.fovy / 2))

    def close(self) -> None:
        self.renderer.close()


def capture(cam,zref,shift=(0.,0.),distance=1.25):
    eye=mujoco.MjvCamera()
    eye.lookat[:]=[*shift,zref]
    eye.distance,eye.elevation,eye.azimuth=distance,-90,180
    r=cam.renderer
    r.update_scene(cam.data,camera=eye,scene_option=cam.opt)
    rgb=r.render().copy()
    r.enable_depth_rendering()
    try:
        depth=r.render().copy()
    finally:
        r.disable_depth_rendering()
    check_renderer()
    return rgb,depth,zref+distance,cam.f,np.asarray(shift,dtype=float)
