"""Project only calibrated RGB-D pixels into the work plane, without segmentation IDs."""
from __future__ import annotations

import cv2
import mujoco as mj
import numpy as np


def capture(cam):
    top = mj.MjvCamera()
    top.lookat[:] = [-.015, 0., 0.]
    top.distance, top.elevation, top.azimuth = 1.02, -90, 180
    reader = cam.renderer
    reader.update_scene(cam.data, camera=top, scene_option=cam.opt)
    rgb = reader.render().copy()
    reader.enable_depth_rendering()
    try:
        depth = reader.render().copy()
    finally:
        reader.disable_depth_rendering()
    h,w = depth.shape
    # Broadcast pixel axes instead of allocating two full index images per frame.
    v,u = np.ogrid[:h, :w]
    x = top.lookat[0] + (v+.5-h/2)*depth/(h*cam.f)
    y = top.lookat[1] + (u+.5-w/2)*depth/(h*cam.f)
    return rgb, np.stack((x,y,top.distance-depth),axis=-1)


def components(rgb, xyz):
    x,y,z = xyz.transpose(2,0,1)
    valid = (z>.005) & (z<.165) & (abs(x)<.27) & (abs(y)<.38)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8))
    result = []
    for i in range(1,count):
        if stats[i,-1]<100:
            continue
        # A connected component lies wholly inside its bounding rectangle.
        # Keep the original raster order for both the percentiles and RGB mean.
        left, top, width, height = stats[i,:4]
        roi = np.s_[top:top+height, left:left+width]
        mask = labels[roi] == i
        pts = xyz[roi][mask]
        lo, hi = np.percentile(pts, [1,99],axis=0)
        center = (lo+hi)/2
        center[2] = hi[2]/2
        result.append((center, np.r_[hi[:2]-lo[:2],hi[2]],
                      rgb[roi][mask].mean(axis=0),stats[i,:4]))
    return result
