"""Reconstruct and fingerprint the ten layout-0 reference crops."""
from hashlib import sha256
from pathlib import Path

FILE_HASH = "7f19391c5217b7c4834d0087b6a0a34fc96e8394169be540cbb00123e903712a"
ARRAYS = {
    "names": ("<U17", (10,), "f7a487fbab76670e83c53350fe1e8a28548e9321325ffe796292649eddd40204"),
    "patches": ("|u1", (10, 14, 14, 3), "c937bf286859e72b12e3b66e739752f171a1be17a4b3a4bda82209d90546cc91"),
    "sizes": ("<f8", (10, 3), "5537ecd8c577cc3d0d6a94a383aaa8f4f7e4fc1015fdd595a426cffa99d0d2e8"),
}


def verify_calibration(path: Path, *, strict=True):
    import numpy as np

    matched = True
    with np.load(path, allow_pickle=False) as bank:
        for key, (dtype, shape, digest) in ARRAYS.items():
            value = bank[key]
            if value.shape != shape or value.dtype.str != dtype:
                raise ValueError(f"Unexpected calibration array: {key}")
            if key != "names" and not np.isfinite(value).all():
                raise ValueError(f"Non-finite calibration values: {key}")
            if sha256(value.tobytes()).hexdigest() != digest:
                matched = False
                if strict:
                    raise ValueError(f"Calibration differs from v6 ({key}). Use --smoke for diagnosis.")
    return matched


def proposals(cam):
    import cv2
    import numpy as np
    from .sensor import capture, components

    rgb,xyz=capture(cam)
    found=[]
    basket=None
    for pos,size,color,(x,y,w,h) in components(rgb,xyz):
        if min(size[:2]) > .12:
            basket=pos
        elif min(size[:2]) > .022:
            # Canonical object appearance, independent of location in the camera image.
            patch=rgb[y:y+h,x:x+w]
            canonical=cv2.resize(patch,(14,14),interpolation=cv2.INTER_AREA)
            found.append((pos,size,canonical))
    if basket is None:
        raise ValueError("missing basket")
    return found,basket


def generate(base: Path, dest: Path, control_env):
    import numpy as np
    from types import SimpleNamespace
    from ..simulation.states import states
    from .camera import Camera

    folder = base / "libero/libero"
    tasks = sorted((folder / "bddl_files/libero_object").glob("*.bddl"))
    if len(tasks) != 10:
        raise ValueError("Expected exactly ten Base LIBERO-Object tasks")
    names, patches, sizes = [], [], []
    for task in tasks:
        name = task.stem.removeprefix("pick_up_the_").removesuffix("_and_place_it_in_the_basket")
        init = folder / "init_files/libero_object" / (task.stem + ".pruned_init")
        env = control_env(bddl_file_name=str(task), use_camera_obs=False,
                          has_offscreen_renderer=False, hard_reset=False, control_freq=20)
        camera = None
        try:
            start = states(init)[0]
            np.random.seed(2026)
            env.seed(2026)
            env.reset()
            env.set_init_state(start)
            for _ in range(10):
                obs, *_ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
            # The annotation is used here only, never during a Pro episode.
            reference = obs[name + "_1_pos"][:2]
            camera = Camera(SimpleNamespace(env=env), 840, 560)
            items, _ = proposals(camera)
            pos, size, patch = min(items, key=lambda item: np.linalg.norm(item[0][:2] - reference))
            if np.linalg.norm(pos[:2] - reference) >= .018:
                raise ValueError(f"Missing calibration target: {name}")
            names.append(name)
            patches.append(patch)
            sizes.append(size)
        finally:
            if camera is not None:
                camera.close()
            env.close()

    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        np.savez(stream, patches=patches, sizes=sizes, names=names)
    return verify_calibration(dest, strict=False)
