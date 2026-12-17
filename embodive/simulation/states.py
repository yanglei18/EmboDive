"""Read the numerical subset of LIBERO init archives without importing torch."""
import codecs
import pickle
import zipfile

import numpy as np


class _NumpyReader(pickle.Unpickler):
    """Only allow the numeric array constructors used by the upstream archives."""
    def find_class(self, module: str, name: str) -> object:
        allowed = {("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype,
                   ("_codecs", "encode"): codecs.encode}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError((module, name))
        return allowed[module, name]


def states(path):
    with zipfile.ZipFile(path) as z:
        with z.open("archive/data.pkl") as f:
            a = _NumpyReader(f).load()
    if not isinstance(a,np.ndarray) or a.ndim!=2 or len(a)!=50 or not np.isfinite(a).all():
        raise ValueError(f"Invalid initial states: {path} {np.shape(a)}")
    return a


def proprio(obs):
    return (obs["robot0_eef_pos"].copy(),obs["robot0_eef_quat"].copy(),
            float(np.ptp(obs["robot0_gripper_qpos"])))
