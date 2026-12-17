"""Initialize LIBERO only inside a dedicated offline process."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types


def no_connections(event, args):
    if event == "socket.connect":
        raise RuntimeError("Network access is disabled in the simulation worker")


def check_renderer():
    if os.environ["MUJOCO_GL"] == "cgl":
        return "CGL"
    from OpenGL import GL

    renderer = GL.glGetString(GL.GL_RENDERER).decode()
    if "llvmpipe" not in renderer.lower() or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Expected CPU OSMesa with llvmpipe")
    return renderer


def configure_backend(portable):
    """Set native library limits before importing NumPy, OpenCV or MuJoCo."""
    if sys.platform != "linux" and not (portable and sys.platform == "darwin"):
        raise RuntimeError("Strict v6 requires Linux with OSMesa. On macOS use --smoke or --demo.")
    backend = "cgl" if sys.platform == "darwin" else "osmesa"
    os.environ.update(
        CUDA_VISIBLE_DEVICES="", MUJOCO_GL=backend, LP_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENCV_OPENCL_RUNTIME="disabled",
    )
    if backend == "osmesa":
        os.environ.update(PYOPENGL_PLATFORM="osmesa", LIBGL_ALWAYS_SOFTWARE="1",
                          GALLIUM_DRIVER="llvmpipe")


@contextmanager
def _scratch_directory():
    # MuJoCo may write MUJOCO_LOG.TXT into the working directory.
    previous = Path.cwd()
    # A fresh worker may reuse compiled kernels, never simulator state.
    cache = os.environ.get("NUMBA_CACHE_DIR")
    if cache:
        path = Path(cache)
        if not path.is_absolute() or path.is_symlink() or not path.is_dir():
            raise ValueError("NUMBA_CACHE_DIR must be an existing absolute, non-symlink directory")
        info = path.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError("NUMBA_CACHE_DIR must be owned by the worker and writable only by its owner")
    with TemporaryDirectory(prefix="embodive-") as scratch:
        os.chdir(scratch)
        try:
            os.environ["NUMBA_CACHE_DIR"] = cache or scratch
            yield scratch
        finally:
            if cache is None:
                os.environ.pop("NUMBA_CACHE_DIR", None)
            else:
                os.environ["NUMBA_CACHE_DIR"] = cache
            os.chdir(previous)


@contextmanager
def environment(checkout: Path, *, portable: bool):
    """Process-scoped settings, like v6. Never call in the model client process."""
    configure_backend(portable)
    root = checkout.resolve(strict=True)
    base = root / "libero/libero"
    settings = types.ModuleType("robosuite.macros_private")
    settings.MUJOCO_GPU_RENDERING = False
    sys.modules[settings.__name__] = settings
    sys.dont_write_bytecode = True
    sys.addaudithook(no_connections)
    with _scratch_directory() as scratch:
        import yaml

        config = Path(scratch)
        os.environ.update(LIBERO_CONFIG_PATH=scratch, MPLCONFIGDIR=scratch)
        paths = dict(benchmark_root=base, bddl_files=base / "bddl_files",
                     init_states=base / "init_files", assets=base / "assets", datasets=config)
        (config / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))
        import cv2
        import mujoco

        cv2.setNumThreads(1)
        ctx = mujoco.GLContext(32, 32)
        try:
            ctx.make_current()
            renderer = check_renderer()
        finally:
            ctx.free()
        # Resolve only the expected LIBERO namespace. Never add the data root to sys.path.
        pkg = types.ModuleType("libero")
        pkg.__path__ = [str(root / "libero")]
        sys.modules["libero"] = pkg
        from libero.libero.envs.env_wrapper import ControlEnv

        location = Path(sys.modules[ControlEnv.__module__].__file__).resolve()
        if not location.is_relative_to(base):
            raise RuntimeError("Unexpected LIBERO module location")
        yield ControlEnv, renderer
