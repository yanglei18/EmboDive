"""Only compiler artifacts may be reused between fresh simulator workers."""
import os
from pathlib import Path

import pytest

from embodive.simulation.runtime import _scratch_directory


@pytest.mark.parametrize("value", [None, ""])
def test_implicit_cache_remains_ephemeral(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    else:
        monkeypatch.setenv("NUMBA_CACHE_DIR", value)
    before = Path.cwd()
    with _scratch_directory() as scratch:
        assert os.environ["NUMBA_CACHE_DIR"] == scratch
        assert Path.cwd() == Path(scratch).resolve()
    assert os.environ.get("NUMBA_CACHE_DIR") == value
    assert not Path(scratch).exists() and Path.cwd() == before


def test_explicit_cache_survives_worker_exit(monkeypatch, tmp_path):
    cache = tmp_path / "compiler"
    cache.mkdir(mode=0o700)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(cache))
    before = Path.cwd()
    with pytest.raises(RuntimeError, match="worker stopped"):
        with _scratch_directory() as first:
            Path("config.yaml").touch()
            (Path(os.environ["NUMBA_CACHE_DIR"]) / "sentinel").touch()
            raise RuntimeError("worker stopped")
    assert Path.cwd() == before and not Path(first).exists()
    with _scratch_directory() as second:
        assert second != first and not Path("config.yaml").exists()
        assert (Path(os.environ["NUMBA_CACHE_DIR"]) / "sentinel").is_file()
    assert os.environ["NUMBA_CACHE_DIR"] == str(cache)


@pytest.mark.parametrize("kind", ["missing", "relative", "symlink", "shared"])
def test_untrusted_cache_rejected_before_chdir(monkeypatch, tmp_path, kind):
    cache = tmp_path / "cache"
    if kind == "relative":
        cache = Path("relative")
    elif kind == "symlink":
        cache.symlink_to(tmp_path, target_is_directory=True)
    elif kind == "shared":
        cache.mkdir()
        cache.chmod(0o777)
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(cache))
    before = Path.cwd()
    with pytest.raises(ValueError, match="NUMBA_CACHE_DIR"):
        with _scratch_directory():
            pytest.fail("untrusted cache was accepted")
    assert Path.cwd() == before
