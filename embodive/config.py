"""Small, explicit configuration surface. The control protocol stays fixed."""
from dataclasses import dataclass
from pathlib import Path
import math
import yaml

from . import MODEL


@dataclass(frozen=True)
class Settings:
    data_root: Path
    calibration: Path
    output_root: Path
    model: str
    timeout: float


def load_config(path=None, *, data_root=None, calibration=None, output_root=None):
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(settings, dict) or settings.keys() - {"paths", "model", "protocol"}:
        raise ValueError("Expected paths, model and protocol settings")
    if settings.get("protocol", "pro-v6") != "pro-v6":
        raise ValueError("Only pro-v6 is supported")
    paths = settings.get("paths", {})
    model = settings.get("model", {})
    if not isinstance(paths, dict) or paths.keys() - {"data_root", "output_root", "calibration"}:
        raise ValueError("Invalid paths configuration")
    if not isinstance(model, dict) or model.keys() - {"name", "timeout_s"}:
        raise ValueError("Only name and timeout_s belong in model settings")
    name = model.get("name", MODEL)
    timeout = float(model.get("timeout_s", 45))
    if not isinstance(name, str) or not name.strip() or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a model name and a positive timeout")
    root = Path(data_root or paths.get("data_root", "data")).resolve()
    bank = Path(calibration or paths.get("calibration") or root / "calibration.npz")
    out = Path(output_root or paths.get("output_root", "outputs"))
    return Settings(root, bank.resolve(), out.resolve(), name, timeout)
