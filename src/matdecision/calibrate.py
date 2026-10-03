"""Temperature scaling on a designated held-out calibration partition."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


def fit_temperature(logits, labels):
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=int)
    if z.ndim != 2 or not len(y) or len(y) != len(z) or not np.isfinite(z).all():
        raise ValueError("Invalid calibration data")

    def objective(log_t):
        v = z / np.exp(log_t)
        return float(np.mean(logsumexp(v, axis=1) - v[np.arange(len(y)), y]))

    result = minimize_scalar(objective, bounds=(-5, 5), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature optimization failed")
    # T=1 is a valid fallback; fitting must not make calibration NLL worse.
    return float(np.exp(result.x)) if result.fun < objective(0) else 1.0


from matdecision.core.interfaces import Calibrator


class IdentityCalibrator(Calibrator):
    def fit(self, outputs, targets):
        return None

    def transform(self, outputs):
        return np.asarray(outputs, dtype=np.float64)

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("Identity calibrator has no state")


class TemperatureCalibrator(Calibrator):
    def __init__(self):
        self.temperature = 1.0

    def fit(self, outputs, targets):
        self.temperature = fit_temperature(outputs, targets)

    def transform(self, outputs):
        return np.asarray(outputs, dtype=np.float64) / self.temperature

    def state_dict(self):
        return {"temperature": self.temperature}

    def load_state_dict(self, state):
        temperature = float(state["temperature"])
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        self.temperature = temperature


def make_calibrator(config, task, saved=None):
    from matdecision.core.config import ensure_builtins
    from matdecision.core.registry import CALIBRATORS

    ensure_builtins()
    if saved is not None:
        # Migration of the original temperature-only JSON format.
        if saved.get("format_version", 1) not in (1, 2):
            raise ValueError("Unsupported calibration format version")
        spec = saved.get("calibrator")
        if spec is None:
            spec = {
                "name": "temperature",
                "version": 1,
                "state": {"temperature": saved["temperature"]},
            }
    else:
        requested = config.get("calibration", {})
        spec = {"name": requested} if isinstance(requested, str) else dict(requested)
        spec.setdefault("name", task.default_calibrator)
    name = spec["name"]
    if spec.get("version", CALIBRATORS.version(name)) != CALIBRATORS.version(name):
        raise ValueError(f"Unsupported calibrator version for {name}")
    calibrator = CALIBRATORS.create(name, spec)
    if not isinstance(calibrator, Calibrator):
        raise TypeError("Calibrator factory must return Calibrator")
    if saved is not None:
        calibrator.load_state_dict(spec["state"])
    return name, calibrator
