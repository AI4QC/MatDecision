"""Optimizer and schedule policies are replaceable independently of the loop."""

from matdecision.core.config import ensure_builtins
from matdecision.core.registry import OPTIMIZERS, SCHEDULES


def make_optimizer(model, settings):
    ensure_builtins()
    groups = model.parameter_groups(settings)
    found = [id(p) for group in groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError(
            "Optimizer groups must cover every trainable parameter exactly once"
        )
    for group in groups:
        group.setdefault("base_lr", group.get("lr", settings.get("lr", 2e-5)))
    return OPTIMIZERS.create(settings.get("optimizer", "adamw"), groups, settings)


class WarmupConstant:
    def __init__(self, optimizer, total_steps, settings):
        self.optimizer = optimizer
        self.warmup = int(total_steps * settings.get("warmup_ratio", 0.05))

    def step(self, step):
        factor = min(1.0, (step + 1) / max(1, self.warmup))
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor


def make_schedule(optimizer, total_steps, settings):
    ensure_builtins()
    schedule = SCHEDULES.create(
        settings.get("schedule", "warmup_constant"), optimizer, total_steps, settings
    )
    if not callable(getattr(schedule, "step", None)):
        raise TypeError("Schedule must implement step(index)")
    return schedule


def component_parameter_groups(model, settings, rates):
    """Optional helper for composite models; the engine never interprets prefixes."""
    result = []
    buckets = {prefix: [] for prefix in rates}
    buckets[""] = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            matches = [prefix for prefix in rates if name.startswith(prefix)]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous learning-rate ownership: {name}")
            buckets[matches[0] if matches else ""].append(parameter)
    for prefix, parameters in buckets.items():
        if parameters:
            key = rates.get(prefix, "connector_lr")
            rate = settings.get(key, settings.get("lr", 2e-5))
            result.append(dict(params=parameters, lr=rate, base_lr=rate))
    return result
