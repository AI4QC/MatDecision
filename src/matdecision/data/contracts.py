from __future__ import annotations
import math
from collections import Counter
from matdecision.io import digest

PARTITIONS = ("train", "val", "cal", "test")


def gap_bin(value):
    """0, (0,1), [1,3), [3,infinity); missing is never class zero."""
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return 0 if value == 0 else 1 if value < 1 else 2 if value < 3 else 3


def validate_task(task):
    from matdecision.core.config import task_adapter

    task_adapter(task)
    return task


def validate_rows(rows, task):
    from matdecision.core.config import task_adapter

    adapter = task_adapter(task)
    if not rows:
        raise ValueError("Empty dataset")
    seen = set()
    for r in rows:
        if not isinstance(r.get("id"), str) or not r["id"] or r["id"] in seen:
            raise ValueError("Missing or duplicate material ID")
        seen.add(r["id"])
        if not isinstance(r.get("group"), str) or not r["group"]:
            raise ValueError("Each row needs an audited structure/composition group")
        y = r.get("label")
        adapter.validate_label(y)
        if ("structure" in r) == ("composition" in r):
            raise ValueError("Supply exactly one of structure or composition")
        if r.get("task_id", task["id"]) != task["id"]:
            raise ValueError("One task per run; auxiliary labels are not model inputs")
    return dict(Counter(r["label"] for r in rows))


def validate_split(rows, split):
    """Fail closed on incomplete splits or any known structure group overlap."""
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate row ID")
    owners, groups = {}, {}
    for part in PARTITIONS:
        ids = split.get(part)
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Empty/missing {part} partition")
        for key in ids:
            if key not in by_id or key in owners:
                raise ValueError(f"Unknown or overlapping split ID: {key}")
            group = by_id[key]["group"]
            if group in groups and groups[group] != part:
                raise ValueError(f"Group leakage: {group} ({groups[group]} / {part})")
            owners[key], groups[group] = part, part
    if set(owners) != set(by_id):
        raise ValueError("Split must cover dataset exactly")
    return digest({p: sorted(split[p]) for p in PARTITIONS})


def group_split(rows, seed=17, val_fraction=0.1, cal_fraction=0.1, test_fraction=0.2):
    """Custom protocol, never labelled as official Matbench/JARVIS."""
    from sklearn.model_selection import GroupShuffleSplit
    import numpy as np

    fractions = (val_fraction, cal_fraction, test_fraction)
    if any(x <= 0 for x in fractions) or sum(fractions) >= 1:
        raise ValueError("Invalid split fractions")
    remaining = np.arange(len(rows))
    out = {"protocol": "custom_group_holdout", "seed": seed}
    mass = 1.0
    for step, (name, fraction) in enumerate(
        zip(("test", "cal", "val"), reversed(fractions))
    ):
        groups = [rows[i]["group"] for i in remaining]
        a, b = next(
            GroupShuffleSplit(
                n_splits=1, test_size=fraction / mass, random_state=seed + step
            ).split(remaining, groups=groups)
        )
        out[name] = [rows[i]["id"] for i in remaining[b]]
        remaining = remaining[a]
        mass -= fraction
    out["train"] = [rows[i]["id"] for i in remaining]
    out["split_hash"] = validate_split(rows, out)
    return out
