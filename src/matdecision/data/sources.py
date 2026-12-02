"""Source-specific schemas and grouping implementations, outside the prepare CLI."""

from pymatgen.core import Composition, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from matdecision.core.interfaces import SourceImporter, ImportResult
from matdecision.core.config import task_adapter
from matdecision.data.contracts import gap_bin
from matdecision.io import digest


class MatbenchImporter(SourceImporter):
    supports_official_splits = True

    def load(self, raw, task):
        rows = []
        width = len(str(len(raw["data"])))
        prefix = task["source_dataset"].replace("matbench", "mb").replace("_", "-")
        adapter = task_adapter(task)
        for i, entry in enumerate(raw["data"]):
            item = dict(zip(raw["columns"], entry, strict=True))
            key = f"{prefix}-{i + 1:0{width}d}"
            label = item[task["source_target"]]
            label = int(label) if type(label) is bool else label
            adapter.validate_label(label)
            field = "structure" if "structure" in item else "composition"
            rows.append(dict(id=key, label=label, **{field: item[field]}))
        return ImportResult(rows, [])


class JarvisSnapshotImporter(SourceImporter):
    def load(self, raw, task):
        rows, excluded = [], []
        transforms = {"gap_bins": lambda b: b, "zero_gap": lambda b: int(b != 0)}
        name = task["label_transform"]
        if name not in transforms:
            raise ValueError(f"Unknown snapshot label transform: {name}")
        for item in raw:
            key = item["jid"]
            b = gap_bin(item.get(task["source_target"]))
            if b is None:
                excluded.append({"id": key, "reason": "missing_or_invalid_target"})
                continue
            atoms = item["atoms"]
            structure = Structure(
                atoms["lattice_mat"],
                atoms["elements"],
                atoms["coords"],
                coords_are_cartesian=atoms.get("cartesian", False),
            )
            rows.append(
                dict(id=key, label=transforms[name](b), structure=structure.as_dict())
            )
        return ImportResult(rows, excluded)


def composition_groups(rows):
    for row in rows:
        composition = (
            Structure.from_dict(row["structure"]).composition
            if "structure" in row
            else Composition(row["composition"])
        )
        row["group"] = composition.reduced_formula


def structure_groups(rows):
    if any("structure" not in row for row in rows):
        raise ValueError("Structure matching requires structures")
    structures = [Structure.from_dict(row["structure"]) for row in rows]
    owner = {id(s): row for s, row in zip(structures, rows)}
    matcher = StructureMatcher(
        ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True
    )
    for group in matcher.group_structures(structures):
        key = digest(sorted(owner[id(s)]["id"] for s in group))
        for structure in group:
            owner[id(structure)]["group"] = key
