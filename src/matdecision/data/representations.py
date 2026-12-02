from __future__ import annotations
import numpy as np
from pymatgen.core import Composition, Structure

VERSION = "structure-text-v1"


def structure_from_row(row):
    s = Structure.from_dict(row["structure"])
    if not len(s) or not s.is_ordered:
        raise ValueError(
            "Empty or disordered structure; no silent occupancy conversion"
        )
    if (
        not np.isfinite(s.frac_coords).all()
        or not np.isfinite(s.lattice.matrix).all()
        or s.volume < 1e-8
    ):
        raise ValueError("Non-finite or singular crystal")
    if any(not 1 <= site.specie.Z <= 118 for site in s):
        raise ValueError("Unsupported element")
    return s


def composition_text(comp):
    c = Composition(comp) if isinstance(comp, str) else comp
    if not c.valid or any(v <= 0 for v in c.values()):
        raise ValueError("Invalid composition")
    return "; ".join(
        f"{el.symbol}:{amount / c.num_atoms:.8f}"
        for el, amount in sorted(c.items(), key=lambda p: p[0].Z)
    )


def _represent_material(row, mode="compact"):
    """Whitelist only structural fields. IDs, labels and source prose never enter text."""
    if mode not in {"composition", "compact", "coordinates"}:
        raise ValueError(f"Unknown representation {mode}")
    if "structure" not in row:
        if mode != "composition":
            raise ValueError(
                "Composition-only material requires composition representation"
            )
        return "Element fractions: " + composition_text(row["composition"])
    s = structure_from_row(row)
    text = "Element fractions: " + composition_text(s.composition)
    if mode == "composition":
        return text
    text += (
        f"\nLattice lengths (angstrom): {', '.join(f'{x:.6f}' for x in s.lattice.abc)}"
    )
    text += (
        f"\nLattice angles (degree): {', '.join(f'{x:.6f}' for x in s.lattice.angles)}"
    )
    text += f"\nVolume per atom (angstrom^3): {s.volume / len(s):.6f}"
    text += f"\nDensity (g/cm^3): {s.density:.6f}"
    if mode == "coordinates":
        atoms = sorted((site.specie.Z, *np.mod(site.frac_coords, 1)) for site in s)
        text += "\nFractional coordinates (atomic number, x, y, z):\n"
        text += "\n".join(f"{z} {x:.8f} {y:.8f} {v:.8f}" for z, x, y, v in atoms)
    return text


class MaterialRepresentation:
    version = VERSION

    def __init__(self, mode):
        self.mode = mode

    def __call__(self, row):
        return _represent_material(row, self.mode)


def represent(row, mode="compact"):
    """Backward-compatible functional entry point, dispatched through the registry."""
    from matdecision.core.config import representation

    return representation({"representation": mode})(row)
