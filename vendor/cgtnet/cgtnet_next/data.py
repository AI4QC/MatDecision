"""Structure parsing, deterministic PBC graphs, and pickle-free caches."""

from __future__ import annotations

import hashlib
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from pymatgen.core import Structure


class BlobReadError(IOError):
    """Raised when a compressed CIF slice cannot be read exactly."""


class StructureParseError(ValueError):
    """Raised when a CIF cannot be converted into an atomic-number graph."""


@dataclass(frozen=True)
class ParsedStructure:
    lattice: np.ndarray
    frac_coords: np.ndarray
    atomic_numbers: np.ndarray
    disordered: bool


@dataclass(frozen=True)
class NeighborGraph:
    edge_index: np.ndarray
    cell_offsets: np.ndarray
    distance: np.ndarray


@dataclass(frozen=True)
class CachedStructure:
    material_pk: int
    lattice: np.ndarray
    frac_coords: np.ndarray
    atomic_numbers: np.ndarray
    edge_index: np.ndarray
    cell_offsets: np.ndarray
    disordered: bool


def read_compressed_cif(blob_path: str | Path, offset: int, length: int) -> str:
    path = Path(blob_path)
    if offset < 0 or length <= 0:
        raise BlobReadError(f"invalid blob slice offset={offset}, length={length}")
    with path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(length)
    if len(payload) != length:
        raise BlobReadError(
            f"short read from {path}: expected {length} bytes, got {len(payload)}"
        )
    try:
        return zlib.decompress(payload).decode("utf-8")
    except (zlib.error, UnicodeDecodeError) as exc:
        raise BlobReadError(f"invalid compressed CIF at {offset}:{length}: {exc}") from exc


def parse_cif(cif: str, *, disorder: str = "skip") -> ParsedStructure:
    if disorder not in {"skip", "majority"}:
        raise ValueError("disorder must be 'skip' or 'majority'")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            structure = Structure.from_str(cif, fmt="cif")
    except Exception as exc:
        raise StructureParseError(f"CIF could not be parsed: {exc}") from exc

    was_disordered = not structure.is_ordered
    if was_disordered:
        if disorder == "skip":
            raise StructureParseError("CIF contains partial site occupancies")
        majority_species = [
            max(site.species.items(), key=lambda item: item[1])[0] for site in structure
        ]
        structure = Structure(
            structure.lattice,
            majority_species,
            structure.frac_coords,
            coords_are_cartesian=False,
        )
    try:
        atomic_numbers = np.asarray([int(species.Z) for species in structure.species], dtype=np.int16)
    except Exception as exc:
        raise StructureParseError(f"structure contains an unsupported species: {exc}") from exc
    if atomic_numbers.size == 0:
        raise StructureParseError("structure has no sites")
    return ParsedStructure(
        lattice=np.asarray(structure.lattice.matrix, dtype=np.float32),
        frac_coords=np.asarray(structure.frac_coords, dtype=np.float32),
        atomic_numbers=atomic_numbers,
        disordered=was_disordered,
    )


def build_neighbor_graph(
    structure: ParsedStructure,
    *,
    cutoff: float,
    max_neighbors: int,
) -> NeighborGraph:
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if max_neighbors <= 0:
        raise ValueError("max_neighbors must be positive")
    pymatgen_structure = Structure(
        structure.lattice,
        structure.atomic_numbers.tolist(),
        structure.frac_coords,
        coords_are_cartesian=False,
    )
    center, neighbor, offsets, distances = pymatgen_structure.get_neighbor_list(
        r=float(cutoff), numerical_tol=1e-8, exclude_self=True
    )
    center = np.asarray(center, dtype=np.int64)
    neighbor = np.asarray(neighbor, dtype=np.int64)
    offsets = np.rint(np.asarray(offsets)).astype(np.int64, copy=False)
    distances = np.asarray(distances, dtype=np.float64)

    if center.size:
        order = np.lexsort(
            (
                offsets[:, 2],
                offsets[:, 1],
                offsets[:, 0],
                neighbor,
                distances,
                center,
            )
        )
        center, neighbor, offsets, distances = (
            center[order],
            neighbor[order],
            offsets[order],
            distances[order],
        )
        keep = np.zeros(center.shape[0], dtype=bool)
        counts = np.zeros(len(structure.atomic_numbers), dtype=np.int64)
        for index, target in enumerate(center):
            if counts[target] < max_neighbors:
                keep[index] = True
                counts[target] += 1
        center, neighbor, offsets, distances = (
            center[keep],
            neighbor[keep],
            offsets[keep],
            distances[keep],
        )
    edge_index = np.stack([neighbor, center], axis=0).astype(np.int64, copy=False)
    return NeighborGraph(
        edge_index=edge_index,
        cell_offsets=offsets.astype(np.int64, copy=False),
        distance=distances.astype(np.float32, copy=False),
    )


def write_graph_cache(path: str | Path, structures: Sequence[CachedStructure]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pks: list[int] = []
    lattices: list[np.ndarray] = []
    frac_coords: list[np.ndarray] = []
    atomic_numbers: list[np.ndarray] = []
    edge_indices: list[np.ndarray] = []
    cell_offsets: list[np.ndarray] = []
    atom_ptr = [0]
    edge_ptr = [0]
    disordered: list[bool] = []
    seen: set[int] = set()
    for item in structures:
        if item.material_pk in seen:
            raise ValueError(f"duplicate material_pk {item.material_pk} in graph cache")
        seen.add(item.material_pk)
        n_atoms = int(item.atomic_numbers.shape[0])
        n_edges = int(item.edge_index.shape[1])
        if item.frac_coords.shape != (n_atoms, 3):
            raise ValueError(f"material {item.material_pk} has inconsistent atom arrays")
        if item.edge_index.shape != (2, n_edges) or item.cell_offsets.shape != (n_edges, 3):
            raise ValueError(f"material {item.material_pk} has inconsistent edge arrays")
        pks.append(int(item.material_pk))
        lattices.append(np.asarray(item.lattice, dtype=np.float32))
        frac_coords.append(np.asarray(item.frac_coords, dtype=np.float32))
        atomic_numbers.append(np.asarray(item.atomic_numbers, dtype=np.int16))
        edge_indices.append(np.asarray(item.edge_index, dtype=np.int64))
        cell_offsets.append(np.asarray(item.cell_offsets, dtype=np.int16))
        atom_ptr.append(atom_ptr[-1] + n_atoms)
        edge_ptr.append(edge_ptr[-1] + n_edges)
        disordered.append(bool(item.disordered))

    np.savez_compressed(
        output,
        material_pk=np.asarray(pks, dtype=np.int64),
        lattice=np.asarray(lattices, dtype=np.float32),
        atom_ptr=np.asarray(atom_ptr, dtype=np.int64),
        frac_coords=(
            np.concatenate(frac_coords, axis=0)
            if frac_coords
            else np.empty((0, 3), dtype=np.float32)
        ),
        atomic_numbers=(
            np.concatenate(atomic_numbers, axis=0)
            if atomic_numbers
            else np.empty((0,), dtype=np.int16)
        ),
        edge_ptr=np.asarray(edge_ptr, dtype=np.int64),
        edge_index=(
            np.concatenate(edge_indices, axis=1)
            if edge_indices
            else np.empty((2, 0), dtype=np.int64)
        ),
        cell_offsets=(
            np.concatenate(cell_offsets, axis=0)
            if cell_offsets
            else np.empty((0, 3), dtype=np.int16)
        ),
        disordered=np.asarray(disordered, dtype=bool),
    )


class GraphCache:
    """Read a compressed NumPy graph cache without object arrays or pickle."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._arrays = np.load(self.path, allow_pickle=False)
        pks = self._arrays["material_pk"].astype(np.int64, copy=False)
        if len(set(pks.tolist())) != len(pks):
            raise ValueError("graph cache contains duplicate material_pk values")
        self._index = {int(pk): index for index, pk in enumerate(pks)}

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, material_pk: int) -> bool:
        return int(material_pk) in self._index

    def __getitem__(self, material_pk: int) -> CachedStructure:
        index = self._index[int(material_pk)]
        atom_start, atom_end = self._arrays["atom_ptr"][index : index + 2]
        edge_start, edge_end = self._arrays["edge_ptr"][index : index + 2]
        return CachedStructure(
            material_pk=int(material_pk),
            lattice=self._arrays["lattice"][index].copy(),
            frac_coords=self._arrays["frac_coords"][atom_start:atom_end].copy(),
            atomic_numbers=self._arrays["atomic_numbers"][atom_start:atom_end].copy(),
            edge_index=self._arrays["edge_index"][:, edge_start:edge_end].copy(),
            cell_offsets=self._arrays["cell_offsets"][edge_start:edge_end].copy(),
            disordered=bool(self._arrays["disordered"][index]),
        )


def assign_union_chemsys_splits(
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int,
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
) -> dict[str, str]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < val_fraction < 1 - train_fraction:
        raise ValueError("val_fraction must leave a non-empty test fraction")
    systems = sorted({str(row["chemical_system"]) for row in rows})
    assignments: dict[str, str] = {}
    val_boundary = train_fraction + val_fraction
    denominator = float(1 << 64)
    for system in systems:
        digest = hashlib.sha256(f"{seed}:{system}".encode("utf-8")).digest()
        score = int.from_bytes(digest[:8], "big") / denominator
        if score < train_fraction:
            split = "train"
        elif score < val_boundary:
            split = "val"
        else:
            split = "test"
        assignments[system] = split
    return assignments
