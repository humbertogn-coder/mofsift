"""Local coordination geometry of a metal atom, from pymatgen's ChemEnv.

The donor atoms of a metal (its first shell, see :mod:`mofsift.chemistry.environment`) are
compared with every reference polyhedron ChemEnv holds for that coordination number
(``AllCoordinationGeometries``, for 1 to 13 neighbours). The comparison is the *continuous
symmetry measure* of ChemEnv: 0 for a perfect match, growing to 100 with the distortion. The
geometry reported is the reference with the smallest measure, under the name ChemEnv gives it.

Only the measure of ChemEnv is used, with its default settings, not its own neighbour search
(Voronoi based), so that the geometry describes the same shell as the coordination number.
ChemEnv is imported on first use (about three seconds).
"""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass

import numpy as np

from mofsift.chemistry.environment import Neighbour

MAX_COORDINATION = 13
"""Largest coordination number ChemEnv has reference polyhedra for (apart from one for 20)."""


@dataclass(frozen=True)
class Geometry:
    """Closest reference polyhedron of one metal environment."""

    name: str  # ChemEnv name, e.g. "Square plane"
    symbol: str  # ChemEnv symbol, e.g. "S:4"
    csm: float  # continuous symmetry measure, 0 to 100


@functools.cache
def _finder():
    from pymatgen.analysis.chemenv.coordination_environments.coordination_geometry_finder import (
        AbstractGeometry,
        LocalGeometryFinder,
    )

    finder = LocalGeometryFinder()
    names = {g.mp_symbol: g.name for g in finder.allcg.get_geometries()}
    return finder, AbstractGeometry, names


def chemenv_default_cutoff() -> float:
    """The cutoff on the symmetry measure that ChemEnv's simplest strategy applies by default."""
    from pymatgen.analysis.chemenv.coordination_environments.chemenv_strategies import SimplestChemenvStrategy

    return float(SimplestChemenvStrategy.DEFAULT_CONTINUOUS_SYMMETRY_MEASURE_CUTOFF)


def chemenv_default_distance_cutoff() -> float:
    """The default normalised distance cutoff of ChemEnv's simplest strategy."""
    from pymatgen.analysis.chemenv.coordination_environments.chemenv_strategies import SimplestChemenvStrategy

    return float(SimplestChemenvStrategy.DEFAULT_DISTANCE_CUTOFF)


def _signature(vectors: np.ndarray) -> tuple:
    """A key that is equal for environments of the same shape (distances rounded to 0.001 A)."""
    radial = np.sort(np.linalg.norm(vectors, axis=1))
    pairs = np.sort(
        np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=2)[np.triu_indices(len(vectors), 1)]
    )
    return (len(vectors), *np.round(radial, 3), *np.round(pairs, 3))


def closest_polyhedron(shell: list[Neighbour], cache: dict | None = None) -> Geometry | None:
    """The reference polyhedron closest to the donor atoms in ``shell``.

    None when ChemEnv has no reference for that number of neighbours (none, or more than
    :data:`MAX_COORDINATION`). ``cache`` (a dict the caller keeps for one structure) avoids
    computing symmetry-equivalent environments more than once.
    """
    if not 1 <= len(shell) <= MAX_COORDINATION:
        return None
    vectors = np.array([n.vector for n in shell], dtype=float)
    key = _signature(vectors)
    if cache is not None and key in cache:
        return cache[key]
    finder, abstract_geometry, names = _finder()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        finder.local_geometry = abstract_geometry(
            central_site=np.zeros(3),
            bare_coords=[v for v in vectors],
            centering_type=finder.centering_type,
            include_central_site_in_centroid=finder.include_central_site_in_centroid,
        )
        measures = finder.get_coordination_symmetry_measures()
    scored = sorted((float(v["csm"]), symbol) for symbol, v in measures.items() if v.get("csm") is not None)
    result = None
    if scored:
        csm, symbol = scored[0]
        result = Geometry(names.get(symbol, symbol), symbol, csm)
    if cache is not None:
        cache[key] = result
    return result
