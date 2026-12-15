"""Field-free Born–Huang eigenstates in the exchange-even H2+ model."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .._diatomic_grid import _integer
from ..electronic_structure import (
    ElectronicOrbitals,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
)
from ._field_free import as_electronic_channels, build_field_free_hamiltonian

__all__ = [
    "BornHuangStateLabel",
    "BornHuangStationaryBasis",
    "BornHuangStationaryState",
    "compute_stationary_states",
]


@dataclass(frozen=True)
class BornHuangStateLabel:
    """Total angular momentum and zero-based energy rank within that J."""

    j: int
    level: int

    def __post_init__(self):
        object.__setattr__(self, "j", _integer(self.j, "j"))
        object.__setattr__(self, "level", _integer(self.level, "level"))


@dataclass(frozen=True)
class BornHuangStationaryBasis:
    """Shared grid, phase-consistent channels, and kinetic settings.

    The grid and orbitals are on the active FEM-DVR nodes. The reduced
    mass is in electron masses.
    """

    radial_grid: np.ndarray
    radial_weights: np.ndarray
    channels: H2PlusElectronicChannels
    electronic_orbitals: ElectronicOrbitals | None
    reduced_mass: float
    dboc: bool
    non_adiabatic: bool


@dataclass(frozen=True)
class BornHuangStationaryState:
    """One eigenstate with energy in Hartree and unweighted reduced amplitudes.

    Each row of ``nuclear_state`` belongs to the channel indicated by
    ``electronic_channel``. Its columns follow ``basis.radial_grid``. The
    squared amplitudes summed over rows and integrated with
    ``basis.radial_weights`` give a unit norm.
    """

    label: BornHuangStateLabel
    energy: float
    nuclear_state: np.ndarray
    electronic_channel: np.ndarray
    basis: BornHuangStationaryBasis

    @property
    def channel_labels(self) -> tuple[str, ...]:
        """Electronic labels in the row order of ``nuclear_state``."""
        labels = self.basis.channels.state_labels
        return tuple(labels[index] for index in self.electronic_channel)


def _solve_j_block(operator, rows, n_r, n_states, *, coupled):
    """Return the lowest energies and DVR-weighted amplitudes for one J."""
    if coupled:
        indices = (n_r * rows[:, None] + np.arange(n_r)).ravel()
        matrix = operator[indices, :][:, indices].toarray()
        energies, vectors = eigh(matrix, subset_by_index=(0, n_states - 1))
        return energies, vectors.T.reshape(n_states, len(rows), n_r)

    n_candidates = min(n_states, n_r)
    energies, vectors = eigh(operator[rows], subset_by_index=(0, n_candidates - 1))
    order = np.argsort(energies.ravel(), kind="stable")[:n_states]
    channel_rows, levels = np.unravel_index(order, energies.shape)
    amplitudes = np.zeros((n_states, len(rows), n_r), dtype=vectors.dtype)
    amplitudes[np.arange(n_states), channel_rows] = vectors[channel_rows, :, levels]
    return energies.ravel()[order], amplitudes


def compute_stationary_states(
    channels: H2PlusElectronicChannels | H2PlusSigmaChannels,
    *,
    j_values: Iterable[int],
    n_states: int,
    r_max=None,
    nodes=None,
    n_elements=None,
    element_size=None,
    n_points=15,
    dboc=False,
    non_adiabatic=False,
    reduced_mass_override=None,
) -> dict[BornHuangStateLabel, BornHuangStationaryState]:
    """Compute the lowest field-free eigenpairs at each requested J.

    The grid and reduced-mass options follow ``BornHuangDiatomic``. The
    selected rows have J >= Lambda and electronic inversion parity (-1)**J
    in the M=0, exchange-even, reflection-even sector. ``dboc`` includes
    the channel-diagonal radial and angular kinetic corrections.
    ``non_adiabatic`` includes off-diagonal radial and angular terms. Either
    flag requires electronic orbitals on the active radial nodes.

    The returned mapping uses zero-based energy ranks within each J block.
    All states share the same radial grid and electronic-basis metadata.
    """
    j_values = tuple(_integer(j, "j_values entries") for j in j_values)
    if not j_values or len(set(j_values)) != len(j_values):
        raise ValueError("j_values must contain one or more distinct J values.")
    n_states = _integer(n_states, "n_states", minimum=1)
    for name, value in (("dboc", dboc), ("non_adiabatic", non_adiabatic)):
        if not isinstance(value, (bool, np.bool_)):
            raise TypeError(f"{name} must be a boolean.")

    channels = as_electronic_channels(channels)
    field_free = build_field_free_hamiltonian(
        channels,
        j_values,
        r_max=r_max,
        nodes=nodes,
        n_elements=n_elements,
        element_size=element_size,
        n_points=n_points,
        dboc=dboc,
        non_adiabatic=non_adiabatic,
        reduced_mass_override=reduced_mass_override,
    )
    basis = BornHuangStationaryBasis(
        radial_grid=field_free.r,
        radial_weights=field_free.radial_weights,
        channels=channels,
        electronic_orbitals=field_free.electronic_orbitals,
        reduced_mass=field_free.reduced_mass,
        dboc=bool(dboc),
        non_adiabatic=bool(non_adiabatic),
    )

    n_r = len(basis.radial_grid)
    rows_by_j = {j: np.flatnonzero(field_free.angular.j == j) for j in j_values}
    for j, rows in rows_by_j.items():
        if not len(rows):
            raise ValueError(f"No rotational rows are allowed for J={j}.")
        dimension = len(rows) * n_r
        if n_states > dimension:
            raise ValueError(
                f"n_states={n_states} exceeds the J={j} dimension {dimension}."
            )

    sqrt_weights = np.sqrt(basis.radial_weights)
    states = {}
    for j, rows in rows_by_j.items():
        energies, weighted = _solve_j_block(
            field_free.operator, rows, n_r, n_states, coupled=basis.non_adiabatic
        )
        amplitudes = weighted / sqrt_weights
        electronic_channel = field_free.angular.electronic_channel[rows]
        for level, energy in enumerate(energies):
            label = BornHuangStateLabel(j=j, level=level)
            states[label] = BornHuangStationaryState(
                label=label,
                energy=float(energy),
                nuclear_state=amplitudes[level],
                electronic_channel=electronic_channel,
                basis=basis,
            )
    return states
