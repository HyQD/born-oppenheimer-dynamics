"""Franck–Condon factors and lab-z dipole strengths for stationary states."""

from collections.abc import Iterable

import numpy as np

from ._state_basis import (
    amplitudes_in_channel_order,
    require_matching_electronic_basis,
    require_matching_grid,
)
from .angular import build_angular_layout, build_angular_operators, build_lab_z_dipole
from .stationary_states import BornHuangStationaryState

__all__ = ["franck_condon_factors", "transition_strengths"]

_StateInput = BornHuangStationaryState | Iterable[BornHuangStationaryState]


def _as_states(states, name):
    if isinstance(states, BornHuangStationaryState):
        return (states,)
    try:
        states = tuple(states)
    except TypeError as error:
        raise TypeError(
            f"{name} must contain BornHuangStationaryState objects."
        ) from error
    if not states:
        raise ValueError(f"{name} must contain at least one stationary state.")
    if any(not isinstance(state, BornHuangStationaryState) for state in states):
        raise TypeError(f"{name} must contain BornHuangStationaryState objects.")
    return states


def _common_inputs(initial, final):
    initial = _as_states(initial, "initial")
    final = _as_states(final, "final")
    reference = initial[0].basis
    grid = np.asarray(reference.radial_grid)
    weights = np.asarray(reference.radial_weights)
    if (
        grid.ndim != 1
        or not grid.size
        or weights.shape != grid.shape
        or grid.dtype.kind not in "iuf"
        or not np.all(np.isfinite(grid))
        or weights.dtype.kind not in "iuf"
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
    ):
        raise ValueError("Expected a finite radial grid and positive weights.")
    other_bases = {
        id(state.basis): state.basis for state in (*initial, *final)
        if state.basis is not reference
    }
    for basis in other_bases.values():
        require_matching_grid(basis, grid, weights)
    return initial, final, reference, other_bases.values(), np.sqrt(weights)


def _weighted_rows(state, channels, sqrt_weights):
    amplitudes = amplitudes_in_channel_order(state, channels, len(sqrt_weights))
    if amplitudes.dtype.kind not in "iufc" or not np.all(np.isfinite(amplitudes)):
        raise ValueError("Stationary amplitudes must be finite numeric values.")
    weighted = amplitudes * sqrt_weights
    if not np.isclose(np.linalg.norm(weighted), 1.0, rtol=0, atol=1e-10):
        raise ValueError("Stationary states must have unit radial-weighted norm.")
    return weighted


def _single_channel_radial_vectors(states, sqrt_weights):
    vectors = []
    for state in states:
        channels = state.basis.channels
        layout = build_angular_layout(
            (state.label.j,), channels.lambda_values, channels.inversion_parity
        )
        weighted = _weighted_rows(state, layout.electronic_channel, sqrt_weights)
        occupied = np.flatnonzero(np.any(weighted != 0, axis=1))
        if len(occupied) != 1:
            raise ValueError("Franck–Condon factors require single-channel states.")
        vectors.append(weighted[occupied[0]])
    return np.asarray(vectors)


def franck_condon_factors(initial: _StateInput, final: _StateInput) -> np.ndarray:
    r"""Return dimensionless squared radial overlaps indexed by [final, initial].

    Each argument is a stationary state or a nonempty iterable of states.
    Each state must have one populated electronic channel. The amplitudes
    are reduced radial functions, and the overlap uses their common FEM-DVR
    grid and quadrature weights. The electronic and angular factors are
    excluded from the radial overlap.
    """
    initial, final, _, _, sqrt_weights = _common_inputs(initial, final)
    ket = _single_channel_radial_vectors(initial, sqrt_weights)
    bra = _single_channel_radial_vectors(final, sqrt_weights).conj()
    return np.abs(bra @ ket.T) ** 2


def _embedded_vectors(states, layout, rows_by_j, sqrt_weights):
    shape = (len(states), len(layout.j), len(sqrt_weights))
    amplitudes = np.zeros(shape, dtype=complex)
    for index, state in enumerate(states):
        rows = rows_by_j[state.label.j]
        channels = layout.electronic_channel[rows]
        amplitudes[index, rows] = _weighted_rows(state, channels, sqrt_weights)
    return amplitudes.reshape(len(states), -1)


def transition_strengths(initial: _StateInput, final: _StateInput) -> np.ndarray:
    r"""Return squared lab-z dipole matrix elements indexed by [final, initial].

    The strengths are in ``(e a0)**2``. Each argument is a stationary state
    or a nonempty iterable of states. All states share the radial grid,
    ordered electronic channels, signed dipoles, and electronic phases.
    Contributions from retained angular and electronic rows are summed
    coherently in the exchange-even, reflection-even M=0 sector before
    squaring. Different kinetic correction settings can use the same basis.
    """
    initial, final, basis, other_bases, sqrt_weights = _common_inputs(initial, final)
    channels = basis.channels
    energies, dipoles = channels.interpolate(basis.radial_grid)
    for other in other_bases:
        require_matching_electronic_basis(
            other, channels, basis.electronic_orbitals, energies, dipoles,
            match_dipoles=True,
        )

    j_values = sorted({state.label.j for state in (*initial, *final)})
    layout = build_angular_layout(
        j_values, channels.lambda_values, channels.inversion_parity
    )
    rows_by_j = {j: np.flatnonzero(layout.j == j) for j in j_values}
    dipole = build_lab_z_dipole(build_angular_operators(layout), dipoles)
    ket = _embedded_vectors(initial, layout, rows_by_j, sqrt_weights)
    bra = _embedded_vectors(final, layout, rows_by_j, sqrt_weights).conj()
    return np.abs(bra @ (dipole @ ket.T)) ** 2
