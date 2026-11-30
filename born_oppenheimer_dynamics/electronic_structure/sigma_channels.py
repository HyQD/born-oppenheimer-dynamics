"""Electronic inputs for a two-channel H2+ Born–Huang calculation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np
from scipy.interpolate import CubicSpline

from .results import (
    ElectronicOrbitals,
    ElectronicTransitions,
    _metadata,
    _radial_grid,
    _readonly_real_array,
)


@dataclass(frozen=True)
class H2PlusSigmaChannels:
    """Tabulated ground and lowest ungerade sigma channels, in atomic units.

    ``electronic_energy[:, 0]`` and ``electronic_energy[:, 1]`` contain the
    1s sigma_g and 2p sigma_u Born–Oppenheimer curves, each including nuclear
    repulsion with a common energy zero. ``transition_dipole`` is the signed
    body-fixed z matrix element of the electronic dipole between the states.
    Optional ``electronic_orbitals`` carries the corresponding electronic
    basis functions in the same phase convention as the transition dipole.
    """

    internuclear_distance: np.ndarray
    electronic_energy: np.ndarray
    transition_dipole: np.ndarray
    metadata: Mapping[str, object] = field(default_factory=dict)
    electronic_orbitals: ElectronicOrbitals | None = None
    state_labels: ClassVar[tuple[str, str]] = ("1s_sigma_g", "2p_sigma_u")

    def __post_init__(self):
        distance = _radial_grid(self.internuclear_distance)
        energy = _readonly_real_array(
            self.electronic_energy, "electronic_energy", (len(distance), 2)
        )
        if np.any(energy[:, 1] <= energy[:, 0]):
            raise ValueError("The 2p sigma_u energy must exceed the 1s sigma_g energy.")
        dipole = _readonly_real_array(
            self.transition_dipole, "transition_dipole", (len(distance),)
        )
        if self.electronic_orbitals is not None:
            orbitals = self.electronic_orbitals
            if not isinstance(orbitals, ElectronicOrbitals):
                raise TypeError(
                    "electronic_orbitals must be an ElectronicOrbitals instance."
                )
            if not np.array_equal(orbitals.internuclear_distance, distance):
                raise ValueError(
                    "The electronic orbitals must use the sigma-channel radial grid."
                )
            if orbitals.state_labels != self.state_labels[1:]:
                raise ValueError(
                    "The electronic orbitals must use the sigma-channel state labels."
                )
        object.__setattr__(self, "internuclear_distance", distance)
        object.__setattr__(self, "electronic_energy", energy)
        object.__setattr__(self, "transition_dipole", dipole)
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    def interpolate(self, radial_grid):
        """Return cubic-spline energy and dipole arrays on a covered grid."""
        points = _radial_grid(radial_grid)
        source = self.internuclear_distance
        tolerance = 100 * np.finfo(float).eps * max(1.0, source[-1])
        if points[0] < source[0] - tolerance or points[-1] > source[-1] + tolerance:
            raise ValueError(
                "The sigma-channel data must cover the nuclear radial grid."
            )
        if np.array_equal(points, source):
            return self.electronic_energy, self.transition_dipole
        if len(source) == 1:
            return (
                np.broadcast_to(self.electronic_energy, (len(points), 2)),
                np.broadcast_to(self.transition_dipole, (len(points),)),
            )
        points = np.clip(points, source[0], source[-1])
        energy = CubicSpline(source, self.electronic_energy, axis=0)(points)
        if np.any(energy[:, 1] <= energy[:, 0]):
            raise ValueError(
                "Interpolated sigma channels cross. Refine the radial data."
            )
        dipole = CubicSpline(source, self.transition_dipole)(points)
        return energy, dipole

    def to_vibrational_rotor_surfaces(self, *, frequency=0.0):
        """Build the matched single-surface rotor with only sigma response.

        The parallel polarizability contains the transition within this pair.
        The perpendicular polarizability and permanent dipole are zero.
        The transition is supplied for optional first-order dressing. The
        undamped response requires a radial range without a resonance.
        """
        from ..vibrational_rotor.surfaces import DiatomicSurfaces

        value = np.asarray(frequency)
        if (
            value.ndim != 0
            or value.dtype.kind not in "iuf"
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError("frequency must be a finite non-negative scalar.")
        omega = float(value)

        gap = self.electronic_energy[:, 1] - self.electronic_energy[:, 0]
        detuning = gap - omega
        if omega > 0 and (
            np.any(np.isclose(gap, omega, atol=1e-8, rtol=1e-6))
            or np.min(detuning) < 0 < np.max(detuning)
        ):
            raise ValueError(
                "The selected frequency encounters a sigma-channel resonance "
                "on the radial grid."
            )
        alpha_parallel = self.transition_dipole**2 * (
            1 / detuning + 1 / (gap + omega)
        )
        zeros = np.zeros_like(gap)
        dipoles = np.zeros((len(gap), 1, 3))
        dipoles[:, 0, 2] = self.transition_dipole
        transitions = ElectronicTransitions(
            self.internuclear_distance, gap[:, None], dipoles, self.state_labels[1:]
        )
        return DiatomicSurfaces(
            self.internuclear_distance,
            self.electronic_energy[:, 0],
            polarizability_parallel=alpha_parallel,
            polarizability_perpendicular=zeros,
            dipole=zeros,
            label="H2+ two-state sigma model",
            metadata={"electronic_structure": self.metadata},
            transitions=transitions,
            orbitals=self.electronic_orbitals,
            response_frequency=omega,
        )
