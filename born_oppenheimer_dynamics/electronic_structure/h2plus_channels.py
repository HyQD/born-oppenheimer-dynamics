"""Electronic inputs for axial multichannel H2+ Born–Huang dynamics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline

from .results import (
    ElectronicOrbitals,
    ElectronicTransitions,
    _metadata,
    _radial_grid,
    _readonly_real_array,
    _state_labels,
)
from .sigma_channels import H2PlusSigmaChannels


def _axial_dipole_mask(lambda_values, inversion_parity):
    # The real cos(Lambda*phi) orbitals are even under body-plane reflection,
    # so all y matrix elements vanish. A dipole flips electronic inversion.
    opposite_parity = np.not_equal.outer(inversion_parity, inversion_parity)
    delta_lambda = np.abs(np.subtract.outer(lambda_values, lambda_values))
    return np.stack(
        (
            opposite_parity & (delta_lambda == 1),
            np.zeros_like(opposite_parity),
            opposite_parity & (delta_lambda == 0),
        ),
        axis=-1,
    )


@dataclass(frozen=True)
class H2PlusElectronicChannels:
    """Retained H2+ electronic energies and dipoles, in atomic units.

    ``electronic_energy[R, n]`` includes nuclear repulsion, and
    ``dipole_matrix[R, n, m, axis]`` contains the signed real electronic
    dipoles in the body frame, with z along the bond. The ground state
    comes first. ``lambda_values`` gives 0 for Sigma, 1 for Pi_x, and 2 for
    the real reflection-even Delta component (cos(2*phi)). ``inversion_parity``
    gives +1 for gerade or -1 for ungerade.
    """

    internuclear_distance: np.ndarray
    electronic_energy: np.ndarray
    dipole_matrix: np.ndarray
    state_labels: tuple[str, ...]
    lambda_values: np.ndarray
    inversion_parity: np.ndarray
    metadata: Mapping[str, object] = field(default_factory=dict)
    electronic_orbitals: ElectronicOrbitals | None = None

    def __post_init__(self):
        distance = _radial_grid(self.internuclear_distance)
        labels = _state_labels(self.state_labels)
        n_states = len(labels)
        shape = (n_states,)
        energy = _readonly_real_array(
            self.electronic_energy, "electronic_energy", (len(distance), n_states)
        )
        if np.any(energy[:, 1:] <= energy[:, :1]):
            raise ValueError("The first electronic state must be the ground state.")
        lambda_values = _readonly_real_array(self.lambda_values, "lambda_values", shape)
        parity = _readonly_real_array(self.inversion_parity, "inversion_parity", shape)
        if not np.all(np.isin(lambda_values, (0, 1, 2))):
            raise ValueError(
                "lambda_values must contain only 0 (Sigma), 1 (Pi_x), or 2 (Delta)."
            )
        if not np.all(np.isin(parity, (-1, 1))):
            raise ValueError("inversion_parity must contain only +1 or -1.")
        if lambda_values[0] != 0 or parity[0] != 1:
            raise ValueError("The ground electronic state must be Sigma_g.")
        dipole = _readonly_real_array(
            self.dipole_matrix, "dipole_matrix", (len(distance), n_states, n_states, 3)
        )
        if not np.allclose(dipole, dipole.swapaxes(1, 2), rtol=0, atol=1e-12):
            raise ValueError(
                "dipole_matrix must be symmetric in the electronic indices."
            )
        allowed = _axial_dipole_mask(lambda_values, parity)
        if not np.allclose(dipole[:, ~allowed], 0.0, rtol=0, atol=1e-12):
            raise ValueError("dipole_matrix violates the axial dipole selection rules.")
        dipole = 0.5 * dipole + 0.5 * dipole.swapaxes(1, 2)
        dipole[:, ~allowed] = 0.0
        dipole.setflags(write=False)
        orbitals = self.electronic_orbitals
        if orbitals is not None:
            if not isinstance(orbitals, ElectronicOrbitals):
                raise TypeError(
                    "electronic_orbitals must be an ElectronicOrbitals instance."
                )
            if not np.array_equal(orbitals.internuclear_distance, distance):
                raise ValueError(
                    "The orbitals must use the electronic-channel radial grid."
                )
            if orbitals.state_labels != labels[1:]:
                raise ValueError("The orbitals must match the electronic state labels.")
        object.__setattr__(self, "internuclear_distance", distance)
        object.__setattr__(self, "electronic_energy", energy)
        object.__setattr__(self, "dipole_matrix", dipole)
        object.__setattr__(self, "state_labels", labels)
        for name, values in (
            ("lambda_values", lambda_values), ("inversion_parity", parity)
        ):
            integer_values = values.astype(int)
            integer_values.setflags(write=False)
            object.__setattr__(self, name, integer_values)
        object.__setattr__(self, "metadata", _metadata(self.metadata))

    @property
    def orbitals(self):
        """Stored phase-consistent electronic orbitals, if requested."""
        return self.electronic_orbitals

    @classmethod
    def from_sigma_channels(cls, data: H2PlusSigmaChannels):
        """Adapt the two-channel input with its original phase convention."""
        if not isinstance(data, H2PlusSigmaChannels):
            raise TypeError("data must be an H2PlusSigmaChannels instance.")
        dipole = np.zeros((len(data.internuclear_distance), 2, 2, 3))
        dipole[:, 0, 1, 2] = dipole[:, 1, 0, 2] = data.transition_dipole
        return cls(
            data.internuclear_distance,
            data.electronic_energy,
            dipole,
            data.state_labels,
            (0, 0),
            (1, -1),
            metadata=data.metadata,
            electronic_orbitals=data.electronic_orbitals,
        )

    def interpolate(self, radial_grid):
        """Return energy and dipole arrays on a covered radial grid."""
        points = _radial_grid(radial_grid)
        source = self.internuclear_distance
        tolerance = 100 * np.finfo(float).eps * max(1.0, source[-1])
        if points[0] < source[0] - tolerance or points[-1] > source[-1] + tolerance:
            raise ValueError(
                "The electronic-channel data must cover the nuclear radial grid."
            )
        if np.array_equal(points, source):
            return self.electronic_energy, self.dipole_matrix
        if len(source) == 1:
            return (
                np.broadcast_to(
                    self.electronic_energy, (len(points), *self.electronic_energy.shape[1:])
                ),
                np.broadcast_to(
                    self.dipole_matrix, (len(points), *self.dipole_matrix.shape[1:])
                ),
            )
        points = np.clip(points, source[0], source[-1])
        energy = CubicSpline(source, self.electronic_energy, axis=0)(points)
        if np.any(energy[:, 1:] <= energy[:, :1]):
            raise ValueError(
                "Interpolated channels cross the ground state. Refine the radial data."
            )
        return energy, CubicSpline(source, self.dipole_matrix, axis=0)(points)

    def to_vibrational_rotor_surfaces(self, *, frequency=0.0):
        """Build rotor surfaces from the ground-state response of these channels.

        Each Pi_x channel supplies the x response, equal to the response of the
        omitted degenerate Pi_y partner along y. Delta channels have zero
        ground-state dipole and do not contribute. Only Sigma-only selections
        carry data for optional electronic dressing in the rotor.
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
        gaps = self.electronic_energy[:, 1:] - self.electronic_energy[:, :1]
        dipoles = self.dipole_matrix[:, 1:, 0, :]
        detuning = gaps - omega
        active = np.any(dipoles != 0, axis=(0, 2))
        if omega > 0 and (
            np.any(np.isclose(gaps[:, active], omega, atol=1e-8, rtol=1e-6))
            or np.any(
                (np.min(detuning[:, active], axis=0) < 0)
                & (np.max(detuning[:, active], axis=0) > 0)
            )
        ):
            raise ValueError(
                "The selected frequency encounters an electronic-channel resonance."
            )
        factors = np.zeros_like(gaps)
        factors[:, active] = 1 / detuning[:, active] + 1 / (gaps[:, active] + omega)
        polarizability = np.einsum("rn,rnc->rc", factors, dipoles**2)

        transitions = orbitals = None
        if len(self.state_labels) > 1 and not np.any(self.lambda_values):
            transitions = ElectronicTransitions(
                self.internuclear_distance, gaps, dipoles, self.state_labels[1:]
            )
            orbitals = self.electronic_orbitals
        return DiatomicSurfaces(
            self.internuclear_distance,
            self.electronic_energy[:, 0],
            polarizability_parallel=polarizability[:, 2],
            polarizability_perpendicular=polarizability[:, 0],
            dipole=np.zeros(len(gaps)),
            label="H2+ retained electronic channels",
            metadata={"electronic_structure": self.metadata},
            transitions=transitions,
            orbitals=orbitals,
            response_frequency=omega,
        )
