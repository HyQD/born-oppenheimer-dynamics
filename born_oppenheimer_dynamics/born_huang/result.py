"""Results of two-channel Born–Huang propagation."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.special import sph_harm_y

from ..electronic_structure.results import ElectronicOrbitals


@dataclass(frozen=True)
class BornHuangSnapshot:
    """Unweighted reduced amplitudes u_J(R) at a propagation step.

    Each row of ``nuclear_state`` belongs to the electronic channel indicated
    by ``electronic_channel`` (0 for gerade and 1 for ungerade).
    """

    time: float
    nuclear_state: np.ndarray
    radial_grid: np.ndarray
    j: np.ndarray
    electronic_channel: np.ndarray

    def born_huang_channels(self, theta):
        """Return physical amplitudes with shape (2, n_R, n_theta)."""
        angles = np.asarray(theta)
        if (
            angles.ndim > 1
            or angles.dtype.kind not in "iuf"
            or not np.all(np.isfinite(angles))
            or np.any((angles < 0) | (angles > np.pi))
        ):
            raise ValueError("theta must contain finite polar angles in [0, pi].")
        harmonics = sph_harm_y(self.j[:, None], 0, np.atleast_1d(angles)[None, :], 0)
        channels = []
        for electronic_index in range(2):
            rows = self.electronic_channel == electronic_index
            reduced = self.nuclear_state[rows].T @ harmonics[rows]
            channels.append(reduced / self.radial_grid[:, None])
        return np.asarray(channels)


@dataclass(frozen=True)
class BornHuangResult:
    """Observables and propagated channel amplitudes for H2+.

    ``electronic_populations`` has columns gerade then ungerade and their sum
    is the surviving nuclear norm. ``radial_probability`` integrates to that
    norm with ``radial_weights``. ``final_state`` and snapshots contain physical
    reduced amplitudes without the DVR square-root quadrature weights.
    Optional ``electronic_orbitals`` holds the phase-matched GTO coefficients
    once for the entire trajectory, on the interior radial nodes.
    """

    times: np.ndarray
    electric_field: np.ndarray
    norms: np.ndarray
    electronic_populations: np.ndarray
    expectation_r: np.ndarray
    expectation_cos_theta_squared: np.ndarray
    electronic_dipole: np.ndarray
    radial_probability: np.ndarray
    solver_iterations: np.ndarray
    residual_norms: np.ndarray
    solver_methods: np.ndarray
    final_state: np.ndarray
    radial_grid: np.ndarray
    radial_weights: np.ndarray
    j: np.ndarray
    electronic_channel: np.ndarray
    time_step: float
    n_steps: int
    snapshots: tuple[BornHuangSnapshot, ...] = ()
    electronic_orbitals: ElectronicOrbitals | None = None

    def save(self, path):
        """Save observables, snapshots, and optional orbitals without pickle."""
        payload = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name not in {"snapshots", "electronic_orbitals"}
        }
        if self.snapshots:
            payload["snapshot_times"] = np.asarray([s.time for s in self.snapshots])
            payload["snapshot_nuclear_states"] = np.stack(
                [s.nuclear_state for s in self.snapshots]
            )
        if self.electronic_orbitals is not None:
            orbitals = self.electronic_orbitals
            payload.update(
                orbital_radial_grid=orbitals.internuclear_distance,
                orbital_coefficients=orbitals.coefficients,
                orbital_state_labels=np.asarray(orbitals.state_labels),
                orbital_basis_text=np.asarray(orbitals.basis_text),
            )
        np.savez_compressed(path, **payload)

    @classmethod
    def from_npz(cls, path):
        """Load a saved trajectory, including snapshots and orbitals when present."""
        with np.load(path, allow_pickle=False) as archive:
            required = {
                field.name
                for field in fields(cls)
                if field.name not in {"snapshots", "electronic_orbitals"}
            }
            snapshot_keys = {"snapshot_times", "snapshot_nuclear_states"}
            orbital_keys = {
                "orbital_radial_grid",
                "orbital_coefficients",
                "orbital_state_labels",
                "orbital_basis_text",
            }
            present = set(archive.files)
            for optional in (snapshot_keys, orbital_keys):
                if optional & present:
                    required |= optional
            missing = required - present
            if missing:
                raise ValueError(
                    "Born–Huang archive is missing: " + ", ".join(sorted(missing))
                )

            payload = {key: archive[key] for key in required}
            payload["time_step"] = float(payload["time_step"].item())
            payload["n_steps"] = int(payload["n_steps"].item())
            if snapshot_keys <= present:
                times = payload.pop("snapshot_times")
                states = payload.pop("snapshot_nuclear_states")
                grid, j = payload["radial_grid"], payload["j"]
                if times.ndim != 1 or states.shape != (len(times), len(j), len(grid)):
                    raise ValueError("Born–Huang archive has invalid snapshot shapes.")
                payload["snapshots"] = tuple(
                    BornHuangSnapshot(
                        float(time), state, grid, j, payload["electronic_channel"]
                    )
                    for time, state in zip(times, states)
                )
            if orbital_keys <= present:
                payload["electronic_orbitals"] = ElectronicOrbitals(
                    payload.pop("orbital_radial_grid"),
                    payload.pop("orbital_coefficients"),
                    payload.pop("orbital_state_labels"),
                    payload.pop("orbital_basis_text").item(),
                )
        return cls(**payload)
