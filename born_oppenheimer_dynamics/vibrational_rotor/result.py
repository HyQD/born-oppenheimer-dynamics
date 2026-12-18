"""Results returned by vibrational-rotor propagation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import sph_harm_y

if TYPE_CHECKING:
    from ..electronic_structure import ElectronicOrbitals


@dataclass(frozen=True)
class VibrationalRotorSnapshot:
    """Reduced nuclear amplitudes and optional first-order electronic dressing.

    ``nuclear_state`` stores unweighted ``u_l(R)`` on ``radial_grid``.
    ``dressing_coefficients`` stores ``c = -S^(1)`` in the body-fixed x, y,
    z components, with shape ``(n_excited_states, n_R, 3)``.
    """

    time: float
    nuclear_state: np.ndarray
    radial_grid: np.ndarray
    ell: np.ndarray
    dressing_coefficients: np.ndarray | None = None
    dressing_state_labels: tuple[str, ...] = ()
    radial_weights: np.ndarray | None = None
    electronic_orbitals: ElectronicOrbitals | None = None

    def electronic_density(self, points, *, n_theta=24, n_phi=32):
        """Sample the one-electron density at lab-frame Cartesian points in bohr.

        Coordinates are relative to the nuclear midpoint and have shape
        ``(..., 3)``. The output in inverse cubic bohr has shape ``(...)``.
        The electronic orbitals must be available at every radial node.
        The density retains the norm of the nuclear snapshot.
        """
        from .electronic_density import electronic_density

        return electronic_density(self, points, n_theta=n_theta, n_phi=n_phi)

    def born_huang_channels(self, theta, *, body_azimuth=0.0):
        r"""Evaluate physical channel amplitudes on polar angles in radians.

        The output has shape ``(1 + n_excited_states, n_R, n_theta)`` and
        starts with the electronic ground channel. ``body_azimuth`` is the
        final rotation about the molecular axis in the z-y-z Euler convention.
        The default puts the field in the body-fixed x-z plane.

        Applying the exponential of the first-order anti-Hermitian generator
        preserves the local electronic norm. The generator itself is first
        order in the field.
        """
        angles = np.asarray(theta)
        if (
            angles.ndim > 1
            or angles.dtype.kind not in "iuf"
            or not np.all(np.isfinite(angles))
            or np.any((angles < 0) | (angles > np.pi))
        ):
            raise ValueError("theta must contain finite polar angles in [0, pi].")
        angles = np.atleast_1d(angles)
        azimuth = np.asarray(body_azimuth)
        if (
            azimuth.ndim != 0
            or azimuth.dtype.kind not in "iuf"
            or not np.isfinite(azimuth)
        ):
            raise ValueError("body_azimuth must be a finite real scalar.")

        harmonics = sph_harm_y(self.ell[:, None], 0, angles[None, :], 0.0)
        nuclear = (self.nuclear_state.T @ harmonics) / self.radial_grid[:, None]
        if self.dressing_coefficients is None:
            return nuclear[None, :, :]

        sin_theta = np.sin(angles)
        direction = np.array(
            (-sin_theta * np.cos(azimuth), sin_theta * np.sin(azimuth), np.cos(angles))
        )
        admixture = self.dressing_coefficients @ direction
        magnitude = np.linalg.norm(admixture, axis=0)
        ground = np.cos(magnitude) * nuclear
        excited = admixture * (np.sinc(magnitude / np.pi) * nuclear)
        return np.concatenate((ground[None, :, :], excited), axis=0)


@dataclass(frozen=True)
class VibrationalRotorResult:
    """Sampled observables, radial densities, and the final wavefunction.

    ``radial_probability[i]`` is the radial probability density at
    ``times[i]`` and is normalized with the FEM-DVR quadrature weights:
    ``radial_probability[i] @ radial_weights == norms[i]``.
    Optional ``dressing_coefficients`` has axes ``(time, state, R, xyz)``.
    ``nodewise_dressing`` records whether resonance checks were restricted to
    the radial nodes.
    ``snapshots`` holds the nuclear and electronic factors at requested times.
    """

    times: np.ndarray
    electric_field: np.ndarray
    norms: np.ndarray
    expectation_r: np.ndarray
    expectation_cos_theta: np.ndarray
    expectation_cos_theta_squared: np.ndarray
    expectation_z: np.ndarray
    expectation_r_cos_theta_squared: np.ndarray
    radial_probability: np.ndarray
    solver_iterations: np.ndarray
    residual_norms: np.ndarray
    solver_methods: np.ndarray
    final_state: np.ndarray
    radial_grid: np.ndarray
    radial_weights: np.ndarray
    ell: np.ndarray
    time_step: float
    n_steps: int
    dressing_coefficients: np.ndarray | None = None
    dressing_state_labels: tuple[str, ...] = ()
    snapshots: tuple[VibrationalRotorSnapshot, ...] = ()
    nodewise_dressing: bool = False

    @property
    def expec_r(self):
        """Compatibility alias for ``expectation_r``."""
        return self.expectation_r

    @property
    def expec_cost(self):
        """Compatibility alias for ``expectation_cos_theta``."""
        return self.expectation_cos_theta

    @property
    def expec_cost_sq(self):
        """Compatibility alias for ``expectation_cos_theta_squared``."""
        return self.expectation_cos_theta_squared

    @property
    def expec_z(self):
        """Compatibility alias for ``expectation_z``."""
        return self.expectation_z

    def save(self, path):
        """Save all result arrays to a compressed NPZ file."""
        optional = {}
        if self.dressing_coefficients is not None:
            optional["dressing_coefficients"] = self.dressing_coefficients
            optional["dressing_state_labels"] = np.asarray(self.dressing_state_labels)
            optional["nodewise_dressing"] = self.nodewise_dressing
        if self.snapshots:
            optional["snapshot_times"] = np.asarray([s.time for s in self.snapshots])
            optional["snapshot_nuclear_states"] = np.stack(
                [s.nuclear_state for s in self.snapshots]
            )
            if self.dressing_coefficients is not None:
                optional["snapshot_dressing_coefficients"] = np.stack(
                    [s.dressing_coefficients for s in self.snapshots]
                )
        np.savez_compressed(
            Path(path),
            times=self.times,
            electric_field=self.electric_field,
            norms=self.norms,
            expectation_r=self.expectation_r,
            expectation_cos_theta=self.expectation_cos_theta,
            expectation_cos_theta_squared=self.expectation_cos_theta_squared,
            expectation_z=self.expectation_z,
            expectation_r_cos_theta_squared=self.expectation_r_cos_theta_squared,
            radial_probability=self.radial_probability,
            solver_iterations=self.solver_iterations,
            residual_norms=self.residual_norms,
            solver_methods=self.solver_methods,
            final_state=self.final_state,
            radial_grid=self.radial_grid,
            radial_weights=self.radial_weights,
            ell=self.ell,
            time_step=self.time_step,
            n_steps=self.n_steps,
            **optional,
        )
