"""Lab-frame electron density from a vibrational-rotor snapshot."""

from __future__ import annotations

import numpy as np
from scipy.special import roots_legendre


_MAX_AO_BATCH_VALUES = 1_000_000


def _quadrature_order(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer.")
    if value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _body_frame_points(rho, z, cos_theta, sin_theta, cos_phi, sin_phi):
    """Apply the inverse of R_z(phi) R_y(theta) to lab points (rho, 0, z)."""
    x_rotated = cos_phi[:, None] * rho
    y_rotated = -sin_phi[:, None] * rho
    body = np.empty((len(cos_theta), len(cos_phi), len(rho), 3))
    body[..., 0] = cos_theta[:, None, None] * x_rotated - sin_theta[:, None, None] * z
    body[..., 1] = y_rotated
    body[..., 2] = sin_theta[:, None, None] * x_rotated + cos_theta[:, None, None] * z
    return body


def electronic_density(snapshot, points, *, n_theta=24, n_phi=32):
    """Evaluate the electron density at lab-frame points relative to the midpoint.

    ``points`` has shape ``(..., 3)`` and uses bohr. The density has shape
    ``(...)`` and units of inverse bohr cubed. Its integral is the surviving
    nuclear norm. The angular integral uses Gauss–Legendre in cos(theta) and
    an equispaced periodic quadrature in the molecular azimuth.
    """
    if snapshot.electronic_orbitals is None:
        raise ValueError("Electronic density requires electronic orbital coefficients.")
    if snapshot.radial_weights is None:
        raise ValueError("Radial quadrature weights are required for the density.")
    orbitals = snapshot.electronic_orbitals.on_grid(snapshot.radial_grid)
    if (
        snapshot.dressing_coefficients is not None
        and snapshot.dressing_state_labels != orbitals.state_labels
    ):
        raise ValueError("Electronic orbitals and dressing must use the same state labels.")

    coordinates = np.asarray(points)
    if (
        coordinates.ndim == 0
        or coordinates.shape[-1] != 3
        or coordinates.dtype.kind not in "iuf"
        or not np.all(np.isfinite(coordinates))
    ):
        raise ValueError("points must have shape (..., 3) and contain finite real values.")
    n_theta = _quadrature_order(n_theta, "n_theta")
    n_phi = _quadrature_order(n_phi, "n_phi")
    flat = coordinates.reshape(-1, 3).astype(float, copy=False)
    density = np.empty(len(flat))
    if not len(flat):
        return density.reshape(coordinates.shape[:-1])

    cos_theta, theta_weights = roots_legendre(n_theta)
    sin_theta = np.sqrt(1 - cos_theta**2)
    channels = snapshot.born_huang_channels(np.arccos(cos_theta))
    # The channels contain chi_n, including 1/R. Use R*chi_n so the
    # radial measure needs only the DVR quadrature weights.
    reduced = channels.transpose(1, 0, 2) * snapshot.radial_grid[:, None, None]
    coefficients = orbitals.coefficients[..., : channels.shape[0]] @ reduced
    molecules = tuple(
        orbitals.molecule_at_radius(radius) for radius in snapshot.radial_grid
    )

    # The integrated density is axisymmetric. Work in a single laboratory
    # meridional plane and retain the molecular azimuth integral off-axis.
    rho = np.hypot(flat[:, 0], flat[:, 1])
    for indices, n_azimuth in (
        (np.flatnonzero(rho == 0), 1),
        (np.flatnonzero(rho != 0), n_phi),
    ):
        phi = 2 * np.pi * np.arange(n_azimuth) / n_azimuth
        cos_phi, sin_phi = np.cos(phi), np.sin(phi)
        batch_size = max(
            1, _MAX_AO_BATCH_VALUES // (n_theta * n_azimuth * coefficients.shape[1])
        )
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            body_points = _body_frame_points(
                rho[batch], flat[batch, 2], cos_theta, sin_theta, cos_phi, sin_phi
            )
            accumulated = np.zeros(len(batch))
            for weight, molecule, ao_coefficients in zip(
                snapshot.radial_weights, molecules, coefficients
            ):
                ao = molecule.eval_gto("GTOval_sph", body_points.reshape(-1, 3))
                ao = ao.reshape(n_theta, n_azimuth, len(batch), -1)
                amplitude = np.einsum("tfpa,at->tfp", ao, ao_coefficients)
                accumulated += weight * np.einsum(
                    "t,tfp->p", theta_weights, np.abs(amplitude) ** 2
                )
            density[batch] = (2 * np.pi / n_azimuth) * accumulated

    return density.reshape(coordinates.shape[:-1])[()]
