"""Evaluate laboratory-frame electron density planes for a trajectory."""

import numpy as np
from scipy.special import roots_legendre

from .vibrational_rotor.electronic_density import (
    _MAX_AO_BATCH_VALUES,
    _body_frame_points,
)


def _reduced_channels(snapshots, theta):
    radial_grid = snapshots[0].radial_grid
    first = snapshots[0].born_huang_channels(theta)
    n_channels, n_r, n_theta = first.shape
    reduced = np.empty((n_r, len(snapshots), n_theta, n_channels), dtype=complex)
    for frame, snapshot in enumerate(snapshots):
        channels = first if frame == 0 else snapshot.born_huang_channels(theta)
        if channels.shape != first.shape:
            raise ValueError("The electronic channel shape must match across frames.")
        # Remove the physical 1/R before integrating with radial DVR weights.
        reduced[:, frame] = channels.transpose(1, 2, 0) * radial_grid[:, None, None]
    return reduced


def _orbital_products(molecule, coefficients, body_points, pairs, kernels):
    """Fill azimuth-summed conjugate orbital products at a single radius."""
    n_theta, n_phi, n_points, _ = body_points.shape
    n_ao, n_channels = coefficients.shape
    left, right = pairs
    batch_size = max(1, _MAX_AO_BATCH_VALUES // (n_theta * n_phi * n_ao))
    for start in range(0, n_points, batch_size):
        batch = slice(start, min(start + batch_size, n_points))
        points = body_points[:, :, batch].reshape(-1, 3)
        ao = molecule.eval_gto("GTOval_sph", points)
        values = (ao @ coefficients).reshape(n_theta, n_phi, -1, n_channels)
        orbitals = values.transpose(0, 2, 1, 3)
        products = orbitals.swapaxes(-1, -2).conj() @ orbitals
        kernels[:, :, batch] = products[..., left, right].transpose(0, 2, 1)


def electron_frames(snapshots, orbitals, radial_weights, x, z, *, n_theta, n_phi):
    """Return the electron density in the laboratory x-z plane for all snapshots.

    The x axis is symmetric about zero. The snapshot channel order matches the
    electronic orbitals, with a single ground channel for a bare vib-rotor.
    The density integrates to the surviving wavefunction norm.
    """
    cos_theta, theta_weights = roots_legendre(n_theta)
    phi = 2 * np.pi * np.arange(n_phi) / n_phi
    reduced = _reduced_channels(snapshots, np.arccos(cos_theta))
    n_channels = reduced.shape[-1]
    coefficients = orbitals.coefficients[..., :n_channels]
    if coefficients.shape[-1] != n_channels:
        raise ValueError("Stored orbitals must cover all snapshot channels.")

    # The density is axisymmetric, so evaluate the nonnegative x half-plane.
    rho, heights = np.meshgrid(x[len(x) // 2 :], z)
    body_points = _body_frame_points(
        rho.ravel(),
        heights.ravel(),
        cos_theta,
        np.sqrt(1 - cos_theta**2),
        np.cos(phi),
        np.sin(phi),
    )
    left, right = np.triu_indices(n_channels)
    pair_weights = np.where(left == right, 1.0, 2.0)
    quadrature = (2 * np.pi / n_phi) * theta_weights[:, None] * pair_weights
    kernels = np.empty(
        (n_theta, len(left), rho.size), dtype=np.result_type(coefficients.dtype, float)
    )
    density = np.zeros((len(snapshots), rho.size))
    real_orbitals = not np.iscomplexobj(coefficients)

    # Reuse orbital evaluations across frames. Both members of an off-diagonal
    # pair contribute to the real density, so contract each pair only once.
    radial_data = zip(
        orbitals.internuclear_distance,
        radial_weights,
        coefficients,
        reduced,
        strict=True,
    )
    for radius, weight, ao_coefficients, channels in radial_data:
        molecule = orbitals.molecule_at_radius(radius)
        _orbital_products(
            molecule, ao_coefficients, body_points, (left, right), kernels
        )
        products = channels[..., left].conj() * channels[..., right]
        if real_orbitals:
            products = products.real
        weighted = (products * quadrature).reshape(len(snapshots), -1)
        density += weight * (weighted @ kernels.reshape(-1, rho.size)).real

    half = np.maximum(density, 0.0).reshape(len(snapshots), *rho.shape)
    mirror = half[..., ::-1][..., : len(x) - rho.shape[1]]
    return np.concatenate((mirror, half), axis=-1)
