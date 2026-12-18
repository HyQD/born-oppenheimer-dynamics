"""Numerical checks for the density planes used in H2+ movies."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import roots_legendre, sph_harm_y

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    DiatomicMolecule,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
    VibrationalRotorDiatomic,
)
from born_oppenheimer_dynamics.density_movie import density_frames


GRID_OPTIONS = dict(r_max=4.0, n_elements=1, n_points=3)
AXIS = np.array([-1.0, 0.0, 1.0])
N_THETA = 8
N_PHI = 12


def _gaussian(points):
    return np.pi ** (-0.75) * np.exp(-0.5 * np.sum(points**2, axis=-1))


class AnalyticOrbitals:
    """Simple phase-tracked orbitals for checking the density quadrature."""

    def __init__(self, radial_grid, state_labels, phases, evaluate):
        self.internuclear_distance = radial_grid
        self.state_labels = state_labels
        coefficients = np.diag(phases)
        self.coefficients = np.broadcast_to(
            coefficients, (len(radial_grid), *coefficients.shape)
        )
        self.evaluate = evaluate

    def on_grid(self, radial_grid):
        np.testing.assert_array_equal(radial_grid, self.internuclear_distance)
        return self

    def molecule_at_radius(self, radius):
        return SimpleNamespace(eval_gto=lambda _, points: self.evaluate(points))


def _electronic_orbitals(points):
    x, y = points[:, :2].T
    return _gaussian(points)[:, None] * np.column_stack(
        (np.ones_like(x), np.sqrt(2) * x, x**2 - y**2)
    )


def _reduced_channels(snapshot, theta):
    channels = np.zeros((len(snapshot.state_labels), len(theta)), dtype=complex)
    for j, channel, radial in zip(
        snapshot.j, snapshot.electronic_channel, snapshot.nuclear_state, strict=True
    ):
        projection = snapshot.lambda_values[channel]
        channels[channel] += radial[0] * sph_harm_y(j, projection, theta, 0)
    return channels


def _direct_electron_plane(snapshot, phases, radial_weight):
    cos_theta, weights = roots_legendre(N_THETA)
    sin_theta = np.sqrt(1 - cos_theta**2)
    phi = 2 * np.pi * np.arange(N_PHI) / N_PHI
    channels = phases[:, None] * _reduced_channels(snapshot, np.arccos(cos_theta))
    plane = np.empty((len(AXIS), len(AXIS)))
    for iz, z in enumerate(AXIS):
        for ix, x in enumerate(AXIS):
            x_body = x * cos_theta[:, None] * np.cos(phi) - z * sin_theta[:, None]
            y_body = -x * np.sin(phi) * np.ones_like(cos_theta[:, None])
            orbitals = np.array(
                (np.ones_like(x_body), np.sqrt(2) * x_body, x_body**2 - y_body**2)
            )
            wave = np.sum(channels[:, :, None] * orbitals, axis=0)
            wave *= _gaussian(np.array([x, 0, z]))
            plane[iz, ix] = (
                radial_weight * (2 * np.pi / N_PHI) * np.sum(weights @ abs(wave) ** 2)
            )
    return plane


@pytest.mark.parametrize(
    "phases", [np.ones(3), np.exp(1j * np.array([0.1, 0.6, -0.8]))]
)
def test_born_huang_movie_keeps_coherence_across_sigma_pi_and_delta(phases):
    radius = [1.0, 4.0]
    labels = ("sigma_g", "pi_u", "delta_g")
    channels = H2PlusElectronicChannels(
        radius,
        [[-0.6, -0.2, 0.1], [-0.6, -0.2, 0.1]],
        np.zeros((len(radius), len(labels), len(labels), 3)),
        labels,
        (0, 1, 2),
        (1, -1, 1),
    )
    initial_state = np.array([0.65 + 0.1j, -0.3 + 0.4j, -0.17 + 0.14j, 0.15 + 0.5j])
    calculation = BornHuangDiatomic(
        channels,
        **GRID_OPTIONS,
        j_max=2,
        initial_state=initial_state[:, None],
        cap=lambda r, _: np.full(r.shape, -0.2j),
        time_step=0.1,
        final_time=0.2,
    )
    result = calculation.run(snapshot_times=(0.0, 0.2))
    np.testing.assert_array_equal(result.j, [0, 1, 2, 2])
    np.testing.assert_array_equal(result.electronic_channel, [0, 1, 0, 2])
    orbitals = AnalyticOrbitals(
        result.radial_grid, labels[1:], phases, _electronic_orbitals
    )
    result = replace(result, electronic_orbitals=orbitals)

    frames = density_frames(
        result, grid=calculation.grid, pulse_end=0.1,
        electron_axis=AXIS, proton_axis=AXIS, n_theta=N_THETA, n_phi=N_PHI,
    )
    assert frames["electronic_density"].shape == (2, 3, 3)
    assert frames["proton_density"].shape == (2, 3, 3)
    np.testing.assert_allclose(frames["times_fs"][-1] / frames["pulse_end_fs"], 2)
    assert result.norms[-1] < 1
    for i, snapshot in enumerate(result.snapshots):
        np.testing.assert_allclose(
            frames["electronic_density"][i],
            _direct_electron_plane(snapshot, phases, result.radial_weights[0]),
            rtol=1e-12,
            atol=1e-14,
        )
        # Each point sits one bohr from the midpoint, at the R=2 DVR node.
        reduced = _reduced_channels(snapshot, np.array([0.0, np.pi / 2]))
        expected_protons = 16 * np.sum(abs(reduced / 2) ** 2, axis=0)
        np.testing.assert_allclose(
            frames["proton_density"][i, [2, 1], [1, 2]], expected_protons
        )


def test_vibrational_rotor_movie_uses_dressed_snapshot_density():
    surfaces = H2PlusSigmaChannels(
        [1.0, 4.0], [[-0.6, -0.2], [-0.55, -0.1]], [0.5, 0.9]
    ).to_vibrational_rotor_surfaces()
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")), surfaces, **GRID_OPTIONS,
        l_max=0, final_time=0.2, time_step=0.1,
    )
    result = calculation.run(snapshot_times=(0.0, 0.2))

    def orbital_values(points):
        return _gaussian(points)[:, None] * np.column_stack(
            (np.ones(len(points)), np.sqrt(2) * points[:, 2])
        )

    labels = ("sigma_u",)
    orbitals = AnalyticOrbitals(result.radial_grid, labels, np.ones(2), orbital_values)
    snapshots = tuple(
        replace(
            snapshot,
            electronic_orbitals=orbitals,
            dressing_coefficients=np.array([[[0.0, 0.0, 0.08 * (i + 1)]]]),
            dressing_state_labels=labels,
        )
        for i, snapshot in enumerate(result.snapshots)
    )
    result = replace(result, snapshots=snapshots, dressing_state_labels=labels)

    frames = density_frames(
        result, grid=calculation.grid, pulse_end=0.1,
        electron_axis=AXIS, proton_axis=AXIS, n_theta=N_THETA, n_phi=N_PHI,
        response_frequency_au=0.0,
    )
    assert frames["response_frequency_au"] == 0.0
    x, z = np.meshgrid(AXIS, AXIS)
    points = np.stack((x, np.zeros_like(x), z), axis=-1)
    for i, snapshot in enumerate(snapshots):
        np.testing.assert_allclose(
            frames["electronic_density"][i],
            snapshot.electronic_density(points, n_theta=N_THETA, n_phi=N_PHI),
            rtol=1e-12,
            atol=1e-14,
        )
