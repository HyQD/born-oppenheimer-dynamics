"""Electronic density quadrature and coherent orbital reconstruction."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import roots_legendre

from born_oppenheimer_dynamics.vibrational_rotor import VibrationalRotorSnapshot
from born_oppenheimer_dynamics.vibrational_rotor.electronic_density import (
    electronic_density,
)


class AnalyticOrbitals:
    """Test AO basis with identity orbital coefficients."""

    def __init__(self, distances, state_labels, evaluate):
        self.distances = distances
        self.state_labels = state_labels
        self.evaluate = evaluate
        n_states = 1 + len(state_labels)
        self.coefficients = np.broadcast_to(
            np.eye(n_states), (len(distances), n_states, n_states)
        )

    def on_grid(self, distances):
        np.testing.assert_array_equal(self.distances, distances)
        return self

    def molecule_at_radius(self, distance):
        return SimpleNamespace(
            eval_gto=lambda _, points: self.evaluate(distance, points)
        )


def _gaussian(points):
    return np.pi ** (-0.75) * np.exp(-0.5 * np.sum(points**2, axis=-1))


def test_field_free_isotropic_density_uses_radial_weights_and_azimuth():
    distances = np.array([1.0, 2.0])
    weights = np.array([0.2, 0.3])
    amplitudes = np.array([0.8, 0.6j])

    def ao_values(distance, points):
        return _gaussian(points - [0.0, 0.0, distance / 2])[:, None]

    snapshot = VibrationalRotorSnapshot(
        time=0.0,
        nuclear_state=amplitudes[None, :],
        radial_grid=distances,
        radial_weights=weights,
        ell=np.array([0]),
        electronic_orbitals=AnalyticOrbitals(distances, (), ao_values),
    )
    points = np.array(
        [[[0, 0, 1.4], [0, 1.4, 0]], [[1.4, 0, 0], [0, 0, -1.4]]]
    )
    distance_product = 1.4 * distances
    expected = np.sum(
        weights
        * np.abs(amplitudes) ** 2
        * np.pi ** (-1.5)
        * np.exp(-(1.4**2 + (distances / 2) ** 2))
        * np.sinh(distance_product)
        / distance_product
    )
    density = electronic_density(snapshot, points)
    assert density.shape == (2, 2)
    np.testing.assert_allclose(density, expected, rtol=1e-13)


@pytest.mark.parametrize("axis", [0, 2])
def test_dressed_density_keeps_ground_excited_interference(axis):
    distances = np.array([2.0])
    admixture = 0.08

    def ao_values(distance, points):
        g = _gaussian(points)
        return np.column_stack((g, np.sqrt(2) * points[:, axis] * g))

    dressing = np.zeros((1, 1, 3))
    dressing[0, 0, axis] = admixture
    snapshot = VibrationalRotorSnapshot(
        time=0.0,
        nuclear_state=np.array([[1.0]]),
        radial_grid=distances,
        radial_weights=np.array([1.0]),
        ell=np.array([0]),
        electronic_orbitals=AnalyticOrbitals(distances, ("excited",), ao_values),
        dressing_coefficients=dressing,
        dressing_state_labels=("excited",),
    )
    x, weights = roots_legendre(40)
    projection = x if axis == 2 else -np.sqrt(1 - x**2)
    points = np.array([[0.0, 0.0, 0.9], [0.0, 0.0, -0.9]])
    amplitude = np.cos(admixture * projection) + (
        np.sqrt(2) * points[:, 2, None] * projection * np.sin(admixture * projection)
    )
    expected = 0.5 * _gaussian(points) ** 2 * (amplitude**2 @ weights)
    density = electronic_density(snapshot, points)
    assert density[0] > density[1]
    np.testing.assert_allclose(density, expected, rtol=1e-13)

    with pytest.raises(ValueError, match="same state labels"):
        electronic_density(replace(snapshot, dressing_state_labels=("other",)), points)
