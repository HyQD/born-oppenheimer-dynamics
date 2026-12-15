from dataclasses import replace

import numpy as np
import pytest

from born_oppenheimer_dynamics.electronic_structure import (
    H2PlusSigmaChannels,
    compute_h2plus_gto_sigma_channels,
)
from born_oppenheimer_dynamics.electronic_structure.pyscf_gto import _H2PlusGTOBackend


def test_gto_sigma_channels_preserve_common_energy_zero_and_dipole_phase():
    distances = np.array([1.6, 2.0, 2.2])
    data = compute_h2plus_gto_sigma_channels(basis="sto-3g", radial_grid=distances)
    np.testing.assert_array_equal(data.internuclear_distance, distances)
    assert data.state_labels == ("1s_sigma_g", "2p_sigma_u")
    assert data.metadata["basis"]["name"] == "STO-3G"
    assert data.electronic_orbitals is None
    assert not data.electronic_energy.flags.writeable
    assert np.all(np.sign(data.transition_dipole) == np.sign(data.transition_dipole[0]))

    backend = _H2PlusGTOBackend("sto-3g")
    for i, radius in enumerate(distances):
        # STO-3G has exactly two states, so both can be checked independently
        # of the cylindrical symmetry decomposition used by the channel API.
        point = backend.solve(radius)
        np.testing.assert_allclose(
            data.electronic_energy[i], point.orbital_energies + 1 / radius
        )
        assert abs(data.transition_dipole[i]) == pytest.approx(
            abs(point.dipole_matrix[2, 1, 0])
        )


def test_sigma_channel_interpolation_and_matched_response():
    data = H2PlusSigmaChannels(
        [1.0, 2.0, 3.0],
        [[-0.5, 0.5], [-0.6, 0.2], [-0.7, -0.1]],
        [1.0, 1.2, 1.4],
    )
    energies, dipoles = data.interpolate([1.5, 2.5])
    np.testing.assert_allclose(energies, [[-0.55, 0.35], [-0.65, 0.05]])
    np.testing.assert_allclose(dipoles, [1.1, 1.3])
    for points in ([0.9, 2.5], [1.5, 3.1]):
        with pytest.raises(ValueError, match="cover the nuclear radial grid"):
            data.interpolate(points)

    for omega in (0.0, 0.1):
        surfaces = data.to_vibrational_rotor_surfaces(frequency=omega)
        gap = np.diff(data.electronic_energy, axis=1).ravel()
        expected = 2 * gap * data.transition_dipole**2 / (gap**2 - omega**2)
        np.testing.assert_allclose(
            surfaces.electronic_energy, data.electronic_energy[:, 0]
        )
        np.testing.assert_allclose(surfaces.polarizability_parallel, expected)
        np.testing.assert_array_equal(surfaces.polarizability_perpendicular, 0.0)
        assert surfaces.transitions.state_labels == data.state_labels[1:]
        np.testing.assert_array_equal(
            surfaces.transitions.transition_dipoles[:, 0, 2], data.transition_dipole
        )
        assert surfaces.response_frequency == omega

    with pytest.raises(ValueError, match="sigma-channel resonance"):
        data.to_vibrational_rotor_surfaces(frequency=0.7)


def test_gto_sigma_channels_support_a_single_radial_point():
    data = compute_h2plus_gto_sigma_channels(
        basis="sto-3g", radial_range=(2.0, 2.0, 0.1)
    )
    energies, dipoles = data.interpolate([np.nextafter(2.0, np.inf)])
    np.testing.assert_array_equal(energies, data.electronic_energy)
    np.testing.assert_array_equal(dipoles, data.transition_dipole)


def test_stored_sigma_orbitals_reproduce_signed_dipoles():
    data = compute_h2plus_gto_sigma_channels(
        basis="cc-pVDZ", radial_grid=[1.5, 2.1], include_orbitals=True
    )
    orbitals = data.electronic_orbitals
    assert orbitals.state_labels == ("2p_sigma_u",)
    assert orbitals.coefficients.shape == (2, 10, 2)
    assert not orbitals.coefficients.flags.writeable
    assert data.to_vibrational_rotor_surfaces().orbitals is orbitals

    for i, radius in enumerate(data.internuclear_distance):
        molecule = orbitals.molecule_at_radius(radius)
        coefficients = orbitals.coefficients[i]
        overlap = molecule.intor_symmetric("int1e_ovlp")
        np.testing.assert_allclose(
            coefficients.T @ overlap @ coefficients, np.eye(2), atol=1e-13
        )
        z = molecule.intor_symmetric("int1e_r", comp=3)[2]
        dipole = -coefficients[:, 1] @ z @ coefficients[:, 0]
        assert dipole == pytest.approx(data.transition_dipole[i], abs=1e-13)

    with pytest.raises(ValueError, match="radial grid"):
        replace(data, electronic_orbitals=orbitals.on_grid([1.5]))
    with pytest.raises(ValueError, match="state labels"):
        replace(data, electronic_orbitals=replace(orbitals, state_labels=("other",)))
