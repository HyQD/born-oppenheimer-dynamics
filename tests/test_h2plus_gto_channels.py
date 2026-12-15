from dataclasses import replace

import numpy as np
import pytest

from born_oppenheimer_dynamics.electronic_structure import (
    H2PlusElectronicChannels,
    compute_h2plus_gto,
    compute_h2plus_gto_channels,
    compute_h2plus_gto_sigma_channels,
)


def test_two_sigma_channels_recover_existing_energies_and_signed_dipoles():
    options = {
        "basis": "cc-pVDZ",
        "radial_grid": [1.5, 2.0, 2.5],
        "include_orbitals": True,
    }
    two_state = compute_h2plus_gto_sigma_channels(**options)
    recovered = H2PlusElectronicChannels.from_sigma_channels(two_state)
    expanded = compute_h2plus_gto_channels(**options)

    assert expanded.state_labels == recovered.state_labels
    np.testing.assert_array_equal(expanded.lambda_values, [0, 0])
    np.testing.assert_array_equal(expanded.inversion_parity, [1, -1])
    np.testing.assert_allclose(expanded.electronic_energy, recovered.electronic_energy)
    np.testing.assert_allclose(expanded.dipole_matrix, recovered.dipole_matrix)
    np.testing.assert_allclose(
        expanded.orbitals.coefficients, recovered.orbitals.coefficients
    )
    surfaces = expanded.to_vibrational_rotor_surfaces(frequency=0.057)
    assert surfaces.orbitals is expanded.orbitals
    assert surfaces.transitions.state_labels == expanded.state_labels[1:]


def test_full_dipole_matrix_uses_phase_tracked_sigma_and_pi_orbitals():
    channels = compute_h2plus_gto_channels(
        basis="cc-pVDZ",
        radial_grid=[1.6, 2.0, 2.4],
        n_sigma_g=2,
        n_sigma_u=2,
        n_pi_g=1,
        n_pi_u=1,
        include_orbitals=True,
    )
    np.testing.assert_array_equal(channels.lambda_values, [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(channels.inversion_parity, [1, 1, -1, -1, 1, -1])
    assert channels.orbitals.state_labels == channels.state_labels[1:]
    assert min(channels.metadata["minimum_channel_tracking_overlap"]) > 0.95
    # Exercise excited-to-excited couplings in both angular sectors.
    assert abs(channels.dipole_matrix[1, 2, 4, 0]) > 0.5
    assert abs(channels.dipole_matrix[1, 4, 5, 2]) > 0.5
    np.testing.assert_array_equal(channels.dipole_matrix[..., 1], 0)
    for i, radius in enumerate(channels.internuclear_distance):
        molecule = channels.orbitals.molecule_at_radius(radius)
        coefficients = channels.orbitals.coefficients[i]
        position = molecule.intor_symmetric("int1e_r", comp=3)
        expected = -np.einsum("pa,xpq,qb->abx", coefficients, position, coefficients)
        np.testing.assert_allclose(channels.dipole_matrix[i], expected, atol=1e-13)


def test_delta_channels_match_signed_ao_dipoles_and_preserve_ground_response():
    options = {
        "basis": "aug-cc-pVTZ",
        "radial_grid": [1.6, 2.0, 2.4],
        "n_pi_g": 1,
        "n_pi_u": 1,
    }
    sigma_pi = compute_h2plus_gto_channels(**options)
    channels = compute_h2plus_gto_channels(
        **options, n_delta_g="all", n_delta_u=1, include_orbitals=True
    )
    assert channels.state_labels[-3:] == ("delta_g_x_1", "delta_g_x_2", "delta_u_x_1")
    np.testing.assert_array_equal(channels.lambda_values, [0, 0, 1, 1, 2, 2, 2])
    np.testing.assert_array_equal(channels.inversion_parity, [1, -1, 1, -1, 1, 1, -1])
    np.testing.assert_array_equal(channels.dipole_matrix[:, :2, 4:], 0)
    np.testing.assert_array_equal(channels.dipole_matrix[..., 1], 0)
    assert abs(channels.dipole_matrix[1, 3, 4, 0]) > 0.1
    assert abs(channels.dipole_matrix[1, 2, 6, 0]) > 0.1
    assert abs(channels.dipole_matrix[1, 4, 6, 2]) > 0.1

    for i, radius in enumerate(channels.internuclear_distance):
        molecule = channels.orbitals.molecule_at_radius(radius)
        coefficients = channels.orbitals.coefficients[i]
        position = molecule.intor_symmetric("int1e_r", comp=3)
        expected = -np.einsum("pa,xpq,qb->abx", coefficients, position, coefficients)
        np.testing.assert_allclose(channels.dipole_matrix[i], expected, atol=1e-13)

    baseline = sigma_pi.to_vibrational_rotor_surfaces(frequency=0.057)
    response = channels.to_vibrational_rotor_surfaces(frequency=0.057)
    np.testing.assert_array_equal(
        response.polarizability_parallel, baseline.polarizability_parallel
    )
    np.testing.assert_array_equal(
        response.polarizability_perpendicular, baseline.polarizability_perpendicular
    )


def test_all_channels_use_the_common_retained_overlap_rank():
    options = {
        "basis": "aug-cc-pVTZ",
        "radial_grid": [0.07, 2.0],
        "linear_dependence_threshold": 1e-3,
    }
    # The innermost geometry limits the rank of all sectors except Delta_g.
    channels = compute_h2plus_gto_channels(
        **options,
        n_sigma_g="all",
        n_sigma_u="all",
        n_pi_g="all",
        n_pi_u="all",
        n_delta_g="all",
        n_delta_u="all",
    )
    np.testing.assert_array_equal(
        channels.lambda_values, np.repeat([0, 0, 1, 1, 2, 2], [6, 4, 2, 4, 2, 1])
    )
    np.testing.assert_array_equal(
        channels.inversion_parity, np.repeat([1, -1, 1, -1, 1, -1], [6, 4, 2, 4, 2, 1])
    )
    assert channels.state_labels[0] == "1s_sigma_g"
    with pytest.raises(ValueError, match=r"2 E2ux channels.*R=0.07"):
        compute_h2plus_gto_channels(**options, n_delta_u=2)


def test_retained_channel_response_recovers_full_finite_basis_sos():
    options = {"basis": "cc-pVDZ", "radial_grid": [1.6, 2.0, 2.4]}
    channels = compute_h2plus_gto_channels(**options, n_sigma_u=3, n_pi_u=1)
    response = compute_h2plus_gto(**options, frequencies=(0.0, 0.057))
    for frequency, tensor in zip(response.frequencies, response.polarizability):
        surfaces = channels.to_vibrational_rotor_surfaces(frequency=frequency)
        np.testing.assert_allclose(surfaces.polarizability_parallel, tensor[:, 2, 2])
        np.testing.assert_allclose(
            surfaces.polarizability_perpendicular, tensor[:, 0, 0]
        )
        assert surfaces.transitions is None
        assert surfaces.orbitals is None

    gap = channels.electronic_energy[1, 1] - channels.electronic_energy[1, 0]
    with pytest.raises(ValueError, match="resonance"):
        channels.to_vibrational_rotor_surfaces(frequency=gap)


def test_unavailable_symmetry_sector_reports_geometry():
    with pytest.raises(ValueError, match=r"E1ux channels.*R=2"):
        compute_h2plus_gto_channels(basis="sto-3g", radial_grid=[2.0], n_pi_u=1)


def test_ground_only_calculation_can_retain_an_orbital():
    channels = compute_h2plus_gto_channels(
        basis="sto-3g",
        radial_grid=[1.6, 2.0],
        n_sigma_g="all",
        n_sigma_u=0,
        n_pi_g="all",
        n_pi_u="all",
        include_orbitals=True,
    )
    assert channels.orbitals.state_labels == ()
    assert channels.orbitals.coefficients.shape == (2, 2, 1)
    surfaces = channels.to_vibrational_rotor_surfaces(frequency=0.057)
    np.testing.assert_array_equal(surfaces.polarizability_parallel, 0.0)
    np.testing.assert_array_equal(surfaces.polarizability_perpendicular, 0.0)


def test_all_sigma_g_requires_a_retained_ground_channel():
    with pytest.raises(ValueError, match="at least one A1g channel to survive"):
        compute_h2plus_gto_channels(
            basis="sto-3g",
            radial_grid=[2.0],
            n_sigma_g="all",
            linear_dependence_threshold=3.0,
        )


def test_supplied_dipoles_enforce_axial_selection_rules():
    channels = H2PlusElectronicChannels(
        [1.5, 2.0],
        [[-0.6, -0.3], [-0.6, -0.4]],
        np.zeros((2, 2, 2, 3)),
        ("sigma_g", "pi_u_x"),
        (0, 1),
        (1, -1),
    )
    dipoles = channels.dipole_matrix.copy()
    dipoles[:, 0, 1, 2] = dipoles[:, 1, 0, 2] = 1e-14
    np.testing.assert_array_equal(
        replace(channels, dipole_matrix=dipoles).dipole_matrix, 0.0
    )
    dipoles[:, 0, 1, 2] = dipoles[:, 1, 0, 2] = 1.0
    with pytest.raises(ValueError, match="selection rules"):
        replace(channels, dipole_matrix=dipoles)
