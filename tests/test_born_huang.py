import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import roots_legendre

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    BornHuangResult,
    DiatomicMolecule,
    ElectronicOrbitals,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
    VibrationalRotorDiatomic,
    compute_h2plus_gto_channels,
)


@pytest.fixture
def channels():
    radius = np.array([0.1, 1.0, 2.0, 3.0, 4.0])
    ground = -0.6 + 0.1 * (radius - 2.0) ** 2
    return H2PlusSigmaChannels(
        radius, np.column_stack((ground, ground + 0.42)), np.full_like(radius, 0.9)
    )


def test_field_free_ground_state_matches_undressed_rotor(channels, tmp_path):
    options = dict(
        r_max=4.0,
        element_size=2.0,
        n_points=5,
        final_time=0.2,
        time_step=0.05,
        sample_interval=2,
    )
    calculation = BornHuangDiatomic(channels, j_max=4, **options)
    result = calculation.run(snapshot_times=(0.05, 0.2))
    reference = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        channels.to_vibrational_rotor_surfaces(),
        l_max=4,
        **options,
    ).run()

    np.testing.assert_array_equal(result.electronic_channel, [0, 1, 0, 1, 0])
    np.testing.assert_array_equal(result.times, reference.times)
    np.testing.assert_allclose(result.norms, 1.0, atol=1e-13)
    np.testing.assert_array_equal(result.electronic_populations[:, 1], 0.0)
    np.testing.assert_array_equal(result.electronic_dipole, 0.0)
    np.testing.assert_allclose(result.radial_probability, reference.radial_probability)
    np.testing.assert_allclose(
        result.expectation_cos_theta_squared, reference.expectation_cos_theta_squared
    )
    np.testing.assert_allclose(
        result.radial_probability @ result.radial_weights, result.norms, atol=1e-13
    )
    assert [snapshot.time for snapshot in result.snapshots] == pytest.approx([0.05, 0.2])
    np.testing.assert_array_equal(result.snapshots[-1].nuclear_state, result.final_state)

    archive = tmp_path / "born_huang.npz"
    result.save(archive)
    with np.load(archive, allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["snapshot_nuclear_states"][-1], result.final_state)
        np.testing.assert_array_equal(stored["electronic_channel"], result.electronic_channel)
    restored = BornHuangResult.from_npz(archive)
    assert restored.electronic_orbitals is None
    assert [snapshot.time for snapshot in restored.snapshots] == pytest.approx([0.05, 0.2])
    np.testing.assert_array_equal(restored.snapshots[-1].nuclear_state, result.final_state)

    # The original two-channel archives predate channel labels and radial modes.
    with np.load(archive, allow_pickle=False) as stored:
        legacy = {
            key: stored[key]
            for key in stored.files
            if key not in {"state_labels", "lambda_values", "radial_kinetic", "rotational"}
        }
    np.savez(archive, **legacy)
    restored_legacy = BornHuangResult.from_npz(archive)
    assert restored_legacy.state_labels == channels.state_labels
    assert restored_legacy.snapshots[0].lambda_values == (0, 0)
    assert restored_legacy.radial_kinetic == "uncoupled"
    assert not restored_legacy.rotational

    with pytest.raises(ValueError, match="propagation time grid"):
        calculation.run(snapshot_times=(0.06,))


def test_orbitals_and_snapshots_roundtrip(channels, tmp_path):
    radii = channels.internuclear_distance.copy()
    # A stored geometry can differ from its matched DVR node by roundoff.
    radii[2] = np.nextafter(radii[2], np.inf)
    orbitals = ElectronicOrbitals(
        radii,
        np.broadcast_to([[0.4, 0.6], [0.4, -0.6]], (len(radii), 2, 2)),
        ("2p_sigma_u",),
        "H S\n  1.0  1.0\n",
    )
    surfaces = H2PlusSigmaChannels(
        radii,
        channels.electronic_energy,
        channels.transition_dipole,
        electronic_orbitals=orbitals,
    )
    calculation = BornHuangDiatomic(
        surfaces,
        n_elements=1,
        n_points=3,
        j_max=1,
        fields=lambda _: 0.1,
        final_time=0.2,
        time_step=0.1,
    )
    result = calculation.run(snapshot_times=(0.1, 0.2))
    path = tmp_path / "born_huang_orbitals.npz"
    result.save(path)
    restored = BornHuangResult.from_npz(path)

    np.testing.assert_array_equal(restored.radial_grid, [2.0])
    np.testing.assert_array_equal(restored.electronic_orbitals.internuclear_distance, radii[2:3])
    np.testing.assert_array_equal(restored.electronic_orbitals.coefficients, orbitals.coefficients[2:3])
    assert restored.electronic_orbitals.state_labels == orbitals.state_labels
    assert restored.electronic_orbitals.basis_text == orbitals.basis_text
    assert restored.time_step == result.time_step
    assert restored.n_steps == result.n_steps
    np.testing.assert_array_equal(restored.final_state, result.final_state)
    np.testing.assert_array_equal(
        restored.snapshots[0].born_huang_channels([0, np.pi / 4]),
        result.snapshots[0].born_huang_channels([0, np.pi / 4]),
    )


def test_explicit_dipole_matches_dense_two_level_propagation(channels):
    field = 0.18
    # Three Lobatto nodes in one element leave a single interior radius.
    calculation = BornHuangDiatomic(
        channels,
        r_max=4.0,
        n_elements=1,
        n_points=3,
        j_max=1,
        fields=lambda _: field,
        final_time=4.0,
        time_step=0.1,
    )
    result = calculation.run(snapshot_times=(calculation.final_time,))
    dipole = 0.9 / np.sqrt(3)
    hamiltonian = np.diag(calculation.field_free_blocks[:, 0, 0])
    hamiltonian[0, 1] = hamiltonian[1, 0] = -field * dipole
    step = 0.5j * calculation.time_step * hamiltonian
    cayley_step = np.linalg.solve(np.eye(2) + step, np.eye(2) - step)
    expected = np.linalg.matrix_power(cayley_step, calculation.n_steps) @ (
        calculation.initial_state[:, 0]
    )

    np.testing.assert_allclose(
        result.final_state[:, 0] * np.sqrt(result.radial_weights[0]),
        expected,
        atol=1e-12,
    )
    np.testing.assert_allclose(result.electronic_populations[-1], np.abs(expected) ** 2)
    np.testing.assert_allclose(result.norms, 1.0, atol=1e-12)
    assert result.electronic_dipole[-1] == pytest.approx(
        2 * dipole * np.real(np.conj(expected[0]) * expected[1])
    )
    amplitudes = result.snapshots[0].born_huang_channels([0.0, np.pi])
    assert amplitudes.shape == (2, 1, 2)
    np.testing.assert_allclose(amplitudes[0, 0, 0], amplitudes[0, 0, 1])
    np.testing.assert_allclose(amplitudes[1, 0, 0], -amplitudes[1, 0, 1])


def test_cap_keeps_channel_populations_unnormalized(channels):
    calculation = BornHuangDiatomic(
        channels,
        r_max=4.0,
        element_size=2.0,
        n_points=5,
        j_max=0,
        cap=lambda r, _: np.full_like(r, -0.05j, dtype=complex),
        final_time=0.4,
        time_step=0.1,
    )
    result = calculation.run()
    eigenvalue = calculation.initial_energy - 0.05j
    shift = 0.5j * calculation.time_step * eigenvalue
    norm_per_step = abs((1 - shift) / (1 + shift)) ** 2
    np.testing.assert_allclose(result.norms, norm_per_step ** np.arange(len(result.times)))
    np.testing.assert_array_equal(result.electronic_populations[:, 1], 0.0)
    np.testing.assert_allclose(result.expectation_cos_theta_squared, result.norms / 3)


def test_full_electronic_dipole_with_pi_matches_dense_propagation(channels, tmp_path):
    radius = channels.internuclear_distance
    energy = channels.electronic_energy[:, :1] + [0.0, 0.27, 0.42, 0.61]
    dipoles = np.zeros((len(radius), 4, 4, 3))
    dipoles[:, :2, 2, 2] = [0.9, 0.7]
    dipoles[:, :2, 3, 0] = [0.8, -0.3]
    dipoles += dipoles.swapaxes(1, 2).copy()
    data = H2PlusElectronicChannels(
        radius, energy, dipoles, ("g", "g2", "u", "pi_u"), (0, 0, 0, 1), (1, 1, -1, -1)
    )
    field = 0.18
    calculation = BornHuangDiatomic(
        data,
        r_max=4.0,
        n_elements=1,
        n_points=3,
        j_max=1,
        fields=lambda _: field,
        final_time=4.0,
        time_step=0.1,
    )
    result = calculation.run(snapshot_times=(calculation.final_time,))

    np.testing.assert_array_equal(result.j, [0, 0, 1, 1])
    np.testing.assert_array_equal(result.electronic_channel, [0, 1, 2, 3])
    diagonal = calculation.field_free_blocks[:, 0, 0]
    rotation = 1 / (2 * calculation.reduced_mass * calculation.r[0] ** 2)
    np.testing.assert_allclose(
        diagonal - diagonal[0], [0, 0.27, 0.42 + 2 * rotation, 0.61 + rotation]
    )
    lab_dipole = np.zeros((4, 4))
    lab_dipole[:2, 2] = np.array([0.9, 0.7]) / np.sqrt(3)
    lab_dipole[:2, 3] = np.array([0.8, -0.3]) * np.sqrt(2 / 3)
    lab_dipole += lab_dipole.T.copy()
    step = 0.5j * calculation.time_step * (np.diag(diagonal) - field * lab_dipole)
    cayley_step = np.linalg.solve(np.eye(4) + step, np.eye(4) - step)
    expected = np.linalg.matrix_power(cayley_step, calculation.n_steps)[:, 0]
    np.testing.assert_allclose(
        result.final_state[:, 0] * np.sqrt(result.radial_weights[0]), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        result.electronic_populations[-1], abs(expected) ** 2, atol=1e-12
    )
    np.testing.assert_allclose(result.norms, 1.0, atol=1e-12)

    path = tmp_path / "multi_channel.npz"
    result.save(path)
    restored = BornHuangResult.from_npz(path)
    assert restored.state_labels == data.state_labels
    np.testing.assert_array_equal(restored.lambda_values, data.lambda_values)
    angles = [0.0, np.pi / 2, np.pi]
    amplitudes = restored.snapshots[0].born_huang_channels(angles)
    assert amplitudes.shape == (4, 1, 3)
    np.testing.assert_allclose(amplitudes[3, 0, [0, 2]], 0.0, atol=1e-15)
    assert abs(amplitudes[3, 0, 1]) > 0

    cos_theta, weights = roots_legendre(4)
    amplitudes = restored.snapshots[0].born_huang_channels(np.arccos(cos_theta))
    radial_mass = restored.radial_weights * restored.radial_grid**2
    angular_density = np.einsum("nra,r->a", np.abs(amplitudes)**2, radial_mass)
    assert 2 * np.pi * np.dot(weights, angular_density) == pytest.approx(result.norms[-1])
    assert 2 * np.pi * np.dot(weights, angular_density * cos_theta**2) == pytest.approx(
        result.expectation_cos_theta_squared[-1]
    )


def test_delta_channels_propagate_and_reconstruct_populations(channels, tmp_path):
    radius = channels.internuclear_distance
    energies = channels.electronic_energy[:, :1] + [0.0, 0.4, 0.6, 0.8]
    dipoles = np.zeros((len(radius), 4, 4, 3))
    dipoles[:, 0, 1, 0] = 0.8  # Sigma_g to Pi_u
    dipoles[:, 1, 2, 0] = 0.7  # Pi_u to Delta_g
    dipoles[:, 2, 3, 2] = 0.6  # Delta_g to Delta_u
    dipoles += dipoles.swapaxes(1, 2).copy()
    data = H2PlusElectronicChannels(
        radius,
        energies,
        dipoles,
        ("sigma_g", "pi_u", "delta_g", "delta_u"),
        (0, 1, 2, 2),
        (1, -1, 1, -1),
    )
    calculation = BornHuangDiatomic(
        data,
        r_max=4.0,
        n_elements=1,
        n_points=3,
        j_max=3,
        fields=lambda _: 0.18,
        final_time=4.0,
        time_step=0.1,
    )
    result = calculation.run(snapshot_times=(calculation.final_time,))
    np.testing.assert_array_equal(result.j[result.electronic_channel == 2], [2])
    np.testing.assert_array_equal(result.j[result.electronic_channel == 3], [3])
    np.testing.assert_array_equal(result.electronic_populations[0, 2:], 0.0)
    assert np.all(result.electronic_populations[-1, 2:] > 1e-8)
    np.testing.assert_allclose(result.norms, 1.0, atol=1e-12)

    archive = tmp_path / "delta_channels.npz"
    result.save(archive)
    restored = BornHuangResult.from_npz(archive)
    assert restored.lambda_values == (0, 1, 2, 2)
    snapshot = restored.snapshots[0]
    assert snapshot.state_labels == data.state_labels
    cos_theta, weights = roots_legendre(5)
    density = np.abs(snapshot.born_huang_channels(np.arccos(cos_theta))) ** 2
    radial_measure = restored.radial_grid**2 * restored.radial_weights
    populations = 2 * np.pi * np.einsum("nra,r,a->n", density, radial_measure, weights)
    np.testing.assert_allclose(populations, result.electronic_populations[-1])


def test_radial_modes_and_coupled_propagation(tmp_path):
    grid_options = dict(nodes=(0, 4), n_points=7)
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    surfaces = compute_h2plus_gto_channels(
        basis="cc-pVDZ", radial_grid=grid.r[1:],
        n_sigma_g=2, n_sigma_u=2, n_pi_g=1, n_pi_u=1, include_orbitals=True,
    )
    field = 0.1
    options = dict(
        **grid_options, j_max=2, fields=lambda _: field,
        cap=lambda r, _: np.full_like(r, -0.05j, dtype=complex),
        final_time=0.4, time_step=0.1,
    )
    baseline = BornHuangDiatomic(surfaces, **options)
    diagonal = BornHuangDiatomic(surfaces, **options, dboc=True)
    coupled = BornHuangDiatomic(surfaces, **options, full_radial=True)
    both = BornHuangDiatomic(surfaces, **options, dboc=True, full_radial=True)
    assert baseline.radial_kinetic == "uncoupled"
    assert diagonal.radial_kinetic == "dboc"
    assert both.radial_kinetic == coupled.radial_kinetic == "coupled"
    assert baseline.initial_energy < coupled.initial_energy < diagonal.initial_energy

    h0 = coupled.field_free_matrix.toarray()
    np.testing.assert_array_equal(h0, both.field_free_matrix.toarray())
    rows = np.repeat(coupled.j, len(coupled.r))
    np.testing.assert_array_equal(h0[rows[:, None] != rows], 0)
    np.testing.assert_array_equal(h0, h0.T)
    assert np.linalg.norm(coupled.initial_state[1]) > 1e-6
    np.testing.assert_array_equal(coupled.initial_state[coupled.j > 0], 0)

    n_r = len(coupled.r)
    for row, block in enumerate(diagonal.field_free_blocks):
        start = row * n_r
        np.testing.assert_allclose(block, h0[start:start + n_r, start:start + n_r])
    h = h0 + np.diag(np.tile(coupled.cap_potential, len(coupled.j)))
    h -= field * coupled._dipole_operator.toarray()
    identity = np.eye(len(h))
    scaled = 0.5j * coupled.time_step * h
    cayley = np.linalg.solve(identity + scaled, identity - scaled)
    expected = np.linalg.matrix_power(cayley, coupled.n_steps) @ coupled.initial_state.ravel()

    result = coupled.run()
    final = (result.final_state * np.sqrt(result.radial_weights)).ravel()
    np.testing.assert_allclose(final, expected, atol=1e-12, rtol=0)
    assert result.norms[-1] < 1
    archive = tmp_path / "radial_couplings.npz"
    result.save(archive)
    assert BornHuangResult.from_npz(archive).radial_kinetic == "coupled"


def test_radial_projection_requires_stored_orbitals(channels):
    with pytest.raises(ValueError, match="include_orbitals=True"):
        BornHuangDiatomic(
            channels, n_elements=1, n_points=5, final_time=0.1, time_step=0.1,
            dboc=True,
        )


def test_rotational_option_adds_field_free_couplings_at_fixed_j_and_radius(tmp_path):
    grid_options = dict(nodes=(0, 4), n_points=7)
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    surfaces = compute_h2plus_gto_channels(
        basis="cc-pVDZ", radial_grid=grid.r[1:],
        n_sigma_g=2, n_sigma_u=2, n_pi_g=1, n_pi_u=1, include_orbitals=True,
    )
    options = dict(**grid_options, j_max=2, final_time=0.4, time_step=0.1)
    baseline = BornHuangDiatomic(surfaces, **options)
    rotational = BornHuangDiatomic(surfaces, **options, rotational=True)
    full_radial = BornHuangDiatomic(surfaces, **options, full_radial=True)
    combined = BornHuangDiatomic(
        surfaces, **options, rotational=True, full_radial=True,
    )
    correction = rotational.field_free_matrix.toarray() - block_diag(
        *baseline.field_free_blocks
    )
    np.testing.assert_allclose(
        combined.field_free_matrix.toarray() - full_radial.field_free_matrix.toarray(),
        correction, atol=2e-14, rtol=0,
    )
    n_r = len(rotational.r)
    rows = np.repeat(rotational.j, n_r)
    radii = np.tile(np.arange(n_r), len(rotational.j))
    np.testing.assert_array_equal(
        correction[(rows[:, None] != rows) | (radii[:, None] != radii)], 0,
    )
    row_projections = np.asarray(rotational.lambda_values)[rotational.electronic_channel]
    projections = np.repeat(row_projections, n_r)
    sigma_pi = (
        (rows[:, None] == 2) & (rows == 2) & (projections[:, None] == 0) & (projections == 1)
    )
    assert np.max(np.abs(correction[sigma_pi])) > 1e-6
    assert rotational.initial_energy > baseline.initial_energy

    result = rotational.run()
    np.testing.assert_allclose(result.norms, 1, atol=1e-12, rtol=0)
    assert result.rotational and result.radial_kinetic == "uncoupled"
    archive = tmp_path / "rotational.npz"
    result.save(archive)
    assert BornHuangResult.from_npz(archive).rotational
