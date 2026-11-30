import numpy as np
import pytest

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    BornHuangResult,
    DiatomicMolecule,
    ElectronicOrbitals,
    H2PlusSigmaChannels,
    VibrationalRotorDiatomic,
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
