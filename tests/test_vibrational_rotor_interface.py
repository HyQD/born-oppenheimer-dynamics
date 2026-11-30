import numpy as np
import pytest
from electromagnetic_fields.dipole_fields import SineSquareLaser

from born_oppenheimer_dynamics import (
    DiatomicElectronicData,
    ElectronicTransitions,
    compute_h2plus_gto,
)
from born_oppenheimer_dynamics.vibrational_rotor import (
    CubicCAP,
    DiatomicMolecule,
    DiatomicSurfaces,
    VibrationalRotorDiatomic,
)


@pytest.fixture
def distance():
    return np.linspace(0.1, 6.0, 60)


@pytest.fixture
def homonuclear_surfaces(distance):
    return DiatomicSurfaces(
        distance,
        0.1 * (distance - 2.0) ** 2,
        polarizability_parallel=np.full_like(distance, 2.0),
        polarizability_perpendicular=np.ones_like(distance),
    )


def test_field_free_ground_state_uses_even_sector_and_stays_stationary(
    homonuclear_surfaces,
    tmp_path,
):
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        homonuclear_surfaces,
        nodes=[0.0, 3.0, 6.0],
        n_points=7,
        l_max=4,
        initial_state="groundstate",
        final_time=0.2,
        time_step=0.05,
    )

    result = calculation.run()

    np.testing.assert_array_equal(calculation.ell, [0, 2, 4])
    assert calculation.angular_sector == "even"
    np.testing.assert_allclose(result.norms, 1.0, atol=2e-14)
    np.testing.assert_allclose(result.expectation_r, result.expectation_r[0])
    np.testing.assert_allclose(result.expectation_cos_theta, 0.0, atol=1e-15)
    np.testing.assert_allclose(result.expectation_cos_theta_squared, 1 / 3)
    np.testing.assert_allclose(
        result.expectation_r_cos_theta_squared,
        result.expectation_r / 3,
    )
    assert result.radial_probability.shape == (
        len(result.times),
        len(result.radial_grid),
    )
    np.testing.assert_allclose(
        result.radial_probability @ result.radial_weights,
        result.norms,
        atol=2e-14,
    )
    np.testing.assert_allclose(
        (result.radial_probability * result.radial_grid[None, :])
        @ result.radial_weights,
        result.expectation_r,
        atol=2e-14,
    )
    output_path = tmp_path / "result.npz"
    result.save(output_path)
    with np.load(output_path) as stored:
        np.testing.assert_array_equal(
            stored["radial_probability"], result.radial_probability
        )
        np.testing.assert_array_equal(
            stored["expectation_r_cos_theta_squared"],
            result.expectation_r_cos_theta_squared,
        )
    assert set(result.solver_methods[1:]) == {"field-free"}


def test_dressing_and_off_stride_snapshots(distance, tmp_path):
    dipoles = np.broadcast_to(np.eye(3), (len(distance), 3, 3))
    transitions = ElectronicTransitions(
        distance, np.full((len(distance), 3), 2.0), dipoles, ("x", "y", "z")
    )
    surfaces = DiatomicSurfaces(
        distance,
        0.1 * (distance - 2.0) ** 2,
        polarizability_parallel=np.ones_like(distance),
        polarizability_perpendicular=np.ones_like(distance),
        transitions=transitions,
        response_frequency=0.0,
    )
    calculation = VibrationalRotorDiatomic(
        ("H-1", "H-1"),
        surfaces,
        r_max=6.0,
        n_elements=2,
        n_points=5,
        l_max=2,
        fields=lambda t: 0.1 + t,
        final_time=0.2,
        time_step=0.05,
        sample_interval=2,
    )

    result = calculation.run(sample_dressing=True, snapshot_times=(0.05, 0.2))
    bare = calculation.run(snapshot_times=(0.05,))
    np.testing.assert_allclose(result.times, [0.0, 0.1, 0.2])
    assert result.dressing_state_labels == ("x", "y", "z")
    assert result.dressing_coefficients.shape == (3, 3, len(result.radial_grid), 3)
    np.testing.assert_allclose(
        result.dressing_coefficients[:, 0, :, 0],
        np.broadcast_to(result.electric_field[:, None] / 2, (3, len(result.radial_grid))),
    )
    np.testing.assert_array_equal(result.final_state, bare.final_state)
    assert result.snapshots[0].time == pytest.approx(0.05)
    np.testing.assert_allclose(result.snapshots[0].dressing_coefficients[2, :, 2], 0.075)
    np.testing.assert_array_equal(result.snapshots[1].nuclear_state, result.final_state)

    theta = [0, np.pi / 2, np.pi]
    bare_channels = bare.snapshots[0].born_huang_channels(theta)
    channels = result.snapshots[0].born_huang_channels(theta)
    np.testing.assert_allclose(channels[0], np.cos(0.075) * bare_channels[0])
    np.testing.assert_allclose(
        channels[1], -np.sin(0.075) * bare_channels[0] * np.sin(theta)
    )
    np.testing.assert_allclose(channels[2], 0.0)
    np.testing.assert_allclose(
        channels[3], np.sin(0.075) * bare_channels[0] * np.cos(theta)
    )
    np.testing.assert_allclose(
        np.sum(abs(channels) ** 2, axis=0), abs(bare_channels[0]) ** 2
    )
    azimuth_channels = result.snapshots[0].born_huang_channels(
        theta, body_azimuth=np.pi / 2
    )
    np.testing.assert_allclose(azimuth_channels[1], 0.0, atol=1e-17)
    np.testing.assert_allclose(azimuth_channels[2], -channels[1])

    path = tmp_path / "dressed_result.npz"
    result.save(path)
    with np.load(path, allow_pickle=False) as stored:
        np.testing.assert_allclose(stored["snapshot_times"], [0.05, 0.2])
        np.testing.assert_array_equal(
            stored["dressing_coefficients"], result.dressing_coefficients
        )
        np.testing.assert_array_equal(
            stored["snapshot_dressing_coefficients"][0],
            result.snapshots[0].dressing_coefficients,
        )

    with pytest.raises(ValueError, match="not on the propagation time grid"):
        calculation.run(snapshot_times=(0.06,))


def test_h2plus_snapshot_density_uses_archived_gto_orbitals(tmp_path):
    grid_options = {"r_max": 4.0, "element_size": 2.0, "n_points": 5}
    grid = VibrationalRotorDiatomic.make_radial_grid(**grid_options)
    data = compute_h2plus_gto(
        basis="sto-3g", radial_grid=grid.r[1:], include_orbitals=True
    )
    path = tmp_path / "electronic_orbitals.npz"
    data.save(path)
    restored = DiatomicElectronicData.from_npz(path)
    calculation = VibrationalRotorDiatomic(
        ("H-1", "H-1"),
        restored.to_diatomic_surfaces(),
        **grid_options,
        l_max=2,
        fields=lambda t: 0.02,
        final_time=0.1,
        time_step=0.05,
        sample_interval=2,
    )
    dressed = calculation.run(sample_dressing=True, snapshot_times=(0.05, 0.1))
    bare = calculation.run(snapshot_times=(0.05,))

    assert dressed.snapshots[0].time == pytest.approx(0.05)
    assert dressed.snapshots[0].electronic_orbitals is restored.orbitals
    assert dressed.snapshots[1].electronic_orbitals is restored.orbitals
    np.testing.assert_array_equal(dressed.snapshots[0].radial_weights, dressed.radial_weights)

    points = np.array([[0.0, 0.0, -0.8], [0.0, 0.0, 0.8]])
    bare_density = bare.snapshots[0].electronic_density(points)
    dressed_density = dressed.snapshots[0].electronic_density(points)
    np.testing.assert_allclose(bare_density[0], bare_density[1], rtol=1e-12)
    assert dressed_density[0] > dressed_density[1] > 0.0


def test_heteronuclear_dipole_uses_full_sector(distance):
    surfaces = DiatomicSurfaces(
        distance,
        0.1 * (distance - 2.0) ** 2,
        dipole=np.full_like(distance, 0.2),
        polarizability_parallel=np.full_like(distance, 2.0),
        polarizability_perpendicular=np.ones_like(distance),
        beta_parallel=np.full_like(distance, 0.1),
        beta_perpendicular=np.full_like(distance, 0.05),
    )
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("Li-7", "H-1")),
        surfaces,
        nodes=[0.0, 3.0, 6.0],
        n_points=7,
        l_max=3,
        fields=lambda time: 0.01,
        final_time=0.1,
        time_step=0.05,
    )

    result = calculation.run()

    assert calculation.angular_sector == "full"
    np.testing.assert_array_equal(calculation.ell, [0, 1, 2, 3])
    assert np.any(result.expectation_cos_theta[1:] != 0)
    np.testing.assert_allclose(result.norms, 1.0, atol=2e-12)
    weighted_final_state = (
        result.final_state * np.sqrt(result.radial_weights)[None, :]
    )
    expected_r_cos_theta_squared = np.einsum(
        "lr,lk,kr,r->",
        weighted_final_state.conj(),
        calculation.angular.cos_theta_squared,
        weighted_final_state,
        result.radial_grid,
    ).real
    assert result.expectation_r_cos_theta_squared[-1] == pytest.approx(
        expected_r_cos_theta_squared
    )


def test_heteronuclear_surface_requires_permanent_dipole(homonuclear_surfaces):
    with pytest.raises(ValueError, match="permanent-dipole"):
        VibrationalRotorDiatomic(
            DiatomicMolecule(("Li-7", "H-1")),
            homonuclear_surfaces,
            nodes=[0.0, 3.0, 6.0],
            n_points=5,
            final_time=0.1,
            time_step=0.05,
        )


def test_radial_boundary_cannot_exceed_surface_data(homonuclear_surfaces):
    with pytest.raises(ValueError, match="exceeds"):
        VibrationalRotorDiatomic(
            DiatomicMolecule(("H-1", "H-1")),
            homonuclear_surfaces,
            r_max=6.1,
            n_elements=2,
            n_points=5,
            final_time=0.1,
            time_step=0.05,
        )


def test_element_size_constructs_uniform_nodes_ending_at_r_max(
    homonuclear_surfaces,
):
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        homonuclear_surfaces,
        r_max=6.0,
        element_size=0.2,
        n_points=3,
        final_time=0.1,
        time_step=0.05,
    )

    np.testing.assert_allclose(np.diff(calculation.grid.nodes), 0.2)
    assert calculation.grid.nodes[-1] == 6.0


def test_element_size_must_divide_r_max(homonuclear_surfaces):
    with pytest.raises(ValueError, match="integer multiple"):
        VibrationalRotorDiatomic(
            DiatomicMolecule(("H-1", "H-1")),
            homonuclear_surfaces,
            r_max=6.0,
            element_size=0.7,
            n_points=3,
            final_time=0.1,
            time_step=0.05,
        )


def test_finite_pulse_support_can_define_final_time(homonuclear_surfaces):
    pulse = SineSquareLaser(
        E0=1e-3,
        omega=1.0,
        ncycles=0.1,
        gauge="length",
    )
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        homonuclear_surfaces,
        nodes=[0.0, 3.0, 6.0],
        n_points=5,
        l_max=2,
        fields=[pulse],
        time_step=0.1,
    )

    assert calculation.final_time == pytest.approx(pulse.time_support[1])
    assert calculation.time_step <= 0.1


def test_velocity_gauge_field_is_rejected(homonuclear_surfaces):
    pulse = SineSquareLaser(
        E0=1e-3,
        omega=1.0,
        ncycles=1,
        gauge="velocity",
    )
    with pytest.raises(ValueError, match="length-gauge"):
        VibrationalRotorDiatomic(
            DiatomicMolecule(("H-1", "H-1")),
            homonuclear_surfaces,
            nodes=[0.0, 3.0, 6.0],
            n_points=5,
            fields=pulse,
            final_time=0.1,
            time_step=0.05,
        )


def test_cap_is_excluded_from_initial_state_hamiltonian(homonuclear_surfaces):
    common_options = dict(
        nodes=[0.0, 3.0, 6.0],
        n_points=5,
        l_max=0,
        final_time=0.1,
        time_step=0.05,
    )
    molecule = DiatomicMolecule(("H-1", "H-1"))
    without_cap = VibrationalRotorDiatomic(
        molecule,
        homonuclear_surfaces,
        **common_options,
    )
    with_cap = VibrationalRotorDiatomic(
        molecule,
        homonuclear_surfaces,
        cap=CubicCAP(alpha=0.5, eta=0.2),
        **common_options,
    )

    np.testing.assert_array_equal(
        with_cap.field_free_blocks, without_cap.field_free_blocks
    )
    np.testing.assert_array_equal(with_cap.initial_state, without_cap.initial_state)
    assert np.iscomplexobj(with_cap.propagation_blocks)
    diagonal_difference = np.diagonal(
        with_cap.propagation_blocks - with_cap.field_free_blocks,
        axis1=1,
        axis2=2,
    )
    np.testing.assert_allclose(diagonal_difference, with_cap.cap_potential[None, :])


def test_cap_absorbs_without_normalizing_observables(homonuclear_surfaces):
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        homonuclear_surfaces,
        nodes=[0.0, 3.0, 6.0],
        n_points=3,
        l_max=0,
        initial_state=np.array([[0.0, 0.0, 1.0]]),
        cap=CubicCAP(alpha=0.5, eta=0.2),
        final_time=0.2,
        time_step=0.02,
    )

    result = calculation.run()

    assert result.norms[-1] < result.norms[0]
    assert np.all(np.diff(result.norms) <= 2e-14)
    np.testing.assert_allclose(
        (result.radial_probability * result.radial_grid[None, :])
        @ result.radial_weights,
        result.expectation_r,
    )
    assert result.expectation_r[-1] != pytest.approx(
        result.expectation_r[-1] / result.norms[-1]
    )


@pytest.mark.parametrize(
    ("cap", "exception", "message"),
    [
        (1.0, TypeError, "callable or None"),
        (lambda r, r_max: np.zeros(1), ValueError, "shape"),
        (lambda r, r_max: 1j * np.ones_like(r), ValueError, "non-positive"),
    ],
)
def test_invalid_cap_is_rejected(homonuclear_surfaces, cap, exception, message):
    with pytest.raises(exception, match=message):
        VibrationalRotorDiatomic(
            DiatomicMolecule(("H-1", "H-1")),
            homonuclear_surfaces,
            nodes=[0.0, 3.0, 6.0],
            n_points=3,
            cap=cap,
            final_time=0.1,
            time_step=0.05,
        )
