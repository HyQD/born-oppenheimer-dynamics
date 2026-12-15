from dataclasses import replace

import numpy as np
import pytest

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
    compute_h2plus_gto_channels,
)
from born_oppenheimer_dynamics.born_huang import stationary_states
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)


GRID_OPTIONS = dict(nodes=(0, 1, 4), n_points=(5, 7))
DYNAMICS_OPTIONS = dict(**GRID_OPTIONS, final_time=0.75, time_step=0.125)


@pytest.fixture(scope="module")
def channels_with_orbitals():
    grid = BornHuangDiatomic.make_radial_grid(**GRID_OPTIONS)
    return compute_h2plus_gto_channels(
        basis="cc-pVDZ",
        radial_grid=grid.r[1:],
        include_orbitals=True,
        n_sigma_g=2,
        n_sigma_u=2,
        n_pi_g=1,
        n_pi_u=1,
    )


@pytest.fixture(scope="module")
def sigma_channels():
    radii = np.linspace(0.025, 4, 100)
    ground = -0.6 + 0.1 * (radii - 2.0) ** 2
    return H2PlusSigmaChannels(
        radii, np.column_stack((ground, ground + 0.42)), np.full_like(radii, 0.9)
    )


def test_dynamics_module_preserves_previous_import_paths():
    from born_oppenheimer_dynamics.born_huang import BornHuangDiatomic as from_package
    from born_oppenheimer_dynamics.born_huang.dynamics import (
        BornHuangDiatomic as from_dynamics,
    )
    from born_oppenheimer_dynamics.born_huang.interface import (
        BornHuangDiatomic as from_interface,
    )

    assert BornHuangDiatomic is from_package is from_dynamics is from_interface


@pytest.mark.parametrize("non_adiabatic", (False, True))
def test_excited_label_matches_precomputed_stationary_state(
    channels_with_orbitals, monkeypatch, non_adiabatic,
):
    kinetic = dict(dboc=True, non_adiabatic=non_adiabatic)
    label = BornHuangStateLabel(j=2, level=1)
    state = compute_stationary_states(
        channels_with_orbitals, **GRID_OPTIONS, **kinetic, j_values=(2,), n_states=2,
    )[label]

    eigh = stationary_states.eigh
    matrix_shapes = []

    def track_eigh(matrix, *args, **kwargs):
        matrix_shapes.append(matrix.shape)
        return eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(stationary_states, "eigh", track_eigh)
    labeled = BornHuangDiatomic(
        channels_with_orbitals, **DYNAMICS_OPTIONS, **kinetic, j_max=4, initial_state=label,
    )
    n_channels, n_r = state.nuclear_state.shape
    shape = (n_channels * n_r,) * 2 if non_adiabatic else (n_channels, n_r, n_r)
    assert matrix_shapes == [shape]

    precomputed = BornHuangDiatomic(
        channels_with_orbitals, **DYNAMICS_OPTIONS, **kinetic, j_max=4, initial_state=state,
    )
    assert matrix_shapes == [shape]
    assert precomputed.initial_energy == pytest.approx(state.energy, abs=1e-13, rel=0)
    assert labeled.initial_energy == pytest.approx(state.energy, abs=1e-13, rel=0)

    start, end = 0.0, precomputed.final_time
    replay = precomputed.run(snapshot_times=(start, end))
    solved = labeled.run(snapshot_times=(start,))
    assert len(precomputed.j) > len(state.electronic_channel)
    np.testing.assert_array_equal(precomputed.initial_state[precomputed.j != label.j], 0)
    np.testing.assert_allclose(
        replay.snapshots[0].nuclear_state[precomputed.j == label.j],
        state.nuclear_state, atol=1e-13, rtol=0,
    )
    overlap = np.vdot(labeled.initial_state, precomputed.initial_state)
    assert abs(overlap) == pytest.approx(1, abs=1e-13)
    np.testing.assert_allclose(
        replay.snapshots[0].nuclear_state, overlap * solved.snapshots[0].nuclear_state,
        atol=1e-12, rtol=0,
    )
    np.testing.assert_allclose(replay.norms, 1, atol=1e-13, rtol=0)
    for observable in (replay.expectation_r, replay.expectation_cos_theta_squared):
        np.testing.assert_allclose(observable, observable[0], atol=1e-12, rtol=0)
    initial = replay.snapshots[0].nuclear_state
    final = replay.snapshots[-1].nuclear_state
    final_overlap = np.vdot(initial, final * replay.radial_weights)
    assert abs(final_overlap) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("non_adiabatic", (False, True))
def test_custom_complex_state_is_weighted_once(
    channels_with_orbitals, monkeypatch, non_adiabatic,
):
    kinetic = dict(dboc=True, non_adiabatic=non_adiabatic)
    reference = BornHuangDiatomic(
        channels_with_orbitals, **DYNAMICS_OPTIONS, **kinetic, j_max=1,
    )
    amplitudes = np.zeros(reference.initial_state.shape, dtype=complex)
    amplitudes[0] = (1 + 0.2j) * np.exp(-(reference.r - 2.0) ** 2)
    amplitudes[-1] = (0.5 - 2j) * np.exp(-(reference.r - 0.8) ** 2)
    expected = amplitudes * np.sqrt(reference.radial_weights)
    norm = np.linalg.norm(expected)
    expected /= norm

    def unexpected_eigh(*args, **kwargs):
        pytest.fail("Explicit initialization should skip the eigenvalue solve.")

    monkeypatch.setattr(stationary_states, "eigh", unexpected_eigh)
    calculation = BornHuangDiatomic(
        channels_with_orbitals, **DYNAMICS_OPTIONS, **kinetic, j_max=1,
        initial_state=amplitudes, cap=lambda r, _: -0.05j * r,
    )
    np.testing.assert_allclose(calculation.initial_state, expected, atol=1e-14, rtol=0)
    if non_adiabatic:
        applied = calculation.field_free_matrix @ expected.ravel()
    else:
        applied = calculation.field_free_blocks @ expected[..., None]
    expected_energy = np.vdot(expected, applied).real
    assert calculation.initial_energy == pytest.approx(expected_energy, abs=1e-13, rel=0)
    (snapshot,) = calculation.run(snapshot_times=(0,)).snapshots
    np.testing.assert_allclose(snapshot.nuclear_state, amplitudes / norm, atol=1e-14, rtol=0)


def test_precomputed_state_uses_target_kinetic_energy(channels_with_orbitals):
    label = BornHuangStateLabel(j=2, level=0)
    state = compute_stationary_states(
        channels_with_orbitals, **GRID_OPTIONS, j_values=(2,), n_states=1,
    )[label]
    calculation = BornHuangDiatomic(
        channels_with_orbitals, **DYNAMICS_OPTIONS, j_max=2, initial_state=state,
        dboc=True, non_adiabatic=True,
    )
    weighted = calculation.initial_state.ravel()
    expected = np.vdot(weighted, calculation.field_free_matrix @ weighted).real
    assert calculation.initial_energy == pytest.approx(expected, abs=1e-13, rel=0)
    assert abs(calculation.initial_energy - state.energy) > 1e-6


@pytest.mark.parametrize("value", ("groundstate", None, BornHuangStateLabel(j=0, level=0)))
def test_groundstate_initialization_options(sigma_channels, value):
    default = BornHuangDiatomic(sigma_channels, **DYNAMICS_OPTIONS, j_max=0)
    explicit = BornHuangDiatomic(
        sigma_channels, **DYNAMICS_OPTIONS, j_max=0, initial_state=value,
    )
    assert explicit.initial_energy == pytest.approx(default.initial_energy, abs=1e-14, rel=0)
    overlap = np.vdot(explicit.initial_state, default.initial_state)
    assert abs(overlap) == pytest.approx(1, abs=1e-13)


def test_invalid_initial_states_raise(sigma_channels):
    options = dict(**DYNAMICS_OPTIONS, j_max=2)
    reference = BornHuangDiatomic(sigma_channels, **options)
    shape = reference.initial_state.shape
    cases = (
        np.ones(shape[::-1]),
        np.zeros(shape),
        np.full(shape, np.nan),
        np.full(shape, complex(0.0, np.inf)),
        BornHuangStateLabel(j=4, level=0),
        BornHuangStateLabel(j=2, level=shape[1]),
        "excited",
    )
    for invalid in cases:
        with pytest.raises(ValueError):
            BornHuangDiatomic(sigma_channels, **options, initial_state=invalid)


def test_stationary_state_rejects_incompatible_grid_and_channel(sigma_channels):
    label = BornHuangStateLabel(j=2, level=0)
    state = compute_stationary_states(
        sigma_channels, **GRID_OPTIONS, j_values=(2,), n_states=1,
    )[label]
    smaller_grid = DYNAMICS_OPTIONS | {"n_points": (4, 6)}
    with pytest.raises(ValueError, match="grid"):
        BornHuangDiatomic(sigma_channels, **smaller_grid, j_max=2, initial_state=state)

    changed_weights = replace(state.basis, radial_weights=state.basis.radial_weights * 2)
    with pytest.raises(ValueError, match="grid|weights"):
        BornHuangDiatomic(
            sigma_channels, **DYNAMICS_OPTIONS, j_max=2,
            initial_state=replace(state, basis=changed_weights),
        )

    renamed = replace(state.basis.channels, state_labels=("different_sigma_g", "2p_sigma_u"))
    with pytest.raises(ValueError, match="channel|basis"):
        BornHuangDiatomic(renamed, **DYNAMICS_OPTIONS, j_max=2, initial_state=state)

    gerade_only = H2PlusElectronicChannels(
        renamed.internuclear_distance,
        renamed.electronic_energy[:, :1],
        renamed.dipole_matrix[:, :1, :1],
        renamed.state_labels[:1],
        renamed.lambda_values[:1],
        renamed.inversion_parity[:1],
    )
    with pytest.raises(ValueError, match="J=1"):
        BornHuangDiatomic(
            gerade_only, **DYNAMICS_OPTIONS, j_max=2,
            initial_state=BornHuangStateLabel(j=1, level=0),
        )


def test_stationary_state_rejects_changed_orbital_phase(channels_with_orbitals):
    label = BornHuangStateLabel(j=2, level=0)
    state = compute_stationary_states(
        channels_with_orbitals, **GRID_OPTIONS, j_values=(2,), n_states=1,
    )[label]
    orbitals = channels_with_orbitals.electronic_orbitals
    coefficients = orbitals.coefficients.copy()
    coefficients[:, :, 0] *= -1
    phase_flipped = replace(
        channels_with_orbitals, electronic_orbitals=replace(orbitals, coefficients=coefficients),
    )
    with pytest.raises(ValueError, match="orbital|phase|basis"):
        BornHuangDiatomic(phase_flipped, **DYNAMICS_OPTIONS, j_max=2, initial_state=state)


def test_stationary_state_checks_signed_dipoles_without_orbitals(sigma_channels):
    label = BornHuangStateLabel(j=1, level=0)
    state = compute_stationary_states(
        sigma_channels, **GRID_OPTIONS, j_values=(1,), n_states=1,
    )[label]
    copied_channels = replace(sigma_channels)
    accepted = BornHuangDiatomic(
        copied_channels, **DYNAMICS_OPTIONS, j_max=2, initial_state=state,
    )
    assert accepted.initial_energy == pytest.approx(state.energy, abs=1e-13, rel=0)

    phase_flipped = replace(sigma_channels, transition_dipole=-sigma_channels.transition_dipole)
    with pytest.raises(ValueError, match="dipole|phase|basis"):
        BornHuangDiatomic(phase_flipped, **DYNAMICS_OPTIONS, j_max=2, initial_state=state)
