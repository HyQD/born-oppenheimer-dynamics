from dataclasses import replace

import numpy as np
import pytest

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    ElectronicOrbitals,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
)
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)
from born_oppenheimer_dynamics.born_huang.transitions import (
    franck_condon_factors,
    transition_strengths,
)


GRID_OPTIONS = dict(nodes=(0, 1, 4), n_points=(4, 5))
CONSTANT_DIPOLE = 1.7


@pytest.fixture
def sigma_channels():
    grid = BornHuangDiatomic.make_radial_grid(**GRID_OPTIONS)
    r = grid.r[1:]
    ground = -0.6 + 0.08 * (r - 1.7) ** 2
    excited = -0.22 + 0.03 * (r - 2.2) ** 2
    return H2PlusSigmaChannels(
        r, np.column_stack((ground, excited)), np.full_like(r, CONSTANT_DIPOLE)
    )


def test_franck_condon_completeness_and_constant_dipole_limit(sigma_channels):
    n_r = len(sigma_channels.internuclear_distance) - 1
    states = compute_stationary_states(
        sigma_channels, j_values=(0, 1), n_states=n_r, **GRID_OPTIONS
    )
    initial = [states[BornHuangStateLabel(0, level)] for level in range(2)]
    final = [states[BornHuangStateLabel(1, level)] for level in range(n_r)]

    factors = franck_condon_factors(iter(initial), final)
    strengths = transition_strengths(initial, iter(final))

    assert factors.shape == strengths.shape == (n_r, 2)
    np.testing.assert_allclose(factors.sum(axis=0), 1.0, atol=1e-13, rtol=0)
    np.testing.assert_allclose(
        strengths, CONSTANT_DIPOLE**2 * factors / 3, atol=1e-13, rtol=0
    )


def test_varying_radial_dipole_matches_complex_quadrature(sigma_channels):
    r = sigma_channels.internuclear_distance
    data = replace(sigma_channels, transition_dipole=0.3 + 0.15 * r**2)
    states = compute_stationary_states(data, j_values=(0, 1), n_states=1, **GRID_OPTIONS)
    initial = states[BornHuangStateLabel(0, 0)]
    final = states[BornHuangStateLabel(1, 0)]
    initial = replace(
        initial, nuclear_state=initial.nuclear_state * np.exp(0.37j * r[:-1])
    )
    final = replace(
        final, nuclear_state=final.nuclear_state * np.exp(-0.21j * r[:-1] ** 2)
    )

    radial_product = final.nuclear_state[0].conj() * initial.nuclear_state[0]
    weighted_product = initial.basis.radial_weights * radial_product
    radial_overlap = np.sum(weighted_product)
    lab_dipole = np.sum(weighted_product * data.transition_dipole[:-1]) / np.sqrt(3)

    np.testing.assert_allclose(
        franck_condon_factors(initial, final), [[abs(radial_overlap) ** 2]], atol=1e-13
    )
    np.testing.assert_allclose(
        transition_strengths(initial, final), [[abs(lab_dipole) ** 2]], atol=1e-13
    )


def test_transition_strength_selection_rules(sigma_channels):
    states = compute_stationary_states(
        sigma_channels, j_values=(0, 1, 2, 3), n_states=1, **GRID_OPTIONS
    )
    initial = states[BornHuangStateLabel(0, 0)]
    final = [states[BornHuangStateLabel(j, 0)] for j in (0, 1, 2, 3)]

    strengths = transition_strengths(initial, final)

    assert strengths.shape == (4, 1)
    assert strengths[1, 0] > 0
    np.testing.assert_array_equal(strengths[[0, 2, 3]], 0)


def test_mixed_channels_interfere_before_squaring(sigma_channels):
    r = sigma_channels.internuclear_distance
    dipoles = np.zeros((len(r), 3, 3, 3))
    dipoles[:, 0, 1, 2] = np.sqrt(3)
    dipoles[:, 0, 2, 0] = np.sqrt(3 / 2)
    dipoles += dipoles.swapaxes(1, 2).copy()
    pi_energy = sigma_channels.electronic_energy[:, 1] + 0.2
    data = H2PlusElectronicChannels(
        r,
        np.column_stack((sigma_channels.electronic_energy, pi_energy)),
        dipoles,
        ("sigma_g", "sigma_u", "pi_u"),
        (0, 0, 1),
        (1, -1, -1),
    )
    states = compute_stationary_states(data, j_values=(0, 1), n_states=1, **GRID_OPTIONS)
    initial = states[BornHuangStateLabel(0, 0)]
    final = states[BornHuangStateLabel(1, 0)]
    radial = final.nuclear_state[0]
    radial_overlap = np.vdot(
        radial, initial.basis.radial_weights * initial.nuclear_state[0]
    )
    constructive = replace(
        final, nuclear_state=1j * np.stack((radial, radial)) / np.sqrt(2)
    )
    destructive = replace(
        final, nuclear_state=1j * np.stack((radial, -radial)) / np.sqrt(2)
    )
    pi_only = replace(final, nuclear_state=np.stack((np.zeros_like(radial), radial)))

    strengths = transition_strengths(initial, (constructive, destructive))

    np.testing.assert_allclose(strengths[0, 0], 2 * abs(radial_overlap) ** 2, atol=1e-13)
    np.testing.assert_allclose(strengths[1, 0], 0, atol=1e-28)
    np.testing.assert_allclose(
        franck_condon_factors(initial, pi_only), [[abs(radial_overlap) ** 2]], atol=1e-13
    )
    with pytest.raises(ValueError, match="channel"):
        franck_condon_factors(initial, constructive)


def test_signed_dipole_mismatch_rejects_transition_only(sigma_channels):
    states = compute_stationary_states(
        sigma_channels, j_values=(0, 1), n_states=1, **GRID_OPTIONS
    )
    initial = states[BornHuangStateLabel(0, 0)]
    final = states[BornHuangStateLabel(1, 0)]
    flipped = replace(sigma_channels, transition_dipole=-sigma_channels.transition_dipole)
    phases_changed = compute_stationary_states(
        flipped, j_values=(1,), n_states=1, **GRID_OPTIONS
    )[final.label]

    np.testing.assert_allclose(
        franck_condon_factors(initial, phases_changed), franck_condon_factors(initial, final)
    )
    with pytest.raises(ValueError, match="dipole"):
        transition_strengths(initial, phases_changed)


def test_transition_rejects_stored_orbital_phase_mismatch(sigma_channels):
    r = sigma_channels.internuclear_distance
    orbitals = ElectronicOrbitals(
        r,
        np.broadcast_to(np.eye(2), (len(r), 2, 2)),
        sigma_channels.state_labels[1:],
        "H S\n  1.0  1.0",
    )
    data = replace(sigma_channels, electronic_orbitals=orbitals)
    states = compute_stationary_states(data, j_values=(0, 1), n_states=1, **GRID_OPTIONS)
    initial = states[BornHuangStateLabel(0, 0)]
    final = states[BornHuangStateLabel(1, 0)]
    flipped = replace(orbitals, coefficients=orbitals.coefficients * [1, -1])
    phases_changed = compute_stationary_states(
        replace(data, electronic_orbitals=flipped),
        j_values=(1,), n_states=1, **GRID_OPTIONS,
    )[final.label]

    assert transition_strengths(initial, final)[0, 0] > 0
    with pytest.raises(ValueError, match="orbital|phase"):
        transition_strengths(initial, phases_changed)


@pytest.mark.parametrize("evaluate", (franck_condon_factors, transition_strengths))
def test_transition_analysis_rejects_incompatible_radial_grids(sigma_channels, evaluate):
    initial = compute_stationary_states(
        sigma_channels, j_values=(0,), n_states=1, **GRID_OPTIONS
    )[BornHuangStateLabel(0, 0)]
    final = compute_stationary_states(
        sigma_channels, j_values=(1,), n_states=1, nodes=(0, 2, 4), n_points=(4, 5)
    )[BornHuangStateLabel(1, 0)]

    with pytest.raises(ValueError, match="grid"):
        evaluate(initial, final)
