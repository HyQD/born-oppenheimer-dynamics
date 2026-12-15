import numpy as np
import pytest
from scipy.linalg import block_diag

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


@pytest.fixture(scope="module")
def electronic_data():
    grid_options = dict(nodes=(0, 1, 4), n_points=(5, 7))
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    channels = compute_h2plus_gto_channels(
        basis="cc-pVDZ", radial_grid=grid.r[1:], include_orbitals=True,
        n_sigma_g=2, n_sigma_u=2, n_pi_g=1, n_pi_u=1,
    )
    return grid_options, channels


@pytest.mark.parametrize("dboc", (False, True))
@pytest.mark.parametrize("non_adiabatic", (False, True))
def test_stationary_eigenpairs_match_field_free_blocks(electronic_data, dboc, non_adiabatic):
    grid_options, channels = electronic_data
    j_values = (0, 1, 2, 4)
    n_states = 12
    options = dict(**grid_options, dboc=dboc, non_adiabatic=non_adiabatic)
    reference = BornHuangDiatomic(
        channels, **options, j_max=max(j_values), final_time=0.1, time_step=0.1,
    )
    states = compute_stationary_states(
        channels, **options, j_values=j_values, n_states=n_states,
    )

    assert set(states) == {
        BornHuangStateLabel(j, level) for j in j_values for level in range(n_states)
    }
    basis = states[BornHuangStateLabel(0, 0)].basis
    np.testing.assert_array_equal(basis.radial_grid, reference.r)
    np.testing.assert_array_equal(basis.radial_weights, reference.radial_weights)
    np.testing.assert_array_equal(
        basis.electronic_orbitals.coefficients, reference.electronic_orbitals.coefficients,
    )
    assert basis.channels is channels
    assert basis.reduced_mass == reference.reduced_mass
    assert basis.dboc is dboc
    assert basis.non_adiabatic is non_adiabatic

    n_r = len(reference.r)
    for j in j_values:
        levels = [states[BornHuangStateLabel(j, level)] for level in range(n_states)]
        rows = reference.j == j
        row_channels = reference.electronic_channel[rows]
        channel_labels = tuple(channels.state_labels[k] for k in row_channels)
        for level, state in enumerate(levels):
            assert state.label == BornHuangStateLabel(j, level)
            assert state.basis is basis
            assert state.channel_labels == channel_labels
            np.testing.assert_array_equal(state.electronic_channel, row_channels)
            assert state.nuclear_state.shape == (len(row_channels), n_r)
            if not non_adiabatic:
                assert np.count_nonzero(np.any(state.nuclear_state, axis=1)) == 1

        if non_adiabatic:
            indices = np.flatnonzero(np.repeat(rows, n_r))
            matrix = reference.field_free_matrix[indices, :][:, indices].toarray()
        else:
            matrix = block_diag(*reference.field_free_blocks[rows])

        energies = np.array([state.energy for state in levels])
        amplitudes = np.stack([state.nuclear_state for state in levels])
        weighted_states = (amplitudes * np.sqrt(basis.radial_weights)).reshape(n_states, -1)
        np.testing.assert_allclose(
            energies, np.linalg.eigvalsh(matrix)[:n_states], atol=1e-13, rtol=0,
        )
        np.testing.assert_allclose(
            weighted_states.conj() @ weighted_states.T, np.eye(n_states), atol=1e-12, rtol=0,
        )
        np.testing.assert_allclose(
            matrix @ weighted_states.T, weighted_states.T * energies, atol=1e-12, rtol=0,
        )
        if j == 0:
            assert energies[0] == pytest.approx(reference.initial_energy, abs=1e-13)
            overlap = np.vdot(reference.initial_state[rows].ravel(), weighted_states[0])
            assert abs(overlap) == pytest.approx(1, abs=1e-12)


@pytest.mark.parametrize("non_adiabatic", (False, True))
def test_stationary_solver_only_diagonalizes_requested_blocks(
    electronic_data, monkeypatch, non_adiabatic,
):
    grid_options, channels = electronic_data
    eigh = stationary_states.eigh
    matrix_shapes = []

    def track_eigh(matrix, *args, **kwargs):
        matrix_shapes.append(matrix.shape)
        return eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(stationary_states, "eigh", track_eigh)
    states = compute_stationary_states(
        channels, **grid_options, j_values=(2, 4), n_states=1,
        non_adiabatic=non_adiabatic, reduced_mass_override=900,
    )

    assert set(states) == {BornHuangStateLabel(2, 0), BornHuangStateLabel(4, 0)}
    state = states[BornHuangStateLabel(2, 0)]
    assert state.basis.reduced_mass == 900
    n_r = len(state.basis.radial_grid)
    shape = (3 * n_r, 3 * n_r) if non_adiabatic else (3, n_r, n_r)
    assert matrix_shapes == [shape, shape]


def test_stationary_solver_accepts_sigma_channels_without_orbitals():
    channels = H2PlusSigmaChannels(
        [1.0, 2.0, 3.0], [[-0.5, -0.3], [-0.6, -0.4], [-0.5, -0.3]], [1.0, 1.0, 1.0],
    )
    states = compute_stationary_states(
        channels, r_max=3.0, n_elements=1, n_points=3, j_values=(2, 1), n_states=1,
    )
    even = states[BornHuangStateLabel(2, 0)]
    odd = states[BornHuangStateLabel(1, 0)]
    assert even.basis.electronic_orbitals is None
    assert even.channel_labels == channels.state_labels[:1]
    assert odd.channel_labels == channels.state_labels[1:]


def test_stationary_solver_rejects_missing_and_undersized_blocks():
    channels = H2PlusElectronicChannels(
        [1.0, 2.0, 3.0], [[-0.5], [-0.6], [-0.5]], np.zeros((3, 1, 1, 3)),
        ("1s_sigma_g",), (0,), (1,),
    )
    grid = dict(r_max=3.0, n_elements=1, n_points=3)
    with pytest.raises(ValueError, match="J=1"):
        compute_stationary_states(channels, **grid, j_values=(0, 1), n_states=1)
    with pytest.raises(ValueError, match="J=0"):
        compute_stationary_states(channels, **grid, j_values=(0,), n_states=2)
    with pytest.raises(ValueError, match="include_orbitals=True"):
        compute_stationary_states(channels, **grid, j_values=(0,), n_states=1, dboc=True)


@pytest.mark.parametrize(
    "j_values, n_states, error, name",
    [
        ([], 1, ValueError, "j_values"),
        ([0, 0], 1, ValueError, "j_values"),
        ([-1], 1, ValueError, "j_values"),
        ([1.5], 1, TypeError, "j_values"),
        ([0], 0, ValueError, "n_states"),
    ],
)
def test_stationary_solver_rejects_invalid_labels(electronic_data, j_values, n_states, error, name):
    grid_options, channels = electronic_data
    with pytest.raises(error, match=name):
        compute_stationary_states(
            channels, **grid_options, j_values=j_values, n_states=n_states,
        )
