import numpy as np
import pytest
from scipy.sparse import csr_array

from born_oppenheimer_dynamics.vibrational_rotor.propagator import (
    SplitCrankNicolson,
)


@pytest.mark.parametrize(
    ("contraction_limit", "expected_method"),
    [(0.8, "fixed-point"), (1e-6, "bicgstab")],
)
def test_split_crank_nicolson_matches_dense_direct_solve(
    contraction_limit, expected_method
):
    h0 = np.array(
        [
            [[0.4, -0.1], [-0.1, 0.7]],
            [[0.8, -0.2], [-0.2, 1.1]],
        ],
        dtype=np.complex128,
    )
    h0[:, [0, 1], [0, 1]] -= 1j * np.array([0.1, 0.2])
    coupling = np.array(
        [
            [0.03, 0.01, 0.08, 0.00],
            [0.01, -0.02, 0.00, 0.04],
            [0.08, 0.00, 0.01, -0.01],
            [0.00, 0.04, -0.01, -0.03],
        ]
    )
    field_value = 0.6

    def interaction(state, field):
        return (field * coupling @ state.ravel()).reshape(state.shape)

    propagator = SplitCrankNicolson(
        h0,
        time_step=0.2,
        field=lambda time: field_value,
        interaction=interaction,
        interaction_bound=lambda field: abs(field) * np.linalg.norm(coupling, 2),
        atol=1e-13,
        contraction_limit=contraction_limit,
    )
    state = np.array([[0.7 + 0.1j, -0.2], [0.1j, 0.5]])
    propagated, diagnostics = propagator.step(state, 0.0)

    field_free = np.zeros((4, 4), dtype=np.complex128)
    field_free[:2, :2] = h0[0]
    field_free[2:, 2:] = h0[1]
    hamiltonian = field_free + field_value * coupling
    identity = np.eye(4)
    c = propagator.time_step / 2
    expected = np.linalg.solve(
        identity + 1j * c * hamiltonian,
        (identity - 1j * c * hamiltonian) @ state.ravel(),
    ).reshape(state.shape)

    np.testing.assert_allclose(propagated, expected, atol=2e-13)
    assert diagnostics.method == expected_method
    assert diagnostics.residual_norm < 1e-12


def test_exact_field_free_path():
    h0 = np.array([[[0.2, -0.1], [-0.1, 0.5]]])
    propagator = SplitCrankNicolson(
        h0,
        time_step=0.1,
        field=lambda time: 0.0,
        interaction=lambda state, field: np.zeros_like(state),
        interaction_bound=lambda field: 0.0,
    )
    state = np.array([[1.0, 0.2j]])

    propagated, diagnostics = propagator.step(state, 0.0)

    c = propagator.time_step / 2
    expected = np.linalg.solve(
        np.eye(2) + 1j * c * h0[0],
        (np.eye(2) - 1j * c * h0[0]) @ state[0],
    )
    np.testing.assert_allclose(propagated[0], expected, atol=2e-14)
    assert diagnostics.method == "field-free"
    assert diagnostics.iterations == 0


def test_complex_absorbing_potential_has_crank_nicolson_decay_factor():
    gamma = np.array([0.2, 0.7])
    h0 = np.diag(-1j * gamma)[None, :, :]
    propagator = SplitCrankNicolson(
        h0,
        time_step=0.1,
        field=lambda time: 0.0,
        interaction=lambda state, field: np.zeros_like(state),
        interaction_bound=lambda field: 0.0,
    )
    state = np.array([[0.6 + 0.2j, -0.3j]])

    propagated, diagnostics = propagator.step(state, 0.0)

    c = propagator.time_step / 2
    decay_factor = (1 - c * gamma) / (1 + c * gamma)
    np.testing.assert_allclose(propagated, decay_factor[None, :] * state)
    assert np.linalg.norm(propagated) < np.linalg.norm(state)
    assert diagnostics.residual_norm < 1e-12


@pytest.mark.parametrize(
    ("field_value", "contraction_limit", "expected_method"),
    [(0.0, 0.8, "field-free"), (0.6, 0.8, "fixed-point"), (0.6, 1e-6, "bicgstab")],
)
def test_sparse_coupled_crank_nicolson_matches_dense_solve(
    field_value, contraction_limit, expected_method
):
    h0 = np.diag(np.linspace(0.2, 0.7, 6) - 0.1j)
    h0[0, 4] = h0[4, 0] = -0.2
    h0[1, 2] = h0[2, 1] = 0.15
    coupling = np.linspace(-0.3, 0.1, 6)
    state = np.array([[0.6, 0.1j, -0.3], [0.15j, -0.4j, 0.2]])
    coupling_grid = coupling.reshape(state.shape)
    propagator = SplitCrankNicolson(
        csr_array(h0),
        state_shape=state.shape,
        time_step=0.2,
        field=lambda time: field_value,
        interaction=lambda values, field: field * coupling_grid * values,
        interaction_bound=lambda field: abs(field) * np.max(np.abs(coupling)),
        atol=1e-13,
        contraction_limit=contraction_limit,
    )
    propagated, diagnostics = propagator.step(state, 0.0)

    identity = np.eye(state.size)
    hamiltonian = h0 + field_value * np.diag(coupling)
    expected = np.linalg.solve(
        identity + 1j * propagator.c * hamiltonian,
        (identity - 1j * propagator.c * hamiltonian) @ state.ravel(),
    ).reshape(state.shape)
    np.testing.assert_allclose(propagated, expected, atol=2e-13, rtol=0)
    assert diagnostics.method == expected_method
    assert diagnostics.residual_norm < 1e-12
