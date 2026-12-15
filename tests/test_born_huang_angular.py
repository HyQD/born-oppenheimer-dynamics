import numpy as np
from scipy.special import roots_legendre

from born_oppenheimer_dynamics._rotor_angular import rotor_angular_operators
from born_oppenheimer_dynamics.born_huang.angular import (
    angular_values,
    build_angular_basis,
)


def test_sigma_pair_reproduces_legacy_j_layout_and_angular_operators():
    basis = build_angular_basis(8, [0, 0], [1, -1])
    rotor = rotor_angular_operators(8)
    np.testing.assert_array_equal(basis.j, np.arange(9))
    np.testing.assert_array_equal(basis.electronic_channel, basis.j % 2)
    assert basis.dipole_x.nnz == 0
    np.testing.assert_allclose(basis.dipole_z.toarray(), rotor.cos_theta, atol=5e-14)
    np.testing.assert_allclose(
        basis.cos2.toarray(), rotor.cos_theta_squared, atol=5e-14
    )


def test_sigma_pi_ordering_and_condon_shortley_transition_signs():
    basis = build_angular_basis(3, [0, 0, 1, 1], [1, -1, -1, 1])
    np.testing.assert_array_equal(basis.j, [0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(basis.electronic_channel, [0, 1, 2, 0, 3, 1, 2])
    x, z, c2 = (
        matrix.toarray() for matrix in (basis.dipole_x, basis.dipole_z, basis.cos2)
    )

    # Sigma_g J=0, Sigma_u J=1, Pi_u J=1, Sigma_g J=2, Pi_g J=2.
    np.testing.assert_allclose(z[0, 1], 1 / np.sqrt(3))
    np.testing.assert_allclose(x[0, 2], np.sqrt(2 / 3))
    np.testing.assert_allclose(z[2, 4], 1 / np.sqrt(5))
    np.testing.assert_allclose(x[1, 4], np.sqrt(2 / 5))
    np.testing.assert_allclose(x[2, 3], -np.sqrt(2 / 15))
    np.testing.assert_allclose(c2[2, 2], 1 / 5)
    np.testing.assert_allclose(c2[2, 6], np.sqrt(8 / 175))
    assert x[1, 2] == z[1, 2] == c2[1, 2] == 0

    angles = np.array([0.0, np.pi / 2, np.pi])
    pi_one = angular_values([1], [1], angles)[0]
    np.testing.assert_allclose(pi_one, -np.sqrt(3 / (8 * np.pi)) * np.sin(angles))


def test_sparse_mixed_operators_match_high_order_angular_quadrature():
    basis = build_angular_basis(14, [0, 0, 1, 1, 2, 2], [1, -1, -1, 1, 1, -1])
    x, weights = roots_legendre(64)
    values = angular_values(basis.j, basis.lambda_values, np.arccos(x))
    j = basis.j
    delta_lambda = np.abs(basis.lambda_values[:, None] - basis.lambda_values)
    same_channel = basis.electronic_channel[:, None] == basis.electronic_channel
    dipole = np.abs(j[:, None] - j) == 1
    for matrix, factor, mask in (
        (basis.dipole_x, -np.sqrt(1 - x**2), dipole & (delta_lambda == 1)),
        (basis.dipole_z, x, dipole & (delta_lambda == 0)),
        (basis.cos2, x**2, same_channel),
    ):
        direct = (values * (2 * np.pi * weights * factor)) @ values.T
        dense = matrix.toarray()
        np.testing.assert_allclose(dense, np.where(mask, direct, 0), atol=2e-13)
        np.testing.assert_array_equal(dense, dense.T)
