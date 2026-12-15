import numpy as np
from scipy.sparse import isspmatrix_csr
from scipy.special import sph_harm_y

from born_oppenheimer_dynamics.born_huang.angular import build_angular_basis
from born_oppenheimer_dynamics.born_huang.rotational import rotational_kinetic_operator


def test_cartesian_p_orbitals_recover_central_j1_spectrum():
    angular = build_angular_basis(1, [0, 1], [-1, -1])
    radial_scale = np.array([0.3, 0.7])
    l_perp_squared = np.broadcast_to(np.diag([2.0, 1.0]), (2, 2, 2))
    # K_y = x*d/dz - z*d/dx sends p_x to -p_z.
    k_y = np.broadcast_to([[0.0, -1.0], [1.0, 0.0]], (2, 2, 2))

    extra = rotational_kinetic_operator(angular, l_perp_squared, k_y, radial_scale)

    assert isspmatrix_csr(extra)
    assert extra.nnz == 8
    coupling = -2 * np.sqrt(2)
    np.testing.assert_allclose(
        extra.toarray(),
        np.kron([[2.0, coupling], [coupling, 1.0]], np.diag(radial_scale)),
    )
    baseline = np.kron(np.diag([2.0, 1.0]), np.diag(radial_scale))
    full = extra.toarray() + baseline
    for radial_index, scale in enumerate(radial_scale):
        indices = [radial_index, radial_index + len(radial_scale)]
        np.testing.assert_allclose(
            np.linalg.eigvalsh(full[np.ix_(indices, indices)]),
            scale * np.array([0.0, 6.0]),
            atol=1e-14,
        )


def test_central_d_orbitals_agree_with_angular_gradient_quadrature():
    ell = 2
    m = np.arange(-ell, ell + 1)
    l_plus = np.diag(np.sqrt(ell * (ell + 1) - m[:-1] * (m[:-1] + 1)), k=-1)
    k_x = -0.5j * (l_plus + l_plus.T)
    k_y = -0.5 * (l_plus - l_plus.T)
    k_z = -1j * np.diag(m)

    # Use a nonmonotone Lambda order to exercise both signs of Delta Lambda.
    lambdas = np.array([2, 0, 1])
    m_states = np.eye(2 * ell + 1)
    orbitals = np.column_stack(
        [
            (m_states[:, ell + lam] + (-1) ** lam * m_states[:, ell - lam])
            / np.sqrt(2)
            if lam
            else m_states[:, ell]
            for lam in lambdas
        ]
    )
    orbitals = orbitals * np.exp(1j * np.array([0.7, -0.3, 1.4]))
    angular = build_angular_basis(2, lambdas, [1, 1, 1])
    extra = rotational_kinetic_operator(
        angular,
        np.diag(ell * (ell + 1) - lambdas**2)[None, :, :],
        (orbitals.conj().T @ k_y @ orbitals)[None, :, :],
        [1.0],
    )
    full = extra.toarray() + np.diag(
        angular.j * (angular.j + 1) - angular.lambda_values**2
    )

    cos_theta, weights = np.polynomial.legendre.leggauss(24)
    theta = np.arccos(cos_theta)
    cot_theta = cos_theta / np.sin(theta)
    angular_factors, derivatives = sph_harm_y(
        angular.j[:, None],
        angular.lambda_values[:, None],
        theta[None, :],
        0.0,
        diff_n=1,
    )
    body = orbitals[:, angular.electronic_channel].T
    # Rotate the angular derivatives back into the body frame before taking
    # their inner products. The azimuthal derivative is divided by sin(theta).
    theta_gradient = derivatives[..., 0, None] * body[:, None, :] + (
        angular_factors[..., None] * (body @ k_y.T)[:, None, :]
    )
    phi_gradient = angular_factors[..., None] * (
        -(body @ k_x.T)[:, None, :]
        + cot_theta[None, :, None] * (body @ k_z.T)[:, None, :]
    )
    weak_form = sum(
        2 * np.pi * np.einsum("q,aqm,bqm->ab", weights, grad.conj(), grad)
        for grad in (theta_gradient, phi_gradient)
    )
    np.testing.assert_allclose(full, weak_form, atol=2e-13)

    j2 = angular.j == 2
    np.testing.assert_allclose(
        np.linalg.eigvalsh(full[np.ix_(j2, j2)]), [0.0, 6.0, 20.0], atol=1e-14
    )
