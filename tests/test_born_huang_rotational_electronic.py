import numpy as np

from born_oppenheimer_dynamics import ElectronicOrbitals, compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.rotational_electronic import (
    project_rotational_electronic,
)


def test_electronic_rotation_of_an_off_center_gaussian_pair():
    radius = 2.0
    exponent = 0.7
    overlap = np.exp(-exponent * radius**2 / 2)
    coefficients = np.array([[1.0, 1.0], [1.0, -1.0]])
    coefficients /= np.sqrt(2 * (1 + np.array([1, -1]) * overlap))
    orbitals = ElectronicOrbitals(
        [radius], coefficients[None, :, :], ("sigma_u",), f"H S\n {exponent} 1"
    )

    l_perp_squared, k_y = project_rotational_electronic(orbitals, (0, 0), (1, -1))

    # For an s-Gaussian centered at z=±R/2, rotation acts only through the
    # translating center. The x and y derivative overlaps are exponent*S.
    expected = 2 * exponent * (radius / 2) ** 2 * np.diag(
        [(1 - overlap) / (1 + overlap), (1 + overlap) / (1 - overlap)]
    )
    np.testing.assert_array_equal(k_y, 0)
    np.testing.assert_allclose(l_perp_squared[0], expected, atol=2e-14, rtol=0)


def test_electronic_rotation_matches_independent_spatial_derivative_quadrature():
    from pyscf.dft.gen_grid import Grids

    channels = compute_h2plus_gto_channels(
        basis="cc-pVTZ", radial_grid=[2.0], n_pi_g=1, n_pi_u=1,
        n_delta_g=1, n_delta_u=1, include_orbitals=True,
    )
    orbitals = channels.orbitals
    l_perp_squared, k_y = project_rotational_electronic(
        orbitals, channels.lambda_values, channels.inversion_parity
    )
    molecule = orbitals.molecule_at_radius(2.0)
    grid = Grids(molecule)
    grid.level = 7
    grid.build(with_non0tab=False)
    coefficients = orbitals.coefficients[0]
    wavefunctions = molecule.eval_gto("GTOval_sph", grid.coords) @ coefficients
    dx, dy, dz = molecule.eval_gto("GTOval_ip_sph", grid.coords) @ coefficients
    x, y, z = grid.coords.T[:, :, None]
    k_x_values = z * dy - y * dz
    k_y_values = x * dz - z * dx
    weights = grid.weights[:, None]
    expected_k_y = wavefunctions.T @ (weights * k_y_values)
    expected_l_perp_squared = (
        k_x_values.T @ (weights * k_x_values)
        + k_y_values.T @ (weights * k_y_values)
    )

    assert abs(k_y[0, 0, 2]) > 0.1  # Sigma_g to Pi_g Coriolis generator.
    assert abs(k_y[0, 2, 4]) > 0.1  # Pi_g to Delta_g Coriolis generator.
    np.testing.assert_allclose(k_y[0], expected_k_y, atol=2e-9, rtol=0)
    np.testing.assert_allclose(
        l_perp_squared[0], expected_l_perp_squared, atol=2e-9, rtol=0
    )
