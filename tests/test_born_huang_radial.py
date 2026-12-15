from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import isspmatrix_csr

from born_oppenheimer_dynamics import compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.radial import project_radial_kinetic


@pytest.fixture(scope="module")
def channels():
    return compute_h2plus_gto_channels(
        basis="cc-pVDZ",
        radial_grid=[1.6, 2.0, 2.4],
        n_sigma_g=2,
        n_pi_g=1,
        include_orbitals=True,
    )


def test_radial_projection_of_sparse_dvr_kinetic_energy(channels, monkeypatch):
    from pyscf import gto

    kinetic = np.array([[2.0, -0.5, 0], [-0.5, 3.0, -1.0], [0, -1.0, 4.0]])
    orbitals = channels.orbitals
    c = orbitals.coefficients
    n_r, _, n_channels = c.shape
    molecules = [orbitals.molecule_at_radius(r) for r in orbitals.internuclear_distance]
    same_lambda = np.equal.outer(channels.lambda_values, channels.lambda_values)
    same_parity = np.equal.outer(channels.inversion_parity, channels.inversion_parity)
    allowed = same_lambda & same_parity
    expected = np.zeros((n_channels, n_r, n_channels, n_r))
    for i in range(n_r):
        expected[:, i, :, i] = kinetic[i, i] * np.eye(n_channels)
    for i, j in ((0, 1), (1, 2)):
        ao = gto.intor_cross("int1e_ovlp", molecules[i], molecules[j])
        expected[:, i, :, j] = kinetic[i, j] * (c[i].T @ ao @ c[j]) * allowed
        expected[:, j, :, i] = expected[:, i, :, j].T

    original_intor_cross = gto.intor_cross
    calls = []

    def counted_cross(*args):
        calls.append(args[0])
        return original_intor_cross(*args)

    monkeypatch.setattr(gto, "intor_cross", counted_cross)
    args = (kinetic, orbitals, channels.lambda_values, channels.inversion_parity)
    full = project_radial_kinetic(*args, dboc=True, non_adiabatic=True)
    blocks = project_radial_kinetic(*args, dboc=True, non_adiabatic=False)
    off_diagonal = project_radial_kinetic(*args, dboc=False, non_adiabatic=True)
    plain = project_radial_kinetic(
        kinetic, None, channels.lambda_values, channels.inversion_parity,
        dboc=False, non_adiabatic=False,
    )
    assert isspmatrix_csr(full)
    assert isspmatrix_csr(off_diagonal)
    assert calls == ["int1e_ovlp"] * 6
    np.testing.assert_allclose(
        full.toarray().reshape(expected.shape), expected, atol=1e-15
    )
    np.testing.assert_allclose(
        blocks, np.stack([expected[i, :, i, :] for i in range(n_channels)]), atol=1e-15
    )
    expected_off_diagonal = expected.copy()
    for i in range(n_channels):
        expected_off_diagonal[i, :, i, :] = kinetic
    np.testing.assert_allclose(
        off_diagonal.toarray().reshape(expected.shape), expected_off_diagonal,
        atol=1e-15,
    )
    np.testing.assert_array_equal(plain, np.broadcast_to(kinetic, blocks.shape))
    assert abs(expected[0, 0, 1, 1]) > 1e-3  # Same-symmetry off-diagonal kinetic term.
    assert expected[0, 0, 2, 1] == expected[0, 0, 3, 1] == 0


def test_radial_projection_covaries_with_complex_orbital_phases(channels):
    kinetic = np.array([[2.0, -0.5, 0], [-0.5, 3.0, -1.0], [0, -1.0, 4.0]])
    orbitals = channels.orbitals
    labels = (channels.lambda_values, channels.inversion_parity)
    phases = np.exp(0.21j * np.arange(12).reshape(3, 4))
    phased = replace(orbitals, coefficients=orbitals.coefficients * phases[:, None, :])

    full = project_radial_kinetic(
        kinetic, orbitals, *labels, dboc=True, non_adiabatic=True
    ).toarray()
    transformed = project_radial_kinetic(
        kinetic, phased, *labels, dboc=True, non_adiabatic=True
    ).toarray()
    gauge = phases.T.ravel()
    np.testing.assert_allclose(
        transformed, gauge.conj()[:, None] * full * gauge, atol=1e-14
    )

    blocks = project_radial_kinetic(
        kinetic, orbitals, *labels, dboc=True, non_adiabatic=False
    )
    transformed_blocks = project_radial_kinetic(
        kinetic, phased, *labels, dboc=True, non_adiabatic=False
    )
    np.testing.assert_allclose(
        transformed_blocks,
        phases.T.conj()[:, :, None] * blocks * phases.T[:, None, :],
        atol=1e-14,
    )


def test_radial_projection_rejects_a_nonorthonormal_electronic_basis(channels):
    original = channels.orbitals
    coefficients = original.coefficients.copy()
    coefficients[1, :, 1] *= 0.9
    orbitals = replace(original, coefficients=coefficients)
    with pytest.raises(ValueError, match=r"R=2 bohr must be orthonormal"):
        project_radial_kinetic(
            np.eye(3), orbitals, channels.lambda_values, channels.inversion_parity,
            dboc=False, non_adiabatic=True,
        )
