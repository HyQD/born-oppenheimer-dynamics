"""Project the FEM-DVR radial kinetic energy onto electronic orbitals."""

import numpy as np
from scipy.sparse import csr_matrix


def project_radial_kinetic(
    radial_kinetic, orbitals, lambda_values, inversion_parity, *, full_radial
):
    r"""Evaluate ``T[i,j] <phi_m(R_i)|phi_n(R_j)>`` in the weighted DVR.

    ``orbitals`` must supply electronic coefficients at the same interior
    nodes, in the same order as the weighted radial kinetic matrix. Off-site
    overlaps use cross-geometry AO integrals. Bond-length derivatives preserve
    the electronic projection and inversion parity of the axial model.

    The diagonal-channel approximation returns dense blocks with axes
    ``(channel, radial_node, radial_node)``. The full projection returns a
    CSR matrix with each index flattened in channel-then-radial order.
    """
    coefficients = orbitals.coefficients
    radii = orbitals.internuclear_distance
    n_r, _, n_channels = coefficients.shape
    kinetic = np.asarray(radial_kinetic)
    if (
        kinetic.shape != (n_r, n_r)
        or kinetic.dtype.kind not in "iufc"
        or not np.all(np.isfinite(kinetic))
    ):
        raise ValueError("radial_kinetic must be a finite matrix on the orbital grid.")
    if not np.allclose(kinetic, kinetic.T.conj(), atol=1e-12, rtol=0):
        raise ValueError("radial_kinetic must be Hermitian.")
    kinetic = 0.5 * kinetic + 0.5 * kinetic.T.conj()

    lambdas = np.asarray(lambda_values)
    parities = np.asarray(inversion_parity)
    if lambdas.shape != (n_channels,) or parities.shape != (n_channels,):
        raise ValueError("Supply one electronic projection and parity per orbital.")

    molecules = [orbitals.molecule_at_radius(radius) for radius in radii]
    from pyscf import gto

    bra = coefficients.swapaxes(1, 2).conj()
    identity = np.eye(n_channels)
    for i, molecule in enumerate(molecules):
        overlap = molecule.intor_symmetric("int1e_ovlp")
        metric = bra[i] @ overlap @ coefficients[i]
        if not np.allclose(metric, identity, atol=1e-8, rtol=0):
            error = np.max(np.abs(metric - identity))
            raise ValueError(
                f"Electronic orbitals at R={radii[i]:.12g} bohr must be "
                f"orthonormal for the radial projection (max error {error:.3e})."
            )

    left_nodes, right_nodes = np.nonzero(np.triu(kinetic, k=1))
    dtype = np.result_type(kinetic, coefficients)
    diagonal = np.diag(kinetic)
    if not full_radial:
        blocks = np.zeros((n_channels, n_r, n_r), dtype=dtype)
        nodes = np.arange(n_r)
        blocks[:, nodes, nodes] = diagonal
        for i, j in zip(left_nodes, right_nodes):
            overlap = gto.intor_cross("int1e_ovlp", molecules[i], molecules[j])
            metric = np.einsum("ma,am->m", bra[i] @ overlap, coefficients[j])
            values = kinetic[i, j] * metric
            blocks[:, i, j] = values
            blocks[:, j, i] = values.conj()
        return blocks

    allowed = np.equal.outer(lambdas, lambdas) & np.equal.outer(parities, parities)
    left_channels, right_channels = np.nonzero(allowed)
    cross_values = np.empty((len(left_nodes), len(left_channels)), dtype=dtype)
    for index, (i, j) in enumerate(zip(left_nodes, right_nodes)):
        overlap = gto.intor_cross("int1e_ovlp", molecules[i], molecules[j])
        metric = bra[i] @ overlap @ coefficients[j]
        cross_values[index] = kinetic[i, j] * metric[left_channels, right_channels]

    size = n_channels * n_r
    diagonal_indices = np.arange(size)
    rows = (left_channels * n_r + left_nodes[:, None]).ravel()
    columns = (right_channels * n_r + right_nodes[:, None]).ravel()
    values = cross_values.ravel()
    operator = csr_matrix(
        (
            np.concatenate((np.tile(diagonal, n_channels), values, values.conj())),
            (
                np.concatenate((diagonal_indices, rows, columns)),
                np.concatenate((diagonal_indices, columns, rows)),
            ),
        ),
        shape=(size, size),
    )
    operator.eliminate_zeros()
    return operator
