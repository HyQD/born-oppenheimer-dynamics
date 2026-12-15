"""Project the FEM-DVR radial kinetic energy onto electronic orbitals."""

import numpy as np
from scipy.sparse import csr_matrix


def project_radial_kinetic(
    radial_kinetic, orbitals, lambda_values, inversion_parity, *, dboc, non_adiabatic
):
    r"""Evaluate ``T[i,j] <phi_m(R_i)|phi_n(R_j)>`` in the weighted DVR.

    ``orbitals`` must supply electronic coefficients at the same interior
    nodes, in the same order as the weighted radial kinetic matrix. Off-site
    overlaps use cross-geometry AO integrals. Bond-length derivatives preserve
    the electronic projection and inversion parity of the axial model.

    ``dboc`` selects the projected overlaps on the electronic-channel
    diagonal. Without it, each diagonal channel has the scalar kinetic
    matrix. ``non_adiabatic`` selects the projected off-diagonal electronic
    blocks. Enabling both gives the full projected radial kinetic operator.

    Without ``non_adiabatic``, return dense blocks with axes
    ``(channel, radial_node, radial_node)``. Otherwise return a CSR matrix
    with each index flattened in channel-then-radial order. No orbitals are
    needed if both corrections are disabled.
    """
    kinetic = np.asarray(radial_kinetic)
    if (
        kinetic.ndim != 2
        or kinetic.shape[0] != kinetic.shape[1]
        or not kinetic.shape[0]
        or kinetic.dtype.kind not in "iufc"
        or not np.all(np.isfinite(kinetic))
    ):
        raise ValueError("radial_kinetic must be a nonempty finite square matrix.")
    if not np.allclose(kinetic, kinetic.T.conj(), atol=1e-12, rtol=0):
        raise ValueError("radial_kinetic must be Hermitian.")
    kinetic = 0.5 * kinetic + 0.5 * kinetic.T.conj()

    lambdas = np.asarray(lambda_values)
    parities = np.asarray(inversion_parity)
    if lambdas.ndim != 1 or not lambdas.size or parities.shape != lambdas.shape:
        raise ValueError("Supply one electronic projection and parity per orbital.")
    n_r = kinetic.shape[0]
    n_channels = lambdas.size
    if not (dboc or non_adiabatic):
        return np.broadcast_to(kinetic, (n_channels, n_r, n_r)).copy()
    if orbitals is None:
        raise ValueError("Electronic orbitals are required for the radial projection.")
    coefficients = orbitals.coefficients
    radii = orbitals.internuclear_distance
    if coefficients.shape[0] != n_r or coefficients.shape[2] != n_channels:
        raise ValueError(
            "The electronic orbitals must match the radial grid and channels."
        )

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
    if not non_adiabatic:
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
    cross_values = np.broadcast_to(
        kinetic[left_nodes, right_nodes, None], (len(left_nodes), len(left_channels))
    ).astype(dtype, copy=True)
    projected = dboc | (left_channels != right_channels)
    if np.any(projected):
        projected_left = left_channels[projected]
        projected_right = right_channels[projected]
        for index, (i, j) in enumerate(zip(left_nodes, right_nodes)):
            overlap = gto.intor_cross("int1e_ovlp", molecules[i], molecules[j])
            metric = bra[i] @ overlap @ coefficients[j]
            cross_values[index, projected] *= metric[projected_left, projected_right]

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
