"""Electronic contributions to the space-fixed rotational kinetic energy."""

import numpy as np
from scipy.sparse import csr_matrix


def rotational_kinetic_operator(
    angular, l_perp_squared, k_y, radial_scale, *, include_diagonal=True
):
    r"""Assemble the additional kinetic terms in the channel-major DVR basis.

    The existing diagonal term ``(J(J+1) - Lambda**2) / (2 mu R**2)``
    remains in the field-free Hamiltonian. For equal Lambda, add the
    electronic matrix elements of ``L_x**2 + L_y**2``. For adjacent Lambda,
    add the Coriolis coupling from ``K_y = -i L_y`` in the normalized real
    cosine basis. Both contributions are local in R and conserve J. Set
    ``include_diagonal=False`` to keep only interchannel couplings.
    """
    l_perp_squared = np.asarray(l_perp_squared)
    k_y = np.asarray(k_y)
    radial_scale = np.asarray(radial_scale)
    channels = angular.electronic_channel
    if (
        radial_scale.ndim != 1
        or l_perp_squared.ndim != 3
        or l_perp_squared.shape[0] != radial_scale.size
        or l_perp_squared.shape[1] != l_perp_squared.shape[2]
        or np.max(channels) >= l_perp_squared.shape[1]
        or k_y.shape != l_perp_squared.shape
    ):
        raise ValueError(
            "Rotational matrices must have shape (n_radial, n_states, n_states) "
            "with one radial scale per DVR node and all angular channels present."
        )

    n_radial = radial_scale.size
    radial_indices = np.arange(n_radial)
    row_indices = []
    column_indices = []
    data = []
    for j in np.unique(angular.j):
        j_rows = np.flatnonzero(angular.j == j)
        j_lambdas = angular.lambda_values[j_rows]
        delta_lambda = j_lambdas[:, None] - j_lambdas[None, :]
        rows, columns = np.nonzero(
            np.triu(np.abs(delta_lambda) <= 1, k=0 if include_diagonal else 1)
        )
        row_channels = channels[j_rows[rows]]
        column_channels = channels[j_rows[columns]]
        delta = delta_lambda[rows, columns]
        adjacent = delta != 0
        lower_lambda = np.minimum(j_lambdas[rows], j_lambdas[columns])
        ladder = np.sqrt(j * (j + 1) - lower_lambda * (lower_lambda + 1))
        coupling = np.where(
            adjacent[:, None],
            (-2 * delta * ladder)[:, None] * k_y[:, row_channels, column_channels].T,
            l_perp_squared[:, row_channels, column_channels].T,
        ) * radial_scale

        global_rows = j_rows[rows, None] * n_radial + radial_indices
        global_columns = j_rows[columns, None] * n_radial + radial_indices
        off_diagonal = rows != columns
        row_indices.extend((global_rows.ravel(), global_columns[off_diagonal].ravel()))
        column_indices.extend((global_columns.ravel(), global_rows[off_diagonal].ravel()))
        data.extend((coupling.ravel(), coupling[off_diagonal].conj().ravel()))

    size = channels.size * n_radial
    matrix = csr_matrix(
        (
            np.concatenate(data),
            (np.concatenate(row_indices), np.concatenate(column_indices)),
        ),
        shape=(size, size),
    )
    matrix.eliminate_zeros()
    return matrix
