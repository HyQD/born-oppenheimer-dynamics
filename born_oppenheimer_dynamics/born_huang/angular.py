"""Space-fixed angular factors for the exchange-even axial H2+ model."""

from dataclasses import dataclass

import numpy as np
from grid_lib.spherical_coordinates import get_y_value
from scipy.sparse import csr_matrix
from scipy.special import sph_harm_y

from .._diatomic_grid import _integer


@dataclass(frozen=True)
class BornHuangAngularLayout:
    """Electronic and rotational labels for the allowed angular rows."""

    j: np.ndarray
    electronic_channel: np.ndarray
    lambda_values: np.ndarray
    inversion_parity: np.ndarray


@dataclass(frozen=True)
class BornHuangAngularBasis:
    """Electronic-rotational row labels and sparse angular operators."""

    j: np.ndarray
    electronic_channel: np.ndarray
    lambda_values: np.ndarray
    dipole_x: csr_matrix
    dipole_z: csr_matrix
    cos2: csr_matrix


def angular_values(j, lambda_values, theta):
    r"""Evaluate normalized ``Y_{J Lambda}(theta, 0)`` in row order.

    The Condon–Shortley convention fixes the phases in the zero-roll body
    frame. For nonzero Lambda each angular factor accompanies the normalized
    body-frame orbital even under reflection in the x-z plane.
    """
    j = np.asarray(j)
    lambda_values = np.asarray(lambda_values)
    if (
        j.ndim != 1
        or j.dtype.kind not in "iu"
        or lambda_values.shape != j.shape
        or lambda_values.dtype.kind not in "iu"
        or np.any(~np.isin(lambda_values, (0, 1, 2)))
        or np.any(j < lambda_values)
    ):
        raise ValueError("Angular rows require integer J >= Lambda, Lambda 0, 1, or 2.")
    angles = np.asarray(theta)
    if (
        angles.ndim > 1
        or angles.dtype.kind not in "iuf"
        or not np.all(np.isfinite(angles))
        or np.any((angles < 0) | (angles > np.pi))
    ):
        raise ValueError("theta must contain finite polar angles in [0, pi].")
    return sph_harm_y(
        j[:, None], lambda_values[:, None], np.atleast_1d(angles)[None, :], 0.0
    ).real


def build_angular_layout(j_values, lambda_values, inversion_parity):
    r"""Select the M=0, exchange-even angular rows at the requested J values.

    The expansion keeps ``J >= Lambda`` with electronic inversion parity
    equal to ``(-1)**J``. Rows are ordered first by J and then by electronic
    channel.
    """
    total_j = np.asarray(j_values)
    if (
        total_j.ndim != 1 or not total_j.size or total_j.dtype.kind not in "iu"
        or np.any(total_j < 0)
    ):
        raise ValueError("j_values must be a nonempty sequence of non-negative integers.")
    total_j = np.unique(total_j.astype(int))
    lambdas = np.asarray(lambda_values)
    parity = np.asarray(inversion_parity)
    if (
        lambdas.ndim != 1
        or not len(lambdas)
        or lambdas.dtype.kind not in "iu"
        or np.any(~np.isin(lambdas, (0, 1, 2)))
    ):
        raise ValueError("lambda_values must contain a nonempty sequence of 0, 1, or 2.")
    if (
        parity.shape != lambdas.shape
        or parity.dtype.kind not in "iu"
        or np.any((parity != -1) & (parity != 1))
    ):
        raise ValueError("inversion_parity must contain one +1 or -1 per channel.")
    allowed = (total_j[:, None] >= lambdas) & ((-1)**total_j[:, None] == parity)
    rows, electronic_channel = np.nonzero(allowed)
    if not len(rows):
        raise ValueError("No rotational rows are allowed at the requested J values.")
    return BornHuangAngularLayout(
        j=total_j[rows],
        electronic_channel=electronic_channel,
        lambda_values=lambdas[electronic_channel].astype(int, copy=False),
        inversion_parity=parity[electronic_channel],
    )


def build_angular_operators(layout):
    """Project lab-z dipole and alignment operators onto the selected rows."""
    j = layout.j
    electronic_channel = layout.electronic_channel
    row_lambda = layout.lambda_values
    row_parity = layout.inversion_parity
    delta_j = np.abs(j[:, None] - j)
    delta_lambda = np.abs(row_lambda[:, None] - row_lambda)
    dipole_allowed = (delta_j == 1) & (row_parity[:, None] != row_parity)
    alignment_allowed = (
        (electronic_channel[:, None] == electronic_channel) & (delta_j <= 2)
    )

    def project(degree, scale, mask, *, transverse=False, diagonal=0.0):
        rows, columns = np.nonzero(np.triu(mask))
        values = np.empty(len(rows))
        for k, (row, col) in enumerate(zip(rows, columns, strict=True)):
            m1, m2 = row_lambda[row], row_lambda[col]
            projection = m1 - m2
            # For a transverse element, m=±1 and at azimuth zero
            # -sin(theta) = m*sqrt(8*pi/3)*Y_{1m}(theta, 0).
            component_sign = projection if transverse else 1
            values[k] = scale * component_sign * get_y_value(
                degree, projection, j[row], m1, j[col], m2
            )
            if row == col:
                values[k] += diagonal

        off_diagonal = rows != columns
        matrix = csr_matrix(
            (
                np.r_[values, values[off_diagonal]],
                (
                    np.r_[rows, columns[off_diagonal]],
                    np.r_[columns, rows[off_diagonal]],
                ),
            ),
            shape=mask.shape,
        )
        matrix.eliminate_zeros()
        return matrix

    return BornHuangAngularBasis(
        j=j,
        electronic_channel=electronic_channel,
        lambda_values=row_lambda,
        dipole_x=project(
            1,
            np.sqrt(8 * np.pi / 3),
            dipole_allowed & (delta_lambda == 1),
            transverse=True,
        ),
        dipole_z=project(1, np.sqrt(4 * np.pi / 3), dipole_allowed & (delta_lambda == 0)),
        cos2=project(
            2, (2 / 3) * np.sqrt(4 * np.pi / 5), alignment_allowed, diagonal=1 / 3
        ),
    )


def build_angular_basis(j_max, lambda_values, inversion_parity):
    """Build the angular rows and operators for all J through j_max."""
    j_max = _integer(j_max, "j_max")
    layout = build_angular_layout(
        np.arange(j_max + 1), lambda_values, inversion_parity,
    )
    return build_angular_operators(layout)


def build_lab_z_dipole(angular, dipole_matrix):
    """Assemble the lab-z dipole, which couples angular rows at each radius."""
    radial_size = len(dipole_matrix)
    radial_indices = np.arange(radial_size)
    size = len(angular.j) * radial_size
    operator = csr_matrix((size, size), dtype=float)
    for axis, matrix in ((0, angular.dipole_x), (2, angular.dipole_z)):
        entries = matrix.tocoo()
        target = angular.electronic_channel[entries.row]
        source = angular.electronic_channel[entries.col]
        dipoles = dipole_matrix[:, target, source, axis].T
        values = entries.data[:, None] * dipoles
        rows = entries.row[:, None] * radial_size + radial_indices
        columns = entries.col[:, None] * radial_size + radial_indices
        operator += csr_matrix(
            (values.ravel(), (rows.ravel(), columns.ravel())), shape=(size, size)
        )
    return operator
