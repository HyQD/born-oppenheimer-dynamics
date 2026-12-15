"""Basis checks for reusing stationary Born–Huang amplitudes."""

import numpy as np


def _same_basis_array(first, second):
    return np.shape(first) == np.shape(second) and np.allclose(
        first, second, rtol=0, atol=1e-12
    )


def require_matching_grid(basis, radial_grid, radial_weights):
    if not (
        _same_basis_array(basis.radial_grid, radial_grid)
        and _same_basis_array(basis.radial_weights, radial_weights)
    ):
        raise ValueError("Radial grids and FEM-DVR weights must match.")


def require_matching_electronic_basis(
    basis, channels, orbitals, energies, dipoles, *, match_dipoles=False,
):
    """Check channel identities and electronic phases on the active grid."""
    source = basis.channels
    if (
        source.state_labels != channels.state_labels
        or not np.array_equal(source.lambda_values, channels.lambda_values)
        or not np.array_equal(source.inversion_parity, channels.inversion_parity)
    ):
        raise ValueError("Electronic channel identities must match.")

    source_orbitals = basis.electronic_orbitals
    if source_orbitals is None and orbitals is None:
        source_energies, source_dipoles = source.interpolate(basis.radial_grid)
        if not (
            _same_basis_array(source_energies, energies)
            and _same_basis_array(source_dipoles, dipoles)
        ):
            raise ValueError(
                "Without orbitals, electronic energies and signed dipoles must match."
            )
        return

    if (
        source_orbitals is None
        or orbitals is None
        or source_orbitals.basis_text != orbitals.basis_text
        or source_orbitals.state_labels != orbitals.state_labels
        or not _same_basis_array(
            source_orbitals.internuclear_distance, orbitals.internuclear_distance
        )
        or not _same_basis_array(source_orbitals.coefficients, orbitals.coefficients)
    ):
        raise ValueError("Electronic orbitals and phases must match.")

    if match_dipoles:
        _, source_dipoles = source.interpolate(basis.radial_grid)
        if not _same_basis_array(source_dipoles, dipoles):
            raise ValueError("The stationary states must use matching signed dipoles.")


def amplitudes_in_channel_order(state, channels, radial_size):
    """Read an unweighted fixed-J state in ascending electronic-channel order."""
    source_rows = np.asarray(state.electronic_channel)
    if source_rows.ndim != 1 or source_rows.dtype.kind not in "iu":
        raise ValueError("The stationary state's channel rows must match its J block.")
    order = np.argsort(source_rows)
    if not np.array_equal(source_rows[order], channels):
        raise ValueError("The stationary state's channel rows must match its J block.")
    amplitudes = np.asarray(state.nuclear_state)
    if amplitudes.shape != (len(channels), radial_size):
        raise ValueError("The stationary state has incompatible amplitude dimensions.")
    return amplitudes[order]
