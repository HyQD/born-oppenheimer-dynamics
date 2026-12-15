"""Shared assembly of the field-free Born–Huang Hamiltonian."""

from dataclasses import dataclass

import numpy as np
from grid_lib.pseudospectral_grids import FEMDVR
from matter_field_params import reduced_mass
from scipy.sparse import block_diag, csr_matrix, diags

from .._diatomic_grid import _positive_real, make_radial_grid, radial_kinetic_matrix
from ..electronic_structure import (
    ElectronicOrbitals,
    H2PlusElectronicChannels,
    H2PlusSigmaChannels,
)
from .angular import BornHuangAngularLayout, build_angular_layout
from .radial import project_radial_kinetic
from .rotational import rotational_kinetic_operator
from .rotational_electronic import project_rotational_electronic


@dataclass(frozen=True)
class FieldFreeHamiltonian:
    """Field-free operator and the grid and channel data used to assemble it."""

    grid: FEMDVR
    r: np.ndarray
    radial_weights: np.ndarray
    angular: BornHuangAngularLayout
    electronic_energy: np.ndarray
    dipole_matrix: np.ndarray
    electronic_orbitals: ElectronicOrbitals | None
    reduced_mass: float
    operator: np.ndarray | csr_matrix


def as_electronic_channels(surfaces):
    """Convert legacy two-channel input to the multichannel representation."""
    if isinstance(surfaces, H2PlusSigmaChannels):
        return H2PlusElectronicChannels.from_sigma_channels(surfaces)
    if isinstance(surfaces, H2PlusElectronicChannels):
        return surfaces
    raise TypeError("surfaces must be H2PlusSigmaChannels or H2PlusElectronicChannels.")


def build_field_free_hamiltonian(
    channels,
    j_values,
    *,
    r_max=None,
    nodes=None,
    n_elements=None,
    element_size=None,
    n_points=15,
    dboc=False,
    non_adiabatic=False,
    reduced_mass_override=None,
):
    """Assemble the requested J blocks with the selected kinetic corrections."""
    electronic_r_max = channels.internuclear_distance[-1]
    if r_max is None and nodes is None:
        r_max = electronic_r_max
    grid = make_radial_grid(
        r_max=r_max,
        nodes=nodes,
        n_elements=n_elements,
        element_size=element_size,
        n_points=n_points,
    )
    if grid.r[-1] > electronic_r_max + 1e-12:
        raise ValueError("The radial boundary exceeds the electronic-surface limit.")
    r = np.asarray(grid.r[1:-1], dtype=float)
    radial_weights = np.asarray(grid.weights[1:-1], dtype=float)
    electronic_energy, dipole_matrix = channels.interpolate(r)
    orbitals = channels.electronic_orbitals
    if (dboc or non_adiabatic) and orbitals is None:
        raise ValueError(
            "dboc and non_adiabatic require electronic orbitals "
            "at the active radial nodes. "
            "Compute the channels with include_orbitals=True."
        )
    orbitals = None if orbitals is None else orbitals.on_grid(r)
    mass = (
        reduced_mass(("H-1", "H-1"), units="electron_mass", mass_kind="nuclear")
        if reduced_mass_override is None
        else _positive_real(reduced_mass_override, "reduced_mass_override")
    )

    lambdas = channels.lambda_values
    parity = channels.inversion_parity
    angular = build_angular_layout(j_values, lambdas, parity)
    electronic_channel = angular.electronic_channel
    centrifugal_denominator = 2 * mass * r**2
    angular_kinetic = angular.j * (angular.j + 1) - angular.lambda_values**2
    potential = (
        electronic_energy[:, electronic_channel].T
        + angular_kinetic[:, None] / centrifugal_denominator
    )
    radial = radial_kinetic_matrix(grid, mass)
    if dboc or non_adiabatic:
        radial = project_radial_kinetic(
            radial, orbitals, lambdas, parity, dboc=dboc, non_adiabatic=non_adiabatic,
        )
        l_perp_squared, k_y = project_rotational_electronic(orbitals, lambdas, parity)
        radial_scale = 1 / centrifugal_denominator
        if dboc:
            potential += (
                l_perp_squared[:, electronic_channel, electronic_channel].T * radial_scale
            )

    n_r = len(r)
    diagonal = np.arange(n_r)
    if non_adiabatic:
        blocks = []
        for j in np.unique(angular.j):
            block_channels = electronic_channel[angular.j == j]
            indices = (n_r * block_channels[:, None] + diagonal).ravel()
            blocks.append(radial[indices, :][:, indices])
        operator = block_diag(blocks, format="csr") + diags(
            potential.ravel(), format="csr"
        )
        operator += rotational_kinetic_operator(
            angular, l_perp_squared, k_y, radial_scale, include_diagonal=False
        )
    else:
        operator = (
            radial[electronic_channel] if dboc
            else np.broadcast_to(radial, (len(angular.j), n_r, n_r)).copy()
        )
        operator[:, diagonal, diagonal] += potential

    return FieldFreeHamiltonian(
        grid=grid,
        r=r,
        radial_weights=radial_weights,
        angular=angular,
        electronic_energy=electronic_energy,
        dipole_matrix=dipole_matrix,
        electronic_orbitals=orbitals,
        reduced_mass=mass,
        operator=operator,
    )
