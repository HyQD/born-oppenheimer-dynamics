"""Electronic rotational matrix elements for axial H2+ channels."""

import numpy as np


def _centered_ao_generators(molecule):
    """Build the local real ``-i L_x`` and ``-i L_y`` spherical-shell matrices."""
    from pyscf.symm.sph import sph_pure2real

    locations = molecule.ao_loc_nr()
    generators = np.zeros((2, molecule.nao, molecule.nao))
    ao_atoms = np.empty(molecule.nao, dtype=int)
    angular_matrices = {}
    for shell in range(molecule.nbas):
        angular_momentum = molecule.bas_angular(shell)
        if angular_momentum not in angular_matrices:
            l = angular_momentum
            m = np.arange(-l, l)
            raising = np.diag(np.sqrt((l - m) * (l + m + 1)), k=-1)
            transform = sph_pure2real(l, reorder_p=True)
            kx = -0.5j * (raising + raising.T)
            ky = -0.5 * (raising - raising.T)
            angular_matrices[l] = tuple(
                (transform.conj().T @ operator @ transform).real
                for operator in (kx, ky)
            )
        contractions = np.eye(molecule.bas_nctr(shell))
        indices = slice(locations[shell], locations[shell + 1])
        for axis, angular in enumerate(angular_matrices[angular_momentum]):
            generators[axis, indices, indices] = np.kron(contractions, angular)
        ao_atoms[indices] = molecule.bas_atom(shell)
    return generators, ao_atoms


def project_rotational_electronic(orbitals, lambda_values, inversion_parity):
    r"""Return ``<L_x^2 + L_y^2>`` and ``<-i L_y>`` in atomic units.

    The two matrices have shape ``(radial_node, channel, channel)``. The
    angular momentum is about the nuclear midpoint. ``K_y = -i L_y``
    generates a right-handed active rotation about y through
    ``K_y = x*partial_z - z*partial_x``. The stored real spherical AOs are
    centered on the body-frame z axis.

    The squared-operator matrix is the sum of the full action Grams of
    ``K_x`` and ``K_y``. The action can extend outside the retained orbital
    or AO span. It is represented exactly using original and derivative AOs.
    """
    n_r, n_ao, n_channels = orbitals.coefficients.shape
    lambdas = np.asarray(lambda_values)
    parities = np.asarray(inversion_parity)
    if lambdas.shape != (n_channels,) or parities.shape != (n_channels,):
        raise ValueError("Supply one electronic projection and parity per orbital.")
    delta_lambda = np.abs(np.subtract.outer(lambdas, lambdas))
    same_parity = np.equal.outer(parities, parities)
    l_perp_allowed = same_parity & (delta_lambda == 0)
    k_y_allowed = same_parity & (delta_lambda == 1)

    dtype = orbitals.coefficients.dtype
    l_perp_squared = np.empty((n_r, n_channels, n_channels), dtype=dtype)
    k_y = np.empty_like(l_perp_squared)
    local_generators = ao_atoms = None
    identity = np.eye(n_channels)
    for i, radius in enumerate(orbitals.internuclear_distance):
        molecule = orbitals.molecule_at_radius(radius)
        if local_generators is None:
            local_generators, ao_atoms = _centered_ao_generators(molecule)
        coefficients = orbitals.coefficients[i]
        center_z = molecule.atom_coords()[ao_atoms, 2]
        overlap = molecule.intor_symmetric("int1e_ovlp")
        metric = coefficients.conj().T @ overlap @ coefficients
        if not np.allclose(metric, identity, atol=1e-8, rtol=0):
            error = np.max(np.abs(metric - identity))
            raise ValueError(
                f"Electronic orbitals at R={radius:.12g} bohr must be "
                f"orthonormal for the rotational projection (max error {error:.3e})."
            )
        bra_derivative = molecule.intor("int1e_ipovlp", comp=3)
        derivative_gram = molecule.intor("int1e_ipovlpip", comp=9).reshape(
            3, 3, n_ao, n_ao
        )

        gram = np.zeros((n_channels, n_channels), dtype=dtype)
        for rotation_axis, derivative_axis, sign in ((0, 1, 1), (1, 0, -1)):
            # K_x = K_x(local) + Z_A*d_y, K_y = K_y(local) - Z_A*d_x.
            # The translation term is essential for shells away from the midpoint.
            local = local_generators[rotation_axis] @ coefficients
            shift = (sign * center_z[:, None]) * coefficients
            derivative = bra_derivative[derivative_axis]
            ao_action = overlap @ local + derivative.T @ shift
            derivative_action = (
                derivative @ local
                + derivative_gram[derivative_axis, derivative_axis] @ shift
            )
            gram += local.conj().T @ ao_action + shift.conj().T @ derivative_action
            if rotation_axis == 1:
                generator = coefficients.conj().T @ ao_action

        l_perp_squared[i] = np.where(l_perp_allowed, 0.5 * (gram + gram.conj().T), 0)
        k_y[i] = np.where(k_y_allowed, 0.5 * (generator - generator.conj().T), 0)

    return l_perp_squared, k_y
