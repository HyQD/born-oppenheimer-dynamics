"""Shared FEM-DVR radial grid and kinetic operator for diatomic dynamics."""

from numbers import Real

import numpy as np
from grid_lib.pseudospectral_grids import FEMDVR, GaussLegendreLobatto, Linear_map


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar.")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real scalar.")
    return float(value)


def _positive_real(value, name):
    result = _finite_real(value, name)
    if result <= 0:
        raise ValueError(f"{name} must be positive.")
    return result


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, np.integer)
    ):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return int(value)


def make_radial_grid(
    *, r_max=None, nodes=None, n_elements=None, element_size=None, n_points=15
):
    """Build the FEM-DVR grid for tabulating electronic data at its nodes.

    ``grid.r[1:-1]`` are the propagated interior nodes. Include the outer
    endpoint ``grid.r[-1]`` when tabulating the electronic surfaces.
    """
    if nodes is None:
        r_max = _positive_real(r_max, "r_max")
        if element_size is not None:
            element_size = _positive_real(element_size, "element_size")
            element_count = r_max / element_size
            rounded_count = round(element_count)
            if rounded_count < 1 or not np.isclose(
                element_count, rounded_count, rtol=0.0, atol=1e-12
            ):
                raise ValueError(
                    "r_max must be an integer multiple of element_size."
                )
            if n_elements is not None and _integer(
                n_elements, "n_elements", 1
            ) != rounded_count:
                raise ValueError(
                    "n_elements must agree with r_max and element_size."
                )
            n_elements = rounded_count
        else:
            n_elements = 10 if n_elements is None else _integer(
                n_elements, "n_elements", 1
            )
        boundaries = np.linspace(0.0, r_max, n_elements + 1)
    else:
        if element_size is not None:
            raise ValueError("element_size cannot be combined with explicit nodes.")
        boundaries = np.asarray(nodes)
        if (
            boundaries.ndim != 1
            or len(boundaries) < 2
            or np.iscomplexobj(boundaries)
            or not np.all(np.isfinite(boundaries))
            or boundaries[0] != 0
            or np.any(np.diff(boundaries) <= 0)
        ):
            raise ValueError(
                "nodes must be finite, increasing element boundaries starting at zero."
            )
        boundaries = boundaries.astype(float)
        if r_max is not None and not np.isclose(
            _positive_real(r_max, "r_max"), boundaries[-1], rtol=0, atol=1e-12
        ):
            raise ValueError("r_max must equal the final explicit node.")
        if n_elements is not None and _integer(
            n_elements, "n_elements", 1
        ) != len(boundaries) - 1:
            raise ValueError("n_elements must agree with the explicit nodes.")

    count = len(boundaries) - 1
    points = np.asarray(n_points)
    if points.ndim == 0:
        if isinstance(n_points, (bool, np.bool_)) or points.dtype.kind not in "iu":
            raise TypeError("n_points must contain integers.")
        points = np.full(count, int(points))
    elif points.shape == (count,) and points.dtype.kind in "iu":
        points = points.astype(int)
    else:
        raise ValueError("n_points must be one integer or one integer per element.")
    if np.any(points < 3):
        raise ValueError("Every element must contain at least three points.")
    return FEMDVR(
        boundaries, points, Linear_map, GaussLegendreLobatto, symmetrize=False
    )


def radial_kinetic_matrix(grid, mass):
    """Return the quadrature-weighted radial kinetic matrix on interior nodes."""
    mass = _positive_real(mass, "mass")
    sqrt_weights = np.sqrt(np.asarray(grid.weights[1:-1], dtype=float))
    derivative = np.asarray(grid.D2[1:-1, 1:-1], dtype=float)
    weighted = sqrt_weights[:, None] * derivative / sqrt_weights[None, :]
    weighted = 0.5 * (weighted + weighted.T)
    return -weighted / (2 * mass)


def evaluate_radial_cap(cap, radial_grid, r_max):
    """Evaluate and validate an optional absorber on the radial grid."""
    if cap is None:
        return None
    if not callable(cap):
        raise TypeError("cap must be callable or None.")
    radial_grid = np.asarray(radial_grid)
    values = np.asarray(cap(radial_grid.copy(), float(r_max)))
    if values.shape != radial_grid.shape:
        raise ValueError(
            f"cap must return an array with shape {radial_grid.shape}, "
            f"not {values.shape}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("cap must return finite values.")
    values = np.asarray(values, dtype=np.complex128)
    if np.any(values.imag > 0):
        raise ValueError(
            "The imaginary part of a complex absorbing potential must "
            "be non-positive."
        )
    return values
