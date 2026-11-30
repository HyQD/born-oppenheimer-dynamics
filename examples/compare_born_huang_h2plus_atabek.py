"""Compare the two-channel H2+ calculation with a saved Atabek benchmark."""

import argparse
from pathlib import Path

import numpy as np
from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from scipy.constants import m_e, physical_constants
from scipy.interpolate import CubicSpline

from born_oppenheimer_dynamics import BornHuangDiatomic, H2PlusSigmaChannels


def _legacy_surfaces(path, radial_grid):
    with np.load(path, allow_pickle=False) as archive:
        distances = archive["R"]
        energies = archive["E_R"]
        dipoles = archive["d_R"]
    if energies.shape != (2, len(distances)) or dipoles.shape != distances.shape:
        raise ValueError(
            "The legacy surfaces must contain two energy curves and one dipole curve."
        )

    # Reproduce Atabek's lower-end cubic extrapolation and upper-end flat tail.
    # Supplying the values at the DVR nodes avoids a second interpolation.
    points = np.minimum(radial_grid, distances[-1])
    return H2PlusSigmaChannels(
        radial_grid,
        CubicSpline(distances, energies, axis=1)(points).T,
        CubicSpline(distances, dipoles)(points),
        metadata={"source": str(path.resolve())},
    )


def _real_trace(archive, name, times):
    trace = archive[name]
    if (
        trace.shape != times.shape
        or not np.all(np.isfinite(trace))
        or np.any(np.abs(trace.imag) > 1e-12)
    ):
        raise ValueError(f"The reference {name} must be a real trace on the time grid.")
    return trace.real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("surfaces", type=Path, help="Legacy NPZ containing R, E_R, and d_R")
    parser.add_argument("reference", type=Path, help="Saved Atabek propagation NPZ")
    parser.add_argument("--output", type=Path, help="Optional new Born–Huang result NPZ")
    parser.add_argument("--progress", action="store_true", help="Show integration progress")
    args = parser.parse_args()
    if args.output is not None and (
        args.output.suffix != ".npz"
        or args.output.resolve() in (args.reference.resolve(), args.surfaces.resolve())
    ):
        parser.error("--output must be an .npz path distinct from both inputs.")

    grid_options = dict(r_max=12.0, n_elements=1, n_points=73)
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    surfaces = _legacy_surfaces(args.surfaces, grid.r[1:])
    pulse = TrigonometricGaussianLaser(
        E0=0.058, omega=0.057, phase=0.0, sigma=745.0, n=2, gauge="length"
    )
    time_step = 0.25
    # Atabek stops at the last full time step before the nominal final time.
    times = time_step * np.arange(int(4 * pulse.t_end / time_step) + 1)
    with np.load(args.reference, allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["time_points"], times)
        field = _real_trace(reference, "e_field_t", times)
        np.testing.assert_allclose(field, pulse(times), rtol=0, atol=1e-14)
        np.testing.assert_allclose(reference["r"], grid.r[1:-1], rtol=0, atol=1e-13)
        # The archived w_r_rdot has an extra factor dR/dx = 6 relative to
        # the weights used in the legacy normalization and observables.
        np.testing.assert_allclose(
            reference["w_r_rdot"] / 6, grid.weights[1:-1], rtol=0, atol=1e-12
        )
        alignment = _real_trace(reference, "expec_cost_sq", times)
        mean_r = _real_trace(reference, "expec_r", times)
        norms = _real_trace(reference, "norm_t", times)

    # Use the bare proton mass with the same arithmetic as the legacy script.
    proton_mass = physical_constants["proton mass"][0] / m_e
    reduced_mass = proton_mass * proton_mass / (proton_mass + proton_mass)
    result = BornHuangDiatomic(
        surfaces,
        **grid_options,
        j_max=20,
        fields=pulse,
        time_step=time_step,
        final_time=times[-1],
        sample_interval=1,
        reduced_mass_override=reduced_mass,
    ).run(progress=args.progress)
    np.testing.assert_array_equal(result.times, times)
    np.testing.assert_allclose(result.electric_field, field, rtol=0, atol=1e-14)

    difference = result.expectation_cos_theta_squared - alignment
    print(f"Compared {len(times)} samples using reduced mass {reduced_mass:.16g} m_e")
    print(f"Maximum absolute raw alignment difference: {np.max(np.abs(difference)):.6e}")
    print(f"RMS raw alignment difference: {np.sqrt(np.mean(difference**2)):.6e}")
    print(f"Final alignment difference (new minus Atabek): {difference[-1]:+.6e}")
    radial_error = np.max(np.abs(result.expectation_r - mean_r))
    print(f"Maximum absolute <R> difference: {radial_error:.6e} bohr")
    print(
        f"Maximum norm drift (new / Atabek): "
        f"{np.max(np.abs(result.norms - 1)):.6e} / {np.max(np.abs(norms - 1)):.6e}"
    )
    if args.output is not None:
        result.save(args.output)
        print(f"Saved Born–Huang results to {args.output}")


if __name__ == "__main__":
    main()
