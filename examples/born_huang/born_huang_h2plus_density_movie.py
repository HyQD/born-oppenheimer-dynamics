"""Save laboratory-frame electron and proton density movies of H2+."""

import argparse
import sys
from pathlib import Path

import numpy as np
from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from scipy.constants import physical_constants
from scipy.special import roots_legendre, sph_harm_y

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    compute_h2plus_gto_sigma_channels,
)
from born_oppenheimer_dynamics.born_huang import BornHuangResult
from born_oppenheimer_dynamics.vibrational_rotor.electronic_density import (
    _body_frame_points,
)

# Reuse the vibrational-rotor movie tools when this example is run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vib_rotor"))
from plot_vibrational_rotor_h2plus_density import render_density_movie
from vibrational_rotor_h2plus_density_movie import proton_plane_interpolants

GRID_OPTIONS = dict(r_max=4.0, element_size=1.0, n_points=(5, 9, 9, 9))
AU_TO_FS = physical_constants["atomic unit of time"][0] * 1e15


def run_alignment(grid, pulse, basis):
    channels = compute_h2plus_gto_sigma_channels(
        basis=basis, radial_grid=grid.r[1:], include_orbitals=True
    )
    pulse_steps = int(np.ceil(pulse.t_end / 0.25))
    time_step = np.nextafter(pulse.t_end / pulse_steps, np.inf)
    calculation = BornHuangDiatomic(
        channels,
        **GRID_OPTIONS,
        j_max=20,
        fields=pulse,
        time_step=time_step,
        final_time=4 * pulse.t_end,
        sample_interval=16,
    )
    # For this pulse, 116 integration steps divide the full window evenly
    # and give about four movie frames per optical cycle.
    frame_steps = np.arange(0, calculation.n_steps + 1, 116)
    return calculation.run(
        snapshot_times=frame_steps * calculation.time_step, progress=True
    )


def _orbital_kernels(orbitals, rho, z, cos_theta):
    """Cache azimuth-averaged electronic products for subsequent frames."""
    phi = np.linspace(0, np.pi, 9)
    azimuth_weights = np.full(len(phi), 1 / 8)
    azimuth_weights[[0, -1]] /= 2
    # Both Sigma orbitals are invariant under reflection in the body x-z plane.
    body_points = _body_frame_points(
        rho, z, cos_theta, np.sqrt(1 - cos_theta**2), np.cos(phi), np.sin(phi)
    )
    dtype = np.result_type(orbitals.coefficients.dtype, float)
    shape = (3, len(orbitals.internuclear_distance), len(cos_theta), len(rho))
    kernels = np.empty(shape, dtype=dtype)
    for i, radius in enumerate(orbitals.internuclear_distance):
        molecule = orbitals.molecule_at_radius(radius)
        coefficients = orbitals.coefficients[i]
        # Bound the memory of AO values for large basis sets.
        batch_size = max(
            1, 1_000_000 // (len(cos_theta) * len(phi) * len(coefficients))
        )
        for start in range(0, len(rho), batch_size):
            batch = slice(start, start + batch_size)
            points = body_points[:, :, batch].reshape(-1, 3)
            ao = molecule.eval_gto("GTOval_sph", points)
            values = (ao @ coefficients).reshape(len(cos_theta), len(phi), -1, 2)
            g, u = np.moveaxis(values, -1, 0)
            kernels[:, i, :, batch] = np.einsum(
                "f,stfp->stp",
                azimuth_weights,
                (np.abs(g) ** 2, np.abs(u) ** 2, g.conj() * u),
            )
    return kernels


def electron_frames(result, states):
    x = z = np.linspace(-4.0, 4.0, 49)
    rho, heights = np.meshgrid(x[x >= 0], z)
    # The g/even and u/odd products share even total parity under axis reversal.
    n_theta = 2 * max(12, (int(result.j[-1]) + 2) // 2)
    cos_theta, weights = roots_legendre(n_theta)
    cos_theta = cos_theta[n_theta // 2 :]
    weights = 4 * np.pi * weights[n_theta // 2 :]
    kernels = _orbital_kernels(
        result.electronic_orbitals, rho.ravel(), heights.ravel(), cos_theta
    )
    harmonics = sph_harm_y(result.j[:, None], 0, np.arccos(cos_theta), 0).real
    gerade = result.electronic_channel == 0
    g = states[:, gerade].transpose(0, 2, 1) @ harmonics[gerade]
    u = states[:, ~gerade].transpose(0, 2, 1) @ harmonics[~gerade]
    weights = result.radial_weights[:, None] * weights
    density = sum(
        (
            (amplitude * weights).reshape(len(states), -1)
            @ kernel.reshape(-1, rho.size)
        ).real
        for amplitude, kernel in zip(
            (np.abs(g) ** 2, np.abs(u) ** 2, 2 * g.conj() * u), kernels, strict=True
        )
    )
    half = np.maximum(density, 0.0).reshape(len(states), *rho.shape)
    return x, z, np.concatenate((half[:, :, :0:-1], half), axis=2)


def proton_frames(result, states, grid):
    x, z, radial, harmonics = proton_plane_interpolants(grid, result.j)
    gerade = result.electronic_channel == 0
    density = np.empty((len(states), len(z), len(x)))
    for i, state in enumerate(states):
        psi = (state @ radial.T) * harmonics
        ground = psi[gerade].sum(axis=0)
        excited = psi[~gerade].sum(axis=0)
        # Trace over the electronic states. Each proton has Jacobian 8
        # from r_p = ±R/2, and the two proton densities are equal by parity.
        density[i] = (16 * (np.abs(ground) ** 2 + np.abs(excited) ** 2)).reshape(
            density.shape[1:]
        )
    return x, z, density


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="aug-cc-pV5Z", help="Electronic basis set.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("workspace/h2plus_born_huang_density_movie"),
    )
    parser.add_argument(
        "--snapshots", type=Path, help="Reuse a saved run from this example."
    )
    parser.add_argument(
        "--frames-only", action="store_true", help="Skip encoding the movie."
    )
    parser.add_argument("--movie-format", choices=("mov", "mp4", "gif"), default="mov")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid = BornHuangDiatomic.make_radial_grid(**GRID_OPTIONS)
    pulse = TrigonometricGaussianLaser(
        E0=0.058, omega=0.057, phase=0.0, sigma=745.0, n=2, gauge="length"
    )
    if args.snapshots is None:
        result = run_alignment(grid, pulse, args.basis)
        result.save(args.output_dir / "born_huang_snapshots.npz")
    else:
        result = BornHuangResult.from_npz(args.snapshots)
    if result.electronic_orbitals is None or not result.snapshots:
        parser.error(
            "Density frames require saved nuclear snapshots and electronic orbitals."
        )
    if (
        not np.array_equal(result.radial_grid, grid.r[1:-1])
        or not np.array_equal(result.electronic_channel, result.j % 2)
        or not np.allclose(
            result.electric_field, pulse.electric_field(result.times), atol=1e-14
        )
    ):
        parser.error(
            "The snapshots must use this example's radial grid, parity, and pulse."
        )

    states = np.stack([snapshot.nuclear_state for snapshot in result.snapshots])
    x, z, electrons = electron_frames(result, states)
    proton_x, proton_z, protons = proton_frames(result, states, grid)
    frame_path = args.output_dir / "density_frames.npz"
    np.savez_compressed(
        frame_path,
        times_fs=AU_TO_FS * np.array([snapshot.time for snapshot in result.snapshots]),
        pulse_end_fs=AU_TO_FS * pulse.t_end,
        field_times_fs=AU_TO_FS * result.times,
        electric_field=result.electric_field,
        expectation_cos_theta_squared=result.expectation_cos_theta_squared,
        x=x,
        z=z,
        proton_x=proton_x,
        proton_z=proton_z,
        electronic_density=electrons,
        proton_density=protons,
    )
    print(f"Saved {len(states)} density frames to {frame_path}")
    if not args.frames_only:
        movie_path = (
            args.output_dir / f"born_huang_h2plus_alignment_density.{args.movie_format}"
        )
        render_density_movie(frame_path, movie_path)
        print(f"Saved movie to {movie_path}")


if __name__ == "__main__":
    main()
