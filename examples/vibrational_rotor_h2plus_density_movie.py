"""Run the H2+ alignment pulse and save an electron/proton density movie.

The rotor is propagated first. Density frames are evaluated from its saved
time slices and written to an NPZ archive before rendering. The archive can
also be rendered independently with plot_vibrational_rotor_h2plus_density.py.
"""

import argparse
from pathlib import Path

import numpy as np
from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from scipy.constants import physical_constants
from scipy.special import sph_harm_y
from tqdm.auto import tqdm

from born_oppenheimer_dynamics import VibrationalRotorDiatomic, compute_h2plus_gto


AU_TO_FS = physical_constants["atomic unit of time"][0] * 1e15


def movie_time_grid(final_time, omega, max_time_step=0.25):
    """Fit a uniform movie time grid to about four frames per optical cycle."""
    frame_intervals = max(1, round(final_time * 2 * omega / np.pi))
    frame_spacing = final_time / frame_intervals
    steps_per_frame = int(np.ceil(frame_spacing / max_time_step))
    n_steps = frame_intervals * steps_per_frame
    # The rotor rounds final_time / time_step up to the next integer.
    time_step = np.nextafter(final_time / n_steps, np.inf)
    return time_step, steps_per_frame


def proton_plane_interpolants(grid, ell):
    """Return axes and interpolation factors for a proton density plane."""
    proton_x = np.linspace(-2.0, 2.0, 101)
    proton_z = proton_x.copy()
    x_grid, z_grid = np.meshgrid(proton_x, proton_z)
    radius = np.hypot(x_grid, z_grid).ravel()
    cos_theta = np.divide(
        z_grid.ravel(), radius, out=np.ones_like(radius), where=radius > 0
    )
    theta = np.arccos(cos_theta)
    # Each proton lies at ±R/2. Use the limit of u_0(R)/R at the origin.
    bond_length = np.where(radius > 0, 2 * radius, 1e-6)
    radial = grid.interpolation_matrix(bond_length)[:, 1:-1]
    radial /= bond_length[:, None]
    harmonics = sph_harm_y(ell[:, None], 0, theta[None, :], 0.0)
    harmonics[:, radius == 0] = (ell[:, None] == 0) / np.sqrt(4 * np.pi)
    return proton_x, proton_z, radial, harmonics


def sample_density_frames(calculation, snapshots):
    """Return x-z sections of the electron and two-proton number densities."""
    x = np.linspace(-4.0, 4.0, 49)
    z = x.copy()
    x_half, z_half = np.meshgrid(x[x >= 0], z)
    electron_points = np.stack((x_half, np.zeros_like(x_half), z_half), axis=-1)

    proton_x, proton_z, radial, harmonics = proton_plane_interpolants(
        calculation.grid, calculation.ell
    )
    ell = calculation.ell[:, None]

    electronic_density = []
    proton_density = []
    for snapshot in tqdm(snapshots, desc="Sample density frames"):
        half_density = snapshot.electronic_density(electron_points, n_theta=15, n_phi=12)
        electronic_density.append(
            np.concatenate((half_density[:, :0:-1], half_density), axis=1)
        )

        channel_values = (snapshot.nuclear_state @ radial.T) * harmonics
        psi_plus = channel_values.sum(axis=0)
        psi_minus = ((-1) ** ell * channel_values).sum(axis=0)
        # d³R = 8 d³r_p for either proton, and the two densities add.
        density = 8 * (np.abs(psi_plus) ** 2 + np.abs(psi_minus) ** 2)
        proton_density.append(density.reshape(len(proton_z), len(proton_x)))

    return dict(
        x=x,
        z=z,
        proton_x=proton_x,
        proton_z=proton_z,
        electronic_density=np.asarray(electronic_density),
        proton_density=np.asarray(proton_density),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Directory for the simulation and movie."
    )
    parser.add_argument(
        "--static-polarizability", action="store_true",
        help="Use the zero-frequency polarizability and electronic dressing.",
    )
    parser.add_argument(
        "--frames-only", action="store_true", help="Skip rendering the movie."
    )
    parser.add_argument(
        "--movie-format", choices=("mov", "mp4", "gif"), default="mov",
        help="Output format (default: mov; mov and mp4 require FFmpeg).",
    )
    args = parser.parse_args()
    suffix = "_static" if args.static_polarizability else ""
    default_dir = f"h2plus_density_movie{suffix}"
    output_dir = args.output_dir or Path("workspace") / default_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # The same alignment pulse and time window as vibrational_rotor_h2plus.py.
    pulse = TrigonometricGaussianLaser(
        E0=0.058, omega=0.057, phase=0.0, sigma=745.0, n=2, gauge="length"
    )
    response_frequency = 0.0 if args.static_polarizability else pulse.omega
    final_time = 4 * pulse.t_end
    time_step, steps_per_frame = movie_time_grid(final_time, pulse.omega)
    # Keep the radial box below the one-photon crossing for Eq. (5.13).
    grid_options = dict(r_max=4.0, element_size=1.0, n_points=(5, 9, 9, 9))
    grid = VibrationalRotorDiatomic.make_radial_grid(**grid_options)
    data = compute_h2plus_gto(
        basis="cc-pVDZ",
        radial_grid=grid.r[1:],
        frequencies=response_frequency,
        include_orbitals=True,
    )
    data.save(output_dir / "orbitals.npz")
    calculation = VibrationalRotorDiatomic(
        ("H-1", "H-1"),
        data.to_diatomic_surfaces(),
        **grid_options,
        l_max=12,
        fields=pulse,
        final_time=final_time,
        time_step=time_step,
        sample_interval=12,
    )
    frame_steps = np.arange(0, calculation.n_steps + 1, steps_per_frame)
    result = calculation.run(
        sample_dressing=True,
        snapshot_times=frame_steps * calculation.time_step,
        progress=True,
    )
    result.save(output_dir / "rotor_snapshots.npz")

    frame_path = output_dir / "density_frames.npz"
    snapshot_times = np.asarray([snapshot.time for snapshot in result.snapshots])
    np.savez_compressed(
        frame_path,
        times_fs=AU_TO_FS * snapshot_times,
        pulse_end_fs=AU_TO_FS * pulse.t_end,
        response_frequency_au=response_frequency,
        field_times_fs=AU_TO_FS * result.times,
        electric_field=result.electric_field,
        expectation_cos_theta_squared=result.expectation_cos_theta_squared,
        **sample_density_frames(calculation, result.snapshots),
    )
    print(f"Saved {len(result.snapshots)} density frames to {frame_path}")

    if not args.frames_only:
        from plot_vibrational_rotor_h2plus_density import render_density_movie

        movie_path = output_dir / f"h2plus_alignment_density.{args.movie_format}"
        try:
            render_density_movie(frame_path, movie_path)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{parser.prog}: {error}\n")
        print(f"Saved movie to {movie_path}")


if __name__ == "__main__":
    main()
