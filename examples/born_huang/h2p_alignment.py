"""Simulate H2+ alignment by an 800 nm pulse with the Born–Huang model.

Start in the isotropic J=0 ground state and propagate the retained Sigma and
Pi channels through the pulse and the subsequent field-free evolution. The
electronic data use an aug-cc-pV5Z Gaussian-type orbital basis. The relative
protonic coordinate uses a 12-bohr Gauss–Legendre–Lobatto FEM-DVR radial grid
and spherical harmonics, with a Manolopoulos absorber starting at 8 bohr.

Choose DBOC and nonadiabatic corrections independently at startup. The
example saves the alignment plot and wavefunction trajectory under
``examples_output/h2p_alignment/``. The optional movies, in MOV or GIF
format or both, show the laboratory-frame electron and two-proton densities
from the same snapshots.
"""

import warnings
from pathlib import Path

from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from grid_lib.spherical_coordinates import ManolopoulosCAP
from matplotlib import pyplot as plt
from matter_field_params import reduced_mass
from scipy.constants import physical_constants

from born_oppenheimer_dynamics import BornHuangDiatomic, compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.stationary_states import BornHuangStateLabel
from born_oppenheimer_dynamics.density_movie import (
    available_movie_formats,
    density_movie,
    render_density_movie,
)


def ask_yes_no(question, *, default=False):
    choices = "Y/n" if default else "y/N"
    while True:
        try:
            answer = input(f"{question} [{choices}] ").strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Enter yes or no.")


def ask_movie_formats():
    if "mov" not in available_movie_formats():
        print("MOV needs FFmpeg. The example will save the movie as a GIF.")
        return ("gif",)
    while True:
        try:
            answer = input("Movie format (mov/gif/both) [mov] ").strip().lower()
        except EOFError:
            return ("mov",)
        answer = answer.removeprefix(".") or "mov"
        if answer in ("mov", "gif"):
            return (answer,)
        if answer == "both":
            return ("mov", "gif")
        print("Enter mov, gif, or both.")


basis = "aug-cc-pV5Z"
grid_options = dict(
    nodes=(0, 4, 8, 12),
    n_points=(15, 15, 15),
)
nuclear_reduced_mass = reduced_mass(
    ("H-1", "H-1"), units="electron_mass", mass_kind="nuclear"
)
cap = ManolopoulosCAP(r0=8.0, particle_mass=nuclear_reduced_mass)
initial_state = BornHuangStateLabel(j=0, level=0)
output_dir = Path("examples_output/h2p_alignment")
steps_per_frame = 116  # About four frames per optical cycle at dt=0.25 a.u.

if not output_dir.exists():
    warnings.warn(f"The output directory {output_dir.resolve()} will be created.")

make_movie = ask_yes_no("Make a movie of the electron and proton densities?", default=True)
movie_formats = ask_movie_formats() if make_movie else ()
dboc = ask_yes_no("Include DBOC?")
non_adiabatic = ask_yes_no("Include nonadiabatic corrections?")
output_dir.mkdir(parents=True, exist_ok=True)

pulse = TrigonometricGaussianLaser(
    E0=0.058,
    omega=0.057,
    phase=0.0,
    sigma=745.0,
    n=2,
    gauge="length",
)

grid = BornHuangDiatomic.make_radial_grid(**grid_options)
channels = compute_h2plus_gto_channels(
    basis=basis,
    radial_grid=grid.r[1:],
    n_sigma_g=8,
    n_sigma_u=8,
    n_pi_g=8,
    n_pi_u=8,
    n_delta_g=0,
    n_delta_u=0,
    include_orbitals=True,  # Store the orbitals needed by either kinetic correction.
)
calculation = BornHuangDiatomic(
    channels,
    **grid_options,
    j_max=12,
    initial_state=initial_state,
    fields=pulse,
    cap=cap,
    dboc=dboc,
    non_adiabatic=non_adiabatic,
    reduced_mass_override=nuclear_reduced_mass,
    time_step=0.25,
    final_time=4 * pulse.t_end,
    sample_interval=1,
)

if make_movie:
    snapshot_steps = (*range(0, calculation.n_steps, steps_per_frame), calculation.n_steps)
else:
    snapshot_steps = tuple(
        round((time - calculation.initial_time) / calculation.time_step)
        for time in (calculation.initial_time, pulse.tc, pulse.t_end, calculation.final_time)
    )
snapshot_times = tuple(
    calculation.initial_time + step * calculation.time_step for step in snapshot_steps
)
result = calculation.run(snapshot_times=snapshot_times, progress=True)

result.save(output_dir / "trajectory.npz")

au_to_fs = physical_constants["atomic unit of time"][0] * 1e15
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.plot(result.times * au_to_fs, result.expectation_cos_theta_squared)
ax.axvline(pulse.t_end * au_to_fs, color="0.45", linestyle="--", label="Pulse end")
ax.set(xlabel="Time (fs)", ylabel=r"$\langle\cos^2\theta\rangle$")
ax.legend()
fig.savefig(output_dir / "alignment.png", dpi=180)
plt.close(fig)

print(f"Initial alignment {result.expectation_cos_theta_squared[0]:.12f}")
print(f"Peak alignment {result.expectation_cos_theta_squared.max():.12f}")
print(f"Final norm {result.norms[-1]:.12f}")
print(f"Saved {len(result.snapshots)} snapshots and the alignment plot to {output_dir}")

if make_movie:
    frames_path = output_dir / "density_frames.npz"
    movie_path = density_movie(
        result,
        output_dir / f"density.{movie_formats[0]}",
        grid=calculation.grid,
        pulse_end=pulse.t_end,
        frames_path=frames_path,
    )
    print(f"Saved the density movie to {movie_path}")
    for movie_format in movie_formats[1:]:
        movie_path = output_dir / f"density.{movie_format}"
        render_density_movie(frames_path, movie_path)
        print(f"Saved the density movie to {movie_path}")
