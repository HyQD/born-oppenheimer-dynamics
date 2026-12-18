"""Align H2+ with an 800 nm pulse using the vibrational-rotor model.

Compute aug-cc-pV5Z GTO electronic data on a 12-bohr Gauss–Legendre–Lobatto
FEM-DVR radial grid with three 4-bohr elements and 15 points per element.
Use the same nuclear reduced mass and Manolopoulos CAP starting at 8 bohr
as the Born–Huang alignment example.
Choose static or frequency-dependent polarizability for propagation from the
isotropic ground state. Use the same response frequency for the first-order
electronic dressing of the saved wavefunctions.
The dynamic response is an undamped, fixed-grid diagnostic spanning the
one-photon electronic resonance between radial nodes.

Save the alignment, electronic data, and trajectory under
``examples_output/vib_rotor/h2p_alignment/``. Optionally animate the
electron and two-proton densities as MOV, GIF, or both.
"""

import warnings
from pathlib import Path

from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from grid_lib.spherical_coordinates import ManolopoulosCAP
from matplotlib import pyplot as plt
from scipy.constants import physical_constants

from born_oppenheimer_dynamics import (
    DiatomicMolecule,
    VibrationalRotorDiatomic,
    compute_h2plus_gto,
)
from born_oppenheimer_dynamics.density_movie import (
    available_movie_formats,
    density_movie,
    render_density_movie,
)


def ask_choice(question, choices, default):
    while True:
        try:
            prompt = f"{question} ({'/'.join(choices)}) [{default}] "
            answer = input(prompt).strip().lower()
        except EOFError:
            return default
        if not answer:
            return default
        if answer in choices:
            return answer
        print(f"Choose one of {', '.join(choices)}.")


basis = "aug-cc-pV5Z"
grid_specs = dict(
    nodes=(0, 4, 8, 12),
    n_points=(15, 15, 15),
)
molecule = DiatomicMolecule(("H-1", "H-1"), mass_kind="nuclear")
cap = ManolopoulosCAP(r0=8.0, particle_mass=molecule.reduced_mass)
output_dir = Path("examples_output/vib_rotor/h2p_alignment")
steps_per_frame = 116  # About four frames per optical cycle at dt=0.25 a.u.

if not output_dir.exists():
    warnings.warn(f"The output directory {output_dir.resolve()} will be created.")

response = ask_choice(
    "Polarizability (dynamic is frequency-dependent)", ("static", "dynamic"), "dynamic",
)
if "mov" in available_movie_formats():
    movie_choice = ask_choice(
        "Electron and proton density movie", ("mov", "gif", "both", "no"), "mov",
    )
else:
    print("MOV needs FFmpeg. GIF output is available.")
    movie_choice = ask_choice("Electron and proton density movie", ("gif", "no"), "gif")
make_movie = movie_choice != "no"
movie_formats = ("mov", "gif") if movie_choice == "both" else (movie_choice,)
output_dir.mkdir(parents=True, exist_ok=True)

pulse = TrigonometricGaussianLaser(
    E0=0.058,
    omega=0.057,
    phase=0.0,
    sigma=745.0,
    n=2,
    gauge="length",
)
response_frequency = 0.0 if response == "static" else pulse.omega
if response == "dynamic":
    warnings.warn(
        "The radial box spans the 800 nm electronic resonance. The dynamic "
        "polarizability and dressing are undamped, fixed-grid diagnostics."
    )

grid = VibrationalRotorDiatomic.make_radial_grid(**grid_specs)
data = compute_h2plus_gto(
    basis=basis,
    radial_grid=grid.r[1:],
    frequencies=response_frequency,
    include_orbitals=True,
)
data.save(output_dir / f"electronic_data_{response}.npz")
calculation = VibrationalRotorDiatomic(
    molecule,
    data.to_diatomic_surfaces(frequency=response_frequency),
    **grid_specs,
    l_max=12,
    initial_state="groundstate",
    fields=pulse,
    cap=cap,
    time_step=0.25,
    final_time=4 * pulse.t_end,
    sample_interval=16,
)

if make_movie:
    snapshot_steps = (
        *range(0, calculation.n_steps, steps_per_frame), calculation.n_steps,
    )
else:
    requested_snapshot_times = (
        calculation.initial_time, pulse.tc, pulse.t_end, calculation.final_time,
    )
    snapshot_steps = tuple(
        round((time - calculation.initial_time) / calculation.time_step)
        for time in requested_snapshot_times
    )
snapshot_times = tuple(
    calculation.initial_time + step * calculation.time_step for step in snapshot_steps
)
result = calculation.run(
    snapshot_times=snapshot_times,
    sample_dressing=True,
    nodewise_dressing=(response == "dynamic"),
    progress=True,
)
result.save(output_dir / f"trajectory_{response}.npz")

au_to_fs = physical_constants["atomic unit of time"][0] * 1e15
fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
ax.plot(result.times * au_to_fs, result.expectation_cos_theta_squared)
ax.axvline(pulse.t_end * au_to_fs, color="0.45", linestyle="--", label="Pulse end")
ax.set(
    xlabel="Time (fs)",
    ylabel=r"$\langle\cos^2\theta\rangle$",
    title=f"{response.capitalize()} polarizability",
)
ax.legend()
fig.savefig(output_dir / f"alignment_{response}.png", dpi=180)
plt.close(fig)

print(f"Initial alignment {result.expectation_cos_theta_squared[0]:.12f}")
print(f"Peak alignment {result.expectation_cos_theta_squared.max():.12f}")
print(f"Final norm {result.norms[-1]:.12f}")
print(f"Saved {len(result.snapshots)} snapshots and the alignment plot to {output_dir}")

if make_movie:
    frames_path = output_dir / f"density_frames_{response}.npz"
    movie_path = density_movie(
        result,
        output_dir / f"density_{response}.{movie_formats[0]}",
        grid=calculation.grid,
        pulse_end=pulse.t_end,
        frames_path=frames_path,
        response_frequency_au=response_frequency,
    )
    print(f"Saved the density movie to {movie_path}")
    for movie_format in movie_formats[1:]:
        movie_path = output_dir / f"density_{response}.{movie_format}"
        render_density_movie(frames_path, movie_path)
        print(f"Saved the density movie to {movie_path}")
