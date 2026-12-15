"""Align the isotropic H2+ ground state with an 800 nm pulse."""

from pathlib import Path

from electromagnetic_fields.dipole_fields import TrigonometricGaussianLaser
from grid_lib.spherical_coordinates import ManolopoulosCAP
from matplotlib import pyplot as plt
from matter_field_params import reduced_mass
from scipy.constants import physical_constants

from born_oppenheimer_dynamics import BornHuangDiatomic, compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.stationary_states import BornHuangStateLabel


basis = "aug-cc-pV5Z"
grid_options = dict(
    nodes=(0, 4, 8, 12),
    n_points=(15, 15, 15),
)
nuclear_reduced_mass = reduced_mass(
    ("H-1", "H-1"), units="electron_mass", mass_kind="nuclear"
)
cap = ManolopoulosCAP(r0=8.0, particle_mass=nuclear_reduced_mass)
dboc = False
non_adiabatic = False
initial_state = BornHuangStateLabel(j=0, level=0)
output_dir = Path("workspace/h2p_alignment")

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
    n_sigma_g=4,
    n_sigma_u=4,
    n_pi_g=4,
    n_pi_u=4,
    n_delta_g=0,
    n_delta_u=0,
    include_orbitals=True,  # Store the orbitals needed by either kinetic correction.
)
calculation = BornHuangDiatomic(
    channels,
    **grid_options,
    j_max=6,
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

requested_snapshot_times = (
    calculation.initial_time,
    pulse.tc,
    pulse.t_end,
    calculation.final_time,
)
# Convert the requested times to the nearest steps on the propagation grid.
snapshot_steps = tuple(
    round((time - calculation.initial_time) / calculation.time_step)
    for time in requested_snapshot_times
)
snapshot_times = tuple(
    calculation.initial_time + step * calculation.time_step for step in snapshot_steps
)
result = calculation.run(snapshot_times=snapshot_times, progress=True)

output_dir.mkdir(parents=True, exist_ok=True)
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
saved_times_fs = ", ".join(
    f"{snapshot.time * au_to_fs:.3f}" for snapshot in result.snapshots
)
print(f"Wavefunction snapshot times (fs) {saved_times_fs}")
print(f"Saved the alignment plot and trajectory to {output_dir}")
