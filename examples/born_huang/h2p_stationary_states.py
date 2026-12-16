"""Compute the lowest field-free H2+ Born–Huang levels for selected J values."""

import numpy as np

from born_oppenheimer_dynamics import BornHuangDiatomic, compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)


basis = "aug-cc-pV5Z"
j_values = (0, 2, 4)
n_states = 5
grid_options = dict(
    nodes=(0, 2, 4, 8, 12),
    n_points=(21, 21, 15, 15),
)
kinetic_options = {
    "Uncorrected": dict(dboc=False, non_adiabatic=False),
    "DBOC only": dict(dboc=True, non_adiabatic=False),
    "DBOC + nonadiabatic": dict(dboc=True, non_adiabatic=True),
}

grid = BornHuangDiatomic.make_radial_grid(**grid_options)
channels = compute_h2plus_gto_channels(
    basis=basis,
    radial_grid=grid.r[1:],
    n_sigma_g=2,
    n_sigma_u=2,
    n_pi_g=1,
    n_pi_u=1,
    include_orbitals=True,
)
spectra = {}
for setting, options in kinetic_options.items():
    spectra[setting] = compute_stationary_states(
        channels,
        j_values=j_values,
        n_states=n_states,
        **grid_options,
        **options,
    )

print(f"H2+ field-free energies in Hartree ({basis})")
headings = " ".join(f"{setting:>22}" for setting in spectra)
print(f"{'J':>4} {'ν':>6} {headings}")
for j in j_values:
    for level in range(n_states):
        label = BornHuangStateLabel(j=j, level=level)
        energies = " ".join(
            f"{states[label].energy:22.12f}" for states in spectra.values()
        )
        print(f"{j:4d} {level:6d} {energies}")

if 0 in j_values:
    ground_label = BornHuangStateLabel(j=0, level=0)
    ground_states = [states[ground_label] for states in spectra.values()]
    channel_populations = np.column_stack([
        (np.abs(state.nuclear_state) ** 2) @ state.basis.radial_weights
        for state in ground_states
    ])

    print("\nGround-state electronic channel populations (J=0, ν=0)")
    print(f"{'Channel':<16} {headings}")
    for channel, population in zip(
        ground_states[0].channel_labels, channel_populations, strict=True
    ):
        values = " ".join(f"{value:22.10e}" for value in population)
        print(f"{channel:<16} {values}")
