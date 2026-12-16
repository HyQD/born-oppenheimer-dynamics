"""Compare field-free H2+ Born–Huang states with three kinetic treatments.

Compute the electronic data in the aug-cc-pV5Z Gaussian-type orbital (GTO)
basis. Represent the relative protonic coordinate with a Gauss–Legendre–Lobatto
FEM-DVR radial grid and a spherical-harmonic angular expansion.

Compare the adiabatic, DBOC, and DBOC plus nonadiabatic calculations on the
same grid. By default, print the five lowest energies for each J from 0
through 4 and the electronic channel populations of the lowest state at each J.
"""

import numpy as np

from born_oppenheimer_dynamics import BornHuangDiatomic, compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)


basis = "aug-cc-pV5Z"
j_values = (0, 1, 2, 3, 4)
n_states = 5
grid_specs = dict(
    nodes=(0, 2, 4, 8, 12),
    n_points=(21, 21, 15, 15),
)
kinetic_options = {
    "Adiabatic": dict(dboc=False, non_adiabatic=False),
    "DBOC": dict(dboc=True, non_adiabatic=False),
    "DBOC+non-adiabatic": dict(dboc=True, non_adiabatic=True),
}

grid = BornHuangDiatomic.make_radial_grid(**grid_specs)
channels = compute_h2plus_gto_channels(
    basis=basis,
    radial_grid=grid.r[1:],
    n_sigma_g=4,
    n_sigma_u=4,
    n_pi_g=2,
    n_pi_u=2,
    include_orbitals=True,
)
spectra = {}
for setting, options in kinetic_options.items():
    spectra[setting] = compute_stationary_states(
        channels,
        j_values=j_values,
        n_states=n_states,
        **grid_specs,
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

for j in j_values:
    label = BornHuangStateLabel(j=j, level=0)
    lowest_states = [states[label] for states in spectra.values()]
    channel_populations = np.column_stack([
        (np.abs(state.nuclear_state) ** 2) @ state.basis.radial_weights
        for state in lowest_states
    ])

    print(f"\nLowest-state electronic channel populations (J={j}, ν=0)")
    print(f"{'Channel':<16} {headings}")
    for channel, population in zip(
        lowest_states[0].channel_labels, channel_populations, strict=True
    ):
        values = " ".join(f"{value:22.10e}" for value in population)
        print(f"{channel:<16} {values}")
