"""Compare H2+ Franck–Condon factors with and without DBOC."""

import numpy as np

from born_oppenheimer_dynamics import (
    BornHuangDiatomic,
    compute_h2plus_gto_sigma_channels,
)
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)
from born_oppenheimer_dynamics.born_huang.transitions import franck_condon_factors


basis = "aug-cc-pV5Z"
grid_options = dict(
    nodes=(0, 2, 4, 8, 12),
    n_points=(21, 21, 15, 15),
)
initial_label = BornHuangStateLabel(j=0, level=0)
final_j = 1
n_to_print = 8

grid = BornHuangDiatomic.make_radial_grid(**grid_options)
channels = compute_h2plus_gto_sigma_channels(
    basis=basis,
    radial_grid=grid.r[1:],
    include_orbitals=True,
)
# In the two-channel model, J=1 contains only the 2p sigma_u radial ladder.
n_radial = len(grid.r[1:-1])
final_labels = [BornHuangStateLabel(j=final_j, level=level) for level in range(n_radial)]

factors = {}
for setting, dboc in (("Uncorrected", False), ("DBOC", True)):
    states = compute_stationary_states(
        channels,
        j_values=(initial_label.j, final_j),
        n_states=n_radial,
        **grid_options,
        dboc=dboc,
        non_adiabatic=False,
    )
    initial = states[initial_label]
    final = [states[label] for label in final_labels]
    factors[setting] = franck_condon_factors(initial, final)[:, 0]

strongest_levels = np.argsort(factors["Uncorrected"])[::-1][:n_to_print]
print(f"H2+ Franck–Condon factors ({basis})")
print(f"1s σ_g (J={initial_label.j}, ν={initial_label.level}) → 2p σ_u (J={final_j})")
print(f"Largest {len(strongest_levels)} uncorrected factors")
print(f"{'ν_f':>5} {'Uncorrected':>16} {'DBOC':>16}")
for level in strongest_levels:
    print(
        f"{level:5d} {factors['Uncorrected'][level]:16.8e} {factors['DBOC'][level]:16.8e}"
    )
print(f"{'Sum':>5} {factors['Uncorrected'].sum():16.8e} {factors['DBOC'].sum():16.8e}")
