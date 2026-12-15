"""Propagate an H2+ excited level selected by label or precomputed state."""

import numpy as np

from born_oppenheimer_dynamics import compute_h2plus_gto_channels
from born_oppenheimer_dynamics.born_huang.dynamics import BornHuangDiatomic
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)


def main():
    grid_options = dict(nodes=(0, 4, 8, 12), n_points=15)
    kinetic_options = dict(dboc=True, non_adiabatic=True)
    grid = BornHuangDiatomic.make_radial_grid(**grid_options)
    channels = compute_h2plus_gto_channels(
        basis="aug-cc-pV5Z",
        radial_grid=grid.r[1:],
        n_sigma_g=2,
        n_sigma_u=2,
        n_pi_g=1,
        n_pi_u=1,
        include_orbitals=True,
    )

    label = BornHuangStateLabel(j=2, level=1)
    states = compute_stationary_states(
        channels,
        j_values=(label.j,),
        n_states=label.level + 1,
        **grid_options,
        **kinetic_options,
    )

    # A field-free run isolates the choice of initial-state input.
    dynamics_options = dict(
        **grid_options,
        **kinetic_options,
        j_max=6,
        final_time=10.0,
        time_step=0.25,
    )
    labeled = BornHuangDiatomic(channels, **dynamics_options, initial_state=label)
    precomputed = BornHuangDiatomic(
        channels, **dynamics_options, initial_state=states[label],
    )
    labeled_result = labeled.run(snapshot_times=(0.0,))
    precomputed_result = precomputed.run(snapshot_times=(0.0,))

    print(f"Field-free H2+ propagation from J={label.j}, level={label.level}")
    print(
        f"{'Initialization':<16} {'Initial energy (Eh)':>20} "
        f"{'Final norm':>14} {'Final <cos^2(theta)>':>22}"
    )
    for method, calculation, result in (
        ("By label", labeled, labeled_result),
        ("Precomputed", precomputed, precomputed_result),
    ):
        print(
            f"{method:<16} {calculation.initial_energy:20.12f} "
            f"{result.norms[-1]:14.12f} {result.expectation_cos_theta_squared[-1]:22.12f}"
        )

    weights = precomputed_result.radial_weights
    pairs = (
        (
            "Initial",
            labeled_result.snapshots[0].nuclear_state,
            precomputed_result.snapshots[0].nuclear_state,
        ),
        ("Final", labeled_result.final_state, precomputed_result.final_state),
    )
    for when, first, second in pairs:
        overlap = np.vdot(first, second * weights)
        print(f"{when} overlap magnitude {abs(overlap):.12f}")


if __name__ == "__main__":
    main()
