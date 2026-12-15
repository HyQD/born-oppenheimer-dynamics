"""Sample H2+ electronic dressing and evaluate lab-frame density at snapshots."""

import numpy as np
from electromagnetic_fields.dipole_fields import SineSquareLaser

from born_oppenheimer_dynamics import (
    DiatomicMolecule,
    VibrationalRotorDiatomic,
    compute_h2plus_gto,
)


def main():
    # Select the same carrier frequency for the polarizability and Eq. (5.13).
    # The radial box stays below the 800 nm charge-resonance crossing.
    omega = 0.057  # a.u., approximately 800 nm
    grid_options = dict(r_max=4.0, element_size=1.0, n_points=(5, 9, 9, 9))
    grid = VibrationalRotorDiatomic.make_radial_grid(**grid_options)
    electronic_data = compute_h2plus_gto(
        basis="cc-pVDZ",
        # Include R_max for the potential curve. The nuclear amplitudes and
        # density quadrature use only the interior points.
        radial_grid=grid.r[1:],
        frequencies=omega,
        include_orbitals=True,
    )
    electronic_data.save("h2plus_vibrational_rotor_orbitals.npz")
    surfaces = electronic_data.to_diatomic_surfaces()
    pulse = SineSquareLaser(
        E0=0.005,
        omega=omega,
        ncycles=8,
        phase=np.pi / 2,
        gauge="length",
    )
    final_time = pulse.time_support[1]
    calculation = VibrationalRotorDiatomic(
        DiatomicMolecule(("H-1", "H-1")),
        surfaces,
        **grid_options,
        l_max=6,
        fields=pulse,
        final_time=final_time,
        time_step=final_time / 1024,
        sample_interval=16,
    )
    result = calculation.run(
        sample_dressing=True,
        snapshot_times=(0.0, final_time / 2, final_time),
    )
    result.save("h2plus_vibrational_rotor_dressing.npz")

    # Reconstruct the channel amplitudes at the pulse center and at one angle.
    # The leading axis includes the ground electronic channel.
    peak_snapshot = result.snapshots[1]
    channels = peak_snapshot.born_huang_channels(np.pi / 4)
    print(f"Sampled dressing array: {result.dressing_coefficients.shape}")
    print(f"Born–Huang channel array at the pulse center: {channels.shape}")

    # Evaluate a line through the nuclear midpoint along the lab z axis.
    z = np.linspace(-5.0, 5.0, 51)
    points = np.column_stack((np.zeros_like(z), np.zeros_like(z), z))
    snapshots = (result.snapshots[0], peak_snapshot)
    density = np.stack([snapshot.electronic_density(points) for snapshot in snapshots])
    np.savez_compressed(
        "h2plus_vibrational_rotor_electronic_density.npz",
        points=points,
        times=np.asarray([snapshot.time for snapshot in snapshots]),
        density=density,
    )


if __name__ == "__main__":
    main()
