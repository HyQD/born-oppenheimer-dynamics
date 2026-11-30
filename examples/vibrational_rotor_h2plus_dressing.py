"""Sample off-resonant H2+ electronic dressing and save wavefunction snapshots."""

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
    r_max = 4.0
    electronic_data = compute_h2plus_gto(
        basis="cc-pVDZ",
        radial_range=(0.1, r_max, 0.05),
        frequencies=omega,
        include_transitions=True,
    )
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
        r_max=r_max,
        element_size=1.0,
        n_points=(5, 9, 9, 9),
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


if __name__ == "__main__":
    main()
