# Born–Oppenheimer dynamics documentation

`born-oppenheimer-dynamics` provides time-dependent nuclear dynamics models for
diatomic molecules. All quantities are expressed in atomic units unless stated
otherwise.

The documentation is divided into the physical models and the numerical
components shared by them:

- [Installation](installation.md)
- [H2+ electronic properties](h2plus_electronic_properties.md)
- [Rigid-rotor model](rigid_rotor.md)
- [Vibrational-rotor model](vibrational_rotor.md)
- [Born–Huang model](born_huang.md)
- [Derivation of the H₂⁺ Born–Huang Hamiltonian](born_huang_hamiltonian.md)
- [Fidelity with a two-radial NBO wavefunction](nbo_wavefunction_fidelity.md)
- [Electric-field interaction](electric_fields.md)
- [Crank–Nicolson time propagation](time_propagation.md)

The high-level interfaces are designed around complete calculations:
`RigidRotorDiatomic` propagates only the molecular orientation, whereas
`VibrationalRotorDiatomic` propagates the internuclear coordinate and the
orientation together. `BornHuangDiatomic` propagates coupled nuclear amplitudes
on selected $\Sigma$, $\Pi$, and $\Delta$ electronic channels of H2+. These
models assume a linearly polarized electric field along the laboratory-fixed
$z$ axis and use an axisymmetric angular basis.

Runnable calculations are available in the [`examples`](../examples) directory.

