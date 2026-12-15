# Born–Huang stationary states and dynamics implementation plan

Phases 1–5 are complete on `born_huang_stationary_states`.

## Goal and scope

Add a stationary solver for the lowest $n$ field-free H₂⁺ eigenstates at
each requested total angular momentum $J$. Share the field-free Hamiltonian
between this solver and `BornHuangDiatomic`. Dynamics can then start from a
level label, a precomputed stationary state, or a custom wavepacket. A
precomputed spectrum can also supply the amplitudes for Franck–Condon and
dipole strength calculations.

The plan uses the current spin-free, $M=0$, exchange-even, reflection-even
H₂⁺ model. The radial basis is FEM-DVR, and the electronic channels and
orbitals come from the existing electronic-structure API. Both kinetic
flags remain independent and default to `False`. `dboc=True` adds the
electronic-channel-diagonal radial and angular terms. `non_adiabatic=True` adds
interchannel radial and angular terms, including Coriolis coupling.
[Hamiltonian derivation](../docs/born_huang_hamiltonian.md)

## Usage

Use `born_huang.stationary_states` for the stationary solver. A
`BornHuangStateLabel(j=2, level=1)` selects the second-lowest eigenstate of
the $J=2$ block. Level numbering starts at zero and follows energy order
within each block. This convention applies to states that mix several
electronic channels.

~~~python
from born_oppenheimer_dynamics import BornHuangDiatomic
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)

grid_options = dict(nodes=(0, 4, 8, 12), n_points=15)
kinetic_options = dict(dboc=True, non_adiabatic=True)
label = BornHuangStateLabel(j=2, level=1)

states = compute_stationary_states(
    channels,
    j_values=(0, 2, 4),
    n_states=5,
    **grid_options,
    **kinetic_options,
)

calculation = BornHuangDiatomic(
    channels,
    **grid_options,
    **kinetic_options,
    j_max=20,
    fields=pulse,
    time_step=0.125,
    final_time=4 * pulse.t_end,
    initial_state=states[label],
)
~~~

Passing `initial_state=label` instead selects that eigenpair from the
field-free Hamiltonian assembled for dynamics. Passing `states[label]`
reuses the eigenstate from the stationary calculation. Either kinetic
correction requires electronic orbitals on the active radial nodes, so
compute `channels` with `include_orbitals=True` for this example.

## Phase 1. Share field-free Hamiltonian assembly

- Extract grid preparation, electronic-channel row selection, and field-free
  kinetic and potential assembly from `BornHuangDiatomic._prepare_field_free`
  into a private module shared by stationary states and dynamics.
- Separate angular row labels from the dipole and alignment operators.
  The stationary solver needs the row layout and kinetic terms at each $J$.
  Dynamics also needs the laser coupling and alignment operator.
- Reuse radial overlap and electronic angular momentum projections across
  the requested $J$ blocks. Preserve the independent radial matrices for
  the channel-diagonal case and the sparse coupled matrix for dynamics
  with nonadiabatic terms.
- Prepare the initial state from the Hermitian field-free operator. Add
  the CAP to the propagation operator afterward, then set up
  Crank–Nicolson.

**Acceptance.** The shared assembly reproduces the current field-free
matrices for all four flag combinations. The default initial energy and
trajectory agree with the existing implementation, allowing a global
phase in the wavefunction comparison.
[Shared field-free assembly](../born_oppenheimer_dynamics/born_huang/_field_free.py)

## Phase 2. Solve for stationary states

- Implement `compute_stationary_states(channels, *, j_values, n_states, ...)`.
  Accept the existing radial-grid options, including a different point
  count in each element, and the same reduced-mass convention as dynamics.
  Solve each requested $J$ block for its lowest `n_states` eigenpairs.
- Validate the requested $J$ values and level count against the available
  rows. The allowed rows satisfy $J\geq\Lambda$ and have electronic parity
  $(-1)^J$. In particular, the ground electronic $\Sigma_g$ ladder uses even
  $J$ in the current exchange-even sector.
- Use the Hermitian subset eigensolver for coupled blocks. For independent
  channels, obtain the lowest candidate states from each radial block and
  merge them by energy at fixed $J$. This uses the block structure and
  keeps the electronic label available for each uncoupled eigenstate.
- Return energies in Hartree and reduced radial amplitudes on the active
  FEM-DVR nodes. Use the unweighted amplitude convention of
  `BornHuangSnapshot`. Store the radial grid and weights, per-state channel
  labels, mass, correction flags, and phase-consistent electronic basis
  information. Share the electronic and grid metadata among states in the
  same spectrum.

**Acceptance.** Check eigenpair residuals and radial-weighted orthonormality
against direct diagonalization for several $J$ values and all flag
combinations. Verify that a request for $J=2$ and $J=4$ solves those two
blocks, including when the channel data also support $J=0$. The stationary
workflow accepts its inputs independently of propagation time settings.
[Stationary solver](../born_oppenheimer_dynamics/born_huang/stationary_states.py)

## Phase 3. Select the dynamics initial state

Place propagation in `born_huang.dynamics` and preserve the current
`BornHuangDiatomic` import paths. Add `initial_state` with the following
behavior.

| Input | Preparation |
| --- | --- |
| Default, `None`, or `"groundstate"` | Solve for `BornHuangStateLabel(j=0, level=0)`. |
| `BornHuangStateLabel(j, level)` | Solve for that eigenpair in the selected $J$ block. |
| Stationary state object | Validate its grid and electronic basis, embed its amplitudes in the propagation rows, and normalize. |
| Custom array | Read unweighted reduced amplitudes with shape `(n_angular_rows, n_radial_nodes)`, apply the DVR weights once, and normalize. |

For a stationary state object, map its $(J,\text{channel})$ rows into the
dynamics basis. This supports a higher propagation `j_max` on the same
radial grid and electronic basis. Check the active nodes, weights, channel
identities, and orbital phases when matching the two representations. A
change of electronic phase can change the relative sign of the supplied
amplitudes even when labels match. If either calculation stores orbitals,
both must supply matching signed coefficients on the active radial nodes.
Without orbitals, the comparison uses the tabulated electronic energies
and signed dipoles on that grid.

For a supplied state or array, set `initial_energy` to the field-free
expectation of the actual initial wavefunction. This also covers a
wavepacket prepared with different kinetic flags in the same basis.
Both explicit-state paths skip the ground-state eigensolve. Dynamics
still assembles its Hamiltonian and prepares the propagator.

**Acceptance.** Check that a labeled excited state and its precomputed
counterpart give the same initial snapshot up to a global phase. Under
field-free propagation with the CAP off, that eigenstate retains its
norm and observables. Test a complex superposition with nonuniform DVR
weights to catch double weighting, and validate that explicit initialization
skips all eigensolves. Test wrong shapes, zero or nonfinite arrays, and
incompatible radial or electronic data. Preserve the existing trajectory
archive reader.
[Dynamics interface](../born_oppenheimer_dynamics/born_huang/dynamics.py)

## Phase 4. Update examples and documentation

- Replace the fixed-$J$ level example's direct access to propagation
  matrices with the stationary API. Demonstrate a list of $J$ values and
  energy-ordered levels.
- Show propagation from an excited level by label and from a precomputed
  state on the same grid. Keep the ground-state default as demonstrated in
  the current dynamics examples.
- Document amplitude normalization, level labels, and the meaning of
  finite-box eigenvalues. Run the examples and the test suite in
  `scipy-1.18.0`.

[Stationary-state example](../examples/born_huang/h2p_stationary_states.py),
[excited-state propagation example](../examples/born_huang/h2p_excited_state.py),
and [model documentation](../docs/born_huang.md#lowest-field-free-levels-at-fixed-j).

## Phase 5. Add Franck–Condon factors and transition strengths

Add `franck_condon_factors(initial, final)` as postprocessing for two sets
of single-channel radial levels on a common grid. Each level has a
specified electronic channel. With unweighted reduced radial amplitudes,
the matrix entry for final level $f$ and initial level $i$ is

$$F_{fi}=\left|\sum_k w_k u_f^*(R_k)u_i(R_k)\right|^2.$$

For coupled Born–Huang states, expose `transition_strengths(initial, final)`
using the lab-$z$ dipole operator shared with dynamics. Embed the states in
a common angular and electronic basis and sum all amplitudes coherently.
The resulting polarization-resolved dipole strength is

$$S_{fi}^{(z)}=\left|\sum_k w_k\,u_f(R_k)^\dagger\,d_z^{\mathrm{lab}}(R_k)\,u_i(R_k)\right|^2.$$

Here $u_i(R_k)$ and $u_f(R_k)$ are vectors over the angular and electronic
rows. With quadrature-weighted DVR amplitudes, both contractions absorb
the explicit weights.

**Acceptance.** On the same grid, a complete final radial basis gives a
unit sum of Franck–Condon factors for each normalized initial level.
Check the constant-dipole limit for
$\Sigma_g,J=0\to\Sigma_u,J=1$, where the lab-$z$ strength is
$|d_z|^2 F_{fi}/3$. Check a radially varying dipole against direct
quadrature and verify zero strength for same-parity or forbidden
$\Delta J$ pairs in the retained basis.
[Transition postprocessing](../born_oppenheimer_dynamics/born_huang/transitions.py)
