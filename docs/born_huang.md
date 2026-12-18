# Born–Huang dynamics for H2+

`BornHuangDiatomic` propagates nuclear amplitudes on selected clamped-nuclei
electronic states of H2+. The model supports the $1s\sigma_g$ and $2p\sigma_u$
pair and [larger electronic spaces](#multichannel-sigma-pi-and-delta-expansion)
with $\Sigma$, $\Pi$, and $\Delta$ states.
A linearly polarized length-gauge laser along laboratory $z$ couples the
channels through their body-fixed transition dipoles.

## Two-channel wavefunction and interaction

The nuclear amplitude on each electronic channel is

$$\chi_n(R,\Omega,t)=\frac{1}{R}\sum_J u_{nJ}(R,t)Y_{J0}(\Omega),\qquad n\in\{g,u\}.$$

The default initial state is the $v=0,J=0$ state on the $g$ curve. In its nuclear
exchange symmetry sector, the $g$ channel uses even $J$ and the $u$ channel
uses odd $J$. The angular factor $\cos\theta$ couples $J$ to $J\pm1$ between
the channels. Here $\theta$ is the angle between the molecular axis and the
laboratory field.

Each channel has the usual FEM-DVR radial kinetic energy, centrifugal energy,
and its own Born–Oppenheimer curve $U_n(R)$, including nuclear repulsion. The
electronic coupling is

$$V_{gu}(R,\theta,t)=-d_{gu}(R)E(t)\cos\theta,\qquad V_{ug}=V_{gu}^*.$$

`compute_h2plus_gto_sigma_channels` uses one-electron PySCF Gaussian-basis
integrals with the protons on the body-fixed $z$ axis. It supplies the two
potential curves and the phase-tracked, signed transition dipole $d_{gu}(R)$.
The electronic Hamiltonian uses the clamped-nuclei convention with electron
mass equal to one in atomic units. The nuclear kinetic energy uses the proton
reduced mass. The default radial kinetic operator is independent of the
electronic states. [Optional radial kinetic couplings](#radial-kinetic-couplings)
use the electronic orbitals at each radial node.
The two $\Sigma$ channels form a longitudinal control. Increasing the number
of $\Sigma$ states refines the parallel response. A calculation of the
alignment torque also needs the perpendicular response from $\Pi$ channels.

## Running the calculation

With the [optional PySCF dependencies](installation.md) installed, run from
the repository root.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p.py
```

The example saves its results under `workspace/h2plus_born_huang_full_sos/`
by default. Its explicit-channel run samples channel populations, total norm,
alignment, electronic dipole along laboratory $z$, and radial probability. The
population columns correspond to $g$ and $u$ and sum to the sampled norm.
Alignment and radial probability include both channels and retain the surviving
probability when a complex absorbing potential is used.

`run(snapshot_times=...)` accepts times on the propagation grid, including steps
between regular observable samples. Each row of `result.final_state` and
`snapshot.nuclear_state` stores unweighted reduced radial amplitudes at one
$J$. Use `result.j` and `result.electronic_channel` to identify the rows. The
electronic channel index is `0` for $g$ and `1` for $u$.
`snapshot.born_huang_channels(theta)` evaluates the physical amplitudes
$\chi_n$ on the supplied angles, with shape `(2, n_R, n_theta)`. See the
[runnable example](../examples/born_huang/h2p.py) for the calculation setup.

## Alignment from the isotropic ground state

The [alignment example](../examples/born_huang/h2p_alignment.py) starts from
the lowest field-free $J=0$ state, where $\langle\cos^2\theta\rangle=1/3$.
It propagates the retained $\Sigma$ and $\Pi$ channels on a 12-bohr FEM-DVR
grid with three 4-bohr elements and 15 points per element. The Manolopoulos
CAP uses the nuclear reduced mass and starts at 8 bohr. It acts during
propagation, after preparation of the field-free ground state. The plot
shows the raw alignment during and after the standard 800 nm pulse.
Edit the settings directly in the script. Set `cap = None` to disable
absorption.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_alignment.py
```

If `examples_output/h2p_alignment/` is missing, the example warns before
prompting for a density movie, DBOC, and nonadiabatic corrections. The movie
defaults to yes and both corrections default to no. The example saves
`alignment.png` and `trajectory.npz` in that directory.

When you enable the movie, choose MOV, GIF, or both. MOV is the default
when FFmpeg is available. The example uses GIF if FFmpeg is missing. It
saves the selected formats as `density.mov` and/or `density.gif` from
the same `density_frames.npz` archive.
It takes a wavefunction snapshot every `steps_per_frame` integration steps
and at the final time. With the movie disabled, it saves snapshots at the
start, pulse center, pulse end, and final time. `sample_interval` controls
the field and alignment samples.

## Comparison with the effective vibrational rotor

The comparison examples use `compute_h2plus_gto` for the reference vibrational
rotor. It calculates both $\alpha_\parallel$ and $\alpha_\perp$ by summing
ground-state transitions across the full finite-basis electronic spectrum
after overlap filtering. The Born–Huang propagation uses its selected
electronic channels. Both models share the electronic basis, radial nodes,
laser pulse, time grid, and angular-momentum cutoff.

Use `--rotor-response static` for the tensor at $\omega=0$ or
`--rotor-response dynamic` for the tensor at the laser carrier frequency.
The default, `--rotor-response both`, computes both tensors in one electronic
calculation and propagates each rotor with the same real electric field.
The examples save the tensor and its detuning diagnostics in
`full_sos_electronic_data.npz` and the trajectories in
`effective_rotor_static.npz` and `effective_rotor_dynamic.npz`.
Keep the frequency off resonance across the radial domain when using
the undamped dynamic response.

The earlier two-channel comparison used only the $g\leftrightarrow u$
transition. In the weak, slowly varying, off-resonant limit, its contribution
to the parallel polarizability is

$$\alpha_\parallel^{(g,u)}(R;\omega)=\frac{2\Delta(R)|d_{gu}(R)|^2}{\Delta(R)^2-\omega^2},\qquad \Delta(R)=U_u(R)-U_g(R).$$

`H2PlusSigmaChannels.to_vibrational_rotor_surfaces(frequency=omega)` still
exposes this longitudinal-only response for diagnosing electronic-channel
truncation, with $\alpha_\perp=0$.

The two-channel example compares the time-dependent alignment through the
pulse and 600 fs of field-free propagation. It saves an alignment plot for
each requested reference, explicit channel amplitudes, and rotor snapshots
with [first-order dressing](vibrational_rotor.md#field-dressed-wavefunction-snapshots)
at matching times. Pass `--field-free-fs 0` for a pulse-only comparison. The
reported excited-channel population tracks the explicit electronic amplitude
during and at the end of the pulse.

Use `--alignment-pulse` for the 800 nm trigonometric Gaussian pulse from the
H2+ vib-rotor examples, with $E_0=0.058$ a.u., $\sigma=745$ a.u., and $n=2$.
This runs the trajectories to four times the pulse-end time on the 4-bohr
radial grid and stores them in `workspace/h2plus_born_huang_full_sos_alignment/`.
Pass `--basis aug-cc-pV5Z` to use the same electronic basis as the benchmark.

## Multichannel Sigma, Pi, and Delta expansion

`compute_h2plus_gto_channels` selects low-lying $\Sigma_g^+$, $\Sigma_u^+$,
$\Pi_g$, $\Pi_u$, $\Delta_g$, and $\Delta_u$ states from a PySCF GTO
calculation. It returns their potential curves and Cartesian dipole matrix
elements between every pair of retained states in the tracked orbital basis.
The lowest $\Sigma_g^+$ state defines the default initial $v=0,J=0$ nuclear state.
Set `include_orbitals=True` to retain electronic coefficients for wavefunction
reconstruction at the computed bond lengths.

Each count (`n_sigma_g`, `n_sigma_u`, `n_pi_g`, `n_pi_u`, `n_delta_g`,
and `n_delta_u`) accepts an integer or `"all"`. Use `"all"` to retain the
maximum count available in that symmetry at every computed bond length after
overlap filtering. The available counts depend on the basis and radial
interval. The $\Delta$ channels require basis functions with azimuthal
projection of magnitude two, such as $d_{x^2-y^2}$ and $d_{xy}$. Retain $\Pi$
channels to connect the $\Sigma$ ground state to the $\Delta$ sector through
the field.

For a molecular orientation $(\theta,\phi)$, the rotation from body to lab
coordinates is $R_z(\phi)R_y(\theta)$. The laboratory $z$ direction then
has body-frame components $(-\sin\theta,0,\cos\theta)$. The length-gauge
interaction is

$$V_{nm}(R,\theta,t)=-E(t)\left[d_{nm}^{z}(R)\cos\theta-d_{nm}^{x}(R)\sin\theta\right].$$

The $z$ component drives parallel transitions between states with
$\Lambda_n=\Lambda_m$. The $x$ component drives perpendicular transitions
with $|\Lambda_n-\Lambda_m|=1$, including $\Pi\leftrightarrow\Delta$.
Each electric-dipole transition flips electronic inversion parity and couples
$J$ to $J\pm1$ within the exchange-even basis. For example, the laser can reach
$\Delta_g$ through
$\Sigma_g\to\Pi_u\to\Delta_g$ and then reach $\Delta_u$ through a parallel
$\Delta_g\to\Delta_u$ transition.

In the $M=0$ reflection-even sector the solver keeps the real cosine member
of each $\Pi$ and $\Delta$ pair. Their electronic azimuthal factors are
$\cos\varphi_e$ and $\cos(2\varphi_e)$, where $\varphi_e$ is the
body-frame electronic azimuth. The degenerate sine members are odd under
reflection in the body $x$–$z$ plane and remain uncoupled from this sector.
The electronic dipole matrix uses normalized real orbitals, so the same
$-\sin\theta$ field projection applies to both perpendicular transitions.

From the $1s\sigma_g$ ground state, the parallel and perpendicular linear
responses come from $\Sigma_u$ and $\Pi_u$ states respectively. Their
second-order ground-state light shift produces an alignment interaction
proportional to $-\Delta\alpha\cos^2\theta$, with
$\Delta\alpha=\alpha_\parallel-\alpha_\perp$. The $\Delta$ states enter
through excited-state pathways and leave the direct ground-state SOS
polarizability unchanged.

The nuclear angular function for channel $n$ is
$f_J^{\Lambda_n}(\theta)=Y_{J,\Lambda_n}(\theta,0)$ with
$\Lambda_n=0,1,2$ for $\Sigma$, $\Pi$, and $\Delta$, respectively. Each allowed
$(n,J)$ has its own reduced radial amplitude. The basis starts at
$J\ge \Lambda_n$ and retains the exchange-even combinations with even $J$ for
gerade and odd $J$ for ungerade electronic states. Consequently,
$\Delta_g$ starts at $J=2$ and $\Delta_u$ starts at $J=3$. The angular matrices
use Gaunt coefficients from `grid-lib`.
The diagonal centrifugal term is

$$T_{\rm rot}(R)=\frac{J(J+1)-\Lambda_n^2}{2\mu R^2}.$$

This centrifugal term is present in every mode. The
[kinetic options](#kinetic-options) add transverse electronic angular
momentum and Coriolis terms.

Run the [multichannel example](../examples/born_huang/h2p_multi_channel.py)
to use the standard 800 nm alignment pulse and a 4-bohr aug-cc-pV5Z setup. The
snapshot and propagation archives preserve the channel order in `state_labels`
and `lambda_values`. Use `electronic_channel` and `j` to identify the electronic
and rotational label of each saved nuclear row.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_multi_channel.py \
  --n-sigma-g 2 --n-sigma-u 2 --n-pi-g 1 --n-pi-u 1
```

Each of the six channel-count options also accepts `all`. The following runs
with the largest common counts across the electronic radial grid.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_multi_channel.py \
  --n-sigma-g all --n-sigma-u all --n-pi-g all --n-pi-u all \
  --n-delta-g all --n-delta-u all \
  --output-dir workspace/h2plus_born_huang_all_channels
```

The example reports the peak summed $\Delta$ population when those channels
are included. Use a distinct `--output-dir` when comparing different channel
counts so each calculation keeps its archives.

Evaluate the physical nuclear amplitudes of the final snapshot on a polar-angle
grid with the following code.

```python
import numpy as np

from born_oppenheimer_dynamics import BornHuangResult

result = BornHuangResult.from_npz(
    "workspace/h2plus_born_huang_multi_channel_full_sos/explicit_channels.npz"
)
theta = np.linspace(0.0, np.pi, 181)
channels = result.snapshots[-1].born_huang_channels(theta)
```

`channels` has shape `(n_states, n_R, n_theta)`, with its first axis in
`result.state_labels` order. The density movie below integrates the original
two-channel wavefunction. Extension to multichannel density integration
requires the full electronic channel sum and the $\Lambda_n$-dependent nuclear
amplitudes.

The example saves the explicit trajectory, the full-SOS rotor references
selected by `--rotor-response`, and a plot of raw alignment, excited-channel
populations, and norm drift under
`workspace/h2plus_born_huang_multi_channel_full_sos/`. Use
`--no-compare-rotor` for explicit-only propagation.
For channel-truncation diagnostics,
`H2PlusElectronicChannels.to_vibrational_rotor_surfaces(frequency=omega)`
computes the response of the selected electronic channels. Its perpendicular
component uses the $x$ transition strength for each retained $\Pi_u$ pair.
At strong fields the explicit model can populate excited states and couple
them to one another. The effective rotor describes the second-order
ground-state response.

### Alignment-pulse benchmark

The $\Sigma$/$\Pi$ benchmark uses aug-cc-pV5Z, a 4-bohr FEM-DVR grid,
$J_\max=20$, and a time step of approximately 0.25 a.u. The pulse has
$E_0=0.058$ a.u. and $\omega=0.057$ a.u., and the trajectory extends through three additional
pulse durations of field-free evolution. With the original two $\Sigma$
channels, the maximum difference from the earlier implementation was
$2.4\times10^{-14}$ in raw $\langle\cos^2\theta\rangle$.

At $R=2$ bohr and the carrier frequency, the full finite-basis sum over
states gives $\alpha_\parallel=5.16654$ and $\alpha_\perp=1.76577$ a.u. The
four-$\Sigma$ control sets $\alpha_\perp=0$ and overestimates the anisotropy
by 52% at this geometry. The six-channel model gives $\alpha_\parallel=5.15951$
and $\alpha_\perp=1.52574$ a.u. Retaining
four states of each symmetry increases the perpendicular value to $1.75283$
a.u. A weak-field propagation with one radial node at this bond length
reproduced the orientation-averaged response from the same transitions and
rotational gaps to within $3\times10^{-5}$ relative.

| Born–Huang expansion | Maximum alignment change from previous row | Peak total $\Pi$ population |
| --- | ---: | ---: |
| $2\ \Sigma$ | — | — |
| $4\ \Sigma$ | 0.00483 | — |
| $4\ \Sigma + 2\ \Pi$ | 0.24400 | 0.250% |
| $8\ \Sigma + 8\ \Pi$ | 0.03248 | 0.270% |

The alignment changes are maximum absolute differences in the raw expectation
over the sampled trajectory. Adding just the lowest $\Pi_u$ channel to the
original two $\Sigma$ channels changes the alignment by 0.24192. That
three-channel trajectory differs from the six-channel trajectory by 0.00426.
The 16-channel model and the rotor using the full finite-basis dynamic
polarizability differ by at most 0.01620. The expansion
size affects alignment even though the total $\Pi$ population at pulse end is
below $2\times10^{-8}$ in both runs with $\Pi$ states.

## Kinetic options

`BornHuangDiatomic` has two independent kinetic switches. Both default to
`False`, which uses the scalar radial kinetic energy and the centrifugal term.

- `dboc=True` adds the diagonal Born–Oppenheimer correction from the
  electronic-channel-diagonal radial and rotational terms.
- `non_adiabatic=True` adds the symmetry-allowed off-diagonal electronic
  terms from radial derivatives, transverse electronic angular momentum,
  and Coriolis coupling.

Set both flags to `True` for the full kinetic operator projected onto the
retained electronic channels. Either flag requires electronic data computed
with `include_orbitals=True` at every interior FEM-DVR node. Include the
outer endpoint in the electronic grid to meet the surface coverage check.

The default initial state is the lowest field-free $J=0$ eigenstate of the selected
model. The off-diagonal terms can mix several $\Sigma_g$ channels in this
state. Crank–Nicolson uses a sparse LU factorization for the coupled
calculation. An optional complex absorber enters the propagator after
initial-state preparation. New results and their archives record the
`dboc` and `non_adiabatic` flags.

Pass `--dboc`, `--non-adiabatic`, or both in the
[multichannel example](../examples/born_huang/h2p_multi_channel.py).
The example retains the required electronic orbitals automatically.
See the [Hamiltonian derivation](born_huang_hamiltonian.md) for the full
operator.

## Radial kinetic couplings

For fixed $J$, the kinetic matrix between channel $n$ at node $i$ and channel
$m$ at node $j$ is

$$T_{ni,mj}^{(J)}=T_{ij}^{\rm DVR}\left\langle\phi_n(R_i)\mid\phi_m(R_j)\right\rangle_e.$$

$T_{ij}^{\rm DVR}$ is the quadrature-weighted nuclear radial kinetic matrix.
The electronic overlaps use the stored orbital coefficients and the PySCF
cross-geometry AO overlap, so the discretization does not require numerical
orbital derivatives. The electronic symmetry allows radial couplings within
a common $\Lambda$ and inversion parity.

The radial contribution selected by `dboc=True` replaces the scalar
channel-diagonal blocks with the same-channel overlaps. As the radial grid
is refined, this recovers the real-orbital radial DBOC
$\langle\partial_R\phi_n\mid\partial_R\phi_n\rangle_e/(2\mu)$.
`non_adiabatic=True` adds the projected blocks with $n\ne m$.

## Rotational kinetic couplings

At a fixed $R$ and $J$, the rotational operator adds the electronic matrix
$\langle a|L_\perp^2|b\rangle_e/(2\mu R^2)$ between same-parity channels with
equal $\Lambda$, where $L_\perp^2=L_x^2+L_y^2$ in the molecular frame.
The diagonal entries contribute to the DBOC. The off-diagonal entries
contribute to the nonadiabatic couplings, along with the Coriolis term
between same-parity channels with adjacent $\Lambda$.
For the real cosine orbitals and $K_y=-iL_y$, the latter is

$$T_{ab}^{\mathrm{Cor}}(R;J)=-\frac{2(\Lambda_a-\Lambda_b)\sqrt{J(J+1)-m(m+1)}}{2\mu R^2}\langle a|K_y|b\rangle_e,\qquad m=\min(\Lambda_a,\Lambda_b).$$

$K_y$ has a real antisymmetric matrix in this basis. The factor
$\Lambda_a-\Lambda_b$ is antisymmetric as well, so the Coriolis matrix is
real symmetric. Analytic Gaussian integrals give the overlaps of the
angular derivatives, including parts of the orbital derivatives outside
the retained space. The $J=0$ ground-state calculation retains the
$L_\perp^2$ term in the $\Sigma_g$ block. Coriolis coupling requires adjacent
projections allowed by $J$.
[Rotational kinetic operator in a diatomic basis](https://www.sciencedirect.com/science/article/pii/S0010465516000023)

In a rotation-only benchmark on the 41-node, 12-bohr radial grid, an
aug-cc-pV5Z calculation with $16\Sigma+16\Pi+18\Delta$ channels used the
baseline radial operator and all projected rotational terms. It gave a
$J=0$ energy shift of $3.965\times10^{-5}\,E_h$.
The lowest $J=2$ and $J=4$ levels shift relative to the $J=0$ ground state
by $3.061\times10^{-8}\,E_h$ and $1.045\times10^{-7}\,E_h$, respectively.
Field-free Crank–Nicolson propagation of a two-eigenstate superposition
in each fixed-$J$ block agrees with the corresponding discrete eigenphases
to within $5.4\times10^{-14}$ per amplitude.

### Comparing kinetic options at J=0

Compare the initial energies and bond-length distributions under all four
flag combinations on the same grid. This example uses the nuclear mesh and
mass from the [field-free NBO benchmark](nbo_wavefunction_fidelity.md).

```python
from born_oppenheimer_dynamics import BornHuangDiatomic, compute_h2plus_gto_channels

grid_options = dict(nodes=(0, 4, 8, 12), n_points=15)
grid = BornHuangDiatomic.make_radial_grid(**grid_options)
data = compute_h2plus_gto_channels(
    basis="aug-cc-pV5Z",
    radial_grid=grid.r[1:],
    n_sigma_g=4,
    n_sigma_u=0,
    include_orbitals=True,
)
for dboc, non_adiabatic in ((False, False), (True, False), (False, True), (True, True)):
    calculation = BornHuangDiatomic(
        data,
        **grid_options,
        j_max=0,
        reduced_mass_override=918.076336713,
        final_time=1.0,
        time_step=0.25,
        dboc=dboc,
        non_adiabatic=non_adiabatic,
    )
    print(dboc, non_adiabatic, calculation.initial_energy)
```

Use `calculation.run().radial_probability[0]` for the initial bond-length
distribution. The GTO orbitals use the clamped-nuclei electronic mass.
The NBO benchmark uses the electronic Jacobi reduced mass, and its
radial-only comparisons also use different kinetic operators.

## Lowest field-free levels at fixed J

`born_huang.stationary_states.compute_stationary_states` computes the lowest
`n_states` field-free eigenpairs at each value in `j_values`. It takes the
same radial grid, reduced-mass, and kinetic options as `BornHuangDiatomic`.
The [stationary-state example](../examples/born_huang/h2p_stationary_states.py)
uses the same aug-cc-pV5Z electronic data to compare the uncorrected
Hamiltonian, DBOC alone, and DBOC with nonadiabatic couplings.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_stationary_states.py
```

Set `j_values` and `n_states` at the top of the script. The example prints
energies in Hartree and uses $\nu$ for the zero-based energy rank within
each $J$. Each column orders the states independently, so a change in
corrections can change the ordering of states.
`BornHuangStateLabel(j=2, level=1)` selects the second-lowest
state in the $J=2$ block. This zero-based energy rank can be identified with
the vibrational level $v$ for an isolated single-channel ladder. Levels from
several electronic channels can interleave or mix. The exchange-even basis
retains gerade channels for even $J$, ungerade channels for odd $J$, and
only channels whose projection satisfies $J\geq\Lambda$.

The FEM-DVR calculation imposes zero reduced amplitude at the two radial
boundaries. Localized bound levels converge as the radial grid is refined
and the box extends beyond their tails. An open dissociation channel gives
a discrete set of continuum levels in the finite box whose energies and
spacing vary with the outer boundary. Check convergence with radial grid
resolution and box size, as well as with the retained electronic channels
and GTO basis. Extend the electronic data to cover any larger box.

### Reduced amplitudes and normalization

For a selected state, `state.nuclear_state` holds the unweighted reduced
amplitudes $u_{cJ}(R_k)$. Its rows follow `state.electronic_channel` and
`state.channel_labels`, and its columns follow `state.basis.radial_grid`.
With the FEM-DVR weights $w_k$ in `state.basis.radial_weights`, the norm is

$$\sum_{c,k} w_k\,\lvert u_{cJ}(R_k)\rvert^2=1.$$

The internal quadrature-weighted DVR coefficients are
$\sqrt{w_k}\,u_{cJ}(R_k)$. Stationary states and propagation snapshots use
the same unweighted reduced convention. The physical nuclear wavefunction
includes a factor of $1/R$ in addition to the angular expansion.

### Preparing propagation from a selected level

Use a `BornHuangStateLabel` to solve for an eigenstate of the propagation
Hamiltonian, or pass a state computed on the same radial grid and in the
same electronic basis to reuse its amplitudes. Use `channels` and
`grid_specs` from the stationary-state example.

```python
from born_oppenheimer_dynamics import BornHuangDiatomic
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)

label = BornHuangStateLabel(j=2, level=1)
kinetic = dict(dboc=True, non_adiabatic=True)
states = compute_stationary_states(
    channels, j_values=(0, 2, 4), n_states=5, **grid_specs, **kinetic,
)
calculation = BornHuangDiatomic(
    channels, **grid_specs, **kinetic, j_max=6,
    initial_state=states[label], time_step=0.125, final_time=1.0,
)
```

Pass `initial_state=label` to select the same state by solving its $J$ block
directly. Omit `initial_state`, or pass `"groundstate"` or `None`, for the
lowest $J=0$ eigenstate. In a precomputed-state run, `j_max` can exceed the
state's $J$. The radial nodes, quadrature weights, and electronic channel
identities must match. If either calculation stores orbitals, both must
supply matching coefficients and phases at the active radial nodes. With
tabulated channel data alone, dynamics checks the electronic energies and
signed dipoles on the grid.

A custom real or complex array can also supply the unweighted reduced
amplitudes. It has shape `(n_angular_rows, n_radial_nodes)`, with rows in
the calculation's `(j, electronic_channel)` order and columns on the active
radial grid. Dynamics multiplies supplied amplitudes by the square roots
of the quadrature weights and normalizes the state. Both arrays and
precomputed states skip the eigensolve. In both cases, `initial_energy` is
the field-free energy expectation of the normalized state for the selected
dynamics settings.

The [excited-state example](../examples/born_huang/h2p_excited_state.py)
starts short field-free trajectories from the label and its precomputed
counterpart on the same grid.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_excited_state.py
```

### Franck–Condon factors and dipole strengths

Both functions accept a stationary state or a nonempty iterable of stationary
states for `initial` and `final`. They return a matrix of shape
`(n_final, n_initial)` in the order supplied. The states must share the active
radial nodes and FEM-DVR weights.

`franck_condon_factors` requires each state to occupy a single electronic
channel. It returns the dimensionless squared overlap of the reduced radial
amplitudes, including for levels on different electronic channels.

$$F_{fi}=\left|\sum_k w_k\,u_f^*(R_k)u_i(R_k)\right|^2.$$

The [Franck–Condon example](../examples/born_huang/h2p_franck_condon.py)
compares the uncorrected and DBOC results from the $1s\sigma_g$, $J=0$
ground state to the $2p\sigma_u$, $J=1$ ladder. It uses the same radial
grid and electronic data throughout. DBOC adds the diagonal kinetic
corrections and preserves each radial level's single electronic channel.
The example prints the largest uncorrected factors alongside the DBOC
values and sums each column over the complete finite-box ladder.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/h2p_franck_condon.py
```

`transition_strengths` also supports states that mix several electronic
channels. It sums the radial, rotational, and electronic contributions to
the lab-$z$ dipole amplitude coherently and returns its squared magnitude in
$(e a_0)^2$.

$$S_{fi}^{(z)}=\left|\sum_k w_k\,u_f(R_k)^\dagger\,d_z^{\mathrm{lab}}(R_k)\,u_i(R_k)\right|^2.$$

Here $u_i$ and $u_f$ are vectors over the common angular and electronic rows.
The dipole calculation requires matching ordered electronic channel identities,
signed dipoles, and electronic phases in the two sets. It uses the same
lab-$z$ dipole operator and selection rules as propagation.

The `channels` and matching `grid_specs` from the stationary-state example
can also be used for transitions from the $J=0$ ground state to the three
lowest $J=1$ levels. Independent electronic channels allow both functions to
use the same set of levels.

```python
from born_oppenheimer_dynamics.born_huang.stationary_states import (
    BornHuangStateLabel,
    compute_stationary_states,
)
from born_oppenheimer_dynamics.born_huang.transitions import (
    franck_condon_factors,
    transition_strengths,
)

states = compute_stationary_states(channels, j_values=(0, 1), n_states=3, **grid_specs)
initial = states[BornHuangStateLabel(j=0, level=0)]
final = [states[BornHuangStateLabel(j=1, level=level)] for level in range(3)]

factors = franck_condon_factors(initial, final)
strengths = transition_strengths(initial, final)
```

## Electron and proton density movie

The [alignment example](../examples/born_huang/h2p_alignment.py) can
generate a density movie from the alignment trajectory.

Use `density_movie` with a Born–Huang or vibrational-rotor result for H₂⁺
that contains wavefunction snapshots and electronic orbitals. Supply the
propagation FEM-DVR grid and the pulse end time in atomic units.

```python
from born_oppenheimer_dynamics.density_movie import density_movie

density_movie(
    result,
    output_dir / "density.mov",
    grid=calculation.grid,
    pulse_end=pulse.t_end,
    frames_path=output_dir / "density_frames.npz",
)
```

The renderer supports GIF, MOV, and MP4. MOV and MP4 require FFmpeg or
`imageio-ffmpeg`. `render_density_movie` can render a saved frame archive
without reconstructing the densities again. The Born–Huang reconstruction
uses all retained channels, including $\Sigma$, $\Pi$, and $\Delta$. The
electron density includes their interference, and the proton density sums
the contributions of the orthogonal electronic channels. With a CAP, the
full-space integral of the electron density is the surviving wavefunction
norm, and the integral of the proton density is twice that norm.

Set `include_orbitals=True` when computing the electronic channels to
retain the phase-tracked coefficients at the interior radial nodes.
`BornHuangResult.save()` stores the orbitals and basis definition alongside
the wavefunction snapshots. Reload the trajectory with
`BornHuangResult.from_npz(path)` and pass it to `density_movie` with the
matching FEM-DVR grid and pulse end time.

## Atabek-code benchmark

[`compare_h2p_atabek.py`](../examples/born_huang/compare_h2p_atabek.py)
compares `BornHuangDiatomic` with the saved output of the legacy
`bo_model_atabek.py` calculation. Supply the aug-cc-pV5Z potential and dipole
archive (`R`, `E_R`, `d_R`) and the matching legacy result archive.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang/compare_h2p_atabek.py \
  /path/to/legacy_surfaces.npz /path/to/legacy_atabek_results.npz \
  --output born_huang_atabek_control.npz
```

The benchmark uses a single 73-point Gauss–Legendre–Lobatto element on
$0\le R\le12$ bohr with 71 interior points, $J_\max=20$, $\Delta t=0.25$ a.u.,
and the 800 nm pulse from the alignment example. It checks the archived radial
grid, quadrature weights, time grid, and electric field and applies the legacy
cubic extrapolation below the first tabulated radius. A reduced-mass override
matches the legacy bare-proton convention $\mu=m_p/2$ from SciPy's CODATA table.

In the matched run with SciPy 1.18.0, the maximum difference in raw alignment
was $7.66\times10^{-12}$ and the RMS difference was $3.25\times10^{-12}$ over
54,520 samples. The script compares the unnormalized expectations directly
and prints both norm drifts. The optional output stores the new propagation.
