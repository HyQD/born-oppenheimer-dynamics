# Time-dependent vibrational rotor

`VibrationalRotorDiatomic` propagates the internuclear distance and molecular
orientation of a diatomic molecule on a single Born–Oppenheimer electronic
surface.

## Wavefunction and Hamiltonian

For an axisymmetric problem, the nuclear wavefunction is expanded in reduced
radial amplitudes:

$$\Psi(R,\Omega,t)=\frac{1}{R}\sum_{\ell\in\mathcal L}u_\ell(R,t)Y_{\ell0}(\Omega).$$

The field-free radial Hamiltonian in angular channel ℓ is

$$H_\ell=-\frac{1}{2M_\mathrm{red}}\frac{d^2}{dR^2}+\frac{\ell(\ell+1)}{2M_\mathrm{red}R^2}+V_\mathrm{BO}(R).$$

The isotope-dependent reduced mass is obtained from `DiatomicMolecule`. The
angular sector, exact angular operators, and
[electric-field interaction](electric_fields.md) follow the same conventions as
the [rigid rotor](rigid_rotor.md).

## Electronic curves

`DiatomicSurfaces` contains the clamped-nuclei quantities required by the
model:

- internuclear distance and electronic energy;
- parallel and perpendicular polarizabilities;
- an optional permanent dipole;
- optional parallel and perpendicular first hyperpolarizabilities.

All arrays use atomic units and must be sampled on one increasing internuclear
distance grid. The molecule is assumed to have been placed along the body-fixed
$z$ axis in the electronic-structure calculation. Curves are interpolated onto
the nuclear grid with cubic splines. Points above the largest tabulated distance
are rejected; points below the first tabulated distance are currently spline
extrapolated.

For homonuclear molecules, an omitted dipole curve is set to zero. A dipole curve
is required for heteronuclear molecules. Both hyperpolarizability curves must be
provided together or omitted together.

`DiatomicSurfaces.from_npz()` reads the established `R`, `E_R`, and `alpha`
archive layout, with optional `dipole`, `beta_parallel`, and `beta_perpendicular`
arrays. The package includes H2+ aug-cc-pV5Z reference curves from 0.1 to 12 bohr
at 0.1-bohr spacing:

```python
from born_oppenheimer_dynamics import h2plus_aug_cc_pv5z_surfaces

surfaces = h2plus_aug_cc_pv5z_surfaces()
```

New H2+ curves can be computed with the optional PySCF backend and converted
directly to this representation; see
[H2+ electronic properties](h2plus_electronic_properties.md).

## FEM-DVR radial grid

The radial coordinate uses the FEM-DVR implementation in `grid-lib`, with
Gauss–Legendre–Lobatto points in each finite element. The element boundaries can
be supplied in three ways:

- explicit `nodes` beginning at zero;
- `r_max` and `n_elements`;
- `r_max` and `element_size`.

When `element_size` is used, `r_max` must be an integer multiple of it. The
element boundaries are uniformly spaced and the final boundary is exactly
`r_max`. `n_points` may be one integer for all elements or one integer per
element, with at least three points per element.

The propagated radial samples exclude the two outer FEM-DVR endpoints, imposing
homogeneous Dirichlet boundary conditions. Consequently, `calculation.r` and
`result.radial_grid` contain the interior DVR nodes, not every element boundary.

```python
calculation = VibrationalRotorDiatomic(
    molecule,
    surfaces,
    r_max=12.0,
    element_size=2.0,
    n_points=11,
    l_max=12,
    fields=[pulse],
    time_step=0.25,
)
```

Internally the radial amplitudes are multiplied by the square root of the DVR
quadrature weights, so Euclidean inner products reproduce quadrature integrals.
Custom initial states and returned final states use physical, unweighted nodal
amplitudes.

## Initial state

`initial_state` may be:

- `"groundstate"`, equivalent to $(v,J)=(0,0)$;
- `RovibrationalState(vibrational=v, rotational=J)`;
- a tuple `(v, J)`;
- a complex array with shape `(len(calculation.ell), len(calculation.r))`.

Requested field-free eigenstates are obtained by diagonalizing the Hermitian
radial block for their $J$ channel. A custom state is normalized automatically.

## Complex absorbing potential

The `cap` argument accepts `None` or a callable with signature
`cap(radial_grid, r_max)`. The built-in cubic absorber is

$$W_\mathrm{CAP}(R)=\begin{cases}-i\eta\left(R-\alpha R_\max\right)^3,&R>\alpha R_\max,\\0,&R\leq\alpha R_\max.\end{cases}$$

It is configured with `CubicCAP(alpha, eta=1.0)`. A custom CAP must return one
finite value per interior radial node and may not have a positive imaginary
part. The CAP is excluded when constructing a field-free initial state and
included during real-time propagation. The state is not renormalized, so norm
loss represents absorbed probability. Crank–Nicolson remains applicable, but
the non-Hermitian Hamiltonian deliberately makes the propagation nonunitary.
The built-in profile is provided by `grid-lib` and re-exported here to preserve
the existing `born_oppenheimer_dynamics.CubicCAP` interface.

## Observables and radial probability

`VibrationalRotorResult` stores the norm and the expectation values
$\langle R\rangle$, $\langle\cos\theta\rangle$,
$\langle\cos^2\theta\rangle$, $\langle R\cos\theta\rangle$, and
$\langle R\cos^2\theta\rangle$. With a CAP these are unnormalized moments of
the surviving wavefunction.

The sampled radial probability density is

$$P(R,t)=R^2\int|\Psi(R,\Omega,t)|^2d\Omega=\sum_\ell|u_\ell(R,t)|^2.$$

It is stored as `result.radial_probability`, with one row per sampled time, and
satisfies the quadrature relation

$$\sum_i w_iP(R_i,t)=\lVert\Psi(t)\rVert^2.$$

The result also contains the radial grid and weights, final wavefunction,
retained ℓ values, electric field, and iterative-solver diagnostics. Use
`sample_interval` to reduce the number of stored time samples and
`result.save("result.npz")` to write a compressed archive.

See [`h2p_alignment.py`](../examples/vib_rotor/h2p_alignment.py) for
a complete calculation and alignment plot.

## Field-dressed wavefunction snapshots

The optional electronic dressing follows the first-order Schrieffer–Wolff
generator in Eq. (5.13) of *Effective rovibrational Hamiltonian for
laser-induced alignment of H2+: a derivation based on a Schrieffer–Wolff-dressed
product ansatz*. For an excitation energy $\Delta E_n(R)$ and body-fixed
transition dipole $\boldsymbol\mu_{n0}(R)$, the three stored Cartesian
coefficients are

$$\mathbf c_n(R,t)=\boldsymbol\mu_{n0}(R)\left[\frac{\mathcal E(t)e^{-i\omega t}}{2[\Delta E_n(R)-\omega]}+\frac{\mathcal E^*(t)e^{i\omega t}}{2[\Delta E_n(R)+\omega]}\right].$$

The physical field is the real scalar $E(t)=\operatorname{Re}[\mathcal E(t)e^{-i\omega t}]$.
The carrier frequency must agree with the frequency selected for the
polarizability surface. Gaussian, trigonometric-Gaussian, sine-square, and
adiabatic pulses from `electromagnetic-fields` supply the carrier and envelope
automatically. For a custom real field, supply a `complex_envelope(t)` callable
to `run()` using the same convention. In the static response limit, the
coefficients are $\boldsymbol\mu_{n0}(R) E(t)/\Delta E_n(R)$ and no envelope is
needed. Use a weak, slowly varying, off-resonant pulse and electronic data
covering every interior radial node.

Compute the H2+ surfaces with `compute_h2plus_gto(..., include_transitions=True)`
to retain the excitation energies and signed transition dipoles. Calling
`data.to_diatomic_surfaces(frequency=omega)` supplies the matching transitions
and polarizability to `VibrationalRotorDiatomic`. The sampled dressing depends
only on the transition data, pulse, and grid and can be evaluated independently
of the nuclear wavefunction. The dressing interpolates state-resolved gaps and
dipoles linearly, while the rotor interpolates the tabulated polarizability
with a cubic spline. Refine the electronic radial grid to converge both.

By default, the dressing rejects dipole-allowed resonances at or between
the active radial nodes. For a fixed-grid diagnostic, `run()` accepts
`nodewise_dressing=True` to check resonance only at the active nodes and
evaluate the undamped coefficients there. The result archive records this
choice. A grid containing a resonance generally lies outside the validity
of the off-resonant approximation.

```python
middle_time = calculation.initial_time + (calculation.n_steps // 2) * calculation.time_step
result = calculation.run(
    sample_dressing=True,
    snapshot_times=(calculation.initial_time, middle_time, calculation.final_time),
)
snapshot = result.snapshots[1]
channels = snapshot.born_huang_channels(theta=[0.0, 0.5, 1.0])
result.save("h2plus_vibrational_rotor_dressing.npz")
```

Snapshot times must coincide with propagation steps, including steps between
regular samples. `result.dressing_coefficients` has shape
`(n_samples, n_excited_states, n_R, 3)`, with state labels in
`result.dressing_state_labels`. Each snapshot pairs its dressing coefficients
with `snapshot.nuclear_state`, the unweighted reduced radial amplitudes
$u_\ell(R,t)$. The NPZ archive contains both factors and the snapshot times.
Snapshotting also works for bare nuclear calculations with `sample_dressing=False`.

`snapshot.born_huang_channels(theta)` evaluates Eq. (5.19) with
$\exp(-S^{(1)})$. It projects each $\mathbf c_n$ onto the laboratory-field
direction in the body frame. With the default body azimuth, that direction is
$(-\sin\theta,0,\cos\theta)$. The returned array has shape
`(1 + n_excited_states, n_R, n_theta)`, starting with the ground channel.
The electronic factor is normalized at each nuclear geometry and includes
first-order excited-state admixtures. The channel amplitudes include the
$1/R$ factor of the physical nuclear wavefunction. A real-space reconstruction
also requires the corresponding electronic eigenfunctions in the same phase
convention as the transition data.

See [`h2p_alignment.py`](../examples/vib_rotor/h2p_alignment.py) for a runnable
800 nm example with dressed wavefunction snapshots.

## Electronic density at snapshots

For H2+, `snapshot.electronic_density(points)` evaluates the one-electron
density in the laboratory frame, with the nuclear midpoint as the origin. It
sums the electronic channels coherently to form the dressed wavefunction at
each nuclear geometry, then integrates its squared magnitude over the nuclear
coordinates.

$$\rho_e(\mathbf r,t)=\int \left|\sum_n \chi_n(\mathbf R,t)\,\psi_n(\mathcal R_{\Omega}^{-1}\mathbf r;R)\right|^2R^2\,dR\,d\Omega.$$

Here $\mathcal R_{\Omega}$ rotates the body frame into the laboratory frame for
the molecular orientation $\Omega$. The density uses the FEM-DVR radial
weights, Gauss–Legendre quadrature in $\cos\theta$, and evenly spaced azimuthal
angles. Increase `n_theta` and `n_phi` to check angular quadrature convergence.
The density is axisymmetric about laboratory $z$ in this model. Points are in
bohr and the density is in bohr$^{-3}$. Integrating over the electron coordinate
gives the nuclear survival probability, including norm loss when a CAP is used.

Compute the GTO orbitals at the exact interior DVR nodes so that the orbital
values and tracked transition data use the same phase convention at each node.
Pass the same grid options to both the grid builder and rotor. Include the
outer endpoint in the electronic calculation to cover the potential domain.

```python
grid_options = dict(r_max=4.0, element_size=1.0, n_points=(5, 9, 9, 9))
grid = VibrationalRotorDiatomic.make_radial_grid(**grid_options)
data = compute_h2plus_gto(
    basis="cc-pVDZ",
    radial_grid=grid.r[1:],
    frequencies=0.057,
    include_orbitals=True,
)
surfaces = data.to_diatomic_surfaces()
```

At a requested snapshot, pass Cartesian points with shape `(..., 3)`. The
density has shape `points.shape[:-1]`. A bare nuclear snapshot with orbitals
uses the field-free electronic ground channel.

```python
rho = snapshot.electronic_density(
    [[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    n_theta=24,
    n_phi=32,
)
```

Save the orbital data once with `data.save(...)` and the nuclear and dressing
snapshots with `result.save(...)`. The snapshots share the orbital data in
memory.

### H2+ alignment with static or dynamic polarizability

Run [h2p_alignment.py](../examples/vib_rotor/h2p_alignment.py) with the
optional PySCF dependencies installed.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/vib_rotor/h2p_alignment.py
```

The example prompts for static or frequency-dependent polarizability and
MOV, GIF, both, or no density movie. It uses the same 800 nm pulse, protonic
grid, nuclear reduced mass and CAP as the Born–Huang alignment example.
The grid has three 4-bohr FEM-DVR elements with 15 Gauss–Legendre–Lobatto
points per element and a Manolopoulos CAP starting at 8 bohr. The electronic
data use aug-cc-pV5Z. The selected response frequency is used for both the rotor
Hamiltonian and the dressing. The dynamic calculation uses
`nodewise_dressing=True` to evaluate the undamped response on the fixed DVR
nodes because the 12-bohr domain spans the one-photon resonance near
$R=4.76\,a_0$ for this basis. At stretched bond lengths, the electronic
response for either polarizability can exceed the weak-field regime.

The script saves the electronic data, trajectory and alignment plot under
`examples_output/vib_rotor/h2p_alignment/`, with filenames suffixed
`static` or `dynamic`. When the movie is enabled, the shared `density_movie`
API also saves the density frames and selected movie formats.

QuickTime (MOV) output uses FFmpeg on `PATH` or the optional Python package
`imageio-ffmpeg`. GIF output uses Pillow. The densities are sampled after
propagation, and both movie panels are
sections through the laboratory $x$–$z$ plane with the nuclear midpoint as
origin. The proton number density includes both nuclei at $\pm\mathbf R/2$
and integrates to twice the nuclear norm over all space. The electronic
number density integrates to the nuclear norm. Frames are spaced uniformly in
simulation time, at about four frames per optical cycle, throughout the run.
The movie displays the actual simulation time for each frame and keeps the
axes and color scales fixed throughout playback. The proton density uses a
square-root color scale.

Use the shared renderer to create another movie from the saved density
frames without repeating the simulation.

```python
from pathlib import Path

from born_oppenheimer_dynamics.density_movie import render_density_movie

output_dir = Path("examples_output/vib_rotor/h2p_alignment")
render_density_movie(
    output_dir / "density_frames_dynamic.npz",
    output_dir / "density_dynamic.gif",
)
```

