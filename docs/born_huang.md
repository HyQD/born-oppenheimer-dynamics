# Two-channel Born–Huang dynamics for H2+

`BornHuangDiatomic` propagates nuclear amplitudes on the two lowest
clamped-nuclei H2+ channels of $\Sigma_g^+$ and $\Sigma_u^+$ symmetry,
$1s\sigma_g$ and $2p\sigma_u$. A linearly polarized length-gauge laser along
laboratory $z$ couples the channels through their body-fixed transition dipole.

## Wavefunction and interaction

The nuclear amplitude on each electronic channel is

$$\chi_n(R,\Omega,t)=\frac{1}{R}\sum_J u_{nJ}(R,t)Y_{J0}(\Omega),\qquad n\in\{g,u\}.$$

The initial state is the $v=0,J=0$ state on the $g$ curve. In its nuclear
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
reduced mass. This approximation omits field-free derivative couplings between
the electronic channels and the diagonal Born–Oppenheimer correction (DBOC).
The two $\Sigma$ channels capture the longitudinal response. Perpendicular
response requires additional $\Pi$ channels.

## Running the calculation

With the [optional PySCF dependencies](installation.md) installed, run from
the repository root.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang_h2plus.py
```

The example stores both models' results under `workspace/h2plus_born_huang/`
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
[runnable example](../examples/born_huang_h2plus.py) for the calculation setup.

## Comparison with the effective vibrational rotor

In the weak, slowly varying, off-resonant limit, the same $g\leftrightarrow u$
transition contributes the dynamic polarizability

$$\alpha_\parallel^{(g,u)}(R;\omega)=\frac{2\Delta(R)|d_{gu}(R)|^2}{\Delta(R)^2-\omega^2},\qquad \Delta(R)=U_u(R)-U_g(R).$$

`data.to_vibrational_rotor_surfaces(frequency=omega)` builds the effective
rotor input from this expression, with $\alpha_\perp=0$. It also retains the
same transition for optional
[first-order dressing](vibrational_rotor.md#field-dressed-wavefunction-snapshots).
The example compares the time-dependent alignment on the same radial grid
through the pulse and 600 fs of field-free propagation. It saves the alignment
plot, explicit channel amplitudes, and dressed rotor snapshots at matching
times. Pass `--field-free-fs 0` for a pulse-only comparison. Use a radial domain
and carrier frequency away from the electronic crossing when comparing with
the effective interaction. The reported excited-channel population tracks the
explicit electronic amplitude during and at the end of the pulse.

Use `--alignment-pulse` for the 800 nm trigonometric Gaussian pulse from the
H2+ vib-rotor examples, with $E_0=0.058$ a.u., $\sigma=745$ a.u., and $n=2$.
This runs both models to four times the pulse-end time on the 4-bohr radial
grid and stores the results in `workspace/h2plus_born_huang_alignment/`.
Pass `--basis aug-cc-pV5Z` to use the same electronic basis as the benchmark.

## Electron and proton density movie

The [density example](../examples/born_huang_h2plus_density_movie.py) uses the
800 nm alignment pulse with aug-cc-pV5Z, a 4-bohr radial box, and $J_\max=20$.
It saves evenly spaced wavefunction snapshots through the pulse and the
field-free interval, then reconstructs laboratory-frame electron and proton
density planes. The electron density combines the $g$ and $u$ amplitudes
coherently, including their interference. The proton density traces over the
orthogonal electronic states and counts both protons.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/born_huang_h2plus_density_movie.py
```

The example saves `born_huang_snapshots.npz`, `density_frames.npz`, and a MOV
under `workspace/h2plus_born_huang_density_movie/`. The movie uses fixed axes and
color scales and plays at 15 fps across the full time window. MOV and MP4 require
FFmpeg or `imageio-ffmpeg`. Use `--movie-format gif` for Pillow or `--frames-only`
to save the frame archive for later encoding.

`compute_h2plus_gto_sigma_channels(include_orbitals=True, ...)` retains the
phase-tracked electronic coefficients used for the transition dipole. Include
the propagated interior radial nodes in its electronic grid. The result saves
the selected coefficients and basis definition alongside the nuclear snapshots.
Reload it with `BornHuangResult.from_npz(path)`, or pass
`--snapshots path/to/born_huang_snapshots.npz` to the movie example to reuse a
saved calculation.

## Atabek-code benchmark

[`compare_born_huang_h2plus_atabek.py`](../examples/compare_born_huang_h2plus_atabek.py)
compares `BornHuangDiatomic` with the saved output of the legacy
`bo_model_atabek.py` calculation. Supply the aug-cc-pV5Z potential and dipole
archive (`R`, `E_R`, `d_R`) and the matching legacy result archive.

```sh
PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python examples/compare_born_huang_h2plus_atabek.py \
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
