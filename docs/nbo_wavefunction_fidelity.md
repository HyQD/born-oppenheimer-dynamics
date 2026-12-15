# Fidelity with a two-radial non-Born–Oppenheimer wavefunction

This guide compares an internal electron–nuclear wavefunction reconstructed
from a [vibrational rotor](vibrational_rotor.md) or [Born–Huang calculation](born_huang.md)
with a two-radial spherical wavefunction from grid-tdse. The comparison uses the
complex amplitudes at the same physical time. Its inputs are the NBO state
coefficients, radial grids and weights, ordered angular channels, and gauge,
together with the model's nuclear snapshot and phase-consistent electronic
orbitals. For a dressed vib-rotor, also retain the electronic dressing at the
snapshot time. [Two-radial state archives](https://github.com/HyQD/grid-tdse/blob/main/docs/two_radial_state_archives.md)

## Put both states in the same internal coordinates

### Nuclear center of mass and bond midpoint

Let $\mathbf x_a$ and $\mathbf x_b$ be the positions of the reference and
partner nuclei, and let $\mathbf x_e$ be the electron position. Grid-tdse
represents the internal state in two Jacobi vectors. The first radial coordinate
is $r=|\mathbf r|$, the distance from the nuclear center of mass to the electron.
The second is $R=|\mathbf R|$, the full internuclear distance. Both radii are
physical distances in bohr.

$$\mathbf R=\mathbf x_b-\mathbf x_a,\qquad \mathbf C_{\rm N}=\frac{M_a\mathbf x_a+M_b\mathbf x_b}{M_a+M_b},\qquad \mathbf r=\mathbf x_e-\mathbf C_{\rm N}.$$

The nuclei lie at $-M_b\mathbf R/(M_a+M_b)$ and
$+M_a\mathbf R/(M_a+M_b)$ relative to $\mathbf C_{\rm N}$. The internal
overlap leaves out the translation of the whole ion. Keep $a$ at the negative
end and $b$ at the positive end of the body-fixed bond, consistent with the
stored orbital phases. [Grid-tdse Jacobi coordinates](https://github.com/HyQD/grid-tdse/blob/main/docs/non_bo_diatomic_ground_state.md#coordinates-and-hamiltonian) · [Separation of translation](https://doi.org/10.1063/5.0192465)

The GTO orbitals in this package are defined relative to the bond midpoint
$\mathbf C_{\rm mid}=(\mathbf x_a+\mathbf x_b)/2$. The electron coordinate for
that origin is

$$\mathbf r_{\rm mid}=\mathbf x_e-\mathbf C_{\rm mid}=\mathbf r+\delta\mathbf R,\qquad \delta=\frac{M_b-M_a}{2(M_a+M_b)}.$$

For **H₂⁺**, the nuclear center of mass is the midpoint, so $\delta=0$ and
$\mathbf r_{\rm mid}=\mathbf r$. For unequal masses use the shift of the
**vector** before evaluating the orbital. The shift has unit Jacobian in the
joint Cartesian measure $d^3r\,d^3R$. If an external archive uses a
proton-referenced electron coordinate $\boldsymbol\rho=\mathbf x_e-\mathbf x_a$,
its conversion is $\mathbf r_{\rm mid}=\boldsymbol\rho-\mathbf R/2$.

### Rotate the electron into the molecular frame

Let $(\theta_R,\phi_R)$ orient $\mathbf R$ in the laboratory. With the
body-fixed $z$ axis pointing along $\mathbf R$, choose the active rotation
$Q=R_z(\phi_R)R_y(\theta_R)$ from body to laboratory coordinates. Evaluate
the stored electronic orbital at

$$\mathbf r_{\rm body}=Q^{\mathsf T}\mathbf r_{\rm mid}.$$

Equivalently, let $(\theta_r,\phi_r)$ be the angles of the NBO electron vector
and $\Delta\phi=\phi_r-\phi_R$. The evaluation coordinates are

$$x_{\rm body}=r(\cos\theta_R\sin\theta_r\cos\Delta\phi-\sin\theta_R\cos\theta_r),$$
$$y_{\rm body}=r\sin\theta_r\sin\Delta\phi,$$
$$z_{\rm body}=r(\sin\theta_R\sin\theta_r\cos\Delta\phi+\cos\theta_R\cos\theta_r)+\delta R.$$

This choice puts a laboratory $z$-polarized field along
$Q^{\mathsf T}\hat{\mathbf z}=(-\sin\theta_R,0,\cos\theta_R)$ in the body frame.
Use the same rotation convention for the orbitals and the dressed channel
amplitudes. In particular, the transverse components of the dressing refer to
the chosen body axes. [Vib-rotor channel and dressing conventions](vibrational_rotor.md#field-dressed-wavefunction-snapshots)

## Reconstruct the model wavefunction

In either model, sum the electronic channels coherently.

$$\Psi_{\rm model}(\mathbf r,\mathbf R,t)=\sum_n\phi_n(\mathbf r_{\rm body};R)\,\chi_n(R,\theta_R,t).$$

For two-channel Born–Huang, $n$ runs over $g$ and $u$. The nuclear channel
amplitudes are $\chi_n=R^{-1}\sum_J u_{nJ}(R,t)Y_{J0}(\hat{\mathbf R})$.
For the vib-rotor, the undressed state uses the ground electronic orbital.
The dressed state uses all retained amplitudes from the snapshot's
`born_huang_channels` method, combined with the corresponding orbitals.
In both cases that method returns physical $\chi_n$, including the $1/R$
factor. Use the electronic orbital phases from the calculation that produced
the nuclear amplitudes and dressing. [Born–Huang snapshots](born_huang.md#running-the-calculation) · [Vib-rotor snapshots](vibrational_rotor.md#field-dressed-wavefunction-snapshots)

A common nuclear FEM-DVR grid is the simplest choice. The electronic
coefficients are tabulated at specific bond lengths, and their AO basis
functions move with the nuclei. With existing unmatched grids, one option is
to interpolate the **reduced NBO radial amplitudes** in $R$ onto the model's
orbital nodes with the NBO radial representation. Converge the integration
with respect to interpolation, grid resolution, and radial domain.

## Project onto the NBO angular basis

Grid-tdse stores coefficients of the reduced wavefunction $rR\Psi$. In the
uncoupled representation the angular functions are products
$Y_{\ell_e m_e}(\hat{\mathbf r})Y_{\ell_R m_R}(\hat{\mathbf R})$.
In the coupled representation they are bipolar harmonics built from the
same products and Clebsch–Gordan coefficients
$\langle\ell_e m_e,\ell_R m_R\mid L M\rangle$.
Use the ordered channel table of the NBO state, including its truncations
and symmetry restrictions. The angular labels $J$ of the rotor and $\ell_R$
of the NBO internuclear partial wave describe different quantities. For example,
the field-free $\Sigma_g$, $J=0$ model state can contain multiple
$\ell_e=\ell_R$ partial waves coupled to total $L=0$.
[Grid-tdse angular representations](https://github.com/HyQD/grid-tdse/blob/main/docs/coupled_vs_uncoupled.md#wavefunction-parametrizations)

For angular channel $a$ with normalized angular function $\mathcal Y_a$, define
the model coefficient at the electronic and internuclear nodes $r_i$ and $R_j$
by

$$B_{aij}(t)=r_i R_j\int d\Omega_r\,d\Omega_R\,\mathcal Y_a^*(\hat{\mathbf r},\hat{\mathbf R})\,\Psi_{\rm model}(r_i\hat{\mathbf r},R_j\hat{\mathbf R},t).$$

For the axial alignment calculation, both states are in the
$M_{\rm tot}=0$ sector. The integrand is invariant under simultaneous azimuthal
rotation of the two coordinates. Set $\phi_R=0$ and multiply by $2\pi$. Use a
periodic quadrature in $\Delta\phi$ and Gauss–Legendre quadrature in each polar
cosine. The product basis still includes pairs with $m_e=-m_R\ne 0$. For H₂⁺
in the even nuclear-exchange sector, use even $\ell_R$ and retain both total
inversion parities during the laser pulse. A practical check is to project into
the uncoupled product basis and use grid-tdse's Clebsch–Gordan transform to
obtain the coupled coefficients.
[Angular transform and finite-space equivalence](https://github.com/HyQD/grid-tdse/blob/main/docs/coupled_vs_uncoupled.md#conditions-for-exact-finite-space-equivalence)

## Compute the overlap and fidelity

The volume element is $d^3r\,d^3R=r^2R^2\,dr\,dR\,d\Omega_r\,d\Omega_R$.
The two reduced wavefunctions absorb the factors $r^2R^2$ in the overlap.
With NBO coefficients $C_{aij}$ and radial quadrature weights $w_i^{(r)}$ and
$w_j^{(R)}$, evaluate

$$S(t)=\langle\Psi_{\rm NBO}(t)\mid\Psi_{\rm model}(t)\rangle\ \simeq\ \sum_{aij}w_i^{(r)}w_j^{(R)}C_{aij}^*(t)B_{aij}(t).$$

Apply each quadrature weight once. With $N_i(t)=\langle\Psi_i(t)\mid\Psi_i(t)\rangle$
denoting the **squared** norm of each full state, the fidelity is

$$F(t)=\frac{|S(t)|^2}{N_{\rm NBO}(t)\,N_{\rm model}(t)}.$$

Compute $N_{\rm NBO}$ with the NBO inner product and $N_{\rm model}$ from the
original model state. For orthonormal electronic orbitals at each $R$, the latter
is the nuclear integral

$$N_{\rm model}(t)=\sum_n\int R^2\,dR\,d\Omega_R\,|\chi_n(R,\theta_R,t)|^2.$$

Also report the [retained model norm fraction](#fidelity-results) to quantify
the effect of the finite grid and angular basis. Dividing by the projected
model norm instead would give fidelity conditional on the projection.
[Grid-tdse weighted inner product](https://github.com/HyQD/grid-tdse/blob/main/grid_tdse/spherical/two_radial/system.py)

## Gauge and numerical checks

- **Match the gauge and time.** Use the same physical times and preferably the
  same length-gauge pulse in both calculations. For velocity-gauge NBO data,
  the conversion in grid-tdse's convention is
  $\Psi_L=\exp[-iA_z(t)D_z]\Psi_V$ up to a global phase, where
  $D_z=\xi_e r_z+\xi_R R_z$ uses the internal reduced charges. The fidelity
  already removes a global phase through $|S|^2$. The gauge transformation is
  spatial, so apply it before the overlap and check convergence of its angular
  representation. [Grid-tdse dipole and gauge conventions](https://github.com/HyQD/grid-tdse/blob/main/docs/two_radial_dipole_interaction.md)
- **Separate projection loss from a physical difference.** Verify unit
  self-fidelity and agreement between coupled and uncoupled contractions for
  the same retained space. Refine the angular quadrature, radial grids, and
  partial-wave cutoffs. If an absorber is used, report both surviving norms
  alongside fidelity so each curve can be interpreted.
- **Establish a field-free baseline.** First compare H₂⁺ ground-state snapshots
  on a shared $R$ grid. An initial fidelity below one can reflect genuine
  differences between the clamped-nuclei expansion and the finite-mass,
  correlated NBO state. After the numerical checks, compare snapshots during
  and after the same alignment pulse.

## Example results for the field-free H₂⁺ ground state

Both NBO representations used the same FEM-DVR meshes. Interior nodes exclude
the two radial boundaries.

| Coordinate | Interval (bohr) | Element length (bohr) | Points per element | Interior nodes |
| --- | ---: | ---: | ---: | ---: |
| Electronic Jacobi radius $r$ | $[0,16]$ | 4 | 11 | 39 |
| Internuclear distance $R$ | $[0,12]$ | 4 | 15 | 41 |

The NBO calculations independently solved the even-inversion, even-exchange
ground state using Davidson iteration. The coupled calculation retained
$L=M=0$, while the uncoupled calculation retained $M=0$ and was checked for
$L=0$ character. At each $\ell_{\max}$, the same limit was applied to both
coordinate angular momenta and the Coulomb multipoles extended through
$2\ell_{\max}$. The $\ell_{\max}=14$ uncoupled solve used the embedded
$\ell_{\max}=10$ state as its initial guess.

The Born–Huang and vib-rotor calculations used the identical 41-node nuclear
mesh and the NBO CODATA 2022 nuclear reduced mass
$\mu_R=918.076336713\,m_e$. The electronic GTO calculation uses the
clamped-nuclei electron mass, and the NBO calculation uses the finite
electronic Jacobi reduced mass.

### Quadrature used for the fidelity

**Radial overlap.** Each 4-bohr FEM-DVR element uses a linearly mapped
Gauss–Legendre–Lobatto rule with 11 points for $r$ and 15 points for $R$.
At a shared element boundary, the two endpoint weights contribute to one
global weight. The two outer endpoints of each radial domain are excluded.
The overlap and NBO norm use the product of the assembled NBO weights
$w_i^{(r)}w_j^{(R)}$ on the $39\times41$ interior mesh. These are the weights
that define the inner product of the stored reduced coefficients.

**Angular projection.** The $\sigma_g$, $J=0$ state is axisymmetric about
the bond in its body frame. At each $(r_i,R_j)$, project $\phi_g$ onto
$Y_{\ell0}$ using 512-point Gauss–Legendre quadrature in $x=\cos\gamma$ on
$[-1,1]$, where $\gamma$ is the angle between the electron vector and the
bond. The body-frame azimuth integral gives $2\pi$.

$$f_\ell(r_i;R_j)\simeq 2\pi\sum_q w_q^{\rm GL}\,Y_{\ell0}^*(\arccos x_q,0)\,\phi_g(r_i\sqrt{1-x_q^2},0,r_i x_q;R_j).$$

The spherical-harmonic addition theorem then gives the reduced coefficient in
the coupled $(\ell,\ell,0,0)$ channel.

$$B_{\ell,\ell,0,0}(r,R)=(-1)^\ell r\,u_{00}(R)\,f_\ell(r;R).$$

For uncoupled NBO states, the Clebsch–Gordan transform extracts the $L=0$
components used in the same radial contraction.

**Full BO norm.** At each $R_j$, compute the electronic norm using the GTO
overlap matrix $\mathbf S_{\rm AO}(R_j)$ and sum over the shared nuclear
FEM-DVR nodes with $w_j^{(R)}|u_{00}(R_j)|^2$. This keeps the full BO norm in
the fidelity denominator while using the NBO grid for the cross overlap.

### Fidelity results

The **Born–Huang ground-state energy is $-0.597547055063\,E_h$**. The
$v=0,J=0$ eigenvalue uses the **aug-cc-pV5Z** clamped-nuclei potential at all
41 interior DVR nodes of the radial box $R\in[0,12]$ bohr. The nodes run
from 0.069508147 to 11.930491853 bohr.
The bond length varies across the nuclear ground state, which has a mean
$\langle R\rangle=2.060722012$ bohr. The vib-rotor gives the same energy and
wavefunction to roundoff.

The **retained BO norm fraction** is the squared norm of the projected
Born–Huang coefficients $B_{aij}$ on the NBO grid, divided by the squared
norm of the full Born–Huang state $N_{\rm BO}$.

$$\eta_{\rm BO}=\frac{\displaystyle\sum_{aij}w_i^{(r)}w_j^{(R)}|B_{aij}|^2}{N_{\rm BO}},\qquad N_{\rm BO}=\langle\Psi_{\rm BO}\mid\Psi_{\rm BO}\rangle.$$

Cauchy–Schwarz gives $F\le\eta_{\rm BO}$ because the NBO state lies in the
retained space.

The coupled and uncoupled NBO ground states have unit mutual fidelity to
machine precision. Their fidelities with the Born–Huang reference agree within
$4.1\times10^{-11}$, so the table reports a single value at the precision shown.
The NBO energies and mean bond lengths also agree at the displayed precision.

| $\ell_{\max}$ | NBO energy ($E_h$) | NBO $\langle R\rangle$ (bohr) | Fidelity $F$ | $\sqrt{1-F}$ | Retained BO norm fraction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | -0.576977161109 | 1.944219893 | 0.922507949 | 0.278373942 | 0.996874616 |
| 6 | -0.591382793725 | 2.038295853 | 0.988929790 | 0.105215064 | 0.999133713 |
| 10 | -0.592829909795 | 2.067289553 | 0.987281839 | 0.112774823 | 0.999175872 |
| 14 | -0.593129645313 | 2.075605268 | 0.985378747 | 0.120918373 | 0.999178962 |

All eight residual norms were below $10^{-8}\,E_h$. The uncoupled solutions had
$\langle L^2\rangle<6\times10^{-16}$ in atomic units.
The Born–Huang fidelities computed with 128-, 256-, and 512-point
Gauss–Legendre rules agreed within $1.7\times10^{-13}$.

Before angular truncation, sampling the BO state with the NBO radial
quadrature yielded a squared norm of 0.999179469, compared with one to
roundoff in the full model norm. This provides a check on the finite-domain
and radial-quadrature contributions to the retained norm. On these fixed
meshes, the NBO energy decreases from $\ell_{\max}=6$ through 10 and 14, while
the fidelity to the fixed Born–Huang reference decreases slightly at each
increase. The energy and the overlap measure different properties of the state.

### Radial kinetic corrections

The coupled radial calculation can occupy multiple gerade Sigma channels
at $J=0$. The projection onto the NBO basis uses a coherent sum over those
channels at each radius. If $f_{\ell,n}$ is the electronic angular projection
for channel $n$, the reduced coefficient is

$$B_{\ell,\ell,0,0}(r,R)=(-1)^\ell r\sum_n u_{n0}(R) f_{\ell,n}(r;R).$$

The table uses the same aug-cc-pV5Z basis, 41-node nuclear grid, and
nuclear mass as the benchmark above. The reference for each fidelity is
the coupled NBO state at $\ell_{\max}=14$. These benchmark runs used the
baseline rotational operator in every row. The current `dboc` option adds
the diagonal angular contribution as well as the radial term.

| Radial kinetic mode | Ground-state energy ($E_h$) | $\langle R\rangle$ (bohr) | Fidelity $F$ |
| --- | ---: | ---: | ---: |
| Uncoupled | -0.597547055063 | 2.060722012 | 0.985378747 |
| Radial DBOC | -0.597495144876 | 2.060613237 | 0.985145384 |
| Full radial, 20 $\Sigma_g$ channels | -0.597495682180 | 2.060605534 | 0.985134546 |

The DBOC raises the shared-grid energy by $51.910\,\mu E_h$. The
off-diagonal couplings lower the DBOC-only energy by $0.537\,\mu E_h$.
Refining the Born–Huang calculation to 27 points per element gives a
DBOC shift of $55.798\,\mu E_h$ and a full radial shift of
$55.305\,\mu E_h$ relative to the uncoupled calculation at that resolution.
Both shifts change by about $0.009\,\mu E_h$ from 23 to 27 points per element.
[Radial kinetic options](born_huang.md#radial-kinetic-couplings)
