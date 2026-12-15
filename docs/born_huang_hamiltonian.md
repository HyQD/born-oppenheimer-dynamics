# The H₂⁺ Born–Huang Hamiltonian

## 1. Laboratory-frame Hamiltonian

Let $\mathbf R$ point from the first proton to the second, with
$R=|\mathbf R|$ and orientation $\Omega=(\theta,\varphi)$. Let $\mathbf r$ be
the electron position relative to the proton midpoint, expressed in laboratory
axes. In atomic units, the spin-free internal Hamiltonian used here is

$$H(t)=-\frac{\nabla_{\mathbf R}^2}{2\mu}-\frac{\nabla_{\mathbf r}^2}{2}-\frac{1}{|\mathbf r-\mathbf R/2|}-\frac{1}{|\mathbf r+\mathbf R/2|}+\frac{1}{R}+E(t)z_{\mathrm{lab}}+W_{\mathrm{CAP}}(R).$$

Here $\mu=m_p/2$ is the proton reduced mass. The electronic kinetic term uses
the clamped-nuclei electron mass of one. An exact three-body Jacobi treatment
uses an electronic reduced mass, as discussed in the
[comparison with internal Jacobi coordinates](nbo_wavefunction_fidelity.md).
The protons' dipole contributions about their midpoint cancel, and the
electron has charge $-1$. Thus $-E(t)d_{\mathrm{lab},z}=+E(t)z_{\mathrm{lab}}$
for a real field polarized along laboratory $z$. The optional protonic
absorber is a scalar $W_{\mathrm{CAP}}(R)=-i\,w(R)$ with $w(R)\geq 0$.

The laboratory-frame nuclear angular momentum is
$\mathbf N=-i\,\mathbf R\times\nabla_{\mathbf R}$, with the derivative taken
at fixed $\mathbf r$. The total orbital angular momentum is
$\mathbf J=\mathbf N+\mathbf L$, where
$\mathbf L=-i\,\mathbf r\times\nabla_{\mathbf r}$ in laboratory axes. The
nuclear kinetic operator is

$$T_{\mathrm N}=-\frac{1}{2\mu R^2}\partial_R R^2\partial_R+\frac{\mathbf N^2}{2\mu R^2},\qquad \mathbf N^2=-\partial_\theta^2-\cot\theta\,\partial_\theta-\csc^2\theta\,\partial_\varphi^2.$$

Writing $\Psi=F/R$ removes the first radial derivative. In fact
$R^2\partial_R(F/R)=RF'-F$, so $R^{-2}\partial_R[R^2\partial_R(F/R)]=F''/R$.
The reduced wavefunction has radial measure $dR$, and its nuclear kinetic
operator is $-\partial_R^2/(2\mu)+\mathbf N^2/(2\mu R^2)$.

## 2. Body frame and Born–Huang expansion

Use the active rotation $\mathcal R(\Omega)=R_z(\varphi)R_y(\theta)$ to take
the body axes into the laboratory axes. The electron coordinate in the body
frame is $\boldsymbol\rho=\mathcal R^{-1}(\Omega)\mathbf r$. In that frame the
protons lie at $\pm R\hat{\mathbf z}/2$, and the clamped-nuclei problem is

$$h_e(R)\phi_a(\boldsymbol\rho;R)=U_a(R)\phi_a(\boldsymbol\rho;R),\qquad h_e(R)=-\frac{\nabla_{\boldsymbol\rho}^2}{2}-\frac{1}{|\boldsymbol\rho-R\hat{\mathbf z}/2|}-\frac{1}{|\boldsymbol\rho+R\hat{\mathbf z}/2|}+\frac{1}{R}.$$

The electronic inner product $\langle\cdot|\cdot\rangle_e$ integrates over
$\boldsymbol\rho$ at fixed $R$. The orbitals are orthonormal at each $R$.
$U_a(R)$ already includes proton–proton repulsion. In the calculation each
$\phi_a$ is expanded in Gaussians centered on the two protons. Both the
coefficients and the Gaussian centers depend on $R$.

The Born–Huang expansion in the sector propagated by the code is

$$\Psi(\mathbf r,\mathbf R,t)=\frac{1}{R}\sum_{a,J}u_{aJ}(R,t)\,f_{J\Lambda_a}(\theta)\,\phi_a\!\left(\mathcal R^{-1}(\Omega)\mathbf r;R\right),\qquad f_{J\Lambda}(\theta)=Y_{J,\Lambda}(\theta,0).$$

The field preserves the laboratory projection $M=0$. In body-frame variables
the combined wavefunction is then independent of $\varphi$. At fixed
laboratory $\mathbf r$, its dependence on $\varphi$ comes through
$\mathcal R^{-1}\mathbf r$. For $\Lambda>0$ the code keeps the normalized
reflection-even cosine member of the electronic $\pm\Lambda$ pair. Thus
$L_z^2\phi_a=\Lambda_a^2\phi_a$, with $\Lambda=0,1,2$ for $\Sigma,\Pi,\Delta$.
The angular factors have the Condon–Shortley phase and unit norm with
$d\Omega=\sin\theta\,d\theta\,d\varphi$.

Each retained $(a,J)$ satisfies $J\geq\Lambda_a$. For the exchange-even
sector, the electronic inversion parity $p_a$ is $(-1)^J$. To see this,
exchanging the protons sends $(\theta,\varphi)$ to
$(\pi-\theta,\varphi+\pi)$ at fixed $\mathbf r$. The angular factor acquires
$(-1)^{J+\Lambda_a}$, and the corresponding body-frame rotation through
$\pi$ about $x$ multiplies the real cosine orbital by $p_a(-1)^{\Lambda_a}$.
The product acquires $p_a(-1)^J$. Within the retained space, the reduced
amplitudes carry the entire time dependence. [Angular basis implementation](../born_oppenheimer_dynamics/born_huang/angular.py)

The origin of the kinetic corrections can be seen before resolving the
angular dependence. Write
$\psi_a(\mathbf r;\mathbf R)=\phi_a(\mathcal R^{-1}\mathbf r;R)$ and let
$\chi_a(\mathbf R,t)$ be its unreduced nuclear amplitude. Applying
$-\nabla_{\mathbf R}^2/(2\mu)$ to $\psi_b\chi_b$ at fixed $\mathbf r$ and
projecting onto $\psi_a$ gives the operator on $\chi_b$

$$-\frac{1}{2\mu}\left[\delta_{ab}\nabla_{\mathbf R}^2+2\langle\psi_a|\nabla_{\mathbf R}\psi_b\rangle_e\cdot\nabla_{\mathbf R}+\langle\psi_a|\nabla_{\mathbf R}^2\psi_b\rangle_e\right].$$

The following sections evaluate these derivatives for changes in bond length
and bond orientation.

## 3. Radial derivatives and the DBOC

When $R$ changes at fixed $\Omega$ and $\mathbf r$, $\boldsymbol\rho$ stays
fixed. The reduced radial kinetic operator differentiates a product,

$$\partial_R^2(\phi_b u_{bJ})=\phi_b u_{bJ}''+2\phi_b' u_{bJ}'+\phi_b'' u_{bJ}.$$

Projecting onto $\phi_a$ gives the first- and second-derivative couplings

$$P_{ab}(R)=\langle\phi_a|\phi_b'\rangle_e,\qquad Q_{ab}(R)=\langle\phi_a|\phi_b''\rangle_e,$$

and the radial block at each $J$ is

$$[T_R^{(J)}u]_a=-\frac{1}{2\mu}\sum_b\left[\delta_{ab}u_{bJ}''+2P_{ab}u_{bJ}'+Q_{ab}u_{bJ}\right].$$

$P_{ab}$ multiplies the first derivative of the nuclear amplitude, and
$Q_{ab}$ multiplies the amplitude. Radial differentiation preserves
$\Lambda$ and electronic inversion parity, so interchannel radial kinetic
couplings occur within a common symmetry sector and conserve $J$.
[Derivative couplings in the Born–Huang equations](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Time-Dependent_Quantum_Mechanics_and_Spectroscopy_2025e_%28Tokmakoff%29/05%3A_Adiabatic_Approximation/5.03%3A_Nonadiabatic_Coupling)

### Diagonal term in a real adiabatic gauge

Differentiating $\langle\phi_a|\phi_b\rangle_e=\delta_{ab}$ gives
$P^\dagger=-P$. If the orbitals are smooth and real, $P_{aa}=0$. Its derivative
satisfies $0=P_{aa}'=\langle\phi_a'|\phi_a'\rangle_e+Q_{aa}$, so the diagonal
radial block contains the positive potential

$$V_a^{\mathrm{DBOC,rad}}(R)=-\frac{Q_{aa}(R)}{2\mu}=\frac{\langle\phi_a'|\phi_a'\rangle_e}{2\mu}.$$

This is the radial contribution to the DBOC. Keeping the full radial
operator also retains $2P_{ab}\partial_R$ and $Q_{ab}$ for $a\ne b$.

### Finite electronic space and Hermiticity

Write $\Phi(R)$ for the column map of retained orbitals and
$\mathcal P_e=\Phi\Phi^\dagger$ for their projector. All products involving
$\Phi^\dagger$ use the electronic inner product. Differentiating $P=\Phi^\dagger\Phi'$
gives $P'=G+Q$, where $G=\Phi'^\dagger\Phi'$. Splitting $G$ with $\mathcal P_e$
gives

$$G=-P^2+\Gamma,\qquad \Gamma=\Phi'^\dagger(1-\mathcal P_e)\Phi',\qquad Q=P'+P^2-\Gamma.$$

Consequently the full radial block can also be written

$$T_R=-\frac{1}{2\mu}(\partial_R+P)^2+\frac{\Gamma}{2\mu}.$$

With the Dirichlet boundary conditions, integration by parts gives

$$2\mu\,\langle u|T_R|u\rangle=\int dR\left[\|(\partial_R+P)u\|^2+u^\dagger\Gamma u\right].$$

The positive semidefinite $\Gamma$ records the part of the orbital
derivatives outside the retained space. For one real retained channel,
$\Gamma_{aa}/(2\mu)$ equals the radial DBOC. With several retained channels,
the DBOC also includes the squared derivative overlaps within the retained
space, since $G_{aa}=\Gamma_{aa}+\sum_b|P_{ba}|^2$.

Under a smooth unitary change $\Phi\mapsto\Phi U(R)$, the amplitudes transform
as $u\mapsto U^\dagger u$ and
$P\mapsto U^\dagger P U+U^\dagger U'$. The full radial block is covariant under
this change. Keeping just the channel-diagonal blocks instead specifies an
approximation in the chosen phase-tracked adiabatic orbitals.

## 4. Angular derivatives and rotational couplings

The body-frame change of coordinates depends on $\Omega$. The chain rule
therefore converts an orientation derivative at fixed laboratory $\mathbf r$
into an angular derivative at fixed $\boldsymbol\rho$ plus an electronic
angular momentum operator. In the rest of this section $L_x,L_y,L_z$
are the body-frame components of $\mathbf L$.

For a change in $\theta$ the rotation axis in the body frame is $\hat{\mathbf y}$.
For a change in $\varphi$ it is
$\mathcal R^{-1}\hat{\mathbf z}_{\mathrm{lab}}=(-\sin\theta,0,\cos\theta)$.
For either axis $\mathbf e$, the induced electron coordinate change is
$d\boldsymbol\rho/d\alpha=-\mathbf e\times\boldsymbol\rho$, so its derivative
contribution is $-i\,\mathbf e\cdot\mathbf L$. The transformed derivatives are

$$\mathcal D_\theta=\partial_\theta-iL_y,\qquad \mathcal D_\varphi=\partial_\varphi-i(-\sin\theta\,L_x+\cos\theta\,L_z).$$

The angular operator is
$\mathbf N^2=-\mathcal D_\theta^2-\cot\theta\,\mathcal D_\theta-\csc^2\theta\,\mathcal D_\varphi^2$.
In the $M=0$ sector, $\partial_\varphi$ at fixed $\boldsymbol\rho$ vanishes.
Writing $K_y=-iL_y$, the resulting operator is

$$\mathbf N^2=-\partial_\theta^2-\cot\theta\,\partial_\theta+\cot^2\theta\,L_z^2+L_x^2+L_y^2-K_y(2\partial_\theta+\cot\theta)-\cot\theta\,\{L_x,L_z\},$$

where $\{A,B\}=AB+BA$. This is the angular part of the original nuclear
kinetic energy in body-frame variables. In angular momentum notation the
same nuclear operator is $\mathbf N^2=(\mathbf J-\mathbf L)^2$.
[Body-fixed rotational Hamiltonian in diatomic spectroscopy](https://arxiv.org/pdf/1601.06531)

### Centrifugal and transverse electronic terms

The angular functions satisfy

$$\left[-\partial_\theta^2-\cot\theta\,\partial_\theta+\Lambda^2\csc^2\theta\right]f_{J\Lambda}=J(J+1)f_{J\Lambda}.$$

Thus the first three terms of $\mathbf N^2$ give
$J(J+1)-\Lambda_a^2$ on a channel $a$, using
$\cot^2\theta=\csc^2\theta-1$. This yields the centrifugal term present even
in the uncorrected calculation. The separate transverse electronic term is

$$A_{ab}(R)=\langle\phi_a|L_x^2+L_y^2|\phi_b\rangle_e.$$

$A_{ab}$ preserves $\Lambda$ and inversion parity. It can couple different
electronic states of equal symmetry, and its diagonal entries can contribute
for $J=0$. The code obtains it by adding the Gram matrices of the two sets of
angular derivatives, $L_x\phi_a$ and $L_y\phi_a$. This evaluates the matrix
element of $L_x^2+L_y^2$ directly, including derivative components outside the
retained electronic space. [Electronic angular integrals](../born_oppenheimer_dynamics/born_huang/rotational_electronic.py)

### Coriolis term

The last two terms in $\mathbf N^2$ combine because
$[L_z^2,K_y]=-\{L_x,L_z\}$. After electronic projection their action on the
angular function of channel $b$ is

$$-2\langle\phi_a|K_y|\phi_b\rangle_e\left[\partial_\theta+\tfrac12(1-\Lambda_a^2+\Lambda_b^2)\cot\theta\right]f_{J\Lambda_b}.$$

$K_y$ connects adjacent $\Lambda$ in the retained cosine sector. For
$\Lambda_a=\Lambda_b+1$, the derivative in brackets becomes
$\partial_\theta-\Lambda_b\cot\theta$. For $\Lambda_a=\Lambda_b-1$, it becomes
$\partial_\theta+\Lambda_b\cot\theta$. The angular identities in the
Condon–Shortley convention are

$$\left(\partial_\theta-m\cot\theta\right)f_{Jm}=\sqrt{J(J+1)-m(m+1)}\,f_{J,m+1},$$

$$\left(\partial_\theta+m\cot\theta\right)f_{Jm}=-\sqrt{J(J+1)-m(m-1)}\,f_{J,m-1}.$$

The dimensionless Coriolis matrix in the numerator of the rotational kinetic
operator is therefore

$$C^J_{ab}(R)=-2(\Lambda_a-\Lambda_b)\sqrt{J(J+1)-m(m+1)}\,\langle\phi_a|K_y|\phi_b\rangle_e,\qquad m=\min(\Lambda_a,\Lambda_b).$$

It is used for $|\Lambda_a-\Lambda_b|=1$ and common electronic inversion
parity, and is zero for other pairs. The matrix of $K_y$ is real
antisymmetric in the real orbital convention. The signed factor
$\Lambda_a-\Lambda_b$ makes $C^J$ symmetric. These couplings link
$\Sigma\leftrightarrow\Pi$ and $\Pi\leftrightarrow\Delta$ within a fixed $J$.
[Rotational matrix assembly](../born_oppenheimer_dynamics/born_huang/rotational.py)

## 5. Length-gauge laser interaction

Define the signed body-frame dipoles
$d^\alpha_{ab}(R)=\langle\phi_a|-\rho_\alpha|\phi_b\rangle_e$.
The laboratory $z$ direction in body components gives

$$D_{aJ,bJ'}(R)=\int d\Omega\, f_{J\Lambda_a}^*(\theta)\left[d^z_{ab}(R)\cos\theta-d^x_{ab}(R)\sin\theta\right]f_{J'\Lambda_b}(\theta).$$

The Hamiltonian contains $-E(t)D_{aJ,bJ'}$. The parallel term connects
equal $\Lambda$, and the perpendicular term connects adjacent $\Lambda$.
Both change electronic inversion parity and connect $J$ to $J\pm1$ in the
retained basis. The dipole is local in $R$. The induced response emerges from
propagation with these explicit electronic couplings.
[Length-gauge convention](born_huang.md#multichannel-sigma-pi-and-delta-expansion)

## 6. The working Hamiltonian

With both kinetic options enabled, the reduced amplitudes obey
$i\partial_t u_{aJ}=\sum_{b,J'}H_{aJ,bJ'}(t)u_{bJ'}$, with

$$\boxed{\begin{aligned} H_{aJ,bJ'}(t)={}&\delta_{JJ'}\left[-\frac{\delta_{ab}\partial_R^2+2P_{ab}\partial_R+Q_{ab}}{2\mu}+\delta_{ab}(U_a+W_{\mathrm{CAP}})\right]\\ &+\delta_{JJ'}\frac{\delta_{ab}[J(J+1)-\Lambda_a^2]+A_{ab}+C^J_{ab}}{2\mu R^2}-E(t)D_{aJ,bJ'}. \end{aligned}}$$

All radial coefficients are evaluated at $R$. Within the retained electronic
space, the field-free Hamiltonian conserves $J$ and inversion parity. Its
lowest $J=0$ eigenstate is prepared with $E=0$ and $W_{\mathrm{CAP}}=0$.
At $J=0$ only $\Sigma_g$ rows are present in the selected symmetry sector,
so the transverse electronic term and the radial couplings can still affect
the initial state. The prepared state is then propagated with the CAP and
the laser interaction. [Hamiltonian and ground-state assembly](../born_oppenheimer_dynamics/born_huang/interface.py)

### Terms retained in each calculation

Every variant contains the uncorrected operator $H^{(0)}$.

$$H^{(0)}_{aJ,bJ'}(t)=\delta_{JJ'}\delta_{ab}\left[-\frac{\partial_R^2}{2\mu}+\frac{J(J+1)-\Lambda_a^2}{2\mu R^2}+U_a(R)+W_{\mathrm{CAP}}(R)\right]-E(t)D_{aJ,bJ'}(R).$$

**Radial DBOC in the real orbital convention**

$$\bigl(\Delta H_{\mathrm{rad,diag}}\bigr)_{aJ,bJ'}=-\frac{\delta_{JJ'}\delta_{ab}}{2\mu}Q_{aa}(R)=\frac{\delta_{JJ'}\delta_{ab}}{2\mu}\langle\partial_R\phi_a|\partial_R\phi_a\rangle_e.$$

**Rotational correction**

$$\begin{aligned}\bigl(\Delta H_{\mathrm{rot}}\bigr)_{aJ,bJ'}={}&\frac{\delta_{JJ'}}{2\mu R^2}\,\delta_{\Lambda_a,\Lambda_b}\langle\phi_a|L_x^2+L_y^2|\phi_b\rangle_e\\ &-\frac{\delta_{JJ'}}{2\mu R^2}\,\delta_{|\Lambda_a-\Lambda_b|,1}\,2(\Lambda_a-\Lambda_b)\sqrt{J(J+1)-m(m+1)}\,\langle\phi_a|-iL_y|\phi_b\rangle_e,\\ &\quad m=\min(\Lambda_a,\Lambda_b).\end{aligned}$$

**Full radial correction**

$$\begin{aligned}\bigl(\Delta H_{\mathrm{rad,off}}\bigr)_{aJ,bJ'}&=-\frac{\delta_{JJ'}(1-\delta_{ab})}{2\mu}\left[2\langle\phi_a|\partial_R\phi_b\rangle_e\,\partial_R+\langle\phi_a|\partial_R^2\phi_b\rangle_e\right],\\ \bigl(\Delta H_{\mathrm{full\,radial}}\bigr)_{aJ,bJ'}&=\bigl(\Delta H_{\mathrm{rad,diag}}+\Delta H_{\mathrm{rad,off}}\bigr)_{aJ,bJ'}=-\frac{\delta_{JJ'}}{2\mu}\left(2P_{ab}\partial_R+Q_{ab}\right).\end{aligned}$$

**Independent kinetic switches**

The flag `dboc=True` adds the electronic-channel-diagonal parts of
the radial and rotational corrections. The flag `non_adiabatic=True`
adds the off-diagonal parts, including Coriolis.

$$\begin{aligned}\bigl(\Delta H_{\mathrm{DBOC}}\bigr)_{aJ,bJ'}&=\bigl(\Delta H_{\mathrm{rad,diag}}\bigr)_{aJ,bJ'}+\frac{\delta_{JJ'}\delta_{ab}}{2\mu R^2}A_{aa},\\ \bigl(\Delta H_{\mathrm{non\,adiabatic}}\bigr)_{aJ,bJ'}&=\bigl(\Delta H_{\mathrm{rad,off}}\bigr)_{aJ,bJ'}+\frac{\delta_{JJ'}}{2\mu R^2}\left[(1-\delta_{ab})A_{ab}+C^J_{ab}\right].\end{aligned}$$

With $s_{\rm d}$ and $s_{\rm na}$ equal to one when their corresponding
flags are enabled and zero otherwise, the selected Hamiltonian is

$$H=H^{(0)}+s_{\rm d}\,\Delta H_{\mathrm{DBOC}}+s_{\rm na}\,\Delta H_{\mathrm{non\,adiabatic}}.$$

The diagonal and off-diagonal terms together recover the full radial
and rotational corrections. [Kinetic options](born_huang.md#kinetic-options)

**Historical benchmark variants**

The saved benchmarks also used the following individual operators. In
these historical labels, DBOC refers to the radial contribution.

$$\begin{aligned}H^{\text{DBOC only}}&=H^{(0)}+\Delta H_{\mathrm{rad,diag}},\\ H^{\text{rotational only}}&=H^{(0)}+\Delta H_{\mathrm{rot}},\\ H^{\text{full radial only}}&=H^{(0)}+\Delta H_{\mathrm{full\,radial}},\\ H^{\text{DBOC + rotational}}&=H^{(0)}+\Delta H_{\mathrm{rad,diag}}+\Delta H_{\mathrm{rot}},\\ H^{\text{full radial + rotational}}&=H^{(0)}+\Delta H_{\mathrm{full\,radial}}+\Delta H_{\mathrm{rot}}.\end{aligned}$$

## 7. FEM-DVR representation of the radial operator

Let $R_i$ and $w_i$ denote the active radial nodes and their quadrature
weights. The propagated coefficient is $c_{aJi}=\sqrt{w_i}\,u_{aJ}(R_i)$.
Wavefunction snapshots store $u_{aJ}(R_i)$. The scalar radial kinetic matrix
$T^{\mathrm{DVR}}_{ij}$ uses the weighted representation and includes the
factor $1/(2\mu)$. At fixed $J$, projecting this matrix onto electronic
states at its two nodes gives

$$[T_R^{\mathrm{DVR}}]_{ai,bj}=T^{\mathrm{DVR}}_{ij}\,\langle\phi_a(R_i)|\phi_b(R_j)\rangle_e.$$

This is the matrix element obtained by applying the scalar kinetic matrix to
a ket at node $j$, carrying $\phi_b(R_j)$, and projecting the result at node
$i$ against $\phi_a(R_i)$. In the Gaussian basis the overlap equals
$C_a(R_i)^\dagger S_{\mathrm{AO}}(R_i,R_j)C_b(R_j)$. The cross-geometry AO
matrix accounts for the motion of the Gaussian centers along with changes in
the orbital coefficients.

The additions to the scalar DVR kinetic matrix are

$$\begin{aligned}[\Delta T_{\mathrm{rad,diag}}^{\mathrm{DVR}}]_{ai,bj}&=\delta_{ab}\,T^{\mathrm{DVR}}_{ij}\left[\langle\phi_a(R_i)|\phi_a(R_j)\rangle_e-1\right],\\ [\Delta T_{\mathrm{rad,off}}^{\mathrm{DVR}}]_{ai,bj}&=(1-\delta_{ab})\,T^{\mathrm{DVR}}_{ij}\langle\phi_a(R_i)|\phi_b(R_j)\rangle_e.\end{aligned}$$

To connect this formula to the continuum operator, Taylor expand the overlap
near $R_j=R_i+\delta$,

$$\langle\phi_a(R_i)|\phi_b(R_i+\delta)\rangle_e=\delta_{ab}+\delta P_{ab}(R_i)+\tfrac12\delta^2 Q_{ab}(R_i)+\cdots.$$

Acting with the radial second derivative on this overlap times
$u_b(R_i+\delta)$ recovers the three terms in the radial product rule. In the
real gauge, the same-channel overlap begins at second order in $\delta$ beyond
its unit value. The finite-grid radial DBOC keeps those same-channel overlaps
for all connected radial node pairs. Its continuum limit yields the scalar
radial DBOC potential derived above.
[FEM-DVR radial projection](../born_oppenheimer_dynamics/born_huang/radial.py)
