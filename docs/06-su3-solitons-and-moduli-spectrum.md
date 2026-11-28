# Distinct SU(3) monopoles and the spectrum of their relative motion

Two fundamental monopoles can make a visibly neutral, topologically protected pair. Whether they make an atom depends on which Higgs fields carry the force. In the classical renormalizable single-adjoint model a surviving massless scalar reverses the sign expected from the magnetic force alone. A second, misaligned adjoint gives an explicit magnetic-hydrogen spectrum with a tunable binding scale.

## Charges and the choice of vacuum

Take Hermitian generators with $2\operatorname{Tr}T_aT_b=\delta_{ab}$, $D=\partial-ig[A,\cdot]$, and canonical kinetic terms $-\tfrac12\operatorname{Tr} F^2+\operatorname{Tr}(D\Phi)^2$. The static energy is $\int\operatorname{Tr}(B^2+(D\Phi)^2)+V$. The exact homotopy sequence gives $\pi_2(G/H)=\ker[\pi_1(H)\to\pi_1(G)]$ since $\pi_2(G)=0$. For either simply connected group in the question, this kernel is all of $\pi_1(H)$. A single unbroken circle in $SU(2)_A\times SU(2)_B$ conserves a single integer. A pair with zero net winding can continuously unwind. This topological statement alone gives no decay rate. The maximal torus of $SU(3)$ has two winding numbers. Fix the vacuum at spatial infinity throughout.

Write $H_1=\operatorname{diag}(1,-1,0)/2$, $H_2=\operatorname{diag}(0,1,-1)/2$. The integral co-roots are $2H_i$. In the sign convention of the question the flux matrix is $4\pi H_i/g$. For increasing eigenvalues of $\Phi_\infty$, these charges saturate the bound with $B=-D\Phi$. Reversing the magnetic orientation of both species gives the other Bogomolny sign. In the orthonormal basis $T_{\rm EM}=\operatorname{diag}(1,-2,1)/(2\sqrt3)$, $T_D=\operatorname{diag}(1,0,-1)/2$, projecting with $2\operatorname{Tr}$ gives

| Sector | Visible flux in $4\pi/g$ | Hidden flux in $4\pi/g$ | BPS mass in $4\pi/g$ |
|---|---:|---:|---:|
| $(1,0)$ | $+\sqrt3/2$ | $1/2$ | $s_2-s_1$ |
| $(0,1)$ | $-\sqrt3/2$ | $1/2$ | $s_3-s_2$ |
| $(1,1)$ | $0$ | $1$ | $s_3-s_1$ |

Ordinary radiation cannot carry away the winding $(1,1)$. Dissociation into two monopoles conserves it. Their Maxwell potential has coefficient $(4\pi/g^2)(-3/4+1/4)=-2\pi/g^2$. Higgsing the hidden circle screens its local photon contribution and attaches flux tubes to hidden magnetic charge. A visible coefficient $-3\pi/g^2$ alone therefore omits an energy that depends on the string configuration.

An electric weight $w$ couples with $g w(T_{\rm EM})$. For fundamental matter the smallest nonzero visible component is $g/(2\sqrt3)$, and for the charged gauge bosons it is $\sqrt3 g/2$. The full electric–magnetic pairing includes hidden charge. For example the first fundamental color has charges $g(1/(2\sqrt3),1/2)$ and the pairing with species 1 is $2\pi$. The middle fundamental color has **zero hidden charge** and visible charge $-g/\sqrt3$. Identifying that state with charge $-e$ gives $g=\sqrt3 e$ and the visible monopole fine-structure constant $1/(4\alpha_e)$, including the minimal Dirac pairing. The periods of the two displayed generators give a nontrivial lattice of identifications on the torus. Identifying an observed charge $e$ requires specifying its weight. We use $g^2/(4\pi)=1/137.035999084$ for the requested coupling benchmark. Its identification with measured electromagnetism requires a matter embedding. These bosonic solitons have no postulated constituent spin.

## What a renormalizable single adjoint can do

Let $I_k=\operatorname{Tr}\Phi^k$. Cayley–Hamilton gives $I_4=I_2^2/2$ for a traceless Hermitian $3\times3$ matrix. The general invariant polynomial through degree four is $c+bI_2+dI_3+fI_2^2$. Each vacuum eigenvalue must solve the same quadratic $3d s_i^2+(2b+4f I_2)s_i=C$, from constrained stationarity. Three distinct eigenvalues force both coefficients to vanish. The resulting potential fixes the norm, leaving the angle in the Cartan plane flat. Equivalently $(I_3-c_3)^2$ would lift that angle at the cost of a dimension-six operator. The requested unique generic vacuum with two massive neutral scalars and its pure-Maxwell asymptote cannot follow from a classical renormalizable single adjoint.

We choose $V=\lambda(2I_2-v^2)^2/4$ with $v^2=2\sum s_i^2$. A specified asymptotic vacuum on this manifold gives the two co-root charges above. There is one massive neutral mode $m_H=\sqrt{2\lambda}\,v$ and one massless neutral mode. Angle-dependent scalar forces survive at infinity. For finite energy the gauge-invariant eigenvalues are constant over the sphere at infinity. Allowing that vacuum to move to a Weyl wall would change the boundary-value problem. Radiative lifting of the flat direction would require a quantum effective-potential calculation.

A renormalizable **gapped extension** illustrates the extra physics that the proposed single-field potential would have hidden. Give a second traceless adjoint $X$ a canonical kinetic term, let $A_0=A-\mathbf1\operatorname{Tr} A/3$, and add positive terms
$$
 \kappa\operatorname{Tr}\big(MX-(\Phi^2)_0\big)^2+
 \xi(\operatorname{Tr}\Phi X-c)^2 .
$$
The first square fixes $X=(\Phi^2)_0/M$. The second fixes $I_3=Mc$. Together with the norm quartic they fix the unordered eigenvalues. For generic distinct eigenvalues the gradients of $I_2,I_3$ in the Cartan plane are independent. The potential Hessian then has positive curvature on both physical neutral directions and on independent fluctuations of $X$. The common gauge orbit supplies the Goldstone directions. This extension has the desired purely magnetic $-2\pi/(g^2r)$ far tail. At sufficiently large orbital quantum number it supports controlled exterior Coulomb levels, $B_n\sim\mu C^2/(2n^2)$ and $r_n\sim n^2/(\mu C)$ for $C=2\pi/g^2$. For example a near-circular $n=10^4$ orbit at the benchmark masses has leading $B\simeq30.6$ MeV, $r\simeq1.12\times10^3$ GeV$^{-1}$ and $v\simeq0.00685$, provided all core and screening lengths are small on this scale. Its ground state would require solving the additional dynamical field. The numerical single-adjoint results below use only $\Phi$; the two-adjoint Lee–Lee calculation uses the commutator potential instead.

## Embedded field equations, scalar charges and masses

In the $ij$ embedding put $\Delta=s_j-s_i$, $x=g\Delta r$, and write the Higgs as $\Delta(h\,\hat r\cdot\mathbf T+qT_\perp)$, with a commuting, unit-normalized $T_\perp$. The orthogonal generator has entries $(1,1,-2)/(2\sqrt3)$ in pair–spectator order. Choose the radial generator to give $(-1,1)/2$ in the ordered pair at infinity. Write $N^2=1+q_\infty^2$, $q_\infty=-\sqrt3 s_{\rm spectator}/\Delta$, $b=\lambda/g^2$. In units $4\pi\Delta/g$ the mass functional is
$$
\int_0^\infty\!dx\left[
u'^2+\frac{(1-u^2)^2}{2x^2}+u^2h^2+
\frac{x^2}2(h'^2+q'^2)+\frac{b x^2}4(h^2+q^2-N^2)^2
\right].
$$
Its Euler equations are $u''=u[(u^2-1)/x^2+h^2]$,
$(x^2h')'=2u^2h+bx^2h(h^2+q^2-N^2)$, and
$(x^2q')'=bx^2q(h^2+q^2-N^2)$. Regularity gives $u(0)=1,h(0)=q'(0)=0$. At infinity $u=0$, $h=1$, $q=q_\infty$. The code uses collocation, an outgoing condition on the modulus and a Coulomb condition on the Cartan angle. The integral includes the exterior magnetic and scalar tail. At zero coupling $u=x/\sinh x$, $h=\coth x-1/x$, $q=q_\infty$. The independently integrated masses differ from their BPS values by at most $1.88\times10^{-10}$ in relative units. The largest sampled absolute profile discrepancy is $1.05\times10^{-8}$. At fixed physical masses and $\eta=1$, the central $q-q_\infty$ is $-0.0457,+0.0661,+0.0451$ respectively for the two constituents and the composite.

Define $R_{1/2}$ by $u(g\Delta R_{1/2})=1/2$. Even the BPS solution gives $m_W R_{1/2}=2.1773$, so the frequently used $1/m_W$ and the measured half-profile radius have different coefficients. $M R_{1/2}=4\pi f (m_W R_{1/2})/g^2$ is about 298 for the light constituent. The prescribed-core Dirac thresholds in Wave 1 are 15–25 in the same dimensionless units, but describe a different Hamiltonian. One GeV$^{-1}$ is $1.97327\times10^{-16}$ m.

Here $\eta=m_H/m_{W,1}$. In the equal-mass column both masses are 1500 GeV. In the asymmetric columns the masses are fixed at 1500 and 10000 GeV by solving for the two gaps at each coupling. The JSON also gives a separate fixed-gap-ratio $20/3$ sweep. The mass ratio equals the gap ratio only when the two factors $f_i$ agree. Every entry in the binding columns uses $B=M_1+M_2-M_{13}$ for the **stationary embedded branch**. Stability against unrestricted fluctuations is a separate question.

| $\eta$ | Equal-mass $B$ (GeV) | Fixed-mass gap ratio | $M_{13}$ (GeV) | $B$ (GeV) | $R_{1/2,1},R_{1/2,2}$ (GeV$^{-1}$) | $C_{12}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 6.6667 | 11500.00 | 0 | .19891, .02984 | 0 |
| .1 | −37.38 | 6.6401 | 11514.37 | −14.37 | .19883, .02971 | 14.06 |
| .3 | −110.22 | 6.5906 | 11542.95 | −42.95 | .19878, .02950 | 15.76 |
| .5 | −179.23 | 6.5455 | 11571.30 | −71.30 | .19878, .02934 | 17.37 |
| 1 | −333.12 | 6.4485 | 11641.16 | −141.16 | .19881, .02904 | 21.10 |
| 2 | −573.99 | 6.3046 | 11775.98 | −275.98 | .19885, .02873 | 27.75 |
| 4 | −894.64 | 6.1351 | 12017.68 | −517.68 | .19888, .02865 | 38.16 |

To obtain the far force, measure $Q_i=\lim_{r\to\infty}gr^2\partial_r\Phi_i$ in the ordered vacuum frame. The scalar source changes the core energy in the background of the other monopole. This yields the attractive sign for like scalar charges, opposite to the sign one would infer from the field-gradient cross term alone. With $(A,B)=2\operatorname{Tr}(AB)$, the physical potential at infinity is $C_{ij}/r$ with
$$
 C_{ij}=\frac{4\pi}{g^2}\big[(H_i,H_j)-(Q_i,Q_j)\big].
$$
At $\lambda=0$ the scalar exchange cancels the magnetic interaction. At positive $\lambda$ only the projection tangent to the vacuum circle survives as a Coulomb scalar charge. Its projections for the two species have opposite signs. The measured $C_{12}$ is positive for both benchmark families. As $\eta\to0^+$ the radial scalar range diverges, so the far-field limit and BPS limit need not commute. Shnir uses the same norm quartic and derives the Maxwell part of the force assuming exponential scalar falloff. The nonzero angular tail in these solutions changes the total force. [Shnir, §§2–3](https://arxiv.org/abs/hep-th/0309210)

There is a weak-breaking prediction for the **sign at contact**. In the exterior matching region the massive radial component has BPS source $p_i=\Delta_i/v$. Replacing its Coulomb propagator by the Yukawa propagator raises an individual monopole mass by $(4\pi/g^2)m_H p_i^2/2$ to leading order in $m_H$. One obtains this self-energy difference from the finite coincident limit of $(1-e^{-m_H r})/r$, including the usual factor $1/2$ for self-interaction. At coincidence the source is $p_1+p_2$. Subtraction thus gives $B\simeq-(4\pi/g^2)m_H p_1p_2$. At $\eta=0.1$ this predicts $-37.15$ and $-14.43$ GeV in the two mass families, compared with $-37.38$ and $-14.37$ GeV from the coupled field equations. At large separation the leading weak-breaking interaction is $(4\pi/g^2)p_1p_2(1-e^{-m_Hr})/r$. The positive sign comes from screening the *attractive like projections* along the vacuum radius.

An independent surface check varies the vacuum along the fixed-norm circle at fixed dimensionful couplings. Differentiating the minimized mass gives $d(Mg/4\pi)/d\ell=(Q,t)$ for unit vacuum tangent $t$ and Cartan arclength $\ell$. At the asymmetric $\eta=1$ vacuum the centered mass derivatives are $+0.997636,-0.655492,+0.430332$. They agree with the integrated scalar charges within $1.1\times10^{-6}$. Doubling the outer radial cutoff and tightening the collocation tolerance changes each mass by less than $8.1\times10^{-10}$ fractionally. This directly tests both the presence and the opposite signs of the scalar sources.

## Separated field configurations

For $(1,1)$ the initial data come from the inverse Nahm transform on $[s_1,s_2]$ and $[s_2,s_3]$. The two rank-one Nahm positions are at $z=\mp d/2$ in units $1/m_{W,1}$. On each interval propagate spinors with $\exp[(s-s_*) (\mathbf x-\mathbf x_i)\cdot\boldsymbol\sigma]$. A jumping spinor of length $\sqrt{2d}$ matches their boundary values and the point component $S$. The kernel of the two matching conditions has dimension three. Its normalized zeroth and first moments give the identity and $\Phi$, respectively. The polar part of neighboring zero-mode overlaps gives the compact link, projected to determinant one after orienting the determinant frame. Separate normalized decaying exponentials keep the calculation conditioned in a large box. For $(0,2)$ the seed is a product of embedded heavy-core links in unitary gauges with outward strings. These seeds supply initial and boundary fields. The minimizers independently vary interior gauge and Higgs degrees of freedom. [Weinberg & Yi, §§4.4, 4.5.4](https://arxiv.org/abs/hep-th/0609055)

The Cartesian code uses all three $SU(3)$ links and a traceless Hermitian site Higgs. Each plaquette contributes $(\ell_k^*/(\ell_i\ell_j))\|1-U_{ij}\|_F^2$, each Higgs edge its squared parallel-transport difference times dual face area over edge length. There are open Dirichlet boundaries and a graded orthogonal mesh. Divergent flux cannot be hidden in a periodic image. The exterior harmonic energy is a surface integral of the Abelian multipole approximation, $\int_{\partial\Omega}\operatorname{Tr} f(-\partial_n f)\,dS$ with $f=\sum_i Q_i/r_i$, applied separately to the magnetic and massless scalar fields. The leading omitted field energy **before** correction is proportional to $1/L$; massive tails, induced multipoles and shifts of the pair's scalar charge limit the corrected accuracy. Magnetic charge is audited by summing the principal plaquette phases of parallel transport between the ordered Higgs eigenlines on enclosing surfaces. The Berry Chern sign is the negative of the physical matrix-flux sign in our link convention.

The meridian solver resolves the continuous azimuthal direction analytically. It uses independent real symmetric traceless matrices $\Phi,Q$ and two $SO(3)$ meridional links. Here $Q$ is the angular connection in the co-rotating basis. Its initial value is the matrix element of the spin generator in the normalized Nahm modes, including the jumping component. The equivariant energy divided by $2\pi$ is
$$
\int d\rho\,dz\left[\rho\operatorname{Tr} F_{\rho z}^2+
\rho\sum_i\|D_i\Phi\|_F^2+
\rho^{-1}\sum_i\|D_iQ\|_F^2+
\rho^{-1}\|[Q,\Phi]\|_F^2+\rho V\right].
$$
Only $i=\rho,z$ are summed. Radial and axial links vary in Cayley coordinates. L-BFGS minimizes the cylindrical Wilson discretization. At the axis, $Q$ is covariantly constant and $[Q,\Phi]=0$. A fixed frame at a pinned crossing leaves the singleton Higgs eigenvalue free and forces the other pair to coincide. The Cartesian solver retracts each pin onto the same degenerate-eigenvalue manifold with its orientation free. The Nahm parameter labels the pinning convention; the measured distance between the degeneracies is given separately. In the asymmetric embedded composite the spectator eigenvalue can coincide with a radial eigenvalue on a shell. Tracking Higgs zeros through that limit would not define a unique moduli coordinate. The independent spherical endpoint uses the exact embedding.

Axisymmetry and reflection symmetry restrict the meridian stationarity problem. The Cartesian calculation provides a separate check. Electroweak multimonopole calculations illustrate why a several-charge axial stationary point alone does not establish stability. Their hypercharge point singularities and energy subtraction do not enter compact $SU(3)$ here. [Gervalle & Volkov, stability](https://arxiv.org/abs/2203.16590) · [Gervalle & Volkov, multimonopoles](https://arxiv.org/abs/2211.04875)

### BPS flatness and finite-volume energy

The table gives $U=(E-M_1-M_2)/(4\pi\Delta_1/g)$ at equal masses. $L$ is the cylinder radius and half-height, and $d$ is in inverse light vector masses. The exterior column is the amount **added** to the numerical interior. The same normalization makes an isolated BPS mass equal to one.

| Meridian mesh | $L$ | $d$ | Exterior energy | Corrected $U$ |
|---|---:|---:|---:|---:|
| $17\times33$ | 10 | 3 | .092207 | .0063734 |
| $33\times65$ | 10 | 3 | .092207 | .0016692 |
| $65\times129$ | 10 | 3 | .092207 | .0004186 |
| $97\times193$ | 14 | 3 | .064830 | .0003019 |
| $33\times65$ | 16 | 3 | .056507 | .0032052 |
| $33\times65$ | 10 | 1 | .089594 | .0017624 |
| $33\times65$ | 14 | 6 | .068088 | .0031689 |

At fixed $L=10,d=3$, doubling the resolution reduces the residual by factors 3.82 and 3.99, consistent with a leading $a^2$ error. Richardson extrapolation of the $33\times65$ and $65\times129$ values at $L=10$ gives $1.73\times10^{-6}$, while the pinned $97\times193$ run at $L=14$ reaches $3.02\times10^{-4}$ directly. At $L=10$ and 16 the products of $L$ and the exterior energies are 0.922 and 0.904. Grading the mesh from a larger box at fixed point count coarsens the core; increasing $L$ alone need not improve the corrected energy.

### Separated non-BPS $(1,1)$ potential curves and 3D cross-checks

For the physical constituent benchmark ($M_1=1500$ GeV, $M_2=10000$ GeV), subtracting the matched-mesh $\eta=0$ BPS discretization baseline isolates the physical interaction energy $U_{(1,1)}(d)=E_{(1,1)}(d)-M_1-M_2$ at each pinned separation. Here $d$ is the Nahm seed parameter in units of $1/m_{W,1}$, $d_{\rm pin}=m_{W,1}r_{\rm pin}$ is the measured axial separation between the ordered eigenvalue crossings, and $U(0)=-B$ is the exact embedded spherical BVP endpoint.

| $\eta$ ($m_H$ in GeV) | $U(0)=-B$ (GeV) | $d$ ($d_{\rm pin}$) | Mesh, $L$ | Relaxed $U_{(1,1)}$ (GeV) | Asymptotic $C_{12}/r_{\rm pin}$ (GeV) |
|---|---:|---|---:|---:|---:|
| $0.1$ ($1.09$) | $+14.37$ | $1.0$ ($1.298$) | $25\times49,\;40$ | $+15.07$ | $+118.44$ |
| | | $4.0$ ($3.974$) | $49\times97,\;40$ | $+12.63$ | $+38.70$ |
| | | $10.0$ ($9.965$) | $25\times49,\;40$ | $+10.96$ | $+15.43$ |
| $0.3$ ($3.28$) | $+42.95$ | $1.0$ ($1.300$) | $25\times49,\;25$ | $+40.69$ | $+132.56$ |
| | | $4.0$ ($4.126$) | $41\times81,\;25$ | $+28.23$ | $+41.76$ |
| | | $10.0$ ($10.017$) | $25\times49,\;25$ | $+18.81$ | $+17.20$ |
| $1.0$ ($10.93$) | $+141.16$ | $0.25$ ($0.697$) | $33\times65,\;18$ | $+116.04$ | $+330.72$ |
| | | $1.0$ ($1.254$) | $25\times49,\;18$ | $+99.03$ | $+183.74$ |
| | | $3.0$ ($3.027$) | $49\times97,\;18$ | $+59.45$ | $+76.15$ |
| | | $7.0$ ($7.048$) | $25\times49,\;18$ | $+36.61$ | $+32.70$ |
| | | $15.0$ ($14.953$) | $25\times49,\;25$ | $+18.56$ | $+15.41$ |
| $2.0$ ($21.84$) | $+275.98$ | $1.0$ ($1.260$) | $25\times49,\;18$ | $+144.02$ | $+240.57$ |
| | | $4.0$ ($3.980$) | $41\times81,\;18$ | $+67.49$ | $+76.15$ |
| | | $10.0$ ($10.043$) | $25\times49,\;18$ | $+35.22$ | $+30.18$ |
| $11.47$ ($125.25$) | $+1010.06$ | $1.0$ ($1.274$) | $25\times49,\;18$ | $+275.76$ | $+464.51$ |
| | | $4.0$ ($4.046$) | $25\times49,\;18$ | $+139.29$ | $+146.31$ |
| | | $10.0$ ($10.045$) | $25\times49,\;18$ | $+67.91$ | $+58.93$ |

Across every single-adjoint coupling tested, $U_{(1,1)}(d)$ remains strictly positive from coincidence out to the repulsive massless-scalar-dominated $C_{12}/r$ tail; at $d\gg (\eta\,1)^{-1}$ the relaxed interaction tracks $C_{12}/r_{\rm pin}$ within finite-box multipole residuals, while inside the radial Higgs screening length $r\lesssim m_H^{-1}$ it saturates smoothly toward $-B>0$. Raising the axis gap floor by two orders of magnitude ($10^{-4}\to 10^{-2}$) at $d=1$ shifts raw energies by only $+0.13$ GeV ($\eta=2$) and $+0.48$ GeV ($m_H=125.25$ GeV). Solving the Taub–NUT radial eigenproblem on Dirichlet boxes $R_{\rm box}\in\{30,90,270\}\text{ GeV}^{-1}$ yields strictly positive continuum-discretization eigenvalues ($E_{1,0}=+0.730,+0.239,+0.079$ GeV at $\eta=1$), confirming the absence of any bound state in the single-adjoint norm-quartic theory.

Unrestricted 3D Cartesian Wilson relaxations independently verify both the repulsive scale and stability against non-axisymmetric perturbations while preserving exact surface Chern numbers:

| Sector & benchmark | Solver & mesh | $L$ | $\eta$ | $d$ ($d_{\rm pin}$) | Noise | Raw $U/(4\pi\Delta_1/g)$ | BPS-subtracted $\Delta U$ (GeV) |
|---|---|---:|---:|---|---:|---:|---:|
| $(1,1)$, $M_1=M_2=1500$ | 2D meridian $65\times129$ | $10$ | $0.3$ | $3.0$ ($3.109$) | $0$ | $+.053603$ | $+78.16$ |
| $(1,1)$, $M_1=M_2=1500$ | 3D Wilson $21^3$ | $10$ | $0.0$ | $3.0$ ($3.313$) | $0$ | $+.015411$ | $0$ (ref) |
| $(1,1)$, $M_1=M_2=1500$ | 3D Wilson $21^3$ | $10$ | $0.3$ | $3.0$ ($3.313$) | $0$ | $+.070715$ | $+81.28$ |
| $(1,1)$, $M_1=M_2=1500$ | 3D Wilson $25^3$ | $10$ | $0.0$ | $3.0$ ($2.774$) | $.001$ | $+.009754$ | — |
| $(1,1)$, $M_1=M_2=1500$ | 3D Wilson $17^3$ | $10$ | $0.3$ | $3.0$ ($2.774$) | $.002$ | $+.079769$ | — |

At equal masses and $\eta=0.3,d=3$, the BPS-subtracted $21^3$ Cartesian interaction ($+81.28$ GeV) agrees with the $65\times129$ meridian result ($+78.16$ GeV) within $4\%$. Seeding random traceless-Hermitian interior Higgs noise (`0.001`–`0.002`) breaks axial and reflection symmetry initially; monotone preconditioned relaxation lowers the total lattice energy ($\Delta E=-0.64$ and $-2.61$ in lattice units) without escaping the $(-1,0,1)$ topological sector or uncovering any lower-energy non-axisymmetric bound branch.

### Two identical heavy monopoles

A second scalar in the BPS commutator model gives an exact test of the proposed charge-two binding mechanism. For two copies of the **same root**, their two Higgs central-charge vectors are parallel even if the Cartan vacua are misaligned for *different* roots. Rotate the two scalar fields so that only one has a gap in the active $SU(2)$ block. The other is a constant commuting spectator. An embedded charge-two Bogomolny solution then saturates the bound $E\geq |2\mathbf Z_2|=2M_2$, as do two arbitrarily separated copies. The static binding is exactly zero, and there is no purely magnetic scalar level below threshold in this limit. This argument applies to every relative tilt of the specified pair of vevs. A separate attractive field with a different coupling would define another theory. Calling $m_H/m_W<1$ “Type I” does not by itself supply that coupling or a bound magnucleus.

Away from the BPS limit ($\eta>0$) in the single-adjoint model, two identical $(0,1)$ heavy monopoles experience strong magnetic repulsion $(H_2,H_2)=+1$ only partially offset by like-charge Cartan-angle scalar attraction $-(Q_2,Q_2)<0$, leaving a strictly repulsive asymptotic tail $C_{22}=(1-2Q_2^2)/\alpha>0$ ($C_{22}=+86.67,+84.73,+78.16,+69.20,+26.86$ at $\eta=0.1,0.3,1,2,11.47$, and $+137.04$ once all neutral scalars are gapped). Full 3D Wilson relaxations in the $(0,2)$ sector confirm positive excess energy above $2M_2$ across both equal-gap and $M_2=10\text{ TeV}$ benchmarks:

| $(0,2)$ benchmark | 3D mesh, $L$ | $\eta$ | $d$ ($d_{\rm pin}$) | Noise | Surface Chern | Raw $U/(4\pi\Delta_1/g)$ | Raw $U$ (GeV) |
|---|---|---:|---|---:|---|---:|---:|
| Equal-gap ($1.5+1.5$ TeV) | $21^3,\;11.0$ | $0.3$ | $5.0$ ($4.497$) | $0$ | $(0,-2,+2)$ | $+.048566$ | $+71.38$ |
| Heavy ($10+10$ TeV, ratio $6.45$) | $19^3,\;1.75$ | $0.0$ | $0.78$ ($0.769$) | $.001$ | $(0,-2,+2)$ | $+.206238$ | $+309.36$ |
| Heavy ($10+10$ TeV, ratio $6.45$) | $19^3,\;1.75$ | $1.0$ | $0.78$ ($0.769$) | $.001$ | $(0,-2,+2)$ | $+.462398$ | $+692.26$ |
| Heavy ($10+10$ TeV, ratio $6.45$) | $19^3,\;2.25$ | $0.0$ | $1.25$ ($1.145$) | $.001$ | $(0,-2,+2)$ | $+.268954$ | $+403.43$ |
| Heavy ($10+10$ TeV, ratio $6.45$) | $19^3,\;2.25$ | $1.0$ | $1.25$ ($1.145$) | $.001$ | $(0,-2,+2)$ | $+.741078$ | $+1109.48$ |

On the $19^3$ heavy-core grids ($d_{\rm pin}m_{W,2}\simeq 4.96$ and $7.38$), the $\eta=0$ rows measure the narrow-core lattice baseline while the $\eta=1$ rows sit $+383$ to $+706$ GeV higher still (reflecting both inter-monopole repulsion and finite-box radial-Higgs screening when $m_H L\sim 2$), with exact $(0,-2,+2)$ topological charge and monotone energy descent under non-axisymmetric perturbations. Neither $(1,1)$ nor $(0,2)$ binds in the single-adjoint norm-quartic theory; binding $(1,1)$ into magnetic hydrogen requires lifting the Cartan-angle Goldstone mode while keeping $(0,2)$ magnetically repulsive.

## Relative BPS dynamics and its quantum spectrum

For $M_1=1500$ and $M_2=10000$ GeV set $\mu=M_1M_2/(M_1+M_2)$, $r_0=2\pi/(g^2\mu)>0$, $F=1+r_0/r$. The metric with the overall mass stripped off is $F\,d\mathbf r^2+r_0^2 F^{-1}(d\psi+\cos\theta\,d\phi)^2$ with $\psi$ of period $4\pi$. The velocity interaction follows directly from $L_{\rm kin}=\mu\,ds^2/(2dt^2)$. At fixed momentum $s$ the Routhian contains the monopole connection and the effective energy $s^2 F/(2\mu r_0^2)$. The exact positive-mass Taub–NUT result concerns two **distinct** BPS monopoles. Identical BPS monopoles have Atiyah–Hitchin relative geometry. [Lee, Weinberg & Yi, §§5–6](https://arxiv.org/abs/hep-th/9602167) · [Gibbons & Manton](https://doi.org/10.1016/0550-3213(86)90624-3) · [Weinberg & Yi, §§5.3, 7.2](https://arxiv.org/abs/hep-th/0609055)

With $\boldsymbol\pi=-i\nabla-s\mathbf w$, the scalar Hamiltonian is $\boldsymbol\pi^2/(2\mu F)+s^2 F/(2\mu r_0^2)+U$. The factor $F$ in the fiber energy follows by inverting the fiber metric. Placing $s^2/r_0^2$ beside $\boldsymbol\pi^2$ inside the $1/F$ prefactor gives a different dyon spectrum. The radial scalar product is $\int F r^2 R^*R\,dr$. For $\rho=2\sqrt{r_0r}$ the metric approaches $d\rho^2+\rho^2 d\Omega_3^2$ with the unit round three-sphere. The embedded coincident monopole is a regular point. A literal potential $-C/r$ becomes **$-4Cr_0/\rho^2$**. In four dimensions the $s$-wave Hardy threshold is $2\mu(4Cr_0)=1$. Continuing the magnetic Coulomb tail to the origin at $C=\mu r_0$ would cross that threshold by orders of magnitude. Smooth moduli geometry requires a physically regular potential at coincidence to cure this particular collapse. Numerically $\mu=1304.35$ GeV, $r_0=0.05253$ GeV$^{-1}$ and $1/(\mu r_0^2)=0.2778$ GeV. A point-Coulomb estimate using $C=68.52$ would put $r_B/r_0=1/C^2=2.13\times10^{-4}$, far inside the physical cores. Although $C/r_0=\mu$, this is the magnitude of the extrapolated potential at a particular radius. The small-$r$ inertia grows as $68.52/r$. The factor multiplying a multiplicative potential never disappears under a change of coordinates.

### Misaligned second adjoint

The renormalizable two-adjoint BPS-limit theory adds $\operatorname{Tr}(D\Phi_2)^2$ and a positive commutator potential $-g^2\operatorname{Tr}[\Phi_1,\Phi_2]^2$. The asymptotic scalars commute, with different Cartan directions. For small relative tilt, removing the common rotation gives $U=a^2/(2\mu r_0^2F)$. Matching the asymptotic energy to the expansion of the two separate central charges gives $a=\mu r_0|\delta_1-\delta_2|$ where $\delta_i=\Delta s_i^{(2)}/\Delta s_i^{(1)}$. We choose $M_1\delta_1+M_2\delta_2=0$. This specifies the secondary vev up to its trace, fixed to zero. [Lee & Lee, Eqs. 1–3, 24–32, 48](https://arxiv.org/abs/hep-th/0005056) · [Weinberg & Yi, §7.2](https://arxiv.org/abs/hep-th/0609055)

Use $x=r/r_0$, $u=rR$, $\epsilon=E\mu r_0^2$. Subtracting the continuum gives the generalized eigenproblem
$$
\tfrac12[-u''+j(j+1)u/x^2+(s^2-a^2)u/x]
=(\epsilon-\epsilon_\infty)(1+1/x)u,\qquad \epsilon_\infty=(a^2+s^2)/2 .
$$
The square-integrable Coulomb solution has $\kappa=\sqrt{n^2-s^2+a^2}-n$, $\epsilon_\infty-\epsilon_n=\kappa^2/2$, for $n=|s|+1,|s|+2,\ldots$, $|s|<a$. This is Eq. 48 in a numerically stable form. Each level has multiplicity $n^2-s^2$. Independently, a 48-function Laguerre Galerkin diagonalization with one basis length per angular channel recovers the first three radial levels in each channel tested. Across $a=0.05$ to $50$ and $s=0,1/2,1$ where allowed, the largest relative **binding** error is $1.12\times10^{-12}$. The JSON contains every eigenvalue and degeneracy.

For $s=0$, weak tilt gives $B_n\sim a^4/(8\mu r_0^2 n^2)$. At large $a$ and fixed $n$, adjacent principal levels approach spacing $a/(\mu r_0^2)$ from the four-dimensional oscillator near the nut. The dual scale $1/(\mu r_0^2)=4\alpha_e^2\mu$ sets the unit of energy. The dimensionless depth of a potential still matters.

| Desired ground binding | $a$ | Secondary eigenvalue gaps (GeV) | Relative slope | Ground rms separation (GeV$^{-1}$) |
|---|---:|---:|---:|---:|
| 1 MeV | 0.42058 | $+0.19294,-0.19294$ | 0.00614 | 1.0512 |
| 1 GeV | 3.54466 | $+1.62608,-1.62608$ | 0.05173 | 0.02704 |
| 300 GeV | 47.46063 | $+21.7721,-21.7721$ | 0.69267 | 0.001399 |

The last row is an inversion of the low-energy Hamiltonian at a relative slope of order unity. It does not establish a 300 GeV bound state of the full field theory. Even in the first two rows radiation and relativistic corrections lie outside the scalar Laplace–Beltrami calculation.

### Photon widths in the two-Higgs benchmark

The visible magnetic-charge dipole is $g_{\rm vis}\mathbf r$ for the neutral pair. In the center-of-mass coordinates the hidden dipole has effective charge $(2\pi/g)(M_2-M_1)/(M_1+M_2)$. For a purely magnetic scalar pair the ordinary electric-charge dipole vanishes. For a fixed magnetic sublevel the leading dual electric-dipole formula is $\Gamma_{2p\to1s}=4\alpha_{\rm dip}\omega^3 |\langle R_{1s}|r|R_{2p}\rangle|^2/9$, using the physical Taub–NUT measure. The $2s$ single dipole transition to $1s$ vanishes by angular momentum. The following partial lifetimes combine the two massless photon channels. Additional massless scalar radiation, finite-size emission operators and higher terms in the moduli approximation require independent treatment.

| Ground binding | Photon energy (GeV) | Visible width (GeV) | Hidden width (GeV) | Photon-channel lifetime (s) |
|---|---:|---:|---:|---:|
| 1 MeV | .0007342 | $1.17\times10^{-8}$ | $2.12\times10^{-9}$ | $4.78\times10^{-17}$ |
| 1 GeV | .4048 | .002047 | .000373 | $2.72\times10^{-22}$ |
| 300 GeV | 12.37 | .1693 | .03082 | $3.29\times10^{-24}$ |

For the ground state let $k=\sqrt{2B\mu r_0^2}$. Hellmann–Feynman differentiation of the exact eigenvalue gives $\langle T\rangle=B/(1+k)$. The metric rms speeds $\sqrt{2\langle T\rangle/\mu}$ are 0.00119, 0.0204 and 0.0984, respectively. Both small velocity and small relative Higgs tilt enter the derivation. At 300 GeV the short photon wavelength also resolves the scale $1/m_{W,1}$, making the dipole estimate formal.
