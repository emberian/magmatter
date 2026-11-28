# Distinct SU(3) monopoles and the spectrum of their relative motion

## Charges and the choice of vacuum

Take Hermitian generators with $2\operatorname{Tr}T_aT_b=\delta_{ab}$, $D=\partial-ig[A,\cdot]$, and canonical kinetic terms $-\tfrac12\operatorname{Tr} F^2+\operatorname{Tr}(D\Phi)^2$. The static energy is $\int\operatorname{Tr}(B^2+(D\Phi)^2)+V$. The exact homotopy sequence gives $\pi_2(G/H)=\ker[\pi_1(H)\to\pi_1(G)]$ since $\pi_2(G)=0$. For either simply connected group in the question, this kernel is all of $\pi_1(H)$. A single unbroken circle in $SU(2)_A\times SU(2)_B$ conserves a single integer. A pair with zero net winding can continuously unwind. This topological statement alone gives no decay rate. The maximal torus of $SU(3)$ has two winding numbers. Fix the vacuum at spatial infinity throughout.

Write $H_1=\operatorname{diag}(1,-1,0)/2$, $H_2=\operatorname{diag}(0,1,-1)/2$. The integral co-roots are $2H_i$. In the sign convention of the question the flux matrix is $4\pi H_i/g$. For increasing eigenvalues of $\Phi_\infty$, these charges saturate the bound with $B=-D\Phi$. Reversing the magnetic orientation of both species gives the other Bogomolny sign. In the orthonormal basis $T_{\rm EM}=\operatorname{diag}(1,-2,1)/(2\sqrt3)$, $T_D=\operatorname{diag}(1,0,-1)/2$, projecting with $2\operatorname{Tr}$ gives

| Sector | Visible flux in $4\pi/g$ | Hidden flux in $4\pi/g$ | BPS mass in $4\pi/g$ |
|---|---:|---:|---:|
| $(1,0)$ | $+\sqrt3/2$ | $1/2$ | $s_2-s_1$ |
| $(0,1)$ | $-\sqrt3/2$ | $1/2$ | $s_3-s_2$ |
| $(1,1)$ | $0$ | $1$ | $s_3-s_1$ |

Ordinary radiation cannot carry away the winding $(1,1)$. Dissociation into two monopoles conserves it. Their Maxwell potential has coefficient $(4\pi/g^2)(-3/4+1/4)=-2\pi/g^2$. Higgsing the hidden circle screens its local photon contribution and attaches flux tubes to hidden magnetic charge. A visible coefficient $-3\pi/g^2$ alone therefore omits an energy that depends on the string configuration.

An electric weight $w$ couples with $g w(T_{\rm EM})$. For fundamental matter the smallest nonzero visible component is $g/(2\sqrt3)$, and for the charged gauge bosons it is $\sqrt3 g/2$. The full electric–magnetic pairing includes hidden charge. For example the first fundamental color has charges $g(1/(2\sqrt3),1/2)$ and the pairing with species 1 is $2\pi$. The periods of the two displayed generators give a nontrivial lattice of identifications on the torus. Identifying an observed charge $e$ requires specifying its weight. We use $g^2/(4\pi)=1/137.035999084$ for the requested coupling benchmark. Its identification with measured electromagnetism requires a matter embedding. These bosonic solitons have no postulated constituent spin.

## What a renormalizable single adjoint can do

Let $I_k=\operatorname{Tr}\Phi^k$. Cayley–Hamilton gives $I_4=I_2^2/2$ for a traceless Hermitian $3\times3$ matrix. The general invariant polynomial through degree four is $c+bI_2+dI_3+fI_2^2$. Each vacuum eigenvalue must solve the same quadratic $3d s_i^2+(2b+4f I_2)s_i=C$, from constrained stationarity. Three distinct eigenvalues force both coefficients to vanish. The resulting potential fixes the norm, leaving the angle in the Cartan plane flat. Equivalently $(I_3-c_3)^2$ would lift that angle at the cost of a dimension-six operator. The requested unique generic vacuum with two massive neutral scalars and its pure-Maxwell asymptote cannot follow from a classical renormalizable single adjoint.

We choose $V=\lambda(2I_2-v^2)^2/4$ with $v^2=2\sum s_i^2$. A specified asymptotic vacuum on this manifold gives the two co-root charges above. There is one massive neutral mode $m_H=\sqrt{2\lambda}\,v$ and one massless neutral mode. Angle-dependent scalar forces survive at infinity. Allowing the boundary vacuum to change to a Weyl wall would change the boundary-value problem.

## Relative BPS dynamics and its quantum spectrum

For $M_1=1500$ and $M_2=10000$ GeV set $\mu=M_1M_2/(M_1+M_2)$, $r_0=2\pi/(g^2\mu)>0$, $F=1+r_0/r$. The metric with the overall mass stripped off is $F\,d\mathbf r^2+r_0^2 F^{-1}(d\psi+\cos\theta\,d\phi)^2$ with $\psi$ of period $4\pi$. The velocity interaction follows directly from $L_{\rm kin}=\mu\,ds^2/(2dt^2)$. At fixed momentum $s$ the Routhian contains the monopole connection and the effective energy $s^2 F/(2\mu r_0^2)$. The exact positive-mass Taub–NUT result concerns two **distinct** BPS monopoles. Identical BPS monopoles have Atiyah–Hitchin relative geometry. [Lee, Weinberg & Yi, §§5–6](https://arxiv.org/abs/hep-th/9602167) · [Gibbons & Manton](https://doi.org/10.1016/0550-3213(86)90624-0) · [Weinberg & Yi, §§5.3, 7.2](https://arxiv.org/abs/hep-th/0609055)

With $\boldsymbol\pi=-i\nabla-s\mathbf w$, the scalar Hamiltonian is $\boldsymbol\pi^2/(2\mu F)+s^2 F/(2\mu r_0^2)+U$. The factor $F$ in the fiber energy follows by inverting the fiber metric. Placing $s^2/r_0^2$ beside $\boldsymbol\pi^2$ inside the $1/F$ prefactor gives a different dyon spectrum. The radial scalar product is $\int F r^2 R^*R\,dr$. For $\rho=2\sqrt{r_0r}$ the metric approaches $d\rho^2+\rho^2 d\Omega_3^2$ with the unit round three-sphere. The embedded coincident monopole is a regular point. A literal potential $-C/r$ becomes **$-4Cr_0/\rho^2$**. In four dimensions the $s$-wave Hardy threshold is $2\mu(4Cr_0)=1$. Continuing the magnetic Coulomb tail to the origin at $C=\mu r_0$ would cross that threshold by orders of magnitude. Smooth moduli geometry requires a physically regular potential at coincidence to cure this particular collapse.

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
