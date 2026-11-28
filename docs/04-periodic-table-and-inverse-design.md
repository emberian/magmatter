# Finite-core magatoms and exterior binding

The calculations use point spin-1/2 magtrons in the field of prescribed, clamped nuclei. Lengths are in $\hbar/(m_1 c)$, total one-particle energies in $m_1c^2$, and the spectral gap is $(-1,1)$. A probability outside the core measures an orbital of this Hamiltonian. It does not by itself measure a bond. The molecular results below also require an independently calculated two-centre potential.

## One particle and the lower continuum

Put $A=Z_m\alpha$. Outside the core $V=-A/r$. Inside a ball $V=-A(3-r^2/R^2)/(2R)$, and inside a shell $V=-A/R$. With spinor $(P\Omega_{\kappa m},iQ\Omega_{-\kappa m})^T/r$, the radial equation and normalization are

$$
 \begin{pmatrix}1+V& -\partial_r+\kappa/r\\
 \partial_r+\kappa/r&-1+V\end{pmatrix}
 \binom{P}{Q}=\epsilon\binom{P}{Q},\qquad
 \int_0^\infty(P^2+Q^2)\,dr=1 .
$$

The large component has $\ell=\kappa$ for positive $\kappa$, and $\ell=-\kappa-1$ otherwise. We use $n_r$ for its radial node count, $n_{\rm prin}=n_r+\ell+1$, and $j=|\kappa|-1/2$. In the gap, eliminating $Q$ gives a Hermitian Schur complement

$$
 S_\kappa(\epsilon)=1+V-\epsilon+
 D_\kappa^\dagger(1+\epsilon-V)^{-1}D_\kappa,\qquad D_\kappa=\partial_r+\kappa/r .
$$

Its quadratic form decreases strictly with $\epsilon$. Its negative inertia counts electronic branches below a trial energy, including branches that have already dived at $-1$. This lets the solver follow the original 1s through the threshold without assigning the next gap root to it. The exterior quadrature starts exactly at $R$ and integrates both spinor components. A finite box discretizes the continuum. Once 1s dives, its gap energy is undefined; computing its complex resonance energy requires an outgoing-wave problem.

For the independent 1s calculation set $P=ru$. Piecewise-linear elements with a discontinuous derivative give $Q=ru'/(1+\epsilon-V)$. The two meshes have 160 and 320 cells on either side of $R$. On the 270 requested bare nuclei the binary classification also has an analytic check. If $D_0=-V(0)<2$, then $S_{-1}(-1)\ge 2-D_0>0$. In the opposite direction take $u=j_0(\pi r/bR)$ for $r<bR$, zero outside, and put $D_b=-V(bR)$. Its normalized threshold form satisfies

$$
 \langle S_{-1}(-1)\rangle \le 2-D_b+\frac{\pi^2}{D_b(bR)^2}.
$$

A negative right side proves that 1s has crossed the edge. One of these inequalities settles every entry in the six-family bare table.

| Core | $R(Z)$ | First bare 1s dive |
|---|---|---:|
| Ball | $30Z^{1/3}$ | 2 |
| Shell | $18Z^{1/3}$ | 2 |
| Ball | $137.036Z^{1/3}$ | 13 |
| Ball | $30Z$ | None at any $Z$ |
| Shell | $18Z$ | None at any $Z$ |
| Ball | $137.036Z$ | None at any $Z$ |

In the linear families $D_0$ is independent of $Z$. In the drop families the potential deepens pointwise with $Z$, so bare diving persists after the first crossing. The neutral Fock operator contains direct and nonlocal exchange terms and needs its own branch calculation.

As an independent normalization and sign test, Godunov, Machet and Vysotsky tabulated the 1s energy of a shell with $R=0.031$. With 1,600 linear elements per region we obtain $-0.295919,-0.663893,-0.883071,-0.977544$ at $Z=160,170,175,177$, respectively. The published values are $-0.296,-0.664,-0.883,-0.978$. The largest difference is below half a unit of their last printed decimal. [Godunov et al., Table I](https://arxiv.org/abs/1707.07497)

At the shell threshold the regular interior large component is proportional to $\sin(kr)$, with $t=kR=\sqrt{A(A-2R)}$. The exterior decaying component is proportional to $K_\nu(\sqrt{8Ar})$, with $\nu=2\sqrt{1-A^2}$. At $x=\sqrt{8AR}$ the matching determinant, divided by $t$, is
$$
 K_\nu(x)\cos t-\tfrac{x}{2}K'_\nu(x)\,\mathrm{sinc}(t).
$$
Arb evaluates both endpoint signs with ball arithmetic on the first interior branch, $0<t<\pi$. At $A=34.2589998$ the root lies between 17.016434368044237 and 17.016434368061010. At two, four and nine times this coupling the roots are 34.1974052325, 68.4854211632 and 154.1504120582. The last value places the color-singlet coupling above the bare shell diving threshold at $R=137.036$.

## Interior shell structure and the Coulomb tail

For a ball let $\omega=\sqrt{A/R^3}$, $V_0=-3A/(2R)$ and $s=2n_r+\ell+3/2$. The coefficient of the local kinetic term in the eliminated equation corresponds to $m_{\rm eff}(r)=(1+\epsilon-V(r))/2$. A constant vector offset drops out of the local dispersion relation once the energy is measured from $V_0$. For a buried level, a Foldy–Wouthuysen expansion through order $\omega^2$ gives

$$
 \epsilon=1+V_0+s\omega-\frac{\langle p^4\rangle}{8}
 +\frac{3\omega^2}{8}+\frac{(-\kappa-1)\omega^2}{4}
 +\langle V_{\rm core}-V_{\rm oscillator}\rangle_{r>R}+\cdots ,
$$
$$
 \langle p^4\rangle=\omega^2\big[s^2+(n_r+1)(n_r+\ell+3/2)+n_r(n_r+\ell+1/2)\big] .
$$

The terms are mass–velocity, Darwin, spin–orbit and the change from the oscillator to the Coulomb tail evaluated in the oscillator state. The predicted splitting $\epsilon_{+\ell}-\epsilon_{-\ell-1}=-(2\ell+1)\omega^2/4$ has a definite sign. A shell has a flat interior and finite surface penetration. Its hard-wall reference uses the zeros of $j_\ell$. Far outside either profile, the Coulomb principal variable $\nu=A\epsilon/\sqrt{1-\epsilon^2}$ gives $1-\epsilon\sim A^2/(2\nu^2)$. For a circular point-Coulomb state with $n=|\kappa|>A$, the exact energy is $\sqrt{1-(A/n)^2}$. The core perturbation becomes small as the circular density moves outside $R$.

### Level energies

Each entry is $\epsilon/m_1$. All seven cores have 21 states through $N_{\rm osc}=5$. The machine-readable table gives both radial moments, exterior probability and binding in GeV for each level. It also contains the radial and circular tail states.

| $N_{\rm osc}$ | Level | ball 30 | ball 60 | ball 100 | ball 137.036 | shell 18 | shell 36 | shell 137.036 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | $1s_{1/2}$ | -0.6596362 | 0.1624011 | 0.4948915 | 0.6304718 | -0.8913504 | 0.0514893 | 0.7502313 |
| 1 | $2p_{3/2}$ | -0.6244841 | 0.1749358 | 0.5007318 | 0.6341155 | -0.8790231 | 0.0547478 | 0.7504730 |
| 1 | $2p_{1/2}$ | -0.6253760 | 0.1748196 | 0.5007064 | 0.6341055 | -0.8791149 | 0.0547414 | 0.7504730 |
| 2 | $3d_{5/2}$ | -0.5896348 | 0.1874315 | 0.5065636 | 0.6377558 | -0.8636701 | 0.0588428 | 0.7507779 |
| 2 | $3d_{3/2}$ | -0.5910844 | 0.1872396 | 0.5065214 | 0.6377394 | -0.8639139 | 0.0588254 | 0.7507779 |
| 2 | $2s_{1/2}$ | -0.5906391 | 0.1872977 | 0.5065341 | 0.6377443 | -0.8566079 | 0.0607821 | 0.7509242 |
| 3 | $4f_{7/2}$ | -0.5550805 | 0.1998886 | 0.5123869 | 0.6413929 | -0.8455579 | 0.0637257 | 0.7511432 |
| 3 | $4f_{5/2}$ | -0.5570603 | 0.1996224 | 0.5123281 | 0.6413699 | -0.8460416 | 0.0636903 | 0.7511430 |
| 3 | $3p_{3/2}$ | -0.5563318 | 0.1997185 | 0.5123492 | 0.6413781 | -0.8336344 | 0.0670539 | 0.7513961 |
| 3 | $3p_{1/2}$ | -0.5571822 | 0.1996044 | 0.5123240 | 0.6413683 | -0.8338832 | 0.0670355 | 0.7513960 |
| 4 | $5g_{9/2}$ | -0.5208136 | 0.2123074 | 0.5182018 | 0.6450267 | -0.8249120 | 0.0693599 | 0.7515667 |
| 4 | $5g_{7/2}$ | -0.5232976 | 0.2119683 | 0.5181266 | 0.6449972 | -0.8257295 | 0.0692984 | 0.7515664 |
| 4 | $4d_{5/2}$ | -0.5222962 | 0.2121019 | 0.5181560 | 0.6450087 | -0.8081099 | 0.0741416 | 0.7519335 |
| 4 | $4d_{3/2}$ | -0.5236807 | 0.2119134 | 0.5181142 | 0.6449923 | -0.8086564 | 0.0740998 | 0.7519333 |
| 4 | $3s_{1/2}$ | -0.5232505 | 0.2119707 | 0.5181268 | 0.6449973 | -0.8019282 | 0.0759634 | 0.7520753 |
| 5 | $6h_{11/2}$ | -0.4868266 | 0.2246883 | 0.5240084 | 0.6486572 | -0.8019356 | 0.0757146 | 0.7520472 |
| 5 | $6h_{9/2}$ | -0.4897904 | 0.2242776 | 0.5239168 | 0.6486212 | -0.8031819 | 0.0756177 | 0.7520467 |
| 5 | $5f_{7/2}$ | -0.4885262 | 0.2244482 | 0.5239545 | 0.6486360 | -0.7803272 | 0.0819976 | 0.7525345 |
| 5 | $5f_{5/2}$ | -0.4904198 | 0.2241866 | 0.5238962 | 0.6486131 | -0.7812760 | 0.0819224 | 0.7525340 |
| 5 | $4p_{3/2}$ | -0.4897153 | 0.2242815 | 0.5239172 | 0.6486213 | -0.7702150 | 0.0850468 | 0.7527748 |
| 5 | $4p_{1/2}$ | -0.4905287 | 0.2241693 | 0.5238922 | 0.6486115 | -0.7706522 | 0.0850118 | 0.7527746 |

The maximum changes under refinement of all 147 low levels are $1.94\times10^{-12}$ in energy and $6.41\times10^{-11}$ in exterior probability. For the sampled high states they reach $2.84\times10^{-8}$ and $1.46\times10^{-6}$. The spectral method evaluates the inertia on large-component Lobatto nodes and small-component Gauss nodes. The refinement changes polynomial order, spacing and outer radius. Independent two-sided shooting integrates the 1s norm in separate intervals on either side of the surface.

| Profile | $R$ | $P_{1s}(r>R)$ | First $n_r$ with $P_s>0.1$ | First $n_r$ with $P_s>0.5$ | $P_s$ at $n_r=256$ | $\langle r\rangle/R$ at $n_r=256$ |
|---|---:|---:|---:|---:|---:|---:|
| ball | 30 | 6.13396e-13 | 9 | 15 | 0.999287 | 96.209 |
| ball | 60 | 6.92152e-19 | 12 | 19 | 0.998553 | 51.365 |
| ball | 100 | 1.06366e-24 | 16 | 24 | 0.997475 | 32.485 |
| ball | 137.036 | 4.4988e-29 | 18 | 27 | 0.996361 | 24.561 |
| shell | 18 | 0.0120591 | 3 | 10 | 0.999570 | 157.767 |
| shell | 36 | 0.00636835 | 4 | 13 | 0.999150 | 84.137 |
| shell | 137.036 | 0.00181185 | 7 | 22 | 0.996244 | 25.578 |

At $R=30$ the ball 1s has $P_{\rm ext}=6.13396345\times10^{-13}$ by shooting and $6.13396347\times10^{-13}$ by spectral elements. The table in §2.3 of the Wave 1 synthesis gives $2.17\times10^{-11}$ for this entry. At $R=30,60,100$ the measured $2p_{1/2}-2p_{3/2}$ splittings are $-1.33777,-0.174311,-0.038123$ GeV. The oscillator expansion predicts $-1.42746,-0.178432,-0.038541$ GeV. Its worst level errors through oscillator shell five are 1.495, 0.0718 and 0.00739 GeV, respectively.

The sign matters for the proposed nuclear magic numbers. At $R=30$ the $4f_{5/2}$ level lies **2.970 GeV below** $4f_{7/2}$. The attractive time-like vector ball lowers the $j=\ell-1/2$ partner. The nuclear shell model that explains the closure at 28 lowers the aligned $j=\ell+1/2$ partner instead. Any 28, 50 or 82 closure in the neutral calculations therefore needs its own energetic evidence. [M. Goeppert Mayer, *Nuclear Configurations in the Spin-Orbit Coupling Model*](https://doi.org/10.1103/PhysRev.78.16)

The Rydberg sequence continues beyond the numerical cutoff. For the circular trial state let $n=|\kappa|$, $\gamma=\sqrt{n^2-A^2}$ and $\lambda=A/n$. The point-Coulomb radial probability has density proportional to $r^{2\gamma}e^{-2\lambda r}$. The bounded core differs from the point potential by at most $A/r$ on $r<R$ and agrees outside. The spectral theorem then bounds the distance of the point eigenvalue to the finite-core spectrum by the residual norm

$$
2A\lambda\sqrt{\frac{\mathrm P(2\gamma-1,2\lambda R)}{(2\gamma)(2\gamma-1)}} ,
$$

where $\mathrm P$ is the regularized lower incomplete gamma function. Once this bound is smaller than the distance to the continuum, there must be a discrete finite-core level in the resulting interval. At $R=137.036$ and $n=65{,}536$ the point binding is 0.204951 MeV and the distance bound is below $10^{-362226}m_1$. This establishes arbitrarily shallow discrete states in distinct angular channels. The large exterior moments quoted for this analytic limit belong to the trial spinor.

## Spherical configuration-average Dirac–Hartree–Fock

For subshell $a$ write $g_a=2|\kappa_a|$, occupation $q_a$, and $d_{ab}=P_aP_b+Q_aQ_b$. For unit-normalized radial functions, the Coulomb direct and exchange integrals per magnetic-sublevel average are

$$
 J_{ab}=\alpha\iint \frac{d_{aa}(r)d_{bb}(s)}{r_>}\,dr\,ds,\qquad
 K_{ab}=\alpha\sum_{k} \begin{pmatrix}j_a&k&j_b\\1/2&0&-1/2\end{pmatrix}^{\!2}
 \iint d_{ab}(r)d_{ab}(s)\frac{r_<^k}{r_>^{k+1}}\,dr\,ds .
$$

The exchange sum obeys $|j_a-j_b|\le k\le j_a+j_b$ and even $\ell_a+\ell_b+k$. In an average over determinants with exact subshell occupations, distinct subshells have weight $w_{ab}=q_aq_b$; the same subshell has $w_{aa}=g_a q_a(q_a-1)/(g_a-1)$. Including rest energies,

$$
 E_{\rm DC}=\sum_a q_a\langle a|h_D|a\rangle+
 \tfrac12\sum_{ab}w_{ab}(J_{ab}-K_{ab}).
$$

These weights follow from sampling occupied magnetic substates without replacement. In particular, the one-particle state has zero interaction energy. The continuum ionization reference includes a free magtron at rest. With $B_N=E_{\rm DC}(N)-N$, $I_1=B_{N-1}-B_N$, whereas the frozen-orbital estimate is $1-\epsilon_{\rm HOMO}$. An open subshell has unoccupied magnetic substates at its own spherical orbital energy. A gap to the **next empty subshell** is separately meaningful.

The static magnetic operators are $G=-\alpha\,\boldsymbol\alpha_1\cdot\boldsymbol\alpha_2/r_{12}$ and
$$
 B=-\frac{\alpha}{2r_{12}}\big[\boldsymbol\alpha_1\cdot\boldsymbol\alpha_2+
 (\boldsymbol\alpha_1\cdot\hat{\mathbf r}_{12})(\boldsymbol\alpha_2\cdot\hat{\mathbf r}_{12})\big].
$$
Each shift is evaluated on the Dirac–Coulomb orbitals. The full Breit shift already includes Gaunt. Spherical averaging cancels the direct current. For exchange the transition current is proportional to $i[P_aQ_b\Omega_{\kappa_a}^\dagger\boldsymbol\sigma\Omega_{-\kappa_b}-Q_aP_b\Omega_{-\kappa_a}^\dagger\boldsymbol\sigma\Omega_{\kappa_b}]/r^2$. Expanding its spin-angular matrix elements yields finite Slater sums. Two integrations by parts express the longitudinal correction using the multipoles of $|\mathbf r-\mathbf s|$,
$$
 M_k=-\frac{r_<^k r_>^{1-k}}{2k-1}+\frac{r_<^{k+2}r_>^{-k-1}}{2k+3}.
$$

On frozen kinetic-balanced Gaussian spinors, the $s^2p^6d^{10}$ test gives Gaunt 6.3884598234 and full Breit 4.9866506278 Hartree with independent libcint integrals. For $p_{3/2}^2$ the direct six-determinant average gives 0.03357809081 Hartree for each. Across five configurations the mesh-extrapolated radial differences are below $1.9\times10^{-12}$ Hartree. These checks test the operators, including the open-shell pair weights. Independent self-consistent calculations also test the orbitals. [PySCF four-component implementation](https://pyscf.org/_modules/pyscf/scf/dhf.html)

The radial solver represents the two large-component angular spin states and the two small-component angular spin states by their coupled spherical harmonics. The large radial component lives on mesh vertices and the small component on staggered cell centres, with the off-diagonal Hamiltonian blocks related by adjunction. For occupied spinors $U_\kappa$ the gradient in each channel must vanish outside the occupied span and the occupied rotation gradient must vanish as well. For an orbital-specific Fock derivative $F_a$, the latter condition is $q_a\langle b|F_a|a\rangle=q_b\langle b|F_b|a\rangle$. In the strong-coupling solver a positive-branch calculation initializes a Newton solve on the full orthonormal spinors. The tangent Hessian tests a maximum in sea directions and a minimum in electronic directions after relaxation of the sea. This is a local stability test for the given configuration. The configuration search compares converged total energies and records other tested occupations and rejected roots.

The eigenvalue attached to an open-shell orbital is its diagonal energy derivative. Rotations of two open orbitals of the same $\kappa$ can change their shapes and redistribute radial nodes. An ambiguous occupied $s$ label cannot support a claim that the original $1s$ has crossed the continuum. On a closed shell the direct-minus-exchange operator is positive as a quadratic form, by evaluating the positive Coulomb interaction on the antisymmetrized pair of the test spinor and each occupied spinor. Adding this operator cannot lower the bare electronic eigenbranch under gap min–max continuation. In particular the depth bound that excludes bare diving in all three linear families also excludes a downward dive of that closed-shell branch. The open-shell energy multipliers of differently occupied orbitals require separate checks.

The independent radial virial test follows from a norm-preserving dilation, $\langle\boldsymbol\alpha\cdot\mathbf p\rangle+E_J+E_X=\sum_aq_a\langle rV'(r)\rangle_a$. A converged algebraic residual can coexist with an unresolved nuclear surface. For a concrete example, fix $Z=70$, a linear shell at $R=1260$, and all $n_r=0$ occupations $(\kappa,q)=(-1,2),(1,2),(-2,4),(2,4),(-3,6),(3,6),(-4,8),(4,8),(-5,10),(5,10),(-6,10)$. A standard mesh gives $P_{\rm HOMO}=0.55025,0.49667,0.47579,0.47048$ at 48, 72, 104 and 144 cells. A mesh concentrated near the surface gives 0.48089, 0.47357, 0.47109 and 0.46951 at 32, 48, 64 and 88 cells. The coarse result reverses the exterior-majority classification for this same stationary configuration.

## Inverse design

The sampled atomic grid contains 1,188 combinations of $\alpha,Z_m,R$ and profile. The charge axis includes ordinary QED separately below the requested lower simulation coupling of 0.1. For quantized magnetic charges $\alpha(n)=n^2/(4\alpha_e)$. Every bare cell has a 1s threshold test. The neutral exterior criterion uses the occupied HOMO, which can have a different angular momentum and spatial distribution. On the molecular side the bare $1\sigma_g$ tests a one-magtron spectral branch in the field of the two nuclei, and the depth $D_e$ is measured on the specified many-magtron surface, relative to its dissociated fragments.

### Atomic phase boundaries

Let $A=Z_m\alpha$. The first crossing of $P_{1s}(r>R)=0.5$ and the subsequent crossing of $\epsilon_{1s}=-1$ describe distinct ways to leave the subcritical, exterior 1s regime. Where there is no half-probability root in the gap, the orbital remains exterior-majority up to diving in this scan. The finite-core and Coulomb scales become comparable at much smaller coupling as the radius grows. The half-probability and diving curves meet near $(R,A)=(0.72854,2.36273)$ for the ball and $(1.10429,3.33013)$ for the shell. These one-particle boundaries apply to a neutral $Z_m=1$ atom and to the original bare branch at larger $Z_m$.

| $R$ | Ball $A$ at $P=0.5$ | Ball $A$ at dive | Shell $A$ at $P=0.5$ | Shell $A$ at dive |
|---:|---:|---:|---:|---:|
| 0.05 | — | 1.32201 | — | 1.36093 |
| 0.3 | — | 1.77438 | — | 1.91279 |
| 1.1402 | 1.86593 | 2.89446 | 3.26025 | 3.39303 |
| 3 | 0.86502 | 5.28626 | 1.48677 | 6.76679 |
| 10 | 0.270094 | 14.53 | 0.462765 | 20.3474 |
| 18 | 0.150483 | 25.178 | 0.25777 | 36.2157 |
| 30 | 0.0903641 | 41.1687 | 0.154779 | 60.1385 |
| 60 | 0.0451978 | 81.1618 | 0.0774141 | 120.074 |
| 100 | 0.0271207 | 134.492 | 0.0464516 | 200.046 |
| 137.04 | 0.0197913 | 183.873 | 0.033898 | 274.106 |
| 300 | 0.00904056 | 401.157 | 0.0154844 | 600.016 |

For bare two-centre C2, a variational bound covers all exterior separations whenever the potential depth of the two cores is below $2m_1$. Closed spherical shells give a worst-case depth $2A/R$ at contact. For balls, place the point on the line of centres, at $sR$ from the nearer centre. The depth at contact in units of $A/R$ is $(3-s^2)/2+1/(2-s)$ for $0\le s\le1$. Its maximum occurs at $s=(3-\sqrt5)/2$ and equals $2.04508497$. Inside neither ball, the sum cannot exceed 2. Of the 1,188 bare cells, 558 have a dived isolated 1s and 537 satisfy the sufficient exterior subcriticality condition. The other 93 require an explicit two-centre spectral calculation.

### Nuclear scalar force and vibrational stability

Write $x=d/R$, $y=m_SR$, and $\eta=\alpha_{S,NN}/\alpha$. In the stipulated nuclear sector,
$$
 U_{NN}=\frac{Z^2\alpha}{R}\frac{1-\eta e^{-yx}}{x},\qquad
 F_{NN}=\frac{Z^2\alpha}{d^2}\left[1-\eta(1+yx)e^{-yx}\right].
$$

For $y>0$ the square bracket increases strictly with separation when $\eta>0$. At any zero of the force, $U_{NN}''<0$. Scalar dominance can lower the total electronic potential and shift a molecular minimum. The nuclear terms on their own have no exterior minimum. With $y=0$ the potential is a single Coulomb term, or identically zero at $\eta=1$. A repulsion acting inside contact can change the global fate of an overlapping pair. Neither an interior barrier nor its tunnelling lifetime follows from these exterior equations.

| $m_SR$ | $\eta$ for force cancellation at $2R$ | $\eta$ for zero potential at $2R$ |
|---:|---:|---:|
| 0 | 1 | 1 |
| 0.1 | 1.01784 | 1.22140 |
| 0.5 | 1.35914 | 2.71828 |
| 1 | 2.46302 | 7.38906 |
| 2 | 10.9196 | 54.5982 |
| 5 | 2002.41 | 22026.5 |

A single electronic curve gives a continuous scalar boundary wherever it is differentiable. Define $e(x)=R[E_{\rm el}(x)-E_{\rm frag}]/(Z^2\alpha)$ and $u=e+(1-\eta e^{-yx})/x$. At $x>2$ the entire stationary locus and its curvature obey
$$
 \eta_*(x;y)=\frac{e^{yx}[1-x^2 e'(x)]}{1+yx},\qquad
 u''(x)= e''(x)+\frac{2e'(x)}{x}
 -\frac{y^2[1-x^2 e'(x)]}{x(1+yx)} .
$$
A positive curvature requires $\partial_x\eta_*<0$. A zero derivative marks a possible coalescence of a maximum and a minimum. The binding boundary also requires $u(x)=0$ or, after quantizing the harmonic vibration, $D_0=0$. This parameterization extends each computed surface to continuous scalar strengths and ranges subject to the uncertainties in its electronic derivatives.

At a stationary point on the full surface take equal nuclear masses $m_2$ and reduced mass $m_2/2$. In magnetic atomic units $a_0=1/(m_1\alpha)$ and $E_h=m_1\alpha^2$, let $k$ be the curvature in $E_h/a_0^2$ and $D_e$ the depth in $E_h$. Then
$$
 D_0/E_h=D_e-\frac12\sqrt{2k/(m_2/m_1)},\qquad
 (m_2/m_1)_{\rm crit}=\frac{k}{2D_e^2}.
$$
This harmonic criterion requires a bound electronic surface, a strict local minimum with $d>2R$, and positive $D_e$. For shallow wells the anharmonic shape matters. Clamped electronic curves and the harmonic mass threshold become less predictive as the masses approach equality.

### Historical and quantized charge slices

| Model or charge assignment | Prescribed inputs | Classification |
|---|---|---|
| Campbell 2008 | $m_1=500$ GeV, $m_2/m_1=20$, $\alpha=34.259$, point Coulomb, no scalar | The article supplies no $R_N$. The distinguished subcritical point-Coulomb 1s is lost at this coupling. The regularized limit passes the first dive at $R=24.816$ (ball) or $17.016$ (shell). |
| Revised Campbell 2014 | $m_1=1500$ GeV, $m_2/m_1=20/3$, quoted atomic diameter $3\times10^{-19}$ m | Taking half the atomic diameter as a *nuclear radius proxy* gives $R=1.14024$ and $m_HR=0.09521$. With unscreened Dirac flux both core shapes have dived, also with the regularized mass-proportional scalar. The postulated short-distance magnetic screening lacks a specified potential, so the article does not fix a unique point of the finite-core Hamiltonian. |
| $n=2$, Schwinger | $\alpha=137.036$, $Z=1$ | First dive at $R\simeq101.908$ (ball) or $68.485$ (shell). Both are subcritical at $R=137.036$. |
| $n=3$, electromagnetic color singlet | $\alpha=308.331$, $Z=1$ | First dive at $R\simeq230.381$ (ball) or $154.150$ (shell). Both have dived at $R=137.036$. |
| Soliton-scale slice | $n=1$, $Z=1$, $m_1R_N=137.036$ | Both prescribed profiles are subcritical. $P_{1s}$ outside is about $4\times 10^{-29}$ (ball) or $0.00181$ (shell). A soliton's own $MR$ does not determine the product of the light particle's mass and the heavy particle's radius. |

For the 2014 sensitivity calculation $y_i=m_i/v$ gives $\alpha_{S,1N}=19.69$ and $\alpha_{S,NN}=131.26$ for the assumed masses, with $v=246.22$ GeV. The product of light and heavy couplings that enters the atomic equation differs from the square of the heavy coupling that enters the nuclear force. These vertices are strong and their mass proportionality is an additional model assumption. The other design slices vary only the explicitly supplied $NN$ scalar term. [Campbell source comparison and scalar-charge assumptions](01-campbell-audit.md)

### Two-centre curves and working points

For a $Z=1$ neutral dimer the two magtrons occupy antisymmetrized pairs of external-field four-component spinors. Restricted kinetic balance constructs the small Gaussian components. Integrating $V_{\rm finite}-V_{\rm point}$ inside each core corrects both large- and small-component one-body matrix elements. The no-pair CI diagonalization includes large–large, mixed and small–small Coulomb contributions. The calculation follows the branch connected to dissociation and records the interval that remains after $1\sigma_g$ dives. Candidate wells are checked by recomputing energies on **both** sides of the stationary geometry, comparing with isolated fragments, and computing the curvature. A lowest sampled point at contact cannot establish a strict exterior minimum.

| $Z$, profile | $(\alpha,R)$ | $(\eta,m_SR)$ | $d_{\rm eq}/R$ | $\epsilon_{1\sigma_g}/m_1$ | $D_e/m_1$ | Harmonic critical $m_2/m_1$ |
|---|---|---|---:|---:|---:|---:|
| 1, shell | (0.1, 0.05) | (0, 0) | 287.09 | 0.98731 | 0.0016484 | 6.76 |
| 1, shell | (0.1, 0.05) | (0.25, 0.001) | 227.36 | 0.98619 | 0.0031647 | 3.35 |
| 1, ball, triple-zeta | (0.1, 0.05) | (0, 0) | 279.95 | 0.98714 | 0.0017065 | 6.38 |
| 1, ball | (0.3, 0.3) | (0, 0) | 15.84 | 0.88478 | 0.014522 | 7.14 |
| 1, ball | (1, 0.3) | (0, 0) | 4.480 | −0.36213 | 0.13056 | 12.32 |
| 1, ball | (1, 0.3) | (0.5, 0.1) | 2.731 | −0.58329 | 0.46691 | 3.46 |
| 6, ball, full-valence CASSCF | ($\alpha_e$, 0.05) | (0, 0) | 6544.35 | 0.99891 | $1.239\times10^{-5}$ | 7.28 |

The $Z=1$ entries use a double-zeta basis except where specified. At the weak shell minimum the occupations of the even and odd spatial-parity subspaces are 1.9715 and 0.0285. At $d=10a_0$ they approach 1.0032 and 0.9968. Together with the large atomic exterior probability, these populations support covalent sharing. The nuclear scalar deepens that well and reduces its equilibrium separation. At $\alpha=1$, $R=0.3$ the isolated ball has $P_{1s}=0.947$, giving a second regime with both atomic spill-out and a distinct finite-basis molecular minimum. Each numerical depth refers to its stated finite orbital space.

For the weak ball at $m_2/m_1=20/3$, the double- and triple-zeta harmonic mass thresholds straddle the specified mass. At $m_2/m_1=100$ both harmonic calculations bind. Solving the nuclear Schrödinger equation on the interpolated double-zeta exterior surface with Dirichlet endpoints gives $E_0/m_1=-0.000316$ at $20/3$ and $-0.001239$ at 100. This second calculation uses the full shape of the sampled well, with a wall at contact. In the nonrelativistic, point-nucleus limit near $d=1.4011a_0$, CI in cc-pVDZ, cc-pVTZ and cc-pVQZ gives $-1.163415$, $-1.172336$ and $-1.173796$ Hartree against $-1.1744759314002167$ Hartree for the two-proton, two-electron Born–Oppenheimer ground state. [Pachucki, *Born–Oppenheimer Potential for H₂*](https://doi.org/10.1103/PhysRevA.82.032509)

For $Z=6$, $\alpha_e$, $R=0.05$, the neutral atom gives $\epsilon_{1s}/m_1=0.999399$ and $P_{\rm HOMO}>0.99999$. The molecular singlet uses a spin-free exact-two-component one-body Hamiltonian and a complete active space of eight valence electrons in eight spatial orbitals. It dissociates to two separately optimized triplet atoms with a numerical offset of $6.14\times10^{-6}$ Hartree. The computed curvature is 0.78758 Hartree/$a_0^2$. The resulting harmonic $D_0/m_1$ is $+9.04\times10^{-6}$ at mass ratio 100 and $-5.56\times10^{-7}$ at $20/3$. This is a weak-coupling many-magtron example with a checked fragment reference. [PySCF CASSCF implementation](https://pyscf.org/user/mcscf.html)

A shell at $Z=2$, $\alpha=34.259$, $R=137.036$ illustrates the need for the fragment test. The four-component density-fitted calculation places a stationary point at $d=2.04266R$ with energy **above** the two-atom threshold by $0.01971m_1$. At $16R$ the residual of the dissociation energy is $1.56\times10^{-11}$ Hartree in the full spinor space. A shorter active-space calculation left an offset of $2.47\times10^{-4}$ Hartree. An exterior stationary point can therefore fail C4 even before including vibrational energy. For the minimal-charge $Z=1$ compact cores the bare molecular branch itself dives at $d_{\rm crit}/R\simeq3.39$ (ball $R=30$) or $17.5$ (shell $R=18$). Binding inferred by continuing a discretized one-particle eigenvalue through this edge would use a continuum state in the molecular reference.
