# Finite-core magatoms and exterior binding

The calculations use point spin-1/2 magtrons in the field of prescribed, clamped nuclei. Lengths are in \(\hbar/(m_1 c)\), total one-particle energies in \(m_1c^2\), and the spectral gap is \((-1,1)\). A probability outside the core measures an orbital of this Hamiltonian. It does not by itself measure a bond. The molecular results below also require an independently calculated two-centre potential.

## One particle and the lower continuum

Put \(A=Z_m\alpha\). Outside the core \(V=-A/r\). Inside a ball \(V=-A(3-r^2/R^2)/(2R)\), and inside a shell \(V=-A/R\). With spinor \((P\Omega_{\kappa m},iQ\Omega_{-\kappa m})^T/r\), the radial equation and normalization are

\[
 \begin{pmatrix}1+V& -\partial_r+\kappa/r\\
 \partial_r+\kappa/r&-1+V\end{pmatrix}
 \binom{P}{Q}=\epsilon\binom{P}{Q},\qquad
 \int_0^\infty(P^2+Q^2)\,dr=1 .
\]

The large component has \(\ell=\kappa\) for positive \(\kappa\), and \(\ell=-\kappa-1\) otherwise. We use \(n_r\) for its radial node count, \(n_{\rm prin}=n_r+\ell+1\), and \(j=|\kappa|-1/2\). In the gap, eliminating \(Q\) gives a Hermitian Schur complement

\[
 S_\kappa(\epsilon)=1+V-\epsilon+
 D_\kappa^\dagger(1+\epsilon-V)^{-1}D_\kappa,\qquad D_\kappa=\partial_r+\kappa/r .
\]

Its quadratic form decreases strictly with \(\epsilon\). Its negative inertia counts electronic branches below a trial energy, including branches that have already dived at \(-1\). This lets the solver follow the original 1s through the threshold without assigning the next gap root to it. The exterior quadrature starts exactly at \(R\) and integrates both spinor components. A finite box discretizes the continuum. Once 1s dives, its gap energy is undefined; computing its complex resonance energy requires an outgoing-wave problem.

For the independent 1s calculation set \(P=ru\). Piecewise-linear elements with a discontinuous derivative give \(Q=ru'/(1+\epsilon-V)\). The two meshes have 160 and 320 cells on either side of \(R\). On the 270 requested bare nuclei the binary classification also has an analytic check. If \(D_0=-V(0)<2\), then \(S_{-1}(-1)\ge 2-D_0>0\). In the opposite direction take \(u=j_0(\pi r/bR)\) for \(r<bR\), zero outside, and put \(D_b=-V(bR)\). Its normalized threshold form satisfies

\[
 \langle S_{-1}(-1)\rangle \le 2-D_b+\frac{\pi^2}{D_b(bR)^2}.
\]

A negative right side proves that 1s has crossed the edge. One of these inequalities settles every entry in the six-family bare table.

| Core | \(R(Z)\) | First bare 1s dive |
|---|---|---:|
| Ball | \(30Z^{1/3}\) | 2 |
| Shell | \(18Z^{1/3}\) | 2 |
| Ball | \(137.036Z^{1/3}\) | 13 |
| Ball | \(30Z\) | None at any \(Z\) |
| Shell | \(18Z\) | None at any \(Z\) |
| Ball | \(137.036Z\) | None at any \(Z\) |

In the linear families \(D_0\) is independent of \(Z\). In the drop families the potential deepens pointwise with \(Z\), so bare diving persists after the first crossing. The neutral Fock operator contains direct and nonlocal exchange terms and needs its own branch calculation.

As an independent normalization and sign test, Godunov, Machet and Vysotsky tabulated the 1s energy of a shell with \(R=0.031\). With 1,600 linear elements per region we obtain \(-0.295919,-0.663893,-0.883071,-0.977544\) at \(Z=160,170,175,177\), respectively. The published values are \(-0.296,-0.664,-0.883,-0.978\). The largest difference is below half a unit of their last printed decimal. [Godunov et al., Table I](https://arxiv.org/abs/1707.07497)

At the shell threshold the regular interior large component is proportional to \(\sin(kr)\), with \(t=kR=\sqrt{A(A-2R)}\). The exterior decaying component is proportional to \(K_\nu(\sqrt{8Ar})\), with \(\nu=2\sqrt{1-A^2}\). At \(x=\sqrt{8AR}\) the matching determinant, divided by \(t\), is
\[
 K_\nu(x)\cos t-\tfrac{x}{2}K'_\nu(x)\,\mathrm{sinc}(t).
\]
Arb evaluates both endpoint signs with ball arithmetic on the first interior branch, \(0<t<\pi\). At \(A=34.2589998\) the root lies between 17.016434368044237 and 17.016434368061010. At two, four and nine times this coupling the roots are 34.1974052325, 68.4854211632 and 154.1504120582. The last value places the color-singlet coupling above the bare shell diving threshold at \(R=137.036\).

## Interior shell structure and the Coulomb tail

For a ball let \(\omega=\sqrt{A/R^3}\), \(V_0=-3A/(2R)\) and \(s=2n_r+\ell+3/2\). The coefficient of the local kinetic term in the eliminated equation corresponds to \(m_{\rm eff}(r)=(1+\epsilon-V(r))/2\). A constant vector offset drops out of the local dispersion relation once the energy is measured from \(V_0\). For a buried level, a Foldy–Wouthuysen expansion through order \(\omega^2\) gives

\[
 \epsilon=1+V_0+s\omega-\frac{\langle p^4\rangle}{8}
 +\frac{3\omega^2}{8}+\frac{(-\kappa-1)\omega^2}{4}
 +\langle V_{\rm core}-V_{\rm oscillator}\rangle_{r>R}+\cdots ,
\]
\[
 \langle p^4\rangle=\omega^2\big[s^2+(n_r+1)(n_r+\ell+3/2)+n_r(n_r+\ell+1/2)\big] .
\]

The terms are mass–velocity, Darwin, spin–orbit and the change from the oscillator to the Coulomb tail evaluated in the oscillator state. The predicted splitting \(\epsilon_{+\ell}-\epsilon_{-\ell-1}=-(2\ell+1)\omega^2/4\) has a definite sign. A shell has a flat interior and finite surface penetration. Its hard-wall reference uses the zeros of \(j_\ell\). Far outside either profile, the Coulomb principal variable \(\nu=A\epsilon/\sqrt{1-\epsilon^2}\) gives \(1-\epsilon\sim A^2/(2\nu^2)\). For a circular point-Coulomb state with \(n=|\kappa|>A\), the exact energy is \(\sqrt{1-(A/n)^2}\). The core perturbation becomes small as the circular density moves outside \(R\).

## Spherical configuration-average Dirac–Hartree–Fock

For subshell \(a\) write \(g_a=2|\kappa_a|\), occupation \(q_a\), and \(d_{ab}=P_aP_b+Q_aQ_b\). For unit-normalized radial functions, the Coulomb direct and exchange integrals per magnetic-sublevel average are

\[
 J_{ab}=\alpha\iint \frac{d_{aa}(r)d_{bb}(s)}{r_>}\,dr\,ds,\qquad
 K_{ab}=\alpha\sum_{k} \begin{pmatrix}j_a&k&j_b\\1/2&0&-1/2\end{pmatrix}^{\!2}
 \iint d_{ab}(r)d_{ab}(s)\frac{r_<^k}{r_>^{k+1}}\,dr\,ds .
\]

The exchange sum obeys \(|j_a-j_b|\le k\le j_a+j_b\) and even \(\ell_a+\ell_b+k\). In an average over determinants with exact subshell occupations, distinct subshells have weight \(w_{ab}=q_aq_b\); the same subshell has \(w_{aa}=g_a q_a(q_a-1)/(g_a-1)\). Including rest energies,

\[
 E_{\rm DC}=\sum_a q_a\langle a|h_D|a\rangle+
 \tfrac12\sum_{ab}w_{ab}(J_{ab}-K_{ab}).
\]

These weights follow from sampling occupied magnetic substates without replacement. In particular, the one-particle state has zero interaction energy. The continuum ionization reference includes a free magtron at rest. With \(B_N=E_{\rm DC}(N)-N\), \(I_1=B_{N-1}-B_N\), whereas the frozen-orbital estimate is \(1-\epsilon_{\rm HOMO}\). An open subshell has unoccupied magnetic substates at its own spherical orbital energy. A gap to the **next empty subshell** is separately meaningful.

The static magnetic operators are \(G=-\alpha\,\boldsymbol\alpha_1\cdot\boldsymbol\alpha_2/r_{12}\) and
\[
 B=-\frac{\alpha}{2r_{12}}\big[\boldsymbol\alpha_1\cdot\boldsymbol\alpha_2+
 (\boldsymbol\alpha_1\cdot\hat{\mathbf r}_{12})(\boldsymbol\alpha_2\cdot\hat{\mathbf r}_{12})\big].
\]
Each shift is evaluated on the Dirac–Coulomb orbitals. The full Breit shift already includes Gaunt. Spherical averaging cancels the direct current. For exchange the transition current is proportional to \(i[P_aQ_b\Omega_{\kappa_a}^\dagger\boldsymbol\sigma\Omega_{-\kappa_b}-Q_aP_b\Omega_{-\kappa_a}^\dagger\boldsymbol\sigma\Omega_{\kappa_b}]/r^2\). Expanding its spin-angular matrix elements yields finite Slater sums. Two integrations by parts express the longitudinal correction using the multipoles of \(|\mathbf r-\mathbf s|\),
\[
 M_k=-\frac{r_<^k r_>^{1-k}}{2k-1}+\frac{r_<^{k+2}r_>^{-k-1}}{2k+3}.
\]

On frozen kinetic-balanced Gaussian spinors, the \(s^2p^6d^{10}\) test gives Gaunt 6.3884598234 and full Breit 4.9866506278 Hartree with independent libcint integrals. For \(p_{3/2}^2\) the direct six-determinant average gives 0.03357809081 Hartree for each. Across five configurations the mesh-extrapolated radial differences are below \(1.9\times10^{-12}\) Hartree. These checks test the operators, including the open-shell pair weights. Independent self-consistent calculations also test the orbitals. [PySCF four-component implementation](https://pyscf.org/_modules/pyscf/scf/dhf.html)
