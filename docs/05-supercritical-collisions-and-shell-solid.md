# Two-center diving, vacuum decay, and the shell-core solid

The Hamiltonian in this calculation contains a point Dirac magtron and two prescribed, extended sources. The threshold, lifetime, and yield answer three different questions. A crossing identifies a separation. A width gives a decay rate per vacancy while the sources are held there. A collision probability also depends on the trajectory, the continuum coupling, and which states are occupied. A crystal adds another distinction. Its bare nuclei, neutral sites, and electron-addition spectrum produce different fields.

## Threshold at the lower continuum

Use $\hbar=c=m_1=1$, $q=Z_m\alpha_g$, and $W=-V>0$. For one shell, $W=q/\max(s,R_N)$. For a ball the interior is $q[3-(s/R_N)^2]/(2R_N)$ and the exterior is $q/s$. In the rigid two-center problem these are evaluated at $s_\pm=|\mathbf r\mp d\hat{\mathbf z}/2|$ and summed. Lengths depend only on $m_1 R_N$ and $m_1 d$ at fixed coupling. At 1.5 TeV one unit of length is $1.3155132\times10^{-4}$ fm.

Writing the upper and lower spinors as $u,v$, the lower equation at exactly $E=-1$ gives $v=W^{-1}\boldsymbol\sigma\cdot\mathbf p\,u$. The first zero of the lowest eigenvalue of the quadratic form

$$
F_d[u]=\int\!\left[\frac{|\boldsymbol\sigma\cdot\mathbf p\,u|^2}{W}
                  +(2-W)|u|^2\right]d^3r
$$

locates the $1\sigma_g$ crossing. The midpoint-monopole calculation uses the angular average of $W$ **before** eliminating $v$. The full calculation retains $W(\rho,z)$ and both upper-spinor components in the $J_z=1/2$, gerade sector. Quadratic finite elements represent the two spatial coordinates. The JSON records successive spatial refinements. Below threshold the observable continues as a pole of the scattering matrix.

For two uranium nuclei with $R_N=1.2(238)^{1/3}$ fm, the monopole root is **32.6216 fm**. Table II of Marsman and Horbatsch gives 32.6217 fm for the same model. Their four-channel, $L\leq4$ result is 34.4605 fm. The calculation with the full potential in cylindrical coordinates gives **34.800 fm**, a shift of **+2.178 fm** from the monopole result. The last two axial refinements differ by 0.0055 fm. Convergence within one discretization and agreement at matched angular truncation are separate tests. [Marsman and Horbatsch, Phys. Rev. A 84, 032517, Table II](https://www.yorku.ca/marko/IonAtom/PRA84_032517.pdf)

An independent coupled-angular calculation isolates the difference to the published value. With the three channels $\kappa=-1,2,-3$ and multipoles through $L=2$, it gives 34.48116 fm (published 34.4812). With $\kappa=4$ and $L=4$ it gives 34.46045 fm (34.4605). Raising the cutoffs to $L=8$ and 12 gives 34.79464 and 34.80071 fm. Retaining additional channels matters even when two successive low-order truncations look close.

| Core | $m_1 R_N$ | $Z_m$ per center | Midpoint $m_1d_c$ | Full $m_1d_c$ | Full $d_c/R_N$ |
|---|---:|---:|---:|---:|---:|
| Ball | 26 | 1 | 68.005 | 382.56 | 14.714 |
| Ball | 28 | 1 | 67.877 | 153.54 | 5.484 |
| Ball | 30 | 1 | 67.689 | 102.01 | 3.400 |
| Ball | 35 | 1 | 66.559 | 66.95 | 1.913 |
| Ball | 40 | 1 | 62.367 | 62.37 | 1.559 |
| Ball | 45 | 1 | 50.833 | 50.83 | 1.130 |
| Ball | 50 | 1 | 17.285 | 17.28 | 0.346 |
| Ball | 53.795 | 1 | — | — | subcritical at coalescence |
| Shell | 18 | 1 | 68.192 | 316.36 | 17.575 |
| Shell | 20 | 1 | 68.126 | 123.04 | 6.152 |
| Shell | 24 | 1 | 67.908 | 76.11 | 3.171 |
| Shell | 28 | 1 | 67.399 | 67.78 | 2.421 |
| Shell | 32 | 1 | 65.220 | 65.55 | 2.049 |
| Shell | 36 | 1 | — | — | subcritical at coalescence |
| Ball | 53.795 | 2 | 136.642 | 566.98 | 10.540 |
| Shell | 36 | 2 | 136.840 | 690.87 | 19.191 |

This table uses rigid sources. At $Z_m=2$ the remaining requested isolated balls ($m_1R_N\leq50$) and shells ($m_1R_N\leq32$) are already supercritical before approach. A midpoint monopole can give a spurious finite approach threshold in those cases because moving the origins apart smears each localized atomic well over a sphere. The same loss of localization explains why the full and monopole fields differ especially strongly for the tightest subcritical atoms. For ball_R30 and shell_R18 the physical distances in this model are 0.01342 and 0.04162 fm.

## Dissociation energies and what the three Wave 1 numbers measure

For charges $+1,+1$ at $d\geq2R_N$, the same clamped-source repulsion $V_{NN}=\alpha_g/d$ enters both energies. Relative to an isolated ground-state atom of energy $e_A$, the two observables are

$$
U_+(d)=e_{1\sigma_g}(d)+V_{NN}-e_A,\qquad
U_{g,u}(d)=E^{(2)}_{g,u}(d)+V_{NN}-2e_A .
$$

A quoted $D_e$ is positive for a bound well. At contact in the Wave 1 shell with $m_1R_N=36$:

| Wave 1 quantity | Value (GeV) | Definition |
|---|---:|---|
| $U_+$ | −534.789 | One magtron, dissociation to an atom and a bare core. Omitting the additional polarization functions changes this to −154.959 in the same run. |
| $U_g$ | −51.149 | Two magtrons, small atomic-orbital space, dissociation to two neutral atoms. |
| $-C_6^{(2p)}/d^6$ | −253.973 | Second-order dipole dispersion extrapolated to contact. The lowest atomic dipole gap is 4.878 GeV. |

For an isotropic single-oscillator atom, $C_6=3\omega\alpha_D^2/4$. The last two numbers in the table imply $\alpha_D/d^3=\sqrt{4(253.973)/(3\times4.878)}=8.33$. At this separation perturbation theory in the dipole coupling has already failed. Even the pair's linear longitudinal dipole mode has squared frequency $\omega^2(1-2\alpha_D/d^3)$. The dispersion number is a tail coefficient evaluated far outside its weak-coupling regime.

### Nuclear motion on a nonoverlapping Born–Oppenheimer sheet

A minimum at the left endpoint $d=2R_N$ with finite slope does not define a harmonic frequency. For example, $U=-C_6/d^6$ has $U''=-42C_6/d^8$. The positive contact curvature used for a vibrational estimate in Wave 1 had the opposite sign. For a resolved smooth interior minimum the harmonic answer is $\tfrac12\sqrt{U''/\mu}$, with $\mu=m_2/2$. For a contact minimum the continued curve or an explicit boundary condition is necessary.

Here the independent radial calculation imposes an impenetrable boundary at the first usable nonoverlapping sample and a second Dirichlet boundary at the largest sampled distance. In $x=d/R_N$, its $J=0$ kinetic term is $-[m_1^2/(m_2(m_1R_N)^2)]\partial_x^2$. A negative finite-interval eigenvalue gives a localized nuclear trial state on that interpolated BO curve. A positive one leaves larger separations and other core boundary conditions open. Linear and shape-preserving cubic interpolation and two mesh spacings quantify numerical dependence.

## Scattering poles and the emitted antiparticle

For $P,Q$ the upper and lower radial components multiplied by $r$, the conventions for a spherical attractive vector potential are

$$
P'=-\kappa P/r+(E+1-V)Q,\qquad Q'=\kappa Q/r-(E-1-V)P .
$$

For $E<-1$, an energy-normalized hole has kinetic energy $(-E-1)m_1$. Outside both rigid sources the monopole has an exact Coulomb tail of strength $2q$. Match a regular interior fundamental matrix to the outgoing Dirac–Coulomb solution at the same radius. Write $Y=QP^{-1}$ and let $u$ be the normalized eigenvector at the simple zero of $\lambda(E)$, the resonating eigenvalue of $Y_{\rm reg}-\operatorname{Re}Y_{\rm out}$. Conservation of radial flux gives, in the narrow-pole limit,

$$
\Gamma=\frac{2\left|k/(E+1)\right|\|P_{\rm out}^{-1}u\|^2}
{|\partial_E\lambda|},\qquad k=\sqrt{E^2-1}.
$$

This is the inverse slope of the **background-subtracted** eigenphase times two. The background matters for a charged target. Computing transmitted flux and the derivative of the real mismatch separately retains widths far smaller than the spacing of floating-point energies. Near a magnetic pole, reconstructing the phase on the width scale from this slope is a local expansion. The U+U phase offsets can also be evaluated directly. [Godunov, Machet and Vysotsky](https://arxiv.org/abs/1707.07497)

In the independent projection calculation a potential held constant within the forbidden gap defines a normalizable reference $\Phi$ with $\langle\Phi|\Phi\rangle=1$. Integrate the homogeneous regular spinor $h_E$ and a unit-source particular solution $(H-E)p_E=\Phi$. The combination $p_E-h_E\langle\Phi|p_E\rangle/\langle\Phi|h_E\rangle$ is orthogonal to $\Phi$. Energy normalization with the exterior Coulomb solutions then gives $\Gamma_{\rm WS}=2\pi|\langle\psi^{\rm mod}_E|H|\Phi\rangle|^2$. The real part of the projected self-energy shifts the center from $\langle H\rangle_\Phi$, and its derivative changes the pole residue. The reference energy, shift and residue depend on the localization convention. The dressed pole can be compared across the two methods. At $d=16$ fm the reference energy is $-1.591108m_e$, the shift is $+0.001828m_e$, and the residue is 0.99536. [Reinhardt, Müller and Greiner, Sec. IV](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.24.103)

| U+U separation (fm) | Monopole $E_{\rm res}/m_e$ | Monopole $\Gamma$ (keV) |
|---:|---:|---:|
| 16 | −1.58928 | 1.98485 |
| 20 | −1.39628 | 0.50496 |
| 24 | −1.24204 | 0.05324 |

At 16 fm, including the $d_{3/2}$ and $d_{5/2}$ channels gives $E/m_e=-1.61286$ and $\Gamma=2.232$ keV. Table IV of the independent coupled-equation calculation gives $-1.61287$ and 2.2319 keV. The often-quoted 2 keV belongs to a specific separation, charge distribution and angular approximation. [Marsman and Horbatsch](https://www.yorku.ca/marko/IonAtom/PRA84_032517.pdf)

## Conserved core volume and shell closures

Use $R_N$ as the unit of length in this paragraph. Put $a=d/(2R_N)$ and $w=a(1-a)$ between coalescence and contact. The core boundary is $\rho^2+q(z)=b^2$. Outside the neck $q=(|z|-a)^2$. Inside $|z|<w$ use a symmetric quartic

$$
q(z)=z^2+a^2-\tfrac14aw(3+6u^2-u^4),\quad u=z/w,\qquad
\tfrac23 b^3+ab^2-\tfrac13a^3+\tfrac15aw^2=\tfrac43 .
$$

The integrated volume is $8\pi/3$ at every $d$; the endpoints are a sphere of radius $2^{1/3}$ and two touching unit spheres. For the shell the total surface charge stays fixed as the area changes. The magnetic Dirac potential is the Poisson potential of this charge distribution. The smooth quartic specifies the surface geometry. Maruhn and Greiner use a joined oscillator as a nuclear mean field, with freedom to vary the neck and deformation. [Maruhn and Greiner](https://doi.org/10.1007/BF01391737)

The charge-two spherical ball threshold is $m_1R=50.5163$, corresponding to an individual conserved-volume radius of **40.0948**. There is also an analytic check on the proposed value 53.795. At that radius the rigid ball satisfies $W\le3\alpha_g/R_N<2$ at *every separation*. Both terms of the threshold form are then nonnegative and its mass term is strictly positive. Shell_R36 obeys the same exclusion through $W\le 2\alpha_g/R_N<2$.

For a deformed Dirac spectrum $e_i(d)$ the shell correction is $\delta E=\sum_{\rm occ}e_i-\int^{\tilde\mu}e\,\tilde g(e)\,de$, where $\int^{\tilde\mu}\tilde g(e)\,de=N_f$. The order-six curvature-corrected smoothing kernel is $e^{-x^2}L_3^{(1/2)}(x^2)/\sqrt\pi$. Width and order scans in the JSON show how the finite spectrum affects this subtraction. To test a shape minimum one must add back the smooth energy and include the charge self-energy and a specified core surface energy $\tau A$. A material fission barrier requires those terms as well as the shell spectrum. [Strutinsky](https://doi.org/10.1016/0375-9474(67)90510-6)

## Symmetric polarized orbitals and the electronic benchmark

Two independent implementations share the same orbital space between the cation and neutral molecule within each implementation. The electronic reference uses PySCF spin-free one-electron X2C with uncontracted Gaussian primitives, exact Coulomb integrals, and singlet FCI. Solving for the separated atom in the dimer basis gives the counterpoise correction. A direct contraction of the opposite-spin product-space Hamiltonian checks the CI residual. The other implementation diagonalizes the four-component restricted-kinetic-balance (RKB) one-particle pencil and builds two-fermion determinants in its positive-branch spinors. The two-electron integral and CI paths differ. [PySCF X2C](https://pyscf.org/pyscf_api_docs/pyscf.x2c.html) · [PySCF relativistic CI integrals](https://pyscf.org/_modules/pyscf/fci.html)

| Method and basis | H₂ $D_e$ (eV) | H₂⁺ $D_e$ (eV) |
|---|---:|---:|
| Wave 1 | 3.3381 | 2.6750 |
| Four-component CI, aug-cc-pVTZ | 4.70714 | 2.78843 |
| Spin-free X2C, uncontracted cc-pVTZ | 4.70917 | 2.78779 |
| Spin-free X2C, uncontracted aug-cc-pVTZ | 4.71448 | 2.78903 |
| Spin-free X2C, uncontracted cc-pVQZ | 4.73319 | 2.79137 |
| Clamped-nuclei nonrelativistic reference | 4.7477 | 2.7928 |

Counterpoise-corrected energies in the new rows are evaluated near the reference minima, $d=1.4011a_0$ and $1.9972a_0$ (1.401 and 1.997 in the four-component run). Three-point fits of the uncorrected QZ wells give $1.4022a_0$ and $1.9978a_0$. The Kołos–Wolniewicz benchmark concerns the electronic BO well depth before nuclear vibration. The high-precision neutral reference energy is $-1.1744759314002167\,E_h$ and the ionic reference is approximately $-0.6026346191\,E_h$. [Wolniewicz](https://www.nat.vu.nl/~wimu/H2-ESO/H2-spectroscopy/WOL_H2ground_1995.pdf) · [Pachucki](https://arxiv.org/abs/1007.0322) · [Fernández and Garcia](https://arxiv.org/abs/2107.01228)

In the magnetic calculation, analytic Coulomb integrals for a point core receive a compact correction inside $R_N$. Both centers carry $s,p,d$ functions. Higher resolutions add angular and surface-localized orbitals. The RKB spinors retain the electron branch continuously connected to the free positive continuum, including gap states of negative total energy. Bare-ion rows whose ground channel has dived have no discrete ion energy. In the same subspace the positive-reflection $0_g$ and negative-reflection $0_u$ determinant sectors select the components connected to the nonrelativistic singlet and triplet. Static Gaunt and Breit tests rediagonalize the compact four-center Hamiltonian. At shell_R36 contact the compact $0_g$ energy goes from −73.107 GeV (Dirac–Coulomb) to −73.323 GeV (Gaunt) and −73.126 GeV (Breit). In ball_R60 the corresponding numbers are −0.229, −0.795, and −0.339 GeV. A correction small on the atomic scale can be substantial on the scale of ball cohesion.

The shell_R18 neutral comparison uses a separate, explicitly subcritical projector. Its orbitals solve $H_{\rm ref}=H_0+(1-f)V$ with $f=1/2$, corresponding to one spectator charge spread equally over the two source profiles. Diagonalization restores $fV$ after projection and includes the full two-particle Coulomb repulsion once. The separated-atom reference uses the same prescription. At contact the 136-spinor $0_g$ curve gives −394.96 GeV, the free projector gives −395.15 GeV and the small 44-spinor basis gives −140.81 GeV. At shell_R36 the spectator and bare results in the same 136-spinor space differ by 0.00675 GeV. Dependence on the chosen no-pair subspace survives in any truncated many-body treatment. [Sucher](https://doi.org/10.1103/PhysRevA.22.348)
