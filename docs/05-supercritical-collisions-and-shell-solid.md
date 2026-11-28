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
