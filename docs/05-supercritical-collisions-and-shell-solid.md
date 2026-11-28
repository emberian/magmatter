# Two-center diving, vacuum decay, and the shell-core solid

The Hamiltonian in this calculation contains a point Dirac magtron and two prescribed, extended sources. The threshold, lifetime, and yield answer three different questions. A crossing identifies a separation. A width gives a decay rate per vacancy while the sources are held there. A collision probability also depends on the trajectory, the continuum coupling, and which states are occupied. A crystal adds another distinction. Its bare nuclei, neutral sites, and electron-addition spectrum produce different fields.

Two individually subcritical bare centers cross the lower continuum at $3.400R_N$ for ball_R30 and $17.577R_N$ for shell_R18. Even at contact the magnetic Coulomb barrier makes spontaneous emission slow on the collision timescale. In the material calculation the hollow-core dimers bind on several independent orbital grids. Localized fcc trial states also bind relative to separated atoms in the pair model. The equilibrium pressure curve depends strongly on what happens to the core repulsion and electronic polarizability at high density. The numerical tables include the assumptions for each curve. [Molecular thresholds, poles and spectra](../results/supercritical_molecules_results.json) · [Diatomic, nuclear and lattice calculations](../results/shell_core_solid_results.json)

## Threshold at the lower continuum

Use $\hbar=c=m_1=1$, $q=Z_m\alpha_g$, and $W=-V>0$. For one shell, $W=q/\max(s,R_N)$. For a ball the interior is $q[3-(s/R_N)^2]/(2R_N)$ and the exterior is $q/s$. In the rigid two-center problem these are evaluated at $s_\pm=|\mathbf r\mp d\hat{\mathbf z}/2|$ and summed. Lengths depend only on $m_1 R_N$ and $m_1 d$ at fixed coupling. At 1.5 TeV one unit of length is $1.3155132\times10^{-4}$ fm.

Writing the upper and lower spinors as $u,v$, the lower equation at exactly $E=-1$ gives $v=W^{-1}\boldsymbol\sigma\cdot\mathbf p\,u$. The first zero of the lowest eigenvalue of the quadratic form

$$
F_d[u]=\int\!\left[\frac{|\boldsymbol\sigma\cdot\mathbf p\,u|^2}{W}
                  +(2-W)|u|^2\right]d^3r
$$

locates the $1\sigma_g$ crossing. The midpoint-monopole calculation uses the angular average of $W$ **before** eliminating $v$. The full calculation retains $W(\rho,z)$ and both upper-spinor components in the $J_z=1/2$, gerade sector. Quadratic finite elements represent the two spatial coordinates. The JSON records successive spatial refinements. Below threshold the observable continues as a pole of the scattering matrix.

For two uranium nuclei with $R_N=1.2(238)^{1/3}$ fm, the monopole root is **32.6216 fm**. Table II of Marsman and Horbatsch gives 32.6217 fm for the same model. Their four-channel, $L\leq4$ result is 34.4605 fm. The calculation with the full potential in cylindrical coordinates gives **34.80055 fm**, a shift of **+2.179 fm** from the monopole result. The last two axial refinements differ by 0.00071 fm. Increasing the outer box changes the finest root by 0.0000021 fm. Convergence within one discretization and agreement at matched angular truncation are separate tests. [Marsman and Horbatsch, Phys. Rev. A 84, 032517, Table II](https://www.yorku.ca/marko/IonAtom/PRA84_032517.pdf)

An independent coupled-angular calculation isolates the difference to the published value. With the three channels $\kappa=-1,2,-3$ and multipoles through $L=2$, it gives 34.48116 fm (published 34.4812). With $\kappa=4$ and $L=4$ it gives 34.46045 fm (34.4605). Raising the cutoffs to $L=8$ and 12 gives 34.79464 and 34.80071 fm. Retaining additional channels matters even when two successive low-order truncations look close.

| Core | $m_1 R_N$ | $Z_m$ per center | Midpoint $m_1d_c$ | Full $m_1d_c$ | Full $d_c/R_N$ |
|---|---:|---:|---:|---:|---:|
| Ball | 26 | 1 | 68.005 | 382.57 | 14.714 |
| Ball | 28 | 1 | 67.877 | 153.54 | 5.484 |
| Ball | 30 | 1 | 67.689 | 102.01 | 3.400 |
| Ball | 35 | 1 | 66.559 | 66.95 | 1.913 |
| Ball | 40 | 1 | 62.367 | 62.37 | 1.559 |
| Ball | 45 | 1 | 50.833 | 50.83 | 1.130 |
| Ball | 50 | 1 | 17.285 | 17.29 | 0.346 |
| Ball | 53.795 | 1 | — | — | subcritical at coalescence |
| Shell | 18 | 1 | 68.192 | 316.38 | 17.577 |
| Shell | 20 | 1 | 68.126 | 123.05 | 6.152 |
| Shell | 24 | 1 | 67.908 | 76.13 | 3.172 |
| Shell | 28 | 1 | 67.399 | 67.79 | 2.421 |
| Shell | 32 | 1 | 65.220 | 65.59 | 2.050 |
| Shell | 36 | 1 | — | — | subcritical at coalescence |
| Ball | 53.795 | 2 | 136.642 | 566.99 | 10.540 |
| Shell | 36 | 2 | 136.840 | 690.89 | 19.191 |

This table uses rigid sources. At $Z_m=2$ the remaining requested isolated balls ($m_1R_N\leq50$) and shells ($m_1R_N\leq32$) are already supercritical before approach. A midpoint monopole can give a spurious finite approach threshold in those cases because moving the origins apart smears each localized atomic well over a sphere. For a localized orbital at large separation, $d_c\simeq q/(1+e_A)$ in Compton units. This gives 100.65 and 315.32 for ball_R30 and shell_R18, providing an independent check of the much larger full-field thresholds. The same loss of localization explains why the full and monopole fields differ especially strongly for the tightest subcritical atoms. For ball_R30 and shell_R18 the physical distances in this model are 0.01342 and 0.04162 fm.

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

## Magnetic resonance widths

The radial Klein turning points satisfy $E+W(r_-)=+1$ and $E+W(r_+)=-1$. In the spherical field the forbidden action $S=\int_{r_-}^{r_+}\sqrt{1-(E+W)^2}\,dr$ explains the suppression. In particular a large total charge pushes the *outer* turning point to $2q/(|E|-1)$ when it is in the Coulomb exterior. The pole calculations supply the width, including the prefactor. The action describes its scale.

| Core | $d/R_N$ | Monopole $E/m_1$ | $\log_{10}(\Gamma/m_1)$ | $(r_+-r_-)/\lambda_{C,1}$ |
|---|---:|---:|---:|---:|
| Ball 30 | 2.00 | −1.23246 | −146.274 | 285.37 |
| Ball 30 | 2.06 | −1.17508 | −182.329 | 381.41 |
| Ball 30 | 2.12 | −1.11935 | −242.300 | 563.52 |
| Ball 30 | 2.18 | −1.06552 | −367.565 | 1034.47 |
| Shell 18 | 2.00 | −2.54673 | −27.887 | 39.38 |
| Shell 18 | 2.12 | −2.42707 | −29.975 | 42.79 |
| Shell 18 | 2.50 | −1.98966 | −40.795 | 61.56 |
| Shell 18 | 3.00 | −1.51466 | −72.649 | 121.36 |

Ball_R30 contact has $r_-=9.38$, $r_+=294.75$, and $S=166.11$. Shell_R18 has $r_-=4.91$, $r_+=44.30$, and $S=30.36$. For comparison $S=1.21$ in the U+U monopole at 16 fm. The two projection-method contact log widths are −146.27405 and −27.88686. Adding both $d$ channels to $s_{1/2}$ at quadrupole order gives approximately −126.29 and −24.81. This changes a rate by orders of magnitude even when the level displacement is small on the rest-mass scale.

The multichannel projection test uses a localized spherical trial in the coupled problem. At contact it gives $\log_{10}(\Gamma/m_1)=-126.28893$ for ball_R30 and −24.80547 for shell_R18, against −126.28917 and −24.80546 from the phase derivative in the same $s+d_{3/2}+d_{5/2}$ space. The corresponding projected spectral weights are 0.214 and 0.024. Applying the residue correction is essential to this comparison. Including higher multipoles and more angular channels changes the ball rate further. With the complete potential projection at cutoff 16, its log width is −114.249, versus −114.196 at 14 and −113.952 at 12. Radial matching changes this value by less than 0.001 dex. The two contact pole energies at the finest angular cutoff are $-1.283073m_1$ for the ball and $-2.563549m_1$ for the shell. The corresponding shell log width is −24.11483, changing by 0.00014 dex from cutoff 14. These calculations include all potential multipoles through 32 in the cutoff-16 orbital space. At the volume-conserving spherical united endpoint the prescribed field is exactly spherical. The ball gives $E/m_1=-1.66582$, log width −56.888; the shell gives $-2.01325$, log width −31.148.

## Time-dependent production per vacancy

For a basis with a normalized localized state and its orthogonal continuum, removal of the diagonal dynamical phases yields

$$
\dot a_j=-\sum_{k\ne j}a_k\,[\dot d\,\langle j|\partial_d k\rangle+iH_{jk}]
\exp\!\left(i\int^t[E_j-E_k]dt'\right).
$$

The physical amplitude contains both couplings and their interference. The static estimate $P_{\rm stat}=1-\exp[-\int\Gamma(d(t))dt]$ answers the separate question of an instantaneous, incoherent decay. In the calculation for bare cores the asymptotic repulsion is $q_{NN}=Z_m^2\alpha_g$, and the nonrelativistic turning point is $d_{\min}=a+\sqrt{a^2+b^2}$, $a=q_{NN}/(2E_{\rm cm})$. The neutral-atom–ion entrance channel would require its own screened trajectory. For a head-on shell_R18 encounter at the bare contact barrier, the nominal Newtonian relative speed far from contact is $0.756c$; only the turning region is slow. The results include a relativistic central-Coulomb orbit for comparison.

The radial finite-encounter calculation propagates a state unitarily in the time-dependent field and projects it onto the negative-energy continuum of the outgoing Hamiltonian. For the real, time-reflected trajectory, time reversal equates this summed probability to capture from the filled sea into one vacancy. Continuum packets carry their energy-bin weights. Removing either of the two off-diagonal couplings in the moving projected basis yields counterfactual spectra. The two counterfactual probabilities are not additive. For two independently vacant spin partners the mean yield is $2P$, while the probability of at least one pair is $1-(1-P)^2$. [Reinhardt, Müller and Greiner](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.24.103)

| Bare head-on case at contact barrier | Static monopole $P$ per vacancy | Peak instantaneous hole energy $E_k/m_1$ | Available energy $Q/m_1$ |
|---|---:|---:|---:|
| Ball 30 | $4.21\times10^{-146}$ | 0.2325 | 0.2306 |
| Shell 18 | $2.57\times10^{-27}$ | 1.5467 | 0.8430 |

At $E_{\rm cm}/E_{\rm barrier}=1.15$ and $b/R_N=1$, the shell_R18 instantaneous result is $3.91\times10^{-31}$. A prescribed trajectory can supply arbitrary energy. With separated final cores and capture on one isolated atom, the available energy is $Q=E_{\rm cm}-(m_1+e_A)$. A hole carrying momentum must leave recoil momentum in the two heavy fragments. The sharp asymptotic CM limit is $T_{\max}=Q[1-(Q+2m_1)/(2W)]$, $W=2m_2+E_{\rm cm}$. It is $0.21212m_1$ for the ball and $0.75910m_1$ for the shell. An integral cut at this energy is a diagnostic. Recoil and energy exchange on the outgoing trajectory determine the physical spectrum. The midpoint-monopole approximation also loses the localized atomic channel at large separation, especially for magnetic coupling. Endpoint and angular dependence are recorded explicitly. [Greiner and Reinhardt](https://doi.org/10.1063/1.1374961)

The following shell_R18 midpoint spectra are bin averages of $dP/d(E_k/m_1)$ per vacancy at matching separation $8R_N$. Divide by 1500 to obtain $dP/dE_k$ in inverse GeV. The two columns use the contact and grazing trajectories specified above. The bins above the recoil ceiling quantify an external-field effect.

| $E_k/m_1$ bin | Head-on contact | Grazing |
|---|---:|---:|
| 0–0.2 | $9.26\times10^{-43}$ | $5.39\times10^{-43}$ |
| 0.2–0.4 | $2.06\times10^{-40}$ | $9.99\times10^{-41}$ |
| 0.4–0.6 | $9.58\times10^{-28}$ | $6.68\times10^{-26}$ |
| 0.6–0.8 | $1.54\times10^{-16}$ | $9.35\times10^{-16}$ |
| 1.0–1.5 | $1.45\times10^{-11}$ | $1.96\times10^{-11}$ |
| 1.5–2.0 | $6.39\times10^{-13}$ | $8.61\times10^{-13}$ |

For the shell head-on case, splitting the energy mesh at the exact recoil endpoint gives a coherent probability of $3.1884\times10^{-19}$ below $T_{\max}$ and $1.6609\times10^{-15}$ below $Q$. Both cuts use the same prescribed trajectory. Integrated over the full continuum, the gross coherent probability is $1.260\times10^{-11}$, versus $1.229\times10^{-11}$ with only the derivative coupling to the localized channel and $5.409\times10^{-12}$ with only its Hamiltonian coupling. The grazing values are respectively $1.336\times10^{-11}$, $1.311\times10^{-11}$ and $1.779\times10^{-12}$. The counterfactual Hamiltonian-only probability includes finite-duration effects and is distinct from the static width integral. Refining the radial grid changes the head-on coherent probability by 8.5% and the Hamiltonian-only probability by nearly a factor of ten. In electronic U+U the 740 MeV head-on result gives roughly 0.011 after summing two vacancies into this channel, compared with 0.0125 published for capture into all bound states. [Maltsev et al., Table I](https://doi.org/10.1103/PhysRevA.91.032708)

**The entrance state controls the magnetic yield.** In a full two-center ball_R30 calculation at fixed outer separation $4.3R_N$, raising the angular cutoff from 14 to 18 changes the gross single-vacancy probability from $2.1312\times10^{-9}$ to $2.1016\times10^{-9}$ ($2.1018\times10^{-9}$ when simultaneously enlarging the radial box from $270$ to $545\lambda_{C,1}$ with exact angular core quadrature). Holding the Hamiltonian and the Rutherford path fixed for *all* $d\le3.7R_N$, but smoothly turning the velocity on and off farther out in the subcritical interval, gives $2.1026\times10^{-15}$ at cutoff 14. Angular agreement at fixed preparation would miss this six-order effect. These are finite-encounter probabilities for specified states. They do not yet determine the asymptotic free-ion yield. Transported incoming/outgoing atomic states and sea channels are needed for that observable.

## Conserved core volume and shell closures

Use $R_N$ as the unit of length in this paragraph. Put $a=d/(2R_N)$ and $w=a(1-a)$ between coalescence and contact. The core boundary is $\rho^2+q(z)=b^2$. Outside the neck $q=(|z|-a)^2$. Inside $|z|<w$ use a symmetric quartic

$$
q(z)=z^2+a^2-\tfrac14aw(3+6u^2-u^4),\quad u=z/w,\qquad
\tfrac23 b^3+ab^2-\tfrac13a^3+\tfrac15aw^2=\tfrac43 .
$$

The integrated volume is $8\pi/3$ at every $d$; the endpoints are a sphere of radius $2^{1/3}$ and two touching unit spheres. For the shell the total surface charge stays fixed as the area changes. The magnetic Dirac potential is the Poisson potential of this charge distribution. The smooth quartic specifies the surface geometry. Maruhn and Greiner use a joined oscillator as a nuclear mean field, with freedom to vary the neck and deformation. [Maruhn and Greiner](https://doi.org/10.1007/BF01391737)

The charge-two spherical ball threshold is $m_1R=50.5163$, corresponding to an individual conserved-volume radius of **40.0948**. There is also an analytic check on the proposed value 53.795. At that radius the rigid ball satisfies $W\le3\alpha_g/R_N<2$ at *every separation*. Both terms of the threshold form are then nonnegative and its mass term is strictly positive. Shell_R36 obeys the same exclusion through $W\le 2\alpha_g/R_N<2$.

For a deformed Dirac spectrum $e_i(d)$ the shell correction is $\delta E=\sum_{\rm occ}e_i-\int^{\tilde\mu}e\,\tilde g(e)\,de$, where $\int^{\tilde\mu}\tilde g(e)\,de=N_f$. The order-six curvature-corrected smoothing kernel is $e^{-x^2}L_3^{(1/2)}(x^2)/\sqrt\pi$. Width and order scans in the JSON show how the finite spectrum affects this subtraction. To test a shape minimum one must add back the smooth energy and include the charge self-energy and a specified core surface energy $\tau A$. A material fission barrier requires those terms as well as the shell spectrum. [Strutinsky](https://doi.org/10.1016/0375-9474(67)90510-6)

For the ball, a conserved-volume neck puts the crossing at approximately $1.90R_N$ (radius 35) and $0.39R_N$ (radius 40). The latter differs substantially from the rigid-overlap value $1.56R_N$. Shells 28 and 32 first dive outside contact, then **return to the gap** under further compression at $1.4851R_N$ and $1.9916R_N$. Enlarging a fused hollow core while conserving charge can make its potential shallower. The fused spherical shell threshold in constituent units is 27.1425.

The bare-shell scan includes all six requested occupations in both the ball_R60 and shell_R36 overlap models. At $N_f=12$, the shell_R36 correction has a pocket near $0.75R_N$, with sampled rises of 2.75 and 1.06 GeV toward the two ends. For ball_R60 the analogous shell-only pocket is near $1.25R_N$, with rises of 12.82 and 7.47 GeV. None of the twelve complete nine-point Maxwell-plus-occupied-energy curves has an interior minimum at either zero extra tension or the illustrative isolated-drop pressure-balance tension. A self-consistent restricted two-magtron calculation separately tests the effect of their mutual repulsion. In the hollow shell, its zero-extra-tension deformation curve reaches a maximum near $1.75R_N$, 20.69 GeV above the fused sphere and 18.18 GeV above contact on the refined grid. The illustrative isolated-drop tension removes the sampled barrier, and ball_R60 has no corresponding barrier under either assumption. For shell_R36 the apparent shallow minimum at $0.25R_N$ disappears with spatial refinement.

The nine-point overlap curves below record the core surface area $A/R_N^2$, the Maxwell self-energy change $\Delta E_{\rm Coul}(d)=E_{\rm Coul}(d)-E_{\rm Coul}(2R_N)$ relative to touching spheres ($E_{\rm Coul}(2R_N)=1456.01$ GeV for ball_R60 and $2141.19$ GeV for shell_R36), the order-6 Strutinsky shell correction $\delta E_{\rm shell}(d)$ (smoothing width $1.2\gamma_0$) at closed-shell fillings $N_f=2,8,12,20$, the combined zero-tension deformation energy $\Delta E_{\rm tot}(d)=[E_{\rm Coul}(d)+\sum_{i=1}^{N_f}e_i(d)]-[E_{\rm Coul}(2R_N)+\sum_{i=1}^{N_f}e_i(2R_N)]$, the pressure-balanced $N_f=12$ curve $\Delta E_{\rm tot}^{(\tau_{\rm bal})}=\Delta E_{\rm tot}+\tau_{\rm bal}[A(d)-A(2R_N)]$ ($\tau_{\rm bal}R_N^2=20.45$ GeV for ball_R60 and $28.40$ GeV for shell_R36), and the neutral $N_f=2$ restricted Dirac–Hartree curve $\Delta E_{\rm DH}(d)$ (coarse grid $h=0.065R_N$). In both geometries the smooth hundreds-to-thousands-of-GeV variation of the single-particle plus Maxwell energy completely overwhelms the few-GeV Strutinsky shell undulations, preventing any fission-isomer pocket.

**Volume-conserving overlap energetics for `ball_R60` (all energies in GeV):**

| $d/R_N$ | $A/R_N^2$ | $\Delta E_{\rm Coul}$ | $\delta E_{\rm sh}$ ($N_f=2$) | $\delta E_{\rm sh}$ ($8$) | $\delta E_{\rm sh}$ ($12$) | $\delta E_{\rm sh}$ ($20$) | $\Delta E_{\rm tot}$ ($N_f=2$) | $\Delta E_{\rm tot}$ ($12$) | $\Delta E_{\rm tot}$ ($20$) | $\Delta E_{\rm tot}^{(\tau_{\rm bal})}$ ($12$) | $\Delta E_{\rm DH}$ ($N_f=2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 19.948 | +175.48 | −2.79 | −6.47 | +14.03 | −11.38 | −399.00 | −3151.99 | −5340.46 | −3258.00 | −106.93 |
| 0.25 | 19.996 | +173.96 | −2.78 | −6.37 | +12.66 | −11.02 | −396.88 | −3133.35 | −5305.87 | −3238.39 | −106.11 |
| 0.50 | 20.141 | +168.96 | −2.74 | −6.01 | +9.51 | −9.74 | −389.56 | −3068.52 | −5188.40 | −3170.59 | −103.35 |
| 0.75 | 20.396 | +159.63 | −2.65 | −5.25 | +6.33 | −7.02 | −375.13 | −2940.52 | −4961.78 | −3037.38 | −98.11 |
| 1.00 | 20.789 | +144.77 | −2.48 | −3.80 | +3.38 | −1.84 | −350.49 | −2725.11 | −4584.53 | −2813.93 | −89.60 |
| 1.25 | 21.369 | +122.75 | −2.15 | −0.95 | +1.21 | +3.42 | −310.32 | −2383.45 | −3994.82 | −2460.42 | −76.68 |
| 1.50 | 22.203 | +91.76 | −1.39 | +5.37 | +1.87 | +9.29 | −245.29 | −1853.53 | −3092.94 | −1913.44 | −58.01 |
| 1.75 | 23.395 | +50.52 | +1.35 | +2.91 | +2.40 | −2.48 | −138.39 | −1051.95 | −1758.39 | −1087.48 | −32.36 |
| 2.00 | 25.133 | 0.00 | +5.43 | +0.69 | +8.68 | −8.39 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**Volume-conserving overlap energetics for `shell_R36` (all energies in GeV):**

| $d/R_N$ | $A/R_N^2$ | $\Delta E_{\rm Coul}$ | $\delta E_{\rm sh}$ ($N_f=2$) | $\delta E_{\rm sh}$ ($8$) | $\delta E_{\rm sh}$ ($12$) | $\delta E_{\rm sh}$ ($20$) | $\Delta E_{\rm tot}$ ($N_f=2$) | $\Delta E_{\rm tot}$ ($12$) | $\Delta E_{\rm tot}$ ($20$) | $\Delta E_{\rm tot}^{(\tau_{\rm bal})}$ ($12$) | $\Delta E_{\rm DH}$ ($N_f=2$) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 19.948 | +124.76 | −0.46 | −1.49 | +3.33 | −1.98 | +1026.79 | +4954.39 | +7685.45 | +4807.15 | −2.44 |
| 0.25 | 19.996 | +123.00 | +0.34 | +0.77 | +1.40 | −0.07 | +1018.95 | +4906.66 | +7624.87 | +4760.78 | −2.96 |
| 0.50 | 20.141 | +117.39 | +0.51 | +0.09 | +0.67 | −0.98 | +996.65 | +4794.03 | +7461.79 | +4652.27 | −1.77 |
| 0.75 | 20.396 | +107.34 | +0.53 | +0.01 | +0.59 | +0.33 | +965.52 | +4657.27 | +7248.32 | +4522.74 | +1.45 |
| 1.00 | 20.789 | +92.03 | +0.78 | +0.79 | +1.55 | +1.75 | +926.32 | +4497.49 | +6997.75 | +4374.14 | +5.83 |
| 1.25 | 21.369 | +70.75 | +0.73 | +1.01 | +1.64 | +1.47 | +871.07 | +4276.95 | +6657.03 | +4170.05 | +10.80 |
| 1.50 | 22.203 | +43.67 | +0.65 | +1.30 | +1.56 | +1.26 | +785.95 | +3911.20 | +6091.36 | +3828.00 | +15.83 |
| 1.75 | 23.395 | +14.15 | +0.15 | +1.51 | +1.31 | +1.09 | +626.05 | +3126.97 | +4871.44 | +3077.63 | +18.39 |
| 2.00 | 25.133 | 0.00 | −0.22 | +0.64 | 0.00 | +0.10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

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

A direct full-field gap calculation eliminates the lower component with denominator $1+E+W>0$. On the shell_R36 contact grid the finest two axial refinements give $U_+=-576.130$ and $-576.211$ GeV. A separate staggered four-component mesh gives $-576.409$ GeV at spacing $0.016R_N$. Systematically enriching the Gaussian RKB space on shell_R36 from 44 through 136, 316, 356, 436, and 484 positive spinors drives the counterpoised ion well to $-279.35$, $-504.87$, $-539.58$, $-560.45$, $-573.91$, and $-575.08$ GeV, and the neutral $0_g^+$ well to $-73.11$, $-219.92$, $-259.87$, $-276.82$, $-288.33$, and $-290.67$ GeV—converging smoothly toward the continuum-free mesh limit. At the canonical gauge–Higgs soliton scale $m_1 R_N \simeq 1/\alpha_e = 137$, shell_R137 remains strongly bound ($U_+=-164.55$ GeV by axial FEM; $U_{0_g^+}=-63.15$ GeV at 136 spinors and $-75.54$ GeV at 316 spinors), whereas ball_R137 is weakly bound electronically ($U_+=-17.05$ GeV by FEM, $-17.04$ GeV with displaced-oscillator centers; $U_{0_g^+}=-0.0660$ GeV) and unbound against heavy-magnucleus zero-point motion.

**Summary of contact ($d=2R_N$) diatomic CI and $J=0$ nuclear binding across core radii and charges:**

| Core | $Z_m$ | Basis 1 $U_+$ (GeV) | Basis 2 $U_+$ (GeV) | Full-field FEM $U_+$ (GeV) | Basis 1 $U_{0_g^+}$ (GeV) | Basis 2 $U_{0_g^+}$ (GeV) | Basis 2 $U_{0_u^-}$ (GeV) | Confined $J=0$ $E_0$ (GeV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shell 18 (spectator $f=1/2$) | 1 | dived | dived | dived | −394.96 | — | — | −235.49 |
| Shell 36 | 1 | −504.87 | −539.58 | −576.21 | −219.92 | −259.87 | −260.18 | −157.81 (−190.60 B2) |
| Shell 137 | 1 | −135.14 | −145.97 | −164.55 | −63.15 | −75.54 | −75.69 | −52.72 (−63.86 B2) |
| Ball 30 (spectator $f=1/2$) | 1 | dived | dived | dived | −0.636 | — | — | +0.058 (unbound) |
| Ball 60 | 1 | −28.46 | −32.55 | −39.11 | −0.2252 | −0.2298 | −0.2298 | +0.0132 (unbound) |
| Ball 137 | 1 | −11.65 | −13.33 | −17.05 | −0.0647 | −0.0660 | −0.0660 | +0.0020 (unbound) |
| Shell 137 (4-fermion Salpeter) | 2 | — | — | — | −14.59 | −15.46 | — | bound |
| Ball 137 (4-fermion Salpeter) | 2 | — | — | — | −0.319 | −0.404 | — | unbound |

### Nuclear motion on a nonoverlapping Born–Oppenheimer sheet

A minimum at the left endpoint $d=2R_N$ with finite slope does not define a harmonic frequency. For example, $U=-C_6/d^6$ has $U''=-42C_6/d^8$. The positive contact curvature used for a vibrational estimate in Wave 1 had the opposite sign. For a resolved smooth interior minimum the harmonic answer is $\tfrac12\sqrt{U''/\mu}$, with $\mu=m_2/2$. For a contact minimum the continued curve or an explicit boundary condition is necessary.

Here the independent radial calculation imposes an impenetrable boundary at the first usable nonoverlapping sample and a second Dirichlet boundary at the largest sampled distance. In $x=d/R_N$, its $J=0$ kinetic term is $-[m_1^2/(m_2(m_1R_N)^2)]\partial_x^2$. A negative finite-interval eigenvalue gives a localized nuclear trial state on that interpolated BO curve. A positive one leaves larger separations and other core boundary conditions open. Linear and shape-preserving cubic interpolation and two mesh spacings quantify numerical dependence.

For the half-spectator shell_R18 potential the confined $J=0$ level is −235.49 GeV relative to separated atoms; its mean separation is $2.164R_N$. Relative to the 136-spinor BO contact value the nuclear lift is 159.47 GeV. Changing from cubic to linear interpolation moves the level by 5.01 GeV. For the screened ball_R30 potential the contact interaction is attractive (−0.636 GeV), yet the zero-energy Birman–Schwinger trace $\int_{x_0}^\infty (x-x_0)|U_-(x)|dx/K$ is 0.512 with cubic interpolation, where $K=m_1^2/[m_2(m_1R_N)^2]$. Even using the more attractive endpoint value on every sampled interval gives 0.841 when joined to the matched $x^{-6}$ tail. Since this is below unity, that hard-wall pair model has no bound $s$-wave level. The conclusion depends on the tail and the absence of excursions below the sampled envelope.

## Close-packed lattice energies, dielectric stability, and sound

For nearest-neighbor spacing $d$, volume per atom is $V=d^3/\sqrt2$ in fcc and ideal hcp, and $4d^3/(3\sqrt3)$ in bcc. The pair energy is $\tfrac12\sum_{j\ne0}U(r_{0j})$. For $Z_m=1$ the spin-disordered model uses $(U_{0g^+}+3U_{0u^-})/4$. It assumes a nearly degenerate triplet. The four-component spinor calculation also checks the $|\Omega|=1$ component at selected separations. A lattice of twelve bonds per site requires an assumption about spin and shared polarization beyond a singlet two-site CI.

Six one-center Dirac dipole lines supply partial static polarizabilities $a_j=2\alpha_g|\langle0|z|j\rangle|^2/\Delta_j$. Their large- and small-component radial integrals enter with weights $1/9$ and $2/9$ in the two $p$ channels. Then $\alpha_D=\sum a_j$ and $C_6=\tfrac32\sum_{ij}a_i a_j\Delta_i\Delta_j/(\Delta_i+\Delta_j)$. Closure bounds the missing strength. For the charge-two atom, correlated ground and dipole-excited two-particle wavefunctions replace the one-particle lines.

The lattice calculation matches $\alpha_D$ and $C_6$ to an isotropic oscillator with $\omega_0=4C_6/(3\alpha_D^2)$. Let $t_\nu(\mathbf k)$ denote the dimensionless eigenvalues of the conducting-boundary Ewald transform of $(\mathbf I-3\hat r\hat r)/r^3$. For $N_b$ sites in the primitive cell and $y=\alpha_D/d^3$, the dipole energy per atom is

$$
E_{\rm dip}=\frac{\omega_0}{2N_b}\left\langle\sum_\nu
 [\sqrt{1+y t_\nu(\mathbf k)}-1]\right\rangle_{\mathbf k}.
$$

The calculation subtracts the pairwise coupled-oscillator energy before adding this term to the molecular lattice sum. This retains collective terms including the third-order Axilrod–Teller energy without counting dimer dispersion twice. Electronic or elastic negative squared frequencies end the corresponding branch. At shell_R18 and shell_R36 the isolated responses are $\alpha_D/R_N^3=36.992$ and 66.751. The fcc Lorentz–Lorenz criterion $4\pi\alpha_D/(3V)=1$ gives $d_H/R_N=6.029$ and 7.34. The soft Ewald mode independently reaches zero there. A dielectric instability permits polar ordering as well as metallization. These spacings alone do not measure electrical conductivity. [Hermann et al., libMBD](https://doi.org/10.1063/5.0170972)

A hard wall at $2R_N$ defines an exclusion and leaves its microscopic stiffness unspecified. In the conditional EOS the added wall is $U_w=A\exp[-(d/R_N-2)/\ell]$, with $A=Z_m^2\alpha_g/R_N$ in the reference wall runs. If $X=4\pi\alpha_D/(3V)$, density stiffening replaces $\alpha_D$ by $\alpha_D/(1+\eta X)$ and $\omega_0$ by $\omega_0\sqrt{1+\eta X}$. The choices of $A,\ell,\eta$ are model inputs. Strain derivatives of the pair and collective energies give the long-wavelength acoustic dynamical matrix. Angular averaging of its three velocities defines the Debye speed via the inverse cube of the velocities. With $k_D=(6\pi^2/V)^{1/3}$, $E_{\rm ZP}=9\hbar k_D v_D/8$. The collective Debye estimate uses acoustic slopes at long wavelength. A separate finite-wavevector calculation tests the pair-plus-wall force constants, including the optical modes of hcp. The bulk modulus is $V E''(V)=d^2 E''(d)/(9V)$ at zero pressure. It gives $c_{\rm bulk}/c=\sqrt{B/\mathcal E}$ with $\mathcal E=(M_{\rm atom}+E)/V$ in natural units. The longitudinal velocity also depends on shear and direction. We use $1\ {\rm GeV/fm^3}=1.602176634\times10^{35}$ Pa.

**Conditional fcc examples** use the same response stiffening ($\eta=1.5$) and repulsive wall with e-folding length $0.125R_N$. The tabulated branches have real and subluminal sampled acoustic speeds. Rounding indicates calculation precision within the specified model. Changing the wall or the in-medium response changes the physics.

| Core | $d_0/R_N$ | $d_0$ (fm) | $E_{\rm coh}$ (GeV/atom) | $\rho_0$ (g/cm³) | $B_0$ (GeV/fm³) | $B_0$ (Pa) | $c_{\rm bulk}/c$ | $E_{\rm ZP}$ (GeV/atom) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shell 18 (spectator B1) | 2.590 | 0.006133 | 382.9 | $9.05\times10^{25}$ | $2.84\times10^{10}$ | $4.55\times10^{45}$ | 0.748 | 82.4 |
| Shell 36 (B1, 136 spinors) | 2.547 | 0.012065 | 330.7 | $1.40\times10^{25}$ | $2.64\times10^9$ | $4.22\times10^{44}$ | 0.580 | 35.5 |
| Shell 36 (B2, 316 spinors) | 2.506 | 0.011870 | 422.8 | $1.46\times10^{25}$ | $3.94\times10^9$ | $6.31\times10^{44}$ | 0.695 | 43.9 |
| Shell 137 (B1, 136 spinors) | 2.481 | 0.044721 | 151.6 | $3.09\times10^{23}$ | $2.22\times10^7$ | $3.55\times10^{42}$ | 0.358 | 6.54 |
| Shell 137 (B2, 316 spinors) | 2.449 | 0.044140 | 197.9 | $3.20\times10^{23}$ | $3.10\times10^7$ | $4.97\times10^{42}$ | 0.416 | 7.67 |
| Shell 137, $Z_m=2$ | 3.325 | 0.059926 | 0.826 | $2.54\times10^{23}$ | $5.74\times10^4$ | $9.20\times10^{39}$ | 0.0201 | 0.258 |

In the charge-one shells the corresponding hcp energies differ from fcc by 2.98, 1.77 and 0.29 GeV per atom for radii 18, 36 and 137 in basis 1 (1.92 and 0.34 GeV in basis 2 for radii 36 and 137). Those differences are smaller than the basis and short-range uncertainties. In the same wall model none of the balls (`ball_R60`, `ball_R137`, or `ball_R137` at $Z_m=2$, all with $\alpha_D/R_N^3\approx1.000$ and $d_H/R_N=1.809<2$) or bcc lattices has a stable negative-energy stationary point; zero-energy hard-core nuclear scattering gives $a_s/R_N=+0.370$, $-1.874$, and $+1.294$ (one radial node) for `ball_R60`, `ball_R137` ($Z_m=1$), and `ball_R137` ($Z_m=2$). The charge-two shell minimum is also shallower than half its clamped dimer depth.

For shell_R18, shortening the same wall to $0.075R_N$ produces a stationary point with $c_{\rm bulk}=1.40c$. This rules out a causal material interpretation of that stationary point. The shorter-wall shell_R36 example also fails a longitudinal-speed check. The JSON retains such rows as diagnostics. A finite-wavevector pair-plus-wall dynamical matrix includes the hcp optical modes as a separate test. For shell_R36 in the longer-wall fcc example, its full-zone nuclear ZPE is 32.15 GeV, versus 35.53 GeV from the collective-electronic acoustic Debye treatment. Curvature estimates from differencing the same interpolant measure numerical differentiation error. The surface, spin, electronic basis, and screening assumptions are separate uncertainties.

Two variational calculations avoid a fitted repulsive wall. Compact spherical nuclear packets of radius $w\le(d-2R_N)/2$ have disjoint support and kinetic cost $\pi^2/(2m_2 w^2)$ per atom. Using the larger of the two modeled spin energies and averaging the pair interaction over these packets gives negative energies relative to separated atoms in the fcc shell models. On the 136-spinor shell_R36 curve, a simple nearest-neighbor trial at $d=2.125 R_N$ costs 219.3 GeV per atom and gives $E/N\le-597$ GeV. The 316-spinor pair samples on the same interval give $E/N\le-742$ GeV, assuming the shape-preserving interpolation and an attractive tail. This establishes self-binding in the stated pair Hamiltonian. Many-electron saturation, the competition with other phases, and the true elastic constants require additional physics.

A second trial restricts each site to its $s$ state and the normalized bright $p$ superposition. Its energy per atom after minimizing a uniform mixing angle is $-\Delta_b(X-1)^2/(4X)$ for $X=4\pi\alpha_D/(3V)>1$. For disjoint spherical packets the mean-value property of the dipole tensor leaves this electronic expectation unchanged. Including the nuclear kinetic cost gives fcc trial energies of −15.98, −15.59, and −7.02 GeV/atom for shells 18, 36, and 137. These are variational upper bounds for the finite-level electric-dipole Hamiltonian with conducting boundary conditions. They show how a saturating polar state can replace the divergent linear response. Its binding against isolated atoms does not by itself select it over a gas of bound molecules.

### Correlated charge-two atoms

For a charge-two singlet the closed-shell extension uses $H=\sum_i[\sqrt{1+p_i^2}-1+\sum_A V_A]+\alpha_g\sum_{i<j}1/r_{ij}$ in magtron units. Two interacting particles form the atom. The dimer has four antisymmetrized particles and the clamped repulsion is $4\alpha_g/d$. The spin-independent Salpeter kinetic and the finite orbital set are approximations specific to this extension. Bipolar spherical harmonics resolve the two-particle atom, using the exact radial Coulomb multipoles $r_<^k/r_>^{k+1}$. For the dipole weights $w_i=|\langle i|z_1+z_2|0\rangle|^2$, $\alpha_D=2\alpha_g\sum_i w_i/\Delta_i$ and $C_6=6\alpha_g^2\sum_{ij}w_iw_j/(\Delta_i+\Delta_j)$. In a harmonic ball the analytic checks are $\alpha_D=R_N^3$ and the nonrelativistic single-mode $C_6/R_N^6=(3/4)m_1\sqrt{2\alpha_g/(m_1R_N)^3}$.

At radius 137 the finest atomic results give $\alpha_D/R_N^3=0.99976$ for the ball and 4.47856 for the shell, with $C_6/R_N^6=5.770$ and 46.799 GeV. The baseline four-fermion counterpoised contact energies are −0.319 and −14.588 GeV. A second radial $p$ function gives −0.404 and −15.463 GeV. Exact diagonalization of the two-fermion singlet reference is important for the subtraction, where a converged excited fragment root can shift an apparent well by tens of GeV. The common atomic refinement used in the two EOSs gives fcc dielectric onsets at $1.809R_N$ and $2.985R_N$. Only the latter is accessible before contact. The bare two-center fields for these two radius-137 cases satisfy the subcritical depth bound. Atomic response is also tabulated for charge-two ball_R60 and shell_R36; four-fermion crystal EOSs were evaluated for the two radius-137 profiles.

## Crystal band diving and the electrostatic zero

An unscreened sum over twelve nearest nuclei cannot give the electrostatic energy at a neutral lattice site. Its omitted resident charge produces a contribution of the same order, and the vacuum alignment of a bulk periodic potential must be specified. Here each nucleus is compensated by a spherical cloud with the same total charge. Its radius $L=(3V/4\pi)^{1/3}$ makes the cell neutral and gives a specified zero outside each complete cloud–core pair. Bloch calculations use the actual periodic fcc sum. Spherical Wigner–Seitz calculations with $F(L)=0$ and $G(L)=0$ provide two independent radial boundary comparisons.

There is an all-momenta test. If the periodic potential takes values in $[V_{\min},V_{\max}]$, center the free Dirac operator at $(V_{\min}+V_{\max})/2$. Its perturbation has norm at most $(V_{\max}-V_{\min})/2$, so $(-1+V_{\max},1+V_{\min})$ is free of spectrum whenever its endpoints are in increasing order. Continuously scaling the potential to zero identifies the electron-connected band. For the **uniform compensation** model, geometrical bounds on the overlapping cloud tails give $\mathrm{osc}(V)\le Z_m\alpha_g/R_N$ for shells and $\le3Z_m\alpha_g/(2R_N)$ for balls throughout the requested nonoverlap domain. Both the band-gap bound and the location of its lower electron edge relative to the specified vacuum are tested in the JSON.

| Charge-one fcc core at contact | Lower bound on global gap over nonoverlap ($m_1$) | Computed $\Gamma$-point electron energy ($m_1$) |
|---|---:|---:|
| Shell 18 | 0.0967 | 1.02531 |
| Shell 36 | 1.0484 | 1.00685 |
| Shell 137 | 1.7499 | 1.00058 ($F(L)=0$ cell) |
| Ball 60 | 1.1435 | 0.92800 |
| Ball 137 | 1.6249 | 0.96704 ($F(L)=0$ cell) |

At $Z_m=2$ the uniform-cloud nonoverlap global gap lower bounds remain positive as well: $1.4999m_1$ for `shell_R137` and $1.2498m_1$ for `ball_R137` ($0.0967m_1$ and $0.2871m_1$ for `shell_R36` and `ball_R60`).

For shell_R18 the sampled $\Gamma$, X, L energies are 1.02531, 1.02601, 1.02583 at the finest plane-wave resolution. Sampling symmetry points alone would leave the rest of the Brillouin zone open; the norm estimate supplies the missing exclusion. With frozen isolated $1s$ charge compensating each nucleus, the spherical nodeless $\kappa=-1$ edge remains above threshold. In the full periodic model the gap estimate becomes inconclusive for shell_R18 and ball_R60. A finite pressure of spontaneous discharge is undetermined by these data. The uniform-cloud model has **no such pressure before contact**. Its contact density bounds and the conditional EOS densities use different mass conventions, identified in the JSON. Beyond contact the charge distribution of simultaneously deforming sites, their electron-addition energies, and the vacuum level at the material surface are required.

A neutral $Z_m=2$ atom fills both $1s$ spin states. A neutral $Z_m=1$ lattice supplies one fermion per site to a spin-degenerate band. Emission requires an available final state and an energetically allowed separated antiparticle. A band bottom computed in the field of twelve bare nuclei would answer neither question.

## Reproducing the calculations

Both programs use Python 3.12, NumPy and SciPy. The exterior Coulomb functions use python-flint, and the molecular calculations use PySCF. The reported independent electronic FCI run used PySCF 2.15.1. From the repository root:

```sh
python src/supercritical_molecules.py
python src/shell_core_solid.py
```

The defaults write the two named JSONs in `results/`. Each program also accepts `--section` and `--output`. The static scattering data can be reused when recalculating the trajectories, and the molecular curves can be reused to recompute nuclear motion or the lattice EOS. For example:

```sh
python src/supercritical_molecules.py --section collision_spectra \
  --inputs results/supercritical_molecules_results.json --output collisions.json
python src/shell_core_solid.py --section nuclear_motion \
  --inputs results/shell_core_solid_results.json --output nuclear-motion.json
```

The models use the stipulated $m_1=1.5$ TeV, $m_2=10Z_m$ TeV, and long-range Dirac magnetic coupling. “Radius 137” identifies an extended-source geometry in these calculations. A gauge–Higgs soliton would also determine the source stress, response to overlap and coupling of the light species. Those properties are inputs to the material interpretation here.
