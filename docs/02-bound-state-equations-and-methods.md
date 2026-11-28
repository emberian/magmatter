# Strong-Coupling Two-Body Bound-State Problem: Equations and Attack Methods

This document completes the second half of the first hard problem in `START.md`: stating the relativistic two-body bound-state problem for magnetic hydrogen ("maghydrogen") at strong magnetic coupling $\alpha_g = \frac{1}{4\alpha_e} \approx 34.259$ as exact equations, and analyzing the concrete computational methods capable of attacking it—including explicit data structures, computational costs, and physical/numerical failure modes.

---

## 1. Degrees of Freedom, Units, and Short-Distance Regularization

We work in rationalized Heaviside–Lorentz natural units ($\hbar = c = 1$, $\alpha_e = \frac{e^2}{4\pi} = (137.035999084)^{-1}$, $e g_D = 2\pi$) with minimal ($n = 1$) Dirac magnetic coupling

$$\alpha_g = \frac{g_D^2}{4\pi} = \frac{1}{4\alpha_e} = 34.25899977.$$

Consider the simplest "magatom" (**magnetic hydrogen**, $Z_m = 1$, generalized to magnuclear charge $Z_m \in \{1, \dots, 12\}$):

- **Particle 1 ("magtron", $M^-$)**: spin-$1/2$ fermion of rest mass $m_1 = 1.5\text{ TeV}$ (or $0.5\text{ TeV}$ in Campbell's 2008 parameter set), magnetic charge $g_1 = -g_D$, electric charge $0$, core scale $R_1$.
- **Particle 2 ("magnucleus", $N^{+Z_m}$)**: spin-$1/2$ fermion of rest mass $m_2 = 10\,Z_m\text{ TeV}$, magnetic charge $g_2 = +Z_m g_D$, electric charge $0$, core scale $R_2$. (If the magnucleus is instead taken to be spin-$0$, its propagator, two-photon seagull vertices, and total-$J$ coupling change accordingly; recoil differences between spin-$0$ and spin-$1/2$ heavy sources are suppressed when $|\vec{p}| \ll m_2$, where $m_1 / m_2 = 0.15 / Z_m$.) Because $M^-$ and $N^{+Z_m}$ are postulated to carry distinct conserved topological charges, $s$-channel annihilation ($M^- + N^{+Z_m} \nrightarrow n\gamma$) is absent; this distinguishes maghydrogen from equal-species monopolium ($M^- + \bar{M}^+ \to n\gamma$).

### Why Core Structure Must Enter the Equations from the Start

At $A \equiv Z_m \alpha_g \approx 34.26\,Z_m$, **no point-like relativistic Coulomb bound-state equation is well-posed without short-distance boundary/core data**:

- In the point-like one-body Dirac equation, the radial power-law exponent at $r \to 0$ is $\gamma_\kappa = \sqrt{\kappa^2 - A^2}$. The minimal radial Dirac operator already loses essential self-adjointness at $\gamma_\kappa < 1/2$, and $\gamma_\kappa$ becomes **imaginary for every angular-momentum channel $0 < |\kappa| < A$**—covering $|\kappa| \in \{1, \dots, 34\}$ ($j \le 67/2$) at $Z_m = 1$ and $|\kappa| \le 411$ at $Z_m = 12$—causing relativistic fall-to-the-center (Pomeranchuk & Smorodinsky 1945; Godunov, Machet & Vysotsky 2017, Eq. 29).
- In the point-like spinless relativistic Salpeter equation, $\sqrt{p^2 + m_1^2} + \sqrt{p^2 + m_2^2} - \frac{A}{r}$ becomes unbounded below for $A > \frac{4}{\pi} \approx 1.2732$ (Herbst 1977; $\frac{2}{\pi} \approx 0.6366$ in the infinite-heavy-mass limit $m_2 \to \infty$), and spinor Salpeter–Breit operators collapse at $O(1)$ coupling in low-$J$ channels (Hardekopf & Sucher 1985).
- In the point-like equal-mass massless-exchange ladder Bethe–Salpeter equation at $P_\mu = 0$, the Bessel scaling index $\nu = \sqrt{1 - 4\lambda}$ with $\lambda = A/\pi$ in Feynman gauge (Goldstein 1953, Eqs. 22–23; $4\lambda \to 3\lambda$ in Landau gauge) becomes imaginary for $A > \frac{\pi}{4} \approx 0.7854$, while the quenched massless Landau-gauge rainbow gap equation for species $a$ bifurcates above $\alpha_{g,a} = \frac{\pi}{3} \approx 1.0472$ (Miransky 1985).

Accordingly, a physically complete formulation requires short-distance core structure. For a point probe moving in the field of one extended spherical source of scale $R$ (or for two extended sources whose momentum-space form factors multiply as $F_1(Q^2; R_1) F_2(Q^2; R_2)$, with geometric non-overlap contact distance $R_1 + R_2$ for compact supports), three standard static potentials $V_V(r; R)$ and spatial Fourier transforms $\widetilde{V}_V(\vec{Q}^2) = -\frac{4\pi A}{\vec{Q}^2}\,\mathcal{F}_V(\vec{Q}^2; R)$ from the monopolium and supercritical-Dirac literature are:

1. **Uniformly charged shell / hollow core** (Barrie, Sugamoto & Yamashita 2016, Eq. 73; Godunov et al. 2017, Eq. 4):
   $$V_V^{\text{shell}}(r; R) = -A \begin{cases} 1/R, & r < R, \\ 1/r, & r \ge R, \end{cases} \qquad \mathcal{F}_V^{\text{shell}}(Q^2; R) = \frac{\sin(QR)}{QR}.$$
2. **Smooth harmonic interior / uniformly charged ball** (Beneš, Blaschke & Cho 2025, Eq. 37):
   $$V_V^{\text{ball}}(r; R) = -A \begin{cases} \frac{1}{2R}\left(3 - \frac{r^2}{R^2}\right), & r < R, \\ 1/r, & r \ge R, \end{cases} \qquad \mathcal{F}_V^{\text{ball}}(Q^2; R) = \frac{3\big(\sin(QR) - QR\cos(QR)\big)}{(QR)^3}.$$
3. **Schiff–Goebel exponential core** (Epele et al. 2008, Eq. 9):
   $$V_V^{\text{exp}}(r; R) = -\frac{A}{r}\left(1 - e^{-r/R}\right), \qquad \mathcal{F}_V^{\text{exp}}(Q^2; R) = \frac{1}{1 + Q^2 R^2}.$$

To test the May 2014 revision alongside pure magnetic dynamics, we also include an optional **Lorentz-scalar Higgs Yukawa exchange** of scalar mass $m_S$ and asymptotic Yukawa coupling $\alpha_S = \frac{y_1 y_2}{4\pi}$, regularized at core scale $R$ ($b \equiv m_S + 1/R$):

$$V_S(r; m_S, R) = -\frac{\alpha_S}{r}\,e^{-m_S r}\left(1 - e^{-r/R}\right), \qquad \widetilde{V}_S(Q^2) = -4\pi\alpha_S\left(\frac{1}{Q^2 + m_S^2} - \frac{1}{Q^2 + b^2}\right) = -\frac{4\pi\alpha_S}{Q^2 + m_S^2}\,\mathcal{F}_S(Q^2),$$

where $\mathcal{F}_S(Q^2) = \frac{b^2 - m_S^2}{Q^2 + b^2}$ preserves the long-range Yukawa residue at $Q^2 = -m_S^2$ and approaches $(1 + Q^2 R^2)^{-1}$ as $m_S R \to 0$.

---

## 2. The Bound-State Equations

### 2.1 Underlying Dual Gauge Theory (Zwanziger Action + Core Form Factors)

In Zwanziger's two-potential formulation in Minkowski space $g_{\mu\nu} = \text{diag}(1, -1, -1, -1)$ with spacelike unit vector $\eta^\mu$ ($\eta^2 = -1$), $F_{\mu\nu} = \partial_\mu A_\nu - \partial_\nu A_\mu$, $G_{\mu\nu} = \partial_\mu B_\nu - \partial_\nu B_\mu$, $\tilde{F}_{\mu\nu} = \frac{1}{2}\varepsilon_{\mu\nu\rho\sigma}F^{\rho\sigma}$ ($\varepsilon_{0123} = +1$), the local gauge-plus-matter Lagrangian (Zwanziger 1971; Barrie et al. 2016, Eqs. 3–6) extended with nonlocal core form-factor convolutions $\mathcal{F}_a$ and neutral scalar $\phi$ is

$$\begin{aligned}
\mathcal{L} &= +\frac{\eta^\mu \eta^\lambda g^{\nu\rho}}{2}\Big(F_{\mu\nu}F_{\lambda\rho} + G_{\mu\nu}G_{\lambda\rho} + F_{\mu\nu}\tilde{G}_{\lambda\rho} - G_{\mu\nu}\tilde{F}_{\lambda\rho}\Big) \\
&\quad + \sum_{a=1,2} \bar{\psi}_a \Big(i\gamma^\mu \partial_\mu - g_a \gamma^\mu (\mathcal{F}_a * B)_\mu - m_a - y_a (\mathcal{F}_{S,a} * \phi)\Big)\psi_a \\
&\quad + \mathcal{L}_{\text{SM}}(A_\mu, W_\mu^\pm, Z_\mu, H, \chi_f) + \frac{1}{2}(\partial_\mu \phi)^2 - \frac{1}{2}m_S^2 \phi^2.
\end{aligned}$$

(Checking $\eta^\mu = (0, 0, 0, 1)$ and $F_{30} = E_z$ confirms $+\frac{1}{2}\eta^3\eta^3 g^{00} F_{30}^2 = +\frac{1}{2} E_z^2$.) Integrating out light electrically charged loops at momentum transfers $Q^2 \ll m_1^2$ replaces the bare magnetic coupling $g_D^2 = 4\pi\alpha_g(0)$ by the running antishielded coupling $4\pi\alpha_g(Q^2) = \frac{\pi}{\alpha_e(Q^2)}$ (Goebel & Thomaz 1984). Keeping $g_D$ fixed at its infrared value and absorbing running into $\alpha_g(q^2)$, the dressed Euclidean Landau-gauge magnetic photon propagator in the conserved-current magnetic subsector (where $\eta^\mu$-dependent longitudinal terms drop out of on-shell amplitudes) is

$$g_D^2 D_{\mu\nu}^{(B)}(q) = \frac{4\pi\alpha_g(q^2)}{q^2 \big[1 + \Pi_m(q^2)\big]}\left(\delta_{\mu\nu} - \frac{q_\mu q_\nu}{q^2}\right),$$

where $\Pi_m(q^2)$ denotes magnetic vacuum polarization from virtual monopole loops. Note an important distinction between two covariantizations of the core form factor in Euclidean four-space:

- **Rest-frame 3D soliton core**: $F_a(q_\perp^2; R_a)$ depends only on the spatial projection $q_\perp^\mu = q^\mu - \frac{(q\cdot P)P^\mu}{P^2}$ orthogonal to total four-momentum $P^\mu$, reflecting a time-independent spatial soliton density in the center-of-mass frame.
- **4D Pauli–Villars / Euclidean core**: $F_a(q^2; R_a)$ depends on $q^2 = q_\perp^2 + q_4^2$, equivalent to subtracting a massive vector mode of mass $1/R_a$ and suppressing energy transfers $|q_4| \gg 1/R_a$.

---

### 2.2 Equation I: Coupled Euclidean Dyson–Schwinger and Bethe–Salpeter System

Let $P = (0, 0, 0, i M_B)$ be the total Euclidean four-momentum in the bound-state rest frame ($P^2 = -M_B^2$), and let $p$ be the relative Euclidean four-momentum with $\eta_1 = \frac{m_1}{m_1 + m_2}$, $\eta_2 = \frac{m_2}{m_1 + m_2}$ ($p_1 = p + \eta_1 P$, $p_2 = -p + \eta_2 P$).

1. **Dressed Constituent Propagators (Gap Equations)**:
   $$S_a^{-1}(p) = i\gamma\cdot p\,A_a(p^2) + B_a(p^2) = Z_{2,a}(i\gamma\cdot p + m_{0,a}) + \Sigma_a(p),$$
   $$\Sigma_a(p) = \int \frac{d^4 k}{(2\pi)^4}\left[ g_a^2 |F_a(p-k)|^2 D_{\mu\nu}^{(B)}(p-k)\,\gamma_\mu S_a(k)\Gamma_\nu^{(a)}(k,p) - y_a^2 |F_{S,a}(p-k)|^2 D_S(p-k)\,S_a(k)\Gamma_S^{(a)}(k,p)\right],$$
   with bare $D_{\mu\nu}^{(B)}(q) = \frac{\alpha_g(q^2)/\alpha_g(0)}{q^2[1+\Pi_m(q^2)]}(\delta_{\mu\nu} - \frac{q_\mu q_\nu}{q^2})$ and $D_S(q) = (q^2 + m_S^2)^{-1}$.

2. **Homogeneous Four-Dimensional Bethe–Salpeter Equation**:
   Using charge conjugation $C\gamma_\mu^T C^{-1} = -\gamma_\mu$ to reverse the second fermion line ($C S_2^T(p_2) C^{-1} = S_2(-p_2) = S_2(p - \eta_2 P)$), define the $4 \times 4$ matrix wave function $\chi(k; P) \equiv S_1(k + \eta_1 P)\,\Gamma(k; P)\,S_2(k - \eta_2 P)$. The homogeneous Bethe–Salpeter equation reads

   $$\Gamma(p; P) = \int \frac{d^4 k}{(2\pi)^4} \, \mathcal{K}\big[p, k; P;\, \chi(k; P)\big].$$

   Because transposing the particle-2 vector vertex supplies a minus sign ($C \gamma_\nu^T C^{-1} = -\gamma_\nu$) while $g_1 g_2 = -Z_m g_D^2 < 0$, the rainbow-ladder + crossed-box kernel with $q = p - k$ is

   $$\begin{aligned}
   \mathcal{K}[p, k; P; \chi(k)] &= -4\pi Z_m \alpha_g(q^2) \frac{\mathcal{F}_V(q; R)}{q^2[1 + \Pi_m(q^2)]}\left(\delta_{\mu\nu} - \frac{q_\mu q_\nu}{q^2}\right)\gamma_\mu \chi(k) \gamma_\nu \\
   &\quad + 4\pi \alpha_S \frac{\mathcal{F}_S(q; R)}{q^2 + m_S^2}\,\chi(k) + \mathcal{K}_{\text{crossed}}^{(2\gamma)}[p, k; P; \chi(k)].
   \end{aligned}$$

   (Sign check in the static limit: on the positive-energy rest block $\chi \propto (1 + \gamma_4)\gamma_5$, $\gamma_4 \chi \gamma_4 = -\chi$, so the $-4\pi Z_m \alpha_g$ vector prefactor produces $+4\pi Z_m \alpha_g\,\chi$, adding constructively to the $+4\pi\alpha_S\,\chi$ scalar attraction.) Discrete bound states below continuum threshold satisfy $\lambda_n(M_B^2) = 1$ with positive canonical Nakanishi norm.

---

### 2.3 Equation II: Equal-Time Salpeter (RPA) and No-Pair Salpeter–Breit Equations

In the center-of-mass frame ($\vec{p}_1 = +\vec{p}$, $\vec{p}_2 = -\vec{p}$) with unreversed 16-component equal-time wave function $\Phi(\vec{p})$, define for any momentum $\vec{q}$ the single-particle Dirac Hamiltonian $h_a(\vec{q}) = \vec{\alpha}_a\cdot\vec{q} + \beta_a m_a$, energy $E_a(q) = \sqrt{q^2 + m_a^2}$, and orthogonal Casimir projectors

$$\Lambda_a^s(\vec{q}) = \frac{E_a(q) + s\,h_a(\vec{q})}{2 E_a(q)}, \qquad s \in \{+, -\}, \qquad \Lambda_a^+(\vec{q}) + \Lambda_a^-(\vec{q}) = I_4, \quad \Lambda_a^+(\vec{q})\Lambda_a^-(\vec{q}) = 0.$$

Evaluating particle 1 at $+\vec{p}$ and particle 2 at $-\vec{p}$, set $\Phi^{\pm\pm}(\vec{p}) \equiv \Lambda_1^\pm(\vec{p})\Lambda_2^\pm(-\vec{p})\Phi(\vec{p})$. Integrating out relative energy for an instantaneous interaction yields the **Full Salpeter Equation** ($\Phi^{+-} = \Phi^{-+} = 0$):

$$\begin{aligned}
\big[M_B - E_1(p) - E_2(p)\big]\Phi^{++}(\vec{p}) &= +\Lambda_1^+(\vec{p})\Lambda_2^+(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\big(\Phi^{++}(\vec{k}) + \Phi^{--}(\vec{k})\big), \\
\big[M_B + E_1(p) + E_2(p)\big]\Phi^{--}(\vec{p}) &= -\Lambda_1^-(\vec{p})\Lambda_2^-(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\big(\Phi^{++}(\vec{k}) + \Phi^{--}(\vec{k})\big),
\end{aligned}$$

with Coulomb–Breit–Yukawa momentum-space kernel ($\vec{q} = \vec{p} - \vec{k}$, $q = |\vec{q}|$):

$$\mathcal{V}(\vec{q}) = -4\pi Z_m \alpha_g(q^2)\frac{\mathcal{F}_V(q^2; R)}{q^2}\left[I_1 \otimes I_2 - \left(\vec{\alpha}_1\cdot\vec{\alpha}_2 - \frac{(\vec{\alpha}_1\cdot\vec{q})(\vec{\alpha}_2\cdot\vec{q})}{q^2}\right)\right] - \frac{4\pi\alpha_S \mathcal{F}_S(q^2; R)}{q^2 + m_S^2}\,\beta_1 \otimes \beta_2.$$

(For constant $\alpha_g$ and $\mathcal{F}_V \equiv 1$, inverse Fourier transforming $\frac{4\pi}{q^2}(\delta_{ij} - \frac{q_i q_j}{q^2})$ yields $+\frac{Z_m\alpha_g}{2r}\big[\vec{\alpha}_1\cdot\vec{\alpha}_2 + (\vec{\alpha}_1\cdot\hat{r})(\vec{\alpha}_2\cdot\hat{r})\big]$.)

Restricting to $\Phi^{++}$ gives the **No-Pair Salpeter–Breit (Hardekopf–Sucher) Equation**:

$$\big[E_1(p) + E_2(p)\big]\Phi^{++}(\vec{p}) + \Lambda_1^+(\vec{p})\Lambda_2^+(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\Phi^{++}(\vec{k}) = M_B \Phi^{++}(\vec{p}),$$

which is Hermitian and bounded below for bounded regularized kernels, whereas the indefinite-metric RPA Salpeter operator develops complex/tachyonic eigenvalues when pair-mixing $\Phi^{--}$ closes the gap.

---

### 2.4 Equation III: Finite-Core Relativistic Dirac Equation and Supercritical Vacuum Diving

In the fixed-magnucleus limit ($m_2 = 10\,Z_m\text{ TeV} \gg m_1 = 1.5\text{ TeV}$), writing the four-spinor in spherical spinors $\Omega_{\kappa m}(\hat{r})$ with $\kappa = \mp(j + 1/2) \in \mathbb{Z}\setminus\{0\}$ as

$$\psi_{\kappa m}(\vec{r}) = \frac{1}{r}\begin{pmatrix} G_\kappa(r)\,\Omega_{\kappa m}(\hat{r}) \\ i F_\kappa(r)\,\Omega_{-\kappa m}(\hat{r}) \end{pmatrix}, \qquad \int_0^\infty \big(|G_\kappa(r)|^2 + |F_\kappa(r)|^2\big)\,dr = 1,$$

gives the coupled radial Dirac system for $H_D = -i\vec{\alpha}\cdot\vec{\nabla} + \beta\big(m_1 + V_S(r)\big) + V_V(r)$:

$$\begin{aligned}
\frac{dG_\kappa}{dr} + \frac{\kappa}{r}G_\kappa - \big[\varepsilon + m_1 + V_S(r) - V_V(r)\big]F_\kappa &= 0, \\
\frac{dF_\kappa}{dr} - \frac{\kappa}{r}F_\kappa + \big[\varepsilon - m_1 - V_S(r) - V_V(r)\big]G_\kappa &= 0.
\end{aligned}$$

Setting $G_\kappa = \rho\cos\theta$, $F_\kappa = \rho\sin\theta$ yields the exact bounded Prüfer phase equation

$$\frac{d\theta}{dr} = \frac{\kappa}{r}\sin(2\theta) - \big[\varepsilon - V_V(r)\big] + \big[m_1 + V_S(r)\big]\cos(2\theta),$$

with $\partial\theta'/\partial\varepsilon = -1 < 0$. This separates vector magnetic binding from scalar Higgs binding:

- **Vector potential $V_V(r) < 0$**: shifts $\varepsilon \to \varepsilon - V_V(r)$. Discrete bound states live in $-m_1 < \varepsilon < +m_1$ ($0 < E_{\text{bind}} = m_1 - \varepsilon < 2 m_1$). At the **critical core radius $R_{\text{crit}}(Z_m, n_r, \kappa)$** where $\varepsilon = -m_1$ ($E_{\text{bind}} = 2 m_1 = 3.0\text{ TeV}$), the vacant bound state **dives into the lower continuum** as a second-sheet pole $\varepsilon = -\xi + i\gamma/2$ ($\xi > m_1, \gamma > 0$; Godunov et al. 2017, Eqs. 27–28). With two-body recoil included, spontaneous vacuum pair discharge $N^{+Z_m} \to (N^{+Z_m} M^-)_{\text{bound}} + \bar{M}^+$ is kinematically open whenever $m_2 > M_{(NM)} + m_1$. For $Z_m > 1$ with $N$ already bound magtrons, each subsequent spontaneous discharge step requires the many-body incremental mass condition $M_N > M_{N+1} + m_1$ in a self-consistent Dirac–Hartree–Fock calculation (accounting for direct $\alpha_g$ repulsion, exchange, and Pauli shell capacities $2j + 1$).
- **Pure Lorentz-scalar potential $V_S(r) < 0$ ($V_V \equiv 0$)**: charge conjugation maps $(\varepsilon, \kappa) \leftrightarrow (-\varepsilon, -\kappa)$, so the spectrum is symmetric about $\varepsilon = 0$ and bound levels approaching $\varepsilon = 0$ from above never cross $\varepsilon = -m_1$ into the lower continuum.

---

### 2.5 Equation IV: Quenched All-Orders Feynman–Schwinger Worldline Equation

For spinless (Klein–Gordon) constituents coupled solely to the Gaussian magnetic gauge field $B_\mu$ (with core form factors $F_a$), integrating out $B_\mu$ analytically sums **all** planar and crossed multi-photon exchanges to infinite order in $\alpha_g$. In rationalized units ($g_1 = -g_D$, $g_2 = +Z_m g_D$, $g_D^2 = 4\pi\alpha_g$), the Euclidean two-body Green's function over Schwinger proper times $s_1, s_2 > 0$ is

$$G(x_1, x_2; y_1, y_2) = \int_0^\infty \frac{ds_1}{2}\int_0^\infty \frac{ds_2}{2}\, e^{-\frac{1}{2}(m_1^2 s_1 + m_2^2 s_2)} \int_{y_1}^{x_1}\mathcal{D}z_1 \int_{y_2}^{x_2}\mathcal{D}z_2\, e^{-S_0[z_1, z_2] - S_{\text{int}}^V[z_1, z_2]},$$

with $S_0 = \frac{1}{2}\int_0^{s_1}\dot{z}_1^2\,d\tau_1 + \frac{1}{2}\int_0^{s_2}\dot{z}_2^2\,d\tau_2$ and exact Gaussian gauge action $-\frac{1}{2}(J_1 + J_2, D^{(B)}(J_1 + J_2))$:

$$S_{\text{int}}^V[z_1, z_2] = -4\pi Z_m \alpha_g \int_0^{s_1} d\tau_1 \int_0^{s_2} d\tau_2\, \dot{z}_1^\mu \dot{z}_2^\nu\, D_{\mu\nu}^{(12)}\big(z_1(\tau_1) - z_2(\tau_2)\big) + \sum_{a=1,2} \frac{g_a^2}{2}\int_0^{s_a} d\tau \int_0^{s_a} d\tau'\,\dot{z}_a^\mu \dot{z}_a^\nu\, D_{\mu\nu}^{(aa)}\big(z_a(\tau) - z_a(\tau')\big),$$

where $D^{(ab)}$ folds $F_a F_b$ with $D^{(B)}$, and the $g_a^2/2 = 2\pi\alpha_{g,a}$ self-interaction terms renormalize the constituent masses $m_a$ and must be subtracted consistently when extracting binding energies. Extending Equation IV to spin-$1/2$ Dirac fermions and scalar Yukawa exchange requires contracting the spin-connection insertions $\frac{i}{4}g_a \sigma_{\mu\nu} G_{\mu\nu}$ through the *same* $B_\mu$ Gaussian integral (generating spin–orbit and spin–spin contractions) and treating $(m_a + y_a \phi)^2 - i\gamma\cdot\partial(y_a \phi)$ rather than classical arc length.

---

## 3. Concrete Attack Methods: Data Structures, Costs, and Failure Modes

*(Resource counts below state matrix dimensions, storage footprints, and leading operation scaling; measured wall-clock runtimes from our actual runs are reported in `docs/03-spectrum-and-chemistry.md`.)*

### Method 1: Prüfer-Phase Shooting & Dual-Kinetic-Balance (DKB) Spectral Basis

Attacks **Equations II and III** (Finite-Core Dirac, No-Pair Salpeter–Breit, Full Salpeter RPA, and spherical Dirac–Hartree–Fock).

- **Data structures**:
  - *1D Finite-Core Dirac*: Unwrapped Prüfer phase state $(\theta(r), \ln\rho(r)) \in \mathbb{R}^2$ integrated outward from $r_{\min} \ll R$ (with analytic regular series) and inward from $r_{\max} = r_{\text{match}} + 28/\sqrt{m_1^2 - \varepsilon^2}$, matched by Brent root-finding on $\theta_{\text{out}} - \theta_{\text{in}} = -n_r \pi$. For matrix variational cross-checks, a **Dual-Kinetic-Balance B-spline basis** (Shabaev et al. 2004) uses *both* paired spinor families $\binom{B_i(r)}{\frac{1}{2m_1}(\partial_r + \frac{\kappa}{r})B_i(r)}$ and $\binom{\frac{1}{2m_1}(\partial_r - \frac{\kappa}{r})B_i(r)}{B_i(r)}$ ($i = 1, \dots, N_b$), giving block-banded symmetric $2N_b \times 2N_b$ matrices $(H, S)$.
  - *Partial-Wave Salpeter / Salpeter–Breit*: Rational Gauss–Legendre momentum grid $p = p_0 \frac{1+x}{1-x}$ ($N_p = 96\text{–}200$). At fixed $(J, P)$, $\Phi^{++}$ spans $1$ channel for $J = 0$ ($^1S_0$ for $0^-$, $^3P_0$ for $0^+$) and $2$ channels for $J \ge 1$, giving dense Hermitian matrices of size $N_p \times N_p$ or $2N_p \times 2N_p$ (`< 3 MB` in `float64`) for No-Pair and doubled $2N_{\text{ch}} N_p \times 2N_{\text{ch}} N_p$ pseudo-Hermitian RPA matrices $\begin{pmatrix} A & B \\ -B^\dagger & -D \end{pmatrix}$ for Full Salpeter.
- **Costs**: $O(N_{\text{steps}} N_{\text{brent}})$ scalar ODE evaluations per Dirac level; $O(N_p^2 N_z)$ kernel contractions plus $O((N_{\text{ch}} N_p)^3)$ dense eigensolve per $(J, P)$ Salpeter channel.
- **Failure modes**:
  1. *Spurious intruder states*: Naive unpaired upper/lower spline bases violate kinetic balance; the two-family DKB basis or Prüfer phase integration avoids these in the $(-m_1, +m_1)$ gap.
  2. *Unprojected continuum mixing*: In multiparticle or external-field Dirac Hamiltonians with independent constituent momenta, $(+-)$ and $(-+)$ mixed-energy states span $(-\infty, +\infty)$ (Brown–Ravenhall dissolution); even at fixed center-of-mass momentum $\vec{p}_1 = -\vec{p}_2$, unprojected 16-component operators mix positive-energy states into lower/mixed continua, so Casimir projection is required for a bounded-below Hermitian reduction.
  3. *Instantaneous single-photon truncation*: Misses retardation, crossed two-photon boxes, and dynamical self-energy/vacuum-polarization loops.

---

### Method 2: Coupled Euclidean Dyson–Schwinger & Bethe–Salpeter Solver

Attacks **Equation I** (4D covariant bound states with dressed propagators and retarded exchange).

- **Data structures**:
  - *Gap solver*: Arrays `A[N_p]`, `B[N_p]` (`float64`, $N_p = 96\text{–}192$) with 4D angular Gauss–Legendre quadrature over $u = \hat{p}\cdot\hat{k} \in [-1, 1]$ weighted by $\sqrt{1 - u^2}$.
  - *4D BSE matrix*: In the $J^P = 0^-$ channel for unequal-mass distinguishable fermions (no $C$-parity restriction on $z = p_4 / |p|$), $\Gamma(p; P)$ spans **4 independent Dirac covariants** (e.g. orthonormal Hermitian basis $\{\gamma_5, i\gamma_4\gamma_5, i(\hat{p}_s\cdot\vec{\gamma})\gamma_5, i(\hat{p}_s\cdot\vec{\gamma})\gamma_4\gamma_5\}$), keeping *both* even and odd Chebyshev/Legendre modes in $z \in [-1, 1]$. With $N_p = 96, N_z = 16$ ($N_{\text{dof}} = 6{,}144$), a dense `complex128` kernel uses `604 MB` (`2.42 GB` for 8-covariant $J^P = 1^-$).
- **Costs**: $O(N_p^2 N_z^2 N_\theta)$ 4D trace contractions to assemble $\mathbf{K}(M_B^2)$ (`~8 N_{\text{dof}}^2` real FLOPs per power/Arnoldi matvec) across $\sim 15$ bisection/secant steps on $\lambda_1(M_B^2) = 1$.
- **Failure modes**:
  1. *Complex-parabola propagator singularities*: $S_a(k \pm \eta_a P)$ samples complex $k_a^2 = k^2 - \eta_a^2 M_B^2 \pm 2 i \eta_a M_B k_4$; if constituent poles enter $\text{Re}\,z \ge (\text{Im}\,z)^2/(4\eta_a^2 M_B^2) - \eta_a^2 M_B^2$ ($M_B \ge \min_a m_{\text{pole},a}/\eta_a$), real-$k^2$ interpolation fails and contour deformation or Minkowski spectral methods are required.
  2. *Vertex/kernel truncation mismatch*: Bare-vertex rainbow-ladder violates the full vector Ward–Takahashi identity when $A_a(p^2)$ varies with momentum, and unequal masses/hard core scales remove any exact chiral protection; gauge dependence between Landau and Feynman gauges provides an internal truncation diagnostic.

---

### Method 3: Four-Dimensional Lattice Gauge Theory

Attacks the **discretized Euclidean path integral** of Section 2.1.

- **Data structures**:
  - *Formulation 3A (Non-compact dual $U(1)_B$ HMC with smeared links)*: On $L_s^3 \times L_t = 24^3 \times 48$ ($V = 663{,}552$), real links $\theta_{x,\mu}$ take `21.2 MB` (`float64`), and each four-spinor `complex128` pseudofermion field takes `42.5 MB` (plus conjugate-gradient Krylov vectors and stout-smeared link buffers).
  - *Formulation 3B (Villain Dual Monopole Worldline Gas of Weak-Coupling $U(1)_E$)*: At $\beta_e = \frac{1}{e^2} = \frac{1}{4\pi\alpha_e} = 10.905$ (deep in the massless Coulomb phase, well above pure-gauge Wilson $\beta_c \approx 1.011$), Villain duality maps closed dual-lattice monopole currents $k_{x,\mu} \in \mathbb{Z}$ ($\nabla_\mu^- k_{x,\mu} = 0$, `5.3 MB` in `int16`) to the Coulomb-gas action $S_{\text{mon}} = 2\pi^2 \beta_e \sum_{x,y,\mu} k_{x,\mu} G_{\text{lat}}(x-y) k_{y,\mu}$ (giving $4\pi^2 \beta_e$ on off-diagonal current pairs, supplemented by explicit species masses, spin factors, and short-range core terms).
- **Costs**: HMC requires $O(N_{\text{CG}} V)$ sparse Dirac-matrix multiplies per molecular-dynamics step; nonlocal Coulomb-gas worldline updates require maintaining the lattice potential $\Phi = G_{\text{lat}} k$ (`O(V \log V)` via 4D FFT or local auxiliary-field updates).
- **Failure modes**:
  1. *Wrong lattice phase*: Compact $U(1)_B$ at illustrative bare $\beta_g = (4\pi\alpha_g)^{-1} = 0.00232$ sits in Wilson's confining phase with lattice string tension $\sigma a^2 \simeq \ln(2 g_D^2)$ (Barrie et al. 2016, Eq. 60)—a compact-lattice flux tube absent in continuum Coulomb-phase electrodynamics. Conversely, matching a dynamical lattice simulation simultaneously across $m_2 = 10\text{–}120\text{ TeV}$, $m_1 = 1.5\text{ TeV}$, and $R_{\text{core}} \sim 2\text{–}5 \times 10^{-18}\text{ m}$ spans $>10^3$ in scale unless $N^{+Z_m}$ is treated via static/NRQCD heavy-particle EFT.
  2. *Fermion permutation & Berry-phase signs*: Identical spin-$1/2$ magtrons introduce worldline permutation signs and spin-transport matrices, while simultaneous dynamical electric and magnetic charges introduce geometry-dependent solid-angle/Aharonov–Bohm phases.

---

### Method 4: Continuum Feynman–Schwinger Worldline Monte Carlo

Attacks **Equation IV** (quenched all-orders-in-$\alpha_g$ retarded + crossed multi-photon exchange).

- **Data structures**:
  - Two discretized 4D paths `z1[N_tau, 4]`, `z2[N_tau, 4]` (`float64`, `16–64 KiB` per walker for $N_\tau = 256\text{–}1024$) plus global proper-time einbeins $(e_1, e_2)$ and a 1D lookup table `d4_tab[8192]` (`64 KiB`) for the 4D regularized propagator $D^{\text{reg}}(\rho; R) = \frac{1}{4\pi^2 \rho^2}\big[1 - \frac{\rho}{R} K_1(\frac{\rho}{R})\big]$ (whose $\Delta\tau$ integral reproduces $V_V^{\text{exp}}(r; R)$ identically).
- **Costs**: $O(N_\tau^2)$ pair evaluations per full path sweep; thermodynamic integration $\Delta M_0 = \frac{1}{T}\int_0^1 d\lambda\,\langle S_{\text{ret}} - S_{\text{inst}}\rangle_\lambda$ over $\lambda \in [0, 1]$ directly isolates the all-orders retardation + crossed-photon shift without exponential reweighting variance.
- **Failure modes**:
  1. *Spin-connection non-positivity & missing sea loops*: Quenched worldlines omit virtual magtron sea loops ($\Pi_m$), and exact Dirac spin factors require correlated field contractions rather than scalar weights.
  2. *Excited-state signal-to-noise*: Extracting radial/orbital excitations from Euclidean correlators requires variational operator bases and degrades exponentially in $T$ relative to the noise correlator's lowest state.

---

## 4. Summary Comparison of Attack Methods

| Method | Equations Solved | Crossed Photons & Retardation | Vacuum Diving / Pair Threshold | Primary Limitation at $\alpha_g \approx 34.26$ |
|---|---|---|---|---|
| **1. Prüfer Shooting / DKB Basis** | Dirac (III), No-Pair & Full Salpeter (II), DHF | Instantaneous 1-photon + Breit | Exact external-field $R_{\text{crit}}$ & Gamow width; many-body DHF $M_N - M_{N+1}$ | Omits retarded 4D & crossed-box multi-photon graphs |
| **2. Euclidean DSE + 4D BSE** | Covariant DSE/BSE (I) | Retarded 4D ladder + propagator dressing | Complex-pole / tachyonic breakdown | Truncation gauge sensitivity & complex-$k^2$ poles |
| **3. 4D Lattice Gauge Theory** | Discretized Dual QED (2.1) | All orders + unquenched sea | Source screening by dynamical pairs | Phase artifacts in naive compact $U(1)_B$; $m_2/m_1$ scale window |
| **4. Worldline QMC (Thermodynamic Int.)** | Quenched All-Orders (IV) | **All planar + crossed exchanges** | Requires matching self-energies; spinless/spin-factor limits | Quenched sea; spin-connection matrix weights |
