# Strong-Coupling Two-Body Bound-State Problem: Equations and Attack Methods

This document completes the second half of the first hard problem in `START.md`: stating the relativistic two-body bound-state problem for magnetic hydrogen ("maghydrogen") at strong magnetic coupling $\alpha_g = \frac{1}{4\alpha_e} \approx 34.259$ as exact equations, and analyzing the concrete computational methods capable of attacking it—including explicit data structures, computational costs, and physical/numerical failure modes.

---

## 1. Degrees of Freedom, Units, and Short-Distance Regularization

We work in natural units $\hbar = c = 1$ with rationalized gauge couplings $\alpha_e = \frac{e^2}{4\pi} = (137.035999084)^{-1}$ and minimal ($n = 1$) Dirac magnetic coupling

$$\alpha_g = \frac{g_D^2}{4\pi} = \frac{1}{4\alpha_e} = 34.25899977.$$

Consider the simplest "magatom" (**magnetic hydrogen**, $Z_m = 1$, generalized to magnuclear charge $Z_m \in \{1, \dots, 12\}$):

- **Particle 1 ("magtron", $M^-$)**: spin-$1/2$ fermion of rest mass $m_1 = 1.5\text{ TeV}$ (or $0.5\text{ TeV}$ in Campbell's 2008 parameter set), magnetic charge $g_1 = -g_D$, electric charge $0$, core radius $R_1$.
- **Particle 2 ("magnucleus", $N^{+Z_m}$)**: spin-$1/2$ fermion (or spin-$0$ boson; hyperfine differences are suppressed by $m_1 / m_2$) of rest mass $m_2 = 10\,Z_m\text{ TeV}$, magnetic charge $g_2 = +Z_m g_D$, electric charge $0$, core radius $R_2$. Because $M^-$ and $N^{+Z_m}$ carry distinct conserved topological charges, $s$-channel annihilation ($M^- + N^{+Z_m} \nrightarrow n\gamma$) is absent; this distinguishes maghydrogen from equal-species monopolium ($M^- + \bar{M}^+ \to n\gamma$).

### Why Core Structure Must Enter the Equations from the Start

At $\alpha_g \approx 34.26$, **no point-like relativistic bound-state equation is well-posed**:

- In the point-like one-body Dirac equation, the radial power-law exponent at $r \to 0$ is $\gamma_\kappa = \sqrt{\kappa^2 - (Z_m \alpha_g)^2}$, which is **imaginary for every angular-momentum channel $|\kappa| \le 34\,Z_m$** ($j \le 67/2$ already at $Z_m = 1$), causing relativistic fall-to-the-center and loss of self-adjointness (Pomeranchuk & Smorodinsky 1945; Godunov, Machet & Vysotsky 2017, Eq. 29).
- In the point-like two-body Salpeter equation with instantaneous Coulomb exchange, the operator $\sqrt{p^2 + m_1^2} + \sqrt{p^2 + m_2^2} - \frac{Z_m\alpha_g}{r}$ becomes unbounded below at $Z_m \alpha_g > \frac{4}{\pi} \approx 1.273$ ($\approx 0.64$ when transverse Breit exchange is included).
- In the point-like covariant rainbow-ladder Bethe–Salpeter equation at $M_B \to 0$, the hypergeometric/Bessel scaling exponent $\nu = \sqrt{1 - 4 Z_m \alpha_g / \pi}$ (Goldstein 1953, Eq. 22) becomes imaginary at $Z_m \alpha_g > \frac{\pi}{4} \approx 0.785$, while the coupled Dyson–Schwinger gap equation undergoes Miransky collapse above $\alpha_c = \frac{\pi}{3} \approx 1.047$.

Accordingly, every physically well-posed formulation incorporates a **monopole core form factor** $F_a(Q^2; R_a)$ ($F_a(0; R_a) = 1$, decaying for spacelike momentum transfer $Q^2 \gg R_a^{-2}$) representing the non-Abelian gauge/Higgs core of radius $R_{\text{core}} = \sqrt{R_1^2 + R_2^2}$. Standard choices from the monopolium and supercritical-Dirac literature are:

1. **Uniformly charged shell / hollow core** (Barrie, Sugamoto & Yamashita 2016, Eq. 73; Godunov et al. 2017, Eq. 4):
   $$V_V^{\text{shell}}(r; R) = -Z_m \alpha_g \begin{cases} 1/R, & r < R, \\ 1/r, & r \ge R, \end{cases} \qquad F_{\text{shell}}(Q^2; R) = \frac{\sin(QR)}{QR}.$$
2. **Smooth harmonic interior / uniformly charged ball** (Beneš, Blaschke & Cho 2025, Eq. 37):
   $$V_V^{\text{ball}}(r; R) = -Z_m \alpha_g \begin{cases} \frac{1}{2R}\left(3 - \frac{r^2}{R^2}\right), & r < R, \\ \frac{1}{r}, & r \ge R, \end{cases} \qquad F_{\text{ball}}(Q^2; R) = \frac{3\big(\sin(QR) - QR\cos(QR)\big)}{(QR)^3}.$$
3. **Schiff–Goebel / dipole exponential core** (Epele et al. 2008, Eq. 9):
   $$V_V^{\text{exp}}(r; R) = -\frac{Z_m \alpha_g}{r}\left(1 - e^{-r/R}\right), \qquad F_1(Q^2) F_2(Q^2) = \frac{1}{1 + Q^2 R^2}.$$

To test the May 2014 revision on its own terms alongside pure magnetic dynamics, we also retain an optional **Lorentz-scalar Higgs Yukawa exchange** of scalar mass $m_S$ and dimensionless coupling $\alpha_S = \frac{y_1 y_2}{4\pi}$:

$$V_S(r; m_S, R) = -\frac{\alpha_S}{r} e^{-m_S r}\left(1 - e^{-r/R}\right).$$

---

## 2. The Bound-State Equations

### 2.1 Underlying Local Field Theory (Zwanziger Dual QED + Scalar Sector)

In Zwanziger's manifestly local two-potential action (Zwanziger 1971; Barrie et al. 2016, Eqs. 3–11) with spacelike reference four-vector $\eta^\mu$ ($\eta^2 = -1$), electric four-potential $A_\mu$, and magnetic four-potential $B_\mu$:

$$\begin{aligned}
\mathcal{L} &= -\frac{\eta^\mu \eta^\lambda g^{\nu\rho}}{2}\Big(F_{\mu\nu}F_{\lambda\rho} + G_{\mu\nu}G_{\lambda\rho} + F_{\mu\nu}\tilde{G}_{\lambda\rho} - G_{\mu\nu}\tilde{F}_{\lambda\rho}\Big) \\
&\quad + \sum_{a=1,2} \bar{\psi}_a \Big(i\gamma^\mu \partial_\mu - g_a \gamma^\mu (\mathcal{F}_a * B)_\mu - m_a - y_a (\mathcal{F}_{S,a} * \phi)\Big)\psi_a \\
&\quad + \sum_{f \in \text{SM}} \bar{\chi}_f (i\gamma^\mu \partial_\mu - e_f \gamma^\mu A_\mu - m_f)\chi_f + \frac{1}{2}(\partial_\mu \phi)^2 - \frac{1}{2}m_S^2 \phi^2.
\end{aligned}$$

Integrating out the light Standard Model electric fields $\chi_f$ at one loop dresses the magnetic photon propagator by the inverse vacuum permittivity $[1 + \Pi_e(Q^2)]$, replacing $\alpha_g \to \alpha_g^{\text{eff}}(Q^2) = \frac{1}{4\alpha_e(Q^2)}$ (antishielding from $34.26$ at $Q^2 = 0$ to $\approx 31.0$ at $Q \sim 1.5\text{ TeV}$; Goebel & Thomaz 1984). For conserved magnetic currents $q^\mu J_\mu^{(m)}(q) = 0$ in continuum perturbation theory and continuum worldline integrals, the $\eta^\mu$-dependent string terms in $\langle B_\mu B_\nu \rangle$ cancel identically by Ward identities, leaving the Euclidean Landau-gauge magnetic photon propagator

$$D_{\mu\nu}^{(B)}(q) = \frac{Z_3^{\text{mag}}(q^2)}{q^2 \big[1 + \Pi_m(q^2)\big]}\left(\delta_{\mu\nu} - \frac{q_\mu q_\nu}{q^2}\right),$$

where $\Pi_m(q^2)$ is the non-perturbative magnetic vacuum polarization from virtual magtron loops.

---

### 2.2 Equation I: Coupled Euclidean Dyson–Schwinger and Bethe–Salpeter System (Full Covariant QFT)

Let $P = (0, 0, 0, i M_B)$ be the total Euclidean four-momentum in the bound-state rest frame ($P^2 = -M_B^2$, binding energy $E_{\text{bind}} = m_1 + m_2 - M_B$), and let $p$ be the relative Euclidean four-momentum with momentum partitioning $\eta_1 = \frac{m_1}{m_1 + m_2}$, $\eta_2 = \frac{m_2}{m_1 + m_2}$ ($p_1 = p + \eta_1 P$, $p_2 = -p + \eta_2 P$).

1. **Dressed Constituent Propagators (Gap Equations)**:
   $$S_a^{-1}(p) = i\gamma\cdot p\,A_a(p^2) + B_a(p^2) = Z_{2,a}(i\gamma\cdot p + m_{0,a}) + \Sigma_a(p),$$
   $$\Sigma_a(p) = \int \frac{d^4 k}{(2\pi)^4}\left[ g_a^2 F_a^2\big((p-k)^2\big) D_{\mu\nu}^{(B)}(p-k)\,\gamma_\mu S_a(k)\Gamma_\nu^{(a)}(k,p) - y_a^2 F_{S,a}^2\big((p-k)^2\big) D_S(p-k)\,S_a(k)\Gamma_S^{(a)}(k,p)\right],$$
   with $D_S(q) = (q^2 + m_S^2)^{-1}$. At $\alpha_g = 34.26$, $A_a(p^2)$ and the dynamical mass function $M_a^{\text{dyn}}(p^2) = B_a(p^2)/A_a(p^2)$ receive $O(1)$ self-energy dressing for $p^2 \lesssim R_{\text{core}}^{-2}$.

2. **Homogeneous Four-Dimensional Bethe–Salpeter Equation**:
   Routing particle 2's spinor legs via charge conjugation ($\hat{S}_2(p_2) \equiv C S_2^T(-p_2) C^{-1} = [i\gamma\cdot(p - \eta_2 P) A_2 + B_2]^{-1}$), the $4 \times 4$ matrix Bethe–Salpeter amplitude $\Gamma(p; P)$ satisfies the homogeneous integral eigenvalue equation

   $$\Gamma(p; P) = \int \frac{d^4 k}{(2\pi)^4} \, \mathcal{K}\big[p, k; P;\, S_1(k + \eta_1 P)\,\Gamma(k; P)\,\hat{S}_2(k - \eta_2 P)\big].$$

   With $\chi(k; P) \equiv S_1(k + \eta_1 P)\,\Gamma(k; P)\,\hat{S}_2(k - \eta_2 P)$ and $q = p - k$, the two-particle-irreducible (2PI) kernel to two-photon skeleton order is

   $$\begin{aligned}
   \mathcal{K}[p, k; P; \chi(k)] &= 4\pi Z_m \alpha_g(q^2) F_1(q^2) F_2(q^2) D_{\mu\nu}^{(B)}(q)\,\gamma_\mu \chi(k) \gamma_\nu \\
   &\quad + 4\pi \alpha_S F_{S,1}(q^2) F_{S,2}(q^2) D_S(q)\,\chi(k) + \mathcal{K}_{\text{crossed}}^{(2\gamma)}[p, k; P; \chi(k)],
   \end{aligned}$$

   where $\mathcal{K}_{\text{crossed}}^{(2\gamma)}$ is the non-planar crossed-box two-photon exchange integral. Discrete bound states correspond to real masses $0 < M_B < M_1^{\text{pole}} + M_2^{\text{pole}}$ at which the Fredholm eigenvalue $\lambda_n(M_B^2) = 1$ with finite canonical Bethe–Salpeter norm (Nakanishi 1965).

---

### 2.3 Equation II: Equal-Time Salpeter (RPA) and No-Pair Salpeter–Breit Equations

Replacing the retardation dependence of the kernel by its instantaneous Coulomb-gauge + Yukawa form in the center-of-mass frame ($\vec{p}_1 = -\vec{p}_2 = \vec{p}$) and integrating over $p_0, k_0$ yields the 16-component equal-time wave function $\Phi(\vec{p})$. Define the free Dirac operators $h_1(\vec{p}) = \vec{\alpha}_1\cdot\vec{p} + \beta_1 m_1$, $h_2(-\vec{p}) = -\vec{\alpha}_2\cdot\vec{p} + \beta_2 m_2$, energies $E_a(p) = \sqrt{p^2 + m_a^2}$, and positive/negative-energy projectors $\Lambda_a^\pm(\vec{p}) = \frac{E_a(p) \pm h_a(\pm\vec{p})}{2 E_a(p)}$.

The **Full Salpeter Equation** lives on the 8-dimensional subspace $\Phi = \Phi^{++} + \Phi^{--}$ ($\Phi^{\pm\pm} = \Lambda_1^\pm \Lambda_2^\pm \Phi$):

$$\begin{aligned}
\big[M_B - E_1(p) - E_2(p)\big]\Phi^{++}(\vec{p}) &= +\Lambda_1^+(\vec{p})\Lambda_2^+(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\big(\Phi^{++}(\vec{k}) + \Phi^{--}(\vec{k})\big), \\
\big[M_B + E_1(p) + E_2(p)\big]\Phi^{--}(\vec{p}) &= -\Lambda_1^-(\vec{p})\Lambda_2^-(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\big(\Phi^{++}(\vec{k}) + \Phi^{--}(\vec{k})\big),
\end{aligned}$$

with Coulomb-Breit-Yukawa momentum-space interaction ($\vec{q} = \vec{p} - \vec{k}$, $q = |\vec{q}|$):

$$\mathcal{V}(\vec{q}) = -4\pi Z_m \alpha_g(q^2)\frac{F_1(q^2)F_2(q^2)}{q^2}\left[I_1 \otimes I_2 - \left(\vec{\alpha}_1\cdot\vec{\alpha}_2 - \frac{(\vec{\alpha}_1\cdot\vec{q})(\vec{\alpha}_2\cdot\vec{q})}{q^2}\right)\right] - \frac{4\pi\alpha_S F_{S,1}(q^2)F_{S,2}(q^2)}{q^2 + m_S^2}\,\beta_1 \otimes \beta_2.$$

(In position space for $F_a \equiv 1$, the bracketed magnetic current-current term transforms to the standard Breit operator $+\frac{Z_m\alpha_g}{2r}\big[\vec{\alpha}_1\cdot\vec{\alpha}_2 + (\vec{\alpha}_1\cdot\hat{r})(\vec{\alpha}_2\cdot\hat{r})\big]$.)

Dropping $\Phi^{--}$ gives the **No-Pair Salpeter–Breit (Hardekopf–Sucher) Equation**:

$$\big[E_1(p) + E_2(p)\big]\Phi^{++}(\vec{p}) + \Lambda_1^+(\vec{p})\Lambda_2^+(-\vec{p}) \int \frac{d^3 k}{(2\pi)^3}\,\mathcal{V}(\vec{p}-\vec{k})\Phi^{++}(\vec{k}) = M_B \Phi^{++}(\vec{p}),$$

which is strictly Hermitian and bounded below for any finite core radius $R > 0$, whereas the Full Salpeter pseudo-Hermitian RPA operator loses real eigenvalues ($M_B^2 < 0$, tachyonic vacuum instability) whenever pair-creation fluctuations $\Phi^{--}$ overwhelm the $E_1 + E_2$ mass gap.

---

### 2.4 Equation III: Finite-Core Relativistic Dirac Equation and Supercritical Vacuum Diving

In the heavy-magnucleus frame ($m_2 = 10\,Z_m\text{ TeV} \gg m_1 = 1.5\text{ TeV}$), writing the four-spinor in spherical spinor harmonics $\Omega_{\kappa m}(\hat{r})$ with $\kappa = \mp(j + 1/2) \in \mathbb{Z}\setminus\{0\}$ as

$$\psi_{\kappa m}(\vec{r}) = \frac{1}{r}\begin{pmatrix} G_\kappa(r)\,\Omega_{\kappa m}(\hat{r}) \\ i F_\kappa(r)\,\Omega_{-\kappa m}(\hat{r}) \end{pmatrix}, \qquad \int_0^\infty \big(|G_\kappa(r)|^2 + |F_\kappa(r)|^2\big)\,dr = 1,$$

gives the coupled first-order radial Dirac system with vector magnetic potential $V_V(r; R)$ and Lorentz-scalar Higgs potential $V_S(r; m_S, R)$:

$$\begin{aligned}
\frac{dG_\kappa}{dr} + \frac{\kappa}{r}G_\kappa - \big[\varepsilon + m_1 + V_S(r) - V_V(r)\big]F_\kappa &= 0, \\
\frac{dF_\kappa}{dr} - \frac{\kappa}{r}F_\kappa + \big[\varepsilon - m_1 - V_S(r) - V_V(r)\big]G_\kappa &= 0.
\end{aligned}$$

This equation exposes the **decisive structural difference** between magnetic vector binding and Higgs scalar binding:

- **Vector potential $V_V(r) < 0$**: shifts the energy eigenvalue $\varepsilon \to \varepsilon - V_V(r)$. Discrete bound states exist only in the gap $-m_1 < \varepsilon < +m_1$ ($0 < E_{\text{bind}} = m_1 - \varepsilon < 2 m_1$). At the **critical core radius $R_{\text{crit}}(Z_m, \kappa)$** where $\varepsilon_{n,\kappa}(R_{\text{crit}}) = -m_1$ ($E_{\text{bind}} = 2 m_1 = 3.0\text{ TeV}$), the bound level **dives into the lower (bar-magtron) continuum** as a Breit–Wigner Gamow resonance $\varepsilon = -\xi + i\gamma/2$ ($\xi > m_1, \gamma > 0$; Godunov et al. 2017, Eqs. 27–28). Kinematically, $E_{\text{bind}} > 2 m_1$ opens spontaneous vacuum decay of a bare magnucleus:
  $$N^{+Z_m} \longrightarrow \big(N^{+Z_m} M^-\big)_{\text{bound}} + \bar{M}^+,$$
  ejecting a free bar-magtron $\bar{M}^+$ to infinity and screening the magnucleus charge by one unit ($Z_m \to Z_m - 1$). Because each dived magtron carries $-1$ full Dirac charge $-g_D$, whereas $Z_{\text{eff}} \alpha_g = 34.26\,Z_{\text{eff}} \gg 1$ remains supercritical for **every** $Z_{\text{eff}} \ge 1$ whenever $R < R_{\text{crit}}(1)$, vacuum diving does not stop after screening one shell—it screens a small-core magnucleus all the way to magnetic neutrality ($Z_{\text{eff}} = 0$).
- **Lorentz-scalar potential $V_S(r) < 0$**: shifts the effective mass $m_{\text{eff}}(r) = m_1 + V_S(r)$ symmetrically with respect to $\pm\varepsilon$. Because $m_{\text{eff}}^2(r) \ge 0$, scalar attraction **never** drives a discrete level across $\varepsilon = \pm m_1$ into the negative-energy continuum; eigenvalues remain strictly inside $(-m_1, +m_1)$ for arbitrarily strong $\alpha_S$, approaching $\varepsilon \to 0^+$ ($E_{\text{bind}} \to m_1 = 1.5\text{ TeV}$) rather than diving.

---

### 2.5 Equation IV: All-Orders Feynman–Schwinger Worldline Equation

In the quenched magnetic gauge sector (or with one-loop electric antishielding included in $D_{\mu\nu}^{(B)}$), the Euclidean path integral over $B_\mu$ is Gaussian and can be performed **analytically to all orders in $\alpha_g$**, summing *every* ladder and crossed-ladder multi-photon exchange without truncation. For spinless constituents (and with worldline spin factor $\mathcal{P}\exp\big(\frac{i}{2}\int d\tau\,g_a \sigma_{\mu\nu} G_{\mu\nu}\big)$ for spin-$1/2$), the two-body Euclidean Green's function over proper times $s_1, s_2 > 0$ is

$$G(x_1, x_2; y_1, y_2) = \int_0^\infty ds_1 \int_0^\infty ds_2\, e^{-\frac{1}{2}(m_1^2 s_1 + m_2^2 s_2)} \int_{y_1}^{x_1}\mathcal{D}z_1 \int_{y_2}^{x_2}\mathcal{D}z_2\, e^{-S_0[z_1, z_2] - S_{\text{int}}[z_1, z_2]} \,\Phi_{\text{spin}}[z_1, z_2],$$

where $S_0 = \frac{1}{2}\int_0^{s_1} \dot{z}_1^2\,d\tau_1 + \frac{1}{2}\int_0^{s_2} \dot{z}_2^2\,d\tau_2$ and the exact all-orders interaction action is

$$\begin{aligned}
S_{\text{int}}[z_1, z_2] &= -4\pi Z_m \alpha_g \int_0^{s_1} d\tau_1 \int_0^{s_2} d\tau_2\, \dot{z}_1^\mu(\tau_1)\dot{z}_2^\nu(\tau_2)\, D_{\mu\nu}^{\text{reg}}\big(z_1(\tau_1) - z_2(\tau_2); R\big) \\
&\quad + \sum_{a=1,2} 2\pi g_a^2 \int_0^{s_a} d\tau \int_0^{s_a} d\tau'\, \dot{z}_a^\mu(\tau)\dot{z}_a^\nu(\tau')\, D_{\mu\nu}^{\text{reg}}\big(z_a(\tau) - z_a(\tau'); R_a\big) \\
&\quad - 4\pi \alpha_S \int_0^{s_1} d\tau_1 \int_0^{s_2} d\tau_2\, \sqrt{\dot{z}_1^2 \dot{z}_2^2}\, D_S^{\text{reg}}\big(z_1(\tau_1) - z_2(\tau_2); m_S, R\big).
\end{aligned}$$

The ground and excited bound-state masses $M_n$ are the exponential decay rates $-\lim_{T\to\infty} \frac{1}{T}\ln C_{ij}(T)$ of gauge-invariant worldline correlators propagating over Euclidean time $T$.

---

## 3. Concrete Attack Methods: Data Structures, Costs, and Failure Modes

### Method 1: Dual-Kinetic-Balance (DKB) Spectral Variational Basis & Exact Kummer/Shooting Solvers

Attacks **Equations II and III** (Finite-Core Dirac, No-Pair Salpeter–Breit, Full Salpeter RPA, and multi-magtron Dirac–Hartree–Fock).

- **Data structures**:
  - *1D Finite-Core Dirac*: Adaptive RK45/DOP853 shooting state $(G_\kappa(r), F_\kappa(r)) \in \mathbb{R}^2$ on log-radial grids $r \in [10^{-5} R, 40\,\lambda_{C,1}]$ matched at $r = R_{\text{core}}$, cross-checked against a **Dual-Kinetic-Balance B-spline generalized eigensystem** $H c = \varepsilon S c$ (Shabaev et al. 2004). On a knot vector $\{r_0, \dots, r_{N_k}\}$ of degree $p = 7$, the $2N_b$ basis spinors pair each upper B-spline $B_i(r)$ with the kinetically balanced lower component $\frac{1}{2m_1}(\frac{d}{dr} + \frac{\kappa}{r})B_i(r)$ so $H, S \in \mathbb{R}^{2N_b \times 2N_b}$ are banded symmetric (bandwidth $2p + 1 = 15$).
  - *Partial-Wave Salpeter / Salpeter–Breit*: Momentum-space Gauss–Legendre grid $\{p_i, w_i\}_{i=1}^{N_p}$ mapped via $p = p_0 \frac{1+x}{1-x}$ ($N_p = 128\text{–}256$). In each $(J, P)$ channel, $\Phi^{++}(\vec{p})$ decomposes into $2$ (for $J=0$) or $4$ (for $J \ge 1$) radial spin-angle channels, forming a dense Hermitian matrix $H_{\text{NP}} \in \mathbb{R}^{4 N_p \times 4 N_p}$ (No-Pair) or a structured BSD/RPA block matrix $\begin{pmatrix} A & B \\ -B & -A \end{pmatrix} \in \mathbb{R}^{8 N_p \times 8 N_p}$ (Full Salpeter).
- **Computational costs**:
  - *Dirac shooting*: $O(N_{\text{steps}} N_{\text{bisect}}) \approx 2000 \times 50 = 10^5$ FLOPs ($< 2\text{ ms}$ in Python/Rust, $< 1\text{ MB}$ RAM) per state to $10^{-13}$ relative precision.
  - *DKB B-spline / Salpeter dense eigensolve*: At $N_p = 200$ ($800 \times 800$ matrix), angular kernel precomputation takes $N_p^2 N_\theta \approx 2.5 \times 10^6$ evaluations ($\sim 20\text{ ms}$) and LAPACK `dsygv`/`dgeev` takes $\frac{8}{3}(800)^3 \approx 1.4 \times 10^9$ FLOPs ($\sim 30\text{ ms}$ on 1 core, $5\text{ MB}$ RAM). Multi-orbital Dirac–Hartree–Fock up to $Z_m = 12$ requires $\sim 30$ SCF iterations ($\sim 0.5\text{ s}$).
- **Failure modes**:
  1. *Variational collapse ("spurious states")*: Naive independent spline bases for $G_\kappa$ and $F_\kappa$ violate $\sigma\cdot p$ balance and pollute the $(-m_1, +m_1)$ gap with unphysical intruders; DKB eliminates these for subcritical potentials, and complex-scaling / Gamow matching is required once $\varepsilon < -m_1$.
  2. *Brown–Ravenhall continuum dissolution*: Unprojected two-body Dirac–Breit $h_1 + h_2 + V_{12}$ mixes $(+-)$ states of zero total energy with bound $(++)$ states, dissolving every bound state into a continuum; explicit $\Lambda^+ \Lambda^+$ projection is mandatory.
  3. *Missing QFT radiative & multi-photon physics*: Completely misses retardation, non-planar crossed-photon boxes ($O(\alpha_g^2) \sim 10^3$), constituent dynamical mass generation, and dynamical magtron sea loops.

---

### Method 2: Coupled Euclidean Dyson–Schwinger & Bethe–Salpeter Solver (Chebyshev–Nyström / Arnoldi)

Attacks **Equation I** (covariant 4D bound states with dressed propagators).

- **Data structures**:
  - *Gap solver*: Arrays `A[N_p]`, `B[N_p]` (`f64`, $N_p = 128\text{–}256$ log-Gauss-Legendre nodes on $p^2 \in [10^{-6}, 10^4]\,m_1^2$) + angular Chebyshev grid $z = \hat{p}\cdot\hat{k} \in [-1, 1]$ ($N_z = 32$), iterated by damped fixed-point + Anderson acceleration (history depth $m = 6$).
  - *4D BSE matrix*: In the $0^{-+}$ ($^1S_0$ maghydrogen ground state) channel, $\Gamma(p; P)$ spans **4 Dirac covariants**:
    $$\Gamma_{0^{-+}}(p; P) = \gamma_5 \Big[ E(p, z) - i(\gamma\cdot P)\,F(p, z) - i(\gamma\cdot p)(p\cdot P)\,G(p, z) - [\gamma\cdot P, \gamma\cdot p]\,H(p, z) \Big],$$
    (and 8 covariants for $1^{--}$ $^3S_1$). Expanding $(E, F, G, H)$ in $N_z = 16$ Gegenbauer/Chebyshev polynomials $U_k(z)$ over $N_p = 96$ radial nodes yields a complex non-Hermitian matrix $\mathbf{K}(M_B^2) \in \mathbb{C}^{N_{\text{dof}} \times N_{\text{dof}}}$ with $N_{\text{dof}} = 4 \times 96 \times 16 = 6{,}144$ ($604\text{ MB}$ in `complex128`; $2.4\text{ GB}$ for $1^{--}$).
- **Computational costs**:
  - *Gap equation*: $O(N_{\text{iter}} N_p^2 N_z) \approx 80 \times 128^2 \times 32 \approx 4.2 \times 10^7$ evaluations ($\sim 50\text{ ms}$ in Rust/C).
  - *BSE kernel assembly & Arnoldi eigensolve*: Assembling $\mathbf{K}(M_B^2)$ over $(N_p, N_z)^2 \times N_\phi$ takes $\sim 4 \times 10^9$ FLOPs per trial $M_B$ ($\sim 0.4\text{ s}$ across 16–24 threads); implicitly restarted Arnoldi for the top 4 eigenvalues takes $O(k N_{\text{dof}}^2) \sim 2 \times 10^9$ FLOPs, times $\sim 12$ Brent root-finding steps on $\lambda_1(M_B^2) = 1$ ($\sim 8\text{ s}$ per $(Z_m, R)$ point, $< 3\text{ GB}$ RAM).
- **Failure modes**:
  1. *Complex-plane propagator singularities*: Evaluating $S_a(k \pm \eta_a P)$ at $P = (0, i M_B)$ probes complex arguments $k_a^2 = k^2 - \eta_a^2 M_B^2 \pm 2 i \eta_a M_B k_4$ inside a parabola of width $2\eta_a M_B$ in the complex $p^2$-plane. Once $M_B > M_1^{\text{pole}}/\eta_1$ (or complex-conjugate poles of strongly dressed $S_a$ enter the parabola), naive real-$k^2$ interpolation fails catastrophically; one must solve the gap equation directly on the complex parabola or in Nakanishi perturbation-theory integral representation.
  2. *Rainbow-ladder truncation breakdown at $\alpha_g \approx 34$*: Rainbow-ladder preserves the axial Ward–Takahashi identity ($Z_1 = Z_2$ for bare $\gamma_\mu$), making $0^{-+}$ artificially Goldstone-massless ($M_B \to 0$) whenever chiral symmetry breaks dynamically ($B_a \neq 0$ at $m_{0,a} \to 0$). Including crossed-ladder diagrams without matching non-planar vertex dressings violates gauge invariance and produces spurious abnormal (negative-norm Wick–Cutkosky) states.

---

### Method 3: Four-Dimensional Lattice Gauge Theory

Attacks the **full unquenched / quenched Euclidean path integral** of Section 2.1.

- **Data structures**:
  - *Formulation 3A (Non-compact dual $U(1)_B$ HMC with core-smeared links)*: 4D hypercubic lattice $\Lambda = L_s^3 \times L_t$ (e.g. $24^3 \times 48$), storing real link variables $\theta_{x,\mu} \in \mathbb{R}$ (`4 * 24^3 * 48 * 8 B = 21.2 MB`), stout/Gaussian-smeared links $\tilde{\theta}_{x,\mu}^{(R)}$ over smearing radius $R/a$, and Wilson/overlap pseudofermion fields $\phi_x \in \mathbb{C}^{4}$ (`10.6 MB` per flavor) for HMC with rational/hasenbusch preconditioning.
  - *Formulation 3B (Exact Dual Worldline / Surface-Worm Representation of Compact $U(1)_E$)*: At weak electric coupling $\beta_e = \frac{1}{e^2} = \frac{1}{4\pi\alpha_e} = 10.904 \gg \beta_c^{\text{compact}} \approx 1.011$, compact electric $U(1)_E$ lives in the **massless Coulomb phase** and maps exactly by Villain/Peskin duality to an integer lattice gas of conserved magnetic monopole currents $k_{x,\mu} \in \mathbb{Z}$ ($\sum_\mu \nabla_\mu^- k_{x,\mu} = 0$) coupled via the lattice Coulomb Green's function $4\pi^2 \beta_e \sum_{x,y} k_{x,\mu} G_{\text{lat}}(x-y) k_{y,\mu}$. Stored as sparse integer arrays `k_link[4 * V]` (`i16`, `5.3 MB`) updated by Prokof'ev–Svistunov worm moves.
- **Computational costs**:
  - *Formulation 3A (Dynamical fermion HMC)*: Conjugate-gradient inversions of $D^\dagger D$ at strong coupling $\beta_g = \frac{1}{g_D^2} = 0.00232$ suffer severe critical slowing down ($\sim 10^3\text{–}10^4$ CG iterations per trajectory), costing $\sim 10^{13}\text{–}10^{14}$ FLOPs per decorrelated $24^3 \times 48$ configuration (tens of CPU-hours).
  - *Formulation 3B (Quenched/bosonic dual worm or FFT Coulomb gas)*: Using precomputed 4D FFT of $G_{\text{lat}}(x-y)$, worm/local plaquette updates cost $O(1)$ per step with tabulated short-range potentials and $O(V \ln V)$ per global refresh ($\sim 10\text{–}30\text{ min}$ on 24 cores for $16^3 \times 32$, $< 200\text{ MB}$ RAM).
- **Failure modes**:
  1. *Wrong vacuum phase in naive lattice dual QED*: Simulating compact $U(1)_B$ at $\beta_g = 0.00232 \ll 1.011$ puts the magnetic photon in Wilson's **strong-coupling confining phase** with string tension $\kappa = \frac{\ln(2 g_D^2)}{a^2}$ along the Dirac string (Barrie et al. 2016, Eq. 60), which is a lattice artifact absent in the physical weak-electric-coupling ($\beta_e = 10.90$) Coulomb phase. Conversely, simulating unsmeared non-compact $U(1)_B$ with light dynamical monopoles at $\beta_g = 0.00232 < \beta_c \approx 0.20$ lands inside the Kogut–Dagotto–Kocić chiral-broken **zero-charge phase** where virtual monopole pairs screen the photon over $\sim 2a$ (Kogut et al. 1988, p. 774). Thus $a$ cannot be sent to $0$; $a$ or the link-smearing radius must be matched physically to $R_{\text{core}}$.
  2. *Fermion sign & topological Berry-phase problem*: Identical spin-$1/2$ magtrons carry permutation minus signs and spin-connection phases along 4D worldlines, while simultaneous dynamical electric and magnetic loops introduce complex topological linking phases $\exp\big(i \pi N_{\text{link}}\big)$ in the Euclidean partition function.
  3. *Multi-scale window*: Resolving $R_{\text{core}}$, $\lambda_{C,1} = (1.5\text{ TeV})^{-1}$, orbital radius $\langle r \rangle$, and heavy mass $m_2 = 10\text{–}120\text{ TeV}$ on one isotropic grid requires $L_s \gtrsim 64$ unless $N^{+Z_m}$ is treated as a static/NRQCD source.

---

### Method 4: Continuum Feynman–Schwinger Worldline Path-Integral Monte Carlo

Attacks **Equation IV** (exact all-orders-in-$\alpha_g$ quenched multi-photon exchange, including all crossed ladders and vertex dressings).

- **Data structures**:
  - Open worldline discretizations `z1[N_tau, 4]` and `z2[N_tau, 4]` (`f64` contiguous arrays, $N_\tau = 256\text{–}1024$, `8–32 KB` per two-body configuration; or single reduced-motion path `z[N_tau, 4]` in a heavy static/recoil-corrected source potential) with proper-time parameter $s_a$ sampled via log-normal / slice moves.
  - Pre-tabulated 1D spline lookup table `D_reg_table[4096]` (`32 KB`, fits entirely in L1 cache) for the core-regularized Euclidean 4D photon propagator $D^{\text{reg}}(|x - y|; R_{\text{core}}) = \frac{1}{4\pi^2 |x-y|^2}\big(1 - e^{-|x-y|^2/(2 R_{\text{core}}^2)}\big)$.
- **Computational costs**:
  - All-pairs nonlocal action $S_{\text{int}}$ for a local staging/bisection update of $M_{\text{seg}} \ll N_\tau$ beads costs $O(M_{\text{seg}} N_\tau)$ table lookups ($\sim 8 \times 10^3$ FLOPs per sweep for $M_{\text{seg}} = 16, N_\tau = 512$). Generating $10^5$ decorrelated worldlines across 24 threads takes $\sim 20\text{–}60\text{ s}$ and $< 100\text{ MB}$ RAM, yielding non-perturbative ground-state masses with sub-percent statistical error.
- **Failure modes**:
  1. *Pauli spin-factor sign fluctuations*: For spin-$1/2$ particles, the path-ordered spin factor $\text{Tr}\,\mathcal{P}\exp\big(\frac{i}{2}\int d\tau\,g_a \sigma_{\mu\nu} G_{\mu\nu}\big)$ develops oscillating phases in regions of strong magnetic field curvature ($r \sim R_{\text{core}}$), degrading the average sign at small $R_{\text{core}} \ll \lambda_{C,1}$.
  2. *Euclidean supercritical instability*: In Euclidean proper-time integrals, once $R_{\text{core}} < R_{\text{crit}}(Z_m)$ (where the Lorentzian Dirac state dives below $-m_1$, or Klein–Gordon $M_B^2 < 0$), the action becomes unbounded from below as proper time $s_1 \to \infty$ with the worldline coiled inside $r < R_{\text{core}}$ ("proper-time runaway"), faithfully signaling vacuum pair instability rather than converging to a real ground state.
  3. *Excited-state extraction*: Resolving $2s, 2p, 3d$ shells above a deeply bound $1s$ state requires a generalized eigenvalue problem (GEVP) over an operator basis $\{\mathcal{O}_k\}$ and suffers exponential variance growth $\text{Var}[C(T)] / C(T)^2 \propto e^{2(M_n - M_0)T}$.

---

## 4. Summary Comparison of Attack Methods

| Method | Equations Solved | Crossed Photons & Retardation | Vacuum Diving / Pair Creation | RAM / CPU Cost (per point) | Primary Failure Mode at $\alpha_g \approx 34.26$ |
|---|---|---|---|---|---|
| **1. DKB Variational / Kummer Shooting** | Dirac (III), No-Pair & Full Salpeter (II) | Instantaneous 1-photon + Breit only | Exact threshold $R_{\text{crit}}$ & Gamow width $\gamma$ (Dirac); RPA tachyon (Salpeter) | $1\text{–}10\text{ MB}$, $2\text{–}50\text{ ms}$ | Omits $O(\alpha_g^2)$ crossed-box & vertex/self-energy dressings |
| **2. Euclidean DSE + 4D BSE** | Covariant DSE/BSE (I) | Retarded 4D ladder + dynamical mass $B(p^2)/A(p^2)$ | Breakdown / $M_B^2 \to 0$ at chiral/tachyonic boundary | $0.6\text{–}2.5\text{ GB}$, $\sim 10\text{ s}$ (24 threads) | Complex propagator poles + rainbow-ladder truncation bias |
| **3. 4D Lattice Gauge Theory** | Full Euclidean Dual QED (2.1) | All orders + unquenched sea loops | String breaking ($N^{+Z_m} \to (NM)+\bar{M}^+$) if dynamical | $0.2\text{–}4\text{ GB}$, $0.5\text{–}50\text{ CPU-h}$ | Artificial confinement (compact $U(1)_B$) or zero-charge photon screening (non-compact $U(1)_B$) |
| **4. Feynman–Schwinger Worldline QMC** | Quenched All-Orders Path Integral (IV) | **Exact to all orders in $\alpha_g$** (all crossed + uncrossed) | Proper-time $s \to \infty$ runaway below $R_{\text{crit}}$ | $< 100\text{ MB}$, $\sim 30\text{ s}$ (24 threads) | Spin-factor phase noise near small cores; quenched sea |

The clean attack order is therefore **staged**: first solve the exact relativistic finite-core Dirac and two-body Salpeter–Breit equations across $(R_{\text{core}}, Z_m, \alpha_S)$ to map the supercritical vacuum-diving phase boundary $R_{\text{crit}}(Z_m)$ and discrete spectrum; then run coupled Euclidean DSE/BSE and all-orders Worldline QMC inside the subcritical window to test whether dynamical mass generation, retardation, and multi-photon crossed diagrams preserve or destroy discrete atomic shells and molecular covalent bonding.
