# HORSESHIT.md — What Is Dead, What Is Shaky, and What Remains Unproved

This file keeps score honestly: first, which claims in the Orion's Arm magmatter lore and published monopolium approximations fail elementary QFT checks; second, **which assumptions in our own solvers (`src/`) are still effective-field cartoons** that a serious field-theory or soliton referee should challenge; and third, what concrete external tools and calculations would replace those cartoons with ground truth.

---

## 1. Horseshit in the Source Lore & Monopolium Literature (Refuted)

1. **2008 Bohr Scaling ($v/c = 34.26$, $E_{\text{bind}} = 280\text{–}293\text{ TeV} > 27(m_1 + m_2)$)** (`docs/01-campbell-audit.md` §3.1, §4.1):
   Plugging $\alpha_g = \frac{1}{4\alpha_e} = 34.259$ into non-relativistic hydrogen formulas puts the Bohr radius $34.26\times$ inside the magtron's reduced Compton wavelength and makes the ground-state mass negative ($-269\text{ TeV}$).
2. **Vibrational Frequency Dimensional Error in Both 2008 and 2014** (`docs/01-campbell-audit.md` §3.1–3.2):
   Both editions scale molecular vibrational frequencies as $\sqrt{S_F / S_M}$ using bond *force* $F$ instead of spring constant $k = F / L$, understating $\omega_{\text{vib}}$ by $S_L^{-1/2} \approx 6.8 \times 10^4$ in 2008 and $1.7 \times 10^4$ in 2014.
3. **2014 "Vacuum Magnetic Polarization Limits Magnetic Forces to MeV"** (`docs/01-campbell-audit.md` §4.2):
   - Standard Model electric loops *antishield* magnetic charge (Goebel & Thomaz 1984), shifting $\alpha_g$ only from $34.26$ to $\approx 31.0$ at $1.5\text{ TeV}$.
   - Virtual monopole loops run in the opposite direction (increasing coupling toward the UV relative to fixed IR Dirac charge).
   - **Exterior Rayleigh–Ritz refutation**: An $s$-wave trial state supported strictly on $r \in [1\text{ fm}, 2\text{ fm}]$—completely outside electroweak and soliton core scales—already has $\langle H_{\text{NR}}\rangle \le -3.38\,Z_m\text{ GeV}$. No short-distance core modification that preserves the long-range quantized Dirac flux can cap binding at MeV.
4. **2014 Standard Model Higgs Rescue at Non-Overlapping Contact** (`src/diatomic_molecule.py`):
   Subcriticality of an isolated $Z_m = 1$ atom forces the core radius above $R_{\text{crit}} = 17.02\,\lambda_{C,1} = 2.24 \times 10^{-18}\text{ m}$ (shell) or $24.82\,\lambda_{C,1} = 3.26 \times 10^{-18}\text{ m}$ (ball). Non-overlapping diatomic contact therefore sits at $d \ge 2 R_N \ge 4.48\text{–}6.53 \times 10^{-18}\text{ m}$, where SM Higgs exchange ($m_H^{-1} = 1.58 \times 10^{-18}\text{ m}$) is suppressed by $e^{-m_H d} \le 5.8 \times 10^{-2}$ (shell $R_{\text{crit}}$) to $1.59 \times 10^{-2}$ (ball $R_{\text{crit}}$; and $4.45 \times 10^{-5}$ at $m_1 R_N = 60$)—requiring a non-perturbative Yukawa coupling $\alpha_S > \alpha_g e^{m_H d}/(1 + m_H d) \gtrsim 150\text{–}420$ ($y \gtrsim 43\text{–}73$) merely to match like-charge magnetic Coulomb repulsion at contact.
5. **Slips in Published Monopolium Papers**:
   - Beneš, Blaschke & Cho (2025, `arXiv:2403.10747v5`): Eq. (36) introduces spurious powers of $\alpha_e$ inconsistent with Eq. (34); Eq. (50) miscomputes $x_0 = \frac{1}{2\alpha_e^2} \approx 9.39 \times 10^3$; Eq. (52) writes $1/\sqrt{|E_0|}$ for a length (missing $\sqrt{2\mu}$).
   - Epele et al. (2008, `arXiv:hep-ph/0701133`): fixes the short-distance core parameter ad hoc by demanding $V(0) = -2M$.

---

## 2. What Still Feels Like Horseshit in *Our Own* Solvers (`src/`)

Our current code (`src/dirac_salpeter.py`, `src/bse_worldline.c`, `src/diatomic_molecule.py`) solves well-posed relativistic equations, **given** static core potentials and form factors. Six assumptions underneath those equations are still shaky:

### H1. Rigid Wooden Cores for Overlapping Non-Abelian Solitons
We model monopole cores as static linear form factors (`ball`, `shell`, `exp`) that superpose additively when two particles overlap ($V_A(r_A) + V_B(r_B)$). Real finite-energy monopoles are **nonlinear non-Abelian gauge–Higgs solitons** ('t Hooft–Polyakov, Cho–Maison, or intermediate $G \to H$). Inside $r < R_N$—where $>98\%$ of our subcritical $1s_{1/2}$ magtron probability density sits!—$U(1)_{\text{EM}}$ is not an independent Abelian photon; the Higgs condensate vanishes at the center and massive non-Abelian gauge bosons are active. Linear superposition of rigid core potentials inside $r < R_N$ is a convenient cartoon, not a solution of coupled Yang–Mills–Higgs–Dirac field equations.

### H2. Form-Factor Schizophrenia, Rainbow-Ladder Drift, and Spinless Worldline vs. Spinor BSE
Pasting a core form factor $F(q^2; R)$ onto the $\bar{\psi}\gamma^\mu \psi B_\mu$ vertex while keeping a pointlike free Dirac kinetic term $\bar{\psi}(i\not{\partial} - m)\psi$ violates the off-shell vector Ward–Takahashi identity $q_\mu \Gamma^\mu(p, k) = S^{-1}(p) - S^{-1}(k)$. In `src/bse_worldline.c`, two distinct approximations are compared that do not yet isolate crossed ladders cleanly: the 4D Euclidean rainbow-ladder BSE omits crossed-ladder multi-photon boxes (missing the Brodsky–Gross–Todorov eikonal cancellation as $m_2 \to \infty$ and drifting by $20\text{–}40\%$ between Landau and Feynman gauges), while the quenched worldline path integral sums all ladder + crossed-ladder topologies for **spinless** worldlines (scalar QED) rather than spin-$1/2$ fermions with Pauli $\sigma_{\mu\nu} F^{\mu\nu}$ worldline spin factors.

### H3. Solitonic Monopoles Have $M R_{\text{core}} \sim 1/\alpha_e \approx 137 \gg m_1 R_{\text{crit}}$
Our critical radius $R_{\text{crit}}$ is defined by $\varepsilon_{1s} = -m_1$ for a **point** Dirac spinor moving in an extended nuclear core $R_N$. Not only does classical Maxwell self-energy require $m_1 R_1 \gtrsim \alpha_g / 2 \approx 17$, a canonical 't Hooft–Polyakov soliton has $M \simeq \frac{4\pi v}{e} f(\lambda/e^2)$ and $R_{\text{core}} \sim \frac{1}{e v}$, giving $M R_{\text{core}} \sim \frac{4\pi}{e^2} = \frac{1}{\alpha_e} \approx 137\text{–}245$—automatically $5\text{–}10\times$ larger than $m_1 R_{\text{crit}}$! By electric–magnetic duality, strong magnetic coupling $\alpha_g = 34.26$ is dual to weak electric coupling $\alpha_e \approx 1/137$, so overlapping extended solitons should be treated via 3D Yang–Mills–Higgs relaxation and Manton moduli-space dynamics rather than point-fermion Dirac/BSE equations.

### H4. Stipulated Constituents Instead of Explicit $G \to H$ Solitons ($\pi_2(G/H) \cong \mathbb{Z} \times \mathbb{Z}$)
Both Campbell and our `docs/02` stipulate $M^-$ ($-g_D$) and $N^+$ ($+g_D$) with ad hoc masses and core radii in "distinct conserved topological sectors". Because their unbroken $U(1)_{\text{EM}}$ fluxes cancel at infinity, non-annihilation naturally points to an explicit UV gauge group such as $SU(3) \to U(1) \times U(1)$ ($\pi_2(G/H) \cong \mathbb{Z} \times \mathbb{Z}$), where the two fundamental monopoles carry distinct topological charges, cannot annihilate, and have a known relative Taub–NUT moduli space (Lee, Weinberg & Yi 1996, `arXiv:hep-th/9602167`) in which masses, core radii, and interaction potentials are outputs of a renormalizable field theory rather than free parameters.

### H5. The Fractional Quark Charge ($e/3$) vs. Color-Magnetic Flux Dilemma
Minimal Dirac quantization against the electron ($e g_D = 2\pi$, $\alpha_g = 34.26$) produces an Aharonov–Bohm Dirac-string phase $e^{2\pi i / 3} \neq 1$ for $d/s/b$ quarks of charge $-e/3$. Only two UV-complete escapes exist:
1. **Purely color-singlet electromagnetic monopoles** must carry **$n = 3$ Dirac units** ($g = 3 g_D$, $\alpha_g = \frac{9}{4\alpha_e} = 308.33$), making strong coupling **nine times more violent** ($R_{\text{crit}} \propto \alpha_g$ grows $9\times$ larger!); or
2. **$n = 1$ monopoles carry compensating $SU(3)_c$ chromomagnetic charge** (as in $SU(5)$ or Pati–Salam monopoles), in which case two monopoles at $r \sim 10^{-17}\text{ m} \ll \Lambda_{\text{QCD}}^{-1} \sim 10^{-15}\text{ m}$ interact via **unscreened color-magnetic Yang–Mills fields** alongside $U(1)_{\text{EM}}$.

### H6. Basis Truncation ($30\%$ on $\text{H}_2$), Missing Breit Currents, Rigid Overlap, and Clamped Nuclei in `src/diatomic_molecule.py`
Our two-center Full-CI (`src/diatomic_molecule.py`) misses $30\%$ of the electronic $\text{H}_2$ covalent bond ($3.34\text{ eV}$ vs. exact $4.75\text{ eV}$) because the 2-fermion FCI uses only `{1s, 2s, 2p_{1/2}, 2p_{3/2}}` atomic states without the RKB polarization Gaussians included in $\text{MH}_2^+$; omits two-center Gaunt/Breit current–current operators; clamps nuclei despite $m_1 / m_2 = 0.15$; reports raw discretized RKB continuum levels when $\text{MH}_2^+$ dives below $-m_1$; and linearly superposes rigid cores for $d < 2 R_N$ without Maruhn–Greiner / Strutinsky deformed-shell effects or non-Abelian core pressure.

---

## 3. External Crates & Scientific Libraries Worth Pulling In Next

Rather than expanding bespoke C/NumPy solvers indefinitely, four battle-tested external stacks directly attack H1–H6:

1. **4-Component Relativistic Quantum Chemistry (`PySCF` & `HelFEM`)**:
   - [`PySCF`](https://github.com/pyscf/pyscf) (`pyscf.scf.dhf`, `pyscf.mcscf`): supports full 4-component Dirac–Coulomb–Gaunt–Breit SCF and relativistic CASSCF with finite nuclear charge models (`Gaussian` / `Fermi`) and configurable speed of light (`lib.param.LIGHT_SPEED = 1 / 34.2589998` in magnetic atomic units), directly resolving **H6** (Gaunt/Breit + larger orbital spaces).
   - [`HelFEM`](https://github.com/susilehtola/HelFEM): finite-element prolate-spheroidal diatomic Dirac–Hartree–Fock without Gaussian basis truncation error.
2. **3D Non-Abelian Soliton & Two-Monopole Relaxation (`faer` / `wgpu` in Rust, or `JAX` + `optimistix`)**:
   - [`faer`](https://github.com/sarah-quinones/faer-rs) + `rayon` / `wgpu` (or `JAX` + `lineax` + `optimistix` in Python): minimize the 3D lattice covariant $SU(2)_A \times SU(2)_B \to U(1)_{\text{EM}}$ Yang–Mills–Higgs + Dirac zero-mode energy functional on $128^3\text{–}256^3$ grids at fixed monopole separations $d$, replacing rigid ball/shell cartoons (**H1, H3, H4**) with genuine 3D nonlinear soliton deformation energies.
3. **Rigorous Ball Arithmetic (`FLINT` / `Arb` via `python-flint` or Rust `arb-sys` / `rug`)**:
   - Enclose $K_{2i\tau}(\sqrt{8 m_1 A r})$ and Prüfer ODE trajectories in outward-rounded arbitrary-precision intervals, turning floating-point $R_{\text{crit}}(Z_m)$ tables into rigorous mathematical theorems.
4. **Non-Hermitian Krylov & Multidimensional Quadrature (`SLEPc` / `ARPACK-ng` + `Cuba`)**:
   - Track complex-conjugate BSE eigenvalue branches cleanly with Ball–Chiu / Curtis–Pennington gauge-covariant vertices plus crossed-ladder boxes (**H2**).

---

## 4. Honest Relationship to Sister Repositories (and What Would Be Collage Horseshit)

- **Real mathematical & verification bridges**:
  - **[`obend`](https://github.com/emberian/obend)**:
    - `Obend.Analysis.Flowpipe` & `Obend.Hardware.Device.Enclosure` implement kernel-checked rational Picard–Lindelöf / Lie–Taylor ODE flowpipes over `CanonicalRat`. Our radial Prüfer equation $\theta'(r) = \frac{\kappa}{r}\sin(2\theta) - (\varepsilon - V_V(r)) + m_1 \cos(2\theta)$ is a bounded 1D smooth ODE on $[r_{\min}, r_{\max}]$ with $\partial_\varepsilon \theta' = -1 < 0$—a natural target for an outward-rounded rational interval certificate proving supercriticality for $R < R_{\text{crit}}$ with zero floating-point trust.
    - `Obend.Geometry.CochainAndGauge` formalizes 3D discrete exterior calculus (`CellComplex3D`, `discrete_stokes_exact`, `decMaxwell_divB_invariant`, and non-Abelian cube Wilson products). Extending $F = d_1 A$ (`d_2 F = 0`) to Villain plaquette sheets $F = d_1 A + 2\pi n$ with $d_2 n = \rho_{\text{mon}} \in \mathbb{Z}$ models quantized Dirac monopoles on a 3-complex with exact discrete Gauss/Stokes flux laws.
  - **[`spice-smt-bench`](https://github.com/emberian/spice-smt-bench)**: `LeanCert` rational interval paving provides a second direct route for machine-checked transcendental bounds on the exterior Rayleigh–Ritz and Bessel-matching inequalities.
- **What would be workshop-collage horseshit (do NOT do this)**:
  - Bolting capability tokens, BFT consensus (`Simplex` / `blocklace`), or Verkle vaults from **[`minidregg`](https://github.com/emberian/minidregg)** or **[`dregg`](https://github.com/emberian/dregg)** onto a relativistic QFT solver would be pure collage theater. What `magmatter` genuinely shares with `minidregg` and `dregg` is **epistemic structure**: separating machine-checked or primary-source-verified claims from open obligations (this file), and refuting false regimes constructively with explicit counterexamples rather than hand-waving.
