# Wave 1 Baseline Synthesis & Methodological Corrections: Point-Fermion Magatoms vs. Solitonic Reality

This document records the complete numerical results of the Wave 1 point-constituent + prescribed-core solvers (`src/dirac_salpeter.py`, `src/bse_worldline.c`, `src/diatomic_molecule.py`), states what those calculations establish—including three positive physical phenomena present in the data—and records explicit methodological corrections to our initial Wave 1 interpretation (following a colleague review).

---

## 1. Scope Warning: Point-Constituent Atomic Analogues vs. Classical/Moduli Solitons

All three Wave 1 solvers inherit a specific modeling choice from Find 17's prompt (*"solve the Dirac equation for a light monopole bound to a heavy one"*): they treat the magtron ($m_1 = 1.5\text{ TeV}$) and magnucleus ($m_2 = 10\,Z_m\text{ TeV}$) as point spin-$1/2$ (or spin-$0$) fields coupled through prescribed static core potentials (`ball`, `shell`, `exp`) or momentum-space form factors.

**Why this is a restricted slice rather than the whole theory of magmatter**:
- In any canonical 't Hooft–Polyakov non-Abelian gauge–Higgs monopole ($M_{\text{mon}} \simeq \frac{4\pi v}{e} c(\lambda/e^2)$ with $c(0) = 1$, core radius $R_{\text{core}} \simeq \frac{1}{e v}$), the dimensionless product of mass and core size is fixed by the **weak electric** coupling:
  $$M_{\text{mon}} R_{\text{core}} \sim \frac{4\pi}{e^2} = \frac{1}{\alpha_e} \approx 137 \gg m_1 R_{\text{crit}}(Z_m = 1) \in [14.8, 24.8].$$
  Classical gauge–Higgs solitons are therefore **automatically $5\text{–}8\times$ wider than their own Compton supercriticality radius**, never dive into a point-fermion Dirac sea, and admit a controlled semiclassical expansion in $\alpha_e \approx 1/137$ via **3D multi-monopole Yang–Mills–Higgs relaxation and geodesic/quantum dynamics on the monopole moduli space** (Manton 1982; Gibbons & Manton 1986; Lee, Weinberg & Yi 1996; Weinberg & Yi 2006).
- Furthermore, choosing a UV gauge group such as $SU(3) \to U(1) \times U(1)$ ($\pi_2(G/H) \cong \mathbb{Z} \times \mathbb{Z}$) produces two distinct fundamental monopole species carrying orthogonal topological charges that **cannot annihilate**, governed at long range by an exact Taub–NUT moduli-space metric (Lee, Weinberg & Yi 1996) rather than ad hoc rigid form factors. Wave 2 develops that solitonic formulation alongside the multi-$Z_m$ periodic table and supercritical quasi-molecular scattering.

---

## 2. Finite-Core Dirac Spectra, Critical Core Radii, and the Harmonic-Oscillator Interior (`results/dirac_salpeter_results.json`)

### 2.1 Code Validation vs. Regime Scope
`src/dirac_salpeter.py` integrates the bounded Prüfer phase $\theta(r) = \text{atan2}(F(r), G(r))$ and log-amplitude $\ln\rho(r)$, matching near the interior classical turning point when $\varepsilon - m_1 < V_V(R)$ to prevent growing-mode contamination in classically forbidden core barriers.
- Against Godunov, Machet & Vysotsky (2017, Table I; $m_e R = 0.031$, $Z\alpha_e \in [1.17, 1.30]$), the solver reproduces $\varepsilon_{1s}/m_e$ to $\le 4.3 \times 10^{-4}$ (`-0.29594, -0.66392, -0.88310, -0.97757` vs `-0.296, -0.664, -0.883, -0.978`) and finds $Z_{\text{crit}} = 177.463 \in [177, 178]$. *(Note: this benchmark tests the ODE integrator at $Z\alpha \approx 1.3$, not the physical validity of a prescribed-core Dirac Hamiltonian at $Z_m \alpha_g = 34.26\text{–}411$.)*
- At $m_1 R = 100$ ($Z_m = 1$), the turning-point-matched solver reproduces GPT-6.2 Astra's independent shooting values to all 8 digits (`eps/m1 = 0.49489148`, `P(r > R) = 1.0616e-24` for uniform ball; `eps/m1 = 0.65783840`, `P(r > R) = 2.4436e-3` for hollow shell).

### 2.2 Critical Core Radii $R_{\text{crit}}(Z_m)$ for $1s_{1/2}$ Diving ($\varepsilon = -m_1$)

For $m_1 = 1.5\text{ TeV}$ ($\lambda_{C,1} = 1.3155 \times 10^{-19}\text{ m}$, $\alpha_g = 34.2590$):

| $Z_m$ | $Z_m \alpha_g$ | $m_1 R_{\text{crit}}^{\text{shell}}$ | $R_{\text{crit}}^{\text{shell}}$ ($\text{m}$) | $m_1 R_{\text{crit}}^{\text{ball}}$ | $R_{\text{crit}}^{\text{ball}}$ ($\text{m}$) | $m_1 R_{\text{crit}}^{\text{exp}}$ | $m_1 R_{\text{crit}}^{\text{ball, run}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| $1$ | $34.259$ | $17.01643$ | $2.2385 \times 10^{-18}$ | $24.81559$ | $3.2645 \times 10^{-18}$ | $14.76195$ | $23.21610$ |
| $2$ | $68.518$ | $34.19741$ | $4.4987 \times 10^{-18}$ | $50.51628$ | $6.6455 \times 10^{-18}$ | $31.26438$ | $47.70069$ |
| $6$ | $205.554$ | $102.75477$ | $1.3518 \times 10^{-17}$ | $153.29743$ | $2.0166 \times 10^{-17}$ | $98.44361$ | $146.63903$ |
| $12$ | $411.108$ | $205.54257$ | $2.7039 \times 10^{-17}$ | $307.46396$ | $4.0447 \times 10^{-17}$ | $200.08819$ | $296.38723$ |

- **Note on $17.016$ vs. $17.13$**: The closeness of $m_1 R_{\text{crit}}^{\text{shell}}(1) = 17.01643$ to the classical exterior Maxwell self-energy ratio $\frac{\alpha_g}{2} = 17.1295$ is **not** an independent physical corroboration: inside a hollow shell $V_V(r < R) = -\alpha_g / R$, which crosses $-2 m_1$ near $m_1 R = \alpha_g / 2$, the exact same ratio appearing in $\frac{\alpha_g}{2 R} \le m_1$.
- **Campbell's stipulated radius ($R = 1.5 \times 10^{-19}\text{ m} = 1.1402\,\lambda_{C,1}$)**: $24{,}002$ single-particle Dirac states across $|\kappa| \le 29$ sit below $-m_1$ in the static ball model; restoring physical $\alpha_g = 34.26$ on top of an attractive scalar Yukawa well ($\alpha_S = 1.206$) still leaves $29$ radial $\kappa = -1$ levels below $-m_1$.

### 2.3 The Magnetic Hydrogen Spectrum Is a Relativistic 3D Harmonic Oscillator, Not Bohr Rydberg

Inside a uniformly charged ball core, $V_V^{\text{ball}}(r) = -\frac{Z_m\alpha_g}{2 R}\left(3 - \frac{r^2}{R^2}\right)$ is a **3D harmonic oscillator** of classical frequency $\omega_{\text{osc}} = \sqrt{\frac{Z_m \alpha_g}{m_1 R^3}}$ ($\hbar\omega_{\text{osc}} = 53.0\text{ GeV}$ at $m_1 R = 30$; $18.9\text{ GeV}$ at $m_1 R = 60$; $8.8\text{ GeV}$ at $m_1 R = 100$):

| Profile & $m_1 R$ | $1s_{1/2}$ $\varepsilon/m_1$ ($E_{\text{bind}}$) | $2p_{3/2}$ $\varepsilon/m_1$ ($E_{\text{bind}}$) | $2p_{1/2}$ $\varepsilon/m_1$ ($E_{\text{bind}}$) | $2s_{1/2}$ $\varepsilon/m_1$ ($E_{\text{bind}}$) | $3d_{5/2}$ $\varepsilon/m_1$ ($E_{\text{bind}}$) | $P_{1s}(r > R)$ |
|---|---:|---:|---:|---:|---:|---:|
| `ball`, $26.0$ | $-0.91044$ ($2865.7\text{ GeV}$) | $-0.86700$ ($2800.5\text{ GeV}$) | $-0.86835$ ($2802.5\text{ GeV}$) | $-0.82554$ ($2738.3\text{ GeV}$) | $-0.82403$ ($2736.1\text{ GeV}$) | $1.93 \times 10^{-9}$ |
| `ball`, $30.0$ | $-0.65964$ ($2489.5\text{ GeV}$) | $-0.62448$ ($2436.7\text{ GeV}$) | $-0.62538$ ($2438.1\text{ GeV}$) | $-0.59064$ ($2386.0\text{ GeV}$) | $-0.58963$ ($2384.5\text{ GeV}$) | $2.17 \times 10^{-11}$ |
| `ball`, $40.0$ | $-0.25006$ ($1875.1\text{ GeV}$) | $-0.22712$ ($1840.7\text{ GeV}$) | $-0.22750$ ($1841.3\text{ GeV}$) | $-0.20475$ ($1807.1\text{ GeV}$) | $-0.20431$ ($1806.5\text{ GeV}$) | $2.05 \times 10^{-14}$ |
| `ball`, $60.0$ | $+0.16240$ ($1256.4\text{ GeV}$) | $+0.17494$ ($1237.6\text{ GeV}$) | $+0.17482$ ($1237.8\text{ GeV}$) | $+0.18730$ ($1219.1\text{ GeV}$) | $+0.18743$ ($1218.9\text{ GeV}$) | $1.10 \times 10^{-18}$ |
| `ball`, $100.0$ | $+0.49489$ ($757.7\text{ GeV}$) | $+0.50073$ ($748.9\text{ GeV}$) | $+0.50071$ ($748.9\text{ GeV}$) | $+0.50653$ ($740.2\text{ GeV}$) | $+0.50656$ ($740.2\text{ GeV}$) | $1.06 \times 10^{-24}$ |
| `shell`, $17.5$ | $-0.94507$ ($2917.6\text{ GeV}$) | $-0.93206$ ($2898.1\text{ GeV}$) | $-0.93216$ ($2898.2\text{ GeV}$) | $-0.90844$ ($2862.7\text{ GeV}$) | — | $1.24 \times 10^{-2}$ |
| `shell`, $30.0$ | $-0.13751$ ($1706.3\text{ GeV}$) | $-0.13288$ ($1699.3\text{ GeV}$) | $-0.13290$ ($1699.3\text{ GeV}$) | $-0.12433$ ($1686.5\text{ GeV}$) | — | $7.54 \times 10^{-3}$ |
| `shell`, $100.0$ | $+0.65784$ ($513.2\text{ GeV}$) | $+0.65829$ ($512.6\text{ GeV}$) | $+0.65829$ ($512.6\text{ GeV}$) | $+0.65912$ ($511.3\text{ GeV}$) | — | $2.44 \times 10^{-3}$ |

Look at the `ball` level clustering: $1s$ ($N_{\text{osc}} = 0$), then $\{2p_{1/2}, 2p_{3/2}\}$ ($N_{\text{osc}} = 1$, gap $51.4\text{ GeV}$ at $R=30$, $18.6\text{ GeV}$ at $R=60$, $8.7\text{ GeV}$ at $R=100$), then $\{2s_{1/2}, 3d_{3/2}, 3d_{5/2}\}$ nearly degenerate to $< 0.3\text{ GeV}$ ($N_{\text{osc}} = 2$)! **Buried magatoms follow 3D harmonic-oscillator / nuclear shell magic numbers ($2, 8, 20, 40, 70$ before spin–orbit splitting, shifting toward $2, 8, 20, 28, 50, 82$ with relativistic spin–orbit), not hydrogenic $2n^2$ shells**—until $Z_m$ grows large enough for outer occupied shells to spill past $R_N$.

---

## 3. Two-Body Salpeter–Breit, 4D BSE, and Spinless Worldline QMC (`results/bse_worldline_results.json`)

- **Momentum-Space Salpeter–Breit ($m_1 = 1.5\text{ TeV}, m_2 = 10\text{ TeV}$, exponential core)**: Recoil reduces No-Pair $1^1S_0$ binding by $\sim 12\%$ relative to fixed-source 1-body Dirac (`2200.4 GeV` vs `2483.7 GeV` at $m_1 R = 18$; `1342.9 GeV` vs `1523.1 GeV` at $m_1 R = 30$), with $1^3S_1 - 1^1S_0$ Breit hyperfine splittings of $2.96\text{ GeV}$ ($m_1 R = 18$) down to $0.21\text{ GeV}$ ($m_1 R = 45$).
- **4D Euclidean Rainbow-Ladder BSE vs. Spinless Worldline QMC (Correction 8f)**:
  - In `bse_4d_0mp` (spin-$1/2$ Dirac fermions), replacing the 4D Pauli–Villars cutoff $(1 + q_E^2 R^2)^{-1}$ by a 3D rest-frame soliton form factor $(1 + q_\perp^2 R^2)^{-1}$ raises binding by only $10\text{–}23\%$ (`279.8 -> 306.0 GeV` Landau, `324.7 -> 384.7 GeV` Feynman at $m_1 R = 20$; `103.9 -> 127.3 GeV` Landau, `136.1 -> 163.5 GeV` Feynman at $m_1 R = 50$).
  - By contrast, `worldline_all_orders` in `src/bse_worldline.c` omits the Dirac spin factor (`wl_action_kin` simulates **spinless scalar QED** at $m_1 R = 20, 25, 35, 50$), giving static/retarded bindings of $2244.0, 1784.8, 1310.1, 926.0\text{ GeV}$ (with all-orders retardation+crossed shift $-0.36$ to $+3.76\text{ GeV}$). Because spinless particles lack Pauli/spinor stabilization and collapse much earlier in $1/r$ potentials than Dirac fermions, **comparing spinor rainbow-ladder BSE directly to spinless worldline QMC does not isolate the spinor crossed-ladder contribution**. What `worldline_all_orders` *does* show cleanly within scalar QED is that for heavy–light mass ratio $m_2 / m_1 = 6.67$, all-orders retardation + crossed exchange shifts the static scalar binding by $< 0.4\%$.

---

## 4. Two-Center Diatomics (`results/diatomic_molecule_results.json`): Three Positive Findings and Four Caveats

### 4.1 Methodological Caveats on `src/diatomic_molecule.py` (Corrections 8a–8c, 8h)
1. **Electronic $\text{H}_2^+ / \text{H}_2$ benchmark gap (`8a`)**: Our two-center RKB solver gives $D_e(\text{H}_2^+) = 2.675\text{ eV}$ at $2.0\,a_0$ vs. exact $2.7925\text{ eV}$ at $1.997\,a_0$ ($4.2\%$ low), while our 2-fermion FCI in the unpolarized atomic `{1s, 2s, 2p_{1/2}, 2p_{3/2}}` basis gives $D_e(\text{H}_2) = 3.338\text{ eV}$ at $1.5\,a_0$ vs. exact $4.747\text{ eV}$ at $1.401\,a_0$ (**missing $30\%$ of the electronic covalent bond** due to absent $d/f$ polarization functions and cusp correlation).
2. **Basis asymmetry between $\text{MH}_2^+$ and $\text{MH}_2$ FCI (`8b`)**: $\text{MH}_2^+$ includes 4 RKB Gaussian polarization shells per center (`pol_widths`), whereas the 2-fermion FCI uses only `{1s, 2s, 2p_{1/2}, 2p_{3/2}}` atomic states. On `shell_R36`, $\text{MH}_2^+$ binds by $-534.8\text{ GeV}$ at contact ($d = 2 R_N$) while the unpolarized $\text{MH}_2$ FCI gives $-51.1\text{ GeV}$ vs. $-254.0\text{ GeV}$ in the 1-center $E1$ London dispersion formula—indicating substantial under-capture of induction/dispersion in the unpolarized 4-shell FCI basis.
3. **Contact harmonic ZPE vs. box-localization cost (`8c`)**: At contact curvature $U''(2 R_N) = 42 C_6 / (2 R_N)^8$, the harmonic zero-point estimate $\frac{1}{2}\omega_{\text{harm}}$ for the two uniform balls (`0.89 GeV` at $R=30$, `0.26 GeV` at $R=60$) is comparable in magnitude to their dispersion wells (`-0.50` to `-0.60 GeV` at $R=30$, `-0.18` to `-0.22 GeV` at $R=60$), whereas our $w = 0.5 R_N$ box kinetic estimate (`9.87 GeV`, `2.47 GeV`) is $10\times$ larger. Smooth-ball dispersion at $Z_m = 1$ is therefore **marginal**, not $20\times$ unbound.

### 4.2 Positive Findings Already in `results/diatomic_molecule_results.json`
1. **A 50–300+ GeV Shell-Core Condensed Phase**:
   For hollow-shell cores at non-overlapping contact ($d = 2 R_N$), neutral $\text{MH}_2$ binds by **$-95.3\text{ GeV}$** (`shell_R18`) and **$-51.1\text{ GeV}$** (`shell_R36`) even in the unpolarized `{1s, 2s, 2p}` FCI, with 2nd-order $E1$ dispersion reaching **$-293.4\text{ GeV}$** and **$-254.0\text{ GeV}$** against harmonic ZPEs of $32.7\text{ GeV}$ and $15.2\text{ GeV}$ (and $\text{MH}_2^+$ ion-atom binding of **$-707.5\text{ GeV}$** and **$-534.8\text{ GeV}$**). Although spin-blind ($|E_T - E_S| < 5\text{ MeV}$), $50\text{–}300\text{ GeV}$ per contact in a 12-neighbor fcc/hcp lattice represents a genuine ultra-dense magmatter solid on Campbell's 2014 energy scale.
2. **Supercritical Quasi-Molecules Built from Subcritical Atoms**:
   In `ball_R30` (isolated $\varepsilon_{1s} = -0.660\,m_1 > -m_1$) and `shell_R18` (isolated $\varepsilon_{1s} = -0.891\,m_1 > -m_1$), bringing a second magnucleus in from infinity drives the $\text{MH}_2^+$ $1\sigma_g$ level across $\varepsilon = -m_1$ **while the cores are still well separated** ($d_{\text{crit}} \in (3.0\,R_N, 4.0\,R_N)$ for `ball_R30`; $d_{\text{crit}} > 4.0\,R_N$ for `shell_R18`). This is the magnetic analogue of supercritical $U + U$ heavy-ion collisions (Reinhardt, Müller & Greiner): slow collisions or ion-atom encounters spontaneously emit antimagtrons from the vacuum. *(Crucially, once `dived_MH2_plus_bare = true`, real eigenvalues below $-m_1$ in a finite box/RKB basis represent discretized lower-continuum resonances rather than true bound Born–Oppenheimer potential curves.)*
3. **Overlap Region ($d < 2 R_N$) Requires Deformed Shell / Soliton Dynamics**:
   The $-157\text{ to }-806\text{ GeV}$ drop for $d < 2 R_N$ reflects linearly superposed rigid cores without non-Abelian core energy or Maruhn–Greiner / Strutinsky deformed-shell rearrangement; whether overlapping magatoms fuse or arrest in a metastable molecular isomer requires either deformed multi-fermion shell calculations or 3D gauge–Higgs soliton relaxation.

---

## 5. Additional Diagnostics from Unconditioned Cross-Family Audits (`reviews/02`–`04`)

Three independent blind reviews of the pre-review Wave 1 snapshot—by GPT-6.2 Astra ([`02-astra-blind-framing.md`](../reviews/02-astra-blind-framing.md)), Kimi ([`03-kimi-blind-framing.md`](../reviews/03-kimi-blind-framing.md)), and Devin ([`04-devin-blind-framing.md`](../reviews/04-devin-blind-framing.md))—identified concrete numerical defects in the Wave 1 prototype scripts that are superseded in the Wave 2 solvers (`src/periodic_table.py`, `src/inverse_design.py`, `src/supercritical_molecules.py`, `src/shell_core_solid.py`, `src/su3_solitons_and_moduli.py`):

1. **Forward Coulomb singularity in momentum-space Salpeter quadrature (`src/dirac_salpeter.py:421–463`)**: Tensor-product Gauss–Legendre integration across $p = k, z \to 1$ without analytic logarithmic singularity subtraction causes $O(100\text{ GeV})$ drift under angular refinement (`1339.1 -> 1506.8 -> 1723.2 GeV` at $m_1 R = 30$, crossing the exact no-pair Coulomb ceiling $\alpha_g / R = 1712.95\text{ GeV}$ at unbalanced angular/radial node counts), and the triplet channel omits $^3S_1\text{–}^3D_1$ tensor mixing.
2. **DSE angular factor, UV clamps, and worldline periodic images (`src/bse_worldline.c`)**: The auxiliary rainbow DSE routine uses $1/(8\pi^3)$ rather than $1/(4\pi^3)$ after the trivial $4\pi$ two-sphere integration and hits hard floors (`A >= 0.1`, `B >= 1 GeV`) on the subtracted $m_1 R = 1.14$ row; `worldline_all_orders` truncates periodic Euclidean photon images at $j = \pm 2$ (`~8–20 GeV` static-kernel offset) and anchors thermodynamic integration at the first Gauss–Legendre node $\lambda \approx 0.0199$.
3. **Barrier-matching tail drift and exterior dimer bound (`src/diatomic_molecule.py`)**: Matching `build_atomic_spinor` at $r = R$ inside the classically forbidden oscillator barrier contaminates deep ball tails (`P_out ~ 1.8e-5` vs turning-point `6.92e-19` on `ball_R60`, violating Cauchy–Schwarz $|S_{AB}| \le 2\sqrt{P_{\text{out}}}$), while `results/diatomic_molecule_results.json`'s dispersion block stored stale pre-turning-point `prob_1s_outside_core` entries. Conversely, even on the Wave 1 `shell_R18` and `shell_R36` singlet curves with an impenetrable hard wall at contact $d = 2 R_N$, a normalized nuclear wavepacket on $[2 R_N, 3 R_N]$ already has negative total energy (`-35.46 GeV` and `-22.92 GeV`), proving bound exterior dimers within that potential (`docs/05` upgrades both the 4-component CI basis and the wall-bounded nuclear solver).
4. **Incremental discharge threshold (`dirac_salpeter_results.json:816–1042`)**: Spontaneous sea neutralization requires incremental total-mass drop $M_N - M_{N+1} > m_1$ at each emitted antimagtron rather than fixed-occupancy subcriticality alone, distinguishing self-discharged dressed magnuclei from externally neutralized configurations (`docs/04`).
