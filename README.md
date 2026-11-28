# magmatter

A chemistry of magnetic monopoles: the calculations that decide what forms of matter magnetic monopoles actually build.

Orion's Arm builds its strongest materials from magmatter: atoms whose nuclei and shells are magnetic monopoles interacting with Dirac magnetic fine-structure constant $\alpha_g = \frac{1}{4\alpha_e} \approx 34.26$ where ordinary atoms have $\alpha_e \approx 1/137$. Luke Campbell worked the original May 2008 scaling argument from the coupling constant up, and a May 2014 revision postulated short-distance magnetic screening plus Higgs-mediated binding at $3 \times 10^{-19}\text{ m}$.

This repository tackles both questions:
1. **Auditing the lore & the point-particle baseline** (`docs/01`–`03`, `src/`): what Campbell assumed vs. derived, what point-fermion + finite-core relativistic QFT (`Dirac`, `Salpeter–Breit`, `DSE/BSE`, `two-center Full-CI`) actually produces, and where that point-particle picture breaks down.
2. **Moving beyond the electron-proton cartoon (Wave 2)**: self-consistent multi-$Z_m$ magmatter periodic tables (harmonic-oscillator / nuclear magic numbers and valence spill-out), supercritical quasi-molecular pair emission at $d < d_{\text{crit}}$, condensed shell-core solids, inverse design across parameter space, and **non-Abelian multi-monopole solitons & moduli-space quantum mechanics** ($SU(3) \to U(1) \times U(1)$ / Taub–NUT, where $M R_{\text{core}} \sim 1/\alpha_e \approx 137$ is an output of weak electric coupling rather than an input).

## Where things are

- `START.md` & `TERMINAL.md`: initial problem statement and session rules.
- `docs/01-campbell-audit.md`: primary-source audit of Campbell's May 2008 Wayback text and May 2014 revision against primary QFT papers read in full, showing that one URL hides two incompatible models and proving via an exterior Rayleigh–Ritz bound ($\le -3.38\,Z_m\text{ GeV}$ on $[1\text{ fm}, 2\text{ fm}]$) that no short-distance core physics preserving the Dirac flux can cap magnetic binding at MeV.
- `docs/02-bound-state-equations-and-methods.md`: strong-coupling point-constituent + form-factor two-body equations and solution methods.
- `docs/03-point-core-baseline-and-corrections.md`: complete Wave 1 numerical results, explicit methodological corrections (benchmark gaps, ZPE definitions, spinless worldline vs. spinor BSE, dived continuum resonances), and three positive findings in the Wave 1 data.
- `HORSESHIT.md`: candid audit of refuted lore claims, idealized cartoons in our own Wave 1 solvers, and external libraries (`PySCF`, `HelFEM`, `faer`, `FLINT`/`Arb`, `JAX`) that replace them.
- `reviews/`: cross-family technical audits (starting with `reviews/01-astra-wave1-audit.md` by GPT-6.2 Astra).
- `src/` & `results/`:
  - `src/dirac_salpeter.py` & `results/dirac_salpeter_results.json`: Prüfer-phase finite-core Dirac spectra, critical core radii $R_{\text{crit}}(Z_m)$, momentum-space Salpeter–Breit/RPA, and spherical Dirac–Hartree–Slater screening.
  - `src/bse_worldline.c` & `results/bse_worldline_results.json`: OpenMP C11 4D Euclidean Dyson–Schwinger gap solver, spinor 4D rainbow-ladder BSE (4D Pauli–Villars vs. 3D spatial soliton form factors), and spinless scalar-QED worldline Monte Carlo.
  - `src/diatomic_molecule.py` & `results/diatomic_molecule_results.json`: prolate-spheroidal two-center relativistic Dirac and `{1s, 2s, 2p}` 2-fermion Full-CI solver for $\text{MH}_2^+$ and $\text{MH}_2$, plus relativistic $E1$ London dispersion and nuclear zero-point estimates.
- `sources/`: forum finds collected on 2026-11-27 in [nextember](https://github.com/emberian/nextember).

## What Wave 1 Established (and Where It Must Go Next)

1. **Solitonic Monopoles vs. Prescribed-Core Diving**:
   In a point-Dirac + static-core model at $m_1 = 1.5\text{ TeV}$, $1s_{1/2}$ dives into $\varepsilon \le -m_1$ below $R_{\text{crit}}(1) = 17.016\,\lambda_{C,1} = 2.24 \times 10^{-18}\text{ m}$ (hollow shell; same $\alpha_g / (2 R) \simeq m_1$ scale as exterior Maxwell self-energy) or $24.816\,\lambda_{C,1} = 3.26 \times 10^{-18}\text{ m}$ (uniform ball), ruling out Campbell's $R \approx 1.5 \times 10^{-19}\text{ m}$ ($1.14\,\lambda_{C,1}$). Crucially, canonical 't Hooft–Polyakov solitons have $M R_{\text{core}} \sim 1/\alpha_e \approx 137 \gg 25$, placing solitonic monopoles **automatically in the subcritical, semiclassical moduli-space regime**.
2. **A Nuclear-Style Harmonic-Oscillator Periodic Table**:
   Inside a uniform ball core, $V_V(r) = -\frac{Z_m\alpha_g}{2 R}(3 - r^2/R^2)$ turns buried magatoms into **relativistic 3D harmonic oscillators** ($\hbar\omega \approx 51.4\text{ GeV}$ at $m_1 R = 30$; $18.6\text{ GeV}$ at $m_1 R = 60$), clustering shells into oscillator/nuclear magic numbers ($2, 8, 20, 28, 50, 82, \dots$) until $Z_m$ crosses the valence spill-out threshold $Z_m^*$.
3. **Shell-Core Condensed Solids ($50\text{–}300+\text{ GeV}$) & Marginal Ball Dispersion at $Z_m = 1$**:
   *(Benchmark note: `src/diatomic_molecule.py` gives $2.675\text{ eV}$ vs. exact $2.7925\text{ eV}$ on $\text{H}_2^+$, and $3.338\text{ eV}$ vs. exact $4.747\text{ eV}$ on $\text{H}_2$ in its unpolarized `{1s, 2s, 2p}` FCI basis, with 4 extra RKB polarization shells present only in $\text{MH}_2^+$.)* For $Z_m = 1$ at non-overlapping contact ($d = 2 R_N$), spin-pairing exchange splitting is $< 5\text{ MeV}$, and smooth-ball dispersion ($-0.18\text{ to }-0.60\text{ GeV}$) is marginal against contact harmonic ZPE ($\frac{1}{2}\omega_{\text{harm}} \approx 0.26\text{–}0.89\text{ GeV}$; box localization at $w = 0.5 R_N$ costs $2.5\text{–}9.9\text{ GeV}$). However, **hollow-shell cores bind at $-51\text{ to }-95\text{ GeV}$ in unpolarized FCI, $-254\text{ to }-293\text{ GeV}$ in $E1$ dispersion, and $-535\text{ to }-707\text{ GeV}$ in $\text{MH}_2^+$**, supporting a dense condensed solid on Campbell's $100\text{–}300\text{ GeV}$ energy scale via dispersion/induction/ionic cohesion rather than $sp^3$ covalency.
4. **Supercritical Quasi-Molecules from Subcritical Atoms**:
   Subcritical isolated magatoms (`ball_R30`, `shell_R18`) form $\text{MH}_2^+$ quasi-molecules whose $1\sigma_g$ level dives into the lower continuum ($\varepsilon < -m_1$) at $d_{\text{crit}} > 2 R_N$, enabling spontaneous vacuum pair emission in slow monopole–ion collisions analogous to supercritical $U + U$ heavy-ion QED.

## Active Wave 2 Directions & Sister Repositories

- **Track A — The Magmatter Periodic Table ($Z_m = 1 \dots 40+$)**: Self-consistent Dirac–Hartree–Fock across core profiles and $R_N(Z_m)$ scalings, mapping oscillator/spin–orbit magic numbers and the valence spill-out atomic number $Z_m^*$.
- **Track B & E — Supercritical Quasi-Molecular Collisions & Shell-Core Solids**: Critical distance $d_{\text{crit}}$, Gamow continuum resonance widths $\Gamma(d)$, and polarized-basis / `PySCF`-checked bulk modulus and equation of state of shell-core condensates.
- **Track C & D — Non-Abelian Solitons ($SU(3) \to U(1) \times U(1)$), Moduli Quantization & Inverse Design**: 3D gauge–Higgs soliton relaxation vs. the Taub–NUT metric (Lee, Weinberg & Yi 1996; Gibbons & Manton 1986), plus an inverse-design map of where exterior directional bonds appear across parameter space.
- **Sister Workshop Repositories**:
  - **[`obend`](https://github.com/emberian/obend)** (`Obend.Analysis.Flowpipe` rational interval ODE enclosures for certifying critical internuclear distances $d_{\text{crit}}$; `Obend.Geometry.CochainAndGauge` discrete exterior calculus & cellular gauge fields) and **[`spice-smt-bench`](https://github.com/emberian/spice-smt-bench)** (`LeanCert` interval paving).
  - **[`minidregg`](https://github.com/emberian/minidregg)** & **[`dregg`](https://github.com/emberian/dregg)**: connected by assurance hygiene (explicit obligation registers in `HORSESHIT.md` and primary-source verification) rather than forced code coupling.
