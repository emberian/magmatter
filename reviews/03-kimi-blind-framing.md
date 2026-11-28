> **Provenance**: Independent, unconditioned blind framing & code/data review by **Kimi** (`kimi-code` 2.5.3), given only the pre-review Wave 1 repository snapshot (`ea8ce78` + Wave 1 solvers/JSONs) and primary papers, with no access to the colleague steer or `docs/03`.
> *Conductor verification note*: Kimi's catches on the exact annulus integral (`-4.57 GeV` vs the `1/(2L)` bound `-3.38 GeV`), `ball` $R_{\text{crit}} = 24.82\,\lambda_{C,1}$, SM Higgs contact factor $e^{-m_H d} = 1.59 \times 10^{-2}$, stale dispersion `prob_1s_outside_core` in `diatomic_molecule_results.json`, and the Barrie (`1607.03987`) / Godunov (`1707.07497`) arXiv IDs are all verified; in §2.2, $\int d^3 k / (2\pi)^3 = (2\pi / 8\pi^3) \int k^2 dk dz = (1 / 4\pi^2) \int k^2 dk dz$, so `dirac_salpeter.py`'s `p*sqrt(wp)/(2*pi)` weight is algebraically right (its actual discretization issue is the unsubtracted $p=k, z\to 1$ singularity identified in `reviews/02-astra-blind-framing.md`).

# Independent physics and framing review of `blind_snapshot`

## Scope and bottom line

I reviewed only the supplied snapshot and the specified papers in `paperbin`. I did not inspect any parallel development tree or any evaluation harness. Line references below are to the snapshot unless a paper is named explicitly.

**Bottom line.** The point-Dirac/external-static-core problem is a useful *conditional effective model*, and its finite-source one-body Dirac sector is the strongest part of the project. It correctly replaces the meaningless nonrelativistic Bohr estimate, diagnoses fall-to-the-center, and gives reproducible critical radii for specified potentials. It does **not** establish the spectrum or chemistry of actual monopole solitons. For the Orion's Arm composite-soliton premise, the light particle's core is expected to be tens of Compton wavelengths across, precisely the regime in which its replacement by a point Dirac fermion fails. A static form factor also cannot describe overlapping non-Abelian cores, derive their masses and radii, prove non-annihilation, or determine multi-monopole stability.

The README's broad “strong-coupling pinch” is therefore too definitive. Its clearest statements are conditional on one-body, fixed-source, ball/shell potentials. Its two-body binding energies vary by factors of several between inequivalent methods, its molecular output contains substantial non-overlap attractions that the headline omits, and its zero-point argument is not a bound-state calculation. There are also concrete numerical and implementation problems: a factor-of-two error in the Salpeter quadrature normalization, irreproducible exterior probabilities in the molecular JSON, an unrenormalized/clamped DSE point presented as data, and an incorrect Higgs suppression factor in `HORSESHIT.md`.

The physically interesting conclusion is not “magmatter is impossible.” It is:

1. Campbell's nonrelativistic scaling is invalid.
2. A stable point-Dirac magatom requires short-distance physics and is extremely core-model dependent.
3. One-body subcritical orbitals are often core-buried, strongly disfavoring ordinary valence covalency in those models.
4. Nevertheless, the snapshot itself finds **non-covalent two-center/polarization attraction**, sometimes large, and shell-core dispersion estimates well above its nuclear zero-point estimates. Whether these produce metastable molecules or merely accelerate core coalescence is unresolved.
5. The next decisive calculation must start from an explicit UV gauge–Higgs model and derive the soliton and collective-coordinate dynamics. More static-form-factor parameter scans cannot settle the question.

---

## 1. Foundational framing

### 1.1 What the static Dirac picture gets right

With \(A=Z_m\alpha_g\), the heavy-source equation

\[
H_D=-i\boldsymbol\alpha\cdot\nabla+\beta m_1+V_V(r),\qquad
V_V(r\simeq\infty)=-\frac{A}{r}
\]

is the appropriate first relativistic external-field problem if the light constituent really is an elementary fermion and the source can be clamped. At \(A>1\), a point Coulomb singularity is not a harmless perturbation. The radial exponents

\[
\gamma_\kappa=\sqrt{\kappa^2-A^2}
\]

become imaginary in low-\(|\kappa|\) channels, so a finite core or another short-distance boundary condition is required. The Prüfer formulation in `docs/02-bound-state-equations-and-methods.md:118-139` and `src/dirac_salpeter.py:97-185` is a sound way to solve the resulting regularized one-body problem.

The scale failure of Campbell's estimate is unambiguous. For the 2014 masses,

\[
\mu=\frac{m_1m_2}{m_1+m_2}=1304.35\ \mathrm{GeV},\qquad
E_1^{\rm NR}=\frac12\mu\alpha_g^2=765.4\ \mathrm{TeV},
\]

and

\[
\frac{a_{\rm NR}}{\lambda_{C,1}}
=\frac{m_1}{\mu\alpha_g}=0.03357,
\]

so \(a_{\rm NR}\simeq4.42\times10^{-21}\,\mathrm m\), far inside both the Compton wavelength and any plausible soliton core. This is not a small relativistic correction; the derivation is outside its domain.

The long-distance magnetic coupling is not screened to zero by ordinary electrically charged loops. Goebel–Thomaz explicitly find that the electric and magnetic couplings run oppositely and that the running pole interaction is weaker at shorter distance (`goebel-thomaz-1984-antishielding.txt:7-21,279-285`). The code's stepped leading-log estimate gives \(\alpha_g(1.5\,\mathrm{TeV})\simeq30.86\), close to the snapshot's quoted 31.0. This supports only a modest electroweak-loop reduction, not MeV screening. It is not a precision strong-field calculation: the code uses step thresholds and leading logs, omits \(W^\pm\), strong-field nonlinearities, and the actual UV gauge embedding (`src/dirac_salpeter.py:43-61`).

The exterior variational argument is also decisive against an MeV cap **if** the asymptotic Coulomb field remains. However, its numerical potential average is wrong. For the stated normalized trial function on \(L<r<2L\),

\[
u(r)=\sqrt{\frac2L}\sin\frac{\pi(r-L)}L,
\]

the exact average is

\[
\left\langle\frac1r\right\rangle
=\frac{2}{L}\int_0^1\frac{\sin^2(\pi x)}{1+x}\,dx
=\frac{0.676703}{L},
\]

not \(1/(2L)\). At \(L=1\,\mathrm{fm}\), this gives

\[
\langle H_{\rm NR}\rangle
=0.000147-4.5747=-4.5745\ \mathrm{GeV}
\]

per unit \(Z_m\), rather than \(-3.38\,\mathrm{GeV}\) in `docs/01-campbell-audit.md:119-121` and `HORSESHIT.md:16`. The conclusion becomes stronger, but the quoted number should be corrected.

### 1.2 Why it is not a justified picture of the proposed magatom

The premise in the snapshot is not simply “an elementary dual-QED fermion scattering off a heavy point charge.” The 2014 magtron is a composite fermionic monopole, and both constituents have structure (`docs/01-campbell-audit.md:38-45`). For a conventional gauge–Higgs soliton,

\[
M R_{\rm core}=O(\alpha_g)\quad\text{or}\quad O(\alpha_e^{-1}),
\]

so the core is tens to hundreds of reduced Compton wavelengths. The exterior Maxwell energy alone gives, under additional nonnegative-energy assumptions,

\[
E_B(R)\simeq\frac{\alpha_g}{2R}
\quad\Longrightarrow\quad R\gtrsim\frac{\alpha_g}{2M}=17.13\lambda_C
\]

at unit Dirac charge. This is a scale estimate, not a universal theorem—negative bare-mass counterterms or different UV physics can evade it—but it illustrates why \(R\gg\lambda_C\) is generic. A point probe samples an interior where the unbroken Abelian \(B_\mu\) description has disappeared.

There are four distinct problems that the snapshot sometimes conflates:

1. **Elementary dual-QED fermions with a phenomenological source.** Static form factors can be useful effective inputs at non-overlap, but pasting one onto a free Dirac vertex violates the off-shell Ward–Takahashi identity, as `HORSESHIT.md:32-33` acknowledges. A 3D soliton density and a 4D Pauli–Villars regulator are different physical models, not equivalent regularizations.
2. **An elementary light fermion in an actual soliton background.** The background must be computed from Yang–Mills–Higgs theory, including non-Abelian interior fields, fermion zero modes, recoil, and spectral flow.
3. **Two solitons.** One needs the nonlinear two-soliton energy and kinetic metric as functions of collective coordinates. Superposing two rigid scalar charge densities is not a solution once cores overlap.
4. **A UV-complete non-annihilating pair.** Zero net electromagnetic flux does not forbid annihilation. One must derive conserved topological/global charges and all allowed decay channels. Simply demanding \(\pi_2(G/H)=\mathbb Z^2\) is not a substitute for checking the full vacuum manifold, symmetry breaking sequence, strings, and sphaleron/instanton paths.

The supplied moduli-space papers make the correct two-soliton language explicit. Lee–Weinberg–Yi derive low-energy dynamics from a metric on monopole collective coordinates (`lee-weinberg-yi-1996-electromagnetic-duality-su3-monopoles.txt:38-66`). Lee–Lee include both the Taub–NUT kinetic metric and a vacuum-misalignment potential, obtaining classical and quantum spectra (`lee-lee-2001-generalized-dynamics-two-distinct-monopoles.txt:31-107,650-766`). Weinberg–Yi also state the validity conditions: low velocity and suppression of radiation and massive core excitations, with additional care at core overlap (`weinberg-yi-2006-magnetic-monopole-dynamics-duality.txt:7453-7470`). These are BPS/supersymmetric results, not ready-made answers for the Standard Model, but they are the right benchmark and structural guide.

Finally, fixed-source recoil is not a small quantitative afterthought when binding is \(O(m_1)\). The ratio \(m_1/m_2=0.15\) and binding energies of 1–3 TeV make a clamped 10 TeV source a questionable basis for percent-level spectra.

### 1.3 Higher charges and multi-monopole matter cannot be stipulated spherical

A “\(Z_m\) magnucleus” is not defined until one supplies a stable field configuration of that topological charge, its mass, size, spin, fermion zero modes, and decay channels. Gervalle–Volkov find that **Abelian electroweak embeddings** with \(|n|\ge2\) are unstable in \(j=|n|/2-1\), while the Cho–Maison \(n=2\) solution is stable in their perturbative analysis (`gervalle-volkov-2022-electroweak-monopole-stability.txt:11-26`). Their multi-charge Cho–Maison generalizations are axially deformed, develop rings and large quadrupoles, and their stability is explicitly unconfirmed (`gervalle-volkov-2022-electroweak-multimonopoles.txt:11-26`). Thus `HORSESHIT.md:35-36` is right to question a spherical higher-\(Z_m\) core, but no universal “all \(|Z_m|\ge2\) magnuclei are unstable” conclusion follows.

Likewise, Kogut–Dagotto–Kocić report lattice evidence for a strong-coupling chirally broken phase and a screened heavy-charge potential, but their no-photon/fixed-point interpretation is explicitly speculative (`kogut-1988-new-phase-qed.txt:11-17,151-159`). It motivates an unquenched UV calculation; it is not proof that every strong magnetic theory loses its long-range field. Barrie's linear potential is a strong-coupling compact-lattice artifact, not a continuum Coulomb-phase prediction (`barrie-2016-model-of-monopolium-lhc.txt:94-107,1111-1145`).

---

## 2. Audit of `dirac_salpeter.py` and its JSON

### 2.1 Finite-core Dirac sector: useful and reproducible, but conditional

The Godunov benchmark is genuinely good: the four energies agree to \(6.4\times10^{-5}\)–\(4.27\times10^{-4}\) in \(\varepsilon/m\), and \(Z_{\rm crit}=177.463\) lies in the published integer interval (`results/dirac_salpeter_results.json:9-37`; primary Table I at `godunov-2017-supercritical-nucleus-positron-pairs.txt:986-1025`). I independently reran nine ground-state calculations and reproduced the JSON eigenvalues and radial moments.

The resulting critical radii are model dependent:

- shell: \(17.01643\lambda_C\);
- uniform ball: \(24.81559\lambda_C\);
- exponential: \(14.76195\lambda_C\);
- running ball: \(23.21610\lambda_C\)

for \(Z_m=1\) (`results/dirac_salpeter_results.json:39-53`). The README's \(25.5\lambda_C\) and \(3.36\times10^{-18}\,\mathrm m\) do not match the supplied JSON, which gives \(24.81559\) and \(3.2645\times10^{-18}\,\mathrm m\) (`README.md:22`). “Exact critical radius” should also be read as “numerically solved within this external potential,” not an exact two-body or soliton threshold.

At the Campbell radius the code finds 24,002 dived states after angular degeneracy (`results/dirac_salpeter_results.json:88-151`). This is a powerful demonstration that the point-fermion/external-potential vacuum is deeply supercritical there. It is not a prediction of 24,002 physical emitted pairs: after the first occupations, self-consistent charged-vacuum screening, recoil, and extended-soliton dynamics are essential.

The reported ball spectra do support orbital burial: for example, at \(R=30\lambda_C\), \(\varepsilon_{1s}/m=-0.659636\), \(\langle r\rangle/R=0.1987\), and the JSON exterior probability is \(5.70\times10^{-13}\) (`results/dirac_salpeter_results.json:209-260`). At \(R=60\lambda_C\), the corresponding values are \(0.162401\), \(0.1674\), and \(5.62\times10^{-19}\) (`results/dirac_salpeter_results.json:321-349`). These are dramatic but cannot be transferred unchanged to the two-soliton problem.

Godunov et al. support the charged-vacuum interpretation of an empty level diving into the lower continuum (`godunov-2017-supercritical-nucleus-positron-pairs.txt:75-82,1321-1347`). They do not validate treating that point-particle picture as the semiclassical pair-production rate of extended monopoles.

### 2.2 Salpeter–Breit sector: a normalization bug invalidates quantitative comparisons

At `src/dirac_salpeter.py:462-467`, the code symmetrizes the kernel with

\[
\mu_i=\frac{p_i\sqrt{w_i}}{2\pi},\qquad W_{ij}=\mu_i\mu_j.
\]

But after azimuthal integration, the required measure is

\[
\int\frac{d^3k}{(2\pi)^3}
=\int\frac{k^2\,dk\,dz}{2\pi^2},
\]

so the correct symmetric weight is \(p_i\sqrt{w_i}/(\sqrt2\pi)\). The implemented interaction matrix is therefore **one half of the intended one**. This affects every no-pair and full-Salpeter number in `results/dirac_salpeter_results.json:575-725`. No weak-coupling hydrogen benchmark or continuum/grid extrapolation is supplied to catch it.

Even after fixing that factor, these approximations should not be averaged into a “best” spectrum. At \(R=30\lambda_C\), the JSON gives one-body Dirac binding 1523 GeV, no-pair Coulomb+Breit 1343 GeV, and full-Salpeter RPA 1711 GeV. At \(R=14\lambda_C\), the RPA binding is 4894 GeV, beyond the \(2m_1\) external-field diving scale. That is a property of an indefinite equal-time approximation, not a new stable physical atom.

### 2.3 Multi-magtron DHF: suggestive trends, not a neutralization calculation

The implementation is Dirac–Hartree with a local Slater/Fermi–Amaldi prescription, not exact Dirac–Hartree–Fock. The smoothed maximum used for the potential (`src/dirac_salpeter.py:529-540`) and the single approximate double-counting correction (`src/dirac_salpeter.py:631-636`) do not provide a variational total energy. “CONVERGED” is printed without storing or testing a final residual after the iteration cap (`src/dirac_salpeter.py:570-648`). The claimed incremental pair-discharge thresholds in the module docstring are not computed: there is no evaluation of \(M_N-M_{N+1}-m_1\), no charged-vacuum occupation dynamics, and early returns omit energies for the supercritical steps.

The JSON nevertheless contains an important counterpoint to universal orbital burial. In the self-consistent \(Z_m=6\) runs, exterior probabilities are 0.1606–0.1613 for the ball and 0.3751 for the shell (`results/dirac_salpeter_results.json:749-814`), while cascade entries reach 0.23–0.33 (`results/dirac_salpeter_results.json:851-951,1003-1038`). Screening and self-consistency can therefore unbind orbitals from the core. The README's blanket “\(P(r>R_N)\sim10^{-9}\)–\(10^{-2}\)” does not describe its own many-body outputs (`README.md:23`).

---

## 3. Audit of `bse_worldline.c` and its JSON

### 3.1 The DSE and BSE are not actually coupled

The BSE uses free denominators \(p_i^2+m_i^2\) and bare Dirac vertices (`src/bse_worldline.c:423-457`). No \(A(p^2)\) or \(B(p^2)\) from the DSE enters the BSE. Thus the output is a free-propagator rainbow-ladder calculation alongside a separate gap equation, not the coupled dressed system described in `docs/02:66-88` and `README.md:16`. Magnetic sea polarization and crossed boxes are absent.

At \(R=1.14\lambda_C\), the DSE output hits the imposed clamps exactly: `renorm_A_UV = 0.10000` and `renorm_M_UV_GeV = 10.00` (`results/bse_worldline_results.json:3`; clamps at `src/bse_worldline.c:218-224`). This is solver failure, not a physical UV mass. No cutoff, radial-grid, angular-grid, iteration-residual, or renormalization-point extrapolation is reported.

The power iteration keeps only the real part of a Rayleigh quotient (`src/bse_worldline.c:459-498`). It supplies no complex eigenpair residual, normalization, or proof that the selected branch is the ground state. Consequently, gauge variation is a useful warning but not an uncertainty band.

The numerical discrepancy is larger than the README/HORSESHIT characterization. Comparing static worldline binding with 4D-form-factor Landau BSE at common radii gives ratios **8.02, 7.86, 8.13, and 8.88** at \(R=20,25,35,50\lambda_C\), not merely “about five” (`results/bse_worldline_results.json:9-20`; compare `HORSESHIT.md:33`). At \(R=20\), the values are 2244 GeV versus 280 GeV. There is no controlled two-body spectrum here.

### 3.2 Worldline QMC: an interesting estimator with unquantified systematics

The scalar worldline action is a promising way to include crossed exchanges and retardation. But the reported “all-orders” label must be qualified: it is quenched, spinless, omits the self-interaction/mass-renormalization terms discussed in `docs/02:142-152`, and is not solving the same spinor Hamiltonian as the Dirac and Salpeter calculations (`src/bse_worldline.c:568-741`).

The quoted 0.03–0.05 GeV errors are only naïve sample standard errors. Samples every four sweeps are treated as independent; there is no autocorrelation analysis, acceptance-rate record, independent-seed test, \(N_\tau\) extrapolation, Euclidean-time extrapolation, image-sum test, or comparison to a known scalar bound-state benchmark (`src/bse_worldline.c:670-725`). The instantaneous estimate is taken at the first Gauss point \(\lambda\simeq0.0167\), not exactly \(\lambda=0\) (`src/bse_worldline.c:645-654,726`). The resulting sub-GeV-to-4 GeV retardation shifts cannot support percent-level conclusions.

The worldline numbers are still physically suggestive: after fixing physical masses and using the exponential core, scalar crossed/retarded corrections look small compared with the instantaneous binding. That is a reason to perform a converged spinful calculation, not a reason to declare the static potential exact.

---

## 4. Audit of `diatomic_molecule.py` and its JSON

### 4.1 The electronic benchmarks do not validate the claimed precision

The supplied ordinary-hydrogen output is:

- \(H_2^+\): 2.675 eV at \(2a_0\), versus 2.7925 eV exact—a 4.2% error;
- \(H_2\): 3.3381 eV at \(1.5a_0\), versus approximately 4.748 eV near \(1.40a_0\) for the exact molecule;
- a \(-0.01598\) eV residual at \(6a_0\)

(`results/diatomic_molecule_results.json:2-10`). The source docstring advertises an \(H_2\) FCI benchmark around 4.2–4.4 eV (`src/diatomic_molecule.py:21-22`), which the JSON does not meet. A small basis can legitimately be above the exact energy, but then it is a limited-basis test, not validation of “exact-atomic” molecular predictions. The word FCI means exact only within the chosen four atomic shells per center and the quadrature, not in the two-fermion Hilbert space.

The two-center calculation also omits current–current interactions and uses clamped nuclei (`HORSESHIT.md:46-47`). It does not project a complete positive-energy no-pair basis, include the negative-energy continuum, or solve nuclear motion. Its approximate ring Green functions and active-density cutoff (`src/diatomic_molecule.py:343-369,415-444`) have no convergence study.

### 4.2 Important phenomena in the JSON that the README misses

**Non-overlap attraction is present in every molecular parameter set.** At the closest non-overlap point, neutral singlet energies are:

- ball \(R=30\): \(-0.5046\) GeV;
- ball \(R=60\): \(-0.1829\) GeV;
- shell \(R=18\): \(-95.2562\) GeV;
- shell \(R=36\): \(-51.1493\) GeV

(`results/diatomic_molecule_results.json:20-47,226-253,446-473,637-665`). The \(MH_2^+\) curves also remain negative outside cores, with best sampled values \(-40.57,-18.49,-707.46,-534.79\) GeV respectively. Supercritical shell/ball entries cannot be interpreted as stable binding without pair discharge, but the subcritical \(R=60\) ball and \(R=36\) shell cases still show attraction.

The near-degeneracy of singlet and triplet does refute large **spin-exchange covalency**: the largest exterior splittings are only 0.063, 0.020, 5.164, and 0.438 MeV respectively. It does not refute molecular binding by two-center polarization, ionic configurations, or dispersion. The contrast is especially clear for shell \(R=18\): at contact, the 1s Heitler–London energy is \(-0.0410\) GeV while the larger-basis FCI energy is \(-95.2562\) GeV (`results/diatomic_molecule_results.json:447-458,532-544`). That is not a covalent bond, but it is a large effective-model attraction.

**The dispersion table reverses the README's gas conclusion for shells.** The ratios of the stated 2p dispersion attraction to the stated localization cost are

\[
\frac{293.45}{27.42}=10.70\quad(R=18\ \mathrm{shell}),\qquad
\frac{253.97}{6.854}=37.05\quad(R=36\ \mathrm{shell}),
\]

compared with 0.061 and 0.087 for the two ball cases (`results/diatomic_molecule_results.json:1140-1176`). The README mentions only the weak ball slice and relegates shells to “at most” a condensate (`README.md:24`). The actual output says that shell models merit a serious bound-condensate calculation.

**Subcritical isolated atoms can become supercritical as two centers approach.** `dived_MH2_plus_bare` is true outside non-overlapping cores for ball \(R=30\) and throughout the sampled shell \(R=18\) exterior (`results/diatomic_molecule_results.json:120-215,532-628`). Pair discharge and charged-vacuum formation may therefore occur before coalescence. This undermines a simple choice between “ordinary molecule” and “united \(Z_m=2\) core.”

**The many-body and molecular outputs show that core burial is not the whole story.** Shell atoms have percent-level exterior probability even before molecular polarization, and the two-center attraction is largest exactly in those cases. Orbital burial is a strong argument against conventional valence chemistry, not against all intermolecular forces.

### 4.3 Why these attractions are not yet established physical bonds

The shell valence-only and RKB one-electron energies differ by hundreds of GeV. At shell \(R=36\) contact, for example, \(U_{MH_2^+}^{\rm RKB}=-534.79\) GeV while the valence estimate is \(-154.96\) GeV (`results/diatomic_molecule_results.json:638-650`). This is a large basis/completeness discrepancy. The FCI has no continuum, retardation, Breit terms, or charged vacuum. Its energies can indicate polarization physics but cannot decide metastability.

The claimed united-core collapse is also not demonstrated end-to-end. Although the module docstring mentions optional united-atom spinors, `evaluate_diatomic_curve` constructs only states centered at A and B (`src/diatomic_molecule.py:503-600`). The curves stop at \(d=0.4R_N\), do not approach \(d=0\), and do not diagonalize a converged united \(Z_m=2\) problem. The sampled minima at \(d=0.4\) or \(0.8R_N\) motivate a fusion calculation; they do not prove monotonic coalescence as `README.md:25` states.

Finally, comparing a well depth with a box localization energy is not a theorem. The code chooses an arbitrary width \(w=0.5R_N\) and computes \(\pi^2/(2\mu_{NN}w^2)\) (`src/diatomic_molecule.py:636-647`). The actual test is the relative nuclear equation

\[
\left[-\frac1{2\mu_{NN}}\nabla_d^2+U(d)\right]\chi(d)=E\chi(d),
\]

including nonadiabatic coupling and all decay channels. A shallow attractive tail can be unbound, while a deep well without a repulsive inner barrier can describe fusion rather than a molecule. Neither follows from the depth/ZPE ratio alone.

The nonrelativistic \(E1\), instantaneous \(C_6/d^6\) estimate is additionally marginal at \(d=2R_N\), where multipole and retardation corrections are largest. The “closure upper” uses an upper polarizability together with the *minimum* excitation gap in \(C_6\simeq0.75\Delta E_{\min}\alpha_d^2\); this is not a rigorous upper bound on the full London sum (`src/diatomic_molecule.py:623-634`).

### 4.4 Exterior-probability outputs are mutually irreproducible

For identical one-body parameters, the two JSON files disagree drastically:

- ball \(R=30\): \(5.6992\times10^{-13}\) in `dirac_salpeter_results.json:220` versus \(4.4041\times10^{-9}\) in `diatomic_molecule_results.json:1144`;
- ball \(R=60\): \(5.6192\times10^{-19}\) in `dirac_salpeter_results.json:330` versus \(5.887\times10^{-4}\) in `diatomic_molecule_results.json:1153`.

The ratios are \(7.73\times10^3\) and \(1.05\times10^{15}\). I reran `reconstruct_moments` from the current source at the JSON eigenvalues and reproduced the `dirac_salpeter` values, not the molecular dispersion values. Thus the supplied molecular JSON was not generated by the current numerical path or contains stale output. Any dispersion or chemistry conclusion using these probabilities must be regenerated from one consistent revision.

### 4.5 The Higgs conclusion is numerically and parametrically overstated

At the JSON ball critical radius, non-overlap contact is \(d=2R=49.63118/m_1\), giving

\[
m_Hd=125.25\times\frac{49.63118}{1500}=4.141,
\qquad e^{-m_Hd}=1.586\times10^{-2}.
\]

The shell value is \(5.83\times10^{-2}\). `HORSESHIT.md:18` quotes \(4.5\times10^{-5}\) for the ball, which is wrong by nearly three orders of magnitude. For orientation, the exterior Yukawa magnitude at ball contact is

\[
\alpha_S\frac{e^{-m_Hd}}d
=0.958\ \mathrm{GeV}\quad(\alpha_S=2),\qquad
9.44\ \mathrm{GeV}\quad(\alpha_S=19.7),
\]

and 62.8 GeV for \(\alpha_S=131\). These numbers do not prove Higgs binding; mass-proportional Yukawas are nonperturbative and the core solution must be self-consistent. They do show that “exponentially dead” is not a universal quantitative dismissal.

The molecular “massprop” run does not test that scenario. It keeps `alpha_s = 2` and changes only the nucleus–nucleus multiplier (`src/diatomic_molecule.py:527,689-693`). The magtron–nucleus mass-proportional value would instead be approximately

\[
\alpha_S=\frac{(m_1/v)(m_2/v)}{4\pi}=19.7,
\]

with a different nucleus–nucleus coupling again. The outputs for the equal and “massprop” runs are consequently almost identical (`results/diatomic_molecule_results.json:838-1137`). At \(d=4R_N\), both also become more attractive than at \(3R_N\), suggesting a longer-range polarization feature or basis artifact that needs an asymptotic check, not simply a contact-Higgs interpretation.

---

## 5. Assessment of the README and `HORSESHIT.md` claims

### Established within the stated effective model

- Nonrelativistic Campbell scaling is invalid.
- A point Coulomb Dirac problem requires short-distance completion.
- The finite-source Prüfer solver reproduces the Godunov benchmark.
- Campbell's stipulated radius is deeply supercritical for the computed point-Dirac model.
- Subcritical one-body ball-core ground states are strongly core-localized.
- Static exterior magnetic charge is not reduced to MeV strength by the claimed vacuum-polarization mechanism.
- Spin-exchange splitting in the computed exterior molecular curves is tiny.

### Plausible but conditional and currently oversold

- **“No directional covalent chemistry.”** Supported for the sampled static cores as a statement about 1s spin exchange, not as a theorem for UV solitons or all bonding.
- **“Unbound monatomic gas.”** Not established even within the JSON: shell dispersion exceeds the chosen ZPE estimate, all exterior curves attract, and no nuclear relative-motion equation is solved.
- **“Coalescence into a united \(Z_m=2\) core.”** Suggested by rigid-core energies but not demonstrated by a converged united-atom or nonlinear soliton calculation; supercritical discharge can intervene.
- **“Exact strong-coupling two-body equations.”** `docs/02` presents useful equations, but the implemented DSE/BSE is free-propagator rainbow ladder, the Salpeter kernel has a normalization bug, and the worldline calculation is spinless/quenched with unquantified systematics.
- **“Multi-magtron neutralization cascade.”** The code computes selected fixed-\(N\) self-consistent configurations, not actual charged-vacuum dynamics or incremental emission thresholds.

### Statements needing direct correction

1. Replace the ball critical radius \(25.5\lambda_C\) in `README.md:22` with the supplied JSON value \(24.81559\lambda_C\), or regenerate all outputs from a single revision.
2. Replace the exterior trial binding \(-3.38\) GeV with \(-4.57\) GeV for the stated trial function.
3. Replace the ball Higgs suppression \(4.5\times10^{-5}\) in `HORSESHIT.md:18` with \(1.59\times10^{-2}\) at the JSON critical radius.
4. Correct the Salpeter \(1/(2\pi)\) symmetric quadrature weight to \(1/(\sqrt2\pi)\).
5. Regenerate the molecular dispersion probabilities; the current files are inconsistent by up to 15 orders of magnitude.
6. Do not report the DSE clamp values at \(R=1.14\) as physical results.
7. Describe the ordinary \(H_2^+/H_2\) tests as limited-basis checks that miss the exact values, not as precision validation.
8. Correct bibliographic drift: the supplied Barrie paper is `arXiv:1607.03987`, not `1603.02891`, and the supplied Godunov supercritical paper is `arXiv:1707.07497`, not `1701.05047`.

`HORSESHIT.md` is unusually candid about the deepest conceptual limitations, especially rigid cores, Ward-identity mismatch, non-annihilation, and Born–Oppenheimer recoil. The problem is that the README headline asserts conclusions with more confidence than those caveats and the numerical evidence permit.

---

## 6. Constructive research program

The goal should be a **derived stability map**, not another binary verdict on one \((R,\text{profile})\) slice. For every candidate UV model, the output should be masses, charges, core profiles, stable topological sectors, pair potentials, collective spectra, decay widths, and then molecular/solid phases.

### Stage A: write down and disqualify UV models first

Use a renormalizable gauge–Higgs–fermion Lagrangian, for example independent non-Abelian factors whose breaking supplies distinct topological charges, with an explicitly derived electromagnetic generator. Determine:

1. the vacuum manifold and \(\pi_2(G/H)\), including whether any strings join sectors after later breaking;
2. the electric charge lattice and Dirac condition for every SM fermion, including \(e/3\) quarks and color-magnetic holonomy;
3. why an \(M^-N^+\) pair cannot annihilate despite zero net EM flux;
4. fermion representations, Jackiw–Rebbi zero modes, and composite spin/statistics;
5. perturbative and global stability, fission, sphaleron, instanton, and radiative decay channels.

A minimal unit Dirac monopole in a purely electromagnetic SM background is incompatible with unconfined fractional-charge quarks. A realistic model must either use three Dirac units (\(\alpha_g=9/(4\alpha_e)\simeq308.3\)) or include compensating color-magnetic structure and its non-Abelian dynamics. These are different research models and should not be mixed into one coupling scan.

**Deliverable:** a small set of explicit UV Lagrangians with derived charge sectors and non-annihilation selection rules, or a proof that the desired sector cannot occur in that model.

### Stage B: compute one- and two-soliton structure, not wooden cores

For each viable model, minimize the static Yang–Mills–Higgs energy with fixed topological charges. Begin with radial/axial one-monopole solutions, then use full 3D relaxation for pairs:

\[
E[\Phi]=\int d^3x\left[\frac14F^a_{ij}F^{a\,ij}
+\frac12(D_i\phi)^2+V(\phi)+E_{\rm fermion}\right].
\]

At constrained center separation \(d\), obtain \(E(d)\), asymptotic magnetic/scalar charges, core deformation, Hessian negative modes, and fusion/annihilation barriers. A practical starting grid is \(128^3\), with \(256^3\) and box-size extrapolations for accepted candidates; tens of separations and several initial ansätze are needed to avoid metastable-branch mistakes.

Also compute the collective kinetic metric:

\[
T=\frac12 g_{ab}(q)\dot q^a\dot q^b,\qquad
g_{ab}=\int d^3x\left\langle
\frac{\delta\Phi}{\delta q^a},\frac{\delta\Phi}{\delta q^b}\right\rangle .
\]

The relative coordinate, rotations, and relative \(U(1)\) phases (dyonic charge) are mandatory. The resulting Hamiltonian is schematically

\[
H_{\rm coll}=-\frac1{2\sqrt g}\partial_a
\left(\sqrt g\,g^{ab}\partial_b\right)+E(q)+H_{\rm zero\ modes}.
\]

Benchmark the BPS limit against Taub–NUT dynamics and the Lee–Lee nonaligned-vacuum potential before treating non-BPS models. Measure whether motion is slow enough to justify the moduli approximation; otherwise use real-time lattice field evolution with radiation.

**Deliverable:** \(E(d)\) and \(g_{ab}(d)\), plus the criterion distinguishing a finite-\(d\) metastable well from barrier-free fusion.

### Stage C: solve fermions and the charged vacuum in the actual background

Solve the three-dimensional Dirac operator in the computed non-Abelian gauge–Higgs background, not in an Abelian ball potential. Include isospin/color and fermion zero modes. Track spectral flow as \(d\) changes, then compute vacuum polarization and charge screening using scattering phase shifts/Krein spectral methods or a regulated effective action.

For each \((N,Z_m,d)\), stability must be checked against

\[
M_{N+1}+m_{\bar M}-M_N<0,
\]

against fission into other soliton sectors, and against annihilation. Occupied dived levels belong to the charged vacuum; they are not ordinary empty valence orbitals. This replaces the current manual \(N=0,\ldots,6\) cascade with an actual stability calculation.

If the intended constituents are instead elementary dual-QED fermions, pursue noncompact lattice gauge theory with dynamical loops and an asymptotically free UV embedding. Use static potentials and two-point correlators in a variational operator basis, taking \(a\to0\), volume, and fermion-mass limits. Do not infer a continuum string tension from a compact strong-coupling lattice phase.

### Stage D: make the two-body continuum calculations controlled

The current solvers can remain useful cross-checks after repair:

1. **Dirac/DKB:** verify against analytic shell solutions and Godunov, then use a dual-kinetic-balance B-spline/FEM basis with explicit grid and box extrapolation. Compute complex Gamow poles and widths, not only critical radii.
2. **No-pair Hamiltonian:** fix the Salpeter normalization, include a complete positive-energy basis, and benchmark weak hydrogen and the \(m_2\to\infty\) Dirac limit. Add Gaunt/Breit consistently rather than comparing unlike Hamiltonians.
3. **DSE/BSE:** feed dressed propagators into the BSE, use Ward-consistent dressed vertices, include crossed-box/eikonal physics, and test the static limit. Report complex eigenvalue residuals, canonical normalization, gauge dependence, and contour/pole failures.
4. **Worldline:** add spin factors and consistent self-energy subtraction, then dynamical sea loops where feasible. Publish \(N_\tau,T\), image-sum, acceptance, autocorrelation, and independent-seed convergence. Compare first to the same scalar instantaneous Hamiltonian, then to the spinor no-pair/static limit.

A result should be quoted as a function of UV model and separation, with approximation discrepancies shown openly—not replaced by a single preferred binding energy.

### Stage E: derive magnuclei and a “periodic table” from stability

For \(N\) monopoles, compute static multi-soliton configurations and their collective metrics. Determine whether the lowest configuration is spherical, axial, a ring, or separated constituents. The periodic table should be a table of **long-lived sectors**, indexed by derived \((N,Z_m,q,\text{spin})\), with:

- total mass and incremental binding;
- fission and pair-emission thresholds;
- charged-vacuum occupation;
- excitation gaps, multipole moments, radii, and radiative lifetimes.

A Dirac–Hartree–Fock calculation with exact nonlocal exchange can be a provisional many-fermion approximation once the background is known. The present local Slater potential and approximate total-energy correction are not sufficient.

### Stage F: molecules and collisions without assuming Born–Oppenheimer validity

First calculate the adiabatic channel energies \(E_n(d)\) from Stages B–D. Then solve the coupled nuclear/channel equations, since \(m_1/m_2=0.15\) and small radial gaps make nonadiabatic transitions likely. Include rotational and dyonic collective coordinates and retardation through the underlying field dynamics.

The observables should distinguish:

- spin-exchange covalency (\(E_S-E_T\) and angular dependence);
- two-center polarization/ionic wells;
- dispersion-dominated outer minima;
- supercritical screening resonances;
- fusion, annihilation, and radiative capture.

Compute scattering phase shifts and capture/fusion cross sections, not just clamped-energy curves. A finite-depth minimum with no inner barrier is a fusion resonance, not a conventional bond.

For a minimal-basis molecular code, require first a converged electronic \(H_2^+\) result and an \(H_2\) result close to the exact nonrelativistic curve, then demonstrate magnetic-basis convergence. The current 2.675 eV and 3.338 eV benchmarks are not adequate precision gates.

### Stage G: solids only after a stable few-body EFT exists

If stable atoms and pair/triplet interactions emerge, construct a collective \(N\)-body Hamiltonian and use variational/diffusion Monte Carlo or real-time molecular dynamics to compare candidate lattices. Calculate cohesive energy, phonons, defect energies, melting, and finite-temperature phase diagrams. Test angular forces explicitly.

Directional covalency is not a prerequisite for condensed matter: ionic, metallic, and van der Waals solids exist. The shell JSON's large dispersion estimates make isotropic condensation a priority rather than an afterthought. Conversely, no density or strength estimate is credible until the stable lattice and equation of state are known.

---

## 7. Recommended near-term sequence

1. Freeze one explicit UV model and derive its topological/non-annihilation sector and charge lattice.
2. Compute a stable one-monopole solution and validate its mass, radius, spin, and asymptotic charge.
3. Compute two-soliton \(E(d)\) and its collective metric; decide finite-\(d\) binding versus fusion before discussing chemistry.
4. Solve fermion spectral flow and charged-vacuum stability in that background.
5. Repair and benchmark the static Dirac/no-pair/worldline codes as independent approximations to the same limits.
6. Only then construct magnuclear stability tables, coupled-channel molecules, and solid candidates.

This sequence directly addresses the current largest uncertainty. Continuing to refine form-factor spectra before Stage A–C would produce more precise numbers for an unestablished physical system.

---

## Verification note

I performed targeted independent numerical checks of the exterior variational integral, 2014 Bohr scales, Higgs contact factors, JSON method ratios, and nine finite-core Dirac ground states. The Dirac reruns reproduced the corresponding `dirac_salpeter_results.json` values and exposed the inconsistency with `diatomic_molecule_results.json`. Python syntax checks passed for the two Python solvers. I did not rerun the expensive full JSON pipelines; the supplied C build command could not be used with the available default compiler because it lacks OpenMP support. No files in `paperbin` were modified.
