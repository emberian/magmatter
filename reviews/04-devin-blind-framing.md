> **Provenance**: Independent, unconditioned blind framing & code/data review by **Devin** (`devin` CLI), given only the pre-review Wave 1 repository snapshot (`ea8ce78` + Wave 1 solvers/JSONs) and primary papers, with no access to the colleague steer or `docs/03`.
> *Conductor verification note*: Devin's catches on the charged-vacuum neutralization cascade (`N_disch = 6` at `Z_m = 6, m_1 R = 60`), profile-sensitive shell dimer/solid binding (`-51` to `-95 GeV` in the Wave 1 4-shell basis), rainbow-ladder vs. worldline spread (`5-8x`), small retardation + crossed-ladder shift (`< 0.3%` in the spinless worldline sector), classical unequal-species Larmor dipole radiation (`tau ~ (3/4) mu^2 r^3 / alpha_g^2`), stale `25.5` vs `24.82` in the Wave 1 `README.md`, and Gervalle-Volkov toroidal multimonopole equilibria are all verified and addressed across `docs/03`-`06`.

# Independent Physics Review: `magmatter` blind_snapshot

**Reviewer:** independent theoretical-physics review, working only
from `blind_snapshot/` and the primary papers in `paperbin/`.
No access to the parent repository, no evaluation harness.

## 0. Executive summary

This is an unusually honest and technically serious snapshot. The
Campbell audit (`docs/01`) is correct on its central physics: the
2008 non-relativistic Bohr scaling at $\alpha_g = 34.259$ produces
$v/c \simeq 34.26$, a "Bohr radius" inside the magtron's reduced
Compton wavelength, and an implied binding ($\sim 280\text{–}765\
\mathrm{TeV}$) exceeding total rest mass by $\sim30\times$ — that
model is simply incoherent, exactly as Hill (1983, Eq. 2, $R =
\tfrac{1}{2}M g_m^4 = 293\,M$) noted for monopolium. The 2014
"vacuum magnetic polarization caps magnetic binding at MeV" claim
is refuted correctly on two independent grounds: (i) Standard-
Model electric loops *antishield* magnetic charge ($\alpha_g \to
1/(4\alpha_e)$ moves downward, only $\sim10\%$, Goebel & Thomaz
1984 — verified against the primary text: "running pole strength
… is weaker at smaller spatial scales", and Eq. (2) $Q_0 G_0 =
QG$), and (ii) the exterior Rayleigh–Ritz trial state in `docs/01`
§4.2 ($\langle H\rangle \lesssim -3.38\,Z_m$ GeV supported
entirely on $r\in[1,2]$ fm) is an airtight variational proof that
no short-distance modification preserving the Dirac flux can cap
binding at MeV.
The three solvers are real, benchmarked, and internally consistent
with their JSON output. The Prüfer-phase Dirac solver reproduces
Godunov–Machet–Vysotsky Table I to $10^{-4}$ and $Z_\mathrm{crit}
= 177.46 \in [177,178]$; the molecular solver reproduces
$\mathrm{H}_2^+$ ($D_e = 2.675$ vs $2.7925$ eV, 4% low — expected
for a 4-shell atomic basis) and $\mathrm{H}_2$ FCI ($3.34$ vs
$4.75$ eV, basis-truncated); the C code correctly implements a
rainbow-ladder 4D BSE and a thermodynamic-integration worldline
estimator.

**The headline verdict is directionally right but materially
overstated in three ways:**

1. The binding energies themselves are method-dependent at the
   $\times 5$–$8$ level (rainbow-ladder BSE gives $E_{\rm bind}
   \simeq 230\text{–}470$ GeV where the all-orders worldline
   estimator gives $1300\text{–}2240$ GeV at the same $R$). README
   quotes single numbers in GeV.
2. "Unbound monatomic gas" is a *profile-dependent* result. For
   hollow-shell cores the same JSON shows an interatomic well of
   $-51$ to $-95$ GeV at non-overlapping contact against
   localization ZPE of $7$–$27$ GeV — a **bound** (isotropic,
   non-directional) condensed phase. README buries this in a
   parenthetical.
3. The picture is entirely static. The controlling question —
   "does a magatom exist" — is really "what is its lifetime," and
   the snapshot never computes either decay channel that Hill's
   classical analysis says dominates: magnetic dipole radiation
   ($\tau \propto r^3$) and, more fundamentally, the spontaneous
   pair discharge the code itself demonstrates (24,002 dived sea
   states at the Campbell radius). The "magatom" is not a
   stationary state at all; it is a transient in a soliton
   collision.

Sections below: §1 foundational framing, §2 the code/JSON/README
audit, §3 the constructive program.

---
## 1. Foundational framing: is the point-Dirac-fermion +
static-form-factor picture justified?

### 1.1 What it gets right
- **Fall-to-the-center forces core structure, and $R_{\rm crit}
  \sim \alpha_g/(2m_1)$ is real.** For point Coulomb coupling $A =
  Z_m\alpha_g = 34.259\,Z_m$, $\gamma_\kappa = \sqrt{\kappa^2-A^2}$
  is imaginary for every $|\kappa| \le 34$ (docs/02 §1). Any
  regularization respecting the exterior Dirac flux yields a
  critical radius of order the classical self-energy radius
  $\alpha_g/(2m_1) = 17.13\,\lambda_{C,1}$; the computed values
  (shell $17.02$, ball $24.8$, exp $14.8\ \lambda_{C,1}$;
  `dirac_salpeter_results.json` lines 39–87) sit at the expected
  order. This is model-independent enough to trust as a headline.
- **Supercritical diving is the correct destabilization channel
  for point probes.** The Prüfer construction (docs/02 Eq. III,
  `src/dirac_salpeter.py` lines 97–185) is the right tool:
  bounded, monotone in $\varepsilon$ ($\partial_\varepsilon
  \theta' = -1$), exact node counting. Verified against Godunov
  et al. 2017 in the JSON benchmark block.
- **The sign of every running-coupling effect is right.** Electric
  loops antishield ($\alpha_g$ decreases toward the UV: $34.26 \to
  $\sim 31$ at 1.5 TeV, `alpha_g_running_r`, `dirac_salpeter.py:
  43–61`); virtual monopole loops screen normally ($\alpha_g$
  *increases* toward the UV relative to the IR-fixed Dirac value);
  and the Kogut–Dagotto–Kocić (1988) strong-coupling lattice phase
  — where the photon disappears entirely from the renormalized
  theory and the heavy-quark potential is screened over $\sim2$
  lattice spacings — is quoted correctly as the unquenched
  elephant in the room (`docs/01` §4.2 item 2; verified against
  the Kogut text, which indeed reports a screened potential with
  screening length $\approx 2a$ and "no photon in the
  renormalized Lagrangian").
- **The orbital-burial observation is genuinely important** and
  new relative to the monopolium literature: the NR Bohr radius
  $a_{\rm mag} \ll \lambda_{C,1} < R_{\rm crit} < R_N$ inverts the
  $a_0 \gg R_p$ hierarchy by $\sim 10^5$, so a "valence" magtron
  never leaves the magnucleus (`prob_outside_core` $\sim
  10^{-19}$–$10^{-12}$ for ball cores, `dirac_salpeter_results.
  json:165, 220, 275, 330`).
### 1.2 Where it breaks down or contradicts itself

**(a) The interesting physics lives exactly where the model is a
cartoon.** For the subcritical ground states used to draw
conclusions, $99.9999\%+$ of the $1s_{1/2}$ probability sits
inside $r < R_N$ — inside the form-factor region that
`HORSESHIT.md` H1 correctly calls "a convenient cartoon." But it
is worse than a cartoon-versus-soliton issue: a Dirac spinor bound
inside a non-Abelian soliton core is, in the correct language, a
**Jackiw–Rebbi/Rubakov zero mode**, and the question "does the
fermion bind" is answered by an index theorem and the soliton's
fermion spectrum, not by a finite-nucleus Dirac equation with a
wooden interior. The conclusions are probably *robust in sign*
(deep binding, burial, diving at small $R$) precisely because the
exterior flux is fixed, but every interior number — $R_{\rm crit}$,
orbital radii, contact energies — is profile-parameter data, not
physics.

**(b) The constituent is not a fixed point fermion.** The
project's own DSE gap table (`bse_worldline_results.json`,
`dse_gap`) shows the unrenormalized dynamical mass dressing
reaching $M_{\rm dyn} = 3345$ GeV at $R = 1.14\,\lambda_{C,1}$ and
$\sim 1520$–$1600$ GeV at $R = 20$–$45$: at the Campbell radius
the "$m_1 = 1.5$ TeV rest mass" is dressed by more than a factor
of two, and the wavefunction renormalization collapses ($A_{\rm
UV} = 0.1$). A point-fermion EFT is only self-consistent if the
dressing is small; it is not, at precisely the radii the Orion's
Arm text stipulates. This is an internal contradiction the README
does not flag: its headline numbers assume the bare $m_1$ while
its own code proves the pole mass is parameter-dependent.

**(c) No timescale is ever computed — and the two channels that
decide existence are both fast.**

1. *Classical magnetic dipole radiation.* Hill (1983, Eqs. 9–13)
   treats opposite-charge monopole pairs as classical systems
   decaying by Larmor radiation, $\dot E = -\tfrac{2}{3}\alpha_g\,
   a^2$ with $v^2 = \alpha_g/(\mu r)$ for a circular orbit.
   Coalescence time $\tau \sim \tfrac{3}{4}\,\mu^2 r^3/\alpha_g^2$.
   With $\mu \approx m_1 = 1.5$ TeV and $r \sim 4\times10^{-18}$ m
   ($\sim 0.02\ \mathrm{GeV}^{-1}$): $\tau \sim 0.75 \times
   (1500)^2(0.02)^3/1174 \simeq 0.01\ \mathrm{GeV}^{-1} \sim
   10^{-26}$ s. For unequal species ($g_1 = -g_D$, $g_2 = +Z_m
   g_D$, $m_1 \ne m_2$) the orbit carries a nonzero oscillating
   magnetic dipole moment — unlike same-mass monopolonium there is
   no charge-conjugation cancellation to soften this — so any
   high-$L$ configuration radiates to coalescence on
   $10^{-26}$–$10^{-24}$ s scales. $s$-wave states evade this
   channel and die by (2):
2. *Supercritical pair discharge.* At the Campbell radius the code
   finds **24,002** dived fermion states across $|\kappa| \le 29$
   channels (`dirac_salpeter_results.json:91–151`). That is not a
   perturbation of the vacuum; it is a different vacuum. The
   physical object that exists at small $R$ is the *self-screened*
   system — which is exactly what the project's own neutralization
   cascade computes (`supercritical_neutralization_cascade`, JSON
   lines 816–1041): a bare $Z_m=6$ ball at $R = 60\,\lambda_{C,1}$
   has 1280 dived sea states, stays supercritical through $N=5$,
   and only becomes subcritical when six produced magtrons are
   bound into it ($\varepsilon_{1s} = -0.73$ after screening). The
   "magatom" that can persist is therefore a **charged-vacuum-
   dressed soliton**, not a hydrogenic atom — the strong-coupling
   analog of the charged vacuum of supercritical QED ($Z >
   Z_{\rm crit}$ nuclei). This is arguably the most important
   physical result in the JSON and README never states it as such.

**(d) The quenched approximation is load-bearing and probably
wrong at order one.** All three solvers are quenched: no virtual
magtron pairs, $\Pi_m = 0$. But $\alpha_g = 34$ means the magnetic
fine structure is $10^4\times$ larger than the electric one, and
once states dive the vacuum discharges — the unquenched magnetic
vacuum polarization is then *the* dominant effect. Kogut et al.'s
result that the photon vanishes from the spectrum in the strong-
coupling phase warns that in the analogous magnetic lattice theory
the long-range $1/r^2$ field the whole construction presumes may
not exist at all in the unquenched Abelian theory; only embedding
$U(1)$ into a non-Abelian group at the core scale (i.e., solitons,
not Dirac particles) keeps the asymptotic flux honest. `docs/02`
states this; the solvers do not reflect it.
**(e) The $e/3$ quark holonomy point in `docs/01` §2 and H5 is
correct and larger-than-admitted.** A pure-electromagnetic $n=1$
Dirac monopole gives quarks a Dirac-string phase $e^{2\pi i/3}$.
In the real world the consistent choices are $n = 3$ pure-EM
monopoles ($\alpha_g = 9/4\alpha_e = 308.3$, making everything
nine times more violent) or color-magnetic monopoles with
$SU(3)_c$ holonomy (Hill's $SU(5)$ monopole — which is also why
Hill finds chromomagnetic fields turning on inside $\sim1$ fm).
Every number in the snapshot assumes the internally inconsistent
slice.

### 1.3 What the right formalism is

The literature already contains the correct skeleton, and two of
the listed papers supply it:

- **Two distinct monopoles = Taub-NUT moduli-space quantum
  mechanics.** In a UV model with two magnetic species (maximally
  broken $SU(N)$ has $N-1$ fundamental monopoles of different mass
  and magnetic charge — Lee–Weinberg–Yi 1996 is precisely the
  $SU(3)$ case), the low-energy two-body dynamics is not a Dirac
  equation: it is Manton's moduli-space truncation, geodesic
  motion on the Taub-NUT manifold for a pair of distinct monopoles
  (Weinberg–Yi 2006, §5.3.2), and C. Lee & K. Lee (2001) show that
  with more than one independent Higgs VEV the effective
  Lagrangian is $L = L_{\rm kin}^{\rm TaubNUT} - U(r)$ with an
  *attractive* potential admitting a conserved Runge–Lenz vector —
  i.e., a genuine relativistic two-monopole "atom" problem with a
  positive answer available. This is the formalism in which
  "maghydrogen" should be solved.
- **The light species inside a heavy core = fermion zero mode on a
  soliton.** Jackiw–Rebbi counting and Rubakov–Callan scattering,
  plus grand-spin $\vec K = \vec L+\vec S+\vec T$ classification
  (already correctly deployed in `docs/01` §4.4).
- **Multi-monopole "magnuclei" = multimonopole soliton
  solutions.** A point $Z_m g_D$ source is fictitious in every UV
  model on the list. Gervalle–Volkov (2022) show Abelian $|n|\ge2$
  monopoles are unstable in the $j = |n|/2 - 1$ channel, while the
  Cho–Maison $|n|=2$ solution is perturbatively stable and genuine
  multimonopole solutions exist in which "the mutual attraction of
  the monopoles is compensated by the magnetic field" — *toroidal*
  bound configurations of like-charged monopoles stabilized by
  $W^\pm$ currents. Real magnuclei, if they exist, are toroidal
  multi-centered solitons, not spherical $Z_m$ charges. (The
  snapshot cites this for the instability but does not absorb the
  toroidal-bound-state consequence.)
- **Non-annihilation needs an explicit $G \to H$.** With
  $\pi_2(G/H) \cong \mathbb Z \times \mathbb Z$ (two distinct
  magnetic sectors mixing into $U(1)_{\rm EM}$, or nonmaximal
  breaking of $SU(N)$ — where monopoles carry distinct simple-root
  magnetic charges and the $M^-N^+$ pair genuinely cannot
  annihilate into the unbroken $U(1)^2$ sector). This is the only
  honest version of Campbell's "distinct topological sectors"
  axiom, and it is already realized by the Lee–Weinberg–Yi
  monopole spectrum.
- **Unquenched closure = charged-vacuum self-consistency or
  lattice dual QED.** The DHF cascade is already half of the
  first; the second is `docs/02` Method 3 (noncompact dual
  $U(1)_B$ or Villain monopole-current gas), correctly formulated
  but unimplemented.

---
## 2. Audit of code, JSON data, and README claims

### 2.1 What the JSON contains that README misses, buries, or
misreads
1. **The magnucleus self-screens: the "magnetic periodic table" is
   a sequence of charged-vacuum dressings, not hydrogenic atoms.**
   `supercritical_neutralization_cascade` (JSON lines 816–1041):
   a bare $Z_m = 6$ ball at $R = 60\,\lambda_{C,1}$ has 1280 dived
   sea states; adding magtrons one at a time it remains
   supercritical through $N = 5$ and only converges subcritical at
   $N = 6$ with $\varepsilon_{1s} = -0.73$. In other words, the
   spectrum of "magatoms" is determined by the incremental
   discharge condition $M_N > M_{N+1} + m_1$ — the vacuum
   manufactures the neutralizing shell itself. This is the single
   most physically interesting thing in `dirac_salpeter_results.
   json` and README never mentions it. It also reframes the
   periodic-table question correctly: for each $Z_m$, nature
   supplies the dressed object $N^{+Z_m} + N_{\rm disch}$ magtrons
   $+\ \bar M^+$ radiation.
2. **Shell-profile magatoms bind interatomically at $-50$ to $-95$
   GeV even with non-overlapping cores.** `diatomic_molecule_
   results.json`: `shell_R18` neutral FCI singlet at contact
   $d = 36\,\lambda_{C,1}$: $U = -95.26$ GeV (vs localization ZPE
   27.4 GeV); `shell_R36` at $d = 72\,\lambda_{C,1}$: $U = -51.15$
   GeV (vs ZPE 6.85 GeV); the separate dispersion analysis gives
   $-254$ to $-303$ GeV closure bounds for shells (lines
   1160–1175). That is a bound molecular dimer and a condensed
   phase — not "at most an isotropic van der Waals condensate"
   (README line 24). The reason is simple: shell-core $1s$
   orbitals have $\sim 1\%$ exterior probability vs $\sim
   10^{-19}$–$10^{-12}$ for balls, so two shell magatoms retain
   residual exterior overlap. **The materials verdict flips on
   core shape, which is decided by the UV model — the snapshot's
   strongest possible lesson about model-dependence is sitting in
   its own output.**
3. **The bare molecular ion $\mathrm{MH}_2^+$ is supercritical-
   dived in Regime B for both profiles at every sampled non-
   overlapping separation** (`dived_MH2_plus_bare: true`
   throughout `ball_R30` and `shell_R18` curves). The one-magtron
   two-center orbital is below $-m_1$ at contact — so
   $\mathrm{MH}_2^+$ as a stationary ion does not exist in the
   subcritical-candidate regime; it exists only deep inside
   coalescence or for inflated cores (ball $R = 60$ first goes
   non-dived at $d = 240\,\lambda_{C,1}$). The "covalent bond"
   question is thus moot before the exchange-splitting argument
   even runs.
4. **Rainbow-ladder BSE under-binds the all-orders result by
   $\times 5$–$8$.** At $R = 20\,\lambda_{C,1}$: BSE gives 280
   (4D-Landau) to 385 GeV (3D-Feynman); worldline gives 2244 GeV
   static, 2244 all-orders. BSE drifts 20–40% between gauges and
   10–30% between 4D vs 3D form-factor covariantizations — every
   advertised diagnostic is visible in the data and all of it
   points the same way: the ladder truncation is uncontrolled at
   $\alpha_g = 34$, exactly as `HORSESHIT.md` H2 predicts from the
   missing eikonal crossed-box cancellation. The worldline number
   is the one to quote; the BSE numbers are effectively a lower
   bound.
5. **Retardation + all crossed photons change the binding by
   $<0.3\%$.** `worldline_all_orders.delta_ret_crossed` runs
   $-0.36$ to $+3.76$ GeV on 922–2244 GeV. This is a real result
   README omits: at this coupling the static-potential
   approximation is excellent — the nonrelativistic-velocity
   intuition fails *upward* (the binding is deep but the exchange
   remains quasi-instantaneous in the eikonal sense), and it
   retroactively vindicates the Salpeter/Prüfer instantaneous-
   interaction programs over the 4D BSE.
6. **No-pair Salpeter reports bound states where the Dirac state
   has dived.** At $R = 14\,\lambda_{C,1}$ ($< R_{\rm crit}^{\rm
   exp} = 14.76$), the one-body Dirac result is `DIVED` yet No-
   Pair Salpeter reports $E_{\rm bind} = 2781$ GeV (JSON lines
   576–605). The no-pair projection structurally cannot see
   vacuum diving — a methodological caveat worth one line in
   README.
7. **Breit corrections are catastrophically unstable in the Full-
   Salpeter RPA sector.** Adding the Breit term changes the RPA
   ground mass by up to 2.7 TeV ($E_{\rm bind}$ 2781 → 4894 GeV at
   $R = 14$; still 1074 vs 913 GeV at $R = 45$) — the projected
   Breit interaction is pushing the RPA solution toward its
   tachyonic boundary (`salpeter_max_imag` stays 0 but the singlet
   mass drops through the $2m_1$ discharge threshold). Meanwhile
   the physical hyperfine it produces — $5.98$ GeV at $R = 14$
   falling to 0.2 GeV at $R = 45$ — is the only "magatomic
   spectroscopy" observable in the whole dataset and goes
   unremarked.
8. **README's own critical radius is stale.** README line 22
   quotes $R_{\rm crit}^{\rm ball}(1) = 25.5\,\lambda_{C,1} =
   3.36\times10^{-18}$ m; the JSON it cites says $24.8156\,
   \lambda_{C,1} = 3.2645\times10^{-18}$ m. Small, but it means
   the README was written against an older run.
9. **The 2014-scalar-only counterfactual is cleaner than
   presented.** Restoring magnetic charge onto the fitted scalar-
   only solution leaves **29** dived $\kappa=-1$ states
   (`oa_2014_scalar_higgs_test`) — i.e., the 2014 Higgs-at-
   $3\times10^{-19}$ m picture is supercritical regardless of the
   scalar. And in the two-center runs, $\alpha_S = 2$ scalar
   exchange at SM mass range shifts the contact interaction by
   only $\sim 0.2$–$0.3$ GeV (`higgs_scalar_augmented_tests`,
   e.g. $-0.37$ vs $-0.18$ GeV singlet at $d = 120$) — quantifying
   H4's "exponentially dead" claim in situ.
10. **Heitler–London vs FCI at contact exposes the mechanism
    directly**: at $d = 2R_N$ the 1s-only HL singlet is $\sim
    10^{-6}$ GeV while the FCI singlet is $-0.18$ to $-0.5$ GeV —
    *all* of the residual binding is correlation/dispersion from
    the $\{2s,2p\}$ shells, none is exchange. That's the right way
    to say "no covalency," and it's in the data ($|E_T - E_S| \sim
    0.05$–$5$ MeV).
### 2.2 Where README's conclusions are overstated

- **"Orbital Burial Kills Directional Covalent Chemistry" is the
  strongest headline and the most overclaimed.** It is right that
  the directional *covalent* bond is dead — outside-core overlap
  gives $|E_T - E_S| < 5$ MeV and SM Higgs is exponentially
  absent. But the same runs that kill covalency show (i) shell
  magatoms bind at tens of GeV, (ii) the $\mathrm{MH}_2^+$ ion is
  supercritical anyway, and (iii) at $d < 2R_N$ the energy drop
  toward coalescence is computed under *clamped wooden cores and
  clamped nuclei* — the claim "drops monotonically toward a united
  $Z_m = 2$ core" is asserted on a linear-superposition cartoon.
  Gervalle–Volkov's actual two-monopole solutions exhibit
  metastable non-fusing equilibria (toroidal), so "coalescence"
  versus "metastable contact well" is an open soliton-dynamics
  question, not a demonstrated fact.
- **"Unbound monatomic gas"**: only for smooth ball cores ($-0.18$
  to $-0.50$ GeV vs $2.5$–$9.9$ GeV ZPE); shells contradict it.
  The verdict should read "materials existence is profile-
  sensitive at the level of the UV completion — which is the real
  answer to the original question."
- **Single-number binding energies.** Between BSE ($\times 5$–$8$
  low), no-pair Salpeter (recoil-included, diving-blind), one-body
  Dirac (fixed source), and worldline (spinless, quenched), the
  spread at fixed $R$ is a factor $\gtrsim 5$. The correct
  statement is "$E_{\rm bind}/m_1 \sim 1$–$1.5$ at subcritical
  edge, falling as $1/R$" — all methods agree on that; anything
  sharper is method-specific.
- **Parameter-set dependence is understated.** Every computed
  number uses $(m_1, m_2) = (1.5, 10)$ TeV and the internally
  inconsistent pure-EM $n = 1$ charge. The physically forced
  alternatives — $n = 3$ ($\alpha_g = 308$) or color-magnetic
  cores — are not perturbations of this slice; they change the
  problem's dimensions.
- **Benchmark asymmetry.** The solver that carries the headline
  physics (two-center FCI) is benchmarked only at weak coupling on
  $\mathrm{H}_2/\mathrm{H}_2^+$; the strong-coupling calculations
  have no independent cross-validation except internal agreement,
  and where two methods overlap (BSE vs worldline) they disagree
  by $\times 5$–$8$ without that being surfaced as the headline
  uncertainty.

### 2.3 Methodological artifacts and gaps (beyond what HORSESHIT
already flags)

- `alpha_g_running_r` clamps $\alpha_e^{-1} \ge 100$ ($\alpha_g
  \ge 25$) — fine but undocumented that the running is 1-loop,
  zero-threshold-resummed, and missing the $W^\pm$ contribution
  despite $W$ harmonics being cited in the audit.
- The FCI uses instantaneous magnetostatic $1/r_{12}$ only (H6) —
  but in Regime B everything is supercritical, so adding Breit
  changes little at the level of conclusions.
- $m_1/m_2 = 0.15$ with clamped nuclei: the BO error scales as
  $\sim \sqrt{m_1/m_2} \sim 39\%$ in vibrational estimates — the
  ZPE comparison is accordingly a bound, not a number.
- Slater $X_\alpha$ exchange in the DHF is a cartoon of a cartoon
  at these depths — the cascade result is qualitatively robust
  (screening must eventually subcritical-ize) but the shell-by-
  shell numbers should not be quoted beyond $\sim30\%$.
- The worldline estimator is spinless and quenched, and subtracts
  self-energy only via the thermodynamic-integral normalization —
  the correct place for it is as an upper-scale check on the BSE,
  which is how the data actually uses it.
- Epele et al.'s monopolium potential ($V(0) = -2M$ fixed by hand,
  flagged in HORSESHIT §1.5) is not independently verified by me
  but is consistent with that paper's ad-hoc core; the Beneš
  Eq. (36/50/52) slip claims I did not re-derive — flagged as
  repo-claimed, plausible.

---
## 3. Constructive research program

Ordered by information-per-effort. The framing should shift from
"does Campbell's parameter slice work" (answered: no) to "which UV
models give which magnetic matter phenomenology."

**C1 — The honest two-monopole atom: moduli-space quantization of
the Lee–Lee model.** Take $SU(3) \to U(1)\times U(1)$ (or any $G$
with two simple roots): it supplies two distinct monopole species
$M_\alpha$, $M_\beta$ of different mass and magnetic charge that
*cannot* annihilate (distinct topological sectors, satisfying H4
automatically). Construct the Taub-NUT + $U(r)$ effective
Lagrangian (Lee–Lee 2001; Weinberg–Yi 2006 §5.3.2, §7) for the
$(M_\alpha, M_\beta)$ pair, then quantize it — bound states of the
Taub-NUT geodesic flow with the Runge–Lenz-conserving potential.
This is *the* relativistic two-body problem for maghydrogen in a
real UV model, and it converts the question from an uncontrolled
strong-coupling QFT problem into quantum mechanics on a known
Riemannian manifold. Deliverable: the first defensible
"maghydrogen spectrum."
**C2 — Fermion zero modes, not orbitals: the magtron-on-soliton
spectrum.** Solve the Dirac equation in the explicit $(N^{+Z_m})$
soliton background (start spherical, then the Gervalle–Volkov
toroidal solutions): Jackiw–Rebbi zero modes, grand-spin $K$
multiplets, and the spectral flow as $Z_m$ varies. The "magnetic
periodic table" is then a zero-mode counting problem with shell
degeneracies set by monopole harmonics, and the fill order follows
from the actual soliton profile — replacing every wooden-core
assumption in `dirac_salpeter.py` simultaneously.
**C3 — 3D Yang–Mills–Higgs two-center relaxation.** Minimize the
$SU(2)_A\times SU(2)_B \to U(1)_{\rm EM}$ (or two-Higgs-$SU(3)$)
energy functional on $128^3$–$256^3$ lattices at fixed two-
monopole separation $d$: the true $U(d)$ including core
deformation, possible non-Abelian barriers, and the metastable-
minimum question that decides coalescence vs. contact well. This
directly replaces the linear-superposition cartoon on which the
README's coalescence claim rests. faer/wgpu or JAX are the right
compute substrate; cost is a standard soliton-relaxation problem.
**C4 — Lifetimes, which is where "existence" is actually
decided.**
- (a) Classical: magnetic-dipole-radiation coalescence time
  $\tau \sim \mu^2 r^3/\alpha_g^2$ for distinguishable-charge
  orbits (the analog of Hill Eqs. 9–13 for unequal species — note
  the non-cancellation of the orbital magnetic dipole when
  $g_1/m_1 \ne g_2/m_2$).
- (b) Quantum: $E1/M1$ transition rates between the computed
  Prüfer levels — the "magatomic spectrum" observables, already
  within reach of `reconstruct_moments`-generated wavefunctions.
- (c) Discharge: complex second-sheet Gamow poles and widths
  beyond $R_{\rm crit}$ (the Godunov formalism the solver is
  already benchmarked on), plus the many-body discharge cascade
  rate — the missing timescale column for every table in the JSON.
- (d) Annihilation: for the chosen $G\to H$, whether $M^-N^+$ can
  tunnel through the common $U(1)_{\rm EM}$ sector (sphaleron/
  instanton estimate) — the metastability certificate Campbell's
  axiom needs.
**C5 — Charged-vacuum self-consistency: the dressed magnucleus.**
Upgrade the DHF to include the lower continuum (Wichmann–Kroll-
style vacuum density) and iterate the discharge cascade to
convergence for each $Z_m$: the output is the self-consistent
dressed object $Q_{\rm eff}(r)$ and its bound spectrum — i.e.,
what a $Z_m$ magnucleus actually is in quenched-but-sea-aware
magnetic QED. This subsumes the cascade result and produces the
real "periodic table": for each $Z_m$, the equilibrium net
magnetic charge and its zero-mode shell structure.
**C6 — Unquenched spot check.** Either the Villain monopole-
current Coulomb gas with dynamical pair production (`docs/02`
Method 3B — cheap, the data structures are already designed) or a
single noncompact dual-$U(1)_B$ lattice run at representative
$(m_1, R_{\rm core})$ to test whether the Kogut-type zero-charge
catastrophe touches the $U(1)_{\rm EM}$ flux or is cut off by the
non-Abelian core scale. This is the one calculation that could
overturn the entire static-form-factor picture, and it is
precisely the one no current solver can see.
**C7 — Condensed matter, correctly posed.** Once C1–C3 give $U(d)$
between real soliton species: many-monopole moduli-space
statistical mechanics (metallic/covalent/van der Waals analogues
are classification questions about the potential and the moduli
metric, not about orbitals). Solid "magmatter" should be asked
about as a question in multi-soliton crystallography — with the
toroidal Gervalle–Volkov objects as candidate unit cells — not as
scaled atomic chemistry.

**Two cross-cutting recommendations for the repo itself:**
1. Promote the method-spread to a headline: report every binding
   energy as a band (rainbow-ladder low, worldline/Dirac high)
   until a Ball–Chiu/Curtis–Pennington vertex or crossed-box
   kernel closes the gap.
2. Add the decay-rate column to every results table. "Magmatter
   exists" is a statement about $\tau_{\rm discharge}$, $\tau_{\rm
   radiation}$, and $\tau_{\rm annihilation}$ vs. $\hbar\omega_{\rm
   vib}$; the spectrum tables are inputs to that comparison, not
   the answer.

---
## Appendix: reference checks performed

- **Goebel & Thomaz 1984**: antishielding direction confirmed from
  abstract/Eq. (2) ($Q_0G_0 = QG$; "pole strengths interact more
  weakly at short range"), supporting the audit's $\alpha_g
  \searrow$ claim.
- **Hill 1983**: Eq. (2) NR Rydberg $293\,M$ for $n=1$ (the audit
  quotes it correctly); Eq. (8) running charge $g_m^2 \approx 40$
  at $M_X$ vs 34.25 IR (audit's ~15% claim verified); Eqs. 9–13
  classical radiation + $\tau\propto r^3$ verified, used in §1.2c.
- **Kogut 1988**: screened heavy-quark potential, no photon in
  renormalized theory — audit's use in §4.2 item 2 is faithful.
- **Gervalle–Volkov 2022**: $j = |n|/2 - 1$ instability for
  Abelian $|n|\ge2$, stability of CM monopole, and toroidal
  multimonopole bound states — all verified in text.
- **Lee–Lee 2001**: attractive potential + Runge–Lenz structure
  for distinct monopoles — verified in text; this is the correct
  magatom equation, not yet used by the project.
- **Godunov et al. 2017**: benchmark reproduced numerically (4
  levels to $\le 4\times10^{-4}$, $Z_{\rm crit}$ in published
  interval).
- **Epele, Barrie, Beneš, Ellis–Mavromatos–You, Lee–Weinberg–Yi,
  Weinberg–Yi, Zwanziger**: consulted for framing; the audit's
  specific equation-slip claims about Beneš and Epele were not
  independently re-derived and are reported here as repo claims.
