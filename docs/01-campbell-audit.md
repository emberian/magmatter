# Campbell's Magmatter Scaling: Primary-Source Audit

This document audits Find 17 (`sources/47-claude-orions-arm.md`) against Luke Campbell's own Orion's Arm pages and primary quantum field theory literature. Every outside claim is separated into:

1. **Assumed inputs** in Campbell's original May 2008 article versus the May 2014 revision;
2. **Quantities derived by scaling**, re-evaluated numerically from those inputs;
3. **Physical consistency checks** against primary QFT sources read in full; and
4. **What could and could not be checked** in the archival record.

---

## 1. Archival Provenance: Two Distinct Versions of the Article

Find 17 cites a single URL (`https://www.orionsarm.com/eg-article/48630634d2591`, *"Magmatter"*, Luke Campbell, 2008-05-21; revised May 2014 by Irigi, Adam Getchell, Ithuriel, and Todd Drashner) and blends numbers from both editions. Recovering the pre-revision page from the Internet Archive (`20110621075011` snapshot of `http://www.orionsarm.com/eg-article/48630634d2591`, 13,115 bytes, identical across 2009–2011 captures) and comparing it line-by-line against the live post-May-2014 page (43,929 bytes) shows that **two incompatible physical models** sit under that URL:

- **2008 Original (Campbell, pure magnetic Bohr scaling)**: Lightest monopole ("magtron") of mass $0.5\text{ TeV}/c^2$ bound to a heavy "magnucleus" ($\sim 10\text{ TeV}/c^2$ per unit magnetic charge) solely by static magnetic Coulomb attraction, scaled directly from non-relativistic atomic hydrogen.
- **2014 Revision (Irigi, Getchell, Ithuriel, Drashner)**: Magtron mass raised to $1.5\text{ TeV}/c^2$; pure magnetic binding asserted to be screened down to $\sim\text{MeV}$ at short distances by "vacuum magnetic polarization"; short-range binding of $\sim 300\text{ GeV}$ at diameter $3 \times 10^{-19}\text{ m}$ reassigned to attractive Higgs exchange; Callan–Rubakov nucleon decay catalysis turned off by declaring the monopoles to originate from post-GUT intermediate symmetry breaking.

---

## 2. Exactly What Was Assumed

Let $\alpha_e = \frac{e^2}{4\pi\varepsilon_0 \hbar c} \approx 1/137.035999$ denote the fine-structure constant (Campbell rounds $\alpha_e^{-1}$ to $137$). Both editions adopt minimal ($n = 1$) Dirac charge quantization. In rationalized Heaviside–Lorentz natural units ($\hbar = c = 1$, $\alpha_e = \frac{e^2}{4\pi}$, $\alpha_g = \frac{g_D^2}{4\pi}$), this reads

$$e g_D = 2\pi \quad \Longleftrightarrow \quad \frac{e g_D}{4\pi} = \frac{1}{2} \qquad \big(\text{unrationalized Gaussian units: } e_{\text{G}} g_{\text{G}} = \tfrac{1}{2}\hbar c, \; \alpha_e = \frac{e_{\text{G}}^2}{\hbar c}\big),$$

so the fundamental magnetic charge ("magcharge") and dimensionless magnetic coupling are:

$$\frac{g_D}{e} = \frac{1}{2\alpha_e} \approx \frac{137}{2} = 68.5 \quad (68.5180\text{ exact}), \qquad \alpha_g = \frac{g_D^2}{4\pi} = \frac{1}{4\alpha_e} \approx \frac{137}{4} = 34.25 \quad (34.2590\text{ exact}, \; \alpha_e \alpha_g = \tfrac{1}{4}).$$

Note that Schwinger's symmetric point-dyon prescription and Cho–Maison electroweak monopoles both carry $n = 2$ ($e g = 4\pi$, so $g/e = 1/\alpha_e \approx 137.036$ and $\alpha_g = 1/\alpha_e \approx 137.036$, four times Campbell's $n = 1$ Dirac coupling). Moreover, coupling Standard Model quarks of fractional charge $e/3$ directly to an isolated purely electromagnetic $n = 1$ Dirac string gives an Aharonov–Bohm phase $e^{2\pi i/3} \neq 1$, so an $n = 1$ monopole consistent with unconfined local quark fields inside its core requires compensating color-magnetic holonomy ($U(1)_{\text{EM}} \subset SU(3)_c \times SU(2)_L \times U(1)_Y$, as in GUT/Pati–Salam monopoles) rather than a pure Abelian defect.

| Quantity | 2008 Original (Campbell) | 2014 Revision (Irigi et al.) |
|---|---|---|
| Fundamental magnetic charge $g_D$ | $(137/2)\,e = 68.5\,e$ ($n=1$ Dirac) | $(137/2)\,e = 68.5\,e$ ($n=1$ Dirac) |
| Magnetic fine-structure constant $\alpha_g$ | $(137/2)^2 \alpha_e \approx 34.25$ | $(137/2)^2 \alpha_e \approx 34.25$ (asymptotic IR) |
| Lightest monopole ("magtron") charge | $q_1 = \pm 1\,g_D$ (`-1` in magatoms) | $q_1 = \pm 1\,g_D$ (`-1` in magatoms) |
| Magtron rest mass $m_1$ | **$0.5\text{ TeV}/c^2$** ($m_1/m_e = 9.785 \times 10^5$) | **$1.5\text{ TeV}/c^2$** ($m_1/m_e = 2.935 \times 10^6$) |
| Magtron spin & internal structure | Spin-$1/2$ fermion (implicit via Pauli shells) | Spin-$1/2$ fermion ("bosonic monopole + neutral fermion") |
| Heavy monopole ("magnucleus") charge | $Z_m = +1$ to $+12$ (or higher) $g_D$ | $Z_m = +1$ to $+12$ (or higher; $-Z_m$ rare) |
| Magnucleus rest mass $m_2$ | $\sim 10\text{ TeV}/c^2$ per magcharge ($10\,Z_m\text{ TeV}/c^2$) | $\sim 10\text{ TeV}/c^2$ per magcharge ($10\,Z_m\text{ TeV}/c^2$) |
| Typical magatom-to-atom mass ratio $S_M$ | $10^4$ (e.g. $100\text{ TeV}/c^2$ vs $10\text{ u}$) | $10^4$ |
| Mutual annihilation ($M^-$ with $N^{+Z_m}$) | Forbidden (distinct conserved topological sectors; only $M^- \bar{M}^+$ and $N \bar{N}$ annihilate) | Forbidden (same topological sector assumption) |
| Callan–Rubakov baryon decay catalysis | **Present** (disintegrates nuclei on contact) | **Absent** (post-GUT symmetry-breaking monopoles) |
| Short-range interaction model | Unmodified $1/r$ magnetic Coulomb | Magnetic force screened to $\sim\text{MeV}$ by "vacuum magnetic polarization"; replaced by **attractive Higgs exchange** giving stipulated $E_{\text{bind}} \approx 300\text{ GeV}$ and diameter $d \approx 3 \times 10^{-19}\text{ m}$ |

---

## 3. What Was Derived by Scaling (Checked Line by Line)

### 3.1 Campbell's 2008 Pure-Coulomb Scaling

Campbell compared "maghydrogen" ($Z_m = +1$, $m_2 \approx 10\text{ TeV}/c^2$, $m_1 = 0.5\text{ TeV}/c^2$, reduced mass $\mu = \frac{m_1 m_2}{m_1 + m_2} = 0.4762\text{ TeV}/c^2$) to ordinary electronic hydrogen ($m_e = 510.99895\text{ keV}/c^2$, $E_{\text{H}} = \frac{1}{2} m_e c^2 \alpha_e^2 = 13.6057\text{ eV}$, $a_0 = \frac{\hbar}{m_e c \alpha_e} = 5.29177 \times 10^{-11}\text{ m}$) using **non-relativistic Schrödinger scaling**:

1. **Energy scaling $S_E$**:
   $$S_E = \left(\frac{g_D}{e}\right)^4 \frac{m_1}{m_e} = \left(\frac{137}{2}\right)^4 \frac{500\text{ GeV}}{0.51100\text{ MeV}} = 2.2017 \times 10^7 \times 9.7848 \times 10^5 = 2.154 \times 10^{13}$$
   (with $\alpha_e^{-1} = 137.036$, $S_E = 2.157 \times 10^{13}$; with reduced mass $\mu$ instead of $m_1$, $S_E = 2.054 \times 10^{13}$). Campbell quotes **"22 trillion"** ($2.2 \times 10^{13}$, rounding $m_1/m_e \approx 10^6$).
   - Implied ground-state binding energy:
     $$E_1^{\text{NR}} = S_E \times 13.606\text{ eV} = 293.1\text{ TeV} \approx 300\text{ TeV} \quad (279.5\text{ TeV with }\mu).$$

2. **Length scaling $S_L$**:
   $$S_L = \left(\frac{2}{137}\right)^2 \frac{m_e}{m_1} = \frac{1}{4692.25 \times 9.7848 \times 10^5} = \frac{1}{4.591 \times 10^9} = 2.178 \times 10^{-10}$$
   (rounding $m_1/m_e \approx 10^6$ gives $1 / 4.69 \times 10^9$). Campbell quotes **`1 / 4.7 billion`** ($2.13 \times 10^{-10}$).
   - Implied Bohr radius: $a_{\text{mag}} = S_L a_0 = 1.15 \times 10^{-20}\text{ m}$.

3. **Bond-breaking force scaling $S_F = S_E / S_L$**:
   $$S_F = (2.154 \times 10^{13}) \times (4.591 \times 10^9) = 9.89 \times 10^{22} \approx 10^{23}.$$
   Campbell quotes **`1E23`** ("100 billion trillion").

4. **Bulk density scaling $S_\rho = S_M / S_L^3$**:
   With $S_M = 10^4$ and $S_L^{-1} = 4.7 \times 10^9$:
   $$S_\rho = 10^4 \times (4.7 \times 10^9)^3 = 1.038 \times 10^{33}.$$
   - **Unit slip in 2008 $\to$ 2014**: Campbell wrote in 2008 that magsolid density is *"larger than that of a normal solid by a factor of $10{,}000 \times (4.7\text{ billion})^3$ or `1E33`"*. Because normal solids have $\rho_0 \sim 10^3\text{ kg/m}^3$, a relative factor of $10^{33}$ corresponds to an absolute density of **$10^{36}\text{ kg/m}^3$**, not $10^{33}\text{ kg/m}^3$. In 2014, the editors rewrote the dimensionless factor `1E33` as the absolute SI density `1E33 kg/m3`, which serendipitously matches the 2014 enlarged diameter $d = 3 \times 10^{-19}\text{ m}$ ($\rho \sim \frac{10^4 \times 1.66 \times 10^{-26}\text{ kg}}{(3 \times 10^{-19}\text{ m})^3} \approx 6 \times 10^{33}\text{ kg/m}^3$).

5. **Tensile strength (yield/failure stress) scaling $S_\sigma = S_F / S_L^2$**:
   Using $S_F = 10^{23}$ and $S_L^{-2} = (4.7 \times 10^9)^2 = 2.21 \times 10^{19}$ gives $S_\sigma = 2.2 \times 10^{42}$. Campbell wrote `4.7E41` (multiplying `1E23` by $4.7 \times 10^{18}$ instead of $(4.7)^2 \times 10^{18}$, a factor-of-$4.7$ arithmetic slip), and then divided `4.7E41` by `1E33` to obtain specific strength $S_{\sigma/\rho} = 4.7 \times 10^8$ instead of $S_E / S_M = 2.15 \times 10^9$.

6. **Vibrational frequency scaling $S_\omega$ (dimensional error in both 2008 and 2014)**:
   Harmonic vibrational frequency scales as $\omega = \sqrt{k / M}$, where the bond **spring constant** $k = \partial^2 U / \partial r^2 \sim E / L^2 = F / L$ has dimensions of **force per unit length**, not force.
   - **What Campbell computed (2008)**: $\sqrt{S_F / S_M} = \sqrt{10^{23} / 10^4} = \sqrt{10^{19}} = 3.16 \times 10^9$ (quoted as `3E9`, giving *"several tens of MeV up to a few hundred MeV"* from $\sim 0.03\text{–}0.1\text{ eV}$ IR modes).
   - **Correct scaling from Campbell's own $S_E, S_L, S_M$**:
     $$S_\omega = \sqrt{\frac{S_k}{S_M}} = \sqrt{\frac{S_F / S_L}{S_M}} = \frac{1}{S_L}\sqrt{\frac{S_E}{S_M}} = (4.59 \times 10^9)\sqrt{\frac{2.15 \times 10^{13}}{10^4}} = 2.13 \times 10^{14},$$
     which puts $\hbar\omega_{\text{vib}} \sim 10\text{ TeV}$, missing a factor of $S_L^{-1/2} \approx 6.8 \times 10^4$.

### 3.2 The 2014 Revision's Re-Scaled Material Numbers

In the May 2014 text, $E_{\text{bind}} \approx 300\text{ GeV}$ and smallest magatom diameter $d_{\text{mag}} \approx 3 \times 10^{-19}\text{ m}$ are **stipulated** rather than derived from a solved equation, and material properties are re-scaled from conventional matter ($E_0 = 13.7\text{ eV}$, $d_0 \approx 0.9\text{–}1.0 \times 10^{-10}\text{ m}$):

- **Energy ratio**: $S_E^{(2014)} = \frac{300\text{ GeV}}{13.7\text{ eV}} = 2.190 \times 10^{10}$ (quoted as `2E10` for transitions).
- **Length ratio**: $S_L^{(2014)} = \frac{1}{3 \times 10^8} = 3.33 \times 10^{-9}$ ("300 million times smaller").
- **Force ratio**: $S_F^{(2014)} = \frac{2.190 \times 10^{10}}{1 / (3 \times 10^8)} = 6.57 \times 10^{18}$ (with $d_0 = 1.0 \times 10^{-10}\text{ m}$, $S_L^{-1} = 3.33 \times 10^8$, giving $7.30 \times 10^{18}$; quoted as `7E18`, "7 million trillion").
- **Stress (strength) ratio**: $S_\sigma^{(2014)} = S_F^{(2014)} / (S_L^{(2014)})^2 = 7 \times 10^{18} \times (3 \times 10^8)^2 = 6.3 \times 10^{35}$ (or $7 \times 10^{18} \times (3.33 \times 10^8)^2 = 7.8 \times 10^{35}$; quoted as `8E35`).
- **Free breaking length (specific strength) ratio**: $S_E^{(2014)} / S_M = \frac{2.19 \times 10^{10}}{10^4} = 2.19 \times 10^6$ (quoted as `2 million`, giving $2 \times 10^8\text{ km}$ typical free breaking length in $1\,g$ from $\sim 100\text{ km}$ conventional carbon-nanotube/kevlar scale, and $20\text{ cm}\text{–}20\text{ m}$ on a $10^{12}\,g$ neutron star).
- **Vibrational frequency**: Repeats the 2008 dimensional error $\sqrt{S_F^{(2014)} / S_M} = \sqrt{7 \times 10^{18} / 10^4} = 2.65 \times 10^7$ (quoted as `3E7`, *"several tens of keV up to a few MeV"*); the true $\sqrt{S_E / (S_M S_L^2)}$ is $4.4 \times 10^{11}$ ($\hbar\omega_{\text{vib}} \sim 20\text{ GeV}$).
- **Schwarzschild collapse scale**: For uniform sphere density $\rho = 10^{33}\text{ kg/m}^3$, setting $R = R_S = \frac{2GM}{c^2} = \frac{8\pi G \rho R^3}{3 c^2}$ gives
  $$R_S = \sqrt{\frac{3 c^2}{8\pi G \rho}} = \sqrt{\frac{3 \times (2.9979 \times 10^8)^2}{8\pi \times 6.6743 \times 10^{-11} \times 10^{33}}} = 4.01 \times 10^{-4}\text{ m} = 0.40\text{ mm},$$
  matching the 2014 text (`0.4 millimeters`, circumference $2\pi R_S = 2.52\text{ mm}$). Note one minor slip in the 2014 prose: a sphere of density $10^{33}\text{ kg/m}^3$ and radius $0.40\text{ mm}$ has mass $M = \frac{4}{3}\pi R_S^3 \rho = 2.70 \times 10^{23}\text{ kg} = 3.68\,M_{\text{Moon}}$ (since $R \propto M$ for black holes while $R \propto M^{1/3}$ at fixed $\rho$, the critical collapse mass is $3.68\,M_{\text{Moon}}$, whereas the Moon itself has $R_{S,\text{Moon}} = 0.109\text{ mm}$).

---

## 4. Physical Audit Against Primary Literature

### 4.1 Breakdown of the 2008 Non-Relativistic Scaling

In the non-relativistic Bohr model used in 2008, the root-mean-square velocity in the ground state is $v/c = Z_m \alpha_g \approx 34.26\,Z_m \gg 1$, the Bohr radius $a_{\text{mag}} = \frac{\lambda_{C,1}}{Z_m \alpha_g}$ is $34.26\,Z_m$ times smaller than the magtron's reduced Compton wavelength $\lambda_{C,1} = \frac{\hbar}{m_1 c} = 3.947 \times 10^{-19}\text{ m}$ (for $0.5\text{ TeV}$) or $1.316 \times 10^{-19}\text{ m}$ (for $1.5\text{ TeV}$), and the putative binding energy $E_1^{\text{NR}} = \frac{1}{2}\mu c^2 \alpha_g^2 = 586.8\,\mu c^2 \approx 280\text{ TeV}$ exceeds the total rest energy $(m_1 + m_2)c^2 = 10.5\text{ TeV}$ of the constituent monopoles by a factor of $27$. A bound state with $M_{\text{bound}} = m_1 + m_2 - E_{\text{bind}} < 0$ would destabilize the Poincaré-invariant vacuum against spontaneous magatom production. The exact identical breakdown of the Schrödinger Bohr model for monopolium ($E_1^{\text{NR}} = 4692\,M$ for $n=2$ Schwinger charge, or $293\,M$ for $n=1$ Dirac charge) is noted explicitly in Hill (1983, Eq. 2), Epele, Fanchiotti, García Canal & Vento (2007, Eq. 15), and Beneš, Blaschke & Cho (2025, Eqs. 35–36).

Note also an inconsistency left behind in the May 2014 revision: when $m_1$ was raised from $0.5\text{ TeV}/c^2$ to $1.5\text{ TeV}/c^2$ ($m_2 = 10\text{ TeV}/c^2$, $\mu = 1.304\text{ TeV}/c^2$), the naive unscreened Bohr energy rose from $\sim 280\text{–}293\text{ TeV}$ to $\frac{1}{2}\mu c^2 \alpha_g^2 = 765\text{ TeV}$ ($880\text{ TeV}$ without reduced-mass correction), but the 2014 text retained the 2008 figure *"approximate energy of 300 TeV"*.

### 4.2 Audit of the 2014 Claim: "Vacuum Magnetic Polarization" Screening to MeV

The May 2014 revision states:

> *"At short distances, however, the magnetic charge is strongly screened out by an effect known as vacuum magnetic polarization which limits pure magnetic forces to MeV binding energies."*

Checked against primary QFT calculations of magnetic charge renormalization, **this claim has the wrong sign for magnetic loops and is off by four orders of magnitude for electric loops**:

1. **Vacuum polarization by lighter electrically charged particles ($e, \mu, \tau, q, W^\pm$) antishields magnetic charge, changing $\alpha_g$ by only $\sim 10\%$, and an exterior variational bound rules out MeV capping**:
   At all distances $r \gg \lambda_{C,1} = \hbar/(m_1 c) = 1.32 \times 10^{-19}\text{ m}$ (including the $a_B = \frac{\hbar c}{\mu \alpha_{\text{eff}}} = 1.22 \times 10^{-16}\text{ m}$ Bohr radius that a hypothetical $1\text{ MeV}$ Coulomb state of reduced mass $\mu = 1.304\text{ TeV}$ and $\alpha_{\text{eff}} = \sqrt{2 B / \mu} = 1.24 \times 10^{-3}$ would occupy), virtual monopole pairs of mass $m_1 = 1.5\text{ TeV}$ decouple exponentially as $e^{-2 m_1 r}$. Only Standard Model **electric** charges polarize the vacuum in this regime. Although the monopole magnetic field $e B(r) = \frac{|n|}{2 r^2}$ exceeds $m_f^2$ for all charged leptons and light/charm/bottom quarks inside $r \sim 10^{-18}\text{ m}$ (entering the strong-field logarithmic Heisenberg–Euler regime $\Delta \mathcal{L}_f \simeq \frac{N_c (q_f B)^2}{24\pi^2}\ln\frac{|q_f B|}{m_f^2}$, while a static purely magnetic field does no work and triggers no electric Schwinger pair discharge), the fractional modification to the Maxwell energy density $\frac{1}{2} B^2$ remains suppressed by $\frac{N_c Q_f^2 \alpha_e}{3\pi}\ln\frac{|q_f B|}{m_f^2} \sim \text{few percent}$. By Coleman's renormalization theorem and the explicit one-loop monopole-harmonic calculation of Goebel & Thomaz (1984, *Phys. Rev. D* 30, 823, Eqs. 2, 25, 61–64), an electrically polarizable vacuum antishields magnetic charge ($Z_3^{\text{mag}} = Z_3^{-1}$), reducing $\alpha_g(r) = \frac{1}{4\alpha_e(r)}$ only from **$34.26$ at $r = \infty$ to $\approx 31.0$ at $r \sim (1.5\text{ TeV})^{-1}$** (while in an $SU(5)$ GUT embedding with color-magnetic flux, Hill 1983, *Nucl. Phys. B* 224, 469, Eq. 4 finds $\alpha_g$ rising to $\approx 40$ near unification). Moreover, for $Z_m \ge 2$ magnuclei at $r \lesssim M_W^{-1} = 2.45 \times 10^{-18}\text{ m}$, non-Abelian $W^\pm$ monopole harmonics in channel $j = |Z_m|/2 - 1$ can condense (Ambjørn–Olesen electroweak dressing; absent for $|Z_m| = 1$ where $j = -1/2$ does not exist), redistributing core energy without screening the asymptotic quantized magnetic flux.
   Most decisively, **no short-distance modification confined inside $r < L$ can limit pure magnetic binding to MeV if the asymptotic $1/r$ Dirac flux survives outside $L$**: a normalized $s$-wave trial state $u(r) = \sqrt{2/L}\sin[\pi(r-L)/L]$ supported strictly on the exterior annulus $r \in [L, 2L]$ at $L = 10^{-15}\text{ m}$ (well outside electroweak and hadronic core scales, with non-relativistic momenta $\pi/L \approx 0.62\text{ GeV} \ll \mu$) has exact expectation value $\langle H_{\text{NR}} \rangle = 0.00015\text{ GeV} - 4.575\,Z_m\text{ GeV} \approx -4.57\,Z_m\text{ GeV}$ and satisfies the elementary $r \le 2L$ bound
   $$\langle H_{\text{NR}} \rangle \le \frac{\pi^2}{2\mu L^2} - \frac{Z_m \alpha_g}{2 L} = 0.00015\text{ GeV} - 3.38\,Z_m\text{ GeV} \approx -3.38\,Z_m\text{ GeV},$$
   proving variationally that even exterior states bind by multi-GeV rather than MeV.

2. **Vacuum polarization by virtual magnetic monopoles at $r \lesssim \lambda_{C,1}$ increases short-distance coupling (UV Landau pole)**:
   In Abelian dual QED, loops of magnetically charged fermions screen magnetic charge **at long distances** relative to the bare short-distance charge:
   $$\alpha_g^{-1}(q^2) \simeq \alpha_g^{-1}(\mu_0^2) - \frac{N_f}{3\pi}\ln\left(\frac{q^2}{m_1^2}\right) \quad (q^2 \gg m_1^2).$$
   If the long-distance physical charge is fixed by Dirac quantization at $\alpha_g(0) = 34.26$, moving to *shorter* distances ($q^2 > m_1^2$) drives $\alpha_g(q^2)$ **upward** into a Landau pole rather than screening it to zero. Conversely, in a cutoff Abelian lattice gauge theory where bare $g_0^2$ is large at the UV cutoff $a^{-1}$ ($\beta_g = 1/g_0^2 \approx 0.0023 < \beta_c \approx 0.20$; Kogut, Dagotto & Kocić 1988, *Phys. Rev. Lett.* 60, 772), dynamical light fermions screen the **long-range** Coulomb photon completely over $\sim 2a$ ("zero-charge" screening accompanied by dynamical chiral symmetry breaking), which would destroy the long-range $1/r^2$ magnetic field required for Dirac monopoles altogether unless cut off by embedding $U(1)$ into an asymptotically free non-Abelian gauge group at scale $R_{\text{core}}^{-1}$.

3. **What actually softens $- \alpha_g / r$ at short distance**:
   In every self-consistent monopole model in the primary literature—classical extended poles (Schiff 1967, *Phys. Rev.* 160, 1257), 't Hooft–Polyakov GUT/intermediate solitons (Hill 1983; Barrie, Sugamoto & Yamashita 2016, *PTEP* 2016, 113B02, Eqs. 63–75), Schiff–Goebel core-screened monopolium (Epele et al. 2007, *Eur. Phys. J. C* 56, 87, Eqs. 9–13), and regularized Cho–Maison electroweak monopoles (Ellis, Mavromatos & You 2016, *Phys. Lett. B* 756, 29; Beneš, Blaschke & Cho 2025, Eq. 37)—short-distance regularization comes from **finite monopole core structure** of radius $R_{\text{core}}$, inside which the non-Abelian gauge/Higgs fields vanish or smooth out the $1/r^2$ magnetic field so $V(r) \to \text{const}$ as $r \to 0$.

### 4.3 Audit of the 2014 Claim: Higgs-Mediated Binding and Like-Charge Magatoms

The May 2014 revision further postulates that short-range Higgs exchange dominates inside magatoms ($E_{\text{bind}} \approx 300\text{ GeV}$ at $d \approx 3 \times 10^{-19}\text{ m}$) and can even bind like-sign magnetic charges ($q_1 g_2 > 0$). Two primary-source constraints apply:

1. **Standard Model Higgs ($m_H = 125.25\text{ GeV}$, $v = 246.22\text{ GeV}$)**:
   Although the SM Higgs range $\hbar/(m_H c) = 1.58 \times 10^{-18}\text{ m}$ exceeds $3 \times 10^{-19}\text{ m}$, coupling a point-like $1.5\text{ TeV}$ fermion and $10\text{ TeV}$ nucleus through mass-proportional Yukawa vertices $y_i = m_i / v$ ($y_1 \approx 6.1$, $y_2 \approx 40.6$, $\alpha_H = \frac{y_1 y_2}{4\pi} \approx 19.7$) exceeds the perturbative Yukawa scale $y \sim \sqrt{4\pi} \approx 3.5$. For regularized Cho–Maison electroweak monopoles (Ellis, Mavromatos & You 2016, Sections 4–6), LHC measurements of $H \to \gamma\gamma$ constrain the derivative of any $|H|^2 B_{\mu\nu} B^{\mu\nu}$ hypercharge permittivity modifier at $|H|=v$ to $|\bar{c}_\gamma| \lesssim 10^{-3}$; the monopole's weak-boson dressing has scale $M_W^{-1} = 2.45 \times 10^{-18}\text{ m}$—eight times larger than Campbell's $3 \times 10^{-19}\text{ m}$ magatom diameter—and their illustrative $H \to \gamma\gamma$-compatible profiles have masses $5.4\text{–}6.8\text{ TeV}$ (with $n=2$ charge). Furthermore, positive exterior Maxwell self-energy $\frac{g_D^2}{8\pi R_1} = \frac{\alpha_g}{2 R_1} \le m_1$ for a classical $1.5\text{ TeV}$ unit monopole independently requires $R_1 \ge 17.13\,\lambda_{C,1} = 2.25 \times 10^{-18}\text{ m}$ unless cancelled by negative bare-mass counterterms.

2. **Intermediate-scale 't Hooft–Polyakov / BPS Higgs scalar**:
   If magtrons and magnuclei arise from a new non-Abelian symmetry breaking at $V_{\text{int}} \sim \text{few TeV}$ (consistent with the 2014 revision's non-catalyzing intermediate-monopole assumption), the radial Higgs scalar $\phi$ of mass $m_S$ mediates an attractive Yukawa tail $V_S(r) = -\frac{g_S^{(1)} g_S^{(2)}}{4\pi r} e^{-m_S r}$. However, for canonical 't Hooft–Polyakov monopoles, the scalar charge equals the magnetic charge in the Bogomol'nyi–Prasad–Sommerfield ($m_S \to 0$) limit ($g_S = |g|$). Consequently:
   - For **opposite** magnetic charges ($+g_D, -g_D$), magnetic and scalar attractions *add*: $V_{\text{tot}}(r) \simeq -\frac{\alpha_g}{r}(1 + e^{-m_S r})$ outside the core, doubling the short-distance coupling toward $2\alpha_g \approx 68.5$ when $R_{\text{core}} \ll r \ll m_S^{-1}$.
   - For **like** magnetic charges ($+g_D, +g_D$), $V_{\text{tot}}(r) \simeq +\frac{\alpha_g}{r}(1 - e^{-m_S r}) > 0$ for every $m_S > 0$ and $r > 0$: like-sign monopoles repel outside the core unless non-BPS unequal scalar charges are introduced independently of the gauge sector ($\alpha_{S,12}(1 + m_S r)e^{-m_S r} > |g_1 g_2|/(4\pi)$ for an attractive radial force, and $\alpha_{S,12} e^{-m_S r} > |g_1 g_2|/(4\pi)$ for a negative potential).

### 4.4 Spin-Statistics of Composite Fermionic Monopoles

The 2014 revision states that *"Both magtrons and magnuclei are fermions and are believed to be composed of a bosonic magnetic monopole and a neutral fermion."* In a 't Hooft–Polyakov hedgehog background, total angular momentum ("grand spin" $\vec{K} = \vec{L} + \vec{S} + \vec{T}$) sums orbital, spin-$1/2$, and internal gauge-isospin generators: binding a spin-$1/2$ fermion in an **integer-isospin** (e.g. singlet or adjoint) representation—or binding a gauge-singlet neutral fermion via scalar attraction—yields half-integer grand spin, whereas an **isodoublet** fermion in the minimal $SU(2)$ Jackiw–Rebbi (1976) zero mode yields grand spin $K = 0$. Conversely, an electrically charged spin-$0$ boson bound to an $n = 1$ Dirac monopole carries electromagnetic field angular momentum $\vec{J}_{\text{EM}} = -\frac{e g_D}{4\pi}\hat{r}$ of magnitude $\frac{1}{2}\hbar$ (Goldhaber 1976), making the composite a fermion, but such a state is an electrically charged *dyon* rather than a neutral monopole. Thus electrically neutral spin-$1/2$ monopoles require either elementary spin-$1/2$ dual-QED fields (Zwanziger 1971; Barrie et al. 2016) or integer-isospin/singlet neutral fermions bound to the soliton core.

---

## 5. Verification Ledger: Checked vs. Unchecked

### Primary Sources Read in Full

1. **Luke Campbell (with additions by A. Getchell, T. Drashner, S. Inniss, S. Bowers)**, *"Magmatter"*, Orion's Arm Encyclopedia Galactica, initial publication 2008-05-21 (`http://www.orionsarm.com/eg-article/48630634d2591`, Internet Archive capture `20110621075011`, read in full).
2. **Luke Campbell et al., revised by Irigi, A. Getchell, Ithuriel, T. Drashner**, *"Magmatter"*, Orion's Arm Encyclopedia Galactica, May 2014 revision (`https://www.orionsarm.com/eg-article/48630634d2591`, live edition, read in full).
3. **Adam Getchell**, *"Monopoles"*, Orion's Arm Encyclopedia Galactica, 2005-10-03 (`https://www.orionsarm.com/eg-article/48572566653b6`, read in full).
4. **Luke Campbell, Adam Getchell, Steve Bowers**, *"Conversion Technology"*, Orion's Arm Encyclopedia Galactica, 2009-09-14 (`https://www.orionsarm.com/eg-article/4aae287aac903`, read in full).
5. **L. I. Schiff (1967)**, *"Quarks and Magnetic Poles"*, *Phys. Rev.* **160**, 1257–1262 (`doi:10.1103/PhysRev.160.1257`, read in full).
6. **J. S. Goldstein (1953)**, *"Properties of the Salpeter-Bethe Two-Nucleon Equation"*, *Phys. Rev.* **91**, 1516–1524 (`doi:10.1103/PhysRev.91.1516`, read in full).
7. **C. T. Hill (1983)**, *"Monopolonium"*, *Nucl. Phys. B* **224**, 469–490 (`doi:10.1016/0550-3213(83)90386-3`, read in full).
8. **C. J. Goebel & M. T. Thomaz (1984)**, *"Antishielding of magnetic charge"*, *Phys. Rev. D* **30**, 823–830 (`doi:10.1103/PhysRevD.30.823`, read in full).
9. **J. B. Kogut, E. Dagotto & A. Kocić (1988)**, *"New Phase of Quantum Electrodynamics: A Nonperturbative Fixed Point in Four Dimensions"*, *Phys. Rev. Lett.* **60**, 772–775 (`doi:10.1103/PhysRevLett.60.772`, read in full).
10. **L. N. Epele, H. Fanchiotti, C. A. García Canal & V. Vento (2008)**, *"Monopolium: the key to monopoles"*, *Eur. Phys. J. C* **56**, 87 (`arXiv:hep-ph/0701133v2`, read in full).
11. **J. Ellis, N. E. Mavromatos & T. You (2016)**, *"The Price of an Electroweak Monopole"*, *Phys. Lett. B* **756**, 29 (`arXiv:1602.01745v2`, read in full).
12. **N. D. Barrie, A. Sugamoto & K. Yamashita (2016)**, *"Construction of a Model of Monopolium and its Search via Multi-Photon Channels at LHC"*, *Prog. Theor. Exp. Phys.* **2016**, 113B02 (`arXiv:1607.03987v3`, read in full).
13. **S. I. Godunov, B. Machet & M. I. Vysotsky (2017)**, *"Resonances in positron scattering on a supercritical nucleus and spontaneous production of $e^+e^-$ pairs"*, *Eur. Phys. J. C* **77**, 782 (`arXiv:1707.07497v2`, read in full).
14. **P. Beneš, F. Blaschke & Y. M. Cho (2025)**, *"Electroweak Monopole-Antimonopole Pair Production at LHC"*, `arXiv:2403.10747v5` (read in full).
15. **D. Zwanziger (1971)**, *"Local-Lagrangian Quantum Field Theory of Electric and Magnetic Charges"*, *Phys. Rev. D* **3**, 880–891 (`doi:10.1103/PhysRevD.3.880`, read in full).
16. **K. Lee, E. J. Weinberg & P. Yi (1996)**, *"Electromagnetic duality and $SU(3)$ monopoles"* / *"The Moduli Space of Many BPS Monopoles for Arbitrary Gauge Groups"*, *Phys. Rev. D* **54**, 1633 & 6351 (`arXiv:hep-th/9602167`, read in full).
17. **C. Lee & K. Lee (2001)**, *"Generalized dynamics of two distinct monopoles"*, *Phys. Rev. D* **63**, 025001 (`arXiv:hep-th/0005056`, read in full).
18. **E. J. Weinberg & P. Yi (2006)**, *"Magnetic Monopole Dynamics, Supersymmetry, and Duality"*, *Phys. Rept.* **438**, 65–236 (`arXiv:hep-th/0609055`, read in full).
19. **R. Gervalle & M. S. Volkov (2022–2023)**, *"Electroweak monopoles and their stability"* (*Nucl. Phys. B* **984**, 115937, `arXiv:2203.16590`) and *"Electroweak multi-monopoles"* (*Nucl. Phys. B* **987**, 116112, `arXiv:2211.04875`, read in full).

### What Could Not Be Checked

1. **The internal May 2014 Orion's Arm revision thread**: The public forum (`tid=893&pid=6624`, 2014-04-06) confirms that a revision of Magmatter was scheduled for spring 2014, and the live page credits Irigi, Getchell, Ithuriel, and Drashner (May 2014), but the quantitative derivation thread on the member-only development board is behind authentication and absent from public crawls.
2. **Luke Campbell's personal site (`panoptesv.com`)**: `panoptesv.com/SciFi/SciFi.html` returns HTTP 404, Kagi indexes no monopole/magmatter pages on `panoptesv.com`, and the Internet Archive CDX endpoint returned HTTP 503 on wildcard queries for that domain during this check.
3. **The deleted Yahoo! Groups *Worldbuilding Discussion Group* thread on picotech/femtotech** (referenced in Find 60): Yahoo! Groups shut down and the original mailing-list argument is not in the public Orion's Arm archive.
