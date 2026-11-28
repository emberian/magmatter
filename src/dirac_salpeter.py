#!/usr/bin/env python3
"""Overflow-free Prüfer-phase relativistic Dirac, Dirac-Hartree, and vectorized
momentum-space Salpeter-Breit solvers for magnetic hydrogen ("maghydrogen")
and heavier magatoms at strong Dirac coupling alpha_g = 1 / (4 * alpha_e).

Solves Equations II and III of docs/02-bound-state-equations-and-methods.md:
  1. Finite-core 1-body radial Dirac equation via the exact bounded Prüfer
     phase angle theta(r) = atan2(F(r), G(r)):
       d(theta)/dr = (kappa/r) sin(2 theta) - (eps - V_V(r)) + (1 + V_S(r)) cos(2 theta),
     which is strictly monotone in eps (d(theta')/d(eps) = -1 < 0), never
     overflows for any Z_m or R_core, and counts radial nodes automatically.
     Benchmarked against Godunov, Machet & Vysotsky (2017), Table I.
  2. Exact critical core radii R_crit(Z_m, n_r, kappa) at eps = -m_1 across
     shell, uniform-ball (harmonic interior), and Schiff-Goebel exponential
     cores, with and without Goebel-Thomaz 1-loop electric antishielding.
  3. Vectorized momentum-space two-body No-Pair Salpeter-Breit (Hardekopf-Sucher)
     and Full Salpeter (RPA) solvers for J^P = 0^- (^1S_0) and 1^- (^3S_1).
  4. Self-consistent spherical Dirac-Hartree multi-magtron screening (Z_m = 2, 6),
     including incremental pair-discharge thresholds M_{N} - M_{N+1} > m_1.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh, eigvals
from scipy.optimize import brentq
from scipy.special import roots_legendre

ALPHA_E_INV = 137.035999084
ALPHA_E = 1.0 / ALPHA_E_INV
ALPHA_G = 1.0 / (4.0 * ALPHA_E)  # 34.258999771
HBAR_C_GEV_M = 0.1973269804e-15


def alpha_g_running_r(r_inv_gev: float) -> float:
    """Goebel-Thomaz (1984) 1-loop electric vacuum antishielding of magnetic charge."""
    if r_inv_gev <= 0.0:
        return ALPHA_G
    q = 1.0 / r_inv_gev
    fermions = (
        (0.000510999, 1.0),
        (0.105658, 1.0),
        (0.140, 2.0),
        (1.27, 4.0 / 3.0),
        (1.77686, 1.0),
        (4.18, 1.0 / 3.0),
        (172.69, 4.0 / 3.0),
    )
    inv_ae = ALPHA_E_INV
    for mf, sq2 in fermions:
        if q > mf:
            inv_ae -= (2.0 / (3.0 * math.pi)) * sq2 * math.log(q / mf)
    return 0.25 * max(inv_ae, 100.0)


def v_vec_dimless(
    r: float, R: float, z_alpha: float, profile: str = "ball",
    running_m1_gev: float | None = None,
) -> float:
    za = z_alpha
    if running_m1_gev is not None:
        za = (z_alpha / ALPHA_G) * alpha_g_running_r(max(r, R) / running_m1_gev)
    if profile == "shell":
        return -za / R if r < R else -za / r
    if profile == "ball":
        if r < R:
            u = r / R
            return -za * (1.5 - 0.5 * u * u) / R
        return -za / r
    if profile == "exp":
        if r < 1e-7 * R:
            return -za / R * (1.0 - 0.5 * (r / R))
        return -za * (1.0 - math.exp(-r / R)) / r
    raise ValueError(profile)


def v_scal_dimless(r: float, R: float, alpha_s: float, m_s_over_m1: float) -> float:
    if alpha_s == 0.0:
        return 0.0
    if r < 1e-7 * R:
        return -alpha_s / R
    return -alpha_s * math.exp(-m_s_over_m1 * r) * (1.0 - math.exp(-r / R)) / r


# ---------------------------------------------------------------------------
# 1. Exact Prüfer-phase Dirac solver (monotone, bounded, overflow-free)
# ---------------------------------------------------------------------------

def prufer_mismatch(
    eps: float,
    kappa: int,
    R: float,
    z_alpha: float,
    profile: str = "ball",
    alpha_s: float = 0.0,
    m_s_over_m1: float = 0.0,
    running_m1_gev: float | None = None,
    extra_v_fn: Callable[[float], float] | None = None,
) -> float:
    """Return unwrapped Prüfer phase difference Delta_theta = theta_out(r_m) - theta_in(r_m)
    for eps in [-1, 1). For both kappa < 0 and kappa > 0, radial node count n_r = 0, 1, 2, ...
    satisfies the universal quantization condition Delta_theta(eps_{n_r, kappa}) = -n_r * pi."""
    l_g = kappa if kappa > 0 else -kappa - 1
    r_min = min(1e-5 * R, 1e-5)

    def v_tot(r: float) -> float:
        v = v_vec_dimless(r, R, z_alpha, profile, running_m1_gev)
        if extra_v_fn is not None:
            v += extra_v_fn(r)
        return v

    def ode(r: float, th: np.ndarray) -> np.ndarray:
        vv = v_tot(r)
        vs = v_scal_dimless(r, R, alpha_s, m_s_over_m1)
        t2 = 2.0 * th[0]
        return np.array([(kappa / r) * math.sin(t2) - (eps - vv) + (1.0 + vs) * math.cos(t2)])

    v0 = v_tot(r_min)
    vs0 = v_scal_dimless(r_min, R, alpha_s, m_s_over_m1)
    if kappa < 0:
        th0 = math.atan2(-(eps - 1.0 - vs0 - v0) * r_min / (2 * l_g + 3), 1.0)
    else:
        th0 = math.atan2(1.0, (eps + 1.0 + vs0 - v0) * r_min / (2 * kappa + 1))

    if eps > -1.0 + 1e-12:
        lam = math.sqrt(max(1.0 - eps * eps, 1e-24))
        if profile == "ball" and (1.0 - eps) > (z_alpha / R):
            u_turn = math.sqrt(max(0.02, min(1.0, 3.0 - 2.0 * (1.0 - eps) * R / max(z_alpha, 1e-12))))
            r_match = u_turn * R
        else:
            r_match = max(R, min(2.0 * R, 1.5 / max(lam, 0.1)))
        r_max = max(R, r_match) + 28.0 / lam
        th_inf = -0.5 * math.acos(max(-1.0, min(1.0, eps)))
    else:
        # Exact threshold eps = -1: asymptotic F/G = -sqrt(2 r / za_inf) + (kappa + 0.25)/za_inf
        r_match = R
        za_eff = max(z_alpha, 0.5)
        # Choose r_max so sqrt(8 za r_max) - sqrt(8 za R) = 28
        r_max = ((math.sqrt(8.0 * za_eff * R) + 28.0) ** 2) / (8.0 * za_eff)
        v_rmax = v_tot(r_max)
        za_inf = max(-v_rmax * r_max, 1e-6)
        fg_inf = -math.sqrt(2.0 * r_max / za_inf) + (kappa + 0.25) / za_inf
        th_inf = math.atan(fg_inf)  # lies in (-pi/2, 0)

    sol_out = solve_ivp(ode, (r_min, r_match), np.array([th0]), method="RK45", rtol=1e-8, atol=1e-10)
    sol_in = solve_ivp(ode, (r_max, r_match), np.array([th_inf]), method="RK45", rtol=1e-8, atol=1e-10)
    return float(sol_out.y[0, -1] - sol_in.y[0, -1])


def count_dived_states(
    kappa: int, R: float, z_alpha: float, profile: str = "ball",
    alpha_s: float = 0.0, m_s_over_m1: float = 0.0, running_m1_gev: float | None = None,
    extra_v_fn: Callable[[float], float] | None = None,
) -> int:
    """Exact number of radial eigenstates in channel kappa that have already dived
    below eps = -1."""
    dt = prufer_mismatch(-1.0, kappa, R, z_alpha, profile, alpha_s, m_s_over_m1, running_m1_gev, extra_v_fn)
    if dt > 0.0:
        return 0
    return int(math.floor(-dt / math.pi)) + 1


def find_critical_core_radius(
    n_r: int, kappa: int, z_alpha: float, profile: str = "ball",
    running_m1_gev: float | None = None,
) -> float:
    """Exact critical core radius R_crit (in units of 1/m_1) where state (n_r, kappa)
    crosses eps = -1: i.e. Delta_theta(eps = -1; R_crit) = -n_r * pi!"""
    target = -n_r * math.pi
    f = lambda lr: prufer_mismatch(-1.0, kappa, math.exp(lr), z_alpha, profile, running_m1_gev=running_m1_gev) - target
    # At very large R (V0 = -za/R > -2 => R > 1.5*za), 0 states dived => Delta_theta(-1) > 0 >= target
    lr_hi = math.log(2.5 * z_alpha + 4.0)
    lr_lo = math.log(1e-3)
    # Narrow bracket safely
    while f(lr_lo) > 0.0:
        lr_lo -= 2.0
    return math.exp(brentq(f, lr_lo, lr_hi, xtol=1e-11))


@dataclass
class DiracEigenstate:
    n_r: int
    kappa: int
    label: str
    eps_over_m1: float
    e_bind_gev: float
    r_mean_over_R: float
    r_rms_m: float
    frac_inside_core: float
    prob_outside_core: float


def orbital_label(n_r: int, kappa: int) -> str:
    l = kappa if kappa > 0 else -kappa - 1
    j2 = 2 * abs(kappa) - 1
    n_prin = n_r + l + 1
    ch = "spdfghiklmno"[l] if l < 12 else f"[{l}]"
    return f"{n_prin}{ch}_{{{j2}/2}}"


def reconstruct_moments(
    eps: float, kappa: int, R: float, z_alpha: float, profile: str = "ball",
    alpha_s: float = 0.0, m_s_over_m1: float = 0.0,
    running_m1_gev: float | None = None,
    extra_v_fn: Callable[[float], float] | None = None,
):
    """Reconstruct normalized radial probability density G^2 + F^2 = rho^2 via
    the exact log-amplitude equation d(ln rho)/dr = -(kappa/r) cos(2 theta) + (1 + V_S) sin(2 theta)."""
    l_g = kappa if kappa > 0 else -kappa - 1
    r_min = min(1e-5 * R, 1e-5)
    lam = math.sqrt(max(1.0 - eps * eps, 1e-24))
    v_at_R = v_vec_dimless(R, R, z_alpha, profile, running_m1_gev) + (extra_v_fn(R) if extra_v_fn else 0.0)
    v_at_0 = v_vec_dimless(r_min, R, z_alpha, profile, running_m1_gev) + (extra_v_fn(r_min) if extra_v_fn else 0.0)
    if (eps - 1.0) < v_at_R and (eps - 1.0) > v_at_0:
        # Match near classical turning point inside the core to avoid growing-mode contamination
        u_est = math.sqrt(max(0.02, min(0.95, (eps - 1.0 - v_at_0) / max(v_at_R - v_at_0, 1e-12))))
        r_match = u_est * R
    else:
        r_match = max(R, min(2.0 * R, 1.5 / max(lam, 0.1)))
    r_max = max(R, r_match) + 28.0 / lam

    def v_tot(r: float) -> float:
        v = v_vec_dimless(r, R, z_alpha, profile, running_m1_gev)
        if extra_v_fn is not None:
            v += extra_v_fn(r)
        return v

    def ode_both(r: float, y: np.ndarray) -> np.ndarray:
        th, lnr = y
        vv = v_tot(r)
        vs = v_scal_dimless(r, R, alpha_s, m_s_over_m1)
        t2 = 2.0 * th
        s2, c2 = math.sin(t2), math.cos(t2)
        dth = (kappa / r) * s2 - (eps - vv) + (1.0 + vs) * c2
        dlnr = -(kappa / r) * c2 + (1.0 + vs) * s2
        return np.array([dth, dlnr])

    v0 = v_tot(r_min)
    vs0 = v_scal_dimless(r_min, R, alpha_s, m_s_over_m1)
    if kappa < 0:
        th0 = math.atan2(-(eps - 1.0 - vs0 - v0) * r_min / (2 * l_g + 3), 1.0)
    else:
        th0 = math.atan2(1.0, (eps + 1.0 + vs0 - v0) * r_min / (2 * kappa + 1))
    th_inf = -0.5 * math.acos(max(-1.0, min(1.0, eps)))

    sol_out = solve_ivp(ode_both, (r_min, r_match), np.array([th0, 0.0]), method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)
    sol_in = solve_ivp(ode_both, (r_max, r_match), np.array([th_inf, 0.0]), method="DOP853", rtol=1e-10, atol=1e-12, dense_output=True)

    r1 = np.geomspace(r_min, r_match, 450)
    r2 = np.geomspace(r_match, r_max, 550)[1:]
    lnr1 = sol_out.sol(r1)[1] - sol_out.y[1, -1]
    lnr2 = sol_in.sol(r2)[1] - sol_in.y[1, -1]
    r_all = np.concatenate([r1, r2])
    lnr_all = np.concatenate([lnr1, lnr2])
    lnr_all -= np.max(lnr_all)
    prob = np.exp(2.0 * lnr_all)
    norm = float(np.trapezoid(prob, r_all))
    prob /= norm
    r_mean = float(np.trapezoid(r_all * prob, r_all))
    r_rms = math.sqrt(float(np.trapezoid((r_all ** 2) * prob, r_all)))
    mask_c = r_all <= R
    mask_ext = r_all >= R
    frac_core = float(np.trapezoid(prob[mask_c], r_all[mask_c])) if np.any(mask_c) else 0.0
    prob_ext = float(np.trapezoid(prob[mask_ext], r_all[mask_ext])) if np.any(mask_ext) else 0.0
    return r_all, prob, r_mean, r_rms, frac_core, prob_ext


def solve_dirac_eigenstate(
    n_r: int, kappa: int, R: float, z_alpha: float, m1_gev: float = 1500.0,
    profile: str = "ball", alpha_s: float = 0.0, m_s_over_m1: float = 0.0,
    running: bool = False, extra_v_fn: Callable[[float], float] | None = None,
) -> DiracEigenstate | None:
    run_m1 = m1_gev if running else None
    target = -n_r * math.pi
    f = lambda e: prufer_mismatch(e, kappa, R, z_alpha, profile, alpha_s, m_s_over_m1, run_m1, extra_v_fn) - target

    e_lo = -1.0 + 1e-10
    if f(e_lo) < 0.0:
        return None  # Already dived below -m_1
    e_hi = 0.998
    for cand in (0.998, 0.9998, 0.99998):
        e_hi = cand
        if f(e_hi) <= 0.0:
            break
    else:
        return None  # Unbound above +m_1 (within 30 MeV threshold)
    eps_root = brentq(f, e_lo, e_hi, xtol=1e-11)
    _, _, r_mean, r_rms, frac_core, prob_ext = reconstruct_moments(
        eps_root, kappa, R, z_alpha, profile, alpha_s, m_s_over_m1, run_m1, extra_v_fn
    )
    lam_c1_m = HBAR_C_GEV_M / m1_gev
    return DiracEigenstate(
        n_r=n_r, kappa=kappa, label=orbital_label(n_r, kappa),
        eps_over_m1=eps_root, e_bind_gev=(1.0 - eps_root) * m1_gev,
        r_mean_over_R=r_mean / R, r_rms_m=r_rms * lam_c1_m,
        frac_inside_core=frac_core,
        prob_outside_core=prob_ext,
    )


# ---------------------------------------------------------------------------
# 2. Benchmark against Godunov, Machet & Vysotsky (2017) Table I
# ---------------------------------------------------------------------------

def verify_godunov_2017_benchmark() -> list[dict]:
    R_test = 0.031
    rows = []
    for Z, eps_pub in [(160, -0.296), (170, -0.664), (175, -0.883), (177, -0.978)]:
        st = solve_dirac_eigenstate(0, -1, R_test, Z * ALPHA_E, m1_gev=0.000511, profile="shell")
        eps_num = st.eps_over_m1 if st else float("nan")
        rows.append({
            "Z": Z, "eps_published": eps_pub,
            "eps_computed": round(eps_num, 6),
            "abs_diff": round(abs(eps_num - eps_pub), 6),
        })
    z_crit = brentq(
        lambda z: find_critical_core_radius(0, -1, z * ALPHA_E, profile="shell") - R_test,
        175.0, 180.0, xtol=1e-7
    )
    rows.append({"Z_crit_mR_0.031_computed": round(z_crit, 5), "published_interval": "[177, 178]"})
    return rows


# ---------------------------------------------------------------------------
# 3. Fully vectorized NumPy Momentum-Space Salpeter-Breit & Full Salpeter RPA
# ---------------------------------------------------------------------------

def solve_salpeter_s_wave_vectorized(
    m1_gev: float, m2_gev: float, R_inv_gev: float,
    z_alpha: float = ALPHA_G, include_breit: bool = True,
    n_p: int = 96, n_z: int = 40,
) -> dict:
    """Exact analytic spin-projected + NumPy-vectorized momentum-space solver for
    No-Pair Salpeter-Breit and Full Salpeter RPA in J^P = 0^- (^1S_0) and 1^- (^3S_1)
    with Schiff-Goebel exponential core form factor F_1 F_2 = 1 / (1 + q^2 R^2)."""
    p_scale = max(m1_gev, 1.0 / R_inv_gev)
    tx, tw = roots_legendre(n_p)
    p = p_scale * (1.0 + tx) / (1.0 - tx)
    wp = p_scale * 2.0 / ((1.0 - tx) ** 2) * tw
    zx, zw = roots_legendre(n_z)

    e1 = np.sqrt(p * p + m1_gev * m1_gev)
    e2 = np.sqrt(p * p + m2_gev * m2_gev)
    c1 = np.sqrt((e1 + m1_gev) / (2.0 * e1))
    s1 = np.sqrt((e1 - m1_gev) / (2.0 * e1))
    c2 = np.sqrt((e2 + m2_gev) / (2.0 * e2))
    s2 = np.sqrt((e2 - m2_gev) / (2.0 * e2))

    # Build 16x16 matrices once and broadcast over (n_p, n_p) for each z!
    I2 = np.eye(2)
    Z2 = np.zeros((2, 2))
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    sy_i = np.array([[0.0, -1.0], [1.0, 0.0]])  # -i * sy is real! Use complex128 cleanly
    sx_c = sx.astype(np.complex128)
    sy_c = np.array([[0.0, -1.0j], [1.0j, 0.0]])
    sz_c = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    Z2_c = np.zeros((2, 2), dtype=np.complex128)
    alpha = [np.block([[Z2_c, s], [s, Z2_c]]) for s in (sx_c, sy_c, sz_c)]
    a1_dot_a2 = sum(np.kron(alpha[i], alpha[i]) for i in range(3))

    chi_u = np.array([1.0, 0.0], dtype=np.complex128)
    chi_d = np.array([0.0, 1.0], dtype=np.complex128)

    def make_states_along_dir(nx: float, ny: float, nz_val: float):
        # Returns arrays of shape (n_p, 16) for ^1S_0 (pp, mm) and ^3S_1 (m=-1,0,+1 pp)
        sn = nx * sx_c + ny * sy_c + nz_val * sz_c
        sn_u = sn @ chi_u
        sn_d = sn @ chi_d
        # u1(p): (c1 chi, s1 sn chi), w1(p): (-s1 sn chi, c1 chi)
        u1_u = np.hstack([c1[:, None] * chi_u[None, :], s1[:, None] * sn_u[None, :]])
        u1_d = np.hstack([c1[:, None] * chi_d[None, :], s1[:, None] * sn_d[None, :]])
        w1_u = np.hstack([-s1[:, None] * sn_u[None, :], c1[:, None] * chi_u[None, :]])
        w1_d = np.hstack([-s1[:, None] * sn_d[None, :], c1[:, None] * chi_d[None, :]])

        u2_u = np.hstack([c2[:, None] * chi_u[None, :], -s2[:, None] * sn_u[None, :]])
        u2_d = np.hstack([c2[:, None] * chi_d[None, :], -s2[:, None] * sn_d[None, :]])
        w2_u = np.hstack([s2[:, None] * sn_u[None, :], c2[:, None] * chi_u[None, :]])
        w2_d = np.hstack([s2[:, None] * sn_d[None, :], c2[:, None] * chi_d[None, :]])

        # Tensor products (n_p, 16) via einsum('pi,pj->pij').reshape(n_p, 16)
        kp = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(n_p, 16)
        rt2 = math.sqrt(2.0)
        sing_pp = (kp(u1_u, u2_d) - kp(u1_d, u2_u)) / rt2
        sing_mm = (kp(w1_u, w2_d) - kp(w1_d, w2_u)) / rt2
        trip_pp = [
            kp(u1_u, u2_u),
            (kp(u1_u, u2_d) + kp(u1_d, u2_u)) / rt2,
            kp(u1_d, u2_d),
        ]
        return sing_pp, sing_mm, trip_pp

    p_sing_pp, p_sing_mm, p_trip_pp = make_states_along_dir(0.0, 0.0, 1.0)
    # Precompute Breit action on p-bra states: p_sing_pp_a1a2 = p_sing_pp.conj() @ a1_dot_a2
    p_spp_conj = p_sing_pp.conj()
    p_spp_a1a2 = p_spp_conj @ a1_dot_a2
    p_tpp_conj = [t.conj() for t in p_trip_pp]
    p_tpp_a1a2 = [t.conj() @ a1_dot_a2 for t in p_trip_pp]

    # Precompute alpha_1_i x alpha_2_j basis for q_hat contraction:
    # (a1 . q_hat)(a2 . q_hat) = sum_{i,j} qh_i qh_j (alpha1_i x alpha2_j)
    a12_ij = [[np.kron(alpha[i], alpha[j]) for j in range(3)] for i in range(3)]
    p_spp_aij = [[p_spp_conj @ a12_ij[i][j] for j in range(3)] for i in range(3)]
    p_tpp_aij = [[[tc @ a12_ij[i][j] for j in range(3)] for i in range(3)] for tc in p_tpp_conj]

    V_pp = np.zeros((n_p, n_p))
    V_pm = np.zeros((n_p, n_p))
    V_trip = np.zeros((n_p, n_p))

    P2 = p[:, None] ** 2
    K2 = p[None, :] ** 2
    PK = p[:, None] * p[None, :]

    for iz, z in enumerate(zx):
        wz = zw[iz]
        st = math.sqrt(max(1.0 - z * z, 0.0))
        q2 = P2 + K2 - 2.0 * z * PK
        q2_safe = np.maximum(q2, 1e-24)
        v_coul = -4.0 * math.pi * z_alpha / (q2_safe * (1.0 + q2_safe * (R_inv_gev ** 2)))

        # Azimuthal average over phi = 0, pi/2 (since x^2 + y^2 averaged over 0, pi/2 is exact for m-summed S-wave!)
        for phi in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            w_ang = 0.25 * wz
            kx_u, ky_u = st * math.cos(phi), st * math.sin(phi)
            k_sing_pp, k_sing_mm, k_trip_pp = make_states_along_dir(kx_u, ky_u, float(z))

            c_pp = (p_spp_conj @ k_sing_pp.T).real
            c_pm = (p_spp_conj @ k_sing_mm.T).real
            t_pp = sum((p_tpp_conj[m] @ k_trip_pp[m].T).real for m in range(3)) / 3.0

            if not include_breit:
                V_pp += w_ang * v_coul * c_pp
                V_pm += w_ang * v_coul * c_pm
                V_trip += w_ang * v_coul * t_pp
            else:
                inv_q = 1.0 / np.sqrt(q2_safe)
                qh = [
                    (-p[None, :] * kx_u) * inv_q,
                    (-p[None, :] * ky_u) * inv_q,
                    (p[:, None] - p[None, :] * z) * inv_q,
                ]
                b_pp = (p_spp_a1a2 @ k_sing_pp.T).real
                b_pm = (p_spp_a1a2 @ k_sing_mm.T).real
                b_tr = sum((p_tpp_a1a2[m] @ k_trip_pp[m].T).real for m in range(3)) / 3.0
                for i in range(3):
                    for j in range(3):
                        qij = qh[i] * qh[j]
                        b_pp -= qij * (p_spp_aij[i][j] @ k_sing_pp.T).real
                        b_pm -= qij * (p_spp_aij[i][j] @ k_sing_mm.T).real
                        b_tr -= qij * (sum((p_tpp_aij[m][i][j] @ k_trip_pp[m].T).real for m in range(3)) / 3.0)
                V_pp += w_ang * v_coul * (c_pp - b_pp)
                V_pm += w_ang * v_coul * (c_pm - b_pm)
                V_trip += w_ang * v_coul * (t_pp - b_tr)

    msq = np.sqrt(wp) * p / (2.0 * math.pi)
    W = np.outer(msq, msq)
    e_sum = e1 + e2
    A_s = np.diag(e_sum) + 0.5 * W * (V_pp + V_pp.T)
    B_s = 0.5 * W * (V_pm + V_pm.T)
    A_t = np.diag(e_sum) + 0.5 * W * (V_trip + V_trip.T)

    ev_s = eigh(A_s, eigvals_only=True)
    ev_t = eigh(A_t, eigvals_only=True)

    rpa = np.block([[A_s, B_s], [-B_s, -A_s]])
    ev_rpa = eigvals(rpa)
    max_im = float(np.max(np.abs(ev_rpa.imag)))
    pos_re = np.sort(ev_rpa[ev_rpa.real > 0].real)
    m0_rpa = float(pos_re[0]) if max_im < 1e-3 and len(pos_re) > 0 else float("nan")

    thresh = m1_gev + m2_gev
    return {
        "R_over_lambda_c1": round(R_inv_gev * m1_gev, 3),
        "include_breit": include_breit,
        "M_1S0_nopair_GeV": round(float(ev_s[0]), 3),
        "E_bind_1S0_nopair_GeV": round(thresh - float(ev_s[0]), 3),
        "E_bind_2S0_nopair_GeV": round(thresh - float(ev_s[1]), 3),
        "M_3S1_nopair_GeV": round(float(ev_t[0]), 3),
        "E_bind_3S1_nopair_GeV": round(thresh - float(ev_t[0]), 3),
        "hyperfine_3S1_minus_1S0_GeV": round(float(ev_t[0] - ev_s[0]), 3),
        "M_1S0_full_salpeter_GeV": round(m0_rpa, 3) if not math.isnan(m0_rpa) else "TACHYONIC",
        "E_bind_1S0_full_salpeter_GeV": round(thresh - m0_rpa, 3) if not math.isnan(m0_rpa) else "TACHYONIC",
        "salpeter_max_imag_GeV": round(max_im, 5),
    }


# ---------------------------------------------------------------------------
# 4. Self-consistent spherical Dirac-Hartree multi-magtron atoms (Z_m = 2, 6)
# ---------------------------------------------------------------------------

def solve_multimagtron_dhf_spherical(
    Z_m: int, N_magtrons: int, R: float, m1_gev: float = 1500.0,
    profile: str = "ball", include_slater_exchange: bool = True,
    max_iter: int = 18, mix: float = 0.40,
) -> dict:
    """Self-consistent spherical Dirac-Hartree-Slater (with Fermi-Amaldi self-interaction
    clamp) for a magnucleus +Z_m with N_magtrons bound magtrons, returning orbital
    eigenvalues, exterior probabilities, total energy, and remaining dived vacant orbitals."""
    r_min_g = min(1e-4 * R, 1e-4)
    r_max_g = max(10.0 * R, 50.0)
    n_g = 600
    r_grid = np.geomspace(r_min_g, r_max_g, n_g)
    lnr0 = math.log(r_min_g)
    inv_dlnr = (n_g - 1) / math.log(r_max_g / r_min_g)
    shells = [(0, -1), (0, -2), (0, +1), (1, -1), (0, -3), (0, +2)]

    rho_tot = np.zeros_like(r_grid)
    if N_magtrons > 0:
        rho_tot = (r_grid ** 2) * np.exp(-((r_grid / (0.35 * R)) ** 2))
        rho_tot *= N_magtrons / float(np.trapezoid(rho_tot, r_grid))

    def build_v_scf(rho_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, Callable[[float], float]]:
        if N_magtrons <= 0:
            z_arr = np.zeros_like(r_grid)
            return z_arr, z_arr, lambda _r: 0.0
        q_enc = np.zeros_like(r_grid)
        q_enc[1:] = np.cumsum(0.5 * (rho_arr[:-1] + rho_arr[1:]) * np.diff(r_grid))
        ext_int = np.zeros_like(r_grid)
        ig = rho_arr / r_grid
        ext_int[:-1] = np.cumsum(0.5 * (ig[:-1] + ig[1:])[::-1] * np.diff(r_grid)[::-1])[::-1]
        v_hartree_full = ALPHA_G * (q_enc / r_grid + ext_int)
        scale_fa = (N_magtrons - 1.0) / N_magtrons
        if N_magtrons == 1:
            v_eff = np.zeros_like(r_grid)
            return v_eff, v_eff, lambda _r: 0.0
        if include_slater_exchange:
            rho_3d = np.maximum(rho_arr / (4.0 * math.pi * (r_grid ** 2)), 1e-30)
            v_x = -ALPHA_G * ((3.0 * rho_3d / math.pi) ** (1.0 / 3.0))
            a_v = v_hartree_full + v_x
            b_v = scale_fa * v_hartree_full
            v_eff = 0.5 * (a_v + b_v + np.sqrt((a_v - b_v) ** 2 + 1e-6))
        else:
            v_eff = scale_fa * v_hartree_full
        dlnr = math.log(r_max_g / r_min_g) / (n_g - 1)
        ln_r_grid = lnr0 + dlnr * np.arange(n_g)
        cs = CubicSpline(ln_r_grid, v_eff, bc_type="natural")
        c3_l = cs.c[0].tolist()
        c2_l = cs.c[1].tolist()
        c1_l = cs.c[2].tolist()
        c0_l = cs.c[3].tolist()
        v0_val = float(v_eff[0])
        vend_val = float(v_eff[-1])
        v_end_q = (N_magtrons - 1.0) * ALPHA_G

        def v_fn(rv: float) -> float:
            if rv <= r_min_g:
                return v0_val
            if rv >= r_max_g:
                return v_end_q / rv
            dx = math.log(rv) - lnr0
            idx = int(dx * inv_dlnr)
            if idx >= n_g - 1:
                return vend_val
            s = dx - idx * dlnr
            return ((c3_l[idx] * s + c2_l[idx]) * s + c1_l[idx]) * s + c0_l[idx]

        return v_eff, scale_fa * v_hartree_full, v_fn

    occ_shells = []
    v_eff_arr = np.zeros_like(r_grid)
    v_fn_final: Callable[[float], float] = lambda _r: 0.0

    if N_magtrons > 0:
        for it in range(max_iter):
            v_eff_arr, _, v_fn = build_v_scf(rho_tot)
            v_fn_final = v_fn
            found = []
            for nr, kap in shells:
                st = solve_dirac_eigenstate(
                    nr, kap, R, Z_m * ALPHA_G, m1_gev=m1_gev,
                    profile=profile, extra_v_fn=v_fn,
                )
                if st is not None:
                    r_rec, prob_rec, _, _, _, _ = reconstruct_moments(
                        st.eps_over_m1, kap, R, Z_m * ALPHA_G, profile, extra_v_fn=v_fn
                    )
                    p_interp = np.interp(r_grid, r_rec, prob_rec, left=0.0, right=0.0)
                    nrm = float(np.trapezoid(p_interp, r_grid))
                    if nrm > 0:
                        p_interp /= nrm
                    found.append((st, p_interp))

            found.sort(key=lambda x: x[0].eps_over_m1)
            rem = N_magtrons
            rho_new = np.zeros_like(r_grid)
            occ_shells = []
            for st, p_int in found:
                if rem <= 0:
                    break
                occ = min(rem, 2 * abs(st.kappa))
                rem -= occ
                rho_new += occ * p_int
                occ_shells.append({
                    "label": st.label,
                    "occ": occ,
                    "eps_over_m1": round(st.eps_over_m1, 6),
                    "e_bind_onebody_gev": round(st.e_bind_gev, 2),
                    "r_mean_over_R": round(st.r_mean_over_R, 4),
                    "prob_outside_core": float(f"{st.prob_outside_core:.4e}"),
                })
            if rem > 0:
                dived_1s = count_dived_states(-1, R, Z_m * ALPHA_G, profile=profile, extra_v_fn=v_fn)
                return {
                    "Z_m": Z_m, "N_magtrons": N_magtrons, "R_over_lambda_c1": R,
                    "status": "SUPERCRITICAL_DIVED", "dived_kappa_m1_states": dived_1s,
                }

            if N_magtrons <= 1:
                rho_tot = rho_new
                v_eff_arr, _, v_fn_final = build_v_scf(rho_tot)
                break
            diff = float(np.trapezoid(np.abs(rho_new - rho_tot), r_grid)) / N_magtrons
            rho_tot = (1.0 - mix) * rho_tot + mix * rho_new
            if diff < 2e-5 and it >= 4:
                v_eff_arr, _, v_fn_final = build_v_scf(rho_tot)
                break

    # Count any remaining dived states in the self-consistent field
    dived_in_scf = sum(
        count_dived_states(kap, R, Z_m * ALPHA_G, profile=profile, extra_v_fn=v_fn_final) * (2 * abs(kap))
        for kap in (-1, -2, +1, -3, +2)
    )

    e_sum_orb = sum(s["occ"] * s["eps_over_m1"] * m1_gev for s in occ_shells)
    # Subtract double-counted electrostatic + Slater potential energy:
    # E_tot = sum_i occ_i eps_i - int rho * (1/2 V_H_sic + 1/4 V_x) dr; with clamped V_eff ~ V_H_sic, 0.5 * int rho * V_eff dr
    e_double_count = 0.5 * float(np.trapezoid(rho_tot * v_eff_arr, r_grid)) * m1_gev if N_magtrons > 1 else 0.0
    e_magtrons_total = e_sum_orb - e_double_count
    e_atom_bind_total = N_magtrons * m1_gev - e_magtrons_total
    return {
        "Z_m": Z_m,
        "N_magtrons": N_magtrons,
        "R_over_lambda_c1": R,
        "R_meters": float(f"{R * HBAR_C_GEV_M / m1_gev:.4e}"),
        "include_slater_exchange": include_slater_exchange,
        "status": "CONVERGED_SUBCRITICAL" if dived_in_scf == 0 else "CONVERGED_WITH_DIVED_CORE",
        "dived_fermion_states_in_scf": dived_in_scf,
        "total_magtron_energy_GeV": round(e_magtrons_total, 2),
        "total_binding_energy_GeV": round(e_atom_bind_total, 2),
        "shells": occ_shells,
    }


def run_all_calculations() -> dict:
    m1 = 1500.0
    m2 = 10000.0
    lam_c1_m = HBAR_C_GEV_M / m1

    results: dict = {
        "constants": {
            "alpha_e_inv": ALPHA_E_INV,
            "alpha_g": round(ALPHA_G, 6),
            "m1_GeV": m1,
            "m2_GeV": m2,
            "lambda_c1_meters": lam_c1_m,
        }
    }

    # 1. Godunov et al. (2017) Table I benchmark
    results["godunov_2017_benchmark"] = verify_godunov_2017_benchmark()

    # 2. Critical core radii R_crit(Z_m) across Z_m = 1, 2, 6, 12 and core profiles
    crit_table = []
    for zm in (1, 2, 6, 12):
        za = zm * ALPHA_G
        row: dict = {"Z_m": zm, "Z_m_alpha_g": round(za, 4)}
        for prof in ("shell", "ball", "exp"):
            rc = find_critical_core_radius(0, -1, za, profile=prof)
            row[f"R_crit_1s_{prof}_over_lam_c1"] = round(rc, 5)
            row[f"R_crit_1s_{prof}_meters"] = float(f"{rc * lam_c1_m:.4e}")
        rc_run = find_critical_core_radius(0, -1, za, profile="ball", running_m1_gev=m1)
        row["R_crit_1s_ball_running_over_lam_c1"] = round(rc_run, 5)
        if zm == 1:
            row["R_crit_2p3_2_ball"] = round(find_critical_core_radius(0, -2, za, profile="ball"), 5)
            row["R_crit_2p1_2_ball"] = round(find_critical_core_radius(0, +1, za, profile="ball"), 5)
            row["R_crit_2s1_2_ball"] = round(find_critical_core_radius(1, -1, za, profile="ball"), 5)
        crit_table.append(row)
    results["critical_core_radii"] = crit_table

    # 3. Campbell's stipulated diameter d = 3e-19 m (R = 1.5e-19 m => R / lambda_c1 = 1.1402)
    R_campbell = 1.5e-19 / lam_c1_m
    total_dived_fermion_states = 0
    dived_by_kappa = {}
    for kap in list(range(-1, -35, -1)) + list(range(1, 35)):
        nd = count_dived_states(kap, R_campbell, ALPHA_G, profile="ball", running_m1_gev=m1)
        if nd > 0:
            dived_by_kappa[str(kap)] = nd
            total_dived_fermion_states += nd * (2 * abs(kap))
    results["campbell_radius_test"] = {
        "R_meters": 1.5e-19,
        "R_over_lambda_c1": round(R_campbell, 4),
        "dived_radial_counts_by_kappa": dived_by_kappa,
        "total_dived_fermion_states_with_degeneracy": total_dived_fermion_states,
    }

    # 4. Subcritical magnetic hydrogen (Z_m = 1) Dirac spectra across R / lambda_c1
    spectra_by_R = []
    for R_dim in (26.0, 30.0, 40.0, 60.0, 100.0):
        levels = []
        for nr, kap in [(0, -1), (0, -2), (0, +1), (1, -1), (0, -3), (0, +2)]:
            st = solve_dirac_eigenstate(nr, kap, R_dim, ALPHA_G, m1_gev=m1, profile="ball", running=False)
            if st is not None:
                levels.append({
                    "label": st.label,
                    "eps_over_m1": round(st.eps_over_m1, 8),
                    "e_bind_gev": round(st.e_bind_gev, 2),
                    "r_mean_over_R": round(st.r_mean_over_R, 4),
                    "r_rms_m": float(f"{st.r_rms_m:.4e}"),
                    "prob_outside_core": float(f"{st.prob_outside_core:.4e}"),
                })
        spectra_by_R.append({
            "profile": "ball",
            "R_over_lambda_c1": R_dim,
            "R_meters": float(f"{R_dim * lam_c1_m:.4e}"),
            "levels": levels,
        })
    for R_sh in (17.5, 20.0, 30.0, 100.0):
        levels_sh = []
        for nr, kap in [(0, -1), (0, -2), (0, +1), (1, -1)]:
            st = solve_dirac_eigenstate(nr, kap, R_sh, ALPHA_G, m1_gev=m1, profile="shell", running=False)
            if st is not None:
                levels_sh.append({
                    "label": st.label,
                    "eps_over_m1": round(st.eps_over_m1, 8),
                    "e_bind_gev": round(st.e_bind_gev, 2),
                    "r_mean_over_R": round(st.r_mean_over_R, 4),
                    "prob_outside_core": float(f"{st.prob_outside_core:.4e}"),
                })
        spectra_by_R.append({
            "profile": "shell",
            "R_over_lambda_c1": R_sh,
            "R_meters": float(f"{R_sh * lam_c1_m:.4e}"),
            "levels": levels_sh,
        })
    results["maghydrogen_subcritical_spectra"] = spectra_by_R

    # 5. Test 2014 OA Lorentz-scalar Higgs binding hypothesis
    m_h_ratio = 125.25 / m1
    a_s_fit = brentq(
        lambda a_s: solve_dirac_eigenstate(
            0, -1, R_campbell, z_alpha=0.0, m1_gev=m1,
            profile="ball", alpha_s=a_s, m_s_over_m1=m_h_ratio,
        ).e_bind_gev - 300.0,
        0.5, 25.0, xtol=1e-6
    )
    st_s = solve_dirac_eigenstate(
        0, -1, R_campbell, z_alpha=0.0, m1_gev=m1,
        profile="ball", alpha_s=a_s_fit, m_s_over_m1=m_h_ratio,
    )
    dived_restored = count_dived_states(
        -1, R_campbell, ALPHA_G, profile="ball",
        alpha_s=a_s_fit, m_s_over_m1=m_h_ratio, running_m1_gev=m1,
    )
    results["oa_2014_scalar_higgs_test"] = {
        "hypothetical_zero_magnetic_alpha_S_for_300GeV": round(a_s_fit, 5),
        "hypothetical_2_r_rms_meters": float(f"{2.0 * st_s.r_rms_m:.4e}"),
        "with_physical_magnetic_coupling_restored_dived_kappa_m1_states": dived_restored,
    }

    # 6. Two-body No-Pair Salpeter-Breit & Full Salpeter RPA (exp core, m1=1.5 TeV, m2=10 TeV)
    salpeter_rows = []
    for R_dim in (14.0, 18.0, 22.0, 30.0, 45.0):
        R_inv = R_dim / m1
        c_only = solve_salpeter_s_wave_vectorized(m1, m2, R_inv, include_breit=False)
        c_breit = solve_salpeter_s_wave_vectorized(m1, m2, R_inv, include_breit=True)
        # Compare 1-body Dirac with identical exp profile at same R_dim
        st_1b = solve_dirac_eigenstate(0, -1, R_dim, ALPHA_G, m1_gev=m1, profile="exp")
        salpeter_rows.append({
            "R_over_lambda_c1": R_dim,
            "dirac_1body_E_bind_GeV": round(st_1b.e_bind_gev, 3) if st_1b else "DIVED",
            "coulomb_only": c_only,
            "coulomb_plus_breit": c_breit,
        })
    results["two_body_salpeter"] = salpeter_rows

    # 7. Multi-magtron spherical Dirac-Hartree-Slater screening & neutralization cascade
    rc2 = find_critical_core_radius(0, -1, 2 * ALPHA_G, profile="ball")
    rc6 = find_critical_core_radius(0, -1, 6 * ALPHA_G, profile="ball")
    dhf_list = [
        solve_multimagtron_dhf_spherical(2, 2, round(rc2 * 1.10, 2), m1_gev=m1, profile="ball"),
        solve_multimagtron_dhf_spherical(6, 6, round(rc6 * 1.10, 2), m1_gev=m1, profile="ball"),
        solve_multimagtron_dhf_spherical(6, 6, round(rc6 * 1.10, 2), m1_gev=m1, profile="shell"),
    ]
    # Supercritical neutralization cascade for Z_m = 6 at R = 100 lambda_c1 (< R_crit(6, ball)) and R = 60 lambda_c1
    cascade_z6_r100 = [
        solve_multimagtron_dhf_spherical(6, n_m, 100.0, m1_gev=m1, profile="ball")
        for n_m in range(0, 7)
    ]
    cascade_z6_r60 = [
        solve_multimagtron_dhf_spherical(6, n_m, 60.0, m1_gev=m1, profile="ball")
        for n_m in range(0, 7)
    ]
    results["multimagtron_dhf"] = dhf_list
    results["supercritical_neutralization_cascade"] = {
        "Z6_ball_R100": cascade_z6_r100,
        "Z6_ball_R60": cascade_z6_r60,
    }

    return results


if __name__ == "__main__":
    out = run_all_calculations()
    out_path = Path(__file__).resolve().parent.parent / "results" / "dirac_salpeter_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print("Godunov benchmark:", json.dumps(out["godunov_2017_benchmark"]))
    print("Critical core radii:", json.dumps(out["critical_core_radii"], indent=2))
    print("Campbell radius test:", json.dumps(out["campbell_radius_test"]))
    print("OA 2014 scalar test:", json.dumps(out["oa_2014_scalar_higgs_test"]))
    print("Salpeter summary:")
    for r in out["two_body_salpeter"]:
        print(" ", r["R_over_lambda_c1"], "1b=", r["dirac_1body_E_bind_GeV"],
              "NP_C=", r["coulomb_only"]["E_bind_1S0_nopair_GeV"],
              "NP_CB=", r["coulomb_plus_breit"]["E_bind_1S0_nopair_GeV"],
              "RPA_CB=", r["coulomb_plus_breit"]["E_bind_1S0_full_salpeter_GeV"],
              "HF=", r["coulomb_plus_breit"]["hyperfine_3S1_minus_1S0_GeV"])
    print("Multi-magtron DHF:")
    print(json.dumps(out["multimagtron_dhf"], indent=2))
