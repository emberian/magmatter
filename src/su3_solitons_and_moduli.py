"""Classical embedded SU(3) monopoles and scalar Taub-NUT quantization.

Natural units. The outer driver writes only the requested JSON destination.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq, root
from scipy.linalg import eigh
from scipy.special import eval_genlaguerre, roots_genlaguerre

ALPHA = 1 / 137.035999084
G = np.sqrt(4 * np.pi * ALPHA)
M1, M2 = 1500.0, 10000.0
MU = M1 * M2 / (M1 + M2)
R0 = 1 / (2 * ALPHA * MU)
SCALE = 1 / (MU * R0**2)
ETA = (0.0, 0.1, 0.3, 0.5, 1.0, 2.0, 4.0)


def write_data(destination, data):
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder) / "result.json"
        staged.write_text(encoded)
        staged.replace(destination)


def vacuum(ratio):
    return np.array([0.0, 1.0, 1.0 + ratio]) - (2.0 + ratio) / 3.0


def gapped_couplings(s, eta, eta_theta=0.0):
    """Couplings and exact Cartan scalar eigenmodes in units of m_W1."""
    v2 = float(2.0 * (s @ s))
    v = np.sqrt(v2)
    c3 = float(np.sum(s**3))
    pi_delta = float((s[1] - s[0]) * (s[2] - s[1]) * (s[2] - s[0]))
    tr_vec = s / v
    tt_vec = np.array([s[1] - s[2], s[2] - s[0], s[0] - s[1]]) / (np.sqrt(3.0) * v)
    g3_r = 3.0 * c3 / v
    g3_t = -np.sqrt(3.0) * pi_delta / v
    lam = eta**2 / (2.0 * v2)
    zeta = (eta_theta / g3_t) ** 2 if eta_theta else 0.0
    m2 = np.array(
        [
            [eta**2 + zeta * g3_r**2, zeta * g3_r * g3_t],
            [zeta * g3_r * g3_t, zeta * g3_t**2],
        ]
    )
    evals, evecs = np.linalg.eigh(m2)
    mus = np.sqrt(np.maximum(0.0, evals))
    cartan_modes = [
        evecs[0, k] * tr_vec + evecs[1, k] * tt_vec for k in range(2)
    ]
    return dict(
        v2=v2,
        c3=c3,
        lam=lam,
        zeta=zeta,
        mu_minus=float(mus[0]),
        mu_plus=float(mus[1]),
        sin2_alpha=float(g3_t**2 / (g3_r**2 + g3_t**2)),
        cartan_modes=cartan_modes,
    )


def verify_gapped_identities():
    """Verify the 3x3 cubic trace identity and Cartan Hessian symbolically/numerically."""
    rng = np.random.default_rng(314159)
    pauli = [
        np.array([[0, 1], [1, 0]], complex),
        np.array([[0, -1j], [1j, 0]], complex),
        np.array([[1, 0], [0, -1]], complex),
    ]
    max_i2_err = 0.0
    max_i3_err = 0.0
    for ratio in [1.0, 6.448517710461957]:
        s = vacuum(ratio)
        c3 = float(np.sum(s**3))
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            k_spec = 3 - i - j
            gap = s[j] - s[i]
            q0 = -np.sqrt(3.0) * s[k_spec] / gap
            t_perp = np.diag(
                [-1.0 / np.sqrt(3.0) if idx == k_spec else 0.5 / np.sqrt(3.0) for idx in range(3)]
            ).astype(complex)
            for _ in range(12):
                nvec = rng.normal(size=3)
                nvec /= np.linalg.norm(nvec)
                h_val = float(rng.uniform(0.0, 1.5))
                q_val = float(rng.uniform(-3.0, 3.0))
                su2_gen = sum(c * p for c, p in zip(nvec, pauli)) / 2.0
                t_rad = np.zeros((3, 3), complex)
                for a_idx, row_i in enumerate((i, j)):
                    for b_idx, col_j in enumerate((i, j)):
                        t_rad[row_i, col_j] = su2_gen[a_idx, b_idx]
                phi = gap * (h_val * t_rad + q_val * t_perp)
                tr2 = float(np.real(2.0 * np.trace(phi @ phi)))
                tr3 = float(np.real(np.trace(phi @ phi @ phi)))
                tr2_id = gap**2 * (h_val**2 + q_val**2)
                tr3_id = 0.25 * np.sqrt(3.0) * gap**3 * q_val * (h_val**2 - q_val**2 / 3.0)
                max_i2_err = max(max_i2_err, abs(tr2 - tr2_id))
                max_i3_err = max(max_i3_err, abs(tr3 - tr3_id))
            c3_id = 0.25 * np.sqrt(3.0) * gap**3 * q0 * (1.0 - q0**2 / 3.0)
            max_i3_err = max(max_i3_err, abs(c3 - c3_id))
    if max_i2_err > 1.0e-13 or max_i3_err > 1.0e-12:
        raise RuntimeError(f"cubic trace identity check failed: {max_i2_err=} {max_i3_err=}")
    return dict(max_two_tr_phi2_error=max_i2_err, max_tr_phi3_error=max_i3_err)


def radial(s, pair, eta, tol=2e-7, outer_factor=1.0, eta_theta=0.0):
    """r in inverse embedded W masses; fields in units of the eigenvalue gap."""
    i, j = pair
    gap = s[j] - s[i]
    q0 = -np.sqrt(3.0) * s[3 - i - j] / gap
    norm = np.hypot(1.0, q0)
    parallel = np.array([1.0, q0]) / norm
    tangent = np.array([-q0, 1.0]) / norm
    mass = eta / gap
    lam = mass**2 / (2 * norm**2)
    coup = gapped_couplings(s, eta, eta_theta) if eta_theta else None
    b3 = coup["zeta"] * gap**2 if coup else 0.0
    tau0 = 0.25 * np.sqrt(3.0) * q0 * (1.0 - q0**2 / 3.0)
    if coup:
        th = 0.5 * np.sqrt(3.0) * q0
        tq = 0.25 * np.sqrt(3.0) * (1.0 - q0**2)
        hess_hq = 2.0 * lam * np.outer([1.0, q0], [1.0, q0]) + b3 * np.outer(
            [th, tq], [th, tq]
        )
        kevals, kevecs = np.linalg.eigh(hess_hq)
        ksqrt = (kevecs * np.sqrt(np.maximum(0.0, kevals))) @ kevecs.T
        if not np.allclose(
            np.sqrt(np.maximum(0.0, kevals)),
            [coup["mu_minus"] / gap, coup["mu_plus"] / gap],
            rtol=1.0e-11,
            atol=1.0e-12,
        ):
            raise RuntimeError("1D BVP Hessian disagrees with 3x3 Cartan mass eigenvalues")
        min_decay = coup["mu_minus"] / gap
        left, right = 1.0e-3, outer_factor * max(
            350.0, 30.0 / min_decay if min_decay else 350.0
        )
    else:
        left, right = 1.0e-3, outer_factor * max(
            350.0, 30.0 / mass if mass else 350.0
        )
    mesh = np.geomspace(left, right, 350)

    def profiles(x):
        w = 2 * x * np.exp(-x) / (-np.expm1(-2 * x))
        h = 1 / np.tanh(x) - 1 / x
        h = np.where(x < 0.003, x / 3 - x**3 / 45, h)
        return w, h

    def ode(x, y):
        w, dw, h, dh, q, dq = y
        force = lam * (h * h + q * q - norm * norm)
        dh2 = 2 * w * w * h / x**2 + force * h - 2 * dh / x
        dq2 = force * q - 2 * dq / x
        if b3:
            dtau = 0.25 * np.sqrt(3.0) * q * (h * h - q * q / 3.0) - tau0
            dh2 = dh2 + b3 * dtau * (0.5 * np.sqrt(3.0) * h * q)
            dq2 = dq2 + b3 * dtau * (0.25 * np.sqrt(3.0) * (h * h - q * q))
        return np.array([dw, w * ((w * w - 1) / x**2 + h * h), dh, dh2, dq, dq2])

    def bc(a, b):
        if coup:
            du_vec = np.array([b[3], b[5]])
            u_shift = np.array([b[2] - 1.0, b[4] - q0])
            robin = du_vec + (ksqrt + np.eye(2) / right) @ u_shift
            return [
                a[0] - 1 - left * a[1] / 2,
                a[2] - left * a[3],
                a[5],
                b[0],
                robin[0],
                robin[1],
            ]
        # Outgoing Coulomb/Yukawa conditions in polar Higgs coordinates.
        u = np.array([b[2], b[4]])
        du = np.array([b[3], b[5]])
        modulus = np.linalg.norm(u)
        angle = np.arctan2(tangent @ u, parallel @ u)
        return [
            a[0] - 1 - left * a[1] / 2,
            a[2] - left * a[3],
            a[5],
            b[0],
            u @ du / modulus + (mass + 1 / right) * (modulus - norm),
            (u[0] * du[1] - u[1] * du[0]) / modulus**2 + angle / right,
        ]

    w, h = profiles(mesh)
    guess = np.array([w, -w * h, h, (1 - w * w) / mesh**2, q0 + 0 * mesh, 0 * mesh])
    if mass > 1 and abs(q0) > 0.02 and not b3:
        guess[4] = np.sign(q0) * np.sqrt(norm**2 - h * h)
        guess[5] = -h * guess[3] / guess[4]

    # At zero coupling use the exact Cartesian Coulomb boundary condition.
    def bps_bc(a, b):
        return [
            a[0] - 1 - left * a[1] / 2,
            a[2] - left * a[3],
            a[5],
            b[0],
            b[2] + right * b[3] - 1,
            b[4] + right * b[5] - q0,
        ]

    sol = solve_bvp(
        ode, bc if (mass or b3) else bps_bc, mesh, guess, tol=tol, max_nodes=16000
    )
    if not sol.success and (mass or b3):
        target_lam, target_b3 = lam, b3
        for frac in np.geomspace(0.05, 1.0, 12):
            lam = target_lam * frac**2
            b3 = target_b3 * frac**2
            if coup:
                ksqrt_base = ksqrt
                ksqrt = ksqrt_base * frac
            sol = solve_bvp(ode, bc, mesh, guess, tol=tol, max_nodes=16000)
            if coup:
                ksqrt = ksqrt_base
            if not sol.success:
                break
            guess = sol.sol(mesh)
        lam, b3 = target_lam, target_b3
    if not sol.success:
        raise RuntimeError(f"{pair=} {eta=} {eta_theta=} {gap=} {sol.message}")
    nodes, weights = np.polynomial.legendre.leggauss(6)
    widths = np.diff(sol.x)
    x = sol.x[:-1, None] + widths[:, None] * (1 + nodes) / 2
    w, dw, h, dh, q, dq = sol.sol(x)
    pot_density = lam * (h * h + q * q - norm**2) ** 2 / 4
    if b3:
        dtau = 0.25 * np.sqrt(3.0) * q * (h * h - q * q / 3.0) - tau0
        pot_density = pot_density + 0.5 * b3 * dtau**2
    energy = (
        dw**2
        + (1 - w * w) ** 2 / (2 * x * x)
        + w * w * h * h
        + x * x * ((dh * dh + dq * dq) / 2 + pot_density)
    )
    tail_slope = right**2 * sol.sol(right)[[3, 5]]
    tail = (1 + tail_slope @ tail_slope) / (2 * right)
    energy_total = np.sum(widths / 2 * (energy @ weights)) + tail
    core = brentq(lambda x: sol.sol(x)[0] - 0.5, left, right)
    # Convert the massless scalar charge to a shared diagonal matrix basis.
    hgen = np.zeros(3)
    hgen[[i, j]] = [-0.5, 0.5]
    qgen = np.full(3, 0.5 / np.sqrt(3.0))
    qgen[3 - i - j] *= -2
    charge = tail_slope[0] * hgen + tail_slope[1] * qgen
    out = dict(
        gap=gap,
        f=energy_total,
        core_mW=core,
        q_center=sol.sol(left)[4],
        q_infinity=q0,
        scalar_charge=charge.tolist(),
        MRcore=core * energy_total / ALPHA,
        outer_x=right,
        tail=tail,
        residual=float(max(sol.rms_residuals)),
    )
    if abs(q0) < 1.0e-12 and mass:
        from scipy.linalg import eigh_tridiagonal

        # The commuting q fluctuation decouples exactly about q=0. Set
        # delta q=u/x and impose u(0)=u(L)=0 on two successively larger boxes.
        modes = []
        for far in (45.0, 90.0):
            grid = np.arange(0.025, far, 0.025)
            diagonal = 2 / 0.025**2 + lam * (sol.sol(grid)[2] ** 2 - 1)
            off = np.full(len(grid) - 1, -1 / 0.025**2)
            value = eigh_tridiagonal(
                diagonal, off, select="i", select_range=(0, 0), eigvals_only=True
            )[0]
            modes.append(dict(box=far, lowest_omega2_mW2=value))
        out["spectator_fluctuation"] = modes
    if mass == 0:
        sample = np.geomspace(0.003, 30, 80)
        wa, ha = profiles(sample)
        out["bps_max_profile_error"] = float(
            max(abs(sol.sol(sample)[0] - wa).max(), abs(sol.sol(sample)[2] - ha).max())
        )
    return out


def radial_row(ratio, eta, eta_theta=0.0):
    s = vacuum(ratio)
    roots = [
        radial(s, ij, eta, eta_theta=eta_theta) for ij in [(0, 1), (1, 2), (0, 2)]
    ]
    w1 = ALPHA * M1 / roots[0]["f"]
    for p in roots:
        p["mass_GeV"] = w1 * p["gap"] * p["f"] / ALPHA
        p["Rhalf_GeV_inv"] = p["core_mW"] / (w1 * p["gap"])
    q1, q2 = [np.array(r["scalar_charge"]) for r in roots[:2]]
    out = dict(
        gap_ratio=ratio,
        eta=eta,
        mW1_GeV=w1,
        mH_GeV=eta * w1,
        roots=roots,
        B_GeV=sum(p["mass_GeV"] for p in roots[:2]) - roots[2]["mass_GeV"],
        coulomb_12=(-0.5 - 2 * q1 @ q2) / ALPHA,
        coulomb_22=(1 - 2 * q2 @ q2) / ALPHA,
    )
    if eta_theta:
        coup = gapped_couplings(s, eta, eta_theta)
        h1 = np.array([-0.5, 0.5, 0.0])
        h2 = np.array([0.0, -0.5, 0.5])
        mus_GeV = [coup["mu_minus"] * w1, coup["mu_plus"] * w1]
        weak_b = -sum(
            m_mode * (2.0 * (h1 @ e_mode)) * (2.0 * (h2 @ e_mode))
            for m_mode, e_mode in zip(mus_GeV, coup["cartan_modes"])
        ) / ALPHA
        out.update(
            eta_theta=eta_theta,
            mH_theta_param_GeV=eta_theta * w1,
            mH_minus_GeV=mus_GeV[0],
            mH_plus_GeV=mus_GeV[1],
            zeta_GeV_inv2=coup["zeta"] * G**4 / w1**2,
            weak_screening_B_GeV=float(weak_b),
        )
    return out


def calibrated_row(eta, eta_theta=0.0):
    def mismatch(r):
        s = vacuum(r)
        f1 = radial(s, (0, 1), eta, eta_theta=eta_theta)["f"]
        f2 = radial(s, (1, 2), eta, eta_theta=eta_theta)["f"]
        return r * f2 / f1 - M2 / M1

    return radial_row(
        brentq(mismatch, 3.0, 14.0, xtol=1.0e-8), eta, eta_theta=eta_theta
    )


def gapped_radial_survey():
    identities = verify_gapped_identities()
    sweeps = []
    pairs = [
        (0.1, 0.02),
        (0.1, 0.1),
        (0.1, 1.0),
        (0.3, 0.03),
        (0.3, 0.06),
        (0.3, 0.1),
        (0.3, 0.3),
        (0.3, 1.0),
        (0.3, 3.0),
        (1.0, 0.1),
        (1.0, 0.2),
        (1.0, 0.5),
        (1.0, 1.0),
        (1.0, 4.0),
        (2.0, 0.15),
        (2.0, 1.0),
        (2.0, 2.0),
    ]
    for eta, eta_theta in pairs:
        sweeps.append(calibrated_row(eta, eta_theta=eta_theta))
    # Locate the exact B = 0 threshold in eta_theta at eta = 1.0 and eta = 0.3.
    thresholds = {}
    for eta_val, lo, hi in [(0.3, 0.03, 0.10), (1.0, 0.10, 0.35)]:
        crit = brentq(
            lambda et: calibrated_row(eta_val, eta_theta=et)["B_GeV"],
            lo,
            hi,
            xtol=1.0e-5,
        )
        thresholds[str(eta_val)] = calibrated_row(eta_val, eta_theta=crit)
    return dict(
        trace_identity_checks=identities,
        fixed_masses=sweeps,
        zero_binding_thresholds=thresholds,
    )


def tail_check():
    s = vacuum(6.448517710461957)
    v = np.sqrt(2 * s @ s)
    t = np.cross(s, np.ones(3))
    t /= np.sqrt(2 * t @ t)
    theta = 1.0e-4
    points = [s * np.cos(theta) + sign * v * t * np.sin(theta) for sign in (-1, 1)]
    rows = []
    for pair in [(0, 1), (1, 2), (0, 2)]:
        masses = [(x[pair[1]] - x[pair[0]]) * radial(x, pair, 1.0)["f"] for x in points]
        slope = (masses[1] - masses[0]) / (2 * theta * v)
        field = radial(s, pair, 1.0)
        refined = radial(s, pair, 1.0, tol=4.0e-8, outer_factor=2.0)
        rows.append(
            dict(
                pair=pair,
                angular_mass_derivative=slope,
                surface_charge=2 * t @ field["scalar_charge"],
                refined_surface_charge=2 * t @ refined["scalar_charge"],
                mass_fractional_shift=refined["f"] / field["f"] - 1,
            )
        )
    return rows


def scalar_mass_row(mH):
    def mismatch(x):
        ratio, eta = x
        s = vacuum(ratio)
        f1 = radial(s, (0, 1), eta)["f"]
        f2 = radial(s, (1, 2), eta)["f"]
        return [ratio * f2 / f1 - M2 / M1, eta * ALPHA * M1 / f1 / mH - 1]

    answer = root(mismatch, [5.85, mH / (ALPHA * M1)], tol=2.0e-10)
    if not answer.success:
        raise RuntimeError(answer.message)
    return radial_row(*answer.x)


def laguerre_spectrum(a, s, j, count=3, size=48):
    """Galerkin pencil for u=rR in x=r/r0 with the continuum subtracted.

    Basis x^(j+1) exp(-b*x/2) L_k^(2j+1)(b*x). The integration by
    parts uses the Coulomb Sturmian differential identity. One length is
    chosen per angular channel, independently of the target eigenvalues.
    """
    b = (a * a - s * s) / (1 + a)
    k = np.arange(size)
    l = 2 * j + 1
    # Overlap matrices for integrals u*v/x and u*v, respectively, in a
    # basis orthonormal with weight 1/x. Multiplication by y=b*x is Jacobi.
    eye = np.eye(size)
    diag = (2 * k + l + 1) / b
    off = -np.sqrt((k[1:]) * (k[1:] + l)) / b
    flat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    weight = flat + eye
    kinetic = np.diag(b * (k + j + 1)) - b * b / 4 * flat
    pencil = (kinetic + (s * s - a * a) * eye) / 2
    levels = eigh(pencil, weight, subset_by_index=(0, count - 1), eigvals_only=True)
    rows = []
    for m, level in enumerate(levels):
        n = j + 1 + m
        invsize = (a * a - s * s) / (np.sqrt(n * n - s * s + a * a) + n)
        exact_B = invsize**2 / 2
        rows.append(
            dict(
                n=n,
                j=j,
                s=s,
                a=a,
                E=(s * s + a * a) / 2 + level,
                binding=-level,
                exact_binding=exact_B,
                relative_binding_error=abs(level + exact_B) / exact_B,
                degeneracy=int(round(n * n - s * s)),
            )
        )
    return rows


def ll_observables(a, n, j):
    """Moments in the normalized physical s=0 Taub-NUT measure."""
    kappa = a * a / (np.hypot(n, a) + n)
    m = n - j - 1
    y, w = roots_genlaguerre(48, 2 * j + 1)
    radial_weight = w * eval_genlaguerre(m, 2 * j + 1, y) ** 2
    x = y / (2 * kappa)
    norm = np.sum(radial_weight * (1 + x))
    return dict(
        rms_GeV_inv=R0 * np.sqrt(np.sum(radial_weight * (1 + x) * x * x) / norm),
        inverse_length_GeV=kappa / R0,
    )


def ll_decay(a):
    """Leading 2p -> 1s photon width for scalar purely magnetic states."""
    y, w = roots_genlaguerre(32, 0)

    def k(n):
        return a * a / (np.hypot(n, a) + n)

    def integral(ni, ji, nf, jf, power):
        scale = k(ni) + k(nf)
        x = y / scale

        def poly(n, j):
            return (2 * k(n) * x) ** (j + 1) * eval_genlaguerre(
                n - j - 1, 2 * j + 1, 2 * k(n) * x
            )

        return (w @ (poly(ni, ji) * poly(nf, jf) * (1 + 1 / x) * x**power)) / scale

    i = (
        integral(2, 1, 1, 0, 1)
        / np.sqrt(integral(2, 1, 2, 1, 0) * integral(1, 0, 1, 0, 0))
        * R0
    )
    omega = SCALE * (k(1) ** 2 - k(2) ** 2) / 2
    alpha_vis = 0.75 / ALPHA
    alpha_hidden = 0.25 / ALPHA * ((M2 - M1) / (M2 + M1)) ** 2
    pref = 4 / 9 * omega**3 * i * i
    return dict(
        photon_GeV=omega,
        dipole_radial_GeV_inv=i,
        width_visible_GeV=pref * alpha_vis,
        width_hidden_GeV=pref * alpha_hidden,
        photon_lifetime_s=6.582119569e-25 / (pref * (alpha_vis + alpha_hidden)),
        width_over_spacing=pref * (alpha_vis + alpha_hidden) / omega,
    )


def ll_results():
    rows = []
    for a in [0.05, 0.2, 1.0, 3.0, 10.0, 50.0]:
        for s in [0.0, 0.5, 1.0]:
            if s < a:
                for j in [s, s + 1]:
                    rows.extend(laguerre_spectrum(a, s, j))
    targets = []
    for B in [0.001, 1.0, 300.0]:
        k = np.sqrt(2 * B / SCALE)
        a = np.sqrt(k * k + 2 * k)
        # The small-angle excess of the sum of BPS masses above the total
        # central charge is mu*(delta theta)^2/2. Subtract the COM tilt.
        angle = a / (MU * R0)
        delta = G * np.array([M1, M2]) / (4 * np.pi)
        sec = delta * angle * np.array([M2, -M1]) / (M1 + M2)
        targets.append(
            dict(
                binding_GeV=B,
                a=a,
                relative_slope=angle,
                secondary_gaps_GeV=sec.tolist(),
                **ll_observables(a, 1, 0),
                photon_2p_1s=ll_decay(a),
            )
        )
    return dict(scale_GeV=SCALE, r0_GeV_inv=R0, mu_GeV=MU, levels=rows, targets=targets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("part", choices=["ll", "radial", "physical", "tail", "gapped"])
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.part == "ll":
        data = ll_results()
    elif args.part == "tail":
        data = tail_check()
    elif args.part == "physical":
        data = scalar_mass_row(125.25)
    elif args.part == "gapped":
        data = gapped_radial_survey()
    else:
        data = {str(r): [radial_row(r, e) for e in ETA] for r in [1.0, 20 / 3]}
        data["fixed_masses"] = [calibrated_row(e) for e in ETA]
        data["fixed_masses"].append(scalar_mass_row(125.25))
    write_data(args.output, data)


# Inverse Nahm transform for rank-one interval data, with bases normalized
# separately on each interval. The decaying representation permits large boxes.
def dagger(m):
    return m.conj().swapaxes(-1, -2)


def spin_frame(points):
    x, y, z = np.moveaxis(points, -1, 0)
    r = np.linalg.norm(points, axis=-1)
    cost = np.divide(z, r, out=np.ones_like(r), where=r > 0)
    c, s = (
        np.sqrt(np.maximum(0, (1 + cost) / 2)),
        np.sqrt(np.maximum(0, (1 - cost) / 2)),
    )
    phase = np.exp(1j * np.arctan2(y, x))
    out = np.empty(r.shape + (2, 2), complex)
    out[..., 0, 0], out[..., 1, 0] = c, s * phase
    out[..., 0, 1], out[..., 1, 1] = -s * phase.conj(), c
    return out, r


def decay_integral(k, length):
    safe = np.where(k == 0, 1, k)
    return np.where(k == 0, length, -np.expm1(-k * length) / safe)


def nahm(points, s, d):
    """Return oriented orthonormal zero modes and the Higgs first moment."""
    frames = []
    rates = []
    norms = []
    ends = []
    moments = []
    for p, center in enumerate((-0.5 * d, 0.5 * d)):
        frame, radius = spin_frame(points - [0, 0, center])
        length = s[p + 1] - s[p]
        rate = np.stack((radius, -radius), axis=-1)
        norm = 1 / np.sqrt(decay_integral(2 * radius, length))
        # Stable mean distance from the endpoint at which exp is largest.
        small = radius * length < 0.001
        y = np.where(small, 1.0, 2 * radius * length)
        shift = np.where(
            small,
            length * (0.5 - radius * length / 6),
            length * (1 / y - np.exp(-y) / (-np.expm1(-y))),
        )
        moments.extend([s[p + 1] - shift, s[p] + shift])
        end = np.where(
            (rate >= 0) == (p == 0), 1.0, np.exp(-radius[..., None] * length)
        )
        frames.append(frame)
        rates.append(rate)
        norms.append(norm)
        ends.append(frame * (norm[..., None, None] * end[..., None, :]))
    jump = np.zeros(points.shape[:-1] + (2, 1), complex)
    jump[..., 1, 0] = np.sqrt(2 * d)
    match = np.concatenate((-ends[0], ends[1], jump), axis=-1)
    _, _, vh = np.linalg.svd(match, full_matrices=True)
    ambient = dagger(vh)
    basis = ambient[..., 2:].copy()
    # Orient the determinant line using the physical jump-condition spin frame.
    det = np.linalg.det(ambient) * np.linalg.det(match @ ambient[..., :2]).conj()
    basis[..., 0] *= (det.conj() / abs(det))[..., None]
    weights = np.stack(moments + [np.full(points.shape[:-1], s[1])], axis=-1)
    phi = dagger(basis) @ (weights[..., None] * basis)
    return (frames, rates, norms, basis), phi


def berry_link(a, b, s):
    fa, ka, na, ca = a
    fb, kb, nb, cb = b
    overlap = dagger(ca[..., 4:5, :]) @ cb[..., 4:5, :]
    for i, length in enumerate(np.diff(s)):
        p, q = ka[i][..., :, None], kb[i][..., None, :]
        # Endpoint logs from two normalized decaying exponentials.
        lo = -length * (np.maximum(p, 0) + np.maximum(q, 0))
        hi = length * (np.minimum(p, 0) + np.minimum(q, 0))
        integral = np.exp(np.maximum(lo, hi)) * decay_integral(abs(p + q), length)
        spin = dagger(fa[i]) @ fb[i]
        block = spin * integral * (na[i] * nb[i])[..., None, None]
        overlap += (
            dagger(ca[..., 2 * i : 2 * i + 2, :])
            @ block
            @ cb[..., 2 * i : 2 * i + 2, :]
        )
    u, _, vh = np.linalg.svd(overlap)
    link = u @ vh
    return link * np.exp(-1j * np.angle(np.linalg.det(link)) / 3)[..., None, None]


def slice_modes(m, idx):
    frames, rates, norms, basis = m
    return tuple([[v[idx] for v in t] for t in (frames, rates, norms)] + [basis[idx]])


def same_fields(points, s, d, axis=None, neighbour=None):
    """Two embedded heavy cores in unitary gauges with outward strings."""
    gap = s[2] - s[1]
    if axis is None:
        h = np.ones(points.shape[:-1])
        for center in (-d / 2, d / 2):
            x = gap * np.linalg.norm(points - [0, 0, center], axis=-1)
            t = np.maximum(x, 1.0e-5)
            h *= np.where(x < 1.0e-4, x / 3, 1 / np.tanh(t) - 1 / t)
        diag = np.stack(
            (
                np.full_like(h, s[0]),
                (s[1] + s[2] - gap * h) / 2,
                (s[1] + s[2] + gap * h) / 2,
            ),
            axis=-1,
        )
        return diag[..., None, :] * np.eye(3)
    total = np.broadcast_to(np.eye(2, dtype=complex), points.shape[:-1] + (2, 2)).copy()
    for index, center in enumerate((-d / 2, d / 2)):
        a = points - [0, 0, center]
        b = neighbour - [0, 0, center]
        # A constant spatial rotation puts the Dirac frame singularity on the
        # exterior axis of each monopole. Internal unitary-gauge H is common.
        if index:
            a = a * [-1, 1, -1]
            b = b * [-1, 1, -1]
        fa, ra = spin_frame(a)
        fb, rb = spin_frame(b)
        unit = np.eye(2)
        sigma = np.diag([1.0, -1.0])
        nx = fa @ sigma @ dagger(fa)
        ny = fb @ sigma @ dagger(fb)
        prod = nx @ ny
        cos = np.clip(np.trace(prod, axis1=-2, axis2=-1).real / 2, -1, 1)
        t = np.arccos(cos)
        x = gap * np.linalg.norm((a + b) / 2, axis=-1)
        K = 2 * x * np.exp(-x) / (-np.expm1(-2 * np.maximum(x, 1.0e-30)))
        angle = (1 - K) * t / 2
        coeff = np.divide(
            np.sin(angle),
            np.sin(t),
            out=np.zeros_like(t),
            where=abs(np.sin(t)) > 1.0e-9,
        )
        u = np.cos(angle)[..., None, None] * unit + coeff[..., None, None] * (
            prod - cos[..., None, None] * unit
        )
        total = total @ (dagger(fa) @ u @ fb)
    big = np.zeros(points.shape[:-1] + (3, 3), complex)
    big[..., 0, 0] = 1
    big[..., 1:, 1:] = total.conj()
    return big


def axes_grid(n, L, ratio, d, sector):
    # Integrate a positive mesh density: a uniform background, plus narrow
    # intervals around each core. Distances are measured in 1/mW1.
    t = np.linspace(-L, L, 16001)
    axes = []
    for direction in range(3):
        density = np.ones_like(t)
        for center, w in [(-d / 2, ratio if sector == "22" else 1.0), (d / 2, ratio)]:
            z = center if direction == 2 else 0.0
            density += L * w * 0.24 / (1 + ((t - z) * w / 1.7) ** 2)
        accum = np.r_[0, np.cumsum(density[1:] + density[:-1])]
        axes.append(np.interp(np.linspace(0, accum[-1], n), accum, t))
    return axes


def seed(s, axes, d, sector, eta, radial_data):
    shape = tuple(len(t) for t in axes)
    state = np.zeros(shape + (4, 3, 3), complex)
    for k in range(0, shape[0], 4):
        end = min(shape[0], k + 4)
        points = np.stack(
            np.meshgrid(axes[0][k : min(end + 1, shape[0])], *axes[1:], indexing="ij"),
            axis=-1,
        )
        count = end - k
        if sector == "12":
            modes, phi = nahm(points, s, d)
        else:
            phi = same_fields(points, s, d)
        state[k:end, ..., 0, :, :] = phi[:count]
        for a in range(3):
            sel = [slice(0, count), slice(None), slice(None)]
            lim = count if a == 0 and end < shape[0] else phi.shape[a] - 1
            sel[a] = slice(0, lim)
            nxt = sel.copy()
            nxt[a] = slice(1, lim + 1)
            idx = tuple(sel)
            other = tuple(nxt)
            if sector == "12":
                link = berry_link(slice_modes(modes, idx), slice_modes(modes, other), s)
            else:
                link = same_fields(points[idx], s, d, a, points[other])
            idxglobal = sel.copy()
            idxglobal[0] = slice(k, k + (lim if a == 0 else count))
            state[tuple(idxglobal) + (1 + a,)] = link
    # Match the scalar boundary to the actual massless direction. Adjust
    # sorted eigenvalues only in the exterior, leaving core topology intact.
    x, y, z = np.meshgrid(*axes, indexing="ij", sparse=True)
    if eta:
        offsets = np.zeros(shape + (3,))
        for k, (center, label) in enumerate(
            zip((-d / 2, d / 2), ([0, 1] if sector == "12" else [1, 1]))
        ):
            r = np.maximum(np.sqrt(x * x + y * y + (z - center) ** 2), 1.0e-8)
            q_bps = np.zeros(3)
            q_bps[label : label + 2] = [-0.5, 0.5]
            q = np.array(radial_data["roots"][label]["scalar_charge"])
            offsets += (q_bps - q) * (-np.expm1(-eta * r) / r)[..., None]
        # Use the far-field correction only outside the pair. Its value on
        # the boundary imposes the separated scalar charges at leading order.
        rnear = np.sqrt(x * x + y * y + np.minimum((z - d / 2) ** 2, (z + d / 2) ** 2))
        cutoff = np.minimum(1.0, (rnear / 3.0) ** 4)
        vals, vec = np.linalg.eigh(state[..., 0, :, :])
        state[..., 0, :, :] = vec @ (
            (vals + cutoff[..., None] * offsets)[..., None] * dagger(vec)
        )
    return state


def monopole_pins(state, axes, sector, d):
    i, j = [np.argmin(abs(x)) for x in axes[:2]]
    vals = np.linalg.eigvalsh(state[i, j, :, 0])
    gaps = np.diff(vals, axis=1)
    pins = []
    centers = []
    for k, label in enumerate([0, 1] if sector == "12" else [1, 1]):
        if sector == "12":
            indices = np.arange(1, len(vals) - 1)
        else:
            indices = np.flatnonzero(axes[2] < 0 if k == 0 else axes[2] > 0)
        z = indices[np.argmin(gaps[indices, label])]
        v, u = np.linalg.eigh(state[i, j, z, 0])
        v[label : label + 2] = np.mean(v[label : label + 2])
        state[i, j, z, 0] = (u * v) @ dagger(u)
        pins.append(int(np.ravel_multi_index((i, j, z), state.shape[:3])))
        centers.append(float(axes[2][z]))
    return pins, centers


def exterior(axes, d, sector, charges):
    """Energy of harmonic Abelian fields outside the box by Green's identity."""
    roots = np.array([[-0.5, 0.5, 0], [0, -0.5, 0.5]])
    species = [0, 1] if sector == "12" else [1, 1]
    q = np.stack((roots[species], np.asarray(charges)[species]))
    nodes, weights = np.polynomial.legendre.leggauss(36)
    result = np.zeros(2)
    for a in range(3):
        b, c = [v for v in range(3) if v != a]
        x, y = np.meshgrid(nodes * axes[b][-1], nodes * axes[c][-1], indexing="ij")
        for sign in [-1, 1]:
            pt = np.zeros(x.shape + (3,))
            pt[..., a] = sign * axes[a][-1]
            pt[..., b] = x
            pt[..., c] = y
            delta = pt[..., None, :] - [[0, 0, -d / 2], [0, 0, d / 2]]
            r = np.linalg.norm(delta, axis=-1)
            field = np.einsum("...i,tij->t...j", 1 / r, q)
            normal = np.einsum("...i,tij->t...j", sign * delta[..., a] / r**3, q)
            result += (
                np.sum(
                    np.sum(field * normal, axis=-1) * np.outer(weights, weights),
                    axis=(1, 2),
                )
                * axes[b][-1]
                * axes[c][-1]
            )
    return result


def lattice_run(args):
    import subprocess

    row = (
        json.loads(Path(args.radial).read_text())
        if args.radial
        else radial_row(args.ratio, args.eta)
    )
    ratio, eta = row["gap_ratio"], row["eta"]
    s = vacuum(ratio)
    axes = axes_grid(args.n, args.box, ratio, args.d, args.sector)
    state = seed(s, axes, args.d, args.sector, eta, row)
    if args.noise:
        rng = np.random.default_rng(186)
        interior = state[1:-1, 1:-1, 1:-1, 0]
        a = rng.normal(size=interior.shape) + 1j * rng.normal(size=interior.shape)
        perturb = (a + dagger(a)) / 2
        perturb -= (
            np.trace(perturb, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3
        )
        interior += args.noise * perturb
    pins, centers = monopole_pins(state, axes, args.sector, args.d)
    prefix = Path(args.output)

    with tempfile.TemporaryDirectory(dir=prefix.parent) as scratch:
        seed_path = Path(scratch) / "seed.bin"
        field_path = Path(scratch) / "relaxed.bin"
        with seed_path.open("wb") as stream:
            np.array([*(len(x) for x in axes), *pins], np.int32).tofile(stream)
            v2 = 2 * (s @ s)
            np.array([eta**2 / (2 * v2), v2]).tofile(stream)
            for a in axes:
                a.tofile(stream)
            state.tofile(stream)
        progress = subprocess.run(
            [
                args.kernel,
                str(seed_path),
                str(args.steps),
                str(max(1, args.steps // 10)),
                str(field_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        final = np.fromfile(field_path, dtype=complex).reshape(state.shape)
    history = np.array(
        [list(map(float, x.split())) for x in progress.stdout.splitlines()]
    )
    ext = exterior(
        axes, args.d, args.sector, [r["scalar_charge"] for r in row["roots"][:2]]
    )
    energy = (sum(history[-1, 1:4]) + sum(ext)) / (4 * np.pi)
    target = (
        sum(r["f"] * r["gap"] for r in row["roots"][:2])
        if args.sector == "12"
        else 2 * row["roots"][1]["f"] * ratio
    )
    result = dict(
        n=args.n,
        box=args.box,
        eta=eta,
        ratio=ratio,
        d=args.d,
        sector=args.sector,
        chern_convention="negative of physical flux in ordered eigenlines",
        pins_z=centers,
        physical_pin_separation=abs(centers[1] - centers[0]),
        central_spacing=[np.min(np.diff(a)) for a in axes],
        energy_4pi=energy,
        U_4pi=energy - target,
        exterior=ext.tolist(),
        history=history.tolist(),
        unit_GeV=row["mW1_GeV"] / ALPHA,
    )
    result["charges"] = surface_charges(final, axes, centers)
    result["initial_noise"] = args.noise
    expected = np.array([-1.0, 0.0, 1.0] if args.sector == "12" else [0.0, -2.0, 2.0])
    if np.max(abs(result["charges"]["total"] - expected)) > 1.0e-5:
        raise RuntimeError("Relaxed surface flux left the prescribed magnetic sector")
    if sum(history[-1, 1:4]) > sum(history[0, 1:4]) + 1.0e-8:
        raise RuntimeError("Relaxation increased the energy")
    write_data(prefix, result)


def surface_charges(state, axes, centers):
    """Chern numbers of the ordered Higgs eigenlines on oriented boxes."""
    shape = state.shape[:3]
    vec = np.linalg.eigh(state[..., 0, :, :])[1]
    phase = []
    for a in range(3):
        nxt = np.roll(vec, -1, axis=a)
        v = np.diagonal(dagger(vec) @ state[..., 1 + a, :, :] @ nxt, axis1=-2, axis2=-1)
        phase.append(v / np.maximum(abs(v), 1.0e-30))
    faces = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        pla = (
            phase[b]
            * np.roll(phase[c], -1, axis=b)
            * np.roll(phase[b].conj(), -1, axis=c)
            * phase[c].conj()
        )
        faces.append(np.angle(pla))

    def box(lo, hi):
        ans = np.zeros(3)
        for a in range(3):
            sl = [slice(l, h) for l, h in zip(lo, hi)]
            for sign, plane in [(-1, lo[a]), (1, hi[a])]:
                sl[a] = plane
                ans += sign * faces[a][tuple(sl)].sum(axis=(0, 1))
        return (ans / (2 * np.pi)).tolist()

    mid = int(np.argmin(abs(axes[2] - (sum(centers) / 2))))
    high = [i - 2 for i in shape]
    fine = []
    for center in centers:
        k = [
            int(np.argmin(abs(axes[a] - value)))
            for a, value in enumerate((0.0, 0.0, center))
        ]
        fine.append(
            box(
                [max(v - 1, 0) for v in k],
                [min(v + 1, n - 1) for v, n in zip(k, shape)],
            )
        )
    return dict(
        total=box([1] * 3, high),
        lower=box([1] * 3, [*high[:2], mid]),
        upper=box([1, 1, mid], high),
        adjacent_pin_surfaces=fine,
    )


def lattice_cli():
    p = argparse.ArgumentParser(
        description="Relax a full 3D SU(3) Wilson lattice from a Nahm or product seed."
    )
    p.add_argument("output", type=Path)
    p.add_argument("--n", type=int, default=33)
    p.add_argument("--box", type=float, default=12)
    p.add_argument("--d", type=float, required=True)
    p.add_argument("--sector", choices=["12", "22"], default="12")
    p.add_argument("--ratio", type=float, default=1.0)
    p.add_argument("--eta", type=float, default=0.0)
    p.add_argument("--eta-theta", type=float, default=0.0)
    p.add_argument(
        "--radial", help="A calibrated radial JSON row overriding ratio and eta"
    )
    p.add_argument("--kernel", default="./wilson")
    p.add_argument(
        "--pin-floor",
        type=float,
        default=0.0001,
        help="minimum fraction of each initial nonzero axis gap",
    )
    p.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Cartesian interior Higgs perturbation amplitude",
    )
    p.add_argument("--steps", type=int, default=180)
    p.add_argument(
        "--meridian-library", type=Path, help="optional compiled meridian action"
    )
    args = p.parse_args(sys.argv[2:])
    if args.n < 5 or args.n % 2 != 1 or args.d <= 0 or args.box <= args.d / 2:
        p.error("separated configurations require an odd grid >=5 and 0 < d < 2*box")
    if sys.argv[1] == "axial":
        if args.sector != "12":
            p.error("use the Cartesian solver for two identical separated cores")
        bundled = Path(__file__).resolve().with_name("meridian.so")
        if args.meridian_library is None and bundled.is_file():
            args.meridian_library = bundled
        return axial_run(args)
    return lattice_run(args)


def trans(m):
    return m.swapaxes(-2, -1)


def real_bases():
    skew = []
    sym = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        m = np.zeros((3, 3))
        m[i, j] = 1 / np.sqrt(2.0)
        skew.append(m - m.T)
        sym.append(m + m.T)
    sym.extend(
        [
            np.diag([1.0, -1.0, 0]) / np.sqrt(2.0),
            np.diag([1.0, 1.0, -2.0]) / np.sqrt(6.0),
        ]
    )
    return np.array(sym), np.array(skew)


def cylinder_exterior(rad, z, d, charges):
    """Exterior surface integral on the side and two caps of a cylinder."""
    nodes, w = np.polynomial.legendre.leggauss(48)
    q = np.array([[[-0.5, 0.5, 0], [0, -0.5, 0.5]], charges])
    ans = np.zeros(2)
    for rho, zz, nr, nz, weight in [
        (rad + nodes * 0, z * nodes, 1, 0, 2 * np.pi * rad * z * w),
        (
            rad * (1 + nodes) / 2,
            z + nodes * 0,
            0,
            1,
            np.pi * rad**2 * (1 + nodes) * w / 2,
        ),
        (
            rad * (1 + nodes) / 2,
            -z + nodes * 0,
            0,
            -1,
            np.pi * rad**2 * (1 + nodes) * w / 2,
        ),
    ]:
        dz = zz[:, None] - np.array([-d / 2, d / 2])
        radius = np.hypot(rho[:, None], dz)
        f = np.einsum("ni,tij->tnj", 1 / radius, q)
        deriv = np.einsum("ni,tij->tnj", (nr * rho[:, None] + nz * dz) / radius**3, q)
        ans += np.sum(f * deriv * weight[None, :, None], axis=(1, 2))
    return ans


def axial_run(args):
    """Reflection-symmetric meridian of the equivariant SU(3) action.

    The five-component real symmetric Higgs and angular connection, and
    both three-component real skew meridional links, are independent fields.
    """
    from scipy.optimize import minimize

    row = (
        json.loads(Path(args.radial).read_text())
        if args.radial
        else radial_row(args.ratio, args.eta, eta_theta=args.eta_theta)
    )
    ratio, eta = row["gap_ratio"], row["eta"]
    eta_theta = float(row.get("eta_theta", args.eta_theta))
    d = args.d
    s = vacuum(ratio)
    coup = gapped_couplings(s, eta, eta_theta)
    v2, c3, lam, zeta = coup["v2"], coup["c3"], coup["lam"], coup["zeta"]
    axes = axes_grid(2 * args.n - 1, args.box, ratio, d, "12")
    rho = axes[0][args.n - 1 :].copy()
    rho[0] = 0.0
    z = axes[-1]
    rr, zz = np.meshgrid(rho, z, indexing="ij")
    points = np.stack((rr, rr * 0, zz), axis=-1)
    modes, phi = nahm(points, s, d)
    frames, rates, _, c = modes
    Q = -0.5 * (dagger(c[..., 4:5, :]) @ c[..., 4:5, :])
    for i in range(2):
        v = c[..., 2 * i : 2 * i + 2, :]
        angular_spin = dagger(frames[i]) @ np.diag([0.5, -0.5]) @ frames[i]
        t = rates[i][..., 0] * (s[i + 1] - s[i])
        overlap = (
            np.exp(-t)
            * (s[i + 1] - s[i])
            / decay_integral(2 * rates[i][..., 0], s[i + 1] - s[i])
        )
        angular_spin[..., 0, 1] *= overlap
        angular_spin[..., 1, 0] *= overlap
        Q += dagger(v) @ angular_spin @ v
    eye = np.eye(3)
    Q = (Q - (np.trace(Q, axis1=-2, axis2=-1) / 3)[..., None, None] * eye).real
    phi = phi.real
    bps_values, axis_frame = np.linalg.eigh(phi[0])
    start = [(slice(None, -1), slice(None)), (slice(None), slice(None, -1))]
    end = [(slice(1, None), slice(None)), (slice(None), slice(1, None))]
    shape = rr.shape
    U = np.broadcast_to(eye, (2, *shape, 3, 3)).copy()
    for a in range(2):
        U[a][start[a]] = berry_link(
            slice_modes(modes, start[a]), slice_modes(modes, end[a]), s
        ).real
    if eta_theta:
        offsets = np.zeros((*shape, 3))
        for i, center in enumerate((-d / 2, d / 2)):
            r = np.maximum(np.hypot(rr, zz - center), 1.0e-8)
            qb = np.zeros(3)
            qb[i : i + 2] = [-0.5, 0.5]
            q = np.array(row["roots"][i]["scalar_charge"])
            dq = qb - q
            for mu_mode, e_mode in zip(
                (coup["mu_minus"], coup["mu_plus"]), coup["cartan_modes"]
            ):
                if mu_mode > 0:
                    proj_mode = (2.0 * (e_mode @ dq)) * e_mode
                    offsets += proj_mode * (-np.expm1(-mu_mode * r) / r)[..., None]
        rnear = np.hypot(rr, np.minimum(abs(zz + d / 2), abs(zz - d / 2)))
        w, u = np.linalg.eigh(phi)
        phi = u @ (
            (w + np.minimum(1, (rnear / 3) ** 4)[..., None] * offsets)[..., None]
            * trans(u)
        )
    elif eta:
        offsets = np.zeros((*shape, 3))
        for i, center in enumerate((-d / 2, d / 2)):
            r = np.maximum(np.hypot(rr, zz - center), 1.0e-8)
            qb = np.zeros(3)
            qb[i : i + 2] = [-0.5, 0.5]
            q = np.array(row["roots"][i]["scalar_charge"])
            offsets += (qb - q) * (-np.expm1(-eta * r) / r)[..., None]
        rnear = np.hypot(rr, np.minimum(abs(zz + d / 2), abs(zz - d / 2)))
        w, u = np.linalg.eigh(phi)
        phi = u @ (
            (w + np.minimum(1, (rnear / 3) ** 4)[..., None] * offsets)[..., None]
            * trans(u)
        )
    # Gauge slice on the axis. Q is parallel there and has a simple plus
    # a double eigenvalue. Project to the commutant of that fixed Q.
    qa = Q[0]
    scale = np.trace(qa @ qa @ qa, axis1=-2, axis2=-1) / np.sum(qa * qa, axis=(-1, -2))
    proj = (qa + scale[:, None, None] * eye) / (3 * scale[:, None, None])
    comp = eye - proj

    def axis_project(m):
        return proj @ m @ proj + comp @ m @ comp

    pins = [int(np.argmin(np.diff(bps_values, axis=1)[:, j])) for j in (0, 1)]
    if pins[0] >= pins[1]:
        raise ValueError("grid does not resolve separate ordered Higgs crossings")
    # Use the residual gauge freedom on the symmetry axis to fix each
    # Higgs eigenframe. Positivity of the ordered gaps on either side of
    # the pin forces the topological crossing, including its local charge.
    wp = np.diagonal(trans(axis_frame) @ phi[0] @ axis_frame, axis1=-2, axis2=-1)
    axis_gaps = np.maximum(np.diff(wp, axis=1), 0.0)
    axis_gaps[pins, [0, 1]] = 0.0
    gap_dirs = np.array([np.diag([-2.0, 1.0, 1.0]) / 3, np.diag([-1.0, -1.0, 2.0]) / 3])
    axis_dirs = axis_frame[None] @ gap_dirs[:, None] @ trans(axis_frame)[None]
    phi[0] = np.sum(axis_dirs * axis_gaps.T[..., None, None], axis=0)
    dr, dz = np.diff(rho), np.diff(z)

    def dual(delta):
        return 0.5 * (np.r_[0, delta] + np.r_[delta, 0])

    ring = (
        np.r_[0.5 * (rho[:-1] + rho[1:]), rho[-1]] ** 2
        - np.r_[0, 0.5 * (rho[:-1] + rho[1:])] ** 2
    ) / 2
    rc = (rho[1:] + rho[:-1]) / 2
    vol = ring[:, None] * dual(dz)
    invr = np.zeros_like(rho)
    invr[1:] = dual(dr)[1:] / rho[1:]
    angular = invr[:, None] * dual(dz)

    def mat_weight(w):
        return w[..., None, None]

    hop = [
        [
            mat_weight(rc[:, None] * dual(dz) / dr[:, None]),
            mat_weight(ring[:, None] / dz),
        ],
        [mat_weight(dual(dz) / (dr * rc)[:, None]), mat_weight(invr[:, None] / dz)],
    ]
    plaq = mat_weight(rc[:, None] / (dr[:, None] * dz))
    # Local diagonal preconditioning contains both ends of each edge.
    pre = []
    for k in range(2):
        diag = 1.0e-8 + 2 * angular * (
            np.sum((Q if k == 0 else phi) ** 2, axis=(-1, -2))
        )
        if k == 0:
            diag += vol * (lam * 4 * v2 + zeta * 0.5 * v2**2)
        for a in range(2):
            w = hop[k][a][..., 0, 0]
            diag[start[a]] += 2 * w
            diag[end[a]] += 2 * w
        sc = 1 / np.sqrt(diag)
        sc[-1] = 0
        sc[:, [0, -1]] = 0
        if k == 1:
            sc[0] = 0
        pre.append(sc)
    for a in range(2):
        diag = np.full(shape, 1.0e-8)
        w = plaq[..., 0, 0]
        diag[:-1, :-1] += 2 * w
        if a == 0:
            diag[:-1, 1:] += 2 * w
        else:
            diag[1:, :-1] += 2 * w
        for k, field in enumerate([phi, Q]):
            diag[start[a]] += (
                4 * hop[k][a][..., 0, 0] * np.sum(field[start[a]] ** 2, axis=(-1, -2))
            )
        sc = 1 / np.sqrt(diag)
        if a == 0:
            sc[:, [0, -1]] = 0
            sc[-1] = 0
        else:
            sc[-1] = 0
            sc[:, -1] = 0
        pre.append(sc)
    sy, sk = real_bases()
    bases = [sy, sy, sk, sk]
    splits = np.cumsum([len(b) for b in bases])[:-1]

    def project(k, m):
        if k == 3:
            m[0] = axis_project(m[0])
        return m

    def unpack(y):
        comps = np.split(y.reshape(*shape, 16), splits, axis=-1)
        fields = [
            project(
                k, (c @ b.reshape(len(b), 9)).reshape(*shape, 3, 3) * mat_weight(pre[k])
            )
            for k, (b, c) in enumerate(zip(bases, comps))
        ]
        fields[0][0] = np.sum(
            axis_dirs * comps[0][0, :, :2].T[..., None, None], axis=0
        ) * mat_weight(pre[0][0])
        return fields

    def cayley(x):
        return (
            eye
            + (x + 0.5 * x @ x)
            / (1 + np.sum(x * x, axis=(-1, -2)) / 8)[..., None, None]
        )

    native = None
    if args.meridian_library:
        import ctypes

        native = ctypes.CDLL(str(args.meridian_library.resolve())).meridian_action
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        native.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            arr,
            arr,
            arr,
            arr,
        ]
        native.restype = None
        coefficients = np.zeros((*shape, 7))
        coefficients[..., 0] = vol
        coefficients[..., 1] = angular
        for k in range(2):
            for a in range(2):
                coefficients[..., 2 + 2 * k + a][start[a]] = hop[k][a][..., 0, 0]
        coefficients[:-1, :-1, 6] = plaq[..., 0, 0]

    def evaluate(y, parts=False):
        f, h, *x = unpack(y)
        f += phi
        h += Q
        rotations = [cayley(xi) for xi in x]
        links = [rotations[a] @ U[a] for a in range(2)]
        if native:
            fields = np.ascontiguousarray(np.stack([f, h, *links]))
            grads = np.empty_like(fields)
            energies = np.zeros(3)
            native(*shape, lam, v2, zeta, c3, coefficients, fields, grads, energies)
            gf, gh, *gu = grads
        else:
            energies, gf, gh, gu = python_action(f, h, links)
        if parts:
            return energies, f, h
        grads = [gf, gh]
        for k in range(2):
            half = (eye + rotations[k]) / 2
            grads.append(trans(half) @ gu[k] @ half)
        packed = np.concatenate(
            [
                (project(k, g).reshape(*shape, 9) @ b.reshape(len(b), 9).T)
                * pre[k][..., None]
                for k, (g, b) in enumerate(zip(grads, bases))
            ],
            axis=-1,
        )
        packed[0, :, :5] = 0.0
        packed[0, :, :2] = (
            np.sum(axis_dirs * gf[0], axis=(-1, -2)).T * pre[0][0, :, None]
        )
        return energies.sum(), packed.ravel()

    def python_action(f, h, links):
        comm = h @ f - f @ h
        mismatch = 2 * np.sum(f * f, axis=(-1, -2)) - v2
        energies = np.array([0.0, 0.0, np.sum(0.25 * lam * vol * mismatch**2)])
        energies[1] += np.sum(mat_weight(angular) * comm**2)
        gf = (
            2 * mat_weight(angular) * (h @ comm - comm @ h)
            + 2 * lam * mat_weight(vol * mismatch) * f
        )
        if zeta:
            f2 = f @ f
            diff3 = np.trace(f @ f2, axis1=-2, axis2=-1) - c3
            energies[2] += np.sum(0.5 * zeta * vol * diff3**2)
            gf = gf + 3.0 * zeta * mat_weight(vol * diff3) * f2
        gh = 2 * mat_weight(angular) * (comm @ f - f @ comm)
        gu = np.zeros_like(U)
        for k, (field, grad) in enumerate([(f, gf), (h, gh)]):
            for a, (lo, hi) in enumerate(zip(start, end)):
                u = links[a][lo]
                w = hop[k][a]
                back = u @ field[hi] @ trans(u)
                diff = field[lo] - back
                energies[1 - k] += np.sum(w * diff**2)
                twice = 2 * w * diff
                grad[lo] += twice
                grad[hi] -= trans(u) @ twice @ u
                gu[a][lo] += 2 * w * (back @ field[lo] - field[lo] @ back)
        a = links[0][:-1, :-1]
        b = links[1][1:, :-1]
        c = links[0][:-1, 1:]
        e = links[1][:-1, :-1]
        P = a @ b @ trans(c) @ trans(e)
        energies[0] += np.sum(plaq * (eye - P) ** 2)
        flux = plaq * (P - trans(P))
        gu[0][:-1, :-1] += flux
        gu[1][1:, :-1] += trans(a) @ flux @ a
        gu[0][:-1, 1:] -= trans(e) @ flux @ e
        gu[1][:-1, :-1] -= flux
        return energies, gf, gh, gu

    y0 = np.zeros((*shape, 16)).ravel()
    initial, g0 = evaluate(y0)
    rng = np.random.default_rng(61)
    delta = rng.normal(size=y0.size) / np.sqrt(y0.size)
    fd = (evaluate(1.0e-5 * delta)[0] - evaluate(-1.0e-5 * delta)[0]) / 2.0e-5
    err = abs(fd - g0 @ delta)
    if err > 5.0e-7:
        raise RuntimeError(f"axial functional derivative mismatch {err=}")
    from scipy.optimize import Bounds

    lower = np.full((*shape, 16), -np.inf)
    upper = np.full_like(lower, np.inf)
    floor = args.pin_floor * np.minimum(axis_gaps, 1.0)
    lower[0, 1:-1, :2] = (floor - axis_gaps)[1:-1] / pre[0][0, 1:-1, None]
    for j, k in enumerate(pins):
        lower[0, k, j] = upper[0, k, j] = 0.0
    bounds = Bounds(lower.ravel(), upper.ravel())
    ans = minimize(
        evaluate,
        y0,
        jac=True,
        bounds=bounds,
        method="L-BFGS-B",
        options=dict(maxiter=args.steps, ftol=2.0e-13, gtol=2.0e-7, maxcor=8),
    )
    energies, f, h = evaluate(ans.x, True)
    ext = cylinder_exterior(
        rho[-1], z[-1], d, [r["scalar_charge"] for r in row["roots"][:2]]
    )
    total = energies.sum() / 2 + sum(ext) / (4 * np.pi)
    target = sum(r["f"] * r["gap"] for r in row["roots"][:2])
    vals, vec = np.linalg.eigh(f[0])
    generator = np.diagonal(trans(vec) @ h[0] @ vec, axis1=-2, axis2=-1)
    mid = int(np.argmin(abs(z - (z[pins[0]] + z[pins[1]]) / 2)))
    data = dict(
        mesh=list(shape),
        box=args.box,
        ratio=ratio,
        eta=eta,
        d=d,
        pins_z=z[pins].tolist(),
        central_spacing=[dr.min(), dz.min()],
        pin_gaps=[float(np.diff(vals[k])[j]) for j, k in enumerate(pins)],
        crossing_charges=[
            (generator[min(k + 1, len(z) - 1)] - generator[max(k - 1, 0)]).tolist()
            for k in pins
        ],
        total_charge=(generator[-1] - generator[0]).tolist(),
        lower_charge=(generator[mid] - generator[0]).tolist(),
        upper_charge=(generator[-1] - generator[mid]).tolist(),
        initial_4pi=initial / 2,
        interior_components_4pi=(energies / 2).tolist(),
        exterior_4pi=(ext / (4 * np.pi)).tolist(),
        energy_4pi=total,
        U_4pi=total - target,
        unit_GeV=row["mW1_GeV"] / ALPHA,
        iterations=ans.nit,
        stop=ans.message,
        max_gradient=float(np.max(abs(ans.jac))),
        gradient_test=err,
    )
    projected = ans.jac.copy()
    projected[(ans.x <= bounds.lb + 1.0e-10) & (projected > 0)] = 0
    projected[(ans.x >= bounds.ub - 1.0e-10) & (projected < 0)] = 0
    data.update(
        pin_method="ordered axis gaps",
        pin_floor=args.pin_floor,
        max_projected_gradient=float(np.max(abs(projected))),
        active_axis_gap_bounds=int(
            np.sum(
                ans.x.reshape(*shape, 16)[0, 1:-1, :2] <= lower[0, 1:-1, :2] + 1.0e-8
            )
        )
        - 2,
    )
    if eta_theta:
        data.update(
            eta_theta=eta_theta,
            mH_minus_GeV=float(row.get("mH_minus_GeV", coup["mu_minus"] * row["mW1_GeV"])),
            mH_plus_GeV=float(row.get("mH_plus_GeV", coup["mu_plus"] * row["mW1_GeV"])),
        )
    write_data(args.output, data)


def gapped_taub_nut_spectrum(row, knots):
    """Bound s=0 Taub-NUT spectrum and 2p->1s dual-E1 widths for a gapped curve."""
    from scipy.interpolate import PchipInterpolator
    from scipy.linalg import eigh_tridiagonal
    from scipy.optimize import minimize_scalar

    w1 = row["mW1_GeV"]
    d_knots = np.array([0.0, *[k["d"] for k in knots]])
    u_values = np.array([-row["B_GeV"], *[k["U_GeV"] for k in knots]])
    t_knots = np.r_[d_knots / (1.0 + d_knots), 1.0]
    tail_amp = row["coulomb_12"] * w1

    # Primary dipole-free compactification: sqrt(1 + d^2) * U(d).
    spline_sq = PchipInterpolator(
        t_knots, np.r_[np.sqrt(1.0 + d_knots**2) * u_values, tail_amp]
    )
    # Secondary compactification (1 + d) * U(d) to gauge interpolation sensitivity.
    spline_lin = PchipInterpolator(
        t_knots, np.r_[(1.0 + d_knots) * u_values, tail_amp]
    )

    def potential_sq(r):
        d = r * w1
        return spline_sq(d / (1.0 + d)) / np.sqrt(1.0 + d**2)

    def potential_lin(r):
        d = r * w1
        return spline_lin(d / (1.0 + d)) / (1.0 + d)

    min_res = minimize_scalar(potential_sq, bounds=(0.0, 20.0), method="bounded")
    r_min = float(min_res.x)
    u_min = float(min_res.fun)
    if u_values[0] <= u_min:
        r_min, u_min = 0.0, float(u_values[0])

    def solve_grid(pot_fn, n_pts=8001, r_end=60.0):
        r_scale = 1.0e-4
        mesh = r_scale * np.expm1(np.linspace(0.0, np.log1p(r_end / r_scale), n_pts))
        h = np.diff(mesh)
        r = mesh[1:-1]
        mean = 0.5 * (h[:-1] + h[1:])
        weight = mean * (1.0 + R0 / r)
        ur = pot_fn(r)
        states = {}
        for j in (0, 1, 2):
            diag = (1.0 / h[:-1] + 1.0 / h[1:] + mean * j * (j + 1) / r**2) / (
                2.0 * MU * weight
            ) + ur
            off = -1.0 / (2.0 * MU * h[1:-1] * np.sqrt(weight[:-1] * weight[1:]))
            en, vec = eigh_tridiagonal(
                diag, off, select="i", select_range=(0, 2), lapack_driver="stebz"
            )
            states[j] = (r, ur, en, vec)
        return states

    primary = solve_grid(potential_sq, n_pts=8001, r_end=60.0)
    refined = solve_grid(potential_sq, n_pts=14001, r_end=120.0)
    alt_fit = solve_grid(potential_lin, n_pts=8001, r_end=60.0)

    letter = {0: "s", 1: "p", 2: "d"}
    bound_levels = []
    for j in (0, 1, 2):
        r, ur, en, vec = primary[j]
        en_ref = refined[j][2]
        en_alt = alt_fit[j][2]
        for nr_idx in range(3):
            e_val = float(en[nr_idx])
            if e_val >= 0.0:
                continue
            q = vec[:, nr_idx]
            n_prin = j + 1 + nr_idx
            mean_r = float(r @ (q * q))
            rms_r = float(np.sqrt((r * r) @ (q * q)))
            u_expect = float(ur @ (q * q))
            kin = float(e_val - u_expect)
            bound_levels.append(
                dict(
                    orbital=f"{n_prin}{letter[j]}",
                    n=n_prin,
                    j=j,
                    s=0,
                    radial_nodes=nr_idx,
                    degeneracy=2 * j + 1,
                    energy_GeV=e_val,
                    binding_GeV=-e_val,
                    mean_r_GeV_inv=mean_r,
                    rms_r_GeV_inv=rms_r,
                    kinetic_GeV=kin,
                    v_rms_over_c=float(np.sqrt(max(0.0, 2.0 * kin / MU))),
                    mesh_shift_GeV=float(abs(e_val - en_ref[nr_idx])),
                    interp_shift_GeV=float(abs(e_val - en_alt[nr_idx])),
                )
            )

    # Dual-E1 2p -> 1s radiative transition on Taub-NUT.
    r0_grid, _, en0, vec0 = primary[0]
    _, _, en1, vec1 = primary[1]
    photon_2p_1s = None
    if en0[0] < 0.0 and en1[0] < 0.0 and en1[0] > en0[0]:
        q_1s = vec0[:, 0]
        q_2p = vec1[:, 0]
        dipole_r = float(abs(np.sum(r0_grid * q_1s * q_2p)))
        omega = float(en1[0] - en0[0])
        alpha_vis = 0.75 / ALPHA
        alpha_hidden = 0.25 / ALPHA * ((M2 - M1) / (M2 + M1)) ** 2
        pref = (4.0 / 9.0) * omega**3 * dipole_r**2
        w_vis = float(pref * alpha_vis)
        w_hid = float(pref * alpha_hidden)
        hbar_GeV_s = 6.582119569e-25
        photon_2p_1s = dict(
            photon_GeV=omega,
            dipole_radial_GeV_inv=dipole_r,
            width_visible_GeV=w_vis,
            width_hidden_GeV=w_hid,
            width_total_GeV=w_vis + w_hid,
            photon_lifetime_s=float(hbar_GeV_s / (w_vis + w_hid)),
            visible_only_lifetime_s=float(hbar_GeV_s / w_vis),
            width_over_spacing=float((w_vis + w_hid) / omega),
            omega_times_Rhalf1=float(omega * row["roots"][0]["Rhalf_GeV_inv"]),
            splitting_2p_minus_2s_GeV=float(en1[0] - en0[1]),
        )

    return dict(
        eta=row["eta"],
        eta_theta=row["eta_theta"],
        mH_minus_GeV=row["mH_minus_GeV"],
        mH_plus_GeV=row["mH_plus_GeV"],
        B_coincident_GeV=row["B_GeV"],
        contact_GeV=float(u_values[0]),
        potential_min_GeV=u_min,
        potential_min_r_GeV_inv=r_min,
        tail_coefficient=row["coulomb_12"],
        knots=knots,
        levels=bound_levels,
        photon_2p_1s=photon_2p_1s,
    )


def spectrum_from_curve(row, knots):
    from scipy.interpolate import PchipInterpolator
    from scipy.linalg import eigh_tridiagonal

    # The field separation d is in inverse light W masses. Compactification
    # interpolates (1+d)U, preserving both signs and the Coulomb coefficient.
    w1 = row["mW1_GeV"]
    d = np.array([0.0, *[k["d"] for k in knots]])
    values = np.array([-row["B_GeV"], *[k["U_GeV"] for k in knots]])
    t = np.r_[d / (1 + d), 1.0]
    amp = np.r_[(1 + d) * values, row["coulomb_12"] * w1]
    spline = PchipInterpolator(t, amp)

    def potential(r):
        d = r * w1
        return spline(d / (1 + d)) / (1 + d)

    box_data = []
    for end in [30.0, 90.0, 270.0]:
        # Linear finite elements for u=rR, mass-lumped in the physical
        # inner product. Positive box eigenvalues approach the continuum.
        mesh = R0 * np.expm1(np.linspace(0, np.log1p(end / R0), 3601))
        h = np.diff(mesh)
        r = mesh[1:-1]
        mean = (h[:-1] + h[1:]) / 2
        weight = mean * (1 + R0 / r)
        levels = {}
        for j in [0, 1]:
            diag = (1 / h[:-1] + 1 / h[1:] + mean * j * (j + 1) / r**2) / (
                2 * MU * weight
            ) + potential(r)
            off = -1 / (2 * MU * h[1:-1] * np.sqrt(weight[:-1] * weight[1:]))
            en, vec = eigh_tridiagonal(
                diag, off, select="i", select_range=(0, 1), lapack_driver="stebz"
            )
            levels[str(j)] = [
                dict(energy_GeV=v, rms_GeV_inv=np.sqrt((r * r) @ (q * q)))
                for v, q in zip(en, vec.T)
            ]
        box_data.append(dict(box_GeV_inv=end, levels=levels))
    return dict(
        eta=row["eta"],
        contact_GeV=values[0],
        knots=knots,
        tail_coefficient=row["coulomb_12"],
        nonnegative_interpolant=bool(min(amp) >= 0),
        box_spectrum=box_data,
    )


def collect():
    p = argparse.ArgumentParser(
        description="Combine radial, field and spectral calculations."
    )
    p.add_argument("output", type=Path)
    for key in ["ll", "radial", "physical", "tail"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--gapped", type=Path, help="optional gapped 1D BVP survey JSON")
    p.add_argument("--fields", type=Path, nargs="+", required=True)
    args = p.parse_args(sys.argv[2:])

    def load(path):
        return json.loads(path.read_text())

    radial_data = load(args.radial)
    sm = load(args.physical)
    fixed = [
        r for r in radial_data["fixed_masses"] if abs(r["eta"] - sm["eta"]) > 1.0e-5
    ]
    fixed.append(sm)
    radial_data["fixed_masses"] = fixed
    fields = [load(path) for path in args.fields]
    axial = sorted(
        [x for x in fields if "mesh" in x],
        key=lambda x: (
            x.get("eta_theta", 0.0),
            x["eta"],
            x["ratio"],
            x["d"],
            x["box"],
            x["mesh"],
        ),
    )
    three = sorted(
        [x for x in fields if "sector" in x],
        key=lambda x: (x["sector"], x["eta"], x["d"], x["n"]),
    )
    curves = []
    for row in fixed:
        eta = row["eta"]
        if eta not in [0.1, 0.3, 1.0, 2.0, sm["eta"]]:
            continue
        samples = {}
        for x in axial:
            if x.get("eta_theta", 0.0) != 0.0:
                continue
            if x.get("pin_method") != "ordered axis gaps":
                continue
            if (
                abs(x["eta"] - eta) > 1.0e-8
                or abs(x["ratio"] - row["gap_ratio"]) > 1.0e-6
            ):
                continue
            charges = np.array(x["crossing_charges"])
            if np.max(abs(charges - [[-1, 1, 0], [0, -1, 1]])) > 1.0e-5:
                continue
            refs = [
                v
                for v in axial
                if v["eta"] == 0
                and abs(v["ratio"] - x["ratio"]) < 1.0e-6
                and v["mesh"] == x["mesh"]
                and v["box"] == x["box"]
                and v["d"] == x["d"]
                and v.get("pin_method") == x["pin_method"]
                and abs(v["pin_floor"] - x["pin_floor"]) < 1.0e-10
                and np.max(
                    abs(np.array(v["crossing_charges"]) - [[-1, 1, 0], [0, -1, 1]])
                )
                < 1.0e-5
            ]
            if not refs:
                continue
            ref = min(refs, key=lambda v: v["max_gradient"])
            sample = dict(
                d=x["d"],
                mesh=x["mesh"],
                box=x["box"],
                U_GeV=(x["U_4pi"] - ref["U_4pi"]) * x["unit_GeV"],
                raw_GeV=x["U_4pi"] * x["unit_GeV"],
                gradient=x["max_projected_gradient"],
                pin_separation=x["pins_z"][1] - x["pins_z"][0],
            )
            samples.setdefault(x["d"], []).append(sample)
        knots = []
        for d, variants in sorted(samples.items()):
            fine = max(variants, key=lambda v: (v["mesh"][0], -v["gradient"]))
            others = [v["U_GeV"] for v in variants if v != fine]
            knots.append(dict(**fine, other_mesh_or_box_GeV=others))
        if knots:
            curves.append(spectrum_from_curve(row, knots))
    gapped_radial_data = load(args.gapped) if args.gapped else None
    gapped_curves = []
    if gapped_radial_data:
        for row in gapped_radial_data["fixed_masses"]:
            eta, eta_theta = row["eta"], row["eta_theta"]
            samples = {}
            for x in axial:
                if x.get("pin_method") != "ordered axis gaps":
                    continue
                if (
                    abs(x["eta"] - eta) > 1.0e-8
                    or abs(x.get("eta_theta", 0.0) - eta_theta) > 1.0e-8
                    or abs(x["ratio"] - row["gap_ratio"]) > 1.0e-6
                ):
                    continue
                charges = np.array(x["crossing_charges"])
                if np.max(abs(charges - [[-1, 1, 0], [0, -1, 1]])) > 1.0e-5:
                    continue
                refs = [
                    v
                    for v in axial
                    if v["eta"] == 0
                    and v.get("eta_theta", 0.0) == 0.0
                    and abs(v["ratio"] - x["ratio"]) < 1.0e-6
                    and v["mesh"] == x["mesh"]
                    and v["box"] == x["box"]
                    and v["d"] == x["d"]
                    and v.get("pin_method") == x["pin_method"]
                    and abs(v["pin_floor"] - x["pin_floor"]) < 1.0e-10
                    and np.max(
                        abs(np.array(v["crossing_charges"]) - [[-1, 1, 0], [0, -1, 1]])
                    )
                    < 1.0e-5
                ]
                if not refs:
                    continue
                ref = min(refs, key=lambda v: v["max_gradient"])
                sample = dict(
                    d=x["d"],
                    mesh=x["mesh"],
                    box=x["box"],
                    U_GeV=(x["U_4pi"] - ref["U_4pi"]) * x["unit_GeV"],
                    raw_GeV=x["U_4pi"] * x["unit_GeV"],
                    gradient=x["max_projected_gradient"],
                    pin_separation=x["pins_z"][1] - x["pins_z"][0],
                )
                samples.setdefault(x["d"], []).append(sample)
            knots = []
            for d_val, variants in sorted(samples.items()):
                fine = max(variants, key=lambda v: (v["mesh"][0], -v["gradient"]))
                others = [v["U_GeV"] for v in variants if v != fine]
                knots.append(dict(**fine, other_mesh_or_box_GeV=others))
            if knots:
                gapped_curves.append(gapped_taub_nut_spectrum(row, knots))
    results = dict(
        conventions=dict(
            alpha_YM=ALPHA, gauge_coupling=G,
            potential="lambda*(2*Tr(Phi^2)-v^2)^2/4 + zeta*(Tr(Phi^3)-c3)^2/2",
            eta="bare norm-quartic scalar mass / light W mass",
            eta_theta="Cartan-angle cubic curvature / light W mass",
            roots_in_order=["light (1,0)", "heavy (0,1)", "embedded (1,1)"],
            radii="u(Rhalf)=1/2; physical lengths in inverse GeV",
            lattice_lengths="inverse light W mass",
            lattice_energy_unit="4*pi*light eigenvalue gap/g",
            cartesian_history="iteration, interior YM, scalar gradient, potential, max preconditioned force; energies before division by 4*pi",
            box_spectrum="Dirichlet box levels measured from the separated threshold",
        ),
        lee_lee=load(args.ll),
        radial=radial_data,
        scalar_tail_check=load(args.tail),
        axial=axial,
        cartesian=three,
        nonbps_curves=curves,
    )
    if gapped_radial_data is not None:
        results["gapped_radial"] = gapped_radial_data
        results["gapped_maghydrogen_curves"] = gapped_curves
    write_data(args.output, results)


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect()
    elif sys.argv[1:2] in (["lattice"], ["axial"]):
        lattice_cli()
    else:
        main()
