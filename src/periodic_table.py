#!/usr/bin/env python3
"""Finite-core Dirac spectra and spherical atomic structure in Compton units."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from math import ceil, factorial, pi, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.linalg import (
    LinAlgError,
    cholesky_banded,
    eigh,
    eigh_tridiagonal,
    solve_triangular,
)
from scipy.optimize import brentq, minimize
from scipy.sparse.linalg import splu
from scipy.special import (
    erf,
    eval_genlaguerre,
    eval_legendre,
    gammaincc,
    gammaln,
    roots_jacobi,
    roots_legendre,
)

MAGNETIC_ALPHA = 34.2589998
HBAR_GEV_S = 6.582119569e-25
CORE_FAMILIES = {
    "ball_drop_R30": ("ball", 30.0, 1 / 3),
    "ball_linear_R30": ("ball", 30.0, 1.0),
    "shell_drop_R18": ("shell", 18.0, 1 / 3),
    "shell_linear_R18": ("shell", 18.0, 1.0),
    "ball_soliton_drop": ("ball", 137.036, 1 / 3),
    "ball_soliton_linear": ("ball", 137.036, 1.0),
}
TABLE_Z = (*range(1, 43), 50, 70, 82)


def write_json(path, data):
    """Replace one scientific result only after the full strict JSON is ready."""
    path = Path(path)
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(mode="w", dir=path.parent, delete=False)
    staging = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


class GroundStateElements:
    """Schur complement of the lower radial Dirac equation in the 1s channel."""

    def __init__(self, coupling, radius, profile, cells):
        if not (coupling > 0 and radius > 0 and cells >= 12):
            raise ValueError(
                "positive coupling and radius, and at least 12 cells required"
            )
        self.radius = radius
        # Resolve both the regular interior and the exponential/exterior Coulomb tail.
        self.nodes = np.r_[
            np.linspace(0, radius, cells + 1),
            np.geomspace(radius, 3 * radius + 60 / coupling, cells + 1)[1:],
        ]
        dx = np.diff(self.nodes)
        unit_x, unit_w = np.polynomial.legendre.leggauss(5)
        self.left = (1 - unit_x) / 2
        self.right = (1 + unit_x) / 2
        self.inv_dx = 1 / dx
        self.r = self.nodes[:-1, None] + dx[:, None] * self.right
        if profile == "shell":
            self.v = -coupling / np.maximum(self.r, radius)
        elif profile == "ball":
            self.v = np.where(
                self.r < radius,
                -coupling * (3 - (self.r / radius) ** 2) / (2 * radius),
                -coupling / self.r,
            )
        else:
            raise ValueError(f"unsupported profile {profile!r}")
        self.weights = self.r**2 * (dx[:, None] * unit_w / 2)
        self.exterior = self.nodes[:-1] >= radius
        mass_left = self.weights @ self.left
        mass_right = self.weights @ self.right
        self.scale = 1 / np.sqrt(mass_left + np.r_[0, mass_right[:-1]])
        self.potential_diag, self.potential_off = self._local_mass(1 + self.v)
        self.mass_diag, self.mass_off = self._local_mass(1.0)

    def _local_mass(self, potential):
        wv = self.weights * potential
        left = wv @ (self.left**2)
        right = wv @ (self.right**2)
        cross = wv @ (self.left * self.right)
        return left + np.r_[0, right[:-1]], cross[:-1]

    def matrix(self, energy):
        stiff = np.sum(self.weights / (1 + energy - self.v), axis=1) * self.inv_dx**2
        diag = (
            stiff + np.r_[0, stiff[:-1]] + self.potential_diag - energy * self.mass_diag
        )
        off = -stiff[:-1] + self.potential_off - energy * self.mass_off
        return diag * self.scale**2, off * self.scale[:-1] * self.scale[1:]

    def positive(self, energy):
        # Inertia at a trial energy avoids selecting a positive box state after diving.
        diag, off = self.matrix(energy)
        try:
            cholesky_banded(
                np.vstack((diag, np.r_[off, 0.0])), lower=True, check_finite=False
            )
            return True
        except LinAlgError:
            return False

    def lowest(self, energy, vectors=False):
        diag, off = self.matrix(energy)
        return eigh_tridiagonal(
            diag,
            off,
            eigvals_only=not vectors,
            select="i",
            select_range=(0, 0),
            check_finite=False,
            tol=1e-14,
        )

    def moments(self, energy):
        _, vec = self.lowest(energy, vectors=True)
        u = np.r_[self.scale * vec[:, 0], 0.0]
        big = u[:-1, None] * self.left + u[1:, None] * self.right
        small = (np.diff(u) * self.inv_dx)[:, None] / (1 + energy - self.v)
        density = self.weights * (big**2 + small**2)
        density /= density.sum()
        return {
            "probability_outside": float(density[self.exterior].sum()),
            "mean_r_over_R": float((density * self.r).sum() / self.radius),
            "rms_r_over_R": float(np.sqrt((density * self.r**2).sum()) / self.radius),
        }


def bare_threshold_eigenvalue(coupling, radius, profile, cells=160):
    """Sign of the lowest finite-element Schur eigenvalue right at the sea edge."""
    return float(GroundStateElements(coupling, radius, profile, cells).lowest(-1.0)[0])


def bare_subcritical(coupling, radius, profile, cells=160):
    return GroundStateElements(coupling, radius, profile, cells).positive(-1.0)


def bare_ground(coupling, radius, profile, cells=160):
    elements = GroundStateElements(coupling, radius, profile, cells)
    if not elements.positive(-1.0):
        return {
            "eps_1s_over_m": None,
            "subcritical": False,
            "probability_outside": None,
            "mean_r_over_R": None,
            "rms_r_over_R": None,
        }
    if elements.positive(1.0):
        raise ArithmeticError("box does not contain a bound 1s level")
    # Bisection of the signed inertia is robust for tightly bound, tiny-radius meshes.
    low, high = -1.0, 1.0
    for _ in range(44):
        mid = (low + high) / 2
        if elements.positive(mid):
            low = mid
        else:
            high = mid
    energy = (low + high) / 2
    return {"eps_1s_over_m": energy, "subcritical": True, **elements.moments(energy)}


def depth_bounds(coupling, radius, profile):
    """Lower potential bound and an upper bound on the lowest threshold form.

    Trial large component r*j0(pi*r/(b*R)) vanishes outside b*R. The
    denominator -V in its kinetic energy is at least depth on this support.
    """
    fractions = [1.0] if profile == "shell" else [0.125, 0.25, 0.5, 0.75, 1.0]
    center_depth = coupling / radius * (1.5 if profile == "ball" else 1.0)
    trials = []
    for b in fractions:
        depth = coupling / radius * ((3 - b * b) / 2 if profile == "ball" else 1.0)
        trials.append((2 - depth + (math.pi / (b * radius)) ** 2 / depth, b))
    upper, fraction = min(trials)
    return {
        "center_depth": center_depth,
        "threshold_form_lower_bound": 2 - center_depth,
        "threshold_form_trial_upper_bound": upper,
        "trial_radius_over_R": fraction,
    }


def shell_threshold_arb(coupling):
    """Enclose a zero of the shell threshold matching determinant with Arb.

    For the large couplings used here the first crossing has 0 < kR < pi.
    The two signs are evaluated on decimal endpoints in multiprecision balls.
    """
    from flint import acb, arb, ctx

    if coupling <= math.pi:
        raise ValueError("this bracket is for a large-coupling shell")
    with ctx.workprec(max(256, int(8 * coupling) + 160)):
        a = arb(str(coupling))
        nu = 2 * acb(1 - a * a).sqrt()

        def sign(r):
            r = arb(repr(r))
            t = (a * (a - 2 * r)).sqrt()
            x = (8 * a * r).sqrt()
            bessel = acb(x).bessel_k(nu)
            # K'_nu(x) = -K_(nu-1)(x)-nu*K_nu(x)/x.
            derivative = -acb(x).bessel_k(nu - 1) - nu * bessel / x
            det = (bessel * t.cos() - (x / 2) * derivative * (t.sin() / t)).real
            if det > 0:
                return 1
            if det < 0:
                return -1
            raise ArithmeticError("threshold determinant sign unresolved")

        lo = (coupling**2 - (math.pi - 1.0e-8) ** 2) / (2 * coupling)
        hi = coupling / 2 - 1.0e-10 / coupling
        if (sign(lo), sign(hi)) != (-1, 1):
            raise ArithmeticError("shell matching endpoints have unexpected signs")
        while hi - lo > 3.0e-11:
            mid = (lo + hi) / 2
            if sign(mid) < 0:
                lo = mid
            else:
                hi = mid
        return {
            "coupling": coupling,
            "R_negative_det": repr(lo),
            "R_positive_det": repr(hi),
            "precision_bits": ctx.prec,
        }


def bare_benchmarks():
    rows = []
    for z, published in ((160, -0.296), (170, -0.664), (175, -0.883), (177, -0.978)):
        energies = [
            bare_ground(z / 137.035999084, 0.031, "shell", n)["eps_1s_over_m"]
            for n in (400, 800, 1600)
        ]
        rows.append(
            {
                "Z": z,
                "published": published,
                "eps": energies,
                "abs_difference_finest": abs(energies[-1] - published),
            }
        )
    return {
        "godunov_table_I": rows,
        "mR": 0.031,
        "cells_per_region": [400, 800, 1600],
        "shell_threshold_arb": [
            shell_threshold_arb(MAGNETIC_ALPHA * z) for z in (1, 2, 4, 9)
        ],
    }


def bare_table(cells=160):
    data = {}
    for family, (profile, base, power) in CORE_FAMILIES.items():
        rows = {}
        for z in TABLE_Z:
            radius = base * z**power
            coarse = bare_ground(MAGNETIC_ALPHA * z, radius, profile, cells)
            fine = bare_ground(MAGNETIC_ALPHA * z, radius, profile, 2 * cells)
            if coarse["subcritical"] != fine["subcritical"]:
                raise ArithmeticError(f"unresolved 1s threshold for {family}, Z={z}")
            bounds = depth_bounds(MAGNETIC_ALPHA * z, radius, profile)
            e = fine["eps_1s_over_m"]
            if e is None and bounds["threshold_form_lower_bound"] >= 0:
                raise ArithmeticError(
                    "positive lower bound contradicts computed diving"
                )
            if e is not None and bounds["threshold_form_trial_upper_bound"] < 0:
                raise ArithmeticError("negative trial energy contradicts a gap 1s")
            rows[str(z)] = {
                "radius": radius,
                "subcritical": fine["subcritical"],
                "eps_1s_over_m": e,
                **bounds,
                "mesh_energy_change": e - coarse["eps_1s_over_m"]
                if e is not None
                else None,
            }
        data[family] = rows
    return data


# First-order magnetic interaction on a spherical configuration average.
# See docs/04-periodic-table-and-inverse-design.md for conventions.


@lru_cache(maxsize=None)
def _gaunt_3j(a, b, c, ma, mb, mc):
    """Integral-j Wigner 3j from the finite Racah sum."""
    if (
        ma + mb + mc
        or max(abs(ma) - a, abs(mb) - b, abs(mc) - c) > 0
        or not abs(a - b) <= c <= a + b
    ):
        return 0.0
    fac = math.factorial
    norm = fac(a + b - c) * fac(a - b + c) * fac(-a + b + c) / fac(a + b + c + 1)
    norm *= (
        fac(a - ma)
        * fac(a + ma)
        * fac(b - mb)
        * fac(b + mb)
        * fac(c - mc)
        * fac(c + mc)
    )
    lo = max(0, b - c - ma, a + mb - c)
    hi = min(a + b - c, a - ma, b + mb)
    series = sum(
        (-1) ** z
        / (
            fac(z)
            * fac(a + b - c - z)
            * fac(a - ma - z)
            * fac(b + mb - z)
            * fac(c - b + ma + z)
            * fac(c - a - mb + z)
        )
        for z in range(lo, hi + 1)
    )
    return (-1) ** (a - b - mc) * math.sqrt(norm) * series


def _gaunt_l(kappa):
    return kappa if kappa > 0 else -kappa - 1


def _gaunt_spinor_cg(kappa, m2, spin2):
    """Coefficient of Y_(l,m-s) chi_s in the Condon–Shortley spinor."""
    ell = _gaunt_l(kappa)
    if kappa < 0:
        return math.sqrt((2 * ell + 1 + spin2 * m2) / (2 * (2 * ell + 1)))
    return -spin2 * math.sqrt((2 * ell + 1 - spin2 * m2) / (2 * (2 * ell + 1)))


@lru_cache(maxsize=None)
def _gaunt_element(ka, kb, ma, mb, k, t, scalar=False):
    """<a ma| C^k_(ma-mb-t) sigma_t |b mb>; t=-1,0,+1."""
    la, lb = _gaunt_l(ka), _gaunt_l(kb)
    M = (ma - mb) // 2 - t
    if abs(M) > k or (la + lb + k) % 2:
        return 0.0
    pref = math.sqrt((2 * la + 1) * (2 * lb + 1)) * _gaunt_3j(la, k, lb, 0, 0, 0)
    if not pref:
        return 0.0
    total = 0.0
    for sb in (-1, 1):
        sa = sb + 2 * t
        if abs(sa) != 1:
            continue
        mla, mlb = (ma - sa) // 2, (mb - sb) // 2
        if abs(mla) > la or abs(mlb) > lb:
            continue
        spin = 1.0 if scalar else (sa if t == 0 else -t * math.sqrt(2.0))
        total += (
            spin
            * _gaunt_spinor_cg(ka, ma, sa)
            * _gaunt_spinor_cg(kb, mb, sb)
            * (-1) ** mla
            * _gaunt_3j(la, k, lb, -mla, M, mlb)
        )
    return pref * total


@lru_cache(maxsize=None)
def _gaunt_coefficients(ka, kb):
    """Magnetic-sublevel sums for P_a Q_b, Q_a P_b and current divergence."""
    da, db = 2 * abs(ka), 2 * abs(kb)
    rows = []
    for k in range(abs(ka) + abs(kb) + 1):
        xx = xy = yy = ss = 0.0
        for ma in range(1 - da, da, 2):
            for mb in range(1 - db, db, 2):
                scalar = _gaunt_element(ka, kb, ma, mb, k, 0, True)
                ss += scalar * scalar
                for t in (-1, 0, 1):
                    x = _gaunt_element(ka, -kb, ma, mb, k, t)
                    y = _gaunt_element(-ka, kb, ma, mb, k, t)
                    xx += x * x
                    xy += x * y
                    yy += y * y
        if xx + yy + ss:
            rows.append((k, xx, xy, yy, ss))
    return rows


def _gaunt_triangular(lo, hi):
    """Double quadrature on r<s with half weight on the diagonal."""
    return float(np.dot(np.cumsum(lo) - 0.5 * lo, hi))


def magnetic_first_order(r, w, orbitals, alpha):
    """Return (Gaunt, full static Breit) in units of the radial Hamiltonian.

    r is a positive increasing radial grid, w weights dr. Each occupied entry
    is (kappa, q, P, Q) with normalized real radial functions and phases
    (P Omega_kappa, i Q Omega_-kappa)/r. Both energies include exchange.
    """
    r, w = np.asarray(r), np.asarray(w)
    occupied = [(int(k), q, p, s) for k, q, p, s in orbitals if q > 0]
    gaunt = retardation = 0.0
    for a, (ka, qa, pa, sa) in enumerate(occupied):
        da = 2 * abs(ka)
        for b in range(a + 1):
            kb, qb, pb, sb = occupied[b]
            db = 2 * abs(kb)
            # Factor 1/2 for unordered particles, and exact joint probability
            # of occupying a specified pair of distinct magnetic substates.
            weight = (
                0.5 * qa * (qa - 1) / (da * (da - 1)) if a == b else qa * qb / (da * db)
            )
            if not weight:
                continue
            x, y = w * pa * sb, w * sa * pb
            h = (y - x) / r
            t = (kb - ka) * (x + y) / r
            for k, xx, xy, yy, ss in _gaunt_coefficients(ka, kb):
                if xx + yy:
                    lo, hi = r**k, r ** (-k - 1)
                    kernel = (
                        xx * _gaunt_triangular(x * lo, x * hi)
                        + yy * _gaunt_triangular(y * lo, y * hi)
                        - xy
                        * (
                            _gaunt_triangular(x * lo, y * hi)
                            + _gaunt_triangular(y * lo, x * hi)
                        )
                    )
                    gaunt += 2 * alpha * weight * kernel
                if ss and a != b:
                    # After two integrations by parts the |r-s| multipoles
                    # require no derivatives of interpolated radial orbitals.
                    for u, v, c in (
                        (k, 1 - k, -1 / (2 * k - 1)),
                        (k + 2, -1 - k, 1 / (2 * k + 3)),
                    ):
                        integral = _gaunt_triangular(
                            r**u * (t - u * h), r**v * (t - v * h)
                        )
                        retardation += alpha * weight * ss * c * integral
    return gaunt, gaunt + retardation


def gaunt_first_order(r, w, orbitals, alpha):
    return magnetic_first_order(r, w, orbitals, alpha)[0]


def breit_first_order(r, w, orbitals, alpha):
    return magnetic_first_order(r, w, orbitals, alpha)[1]


def verify_magnetic_integrals(radial_points=20001):
    """Compare angular/radial exchange to independent libcint spinor integrals.

    Frozen normalized RKB spinors with deliberately unequal small components
    probe the longitudinal currents. For an open p_(3/2)^2 shell the reference
    averages all six separate two-particle determinants.
    """
    from itertools import combinations, product

    from pyscf import gto, lib
    from pyscf.scf import dhf
    from scipy.special import gamma

    exponents = (0.9, 0.7, 0.35)
    basis = [[l, [z, 1.0]] for l, z in enumerate(exponents)]
    mol = gto.M(atom="He 0 0 0", basis={"He": basis}, verbose=0)
    r = np.geomspace(5.0e-8, 30.0, radial_points)
    w = r * math.log(r[-1] / r[0]) / (radial_points - 1)
    w[[0, -1]] *= 0.5
    nao = mol.nao_2c()
    tests = {
        "s2": {-1: 2},
        "p6": {1: 2, -2: 4},
        "s2p6": {-1: 2, 1: 2, -2: 4},
        "s2p6d10": {-1: 2, 1: 2, -2: 4, 2: 4, -3: 6},
        "open_p_three_halves_2": {-2: 2},
    }
    rows = {}
    with lib.temporary_env(lib.param, LIGHT_SPEED=2.0):
        overlap = dhf.get_ovlp(mol).diagonal().real
        for label, shells in tests.items():
            possibilities = []
            orbitals = []
            columns = np.zeros((2 * nao, nao), complex)
            for k, q in shells.items():
                ell = _gaunt_l(k)
                z = exponents[ell]
                start = 2 * ell**2 + (2 * ell if k < 0 else 0)
                indices = range(start, start + 2 * abs(k))
                possibilities.append(combinations(indices, q))
                scale = 1.25 + 0.3 * k
                norm = (1 + scale**2 * overlap[nao + start]) ** -0.5
                p = (
                    norm
                    * (2 * (2 * z) ** (ell + 1.5) / gamma(ell + 1.5)) ** 0.5
                    * r ** (ell + 1)
                    * np.exp(-z * r * r)
                )
                small = (
                    scale
                    * ((ell + 1 + k) / r - 2 * z * r)
                    * p
                    / (2 * lib.param.LIGHT_SPEED)
                )
                orbitals.append((k, q, p, small))
                for idx in indices:
                    columns[idx, idx] = norm
                    columns[nao + idx, idx] = norm * scale
            reference = []
            for determinant in product(*possibilities):
                active = columns[:, [idx for inds in determinant for idx in inds]]
                dm = active @ active.conj().T
                shifts = []
                for full_breit in (False, True):
                    vj, vk = dhf._call_veff_gaunt_breit(mol, dm, 1, None, full_breit)
                    shifts.append(0.5 * np.einsum("ij,ji->", dm, vj - vk).real)
                reference.append(shifts)
            analytic = np.mean(reference, axis=0)

            def radial(rr, ww, step):
                return magnetic_first_order(
                    rr,
                    ww,
                    [(k, q, p[::step], s[::step]) for k, q, p, s in orbitals],
                    1.0,
                )

            fine = np.array(radial(r, w, 1))
            coarse = np.array(radial(r[::2], 2 * w[::2], 2))
            extrap = (4 * fine - coarse) / 3
            rows[label] = dict(
                zip(
                    ("gaunt", "breit"),
                    (
                        {
                            "libcint": float(ref),
                            "radial": float(hi),
                            "radial_extrapolated": float(rich),
                        }
                        for ref, hi, rich in zip(analytic, fine, extrap)
                    ),
                )
            )
    return {
        "unit": "Hartree",
        "light_speed_au": 2.0,
        "radial_points": radial_points,
        "shells": rows,
    }


# Magnetic hydrogen: a staggered high-order radial Dirac discretization.


def _spinor_mesh(radius, charge, nr_max, kappa, order, refine, box_scale=1.0):
    """Resolve the core surface, the Coulomb turning point, and its evanescent tail."""
    principal_scale = nr_max + max(abs(kappa), math.sqrt(charge * radius)) + 8
    box = box_scale * max(4 * radius + 90, 3.4 * principal_scale**2 / charge)
    interior_elements = max(6, math.ceil(2.1 * math.sqrt(charge * radius) / order))
    interior = np.linspace(0, radius, refine * interior_elements + 1)
    # Coulomb wavelengths scale as sqrt(r) for radial excitations. Geometric
    # growth caps relative element size for small radii in the electronic test.
    edges = list(interior)
    while edges[-1] < box:
        r = edges[-1]
        step = min(0.48 * r, 0.56 * order * math.sqrt(r / charge)) / refine
        edges.append(min(r + step, box))
    return np.array(edges)


class _HydrogenRadial:
    """Eliminate the small component in the spectral gap, where its block is invertible."""

    def __init__(
        self,
        profile,
        radius,
        charge,
        kappa,
        nr_max,
        order=7,
        refine=1,
        box_scale=1.0,
        edges=None,
    ):
        if edges is None:
            edges = _spinor_mesh(
                radius, charge, nr_max, kappa, order, refine, box_scale
            )
        self.box = float(edges[-1])
        lob = np.r_[-1.0, roots_jacobi(order - 1, 1.0, 1.0)[0], 1.0]
        lw = 2 / (order * (order + 1) * eval_legendre(order, lob) ** 2)
        gauss, gw = roots_legendre(order)
        # Barycentric Lagrange interpolation and its exact polynomial derivative.
        bary = np.array(
            [1 / np.prod(lob[j] - np.delete(lob, j)) for j in range(order + 1)]
        )
        invdiff = 1 / (gauss[:, None] - lob)
        raw = invdiff * bary
        interp = raw / raw.sum(axis=1)[:, None]
        derivative = interp * ((interp * invdiff).sum(axis=1)[:, None] - invdiff)
        half = np.diff(edges) / 2
        center = (edges[1:] + edges[:-1]) / 2
        rl = center[:, None] + half[:, None] * lob
        rs = center[:, None] + half[:, None] * gauss
        self.rs = rs.ravel()
        n_small = len(self.rs)
        self.rl = np.r_[rl[:, :-1].ravel(), edges[-1]][1:-1]
        il = np.arange(len(half))[:, None] * order + np.arange(order + 1)
        wl = np.bincount(il.ravel(), (half[:, None] * lw).ravel())
        wl_ext = np.bincount(
            il.ravel(), ((edges[:-1] >= radius)[:, None] * half[:, None] * lw).ravel()
        )
        self.ext_l = (wl_ext / wl)[1:-1]
        self.ext_s = self.rs > radius
        ws = half[:, None] * gw
        self._interp = interp
        self._il = il
        self._wl = wl
        self._ws = ws.ravel()
        deriv = (
            derivative[None, :, :] / half[:, None, None]
            + kappa * interp[None, :, :] / rs[:, :, None]
        )
        deriv *= np.sqrt(ws)[:, :, None] / np.sqrt(wl[il])[:, None, :]
        i = np.broadcast_to(np.arange(n_small).reshape(-1, order, 1), deriv.shape)
        j = np.broadcast_to(il[:, None, :], deriv.shape)
        self.D = sparse.csr_matrix(
            (deriv.ravel(), (i.ravel(), j.ravel())), shape=(n_small, n_small + 1)
        )[:, 1:-1]

        def potential(r):
            inside = (
                1.5 - 0.5 * (r / radius) ** 2 if profile == "ball" else np.ones_like(r)
            )
            return -charge * np.where(r < radius, inside / radius, 1 / r)

        self.vl = potential(self.rl)
        self.vs = potential(self.rs)
        self._index = np.arange(len(self.rl))

    def schur(self, eps):
        den = 1 + eps - self.vs
        kinetic = self.D.T @ self.D.multiply((1 / den)[:, None])
        return (kinetic + sparse.diags(1 + self.vl - eps)).tocsc()

    def count(self, eps):
        # With symmetric ordering and no permutations, LU has the same pivot
        # signs as LDL^T. Sylvester inertia counts levels strictly below eps.
        fact = splu(
            self.schur(eps),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )
        if not (
            np.array_equal(fact.perm_r, self._index)
            and np.array_equal(fact.perm_c, self._index)
        ):
            raise ArithmeticError("Uncontrolled permutation in radial inertia")
        return int(np.count_nonzero(fact.U.diagonal() < 0))

    def state(self, nr, radius, return_spinor=False):
        lo, hi = -1.0, 1.0
        if self.count(lo) > nr or self.count(hi) <= nr:
            raise ValueError("Requested branch is outside the discrete spectral gap")
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if self.count(mid) > nr:
                hi = mid
            else:
                lo = mid
        eps = 0.5 * (lo + hi)
        S = self.schur(eps)
        # Offset inverse iteration stays nonsingular for exactly representable
        # roots. Reconstruct both normalized components and test both equations.
        fac = splu(S + sparse.eye(len(self.rl), format="csc") * 1.0e-10)
        g = np.sin(np.arange(len(self.rl)) * 1.63041 + 0.23)
        for _ in range(4):
            g = fac.solve(g)
            g /= np.linalg.norm(g)
        sig = np.flatnonzero(np.abs(g) > 1.0e-6 * np.max(np.abs(g)))
        if len(sig) and g[sig[0]] < 0:
            g = -g
        f = (self.D @ g) / (1 + eps - self.vs)
        norm = np.hypot(np.linalg.norm(g), np.linalg.norm(f))
        g, f = g / norm, f / norm
        gl, fs = g * g, f * f
        residual = np.linalg.norm((1 + self.vl - eps) * g + self.D.T @ f)
        if residual > 3.0e-8:
            raise ArithmeticError(f"Radial residual {residual:g} at node {nr}")
        rmean = gl @ self.rl + fs @ self.rs
        rrms = math.sqrt(gl @ (self.rl**2) + fs @ (self.rs**2))
        info = {
            "eps_over_m1": eps,
            "mean_r_over_R": float(rmean / radius),
            "rms_r_over_R": float(rrms / radius),
            "P_exterior": float(np.clip(gl @ self.ext_l + fs @ self.ext_s, 0.0, 1.0)),
            "dirac_residual_m1": float(residual),
        }
        if not return_spinor:
            return info
        p_vert = np.r_[0.0, g / np.sqrt(self._wl[1:-1]), 0.0]
        p_gauss = (self._interp @ p_vert[self._il].T).T.ravel()
        q_gauss = f / np.sqrt(self._ws)
        return info, self.rs, self._ws, p_gauss, q_gauss


def _ho_comparison(nr, kappa, radius, charge):
    """Order omega² Foldy-Wouthuysen expansion; boundary shift uses the NR density."""
    ell = kappa if kappa > 0 else -kappa - 1
    osc = 2 * nr + ell + 1.5
    omega = math.sqrt(charge / radius**3)
    v0 = -1.5 * charge / radius
    ell_dot_sigma = -kappa - 1
    p4 = omega**2 * (osc**2 + (nr + 1) * (nr + ell + 1.5) + nr * (nr + ell + 0.5))
    mv = -p4 / 8
    darwin = 3 * omega**2 / 8
    so = omega**2 * ell_dot_sigma / 4
    sr = omega * radius**2
    logpref = gammaln(nr + 1) - gammaln(nr + ell + 1.5)

    def tail(x):
        r = math.sqrt(x / omega)
        rho = math.exp(logpref + (ell + 0.5) * math.log(x) - x)
        return (
            rho
            * eval_genlaguerre(nr, ell + 0.5, x) ** 2
            * (-charge / r - v0 - 0.5 * omega * x)
        )

    bound_shift = quad(tail, sr, np.inf, epsabs=1e-50, epsrel=3e-11)[0]
    return {
        "eps_nonrel": 1 + v0 + osc * omega,
        "omega_over_m1": omega,
        "mass_velocity_m1": mv,
        "darwin_m1": darwin,
        "spin_orbit_m1": so,
        "first_order_surface_m1": bound_shift,
        "eps_FW_plus_surface": 1 + v0 + osc * omega + mv + darwin + so + bound_shift,
    }


def _shoot_ground_state(profile, radius, charge, eps_guess):
    """Independent two-sided spinor ODE and quadrature with a hard split at R."""
    from scipy.integrate import solve_ivp

    match = (
        radius
        if profile == "shell"
        else radius
        * math.sqrt(max(0.01, min(1.0, 3 - 2 * (1 - eps_guess) * radius / charge)))
    )
    origin = min(1.0e-7, 1.0e-7 * radius)
    end = max(radius, charge / (1 - eps_guess)) + 45 / math.sqrt(1 - eps_guess**2)

    def halves(eps, dense=False):
        def rhs(r, y):
            v = (
                -charge / r
                if r >= radius
                else -charge
                / radius
                * (1.5 - 0.5 * (r / radius) ** 2 if profile == "ball" else 1.0)
            )
            g, f = y
            return [g / r + (1 + eps - v) * f, -f / r + (1 - eps + v) * g]

        v0 = -charge * (1.5 if profile == "ball" else 1.0) / radius
        opts = dict(method="DOP853", rtol=4.0e-12, atol=1.0e-13, dense_output=dense)
        left = solve_ivp(
            rhs, (origin, match), [1.0, -(eps - 1 - v0) * origin / 3], **opts
        )
        right = solve_ivp(
            rhs, (end, match), [1.0, -math.sqrt((1 - eps) / (1 + eps))], **opts
        )
        if not (left.success and right.success):
            raise ArithmeticError("Two-sided radial integration failed")
        return left, right

    def determinant(e):
        l, r = (s.y[:, -1] for s in halves(e))
        l, r = l / np.linalg.norm(l), r / np.linalg.norm(r)
        return l[0] * r[1] - l[1] * r[0]

    eps = brentq(determinant, eps_guess - 5e-5, eps_guess + 5e-5, xtol=2e-14)
    left, right = halves(eps, True)

    def prob(sol, a, b):
        scale = np.linalg.norm(sol.y[:, -1])

        def density(x):
            p, q = sol.sol(x) / scale
            return p * p + q * q

        return (
            quad(density, a, b, epsabs=1.0e-60, epsrel=4.0e-10, limit=160)[0]
            if a < b
            else 0.0
        )

    interior = prob(left, origin, match) + prob(right, match, radius)
    exterior = prob(right, radius, end)
    return {"eps_over_m1": eps, "P_exterior": exterior / (interior + exterior)}


def _hydrogen_observables(family, charge, mass, order, refine):
    """Add cavity comparisons and find the first exterior-majority s orbital."""
    from scipy.special import spherical_jn

    radius, profile, levels = family["R_m1"], family["profile"], family["levels"]
    if profile == "ball":
        for state in levels:
            if "oscillator" in state:
                # Exact inverse denominator multiplying sigma.p in the Schur equation.
                state["oscillator"]["m_eff_at_origin_over_m1"] = (
                    1 + state["eps_over_m1"] + 1.5 * charge / radius
                ) / 2
    else:
        # The kappa-pair has identical hard-wall upper radial zeros; its
        # splitting in the actual spectrum comes from matching at the surface.
        for state in levels:
            if state["N_osc"] > 5:
                continue
            ell = state["ell"]
            a, count = 1.0e-4, 0
            while count <= state["n_r"]:
                b = a + 0.65
                if spherical_jn(ell, a) * spherical_jn(ell, b) < 0:
                    root = brentq(lambda x: spherical_jn(ell, x), a, b)
                    count += 1
                a = b
            wall = -charge / radius + math.sqrt(1 + (root / radius) ** 2)
            state["hard_wall_cavity"] = {
                "upper_bessel_zero": root,
                "eps_over_m1": wall,
                "finite_minus_hard_wall_GeV": mass * (state["eps_over_m1"] - wall),
            }

    s_orbitals = {r["n_r"]: r for r in levels if r["kappa"] == -1}
    first_sample = min(nr for nr, r in s_orbitals.items() if r["P_exterior"] > 0.5)
    for nr in range(first_sample + 1):
        if nr in s_orbitals:
            continue
        solver = _HydrogenRadial(profile, radius, charge, -1, nr, order, refine)
        state = solver.state(nr, radius)
        eps = state["eps_over_m1"]
        row = {
            "n_prin": nr + 1,
            "n_r": nr,
            "kappa": -1,
            "ell": 0,
            "j": 0.5,
            "N_osc": 2 * nr,
            "E_bind_GeV": mass * (1 - eps),
            "nu_coulomb": charge * eps / math.sqrt(1 - eps * eps),
            "binding_over_nonrel_n_prin": (1 - eps) * 2 * (nr + 1) ** 2 / charge**2,
            **state,
        }
        levels.append(row)
        s_orbitals[nr] = row
    family["s_series_first_crossings"] = []
    for fraction in [0.1, 0.5]:
        nr = min(n for n, r in s_orbitals.items() if r["P_exterior"] > fraction)
        family["s_series_first_crossings"].append(
            {
                "fraction": fraction,
                "first_n_r": nr,
                "P_exterior": s_orbitals[nr]["P_exterior"],
                "previous_P_exterior": s_orbitals[nr - 1]["P_exterior"] if nr else None,
            }
        )
    # Refine every level in the requested low-energy catalogue. Use one mesh
    # for each angular channel so all radial branches have the same box.
    checks = family["mesh_refinement"]
    checked = {(row["kappa"], row["n_r"]) for row in checks}
    low = [row for row in levels if row["N_osc"] <= 5]
    for kappa in sorted({row["kappa"] for row in low}):
        orbitals = [row for row in low if row["kappa"] == kappa]
        solver = _HydrogenRadial(
            profile,
            radius,
            charge,
            kappa,
            max(row["n_r"] for row in orbitals),
            order + 1,
            refine + 1,
            1.18,
        )
        for row in orbitals:
            nr = row["n_r"]
            if (kappa, nr) in checked:
                continue
            fine = solver.state(nr, radius)
            checks.append(
                {
                    "kappa": kappa,
                    "n_r": nr,
                    **{
                        "delta_" + key: fine[key] - row[key]
                        for key in (
                            "eps_over_m1",
                            "P_exterior",
                            "mean_r_over_R",
                            "rms_r_over_R",
                        )
                    },
                }
            )
    return family


def _hydrogen_family(profile, radius, charge, mass, order, refine):
    levels, comparisons, split = [], [], []
    radial = list(range(0, 19)) + [20, 24, 32, 48, 64, 96, 128, 256]
    for kappa in [
        -1,
        1,
        -2,
        2,
        -3,
        3,
        -4,
        4,
        -5,
        5,
        -6,
        -36,
        -48,
        -64,
        -96,
        -256,
        -512,
    ]:
        ell = kappa if kappa > 0 else -kappa - 1
        nodes = (
            radial
            if kappa == -1
            else list(range((5 - ell) // 2 + 1))
            if ell <= 5
            else [0]
        )
        solver = _HydrogenRadial(
            profile, radius, charge, kappa, max(nodes), order, refine
        )
        for nr in nodes:
            state = solver.state(nr, radius)
            n = nr + ell + 1
            eps = state["eps_over_m1"]
            row = {
                "n_prin": n,
                "n_r": nr,
                "kappa": kappa,
                "ell": ell,
                "j": abs(kappa) - 0.5,
                "N_osc": 2 * nr + ell,
                "E_bind_GeV": mass * (1 - eps),
                **state,
            }
            if row["N_osc"] <= 5 and profile == "ball":
                row["oscillator"] = _ho_comparison(nr, kappa, radius, charge)
            if row["N_osc"] > 5:
                # Coulomb principal variable (= n-quantum defect in this convention).
                row["nu_coulomb"] = charge * eps / math.sqrt(1 - eps * eps)
                row["binding_over_nonrel_n_prin"] = (
                    (1 - eps) * 2 * n * n / (charge * charge)
                )
            if kappa < -charge and nr == 0:
                # Point-Coulomb circular spinor P,Q ~ r^gamma exp(-charge*r/n).
                gamma = math.sqrt(kappa * kappa - charge * charge)
                lam = charge / n
                point = gamma / n
                row["circular_point_limit"] = {
                    "eps_over_m1": point,
                    "delta_eps_finite_minus_point": eps - point,
                    "P_exterior": float(gammaincc(2 * gamma + 1, 2 * lam * radius)),
                    "mean_r_over_R": (2 * gamma + 1) / (2 * lam * radius),
                }
            levels.append(row)
    for plus in (a for a in levels if a["kappa"] > 0):
        minus = next(
            a
            for a in levels
            if a["kappa"] == -plus["ell"] - 1 and a["n_r"] == plus["n_r"]
        )
        delta = plus["eps_over_m1"] - minus["eps_over_m1"]
        split.append(
            {
                "n_r": plus["n_r"],
                "ell": plus["ell"],
                "plus_minus_GeV": mass * delta,
                "FW_interior_GeV": -mass
                * (2 * plus["ell"] + 1)
                * charge
                / (4 * radius**3)
                if profile == "ball"
                else None,
            }
        )
    # Independent discretization at changed order, node spacing AND box extent.
    for kappa, nr in [(-1, 0), (1, 1), (-1, 16), (-1, 256), (-512, 0)]:
        solver = _HydrogenRadial(
            profile, radius, charge, kappa, nr, order + 1, refine + 1, 1.18
        )
        fine = solver.state(nr, radius)
        base = next(a for a in levels if a["kappa"] == kappa and a["n_r"] == nr)
        comparisons.append(
            {
                "kappa": kappa,
                "n_r": nr,
                **{
                    "delta_" + k: fine[k] - base[k]
                    for k in [
                        "eps_over_m1",
                        "P_exterior",
                        "mean_r_over_R",
                        "rms_r_over_R",
                    ]
                },
            }
        )
    shooting = _shoot_ground_state(profile, radius, charge, levels[0]["eps_over_m1"])
    return _hydrogen_observables(
        {
            "ground_state_shooting": shooting,
            "profile": profile,
            "R_m1": radius,
            "levels": levels,
            "spin_orbit_splittings": split,
            "mesh_refinement": comparisons,
        },
        charge,
        mass,
        order,
        refine,
    )


def _circular_tail_limits(charge, mass, radii):
    """Residual-norm bounds on finite-core spectral points near the exact Coulomb sequence.

    The point circular spinor is used as a trial vector in its fixed kappa
    channel. A gap spectral point is within ||(H-E) psi|| of the trial energy.
    """
    limits = []
    for n in (512, 2048, 8192, 65536):
        gamma = math.sqrt(n * n - charge * charge)
        lam = charge / n
        gap = (charge / n) ** 2 / (1 + gamma / n)
        for radius in radii:
            # |Vfinite - Vpoint| <= charge/r inside R for both profiles.
            # The truncated inverse-square moment is a lower gamma CDF.
            # P(a,x) <= x**a/Gamma(a+1) yields a log bound without underflow.
            a, x = 2 * gamma - 1, 2 * lam * radius
            log_cdf_upper = min(0.0, a * math.log(x) - gammaln(a + 1))
            log_residual = math.log(2 * lam * charge) + 0.5 * (
                log_cdf_upper - math.log(2 * gamma * (2 * gamma - 1))
            )
            if log_residual >= math.log(gap):
                raise ArithmeticError("Residual interval touches the continuum")
            limits.append(
                {
                    "n_prin": n,
                    "n_r": 0,
                    "kappa": -n,
                    "R_m1": radius,
                    "applies_to": ["ball", "shell"],
                    "point_eps_over_m1": 1 - gap,
                    "point_E_bind_GeV": mass * gap,
                    "point_mean_r_over_R": (2 * gamma + 1) / (2 * lam * radius),
                    "point_rms_r_over_R": math.sqrt((2 * gamma + 1) * (2 * gamma + 2))
                    / (2 * lam * radius),
                    "log10_finite_core_spectral_distance_upper_m1": log_residual
                    / math.log(10.0),
                }
            )
    return limits


def hydrogen_spectrum(order=7, refine=1):
    """Complete oscillator cutoff plus selected Coulomb radial and circular series."""
    charge = 34.2589998
    mass = 1500.0
    published = [(160, -0.296), (170, -0.664), (175, -0.883), (177, -0.978)]
    benchmark = []
    for z, target in published:
        model = _HydrogenRadial("shell", 0.031, z / 137.035999084, -1, 0, 8, 2)
        eps = model.state(0, 0.031)["eps_over_m1"]
        benchmark.append(
            {"Z": z, "published": target, "computed": eps, "difference": eps - target}
        )
    families = [
        _hydrogen_family(profile, radius, charge, mass, order, refine)
        for profile, radii in [
            ("ball", [30.0, 60.0, 100.0, 137.036]),
            ("shell", [18.0, 36.0, 137.036]),
        ]
        for radius in radii
    ]
    return {
        "alpha_g": charge,
        "m1_GeV": mass,
        "large_component_polynomial_degree": order,
        "mesh_refine": refine,
        "circular_tail_spectral_bounds": _circular_tail_limits(
            charge, mass, sorted({f["R_m1"] for f in families})
        ),
        "godunov_table_I_shell_mR_0p031": benchmark,
        "families": families,
    }


# Relativistic one-magtron dual-E1 radiative transition rates and Larmor coalescence.


def _e1_reduced_c1_squared(ka, kb):
    """Exact <kappa_b || C^(1) || kappa_a>^2 without large-j factorial overflow."""
    la = ka if ka > 0 else -ka - 1
    lb = kb if kb > 0 else -kb - 1
    if (la + lb + 1) % 2:
        return 0.0
    ja, jb = abs(ka) - 0.5, abs(kb) - 0.5
    if abs(ja - jb) > 1 or ja + jb < 1:
        return 0.0
    if ja == jb + 1:
        return (2 * jb + 1) * (2 * jb + 3) / (4 * (jb + 1))
    if jb == ja + 1:
        return (2 * ja + 1) * (2 * ja + 3) / (4 * (ja + 1))
    return (2 * ja + 1) / (4 * ja * (ja + 1))


def _dual_e1_transition(
    profile,
    radius,
    charge,
    mass_GeV,
    nr_a,
    kap_a,
    nr_b,
    kap_b,
    order=9,
    refine=2,
):
    """Exact retarded relativistic dual-E1 rate in Babushkin & Coulomb gauges vs LW."""
    from scipy.special import spherical_jn

    nr_max = max(nr_a, nr_b)
    kap_max = max(abs(kap_a), abs(kap_b))
    edges = _spinor_mesh(radius, charge, nr_max, kap_max, order, refine, box_scale=1.18)
    info_a, r, w, pa, qa = _HydrogenRadial(
        profile, radius, charge, kap_a, nr_max, order, refine, edges=edges
    ).state(nr_a, radius, return_spinor=True)
    info_b, _, _, pb, qb = _HydrogenRadial(
        profile, radius, charge, kap_b, nr_max, order, refine, edges=edges
    ).state(nr_b, radius, return_spinor=True)
    ea, eb = info_a["eps_over_m1"], info_b["eps_over_m1"]
    omega = ea - eb
    if omega <= 0:
        raise ValueError(f"non-positive transition frequency {omega:g}")
    x = omega * r
    j1 = spherical_jn(1, x)
    dr_rj1 = x * spherical_jn(0, x) - j1
    i_bab = float(
        np.dot(w, dr_rj1 * (pb * pa + qb * qa) + x * j1 * (pb * qa - qb * pa))
    )
    i_coul = float(
        np.dot(
            w,
            (2 * j1 / (omega * r)) * (pb * qa - qb * pa)
            + ((kap_a - kap_b) / (omega * r)) * dr_rj1 * (pb * qa + qb * pa),
        )
    )
    dipole_r = float(np.dot(w, r * (pb * pa + qb * qa)))
    ang = _e1_reduced_c1_squared(kap_a, kap_b)
    deg_a = 2 * abs(kap_a)
    gamma_bab = 3 * charge * omega / deg_a * ang * i_bab**2
    gamma_coul = 3 * charge * omega / deg_a * ang * i_coul**2
    gamma_lw = 4 * charge * omega**3 / (3 * deg_a) * ang * dipole_r**2
    rel_gauge = abs(gamma_bab - gamma_coul) / max(gamma_bab, 1.0e-300)
    if rel_gauge > 1.0e-9:
        raise ArithmeticError(
            f"Babushkin/Coulomb E1 gauge mismatch {rel_gauge:g} at ({nr_a},{kap_a})->({nr_b},{kap_b})"
        )
    gamma_GeV = mass_GeV * gamma_bab
    gamma_lw_GeV = mass_GeV * gamma_lw
    return {
        "initial": {"n_r": nr_a, "kappa": kap_a, **info_a},
        "final": {"n_r": nr_b, "kappa": kap_b, **info_b},
        "omega_over_m1": float(omega),
        "omega_GeV": float(mass_GeV * omega),
        "omega_times_R": float(omega * radius),
        "omega_times_mean_r_initial": float(omega * info_a["mean_r_over_R"] * radius),
        "dipole_matrix_element_over_m1_inv": dipole_r,
        "retarded_babushkin_amplitude": i_bab,
        "retarded_coulomb_amplitude": i_coul,
        "relative_gauge_difference": float(rel_gauge),
        "Gamma_LW_over_m1": float(gamma_lw),
        "Gamma_LW_GeV": float(gamma_lw_GeV),
        "tau_LW_s": float(HBAR_GEV_S / gamma_lw_GeV),
        "Gamma_ret_over_m1": float(gamma_bab),
        "Gamma_ret_GeV": float(gamma_GeV),
        "tau_rad_s": float(HBAR_GEV_S / gamma_GeV),
        "retardation_ratio_ret_over_LW": float(gamma_bab / gamma_lw),
        "fractional_linewidth_Gamma_over_omega": float(gamma_bab / omega),
    }


def _point_coulomb_circular_e1(n_a, charge, mass_GeV):
    """Exact analytical Dirac point-Coulomb circular transition n -> n - 1 (n - 1 > charge)."""
    from scipy.integrate import quad
    from scipy.special import spherical_jn

    n_b = n_a - 1
    if n_b <= charge:
        return None
    ga = math.sqrt(n_a * n_a - charge * charge)
    gb = math.sqrt(n_b * n_b - charge * charge)
    ea, eb = ga / n_a, gb / n_b
    omega = ea - eb
    la, lb = charge / n_a, charge / n_b
    # Normalized circular Dirac spinors:
    # P = sqrt((1+eps)/2) * N * r^gamma * e^(-lambda r), Q = -sqrt((1-eps)/2) * N * r^gamma * e^(-lambda r)
    # where N^2 = (2*lambda)^(2*gamma+1) / Gamma(2*gamma+1).
    log_na = 0.5 * ((2 * ga + 1) * math.log(2 * la) - gammaln(2 * ga + 1))
    log_nb = 0.5 * ((2 * gb + 1) * math.log(2 * lb) - gammaln(2 * gb + 1))
    ca_p, ca_q = math.sqrt(0.5 * (1 + ea)), -math.sqrt(0.5 * (1 - ea))
    cb_p, cb_q = math.sqrt(0.5 * (1 + eb)), -math.sqrt(0.5 * (1 - eb))
    c_same = cb_p * ca_p + cb_q * ca_q
    c_skew = cb_p * ca_q - cb_q * ca_p
    lam_sum = la + lb
    gam_sum = ga + gb
    # Analytical dipole integral: int r^(ga+gb+1) e^(-(la+lb)r) dr
    log_overlap_r = (
        log_na + log_nb + gammaln(gam_sum + 2) - (gam_sum + 2) * math.log(lam_sum)
    )
    dipole_r = c_same * math.exp(log_overlap_r)

    def integrand(r):
        if r <= 0:
            return 0.0
        log_rad = log_na + log_nb + gam_sum * math.log(r) - lam_sum * r
        if log_rad < -740:
            return 0.0
        rad = math.exp(log_rad)
        x = omega * r
        j1 = float(spherical_jn(1, x))
        dr_rj1 = x * float(spherical_jn(0, x)) - j1
        return rad * (dr_rj1 * c_same + x * j1 * c_skew)

    peak = gam_sum / lam_sum
    spread = math.sqrt(gam_sum) / lam_sum
    lo = max(0.0, peak - 14 * spread)
    hi = peak + 18 * spread
    i_bab = quad(integrand, lo, hi, epsabs=1e-15, epsrel=1e-12, limit=200)[0]
    ang = _e1_reduced_c1_squared(-n_a, -n_b)
    deg_a = 2 * n_a
    gamma_ret = 3 * charge * omega / deg_a * ang * i_bab**2
    gamma_lw = 4 * charge * omega**3 / (3 * deg_a) * ang * dipole_r**2
    return {
        "n_initial": n_a,
        "n_final": n_b,
        "eps_initial_over_m1": ea,
        "eps_final_over_m1": eb,
        "omega_over_m1": omega,
        "omega_GeV": mass_GeV * omega,
        "mean_r_initial_over_m1_inv": (2 * ga + 1) / (2 * la),
        "Gamma_LW_over_m1": gamma_lw,
        "Gamma_ret_over_m1": gamma_ret,
        "Gamma_ret_GeV": mass_GeV * gamma_ret,
        "tau_rad_s": HBAR_GEV_S / (mass_GeV * gamma_ret),
        "retardation_ratio_ret_over_LW": gamma_ret / gamma_lw,
        "fractional_linewidth_Gamma_over_omega": gamma_ret / omega,
        "bohr_nr_asymptotic_Gamma_over_m1": (2.0 / 3.0) * charge**5 / (n_a**5),
    }


def classical_larmor_timescales(
    r_over_m1,
    R_core_over_m1,
    alpha_g=MAGNETIC_ALPHA,
    Z=1,
    m1_GeV=1500.0,
    mass_ratio=20.0 / 3.0,
):
    """Classical unequal-species magnetic-dipole Larmor timescales (in Compton & SI units).

    For charges -g_D (mass m1) and +Z g_D (mass m2) on a circular orbit of separation r,
    the CM magnetic dipole is d_m = -g_D * eta_dip * r with eta_dip = (m2 + Z m1)/(m1 + m2)
    (identically 1 for Z = 1 at any mass ratio). Radiated power is
    P_Larmor = (2/3) alpha_g eta_dip^2 (Z alpha_g / (mu r^2))^2.
    """
    out = {}
    for label, mu_over_m1, eta_dip in (
        ("clamped_nucleus", 1.0, 1.0),
        (
            "two_body_m2_over_m1_6p67",
            mass_ratio / (1.0 + mass_ratio),
            (mass_ratio + Z) / (1.0 + mass_ratio),
        ),
    ):
        # Instantaneous orbital energy-decay time |E|/P_Larmor = 3 mu^2 r^3 / (4 Z alpha_g^2 eta_dip^2)
        tau_energy_m1 = (
            3.0 * (mu_over_m1**2) * (r_over_m1**3) / (4.0 * Z * (alpha_g**2) * (eta_dip**2))
        )
        # Integrated inspiral coalescence time int_{R_core}^r dr/(|dr/dt|) = mu^2 (r^3 - R_core^3) / (4 Z alpha_g^2 eta_dip^2)
        tau_coal_origin_m1 = tau_energy_m1 / 3.0
        tau_coal_core_m1 = (
            (mu_over_m1**2)
            * max(0.0, r_over_m1**3 - R_core_over_m1**3)
            / (4.0 * Z * (alpha_g**2) * (eta_dip**2))
        )
        omega_orb_m1 = math.sqrt(Z * alpha_g / (mu_over_m1 * r_over_m1**3))
        p_larmor_m12 = (
            2.0
            * alpha_g
            * (eta_dip**2)
            * ((Z * alpha_g) ** 2)
            / (3.0 * (mu_over_m1**2) * (r_over_m1**4))
        )
        tau_single_quantum_m1 = omega_orb_m1 / p_larmor_m12
        conv_s = HBAR_GEV_S / m1_GeV
        out[label] = {
            "mu_over_m1": mu_over_m1,
            "dipole_factor_eta": eta_dip,
            "omega_orb_GeV": m1_GeV * omega_orb_m1,
            "tau_Larmor_energy_s": tau_energy_m1 * conv_s,
            "tau_Larmor_energy_GeV_inv": tau_energy_m1 / m1_GeV,
            "Gamma_Larmor_energy_GeV": m1_GeV / tau_energy_m1,
            "tau_inspiral_to_origin_s": tau_coal_origin_m1 * conv_s,
            "tau_inspiral_to_core_s": tau_coal_core_m1 * conv_s,
            "tau_single_photon_correspondence_s": tau_single_quantum_m1 * conv_s,
        }
    return out


def radiative_lifetimes(charge=MAGNETIC_ALPHA, mass_GeV=1500.0):
    """Quantum relativistic dual-E1 lifetimes across all 7 cores and circular Rydberg orbits."""
    for ka in (-4, -3, -2, -1, 1, 2, 3, 4):
        for kb in (-4, -3, -2, -1, 1, 2, 3, 4):
            ref = (
                dict(_angular_exchange(kb, ka)).get(1, 0.0)
                * (2 * abs(ka))
                * (2 * abs(kb))
            )
            if abs(_e1_reduced_c1_squared(ka, kb) - ref) > 1.0e-14:
                raise ArithmeticError("C^(1) reduced matrix element mismatch")

    alpha_e = 1.0 / 137.035999084
    me_GeV = 0.00051099895000
    nr_exact = (2.0 / 3.0) ** 8 * alpha_e**5
    h_bench = {}
    for label, kap_a in (("2p3_2_to_1s1_2", -2), ("2p1_2_to_1s1_2", 1)):
        tr = _dual_e1_transition("ball", 1.0e-4, alpha_e, me_GeV, 0, kap_a, 0, -1, 9, 2)
        h_bench[label] = {
            "Gamma_ret_over_me": tr["Gamma_ret_over_m1"],
            "Gamma_LW_over_me": tr["Gamma_LW_over_m1"],
            "nonrel_exact_Gamma_over_me": nr_exact,
            "relative_shift_from_nonrel": (tr["Gamma_ret_over_m1"] - nr_exact) / nr_exact,
            "rate_s_inv": HBAR_GEV_S**-1 * tr["Gamma_ret_GeV"],
            "relative_gauge_difference": tr["relative_gauge_difference"],
        }

    cores = [
        ("ball", 30.0),
        ("ball", 60.0),
        ("ball", 100.0),
        ("ball", 137.036),
        ("shell", 18.0),
        ("shell", 36.0),
        ("shell", 137.036),
    ]
    core_rows = []
    for profile, radius in cores:
        transitions = {}
        for name, kap_a in (("2p3_2_to_1s1_2", -2), ("2p1_2_to_1s1_2", 1)):
            coarse = _dual_e1_transition(
                profile, radius, charge, mass_GeV, 0, kap_a, 0, -1, order=8, refine=1
            )
            fine = _dual_e1_transition(
                profile, radius, charge, mass_GeV, 0, kap_a, 0, -1, order=9, refine=2
            )
            fine["mesh_relative_Gamma_change"] = abs(
                fine["Gamma_ret_over_m1"] - coarse["Gamma_ret_over_m1"]
            ) / fine["Gamma_ret_over_m1"]
            transitions[name] = fine
        core_rows.append(
            {"profile": profile, "R_m1": radius, "transitions": transitions}
        )

    circular_point = {
        str(n): _point_coulomb_circular_e1(n, charge, mass_GeV)
        for n in (36, 50, 100, 164, 200)
    }
    circular_rows = []
    for n in (36, 50, 100):
        for profile, radius in cores:
            coarse = _dual_e1_transition(
                profile, radius, charge, mass_GeV, 0, -n, 0, -(n - 1), order=8, refine=1
            )
            fine = _dual_e1_transition(
                profile, radius, charge, mass_GeV, 0, -n, 0, -(n - 1), order=9, refine=2
            )
            r_mean = fine["initial"]["mean_r_over_R"] * radius
            larmor = classical_larmor_timescales(
                r_mean, radius, alpha_g=charge, Z=1, m1_GeV=mass_GeV
            )
            circular_rows.append(
                {
                    "n_initial": n,
                    "n_final": n - 1,
                    "profile": profile,
                    "R_m1": radius,
                    "mean_r_initial_m1": r_mean,
                    "mean_r_over_R": fine["initial"]["mean_r_over_R"],
                    "P_exterior_initial": fine["initial"]["P_exterior"],
                    "mesh_relative_Gamma_change": abs(
                        fine["Gamma_ret_over_m1"] - coarse["Gamma_ret_over_m1"]
                    )
                    / fine["Gamma_ret_over_m1"],
                    "quantum_dual_E1": fine,
                    "classical_Larmor": larmor,
                    "ratio_tau_Larmor_clamped_over_tau_rad": (
                        larmor["clamped_nucleus"]["tau_Larmor_energy_s"]
                        / fine["tau_rad_s"]
                    ),
                    "ratio_tau_single_photon_Larmor_over_tau_rad": (
                        larmor["clamped_nucleus"]["tau_single_photon_correspondence_s"]
                        / fine["tau_rad_s"]
                    ),
                }
            )

    return {
        "alpha_g": charge,
        "m1_GeV": mass_GeV,
        "hbar_GeV_s": HBAR_GEV_S,
        "conventions": {
            "operator": "Exact relativistic electric-dipole (dual-E1, J=1) multipole operator in Babushkin (length) and Coulomb (velocity) gauges with full spherical Bessel j_1(omega*r) retardation, vs long-wavelength dipole r.",
            "classical_Larmor": "tau_Larmor_energy = 3*mu^2*r^3/(4*Z*alpha_g^2*eta_dip^2) is the instantaneous |E|/P_Larmor decay timescale; integrated inspiral to the origin is tau_Larmor_energy/3, and tau_single_photon_correspondence = hbar*omega_orb/P_Larmor approaches tau_rad = hbar/Gamma_ret at n >> alpha_g.",
            "overdamped_rydberg_regime": "Because Gamma_(n->n-1)/omega_(n->n-1) ~ (2/3)*alpha_g^3/n^2, circular Rydberg levels below n ~ sqrt((2/3)*alpha_g^3) ~= 164 have natural radiative width exceeding their level spacing.",
        },
        "ordinary_hydrogen_benchmark": h_bench,
        "core_oscillator_2p_to_1s": core_rows,
        "point_coulomb_circular_reference": circular_point,
        "circular_rydberg_delta_n_minus_1": circular_rows,
    }


# Spherical average-of-configuration Dirac--Hartree--Fock in Compton units.


def _large_l(kappa):
    return kappa if kappa > 0 else -kappa - 1


@lru_cache(maxsize=None)
def _angular_exchange(a, b):
    """Squared Wigner 3j(ja,k,jb;1/2,0,-1/2), including electric parity."""
    ja, jb = abs(a) - 0.5, abs(b) - 0.5
    multipoles = []
    for k in range(int(abs(ja - jb)), int(ja + jb) + 1):
        if (_large_l(a) + _large_l(b) + k) % 2:
            continue

        def fac(x):
            return factorial(int(x))

        tri = (
            fac(ja + k - jb)
            * fac(ja - k + jb)
            * fac(-ja + k + jb)
            / fac(ja + k + jb + 1)
        )
        norm = (
            tri
            * fac(ja + 0.5)
            * fac(ja - 0.5)
            * fac(k) ** 2
            * fac(jb + 0.5)
            * fac(jb - 0.5)
        )
        total = 0.0
        for t in range(int(ja + k + jb) + 1):
            args = (
                t,
                ja + k - jb - t,
                ja - 0.5 - t,
                k - t,
                jb - k + 0.5 + t,
                jb - ja + t,
            )
            if min(args) >= 0:
                total += (-1) ** t / math.prod(fac(v) for v in args)
        if total:
            multipoles.append((k, norm * total**2))
    return tuple(multipoles)


class RadialDHF:
    """Staggered-grid radial Dirac operator. P at vertices, Q at cell centers."""

    def __init__(self, Z, R, profile, alpha, grid, mesh="standard"):
        if Z < 1 or R <= 0 or alpha <= 0 or grid < 24:
            raise ValueError("DHF requires positive charge, radius, coupling and at least 24 cells")
        if mesh not in ("standard", "surface"):
            raise ValueError(f"unknown DHF radial mesh {mesh!r}")
        self.Z, self.R, self.alpha, self.profile = Z, R, alpha, profile
        # For very small physical cores resolve the compact orbitals and the
        # valence tail on an exponential mesh; a core boundary can be off-grid
        # only when it lies below the first mesh cell.
        atomic_scale = max(1.0 / (Z * alpha), R * 0.06)
        extent = max(3.0 * R, 20.0 * max(1.0, Z ** (1 / 3)) / alpha)
        if profile == "gaussian" and alpha < 1:
            extent = max(extent, 24.0 / alpha)
        if mesh == "surface":
            from scipy.optimize import brentq

            if profile != "shell":
                raise ValueError("surface mesh requires the shell profile")
            n_in = max(12, round(grid * 0.56))
            # Balancing kinetic energy against the exterior linearized field
            # gives the boundary-layer length (R^2/(Z*alpha))^(1/3).
            width = (R**2 / (Z * alpha)) ** (1 / 3)

            def interval(length, n):
                y = np.linspace(0, 1, n + 1)
                ratio = length / width

                def coord(x):
                    return 0.35 * x + 0.65 * np.log1p(ratio * x) / np.log1p(ratio)

                return (
                    length
                    * np.r_[
                        0.0,
                        [brentq(lambda x: coord(x) - u, 0.0, 1.0) for u in y[1:-1]],
                        1.0,
                    ]
                )

            vertices = np.r_[
                R - interval(R, n_in)[::-1], R + interval(extent - R, grid - n_in)[1:]
            ]
        elif mesh != "standard":
            raise ValueError("unknown radial mesh")
        elif R > 0.15 * extent:
            # Inside-out mesh also resolves the shell surface layer for R >> 1.
            n_in = max(12, round(grid * 0.58))
            n_out = grid - n_in
            t = np.linspace(0, 1, n_in + 1)
            inside = R * (t - 0.72 * np.sin(2 * np.pi * t) / (2 * np.pi))
            t = np.linspace(0, 1, n_out + 1)[1:]
            outside = R + (extent - R) * np.expm1(3 * t) / np.expm1(3.0)
            vertices = np.r_[inside, outside]
        else:
            t = np.linspace(0, 1, grid + 1)
            vertices = atomic_scale * np.expm1(np.log1p(extent / atomic_scale) * t)
        self.vertices = vertices
        dr = np.diff(vertices)
        self.wp = (dr[:-1] + dr[1:]) * 0.5
        self.wq = dr
        self.rp = vertices[1:-1]
        self.rq = (vertices[:-1] + vertices[1:]) * 0.5
        self.r = np.r_[self.rp, self.rq]
        self.nsea = len(self.rq)
        self.np = len(self.rp)
        r = self.r
        if profile == "ball":
            v = np.where(r < R, (1.5 - 0.5 * (r / R) ** 2) / R, 1.0 / r)
        elif profile == "shell":
            v = 1 / np.maximum(r, R)
        elif profile == "gaussian":
            v = erf(r / R) / r
        else:
            raise ValueError(profile)
        self.nuclear = -Z * alpha * v
        self.beta = np.r_[np.ones(self.np), -np.ones(self.nsea)]
        # Six-point midpoint formulas approach the continuum derivative from
        # a staggered mesh (the centered difference on one mesh has a doubler).
        deriv = np.zeros((len(dr), len(vertices)))
        interp = np.zeros_like(deriv)
        for i, x in enumerate(self.rq):
            start = min(max(i - 2, 0), len(vertices) - 6)
            idx = np.arange(start, start + 6)
            u = (vertices[idx] - x) / dr[i]
            powers = u[None, :] ** np.arange(6)[:, None]
            rhs = np.eye(6)[:, :2]
            coeff = np.linalg.solve(powers, rhs)
            interp[i, idx], deriv[i, idx] = coeff[:, 0], coeff[:, 1] / dr[i]
        scale = np.sqrt(self.wq[:, None] / self.wp[None, :])
        self.deriv = deriv[:, 1:-1] * scale
        self.over_r = interp[:, 1:-1] * (scale / self.rq[:, None])
        self.h = {}
        self.kernels = {0: alpha / np.maximum.outer(r, r)}
        self.ratio = np.minimum.outer(r, r) / np.maximum.outer(r, r)
        self.ks = {}

    def core(self, k):
        if k not in self.h:
            h = np.diag(self.beta + self.nuclear)
            t = self.deriv + k * self.over_r
            h[self.np :, : self.np] = t
            h[: self.np, self.np :] = t.T
            self.h[k] = h
        return self.h[k]

    def exchange_kernel(self, k, b):
        if (k, b) not in self.ks:
            coeff = _angular_exchange(k, b)
            for order, _ in coeff:
                if order not in self.kernels:
                    self.kernels[order] = self.kernels[0] * self.ratio**order
            mat = sum(f * self.kernels[order] for order, f in coeff)
            self.ks[k, b] = self.ks[b, k] = mat
        return self.ks[k, b]

    def diagonalize(self, f, n):
        # Strong repulsive Hartree fields can lift a small-component (sea)
        # state into the gap. Select the upper Dirac branch by its positive
        # beta expectation as well as energy. Keep roots below -1 here: an
        # occupied descending electronic root must veto the candidate.
        e, u = eigh(f, check_finite=False, driver="evd")
        upper = np.sum(u[: self.np] ** 2, axis=0) > 0.5
        idx = np.flatnonzero(upper)[:n]
        return e[idx], u[:, idx]

    def initial(self, n, k, count):
        h = self.core(k).copy()
        h.flat[:: h.shape[0] + 1] -= self.nuclear * max(0, n - 1) / self.Z
        return self.diagonalize(h, count)

    def fields(self, orbitals, config, ks):
        # Orbitals are quadrature-weighted. Kernel includes the coupling.
        rho = sum(q * orbitals[a] ** 2 for a, q in config.items())
        v = self.kernels[0] @ rho
        blocks = {}
        for k in ks:
            f = self.core(k).copy()
            f.flat[:: f.shape[0] + 1] += v
            for a, q in config.items():
                u = orbitals[a]
                f -= q * np.multiply.outer(u, u) * self.exchange_kernel(k, a[1])
            blocks[k] = f
        return v, blocks

    def corrections(self, orbitals, config):
        # The deterministic integer-occupation ensemble has probability
        # q(q-1)/[g(g-1)] of occupying two distinct m in the same subshell.
        delta = {}
        for a, q in config.items():
            k = a[1]
            u = orbitals[a]
            g = 2 * abs(k)
            coeff = (q - g) / (g - 1.0)
            if coeff:
                delta[a] = (
                    coeff
                    * u
                    * ((self.kernels[0] - self.exchange_kernel(k, k)) @ (u * u))
                )
            else:
                delta[a] = np.zeros_like(u)
        return delta

    def roothaan(self, common, orbitals, config, delta):
        blocks = {}
        for k, f0 in common.items():
            labels = [a for a in config if a[1] == k]
            if not labels:
                blocks[k] = f0
                continue
            u = np.column_stack([orbitals[a] for a in labels])
            d = np.column_stack([delta[a] for a in labels])
            ov = u.T @ d
            perp = d - u @ ov
            shifts = np.diag(np.diag(ov))
            for i, a in enumerate(labels):
                for j, b in enumerate(labels[:i]):
                    if config[a] != config[b]:
                        shifts[i, j] = shifts[j, i] = (
                            config[a] * ov[j, i] - config[b] * ov[i, j]
                        ) / (config[a] - config[b])
                    else:
                        shifts[i, j] = shifts[j, i] = (ov[j, i] + ov[i, j]) * 0.5
            blocks[k] = f0 + perp @ u.T + u @ perp.T + (u @ shifts) @ u.T
        return blocks

    def magnetic_shifts(self, config, orbitals):
        # Spinor is (P*Omega_k,i*Q*Omega_-k)/r in the continuum convention.
        # Reconstruct the two meshes on cell-centered midpoint quadrature.
        from scipy.interpolate import CubicSpline

        pgrid = self.vertices
        data = []
        for (nr, k), q in config.items():
            if q:
                u = orbitals[nr, k]
                p = CubicSpline(
                    pgrid, np.r_[0.0, u[: self.np] / np.sqrt(self.wp), 0.0]
                )(self.rq)
                small = u[self.np :] / np.sqrt(self.wq)
                norm = np.sqrt(np.dot(self.wq, p * p + small * small))
                data.append((k, q, p / norm, small / norm))
        g, b = magnetic_first_order(self.rq, self.wq, data, self.alpha)
        return float(g), float(b)

    def frozen_pairs(self, config, orbitals, candidates):
        """One-body h and pair matrix for frozen-orbital promotion ranking."""
        ks = sorted(set(k for _, k in candidates))
        _, common = self.fields(orbitals, config, ks)
        delta = self.corrections(orbitals, config)
        effective = self.roothaan(common, orbitals, config, delta)
        u = dict(orbitals)
        for k in ks:
            nrmax = max(nr for nr, kap in candidates if kap == k)
            e, v = self.diagonalize(effective[k], nrmax + 1)
            # Symmetrically orthogonalize unoccupied directions against the
            # occupied subspace; a Roothaan virtual crossing can change order.
            existing = [a for a in u if a[1] == k]
            proj = (
                np.column_stack([u[a] for a in existing])
                if existing
                else np.empty((len(v), 0))
            )
            missing = sorted(a for a in candidates if a[1] == k and a not in u)
            for a in missing:
                for col in v.T:
                    y = col - proj @ (proj.T @ col)
                    norm = np.linalg.norm(y)
                    if norm > 0.5:
                        y /= norm
                        u[a] = y
                        proj = np.column_stack([proj, y])
                        break
        labels = [a for a in candidates if a in u]
        h = {a: float(u[a] @ self.core(a[1]) @ u[a]) for a in labels}
        pair = {}
        for i, a in enumerate(labels):
            for b in labels[: i + 1]:
                x = u[a] * u[b]
                j = (u[a] ** 2) @ self.kernels[0] @ (u[b] ** 2)
                exch = x @ self.exchange_kernel(a[1], b[1]) @ x
                g = 2 * abs(a[1])
                pair[a, b] = pair[b, a] = float(
                    (j - exch) * (g / (g - 1) if a == b else 1.0)
                )
        return h, pair

    def solve_config(self, config, virtual=(), warm=None, max_iter=90, tol=1e-7):
        config = {a: int(q) for a, q in config.items() if q}
        if not config:
            return {
                "status": "converged",
                "configuration": [],
                "total_minus_rest": 0.0,
                "total": 0.0,
                "direct": 0.0,
                "exchange": 0.0,
                "onebody": 0.0,
                "orbital_energies": {},
            }, {}
        if any(
            k == 0 or nr < 0 or q < 0 or q > 2 * abs(k) for (nr, k), q in config.items()
        ):
            raise ValueError("invalid Dirac subshell occupation")
        for k in {a[1] for a in config}:
            nrs = sorted(nr for nr, kap in config if kap == k)
            if nrs != list(range(len(nrs))):
                return {"status": "radial_hole_requires_constrained_excited_state"}, {}
        n = sum(config.values())
        occupied = sorted(set(a[1] for a in config))
        nroots = {k: 1 + max(a[0] for a in config if a[1] == k) for k in occupied}
        units = {k: self.initial(n, k, v)[1] for k, v in nroots.items()}
        orbitals = {a: units[a[1]][:, a[0]] for a in config}
        if warm is not None:
            for k in occupied:
                aa = [a for a in config if a[1] == k]
                if all(a in warm for a in aa):
                    for a in aa:
                        orbitals[a] = warm[a]
        optimizer_info = None
        history = []
        prev_f = None
        last_gap_f = None
        for it in range(max_iter):
            _, common = self.fields(orbitals, config, occupied)
            delta = self.corrections(orbitals, config)
            fock = self.roothaan(common, orbitals, config, delta)
            residual = []
            for a, q in config.items():
                u = orbitals[a]
                fu = fock[a[1]] @ u
                residual.append(fu - u * np.dot(u, fu))
            max_res = max(np.linalg.norm(res) for res in residual)
            if max_res < tol and (n == 1 or self.alpha < 1):
                break
            if self.alpha >= 1 or it == max_iter - 1:
                orbitals, optimizer_info = optimize_radial_saddle(
                    self, config, orbitals, tol=tol, max_iter=max(150, max_iter)
                )
                max_res = optimizer_info["residual"]
                if not np.isfinite(max_res) or max_res >= tol:
                    info = {
                        k: (
                            None if isinstance(v, float) and not math.isfinite(v) else v
                        )
                        for k, v in optimizer_info.items()
                    }
                    return {"status": "scf_unconverged", **info}, {}
                break
            errors = []
            for k in occupied:
                aa = [a for a in config if a[1] == k]
                u = np.column_stack([orbitals[a] for a in aa])
                fu = fock[k] @ u
                w = np.array([config[a] for a in aa])
                fd = (fu * w) @ u.T
                errors.append((fd - fd.T)[np.tril_indices(len(fd), -1)])
                # Penalize empty upper-component directions, projected
                # orthogonal to the occupied spinors; leaves their true
                # stationarity equations intact.
                upper = np.eye(len(fd))[:, : self.np] - u @ u[: self.np].T
                shift = (
                    min(0.8, 0.45 * self.alpha * max(1, n) ** (1 / 3) / self.R)
                    if self.alpha > 1
                    else 0.2 * self.alpha**2
                )
                fock[k] += shift * (upper @ upper.T)
            err = np.concatenate(errors)
            history.append((fock, err))
            if len(history) > 7:
                history.pop(0)
            fs = fock
            if it >= 2:
                e = np.stack([item[1] for item in history])
                gram = e @ e.T
                gram /= max(gram.diagonal().max(), 1e-30)
                g = len(gram)
                system = np.ones((g + 1, g + 1))
                system[:g, :g] = gram + np.eye(g) * 1e-12
                system[g, g] = 0.0
                rhs = np.zeros(g + 1)
                rhs[-1] = 1.0
                weights = np.linalg.solve(system, rhs)[:g]
                if np.linalg.norm(weights, 1) < 15:
                    fs = {
                        k: sum(c * h[0][k] for c, h in zip(weights, history))
                        for k in occupied
                    }
            if prev_f is not None and (it < 5 or fs is fock):
                fs = {k: 0.35 * fs[k] + 0.65 * prev_f[k] for k in occupied}
            prev_f = fs
            ev = {k: self.diagonalize(fs[k], nr) for k, nr in nroots.items()}
            if any(ev[k][0][0] <= -1 for k in occupied):
                # A screened starting field can be subcritical while an
                # undamped early iteration is not. Continue with a screened
                # interpolation only if there is a gap at the next iterate.
                for damping in (0.25, 0.05):
                    if last_gap_f is None:
                        old = {
                            k: self.core(k)
                            - np.diag(self.nuclear * max(0, n - 1) / self.Z)
                            for k in occupied
                        }
                    else:
                        old = last_gap_f
                    trial = {
                        k: damping * fs[k] + (1 - damping) * old[k] for k in occupied
                    }
                    ev = {k: self.diagonalize(trial[k], nr) for k, nr in nroots.items()}
                    if all(ev[k][0][0] > -1 for k in occupied):
                        fs = prev_f = trial
                        break
                else:
                    return {
                        "status": "gap_branch_lost",
                        "iterations": it + 1,
                        "residual": float(max_res),
                    }, {}
            last_gap_f = fs
            orbitals = {a: ev[a[1]][1][:, a[0]] for a in config}
        else:
            return {
                "status": "scf_unconverged",
                "iterations": max_iter,
                "residual": float(max_res),
            }, {}
        all_ks = sorted(set(occupied) | set(virtual))
        v, common = self.fields(orbitals, config, all_ks)
        delta = self.corrections(orbitals, config)
        f_eff = self.roothaan(common, orbitals, config, delta)
        specs = {
            k: self.diagonalize(f_eff[k], max(nroots.get(k, 0) + 1, 3))[0]
            for k in all_ks
        }
        shells = []
        core_sum = direct_sum = exchange_sum = 0.0
        for a, q in sorted(config.items()):
            nr, k = a
            u = orbitals[a]
            rho = u * u
            core = np.dot(u, self.core(k) @ u)
            frac = (q - 2 * abs(k)) / (2 * abs(k) - 1.0)
            j = np.dot(rho, v) + frac * np.dot(rho, self.kernels[0] @ rho)
            x = np.dot(u, (common[k] - self.core(k)) @ u + delta[a]) - j
            eps = core + j + x
            # Vertex P has a finite-volume cell: split it where contact cuts it.
            edge = (self.vertices[:-1] + self.vertices[1:]) * 0.5
            p_frac = np.clip((edge[1:] - self.R) / self.wp, 0, 1)
            q_frac = np.clip((self.vertices[1:] - self.R) / self.wq, 0, 1)
            p_out = float(np.dot(rho, np.r_[p_frac, q_frac]))
            # Nonlocal exchange can impose extra nodes in the remote tail of
            # inner shells. Count resolved sign-changing lobes on the large
            # component and store their probability weights for interpretation.
            p = u[: self.np]
            transitions = np.flatnonzero(np.signbit(p[1:]) != np.signbit(p[:-1])) + 1
            lobes = [float(np.dot(chunk, chunk)) for chunk in np.split(p, transitions)]
            significant = [x for x in lobes if x > sum(lobes) * 1e-4]
            shells.append(
                {
                    "nr": nr,
                    "large_nodes_core_weight_1e_4": len(significant) - 1,
                    "largest_cell_probability": float(np.max(rho)),
                    "kappa": k,
                    "q": q,
                    "eps": float(eps),
                    "p_out": p_out,
                    "large_component_norm": float(sum(rho[: self.np])),
                    "mean_r_over_R": float(np.dot(rho, self.r) / self.R),
                }
            )
            core_sum += q * core
            direct_sum += q * j * 0.5
            exchange_sum += q * x * 0.5
        # Dilation P(r) -> sqrt(s) P(s*r) preserves norms. Its continuum
        # stationary derivative is <alpha.p> + E_ee - sum <r*dV/dr>.
        rho_total = sum(q * orbitals[a] ** 2 for a, q in config.items())
        kinetic = core_sum - np.dot(rho_total, self.beta + self.nuclear)
        if self.profile == "shell":
            r_dv = self.Z * self.alpha * np.r_[p_frac, q_frac] / self.r
        elif self.profile == "ball":
            r_dv = (
                self.Z
                * self.alpha
                * np.where(self.r < self.R, self.r**2 / self.R**3, 1 / self.r)
            )
        else:
            r_dv = (
                self.Z
                * self.alpha
                * (
                    erf(self.r / self.R) / self.r
                    - 2 * np.exp(-((self.r / self.R) ** 2)) / (np.sqrt(np.pi) * self.R)
                )
            )
        virial_nuclear = float(rho_total @ r_dv)
        virial = kinetic + direct_sum + exchange_sum - virial_nuclear
        total = core_sum + direct_sum + exchange_sum
        homo = max(shells, key=lambda a: a["eps"])
        unocc = [
            (e, nr, k)
            for k, ee in specs.items()
            for nr, e in enumerate(ee)
            if (nr, k) not in config and e > -1
        ]
        result = {
            "status": "converged",
            "iterations": it + 1,
            "residual": float(max_res),
            "configuration": shells,
            "onebody": float(core_sum),
            "direct": float(direct_sum),
            "exchange": float(exchange_sum),
            "total": float(total),
            "total_minus_rest": float(total - n),
            "neutral_1s": next(
                (a["eps"] for a in shells if a["kappa"] == -1 and a["nr"] == 0), None
            ),
            "homo_eps": homo["eps"],
            "homo_p_out": homo["p_out"],
            "homo_mean_r_over_R": homo["mean_r_over_R"],
            "n_ext": float(sum(a["q"] * a["p_out"] for a in shells)),
            "next_empty_subshell_eps": float(min(unocc)[0]) if unocc else None,
            "orbital_energies": {
                (nr, k): float(e) for k, ee in specs.items() for nr, e in enumerate(ee)
            },
        }
        result["dirac_kinetic"] = float(kinetic)
        result["nuclear_dilation"] = virial_nuclear
        result["virial_mismatch"] = float(virial)
        s_levels = [a for a in shells if a["kappa"] == -1]
        s_ground = next((a for a in s_levels if a["nr"] == 0), None)
        if not s_ground:
            result["spectroscopic_1s_status"] = "vacant"
        elif (
            s_ground["large_nodes_core_weight_1e_4"] != 0
            or s_ground["eps"] > min(a["eps"] for a in s_levels) + tol
        ):
            result["spectroscopic_1s_status"] = "ambiguous_after_orbital_relaxation"
            result["neutral_1s"] = None
        else:
            result["spectroscopic_1s_status"] = (
                "lowest_occupied_s_nodeless_in_resolved_lobes"
            )
        result["lowest_occupied_s_eps"] = min(
            (a["eps"] for a in s_levels), default=None
        )
        if optimizer_info:
            result.update(optimizer_info)
        result["homo_lumo_gap"] = (
            0.0
            if homo["q"] < 2 * abs(homo["kappa"])
            else (min(unocc)[0] - homo["eps"] if unocc else None)
        )
        if (
            min(a["eps"] for a in shells) <= -1
            or homo["eps"] >= 1
            or any(a["large_component_norm"] <= 0.5 for a in shells)
        ):
            result["status"] = "occupied_outside_gap"
        return result, orbitals


def radial_spectrum_crosscheck(spectra, grids=(40, 80), alpha=34.2589998):
    """Check both spin-orbit partners and radial indices against independent spectra."""
    rows = []
    for spectrum in spectra:
        radius, profile = spectrum["R_m1"], spectrum["profile"]
        levels = [x for x in spectrum["levels"] if x.get("N_osc", 1000) <= 5]
        for grid in grids:
            atom = RadialDHF(1, radius, profile, alpha, grid)
            blocks = {
                k: atom.diagonalize(
                    atom.core(k), 1 + max(x["n_r"] for x in levels if x["kappa"] == k)
                )
                for k in {x["kappa"] for x in levels}
            }
            errors = []
            nodes = []
            for x in levels:
                nr, k = x["n_r"], x["kappa"]
                e, v = blocks[k]
                p = v[: atom.np, nr]
                crossings = np.flatnonzero(np.signbit(p[1:]) != np.signbit(p[:-1])) + 1
                lobes = np.split(p, crossings)
                counted = sum(float(l @ l) > 1e-4 * float(p @ p) for l in lobes) - 1
                if counted != nr:
                    nodes.append(dict(n_r=nr, kappa=k, counted_nodes=counted))
                errors.append(abs(float(e[nr] - x["eps_over_m1"])))
            rows.append(
                dict(
                    profile=profile,
                    R_m1=radius,
                    cells=grid,
                    n_levels=len(errors),
                    max_abs_eps_error=max(errors),
                    max_positive_k_error=max(
                        e for e, x in zip(errors, levels) if x["kappa"] > 0
                    ),
                    nodal_disagreements=nodes,
                )
            )
    return rows


def radial_surface_crosscheck(grids=(32, 48, 64, 88)):
    """Fixed surface configuration at Z=70 to resolve the core-contact layer."""
    occupancies = [
        (-1, 2),
        (1, 2),
        (-2, 4),
        (2, 4),
        (-3, 6),
        (3, 6),
        (-4, 8),
        (4, 8),
        (-5, 10),
        (5, 10),
        (-6, 10),
    ]
    config = {(0, k): q for k, q in occupancies}
    result = []
    for grid in grids:
        atom = RadialDHF(70, 1260.0, "shell", 34.2589998, grid, mesh="surface")
        state, _ = atom.solve_config(config, tol=3e-7)
        result.append(
            dict(
                mesh="surface",
                Z=70,
                grid=grid,
                status=state["status"],
                total=state.get("total"),
                homo_p_out=state.get("homo_p_out"),
                n_ext=state.get("n_ext"),
                virial_residual=state.get("virial_mismatch"),
                minimum_curvature=state.get("minimum_relaxed_electronic_curvature"),
            )
        )
    return result


# Orbital optimization for stiff, screened configurations.


def _aoc_gradient(model, config, labels, spinors):
    """Energy and half of the Euclidean derivative per occupied magnetic state."""
    charges = np.array([config[a] for a in labels])
    core = np.column_stack(
        [model.core(a[1]) @ spinors[:, i] for i, a in enumerate(labels)]
    )
    density = spinors**2
    direct = model.kernels[0] @ (density @ charges)
    g = spinors * direct[:, None]
    for i, a in enumerate(labels):
        k = a[1]
        # Same-subshell joint probability q(q-1)/(g(g-1)), not (q/g)^2.
        correction = (config[a] - 2 * abs(k)) / (2 * abs(k) - 1)
        if correction:
            g[:, i] += correction * spinors[:, i] * (model.kernels[0] @ density[:, i])
        for j, b in enumerate(labels[: i + 1]):
            calc = model.exchange_kernel(k, b[1]) @ (spinors[:, i] * spinors[:, j])
            if i == j:
                g[:, i] -= (config[a] + correction) * spinors[:, i] * calc
            else:
                g[:, i] -= config[b] * spinors[:, j] * calc
                g[:, j] -= config[a] * spinors[:, i] * calc
    energy = np.sum((spinors * (core + 0.5 * g)) @ charges)
    return energy, core + g


def _aoc_tangent(grad, spinors):
    occupied = spinors.T @ grad
    mixing = np.tril(occupied - occupied.T, -1)
    return grad + spinors @ (mixing - occupied)


def _aoc_canonical(model, config, labels, orbitals, groups):
    """Unitary rotations within a completely occupied equal-kappa shell block."""
    _, f = _aoc_gradient(model, config, labels, orbitals)
    for k, indices in groups.items():
        filled = [i for i in indices if config[labels[i]] == 2 * abs(k)]
        if len(filled) > 1:
            u = orbitals[:, filled]
            a = u.T @ f[:, filled]
            _, rot = np.linalg.eigh((a + a.T) / 2)
            orbitals[:, filled] = u @ rot


def optimize_radial_saddle(model, config, orbitals, tol=1e-7, max_iter=180):
    """Minimize the AOC functional in an electronic subspace, then relax its projector.

    The final stopping test takes the orbital derivative in the full radial
    spinor space, including occupied/negative-sector and open/open rotations.
    """
    labels = sorted(config, key=lambda a: (a[1], a[0]))
    groups = {
        k: [i for i, a in enumerate(labels) if a[1] == k]
        for k in sorted(set(a[1] for a in labels))
    }
    charges = np.array([config[a] for a in labels])
    spinors = np.column_stack([orbitals[a] for a in labels])
    initial = {k: model.core(k) - np.diag(model.nuclear) for k in groups}
    nsteps = 0
    residual = float("inf")
    if not hasattr(model, "_free_radial_split"):
        model._free_radial_split = {}
    for k in groups:
        if k not in model._free_radial_split:
            model._free_radial_split[k] = np.linalg.eigh(initial[k])
    diagnostic = {}
    _, initial_f = _aoc_gradient(model, config, labels, spinors)
    initial_res = max(
        np.linalg.norm(
            _aoc_tangent(initial_f[:, idx] * charges[idx], spinors[:, idx])
            / charges[idx],
            axis=0,
        ).max()
        for idx in groups.values()
    )
    if initial_res < 0.025:
        u_trial, nit, err = _saddle_newton(
            model,
            config,
            labels,
            spinors.copy(),
            groups,
            tol,
            steps=7,
            diagnostics=diagnostic,
        )
        nsteps += nit
        if err < tol and "minimum_relaxed_electronic_curvature" in diagnostic:
            _aoc_canonical(model, config, labels, u_trial, groups)
            return {a: u_trial[:, i] for i, a in enumerate(labels)}, {
                "iterations": nsteps,
                "projector_iterations": 0,
                "residual": float(err),
                **diagnostic,
            }
    for outer in range(7):
        u0 = {a: spinors[:, i] for i, a in enumerate(labels)}
        _, common = model.fields(u0, config, groups)
        fock = model.roothaan(common, u0, config, model.corrections(u0, config))
        coords = {}
        start = []
        off = 0
        for k, idx in groups.items():
            # The free-particle projector is well defined even when the
            # unscreened source has already lost its 1s gap eigenvalue.
            e, v = (
                model._free_radial_split[k] if outer == 0 else np.linalg.eigh(fock[k])
            )
            frac = np.sum(v[: model.np] ** 2, axis=0)
            pos = np.sort(np.argsort(frac)[-model.np :])
            basis = v[:, pos]
            e = e[pos]
            x, r = np.linalg.qr(basis.T @ spinors[:, idx])
            x *= np.where(np.diag(r) < 0, -1.0, 1.0)
            coef = max(0.00005, min(0.5, model.alpha / model.R * 0.25))
            scale = (np.maximum(e - e.min(), 0.0) + coef) ** -0.5
            keys = slice(off, off + x.size)
            coords[k] = (basis, scale, keys, x.shape)
            start.append((x / scale[:, None]).ravel())
            off += x.size

        def chart(x):
            qcols = np.empty_like(spinors)
            qr = {}
            for k, idx in groups.items():
                basis, scale, keys, shape = coords[k]
                y = x[keys].reshape(shape) * scale[:, None]
                if y.shape[1] == 1:
                    r = np.linalg.norm(y)
                    q = y / r
                else:
                    q, r = np.linalg.qr(y)
                    signs = np.where(np.diag(r) < 0, -1.0, 1.0)
                    q *= signs
                    r *= signs[:, None]
                qcols[:, idx] = basis @ q
                qr[k] = r
            return qcols, qr

        def objective(x):
            oldu, qr = chart(x)
            e, f = _aoc_gradient(model, config, labels, oldu)
            grad = np.empty_like(x)
            for k, idx in groups.items():
                basis, scale, keys, shape = coords[k]
                u = oldu[:, idx]
                g = f[:, idx] * (2 * charges[idx])
                if len(idx) == 1:
                    perp = g - u * float(np.sum(u * g))
                    mapped = (basis.T @ perp) / qr[k]
                else:
                    projected = _aoc_tangent(g, u)
                    mapped = basis.T @ projected
                    r = qr[k]
                    for j in reversed(range(len(idx))):
                        mapped[:, j] = (
                            mapped[:, j] - mapped[:, j + 1 :] @ r[j, j + 1 :]
                        ) / r[j, j]
                grad[keys] = (scale[:, None] * mapped).ravel()
            return e, grad

        opt = minimize(
            objective,
            np.concatenate(start),
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": max_iter,
                "ftol": 2.3e-15,
                "gtol": tol * 0.1,
                "maxcor": 12,
                "maxls": 30,
            },
        )
        spinors, _ = chart(opt.x)
        nsteps += opt.nit
        _aoc_canonical(model, config, labels, spinors, groups)
        _, f = _aoc_gradient(model, config, labels, spinors)
        residual = max(
            float(
                np.max(
                    np.linalg.norm(
                        _aoc_tangent(f[:, idx] * charges[idx], spinors[:, idx])
                        / charges[idx],
                        axis=0,
                    )
                )
            )
            for idx in groups.values()
        )
        spinors, n_newton, residual = _saddle_newton(
            model, config, labels, spinors, groups, tol, diagnostics=diagnostic
        )
        nsteps += n_newton
        _aoc_canonical(model, config, labels, spinors, groups)
        if residual < tol:
            break
    return {a: spinors[:, i] for i, a in enumerate(labels)}, {
        "iterations": nsteps,
        "projector_iterations": outer + 1,
        "residual": float(residual),
        **diagnostic,
    }


def _saddle_newton(
    model, config, labels, spinors, groups, tol, steps=16, diagnostics=None
):
    """Newton correction in all Dirac spinor directions of the Stiefel manifold."""
    from scipy.linalg import cholesky, eigh, solve

    charges = np.array([config[a] for a in labels])
    nrad, norb = spinors.shape

    def derivative(u):
        _, f = _aoc_gradient(model, config, labels, u)
        g = f * charges
        measures = [
            _aoc_tangent(g[:, idx], u[:, idx]) / charges[idx] for idx in groups.values()
        ]
        return g, max(np.linalg.norm(col, axis=0).max() for col in measures)

    g, res = derivative(spinors)
    stable = False
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics["stability_verified"] = False
    for it in range(steps):
        check_stability = res < tol and diagnostics is not None
        if res < tol and not check_stability:
            break
        tangents = {}
        sea_directions = []
        lambda_mat = np.zeros((norb, norb))
        loc = 0
        constraints = []
        for k, idx in groups.items():
            u = spinors[:, idx]
            ov = u.T @ g[:, idx]
            lambda_mat[np.ix_(idx, idx)] = (ov + ov.T) * 0.5
            if not check_stability:
                for m, i in enumerate(idx):
                    constraints.append([(i, spinors[:, i])])
                    for j in idx[:m]:
                        constraints.append([(i, spinors[:, j]), (j, spinors[:, i])])
                        if config[labels[i]] == config[labels[j]] == 2 * abs(k):
                            constraints.append(
                                [(i, spinors[:, j]), (j, -spinors[:, i])]
                            )
                continue
            ev, basis = model._free_radial_split[k]
            cols = np.column_stack([u, basis[:, : model.nsea]])
            w = np.linalg.qr(cols, mode="complete")[0][:, len(idx) :]
            ids = {}
            for i in idx:
                ids[i] = np.arange(loc, loc + w.shape[1])
                sea_directions.extend(ids[i][: model.nsea])
                loc += w.shape[1]
            mixes = {i: [] for i in idx}
            for m, i in enumerate(idx):
                for j in idx[:m]:
                    if config[labels[i]] == config[labels[j]] == 2 * abs(k):
                        continue
                    mixes[i].append((loc, spinors[:, j]))
                    mixes[j].append((loc, -spinors[:, i]))
                    loc += 1
            for i in idx:
                mask = np.r_[ids[i], [p for p, _ in mixes[i]]].astype(int)
                tangent = np.column_stack([w, *[u for _, u in mixes[i]]])
                tangents[i] = mask, tangent
        if not check_stability:
            loc = norb * nrad + len(constraints)
        rhs = np.zeros(loc)
        hess = np.zeros((loc, loc))
        rho = spinors**2
        v = model.kernels[0] @ (rho @ charges)
        ix = np.diag_indices(nrad)
        for i, a in enumerate(labels):
            k = a[1]
            if check_stability:
                mi, ti = tangents[i]
                rhs[mi] += ti.T @ g[:, i]
            else:
                mi = slice(i * nrad, (i + 1) * nrad)
                rhs[mi] = g[:, i]
            ui = spinors[:, i]
            frac = (config[a] - 2 * abs(k)) / (2 * abs(k) - 1)
            f = model.core(k).copy()
            f[ix] += v
            if frac:
                f[ix] += frac * (model.kernels[0] @ rho[:, i])
            for j, b in enumerate(labels):
                uj = spinors[:, j]
                f -= (
                    (charges[j] + (frac if i == j else 0.0))
                    * np.outer(uj, uj)
                    * model.exchange_kernel(k, b[1])
                )
            for j, b in enumerate(labels[: i + 1]):
                if check_stability:
                    mj, tj = tangents[j]
                else:
                    mj = slice(j * nrad, (j + 1) * nrad)
                uj = spinors[:, j]
                pair = charges[i] * (charges[j] + (frac if i == j else 0.0))
                exchange = model.exchange_kernel(k, b[1])
                block = pair * (
                    2 * model.kernels[0] * np.outer(ui, uj)
                    - exchange * np.outer(uj, ui)
                )
                block[ix] -= pair * (exchange @ (ui * uj)) + lambda_mat[i, j]
                if i == j:
                    block += charges[i] * f
                if check_stability:
                    reduced = ti.T @ block @ tj
                    hess[np.ix_(mi, mj)] += reduced
                    if i != j:
                        hess[np.ix_(mj, mi)] += reduced.T
                else:
                    hess[mi, mj] = block
                    if i != j:
                        hess[mj, mi] = block.T
        if check_stability:
            # Index of the Dirac saddle: maximize over sea variations, then
            # require nonnegative electronic curvature after their relaxation.
            sea = np.asarray(sea_directions)
            pos = np.setdiff1d(np.arange(loc), sea)
            neg = -hess[np.ix_(sea, sea)]
            cross = hess[np.ix_(sea, pos)]
            try:
                left = cholesky(neg, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                diagnostics["sea_maximum"] = False
                diagnostics["full_orbital_residual"] = float(res)
                return spinors, it + 1, max(res, 2 * tol)
            diagnostics["sea_maximum"] = True
            coupled = solve_triangular(left, cross, lower=True, check_finite=False)
            upper = hess[np.ix_(pos, pos)] + coupled.T @ coupled
            curvature, vec = eigh(upper, subset_by_index=[0, 0], check_finite=False)
            diagnostics["minimum_relaxed_electronic_curvature"] = float(curvature[0])
            if curvature[0] >= -max(1.0e-9, tol * 0.05):
                stable = True
                diagnostics["stability_verified"] = True
                break
            dx = np.zeros(loc)
            dx[pos] = vec[:, 0]
            dx[sea] = solve_triangular(left.T, coupled @ vec[:, 0], check_finite=False)
            du = np.column_stack([t @ dx[m] for m, t in tangents.values()])
            du *= 0.25 / max(np.linalg.norm(du, axis=0).max(), 1e-30)
            best = None
            for sign in (1, -1):
                trial = spinors + sign * du
                for idx in groups.values():
                    x, _, y = np.linalg.svd(trial[:, idx], full_matrices=False)
                    trial[:, idx] = x @ y
                e, _ = _aoc_gradient(model, config, labels, trial)
                if best is None or e < best[0]:
                    best = e, trial
            spinors = best[1]
            _, res = derivative(spinors)
            diagnostics["full_orbital_residual"] = float(res)
            return spinors, it + 1, max(res, 2 * tol)
        for row, terms in enumerate(constraints, start=nrad * norb):
            for i, col in terms:
                cols = slice(i * nrad, (i + 1) * nrad)
                hess[row, cols] = col
                hess[cols, row] = col
        try:
            step = solve(hess, -rhs, assume_a="sym", check_finite=False)
        except np.linalg.LinAlgError:
            break
        du = step[: nrad * norb].reshape(norb, nrad).T
        # Labels and tangent indices are ordered by kappa then radial index.
        limit = min(1.0, 0.6 / max(np.linalg.norm(du, axis=0).max(), 1e-30))
        for factor in [limit, limit / 2, limit / 4, limit / 8, limit / 16, limit / 32]:
            trial = spinors + factor * du
            for k, idx in groups.items():
                x, ss, y = np.linalg.svd(trial[:, idx], full_matrices=False)
                trial[:, idx] = x @ y
            test, rr = derivative(trial)
            if rr < res and np.all(np.sum(trial[: model.np] ** 2, axis=0) > 0.5):
                spinors, g, res = trial, test, rr
                break
        else:
            break
    if diagnostics is not None:
        diagnostics["full_orbital_residual"] = float(res)
        if not stable:
            res = max(res, 2 * tol)
    return spinors, it + 1, res


# Competing spherical configurations, relaxed cations and shell diagnostics.

FAMILY_SCALES = CORE_FAMILIES
MAGIC_SERIES = {
    "oscillator": (2, 8, 20, 40, 70),
    "spin_orbit": (2, 8, 20, 28, 50, 82),
    "cavity": (2, 8, 18, 20, 34, 40, 58),
    "atomic": (2, 10, 18, 36),
}


def _occupation_key(cfg):
    # The orbital variation can relax a radial hole to a lower state. Reindex
    # nonzero occupations by radial rank in each kappa subspace before fitting.
    ranks = {}
    key = []
    for (nr, k), q in sorted(cfg.items()):
        if q:
            r = ranks.get(k, 0)
            key.append((r, k, int(q)))
            ranks[k] = r + 1
    return tuple(sorted(key))


def _occupation_rows(rows):
    return {(a["nr"], a["kappa"]): a["q"] for a in rows}


@lru_cache(maxsize=None)
def _cavity_roots(ell, count):
    from scipy.special import spherical_jn

    roots = []
    x = max(1e-6, float(ell))
    while len(roots) < count:
        y = x + pi / 3
        if spherical_jn(ell, x) * spherical_jn(ell, y) < 0:
            roots.append(brentq(lambda z: spherical_jn(ell, z), x, y))
        x = y
    return tuple(roots)


def _family_channels(n):
    # Include angular momentum beyond that needed to fill a surface rotor or high-Z band.
    lmax = max(3, ceil(sqrt(max(1, n) / 2)) + 3)
    return tuple(k for l in range(lmax + 1) for k in ((l, -l - 1) if l else (-1,)))


def _seed_configs(n, channels, profile, alpha):
    if not n:
        return [{}]
    levels = [(u, k) for k in channels for u in range(4)]

    def generate(mode):
        def order(a):
            nr, k = a
            ell = _large_l(k)
            if mode == "cavity":
                shell = _cavity_roots(ell, 4)[nr]
            elif mode == "oscillator":
                shell = 2 * nr + ell
            elif mode == "surface":
                shell = 10 * nr + ell
            else:
                # Conventional (n+l,n) ordering for weak-coupling seeds.
                shell = 10 * (nr + 2 * ell + 1) + nr + ell + 1
            return shell, ell, abs(k)

        left = n
        cfg = {}
        for a in sorted(levels, key=order):
            q = min(left, 2 * abs(a[1]))
            cfg[a] = q
            left -= q
            if not left:
                return cfg
        raise ValueError("insufficient basis occupancy")

    modes = ["cavity", "oscillator", "surface"]
    if profile == "shell":
        modes = ["surface", "cavity", "oscillator"]
    if alpha < 1.0:
        modes.insert(0, "atomic")
    out = {}
    for mode in modes:
        c = generate(mode)
        out[_occupation_key(c)] = c
    if n == 2:
        # Exhaust all one- and two-subshell patterns through d, allowing
        # distinct optimal radial functions for the two fermions at fixed k.
        ks = (-1, 1, -2, 2, -3)
        for i, k in enumerate(ks):
            for trial in [
                {(0, k): 2},
                {(0, k): 1, (1, k): 1},
                *[{(0, k): 1, (0, j): 1} for j in ks[:i]],
            ]:
                out[_occupation_key(trial)] = trial
    elif 3 <= n <= 6:
        for order in [
            [(0, -1), (0, 1), (1, 1), (0, -2), (1, -1), (0, 2)],
            [(0, -1), (1, -1), (0, 1), (0, -2), (1, 1), (0, 2)],
        ]:
            cfg = {a: 1 for a in order[:n]}
            out[_occupation_key(cfg)] = cfg
    return list(out.values())


def _propose_rearrangements(kept, atlas, frozen=None):
    # Each accepted configuration is fully relaxed. The frozen scores select
    # trials only. Include closing an entire subshell as well as one transfer.
    cfg = _occupation_rows(kept["configuration"])
    energy = kept["orbital_energies"]
    qlist = sorted(energy)
    if frozen is not None:
        qlist, one, pair = frozen
        orig = np.array([cfg.get(a, 0) for a in qlist])
        mu = one + pair @ orig - np.diag(pair) * 0.5
    else:
        mu = np.array([energy[a] for a in qlist])
    candidates = []
    for i, a in enumerate(qlist):
        if not cfg.get(a):
            continue
        for j, b in enumerate(qlist):
            if a == b or b not in energy or energy[b] <= -1:
                continue
            cap = 2 * abs(b[1]) - cfg.get(b, 0)
            movable = min(cfg[a], cap)
            if movable <= 0:
                continue
            # Enumerate every transfer multiplicity, including filling a
            # spin-orbit partner across an apparent one-particle barrier.
            for transfer in range(1, movable + 1):
                proposal = cfg.copy()
                proposal[a] -= transfer
                proposal[b] = proposal.get(b, 0) + transfer
                key = _occupation_key(proposal)
                if key in atlas:
                    continue
                delta = transfer * (mu[j] - mu[i])
                if frozen is not None:
                    delta += (
                        0.5 * transfer**2 * (pair[i, i] + pair[j, j] - 2 * pair[i, j])
                    )
                candidates.append((float(delta), key))
    return [key for _, key in sorted(candidates)]


def _find_configuration(
    atom,
    n,
    config=None,
    search_depth=2,
    keep_alternatives=2,
    seeds=(),
    tol=2e-7,
    max_iter=100,
    include_transverse=True,
    warm=None,
    include_standard_seeds=True,
):
    if n == 1 and atom.profile in ("ball", "shell"):
        if not bare_ground(atom.Z * atom.alpha, atom.R, atom.profile)["subcritical"]:
            return {
                "status": "one_electron_1s_dived",
                "configuration": [],
                "criterion": "bare 1s Schur complement at epsilon = -1",
            }, {}
    channels = _family_channels(max(n, atom.Z))
    attempted = {}
    rejected_levels = {}
    solved = {}

    def relax(cfg, warm=None):
        key = _occupation_key(cfg)
        if key in attempted:
            return
        cfg = {(nr, k): q for nr, k, q in key}
        outcome, spinors = atom.solve_config(
            cfg, virtual=channels, warm=warm, tol=tol, max_iter=max_iter
        )
        attempted[key] = outcome["status"]
        if outcome["status"] == "occupied_outside_gap":
            levels = outcome["configuration"]
            occ_map = _occupation_rows(levels)
            vac_eps = [
                e
                for a, e in outcome.get("orbital_energies", {}).items()
                if occ_map.get(a, 0) < 2 * abs(a[1])
            ]
            rejected_levels[key] = {
                "min_occupied_eps": min(a["eps"] for a in levels),
                "max_occupied_eps": max(a["eps"] for a in levels),
                "min_vacant_eps": float(min(vac_eps)) if vac_eps else None,
                "spectroscopic_1s_status": outcome.get("spectroscopic_1s_status"),
                "screened_1s_eps": outcome.get("neutral_1s"),
            }
        if outcome["status"] == "converged":
            solved[key] = outcome, spinors

    if config is not None:
        if sum(config.values()) != n or any(
            q < 0 or q > 2 * abs(k) for (nr, k), q in config.items()
        ):
            raise ValueError(
                "configuration violates particle count or subshell capacity"
            )
        relax(config, warm)
    else:
        std_seeds = (
            _seed_configs(n, channels, atom.profile, atom.alpha)
            if include_standard_seeds
            else ()
        )
        for cfg in [*seeds, *std_seeds]:
            if sum(cfg.values()) == n:
                relax(cfg, warm)
        for _ in range(search_depth if n > 1 else 0):
            if not solved:
                break
            current, u = min(solved.values(), key=lambda v: v[0]["total"])
            occupied = _occupation_rows(current["configuration"])
            candidate_levels = list(current["orbital_energies"])
            one, pair = atom.frozen_pairs(occupied, u, candidate_levels)
            labels = list(one)
            frozen = (
                labels,
                np.array([one[a] for a in labels]),
                np.array([[pair[a, b] for b in labels] for a in labels]),
            )
            proposals = _propose_rearrangements(current, attempted, frozen)
            for key in proposals[:keep_alternatives]:
                new = {(nr, k): q for nr, k, q in key}
                relax(new, u)
    counts = dict(Counter(attempted.values()))
    if not solved:
        return {
            "status": "no_converged_configuration",
            "attempts_by_status": counts,
            "rejected_gap_candidates": [
                {"subshells": [list(t) for t in k], **v}
                for k, v in rejected_levels.items()
            ],
        }, {}

    best_key = min(solved, key=lambda key: solved[key][0]["total"])
    result, spinors = solved[best_key]
    result = dict(result)
    eps = result.pop("orbital_energies", {})
    cfg = _occupation_rows(result["configuration"])
    if n:
        # Within a partially filled j shell unoccupied m components have the
        # same spherical Fock eigenvalue as the occupied m components.
        vacancies = [
            e for a, e in eps.items() if e > -1 and cfg.get(a, 0) < 2 * abs(a[1])
        ]
        # A gap to the continuum is capped at its infinite-box threshold.
        result["signed_lowest_vacancy_minus_homo"] = float(
            min([1.0, *vacancies]) - result["homo_eps"]
        )
        open_homo = max(result["configuration"], key=lambda a: a["eps"])
        result["homo_lumo_gap"] = (
            0.0
            if open_homo["q"] < 2 * abs(open_homo["kappa"])
            else min(1.0, result.get("next_empty_subshell_eps") or 1.0)
            - open_homo["eps"]
        )
        result["koopmans_ionization"] = 1.0 - result["homo_eps"]
        available = sorted(
            (e, a) for a, e in eps.items() if e > -1 and cfg.get(a, 0) < 2 * abs(a[1])
        )
        result["lowest_available_subshells"] = [list(a) for e, a in available[:3]]
    if n > 1 and include_transverse:
        result["first_order_gaunt"], result["first_order_breit"] = atom.magnetic_shifts(
            cfg, spinors
        )
    elif n <= 1:
        result["first_order_gaunt"] = result["first_order_breit"] = 0.0
    result["tested_configurations"] = [
        {
            "subshells": [list(t) for t in key],
            "status": status,
            "energy_above_lowest": float(solved[key][0]["total"] - result["total"])
            if key in solved
            else None,
            **rejected_levels.get(key, {}),
        }
        for key, status in attempted.items()
    ]
    result["attempts_by_status"] = counts
    return result, spinors


def radial_atom(
    Z,
    N,
    R,
    profile,
    alpha=34.2589998,
    grid=64,
    config=None,
    search_depth=2,
    keep_alternatives=2,
    include_transverse=True,
    mesh="standard",
):
    """Spherical AOC minimum among explicitly relaxed configurations, energies in m1."""
    if N < 0 or Z < 1 or R <= 0 or alpha <= 0:
        raise ValueError("need positive Z, R and alpha and nonnegative N")
    atom = RadialDHF(Z, R, profile, alpha, grid, mesh=mesh)
    result, _ = _find_configuration(
        atom,
        N,
        config,
        search_depth,
        keep_alternatives,
        include_transverse=include_transverse,
    )
    return result


def _family_pair(
    family,
    Z,
    grid=64,
    search_depth=2,
    keep_alternatives=2,
    neutral_seeds=(),
    ion_seeds=(),
    alpha=34.2589998,
    previous=None,
    mesh="standard",
):
    profile, base, exponent = FAMILY_SCALES[family]
    R = base * Z**exponent
    atom = RadialDHF(Z, R, profile, alpha, grid, mesh=mesh)
    prior = {}
    if previous and previous.get("Z") == Z - 1:
        prior = previous.get("orbitals", {})
        old = previous.get("neutral", {})
        if old.get("status") == "converged":
            cfg = _occupation_rows(old["configuration"])
            ion_seeds = (cfg, *ion_seeds)
            for shell in old.get("lowest_available_subshells", [])[:1]:
                added = cfg.copy()
                a = tuple(shell)
                added[a] = added.get(a, 0) + 1
                neutral_seeds = (added, *neutral_seeds)
    n, nu = _find_configuration(
        atom,
        Z,
        search_depth=search_depth,
        keep_alternatives=keep_alternatives,
        seeds=neutral_seeds,
        warm=prior,
    )
    if n["status"] == "converged" and Z > 1:
        cfg = _occupation_rows(n["configuration"])
        hom = max(n["configuration"], key=lambda s: s["eps"])
        cfg[(hom["nr"], hom["kappa"])] -= 1
        ion_seeds = (cfg, *ion_seeds)
    ion, iu = _find_configuration(
        atom,
        Z - 1,
        search_depth=search_depth,
        keep_alternatives=keep_alternatives,
        seeds=ion_seeds,
        warm=(nu or prior),
    )
    ip = None
    if n["status"] == ion["status"] == "converged":
        ip = ion["total_minus_rest"] - n["total_minus_rest"]
    if previous is not None:
        previous.update(Z=Z, neutral=n, orbitals=nu)
    corrected_ip = (
        None if ip is None else ip + ion["first_order_breit"] - n["first_order_breit"]
    )
    return {
        "Z": Z,
        "R": R,
        "grid_cells": grid,
        "mesh": mesh,
        "neutral": n,
        "cation": ion,
        "delta_scf_ip": ip,
        "delta_scf_ip_with_first_order_breit": corrected_ip,
    }


def _shell_band_seeds(n, s_occupancy):
    """Keep an occupied s orbital and vary the lowest angular momentum of the outer layer."""
    if n <= 0:
        return [{}]
    seeds = []
    for ell0 in (1, 2, 3, 4, 6, 8):
        cfg = {(0, -1): min(n, s_occupancy)}
        left = n - cfg[0, -1]
        ell = ell0
        while left:
            for k in (-ell - 1, ell):
                q = min(left, 2 * abs(k))
                if q:
                    cfg[0, k] = q
                    left -= q
            ell += 1
        seeds.append(cfg)
    return seeds


def _append_trials(best, other):
    if not other.get("tested_configurations"):
        return best
    ledger = list(best.get("tested_configurations", []))
    for item in other["tested_configurations"]:
        new = dict(item)
        if new["energy_above_lowest"] is not None and other.get("total") is not None:
            new["energy_above_lowest"] += other["total"] - best["total"]
        if new not in ledger:
            ledger.append(new)
    best = dict(best)
    best["tested_configurations"] = ledger
    best["attempts_by_status"] = dict(Counter(t["status"] for t in ledger))
    return best


def search_shell_angular_bands(row, alpha=MAGNETIC_ALPHA, grid=48):
    """Compare surface configurations outside oscillator and cavity shell ordering."""
    z = row["Z"]
    if z < 3:
        return row
    mesh = row.get("mesh", "standard")
    atom = RadialDHF(z, row["R"], "shell", alpha, grid, mesh=mesh)
    out = dict(row)
    for key, n in (("neutral", z), ("cation", z - 1)):
        base = row[key]
        if base["status"] == "converged" and z < 13:
            continue
        seeds = _shell_band_seeds(n, 2)
        if base["status"] == "converged":
            seeds.append(_occupation_rows(base["configuration"]))
        new, u = _find_configuration(
            atom,
            n,
            search_depth=1,
            keep_alternatives=2,
            seeds=seeds,
            include_transverse=False,
            include_standard_seeds=False,
        )
        if new["status"] != "converged" and base["status"] != "converged":
            new, u = _find_configuration(
                atom,
                n,
                search_depth=1,
                keep_alternatives=2,
                seeds=_shell_band_seeds(n, 1),
                include_transverse=False,
                include_standard_seeds=False,
            )
        if new["status"] == "converged" and (
            base["status"] != "converged" or new["total"] < base["total"]
        ):
            occ = _occupation_rows(new["configuration"])
            new["first_order_gaunt"], new["first_order_breit"] = atom.magnetic_shifts(
                occ, u
            )
            out[key] = _append_trials(new, base)
        elif base["status"] == "converged":
            out[key] = _append_trials(base, new)
        elif new.get("rejected_gap_candidates"):
            out[key] = dict(base)
            out[key]["rejected_gap_candidates"] = [
                *base.get("rejected_gap_candidates", ()),
                *new["rejected_gap_candidates"],
            ]
    a, b = out["neutral"], out["cation"]
    if a["status"] == b["status"] == "converged":
        ip = b["total_minus_rest"] - a["total_minus_rest"]
        out["delta_scf_ip"] = ip
        out["delta_scf_ip_with_first_order_breit"] = (
            ip + b["first_order_breit"] - a["first_order_breit"]
        )
    return out


def vacuum_discharge_sequence(
    family, Z, grid=48, alpha=MAGNETIC_ALPHA, mass_GeV=1500.0
):
    """Fixed-R_N(Z) charge-state sequence N = 0..Z and spontaneous pair-discharge arrest."""
    profile, base, power = CORE_FAMILIES[family]
    radius = base * Z**power
    mesh = "surface" if profile == "shell" and Z >= 6 else "standard"
    atom = RadialDHF(Z, radius, profile, alpha, grid, mesh=mesh)
    bounds = depth_bounds(Z * alpha, radius, profile)
    bare_1s = bare_ground(Z * alpha, radius, profile, 320)
    # Count converged bare kappa=-1 dived levels at eps = -1 beyond the outer turning point Z*alpha/2.
    turn_scale = max(1.2, (Z * alpha) / max(1.0, 4 * radius + 90))
    s_dived_coarse = _HydrogenRadial(
        profile, radius, Z * alpha, -1, 8, order=7, refine=2, box_scale=turn_scale
    ).count(-1.0)
    s_dived_fine = _HydrogenRadial(
        profile, radius, Z * alpha, -1, 8, order=9, refine=3, box_scale=1.2 * turn_scale
    ).count(-1.0)

    # Walk downward from screened neutrality N = Z -> 1 with hole-relaxation warm starts,
    # then walk upward N = 1 -> Z so every N keeps the lowest gap-admissible energy found.
    best_by_n = {}
    orb_by_n = {}
    warm_down = None
    seed_down = ()
    for n in range(Z, 0, -1):
        extra = list(seed_down)
        if profile == "shell" and n >= 3:
            extra.extend(_shell_band_seeds(n, 2))
            extra.extend(_shell_band_seeds(n, 1))
        res, sp = _find_configuration(
            atom,
            n,
            search_depth=2,
            keep_alternatives=2,
            seeds=extra,
            include_transverse=True,
            warm=warm_down,
        )
        best_by_n[n] = res
        orb_by_n[n] = sp
        if res["status"] == "converged":
            warm_down = sp
            cfg = _occupation_rows(res["configuration"])
            homo = max(res["configuration"], key=lambda s: s["eps"])
            nxt = cfg.copy()
            nxt[(homo["nr"], homo["kappa"])] -= 1
            seed_down = ({k: v for k, v in nxt.items() if v > 0},)
        else:
            seed_down = ()

    warm_up = None
    for n in range(1, Z + 1):
        extra = []
        if n - 1 in best_by_n and best_by_n[n - 1]["status"] == "converged":
            prev = best_by_n[n - 1]
            cfg = _occupation_rows(prev["configuration"])
            for shell in prev.get("lowest_available_subshells", [])[:2]:
                trial = cfg.copy()
                a = tuple(shell)
                trial[a] = trial.get(a, 0) + 1
                extra.append(trial)
        if extra:
            res_u, sp_u = _find_configuration(
                atom,
                n,
                search_depth=1,
                keep_alternatives=2,
                seeds=extra,
                include_transverse=True,
                warm=warm_up,
            )
            cur = best_by_n[n]
            if res_u["status"] == "converged" and (
                cur["status"] != "converged" or res_u["total"] < cur["total"]
            ):
                best_by_n[n] = res_u
                orb_by_n[n] = sp_u
        if best_by_n[n]["status"] == "converged":
            warm_up = orb_by_n[n]

    states = [
        {
            "N": 0,
            "net_ion_charge_gD": Z,
            "status": "bare_subcritical" if bare_1s["subcritical"] else "bare_supercritical",
            "E_tot_over_m1": 0.0,
            "E_tot_minus_rest_over_m1": 0.0,
            "eps_1s_over_m1": bare_1s["eps_1s_over_m"],
            "bare_s_wave_dived_nodes": s_dived_fine,
            "bare_s_wave_mesh_change": s_dived_fine - s_dived_coarse,
        }
    ]
    for n in range(1, Z + 1):
        res = best_by_n[n]
        row = {
            "N": n,
            "net_ion_charge_gD": Z - n,
            "status": res["status"],
        }
        if res["status"] == "converged":
            prev_conv = (
                states[n - 1]
                if states[n - 1]["status"] in ("converged", "bare_subcritical")
                else None
            )
            e_tot = res["total"]
            row.update(
                E_tot_over_m1=e_tot,
                E_tot_minus_rest_over_m1=res["total_minus_rest"],
                first_order_breit_over_m1=res["first_order_breit"],
                eps_1s_over_m1=res.get("neutral_1s"),
                lowest_occupied_s_eps_over_m1=res.get("lowest_occupied_s_eps"),
                eps_homo_over_m1=res["homo_eps"],
                next_empty_subshell_eps_over_m1=res.get("next_empty_subshell_eps"),
                homo_p_out=res["homo_p_out"],
                n_ext=res["n_ext"],
                subshells=[
                    [s["nr"], s["kappa"], s["q"]] for s in res["configuration"]
                ],
            )
            if prev_conv is not None and prev_conv.get("E_tot_over_m1") is not None:
                de = prev_conv["E_tot_over_m1"] - e_tot
                ip = de + 1.0
                q_pair = de - 1.0
                breit_prev = prev_conv.get("first_order_breit_over_m1", 0.0)
                de_breit = de + breit_prev - res["first_order_breit"]
                row.update(
                    E_prev_minus_E_curr_over_m1=float(de),
                    ionization_potential_I_over_m1=float(ip),
                    ionization_potential_I_GeV=float(mass_GeV * ip),
                    pair_discharge_Q_over_m1=float(q_pair),
                    pair_discharge_Q_with_breit_over_m1=float(de_breit - 1.0),
                    spontaneous_pair_emission_from_N_minus_1=bool(q_pair > 0.0),
                )
        else:
            rej = res.get("rejected_gap_candidates", [])
            row["rejected_summary"] = [
                {
                    "subshells": r["subshells"],
                    "min_occupied_eps": r["min_occupied_eps"],
                    "max_occupied_eps": r["max_occupied_eps"],
                    "min_vacant_eps": r.get("min_vacant_eps"),
                }
                for r in rej[:3]
            ]
        states.append(row)

    conv_ns = [s["N"] for s in states if s["N"] >= 1 and s["status"] == "converged"]
    first_gap_n = min(conv_ns) if conv_ns else None
    n_disch = first_gap_n
    if n_disch is not None:
        while n_disch < Z:
            nxt = states[n_disch + 1]
            if nxt["status"] == "converged" and nxt.get(
                "spontaneous_pair_emission_from_N_minus_1"
            ):
                n_disch += 1
            else:
                break
    next_step = (
        states[n_disch + 1] if n_disch is not None and n_disch < Z else None
    )
    return {
        "family": family,
        "profile": profile,
        "Z": Z,
        "R_m1": radius,
        "grid_cells": grid,
        "mesh": mesh,
        "bare_center_depth_over_m1": bounds["center_depth"],
        "bare_1s_subcritical": bare_1s["subcritical"],
        "bare_s_wave_dived_nodes": s_dived_fine,
        "N_first_gap_subcritical": first_gap_n,
        "N_disch": n_disch,
        "arrested_before_neutrality": (
            bool(n_disch < Z) if n_disch is not None else None
        ),
        "dressed_ion_net_charge_gD": (
            Z - n_disch if n_disch is not None else None
        ),
        "arrest_step_Q_pair_over_m1": (
            next_step.get("pair_discharge_Q_over_m1") if next_step else None
        ),
        "arrest_step_ionization_I_over_m1": (
            next_step.get("ionization_potential_I_over_m1") if next_step else None
        ),
        "neutral_I1_over_m1": states[Z].get("ionization_potential_I_over_m1"),
        "neutral_I1_GeV": states[Z].get("ionization_potential_I_GeV"),
        "states": states,
    }


def vacuum_discharge_sequences(grid=48):
    """Spontaneous vacuum pair-discharge vs screened neutrality across drop cores."""
    targets = [
        ("ball_drop_R30", 6),
        ("ball_drop_R30", 14),
        ("ball_drop_R30", 20),
        ("shell_drop_R18", 6),
        ("shell_drop_R18", 14),
        ("shell_drop_R18", 20),
    ]
    return {
        "criterion": "Incremental spontaneous pair emission Ion(Z, N-1) -> Ion(Z, N) + M_bar^+(free) requires E_tot(Z, N-1) - E_tot(Z, N) > m1 (equivalently I_(Z-N+1) > 2*m1), or an unoccupied orbital below -m1.",
        "sequences": [vacuum_discharge_sequence(fam, z, grid=grid) for fam, z in targets],
    }


def run_family(
    family, Z_values=None, grid=64, search_depth=2, keep_alternatives=2, mesh="standard"
):
    if Z_values is None:
        Z_values = (
            *range(1, 45),
            49,
            50,
            51,
            52,
            57,
            58,
            59,
            60,
            69,
            70,
            71,
            72,
            81,
            82,
            83,
            84,
        )
    previous = {}
    rows = []
    for z in Z_values:
        radial_mesh = mesh
        if mesh == "auto":
            radial_mesh = (
                "surface"
                if FAMILY_SCALES[family][0] == "shell" and z >= 13
                else "standard"
            )
        if previous.get("mesh") != radial_mesh:
            previous["orbitals"] = {}
        previous["mesh"] = radial_mesh
        row = _family_pair(
            family,
            z,
            grid,
            search_depth,
            keep_alternatives,
            previous=previous,
            mesh=radial_mesh,
        )
        if family == "shell_drop_R18":
            row = search_shell_angular_bands(row, grid=grid)
        rows.append(row)
    return rows


def family_observables(rows):
    """Report adjacent integer differences and the completeness of each first crossing."""
    by_z = {r["Z"]: r for r in rows}
    ips = {z: r["delta_scf_ip"] for z, r in by_z.items()}
    differences = {
        z: float(ip - ips[z + 1])
        for z, ip in ips.items()
        if ip is not None and ips.get(z + 1) is not None
    }
    peak_z = [
        z
        for z, v in differences.items()
        if v > 0
        and z - 1 in differences
        and z + 1 in differences
        and v > differences[z - 1]
        and v > differences[z + 1]
    ]
    series = {}
    for name, closures in MAGIC_SERIES.items():
        series[name] = [
            {
                "Z": z,
                "I1_minus_next": differences.get(z),
                "local_maximum": z in peak_z
                if all(a in differences for a in (z - 1, z, z + 1))
                else None,
                "homo_lumo_gap": by_z.get(z, {})
                .get("neutral", {})
                .get("homo_lumo_gap"),
            }
            for z in closures
        ]
    crossings = {}
    for probability in (0.10, 0.50):
        vals = {z: r["neutral"].get("homo_p_out") for z, r in by_z.items()}
        first = min(
            (z for z, p in vals.items() if p is not None and p > probability),
            default=None,
        )
        through = max(vals) if first is None else first
        missing = [z for z in range(1, through + 1) if vals.get(z) is None]
        crossings[str(probability)] = {
            "first_sampled_above": first,
            "first_integer_above_in_sampled_model": first if not missing else None,
            "largest_consecutive_Z_with_neutral_result": next(
                (z - 1 for z in range(1, max(vals) + 2) if vals.get(z) is None), 0
            ),
            "unresolved_integer_ranges": _integer_intervals(missing),
        }
    found = [
        z for z, r in sorted(by_z.items()) if r["neutral"].get("neutral_1s") is not None
    ]
    failed = [
        z for z, r in sorted(by_z.items()) if r["neutral"].get("status") != "converged"
    ]
    ambiguous = [
        z
        for z, r in sorted(by_z.items())
        if r["neutral"].get("status") == "converged"
        and r["neutral"].get("neutral_1s") is None
    ]
    return {
        "screened_1s": {
            "resolved_gap_states_Z": _integer_intervals(found),
            "failed_neutral_search_Z": _integer_intervals(failed),
            "vacant_or_ambiguous_1s_Z": _integer_intervals(ambiguous),
        },
        "first_exterior_crossings": crossings,
        "ionization_drop_peaks": sorted(peak_z),
        "adjacent_ionization_drops": [
            {"Z": z, "I1_minus_next": v} for z, v in sorted(differences.items())
        ],
        "candidate_magic_numbers": series,
    }


def _integer_intervals(numbers):
    groups = []
    for n in numbers:
        if groups and n == groups[-1][1] + 1:
            groups[-1][1] = n
        else:
            groups.append([n, n])
    return groups


def _fixed_trial_record(model, config, grid, mesh):
    result, _ = model.solve_config(config, tol=2e-7)
    record = {
        k: result.get(k)
        for k in (
            "status",
            "total",
            "neutral_1s",
            "lowest_occupied_s_eps",
            "spectroscopic_1s_status",
            "homo_p_out",
            "minimum_relaxed_electronic_curvature",
            "sea_maximum",
            "residual",
        )
    }
    if result.get("configuration"):
        eps = [a["eps"] for a in result["configuration"]]
        record.update(min_occupied_eps=min(eps), max_occupied_eps=max(eps))
    record.update(
        Z=model.Z,
        mesh=mesh,
        grid=grid,
        subshells=[list(t) for t in _occupation_key(config)],
    )
    return record


def _shell_onset_refinement(alpha):
    rows = []
    for family in ("shell_drop_R18", "shell_linear_R18"):
        profile, base, exp = FAMILY_SCALES[family]
        for z in (1, 2):
            cfg = {(0, -1): 1} if z == 1 else {(0, -1): 1, (0, -2): 1}
            for grid in (72, 96):
                atom = RadialDHF(z, base * z**exp, profile, alpha, grid, mesh="surface")
                info = _fixed_trial_record(atom, cfg, grid, "surface")
                rows.append(
                    {
                        "family": family,
                        **{
                            k: info[k]
                            for k in (
                                "Z",
                                "grid",
                                "mesh",
                                "total",
                                "homo_p_out",
                                "subshells",
                            )
                        },
                    }
                )
    return rows


def _two_particle_comparison(alpha):
    by_family = {}
    for family in ("ball_drop_R30", "shell_linear_R18"):
        profile, base, exp = FAMILY_SCALES[family]
        model = RadialDHF(2, base * 2**exp, profile, alpha, 72)
        rows = []
        for cfg in _seed_configs(2, _family_channels(2), profile, alpha):
            result, _ = model.solve_config(cfg, tol=1e-7, virtual=[-1, 1, -2])
            rows.append(
                {
                    "trial": [list(t) for t in _occupation_key(cfg)],
                    "status": result["status"],
                    "total": result.get("total"),
                    "homo_p_out": result.get("homo_p_out"),
                    "R": model.R,
                }
            )
        by_family[family] = rows
    return by_family


def shell_drop_branch_refinement(
    rows, Z_values=range(14, 23), grid=72, alpha=34.2589998
):
    """Track stationary, accepted and lost shell configurations near the lower continuum."""
    originals = {r["Z"]: r["neutral"] for r in rows}
    comparison = []
    for z in Z_values:
        cfgs = {}
        n = originals.get(z, {})
        ranked = sorted(
            n.get("tested_configurations", ()),
            key=lambda t: (
                t["energy_above_lowest"]
                if t["energy_above_lowest"] is not None
                else math.inf
            ),
        )
        for t in [*ranked[:3], *n.get("rejected_gap_candidates", ())[:4]]:
            cfg = {(nr, k): q for nr, k, q in t["subshells"]}
            cfgs[_occupation_key(cfg)] = cfg
        for cfg in _seed_configs(z, _family_channels(z), "shell", alpha):
            cfgs[_occupation_key(cfg)] = cfg
        model = RadialDHF(z, 18 * z ** (1 / 3), "shell", alpha, grid, mesh="surface")
        comparison.extend(
            _fixed_trial_record(model, c, grid, "surface") for c in cfgs.values()
        )
    return comparison


def summarize_periodic_families(families):
    """Collect per-atom stationary states and differences across adjacent integer charges."""
    return {
        "methods": {
            "energy_units": "m1, total includes fermion rest mass, I = E(N-1)+1-E(N)",
            "occupation_search": "lowest locally stable, gap-admissible AOC total among explicitly tested configurations",
            "ionization": "separate N-1 configuration search, each ion shares the nuclear radius of its parent",
            "one_electron_cation": "the physical 1s is identified independently via the Dirac Schur complement at threshold",
            "crossing_convention": "first sampled HOMO P(r>R) strictly above threshold; finite-configuration/grid candidates pending any mesh refinement listed separately",
            "magnetic_interaction": "first-order Gaunt and entire frequency-independent Breit shifts independently evaluated on Dirac-Coulomb orbitals; do not add the two shifts",
            "comparison": "homo_lumo_gap=0 for an open HOMO; signed_lowest_vacancy_minus_homo also counts holes in other occupied shells",
        },
        "families": {
            f: {"rows": rows, "observables": family_observables(rows)}
            for f, rows in families.items()
        },
    }


def periodic_families(
    Z_values=None, grid=48, search_depth=2, keep_alternatives=2, refine=True
):
    """Six spherical atoms and their relaxed cations. Reuse converged orbitals at adjacent Z."""
    if Z_values is not None:
        Z_values = tuple(Z_values)
    families = {
        f: run_family(f, Z_values, grid, search_depth, keep_alternatives, mesh="auto")
        for f in FAMILY_SCALES
    }
    out = summarize_periodic_families(families)
    if refine:
        out["shell_onset_refinement"] = _shell_onset_refinement(34.2589998)
        out["Z2_72cell_configuration_comparison"] = _two_particle_comparison(34.2589998)
        out["shell_drop_branch_refinement"] = shell_drop_branch_refinement(
            families["shell_drop_R18"]
        )
    return out


def _closed_shell_gaussian_dm(mf, labels, ao_k, config, alpha, radius, multistart):
    """Solve the spherical stationary equations in PySCF's RKB Gaussian basis.

    These radial Coulomb matrices provide a near-stationary starting density
    for independent libcint SCF. In log radius, cumulative Simpson quadrature
    treats the two smooth halves of each Slater integral separately.
    """
    import numpy as np
    from scipy.integrate import cumulative_simpson
    from scipy.linalg import eigh, expm
    from scipy.special import gamma

    ns = mf.mol.nao_2c()
    overlap = mf.get_ovlp()
    hcore = mf.get_hcore() * alpha**2
    t = np.geomspace(2e-7, 48.0, 1201)
    y = np.log(t)
    weights = np.ones(len(t))
    weights[1:-1:2] = 4
    weights[2:-1:2] = 2
    weights *= t * (y[1] - y[0]) / 3
    channels = list(config)
    blocks = {}
    grids = {}
    basis = {}
    indices = {}
    h = {}
    occupied, virtual = {}, {}
    for k in channels:
        l = k if k > 0 else -k - 1
        # Mole.build sorts the uncontracted primitives from tight to diffuse.
        radial = []
        for ish in range(mf.mol.nbas):
            if mf.mol.bas_angular(ish) == l:
                radial.extend(mf.mol.bas_exp(ish))
        zeta = np.array(radial) * (alpha * radius) ** 2
        d = len(zeta)
        ms = range(-2 * abs(k) + 1, 2 * abs(k), 2)
        indices[k] = []
        for m in ms:
            j = [
                i
                for i, label in enumerate(labels)
                if ao_k[i] == k and label[3] == f"{m}/2"
            ]
            indices[k].append(np.r_[j, np.array(j) + ns])
        idx = indices[k][0]
        ee, c = eigh(hcore[np.ix_(idx, idx)].real, overlap[np.ix_(idx, idx)].real)
        basis[k] = c
        h[k] = np.diag(ee)
        tt = t[:, None]
        p = (
            tt ** (l + 1)
            * np.exp(-(tt**2) * zeta)
            * np.sqrt(2 * (2 * zeta) ** (l + 1.5) / gamma(l + 1.5))
        )
        q = ((l + 1 + k) / tt - 2 * zeta * tt) * p / (2 * radius)
        g = np.array([p @ c[:d], q @ c[d:]])
        gram = sum((v.T * weights) @ v for v in g)
        if np.max(np.abs(gram - np.eye(2 * d))) > 1e-7:
            raise RuntimeError("RKB Gaussian radial normalization mismatch")
        grids[k] = g
        eye = np.eye(2 * d)
        occ = list(range(d, d + config[k]))
        occupied[k] = eye[:, occ]
        virtual[k] = eye[:, [i for i in range(2 * d) if i not in occ]]

    def products(a, b):
        return np.einsum("xri,xrj->rij", grids[a], grids[b], optimize=True).reshape(
            len(t), -1
        )

    def potential(arr, n):
        lower = cumulative_simpson(arr * t[:, None] ** (n + 1), x=y, axis=0, initial=0)
        rev = (arr * t[:, None] ** (-n))[::-1]
        upper = cumulative_simpson(rev, x=-y[::-1], axis=0, initial=0)[::-1]
        return lower * t[:, None] ** (-n - 1) + upper * t[:, None] ** n

    angular = _angular_exchange
    pairs = {k: products(k, k) for k in channels}
    backgrounds = {k: potential(v, 0) for k, v in pairs.items()}
    for ia, a in enumerate(channels):
        da = h[a].shape[0]
        for b in channels[: ia + 1]:
            db = h[b].shape[0]
            direct = (pairs[a].T * weights) @ backgrounds[b]
            cross = products(a, b)
            exchange_pot = sum(
                coeff * potential(cross, k) for k, coeff in angular(a, b)
            )
            exchange = ((cross.T * weights) @ exchange_pot).reshape(da, db, da, db)
            block = direct.reshape(da, da, db, db) - exchange.transpose(0, 2, 1, 3)
            blocks[a, b] = alpha / radius * block.reshape(da * da, db * db)
            blocks[b, a] = blocks[a, b].T

    def focks(occ, coupling):
        return {
            k: h[k]
            + coupling
            * sum(
                2 * abs(b) * (blocks[k, b] @ (u @ u.T).ravel()).reshape(h[k].shape)
                for b, u in occ.items()
            )
            for k in channels
        }

    def residue(f, occ, vir):
        return np.concatenate([(vir[k].T @ f[k] @ occ[k]).ravel() for k in channels])

    # First minimize on the upper, bare-nucleus spectral subspace. This is
    # a starting guess only. The Newton corrector below includes the sea
    # directions and restores the full four-component stationarity equations.
    from scipy.optimize import minimize

    def unpack(x):
        out = {}
        offset = 0
        for k in channels:
            n = len(h[k]) // 2
            p = config[k]
            out[k] = x[offset : offset + n * p].reshape(n, p)
            offset += n * p
        return out

    def upper_energy(x):
        upper, triangular = {}, {}
        for k, block in unpack(x).items():
            u, triangular[k] = np.linalg.qr(block)
            upper[k] = np.vstack([np.zeros_like(u), u])
        f = focks(upper, 1.0)
        energy = sum(
            abs(k) * np.trace(u.T @ (h[k] + f[k]) @ u) for k, u in upper.items()
        )
        grad = []
        for k, u in upper.items():
            fu = f[k] @ u
            projected = (fu - u @ (u.T @ fu))[len(h[k]) // 2 :]
            grad.append(
                4 * abs(k) * np.linalg.solve(triangular[k], projected.T).T.ravel()
            )
        return energy, np.concatenate(grad)

    # Compact and diffuse initial orbitals can lead to distinct spherical
    # stationary states at exactly the same closed-shell occupation. Minimize
    # from both a bare-field determinant and radial Gaussians on the core.
    guesses = [
        np.concatenate([occupied[k][len(h[k]) // 2 :].ravel() for k in channels])
    ]
    scales = ((1.0, 0.0), (2.5, 1.0), (0.6, -1.0)) if multistart else ()
    for scale, separation in scales:
        seed = []
        for k in channels:
            l = k if k > 0 else -k - 1
            n = len(h[k]) // 2
            exps = (
                np.array(
                    [
                        mf.mol.bas_exp(i)[0]
                        for i in range(mf.mol.nbas)
                        if mf.mol.bas_angular(i) == l
                    ]
                )
                * (alpha * radius) ** 2
            )
            target = scale * (1 + l) ** separation
            count = config[k]
            ranks = np.argsort(abs(np.log(exps / target)))[:count]
            raw = np.zeros((2 * n, count))
            raw[ranks, np.arange(count)] = 1.0
            raw[ranks + n, np.arange(count)] = 1.0
            idx = indices[k][0]
            u = basis[k][:, n:].T @ overlap[np.ix_(idx, idx)].real @ raw
            seed.append(np.linalg.qr(u)[0].ravel())
        guesses.append(np.concatenate(seed))
    candidates = [
        minimize(
            upper_energy,
            guess,
            jac=True,
            method="L-BFGS-B",
            options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 1500, "maxcor": 24},
        )
        for guess in guesses
    ]
    result = min(candidates, key=lambda run: run.fun)
    for k, block in unpack(result.x).items():
        u, _ = np.linalg.qr(block)
        u = np.vstack([np.zeros_like(u), u])
        rot = np.linalg.qr(u, mode="complete")[0]
        occupied[k], virtual[k] = np.split(rot, [config[k]], axis=1)
    target = 1.0
    occ, vir = occupied.copy(), virtual.copy()
    for iteration in range(55):
        f = focks(occ, target)
        res = residue(f, occ, vir)
        norm = np.linalg.norm(res)
        if norm < 3e-12:
            break
        columns = []
        for b in channels:
            v, u = vir[b], occ[b]
            vv, uu = v.T @ f[b] @ v, u.T @ f[b] @ u
            for i in range(v.shape[1]):
                for j in range(u.shape[1]):
                    response = np.outer(v[:, i], u[:, j])
                    delta = (response + response.T).ravel()
                    pieces = []
                    for k in channels:
                        df = (
                            target
                            * 2
                            * abs(b)
                            * (blocks[k, b] @ delta).reshape(h[k].shape)
                        )
                        part = vir[k].T @ df @ occ[k]
                        if k == b:
                            part[:, j] += vv[:, i]
                            part[i, :] -= uu[j, :]
                        pieces.append(part.ravel())
                    columns.append(np.concatenate(pieces))
        change = np.linalg.solve(np.array(columns).T, -res)
        rotations = {}
        offset = 0
        for k in channels:
            nu, nv = occ[k].shape[1], vir[k].shape[1]
            x = change[offset : offset + nu * nv].reshape(nv, nu)
            rotations[k] = np.block(
                [[np.zeros((nu, nu)), -x.T], [x, np.zeros((nv, nv))]]
            )
            offset += nu * nv
        frac = min(1.0, 0.55 / max(np.linalg.norm(change), 1e-16))
        for _ in range(15):
            trial_o, trial_v = {}, {}
            for k, A in rotations.items():
                trial = np.column_stack([occ[k], vir[k]]) @ expm(frac * A)
                trial_o[k], trial_v[k] = np.split(trial, [config[k]], axis=1)
            nr = np.linalg.norm(residue(focks(trial_o, target), trial_o, trial_v))
            if nr < norm:
                occ, vir = trial_o, trial_v
                break
            frac *= 0.5
        else:
            break
    if norm >= 3e-12:
        raise RuntimeError("Four-component Gaussian Newton corrector stalled")
    occupied = occ

    dm = np.zeros(overlap.shape, dtype=complex)
    for k, occ in occupied.items():
        c = basis[k] @ occ
        for j in indices[k]:
            dm[np.ix_(j, j)] = c @ c.T
    return dm


# Independent four-component Gaussian-basis calculations (optional PySCF dependency).
def pyscf_atomic_benchmark(z, magnetic=False, refinement=0, multistart=True):
    """Fixed closed configuration in a Gaussian nucleus; energies are in m1.

    PySCF uses Hartrees relative to separated rest masses. The speed of light
    is process-global in PySCF, so run different couplings sequentially here.
    """
    import re

    import numpy as np
    import pyscf
    from pyscf import gto, lib, scf

    alpha = 34.2589998 if magnetic else 1 / 137.036
    radius = 60.0 * z if magnetic else 0.01
    # Per kappa, occupy this many *whole* radial multiplets.
    configs = (
        {2: {-1: 1}, 8: {-1: 1, 1: 1, -2: 1}, 20: {-1: 2, 1: 1, -2: 1, 2: 1, -3: 1}}
        if magnetic
        else {2: {-1: 1}, 10: {-1: 2, 1: 1, -2: 1}, 20: {-1: 4, 1: 2, -2: 2}}
    )
    config = configs[z]
    symbol = {2: "He", 8: "O", 10: "Ne", 20: "Ca"}[z]
    angular = sorted(set(k if k > 0 else -k - 1 for k in config))
    basis, exponents = [], {}
    for l in angular:
        if magnetic:
            count = 9 + 2 * refinement
            # The magnetic Bohr radius is 1/(m1 alpha).
            low, high = 0.035, 80.0
            powers = np.geomspace(low, high, count) / (alpha * radius) ** 2
        else:
            count = (16 if l == 0 else 12) + 2 * refinement
            low = 0.018 if z == 20 else 0.045
            high = (220.0 if l == 0 else 10.0) * z**2
            powers = np.geomspace(low, high, count)
        exponents[l] = list(map(float, powers))
        basis.extend([l, [float(a), 1.0]] for a in powers)
    old_speed = lib.param.LIGHT_SPEED
    lib.param.LIGHT_SPEED = 1 / alpha
    try:
        mol = gto.M(
            atom=[[symbol, (0, 0, 0)]],
            unit="Bohr",
            basis={symbol: basis},
            verbose=0,
            max_memory=1600,
        )
        mol.set_nuc_mod(0, (alpha * radius) ** -2)
        mf = scf.dhf.RDHF(mol)
        mf.chkfile = None
        mf.direct_scf_tol = 2e-17
        mf.conv_tol = min(2e-10, 1e-10 / alpha**2)
        mf.conv_tol_grad = min(2e-7, 4e-7 / alpha**2)
        mf.max_cycle = 180
        n2 = mol.nao_2c()
        overlap = mf.get_ovlp()
        labels = mol.spinor_labels(fmt=False)
        kappas = []
        for _, _, orbital, _ in labels:
            group = re.fullmatch(r"\d+([spdfgh])(\d+)/2", orbital)
            l = "spdfgh".index(group.group(1))
            kappas.append(-l - 1 if int(group.group(2)) == 2 * l + 1 else l)
        ao_k = np.tile(kappas, 2)

        def classify(coeff):
            weighted = overlap @ coeff
            weights = np.array(
                [
                    np.einsum(
                        "ij,ij->j", coeff[ao_k == k].conj(), weighted[ao_k == k]
                    ).real
                    for k in config
                ]
            )
            return np.array(list(config))[np.argmax(weights, axis=0)], weights.max(
                axis=0
            )

        def occupy(e, coeff):
            # All lower-continuum columns precede the electronic sector for
            # these subcritical Gaussian benchmarks. Check its boundary directly.
            if len(e) != 2 * n2 or e[n2] * alpha**2 <= -2:
                raise RuntimeError("Electronic/sea separation lost in Gaussian basis")
            ks, _ = classify(coeff[:, n2:])
            occ = np.zeros(len(e))
            for k, shells in config.items():
                ii = np.flatnonzero(ks == k) + n2
                occ[ii[: 2 * abs(k) * shells]] = 1
            if occ.sum() != z:
                raise RuntimeError("Could not select every magnetic sublevel")
            return occ

        # Small-component RKB norms scale as p²/(4c²). PySCF's default
        # absolute S-eigenvalue cutoff can delete just these functions. Use
        # its direct generalized Kramers eigensolver on our finite basis.
        pair_norm = np.sqrt(np.diag(overlap).real)
        corr = overlap / pair_norm[:, None] / pair_norm[None, :]
        if np.linalg.eigvalsh(corr)[0] < 1e-11:
            raise RuntimeError("Linearly dependent normalized Gaussian basis")
        mf.check_linear_dependency = lambda s, verbose=None: None
        mf.get_occ = occupy
        # The ordinary-element MINAO guess has no meaning after changing c
        # and the Bohr radius. Start on the specified nuclear-field branch.
        from scipy.linalg import eigh

        e0, c0 = eigh(mf.get_hcore(), overlap)
        dm0 = mf.make_rdm1(c0, occupy(e0, c0))
        if magnetic:
            dm0 = _closed_shell_gaussian_dm(
                mf, labels, ao_k, config, alpha, radius, multistart
            )
            mf.diis_space = 12
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise RuntimeError("PySCF Dirac-Coulomb iteration did not converge")
        dm = mf.make_rdm1()
        current_k, purity = classify(mf.mo_coeff)
        rows = []
        for k in config:
            ids = np.flatnonzero((mf.mo_occ == 1) & (current_k == k))
            g = 2 * abs(k)
            for nr in range(config[k]):
                group = ids[nr * g : (nr + 1) * g]
                energy = 1 + mf.mo_energy[group] * alpha**2
                if len(group) != g or min(purity[group]) < 0.9999:
                    raise RuntimeError("Impure angular momentum in occupied multiplet")
                rows.append(
                    dict(
                        n_r=nr,
                        kappa=k,
                        q=g,
                        eps_m1=float(energy.mean()),
                        multiplet_width_m1=float(np.ptp(energy)),
                    )
                )
        if min(row["eps_m1"] for row in rows) <= -1:
            raise RuntimeError("Occupied continuum spinor")
        vj, vk = mf.get_jk(mol, dm)

        def contract(v):
            return float(0.5 * np.einsum("ij,ji", dm, v).real * alpha**2)

        base_pair = contract(vj - vk)
        fock = mf.get_hcore() + vj - vk
        co = mf.mo_coeff[:, mf.mo_occ == 1]
        eo = mf.mo_energy[mf.mo_occ == 1]
        residual = (fock @ co - (overlap @ co) * eo) * alpha**2
        error = np.einsum(
            "ij,ij->j", residual.conj(), np.linalg.solve(overlap, residual)
        ).real
        stationarity = float(np.sqrt(np.maximum(0.0, error).max()))
        shift = {}
        for name in ("gaunt", "breit"):
            # Fresh driver ensures that Gaunt and Breit use their own integral
            # prescreeners. The full Breit operator already contains Gaunt.
            transverse = scf.dhf.RDHF(mol)
            transverse.chkfile = None
            transverse.with_gaunt = True
            transverse.with_breit = name == "breit"
            transverse.direct_scf_tol = mf.direct_scf_tol
            tj, tk = transverse.get_jk(mol, dm)
            shift[name + "_first_order_m1"] = contract(tj - tk) - base_pair
        return dict(
            Z=z,
            magnetic=magnetic,
            alpha=alpha,
            gaussian_width_m1R=radius,
            basis_exponents_bohr_minus2=exponents,
            refinement=refinement,
            pyscf_version=pyscf.__version__,
            solver="scf.dhf.RDHF",
            magnetic_multistart=bool(magnetic and multistart),
            energy_without_rest_m1=float(mf.e_tot * alpha**2),
            energy_without_rest_hartree=float(mf.e_tot),
            hartree_direct_m1=contract(vj),
            fock_exchange_m1=-contract(vk),
            occupied=rows,
            cycles=int(mf.cycles),
            max_occupied_residual_m1=stationarity,
            bound_occupied=bool(max(v["eps_m1"] for v in rows) < 1),
            **shift,
        )
    finally:
        lib.param.LIGHT_SPEED = old_speed


def _gaussian_mesh_seed(coarse, fine, orbitals):
    """Move normalized radial amplitudes between staggered quadrature grids."""
    from scipy.interpolate import CubicSpline
    from scipy.linalg import eigh

    seed = {}
    for k in {a[1] for a in orbitals}:
        labels = sorted(a for a in orbitals if a[1] == k)
        columns = []
        for a in labels:
            v = orbitals[a]
            p = np.r_[0.0, v[: coarse.np] / np.sqrt(coarse.wp), 0.0]
            q = np.r_[0.0, v[coarse.np :] / np.sqrt(coarse.wq), 0.0]
            pv = CubicSpline(coarse.vertices, p)(fine.rp) * np.sqrt(fine.wp)
            qv = CubicSpline(np.r_[0.0, coarse.rq, coarse.vertices[-1]], q)(
                fine.rq
            ) * np.sqrt(fine.wq)
            columns.append(np.r_[pv, qv])
        m = np.column_stack(columns)
        ev, rot = eigh(m.T @ m)
        m = m @ (rot * ev**-0.5) @ rot.T
        seed.update({a: m[:, i] for i, a in enumerate(labels)})
    return seed


def radial_gaussian_benchmark(z, magnetic=False, grid=180, seed_grid=None):
    """Independent same-configuration, same-Gaussian radial DHF calculation."""
    alpha = 34.2589998 if magnetic else 1 / 137.036
    radius = 60.0 * z if magnetic else 0.01
    filled = (
        {2: {-1: 1}, 8: {-1: 1, 1: 1, -2: 1}, 20: {-1: 2, 1: 1, -2: 1, 2: 1, -3: 1}}
        if magnetic
        else {2: {-1: 1}, 10: {-1: 2, 1: 1, -2: 1}, 20: {-1: 4, 1: 2, -2: 2}}
    )
    config = {
        (nr, k): 2 * abs(k) for k, count in filled[z].items() for nr in range(count)
    }
    solver = RadialDHF(z, radius, "gaussian", alpha, grid)
    warm = None
    if seed_grid:
        coarse = RadialDHF(z, radius, "gaussian", alpha, seed_grid)
        info, eigenvectors = coarse.solve_config(config, tol=1.0e-9, max_iter=165)
        if info["status"] != "converged":
            raise RuntimeError(f"Coarse Gaussian radial state {info['status']}")
        warm = _gaussian_mesh_seed(coarse, solver, eigenvectors)
    row, orb = solver.solve_config(config, warm=warm, tol=2.0e-11, max_iter=165)
    if seed_grid:
        row["seed_grid"] = seed_grid
    row.pop("orbital_energies", None)
    row.update(
        Z=z, magnetic=magnetic, alpha=alpha, gaussian_width_m1R=radius, grid=grid
    )
    if row["status"] == "converged":
        for shell in row["configuration"]:
            u = orb[shell["nr"], shell["kappa"]][: solver.np] / np.sqrt(solver.wp)
            significant = u[np.abs(u) > 1.0e-3 * np.max(np.abs(u))]
            shell["large_nodes_at_1e_minus3_amplitude"] = int(
                np.sum(significant[1:] * significant[:-1] < 0)
            )
        gaunt, breit = solver.magnetic_shifts(config, orb)
        row["gaunt_first_order_m1"], row["breit_first_order_m1"] = gaunt, breit
    return row


def compare_gaussian_solutions(radial_rows, reference):
    """Absolute deviations at matched Z, Gaussian width, coupling and occupation."""
    fine = max(
        (x for x in radial_rows if x["status"] == "converged"),
        key=lambda x: (x["grid"], -x["total_minus_rest"]),
    )
    for key in ("Z", "alpha", "gaussian_width_m1R"):
        if fine[key] != reference[key]:
            raise ValueError(f"Incompatible Gaussian benchmark parameter {key}")

    def occupations(rows, nr_key):
        return {(s[nr_key], s["kappa"], s["q"]): s for s in rows}

    numerical = occupations(fine["configuration"], "nr")
    gaussian = occupations(reference["occupied"], "n_r")
    if numerical.keys() != gaussian.keys():
        raise ValueError(
            "Radial and Gaussian calculations occupied different configurations"
        )
    delta = {
        name: abs(fine[rad] - reference[ref])
        for name, rad, ref in (
            ("energy_m1", "total_minus_rest", "energy_without_rest_m1"),
            ("direct_m1", "direct", "hartree_direct_m1"),
            ("exchange_m1", "exchange", "fock_exchange_m1"),
            ("gaunt_m1", "gaunt_first_order_m1", "gaunt_first_order_m1"),
            ("breit_m1", "breit_first_order_m1", "breit_first_order_m1"),
        )
    }
    delta["orbitals_m1"] = [
        {
            "nr": nr,
            "kappa": k,
            "q": q,
            "absolute_difference": abs(
                numerical[nr, k, q]["eps"] - gaussian[nr, k, q]["eps_m1"]
            ),
        }
        for nr, k, q in sorted(numerical)
    ]
    return delta


def gaussian_benchmarks():
    """Compare closed configurations using the same finite Gaussian nuclear field."""
    cases, comparisons = [], []
    for magnetic, charges in [(False, (2, 10, 20)), (True, (2, 8, 20))]:
        for z in charges:
            radial = [
                radial_gaussian_benchmark(z, magnetic, n)
                for n in ((96, 192) if magnetic else (192, 384))
            ]
            references = [
                pyscf_atomic_benchmark(z, magnetic, refinement=basis)
                for basis in (0, 1)
            ]
            cases.append({"Z": z, "magnetic": magnetic, "runs": references})
            comparisons.append(
                {
                    "Z": z,
                    "magnetic": magnetic,
                    "radial": radial,
                    "pyscf_reference_refinement": references[-1]["refinement"],
                    "absolute_deviations": compare_gaussian_solutions(
                        radial, references[-1]
                    ),
                }
            )
    return {
        "nuclear_model": "Gaussian erf(r/R), width in Compton units",
        "units": "m1 unless explicitly Hartree",
        "cases": cases,
    }, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=[
            "all",
            "bare",
            "hydrogen",
            "lifetimes",
            "discharge",
            "magnetic-integrals",
            "atom",
            "family",
            "pyscf",
            "surface",
        ],
        default="all",
    )
    parser.add_argument(
        "--cells", type=int, default=160, help="1s Schur cells per region"
    )
    parser.add_argument("--grid", type=int, default=48, help="DHF radial cells")
    parser.add_argument(
        "--search-depth",
        type=int,
        default=2,
        help="relaxed promotion rounds per occupation search",
    )
    parser.add_argument(
        "--alternatives", type=int, default=2, help="promotions relaxed per round"
    )
    parser.add_argument(
        "--mesh", choices=("standard", "surface", "auto"), default="auto"
    )
    parser.add_argument("--family", choices=CORE_FAMILIES, default="ball_drop_R30")
    parser.add_argument(
        "--Z", type=int, nargs="+", help="charge(s) for the specified section"
    )
    parser.add_argument("--N", type=int, help="number of magtrons, default neutral")
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument(
        "--profile", choices=["ball", "shell", "gaussian"], default="ball"
    )
    parser.add_argument("--alpha", type=float, default=MAGNETIC_ALPHA)
    parser.add_argument(
        "--magnetic",
        action="store_true",
        help="use magnetic PySCF benchmark parameters",
    )
    parser.add_argument(
        "--refinement",
        type=int,
        default=0,
        help="even-tempered Gaussian basis refinement",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="default for all sections combined: results/periodic_table_results.json",
    )
    args = parser.parse_args()
    if args.output is None:
        if args.section != "all" or args.Z is not None:
            parser.error("give --output for a partial table")
        args.output = (
            Path(__file__).resolve().parents[1]
            / "results"
            / "periodic_table_results.json"
        )
    if args.section == "all":
        hydrogen = hydrogen_spectrum()
        data = {
            "bare_1s": bare_table(args.cells),
            "bare_benchmarks": bare_benchmarks(),
            "hydrogen": hydrogen,
            "radiative_lifetimes": radiative_lifetimes(),
            "dhf_one_body_checks": radial_spectrum_crosscheck(hydrogen["families"]),
            "magnetic_integral_benchmarks": verify_magnetic_integrals(),
            "shell_surface_check": radial_surface_crosscheck(),
            "vacuum_discharge": vacuum_discharge_sequences(args.grid),
            "periodic": periodic_families(
                args.Z, args.grid, args.search_depth, args.alternatives
            ),
        }
        data["pyscf"], data["gaussian_comparisons"] = gaussian_benchmarks()
    elif args.section == "hydrogen":
        data = {"hydrogen": hydrogen_spectrum()}
    elif args.section == "lifetimes":
        data = {"radiative_lifetimes": radiative_lifetimes()}
    elif args.section == "discharge":
        if args.Z:
            data = {
                "vacuum_discharge": {
                    "sequences": [
                        vacuum_discharge_sequence(args.family, z, grid=args.grid)
                        for z in args.Z
                    ]
                }
            }
        else:
            data = {"vacuum_discharge": vacuum_discharge_sequences(args.grid)}
    elif args.section == "magnetic-integrals":
        data = {"magnetic_integral_benchmarks": verify_magnetic_integrals()}
    elif args.section == "bare":
        data = {"bare_1s": bare_table(args.cells), "bare_benchmarks": bare_benchmarks()}
    elif args.section == "family":
        rows = run_family(
            args.family,
            args.Z,
            args.grid,
            args.search_depth,
            args.alternatives,
            args.mesh,
        )
        data = {
            "family": args.family,
            "atoms": rows,
            "observables": family_observables(rows),
        }
    elif args.section == "surface":
        data = {"shell_surface_check": radial_surface_crosscheck()}
    elif args.section == "pyscf":
        charges = args.Z or ([2, 8, 20] if args.magnetic else [2, 10, 20])
        data = {"pyscf_comparisons": []}
        for z in charges:
            gaussian = pyscf_atomic_benchmark(z, args.magnetic, args.refinement)
            radial = radial_gaussian_benchmark(z, args.magnetic, args.grid)
            delta = (
                compare_gaussian_solutions([radial], gaussian)
                if radial["status"] == "converged"
                else None
            )
            data["pyscf_comparisons"].append(
                {"gaussian": gaussian, "radial": radial, "absolute_differences": delta}
            )
    else:
        charges = args.Z or [1]
        data = {
            "atoms": [
                radial_atom(
                    z,
                    z if args.N is None else args.N,
                    args.radius,
                    args.profile,
                    args.alpha,
                    args.grid,
                    search_depth=args.search_depth,
                    keep_alternatives=args.alternatives,
                    mesh="standard" if args.mesh == "auto" else args.mesh,
                )
                for z in charges
            ]
        }
    write_json(args.output, data)


if __name__ == "__main__":
    main()
