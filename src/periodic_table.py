#!/usr/bin/env python3
"""Finite-core Dirac spectra and spherical atomic structure in Compton units."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError, cholesky_banded, eigh_tridiagonal
from scipy.optimize import brentq

MAGNETIC_ALPHA = 34.2589998
CORE_FAMILIES = {
    "ball_drop_R30": ("ball", 30.0, 1 / 3),
    "ball_linear_R30": ("ball", 30.0, 1.0),
    "shell_drop_R18": ("shell", 18.0, 1 / 3),
    "shell_linear_R18": ("shell", 18.0, 1.0),
    "ball_soliton_drop": ("ball", 137.036, 1 / 3),
    "ball_soliton_linear": ("ball", 137.036, 1.0),
}
TABLE_Z = (*range(1, 43), 50, 70, 82)


class GroundStateElements:
    """Schur complement of the lower radial Dirac equation in the 1s channel."""

    def __init__(self, coupling, radius, profile, cells):
        if not (coupling > 0 and radius > 0 and cells >= 12):
            raise ValueError("positive coupling and radius, and at least 12 cells required")
        self.radius = radius
        # Resolve both the regular interior and the exponential/exterior Coulomb tail.
        self.nodes = np.r_[np.linspace(0, radius, cells + 1),
                           np.geomspace(radius, 3 * radius + 60 / coupling, cells + 1)[1:]]
        dx = np.diff(self.nodes)
        unit_x, unit_w = np.polynomial.legendre.leggauss(5)
        self.left = (1 - unit_x) / 2
        self.right = (1 + unit_x) / 2
        self.inv_dx = 1 / dx
        self.r = self.nodes[:-1, None] + dx[:, None] * self.right
        if profile == "shell":
            self.v = -coupling / np.maximum(self.r, radius)
        elif profile == "ball":
            self.v = np.where(self.r < radius, -coupling * (3 - (self.r / radius)**2)
                              / (2 * radius), -coupling / self.r)
        else:
            raise ValueError(f"unsupported profile {profile!r}")
        self.weights = self.r**2 * (dx[:, None] * unit_w / 2)
        self.exterior = self.nodes[:-1] >= radius
        mass_left = self.weights @ self.left
        mass_right = self.weights @ self.right
        self.scale = 1 / np.sqrt(mass_left + np.r_[0, mass_right[:-1]])
        self.potential_diag, self.potential_off = self._local_mass(1 + self.v)
        self.mass_diag, self.mass_off = self._local_mass(1.)

    def _local_mass(self, potential):
        wv = self.weights * potential
        left = wv @ (self.left**2)
        right = wv @ (self.right**2)
        cross = wv @ (self.left * self.right)
        return left + np.r_[0, right[:-1]], cross[:-1]

    def matrix(self, energy):
        stiff = np.sum(self.weights / (1 + energy - self.v), axis=1) * self.inv_dx**2
        diag = stiff + np.r_[0, stiff[:-1]] + self.potential_diag - energy * self.mass_diag
        off = -stiff[:-1] + self.potential_off - energy * self.mass_off
        return diag * self.scale**2, off * self.scale[:-1] * self.scale[1:]

    def positive(self, energy):
        # Inertia at a trial energy avoids selecting a positive box state after diving.
        diag, off = self.matrix(energy)
        try:
            cholesky_banded(np.vstack((diag, np.r_[off, 0.])), lower=True,
                            check_finite=False)
            return True
        except LinAlgError:
            return False

    def lowest(self, energy, vectors=False):
        diag, off = self.matrix(energy)
        return eigh_tridiagonal(diag, off, eigvals_only=not vectors, select='i',
                                select_range=(0, 0), check_finite=False, tol=1e-14)

    def moments(self, energy):
        _, vec = self.lowest(energy, vectors=True)
        u = np.r_[self.scale * vec[:, 0], 0.]
        big = u[:-1, None] * self.left + u[1:, None] * self.right
        small = (np.diff(u) * self.inv_dx)[:, None] / (1 + energy - self.v)
        density = self.weights * (big**2 + small**2)
        density /= density.sum()
        return {"probability_outside": float(density[self.exterior].sum()),
                "mean_r_over_R": float((density * self.r).sum() / self.radius),
                "rms_r_over_R": float(np.sqrt((density * self.r**2).sum()) / self.radius)}


def bare_threshold_eigenvalue(coupling, radius, profile, cells=160):
    """Sign of the lowest finite-element Schur eigenvalue right at the sea edge."""
    return float(GroundStateElements(coupling, radius, profile, cells).lowest(-1.)[0])


def bare_subcritical(coupling, radius, profile, cells=160):
    return GroundStateElements(coupling, radius, profile, cells).positive(-1.)


def bare_ground(coupling, radius, profile, cells=160):
    elements = GroundStateElements(coupling, radius, profile, cells)
    if not elements.positive(-1.):
        return {"eps_1s_over_m": None, "subcritical": False,
                "probability_outside": None, "mean_r_over_R": None, "rms_r_over_R": None}
    if elements.positive(1.):
        raise ArithmeticError("box does not contain a bound 1s level")
    # Bisection of the signed inertia is robust for tightly bound, tiny-radius meshes.
    low, high = -1., 1.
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
    fractions = [1.] if profile == "shell" else [0.125, 0.25, 0.5, 0.75, 1.]
    center_depth = coupling / radius * (1.5 if profile == "ball" else 1.)
    trials = []
    for b in fractions:
        depth = coupling / radius * ((3-b*b)/2 if profile == "ball" else 1.)
        trials.append((2-depth + (math.pi/(b*radius))**2/depth, b))
    upper, fraction = min(trials)
    return {"center_depth": center_depth, "threshold_form_lower_bound": 2-center_depth,
            "threshold_form_trial_upper_bound": upper, "trial_radius_over_R": fraction}


def shell_threshold_arb(coupling):
    """Enclose a zero of the shell threshold matching determinant with Arb.

    For the large couplings used here the first crossing has 0 < kR < pi.
    The two signs are evaluated on decimal endpoints in multiprecision balls.
    """
    from flint import acb, arb, ctx

    if coupling <= math.pi:
        raise ValueError("this bracket is for a large-coupling shell")
    with ctx.workprec(max(256, int(8*coupling)+160)):
        a = arb(str(coupling))
        nu = 2*acb(1-a*a).sqrt()

        def sign(r):
            r = arb(repr(r))
            t = (a*(a-2*r)).sqrt()
            x = (8*a*r).sqrt()
            bessel = acb(x).bessel_k(nu)
            # K'_nu(x) = -K_(nu-1)(x)-nu*K_nu(x)/x.
            derivative = -acb(x).bessel_k(nu-1)-nu*bessel/x
            det = (bessel * t.cos() - (x/2)*derivative*(t.sin()/t)).real
            if det > 0:
                return 1
            if det < 0:
                return -1
            raise ArithmeticError("threshold determinant sign unresolved")

        lo = (coupling**2-(math.pi-1.e-8)**2)/(2*coupling)
        hi = coupling/2 - 1.e-10/coupling
        if (sign(lo),sign(hi)) != (-1,1):
            raise ArithmeticError("shell matching endpoints have unexpected signs")
        while hi-lo > 3.e-11:
            mid = (lo+hi)/2
            if sign(mid) < 0:
                lo = mid
            else:
                hi = mid
        return {"coupling":coupling, "R_negative_det":repr(lo), "R_positive_det":repr(hi),
                "precision_bits":ctx.prec}


def bare_benchmarks():
    rows = []
    for z, published in ((160,-0.296), (170,-0.664), (175,-0.883), (177,-0.978)):
        energies = [bare_ground(z/137.035999084, 0.031, "shell", n)["eps_1s_over_m"]
                    for n in (400, 800, 1600)]
        rows.append({"Z": z, "published": published, "eps": energies,
                     "abs_difference_finest": abs(energies[-1] - published)})
    return {"godunov_table_I": rows, "mR": 0.031, "cells_per_region": [400,800,1600],
            "shell_threshold_arb": [shell_threshold_arb(MAGNETIC_ALPHA*z) for z in (1,2,4,9)]}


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
            bounds = depth_bounds(MAGNETIC_ALPHA*z, radius, profile)
            e = fine["eps_1s_over_m"]
            if e is None and bounds["threshold_form_lower_bound"] >= 0:
                raise ArithmeticError("positive lower bound contradicts computed diving")
            if e is not None and bounds["threshold_form_trial_upper_bound"] < 0:
                raise ArithmeticError("negative trial energy contradicts a gap 1s")
            rows[str(z)] = {"radius": radius, "subcritical": fine["subcritical"],
                            "eps_1s_over_m": e, **bounds,
                            "mesh_energy_change": e - coarse["eps_1s_over_m"] if e is not None else None}
        data[family] = rows
    return data


# First-order magnetic interaction on a spherical configuration average.
# See docs/04-periodic-table-and-inverse-design.md for conventions.
import math
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _gaunt_3j(a, b, c, ma, mb, mc):
    """Integral-j Wigner 3j from the finite Racah sum."""
    if (ma + mb + mc or max(abs(ma)-a, abs(mb)-b, abs(mc)-c) > 0
            or not abs(a-b) <= c <= a+b):
        return 0.0
    fac = math.factorial
    norm = fac(a+b-c)*fac(a-b+c)*fac(-a+b+c)/fac(a+b+c+1)
    norm *= fac(a-ma)*fac(a+ma)*fac(b-mb)*fac(b+mb)*fac(c-mc)*fac(c+mc)
    lo = max(0, b-c-ma, a+mb-c)
    hi = min(a+b-c, a-ma, b+mb)
    series = sum((-1)**z / (fac(z)*fac(a+b-c-z)*fac(a-ma-z)*fac(b+mb-z)
                              *fac(c-b+ma+z)*fac(c-a-mb+z)) for z in range(lo, hi+1))
    return (-1)**(a-b-mc)*math.sqrt(norm)*series


def _gaunt_l(kappa):
    return kappa if kappa > 0 else -kappa-1


def _gaunt_spinor_cg(kappa, m2, spin2):
    """Coefficient of Y_(l,m-s) chi_s in the Condon–Shortley spinor."""
    ell = _gaunt_l(kappa)
    if kappa < 0:
        return math.sqrt((2*ell+1 + spin2*m2)/(2*(2*ell+1)))
    return -spin2*math.sqrt((2*ell+1 - spin2*m2)/(2*(2*ell+1)))


@lru_cache(maxsize=None)
def _gaunt_element(ka, kb, ma, mb, k, t, scalar=False):
    """<a ma| C^k_(ma-mb-t) sigma_t |b mb>; t=-1,0,+1."""
    la, lb = _gaunt_l(ka), _gaunt_l(kb)
    M = (ma-mb)//2-t
    if abs(M) > k or (la+lb+k) % 2:
        return 0.
    pref = math.sqrt((2*la+1)*(2*lb+1))*_gaunt_3j(la,k,lb,0,0,0)
    if not pref:
        return 0.
    total = 0.
    for sb in (-1, 1):
        sa = sb + 2*t
        if abs(sa) != 1:
            continue
        mla, mlb = (ma-sa)//2, (mb-sb)//2
        if abs(mla) > la or abs(mlb) > lb:
            continue
        spin = 1. if scalar else (sa if t == 0 else -t*math.sqrt(2.))
        total += (spin*_gaunt_spinor_cg(ka,ma,sa)*_gaunt_spinor_cg(kb,mb,sb)
                  *(-1)**mla*_gaunt_3j(la,k,lb,-mla,M,mlb))
    return pref*total


@lru_cache(maxsize=None)
def _gaunt_coefficients(ka, kb):
    """Magnetic-sublevel sums for P_a Q_b, Q_a P_b and current divergence."""
    da, db = 2*abs(ka), 2*abs(kb)
    rows = []
    for k in range(abs(ka)+abs(kb)+1):
        xx = xy = yy = ss = 0.
        for ma in range(1-da,da,2):
            for mb in range(1-db,db,2):
                scalar = _gaunt_element(ka,kb,ma,mb,k,0,True)
                ss += scalar*scalar
                for t in (-1,0,1):
                    x = _gaunt_element(ka,-kb,ma,mb,k,t)
                    y = _gaunt_element(-ka,kb,ma,mb,k,t)
                    xx += x*x
                    xy += x*y
                    yy += y*y
        if xx+yy+ss:
            rows.append((k,xx,xy,yy,ss))
    return rows


def _gaunt_triangular(lo, hi):
    """Double quadrature on r<s with half weight on the diagonal."""
    return float(np.dot(np.cumsum(lo)-0.5*lo, hi))


def magnetic_first_order(r, w, orbitals, alpha):
    """Return (Gaunt, full static Breit) in units of the radial Hamiltonian.

    r is a positive increasing radial grid, w weights dr. Each occupied entry
    is (kappa, q, P, Q) with normalized real radial functions and phases
    (P Omega_kappa, i Q Omega_-kappa)/r. Both energies include exchange.
    """
    r, w = np.asarray(r), np.asarray(w)
    occupied = [(int(k), q, p, s) for k,q,p,s in orbitals if q > 0]
    gaunt = retardation = 0.
    for a, (ka,qa,pa,sa) in enumerate(occupied):
        da = 2*abs(ka)
        for b in range(a+1):
            kb,qb,pb,sb = occupied[b]
            db = 2*abs(kb)
            # Factor 1/2 for unordered particles, and exact joint probability
            # of occupying a specified pair of distinct magnetic substates.
            weight = 0.5*qa*(qa-1)/(da*(da-1)) if a == b else qa*qb/(da*db)
            if not weight:
                continue
            x, y = w*pa*sb, w*sa*pb
            h = (y-x)/r
            t = (kb-ka)*(x+y)/r
            for k,xx,xy,yy,ss in _gaunt_coefficients(ka,kb):
                if xx+yy:
                    lo, hi = r**k, r**(-k-1)
                    kernel = (xx*_gaunt_triangular(x*lo,x*hi)
                              + yy*_gaunt_triangular(y*lo,y*hi)
                              - xy*(_gaunt_triangular(x*lo,y*hi)
                                    + _gaunt_triangular(y*lo,x*hi)))
                    gaunt += 2*alpha*weight*kernel
                if ss and a != b:
                    # After two integrations by parts the |r-s| multipoles
                    # require no derivatives of interpolated radial orbitals.
                    for u,v,c in ((k,1-k,-1/(2*k-1)), (k+2,-1-k,1/(2*k+3))):
                        integral = _gaunt_triangular(r**u*(t-u*h), r**v*(t-v*h))
                        retardation += alpha*weight*ss*c*integral
    return gaunt, gaunt+retardation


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
    from scipy.special import gamma
    from pyscf import gto, lib
    from pyscf.scf import dhf

    exponents = (0.9, 0.7, 0.35)
    basis = [[l, [z, 1.]] for l,z in enumerate(exponents)]
    mol = gto.M(atom="He 0 0 0", basis={"He": basis}, verbose=0)
    r = np.geomspace(5.e-8, 30., radial_points)
    w = r*math.log(r[-1]/r[0])/(radial_points-1)
    w[[0,-1]] *= .5
    nao = mol.nao_2c()
    tests = {"s2": {-1: 2}, "p6": {1: 2, -2: 4}, "s2p6": {-1: 2, 1: 2, -2: 4},
             "s2p6d10": {-1: 2, 1: 2, -2: 4, 2: 4, -3: 6}, "open_p_three_halves_2": {-2: 2}}
    rows = {}
    with lib.temporary_env(lib.param, LIGHT_SPEED=2.):
        overlap = dhf.get_ovlp(mol).diagonal().real
        for label, shells in tests.items():
            possibilities = []
            orbitals = []
            columns = np.zeros((2*nao,nao),complex)
            for k,q in shells.items():
                ell = _gaunt_l(k)
                z = exponents[ell]
                start = 2*ell**2+(2*ell if k<0 else 0)
                indices = range(start, start+2*abs(k))
                possibilities.append(combinations(indices,q))
                scale = 1.25+.3*k
                norm = (1+scale**2*overlap[nao+start])**-.5
                p = (norm*(2*(2*z)**(ell+1.5)/gamma(ell+1.5))**.5
                     *r**(ell+1)*np.exp(-z*r*r))
                small = scale*((ell+1+k)/r-2*z*r)*p/(2*lib.param.LIGHT_SPEED)
                orbitals.append((k,q,p,small))
                for idx in indices:
                    columns[idx,idx] = norm
                    columns[nao+idx,idx] = norm*scale
            reference = []
            for determinant in product(*possibilities):
                active = columns[:,[idx for inds in determinant for idx in inds]]
                dm = active @ active.conj().T
                shifts = []
                for full_breit in (False,True):
                    vj,vk = dhf._call_veff_gaunt_breit(mol,dm,1,None,full_breit)
                    shifts.append(.5*np.einsum("ij,ji->",dm,vj-vk).real)
                reference.append(shifts)
            analytic = np.mean(reference,axis=0)
            def radial(rr,ww,step):
                return magnetic_first_order(rr,ww,[(k,q,p[::step],s[::step]) for k,q,p,s in orbitals],1.)
            fine = np.array(radial(r,w,1))
            coarse = np.array(radial(r[::2],2*w[::2],2))
            extrap = (4*fine-coarse)/3
            rows[label] = dict(zip(("gaunt","breit"), (
                {"libcint":float(ref), "radial":float(hi), "radial_extrapolated":float(rich)}
                for ref,hi,rich in zip(analytic,fine,extrap))))
    return {"unit":"Hartree", "light_speed_au":2., "radial_points":radial_points,"shells":rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=["bare", "magnetic-integrals"], default="bare")
    parser.add_argument("--cells", type=int, default=160, help="elements per radial region")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.section == "magnetic-integrals":
        data = {"magnetic_integral_benchmarks": verify_magnetic_integrals()}
    else:
        data = {"bare_1s": bare_table(args.cells), "bare_benchmarks": bare_benchmarks()}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
