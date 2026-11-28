#!/usr/bin/env python3
"""Finite-core atomic and molecular phase boundaries in light-particle Compton units."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq

from dirac_salpeter import ALPHA_E, HBAR_C_GEV_M, prufer_mismatch
from periodic_table import (GroundStateElements, MAGNETIC_ALPHA, bare_ground,
                            bare_threshold_eigenvalue, depth_bounds)

R2014 = 1500 * 1.5e-19 / HBAR_C_GEV_M
ALPHAS = (ALPHA_E, .1, .3, 1., 3., 10., MAGNETIC_ALPHA, 4*MAGNETIC_ALPHA, 9*MAGNETIC_ALPHA)
RADII = (.05, .3, R2014, 3., 10., 18., 30., 60., 100., 137.036, 300.)
CHARGES = (1, 2, 6, 8, 14, 20)
PROFILES = ("ball", "shell")
MASS_RATIOS = (1., 2., 10000/1500, 10., 20., 50., 100.)
SCALAR_STRENGTHS = (0., .5, 1., 1.2, 2., 4., 10.)
SCALAR_RANGES = (0., .01, .1, .5, 1., 2., 5.)
RESULTS = Path(__file__).resolve().parents[1] / "results"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def critical_coupling(radius, profile, cells):
    """Z*alpha at which the nodeless 1s branch first reaches the lower continuum."""
    def schur(g):
        return bare_threshold_eigenvalue(g, radius, profile, cells)
    upper = 4*(radius + 1.)
    while schur(upper) > 0:
        upper *= 2
    return brentq(schur, .5, upper, xtol=1e-10)


def critical_radius(coupling, profile, cells):
    """A point Coulomb field with 0 < Z*alpha <= 1 has no finite dive radius."""
    if coupling <= 1:
        return None
    def schur(r):
        return bare_threshold_eigenvalue(coupling, r, profile, cells)
    return brentq(schur, 1.e-4, 2*coupling+2, xtol=1e-8)


def max_two_center_depth(profile):
    """sup |V_A + V_B| R/(Z alpha) at d>=2R for identical rigid cores."""
    if profile == "shell":
        return 2.
    if profile != "ball":
        raise ValueError(profile)
    x = (3-math.sqrt(5))/2
    return 1.5 - x*x/2 + 1/(2-x)


def molecular_spectral_bound(g, radius, profile, subcritical):
    if not subcritical:
        return "dived_for_all_exterior_d"
    if max_two_center_depth(profile)*g < 2*radius:
        return "subcritical_for_all_exterior_d"
    return "two_center_spectrum_required"


def scalar_force(eta, y):
    """Exterior nuclear interaction for x=d/R in units Z^2 alpha/R."""
    if not (math.isfinite(eta) and math.isfinite(y)) or min(eta, y) < 0:
        raise ValueError("use finite, nonnegative scalar strengths and masses")
    exp2 = math.exp(-2*y)
    force = (1 - eta*(1+2*y)*exp2)/4
    potential = (1 - eta*exp2)/2
    result = dict(eta=eta, mS_R=y, V_contact=potential, force_contact=force,
                  scalar_overcomes_vector_somewhere_exterior=force < 0.,
                  V_negative_somewhere_exterior=potential < 0.,
                  stationary_x=None, stationary_curvature=None,
                  isolated_exterior_minimum=False)
    if eta == 1 and y == 0:
        result["stationary_type"] = "flat"
    elif y > 0 and force < 0:
        def numerator(u):
            return 1 - eta*(1+u)*math.exp(-u)
        upper = 2*y + 1
        while numerator(upper) < 0:
            upper *= 2
        u = brentq(numerator, 2*y, upper)
        x = u/y
        result.update(stationary_x=x, stationary_type="maximum",
                      stationary_curvature=-eta*y*y*math.exp(-u)/x)
    else:
        result["stationary_type"] = "no_isolated_stationary_point_exterior"
    return result


def one_particle_boundaries(cells):
    """Refine boundaries on a second mesh. The spill boundary uses the Z=1 orbital."""
    rows = []
    for profile in PROFILES:
        for r in RADII:
            paired = []
            for k in (cells, 2*cells):
                g_dive = critical_coupling(r, profile, k)
                left = min(.05/r, 0.1)
                right = g_dive * (1-1.e-5)
                def residual(g):
                    return bare_ground(g, r, profile, k)["probability_outside"] - .5
                p_left, p_right = residual(left), residual(right)
                if p_left * p_right <= 0:
                    crossing = brentq(residual, left, right, xtol=1e-8)
                else:
                    crossing = None
                paired.append((g_dive, crossing, p_right+.5))
            (old_d, old_p, _), (new_d, new_p, edge_p) = paired
            rows.append(dict(profile=profile, R=r, Z_alpha_dive=new_d,
                             dive_mesh_change=new_d-old_d, alpha_at_P1s_half=new_p,
                             spill_mesh_change=(new_p-old_p if None not in (new_p, old_p) else None),
                             P1s_at_0p99999_alpha_dive=edge_p))
    return rows


def spill_at_dive(cells):
    """Solve both 1s boundary equations simultaneously; the threshold state is normalizable."""
    rows = []
    for p in PROFILES:
        roots = []
        for k in (cells, 2*cells):
            def discrepancy(r):
                g = critical_coupling(r, p, k)
                return GroundStateElements(g, r, p, k).moments(-1.)["probability_outside"] - .5
            radius = brentq(discrepancy, .2, 2., xtol=2.e-7)
            roots.append((radius, critical_coupling(radius, p, k)))
        rows.append(dict(profile=p, R=roots[1][0], Z_alpha=roots[1][1],
                         change_R=roots[1][0]-roots[0][0],
                         change_Z_alpha=roots[1][1]-roots[0][1]))
    return rows


def atomic_rows(cells):
    rows = []
    for alpha in ALPHAS:
        for z in CHARGES:
            for p in PROFILES:
                for r in RADII:
                    state = bare_ground(z*alpha, r, p, cells)
                    e = state["eps_1s_over_m"]
                    prob = state["probability_outside"]
                    is_hydrogen = z == 1
                    rows.append(dict(alpha=alpha, Z=z, profile=p, R=r,
                                     C1_bare=state["subcritical"], bare_eps1s=e, bare_P1s=prob,
                                     C2_exterior_bound=molecular_spectral_bound(
                                         z*alpha, r, p, state["subcritical"]),
                                     neutral_status=("one_particle" if is_hydrogen else "uncomputed"),
                                     C1_neutral=(state["subcritical"] if is_hydrogen else None),
                                     neutral_eps1s=(e if is_hydrogen else None),
                                     P_HOMO=(prob if is_hydrogen else None),
                                     C3=(prob > .5 if is_hydrogen and prob is not None else None)))
    return rows


def shell_hellmann_feynman(cells):
    """d epsilon/dR = g(1-P_ext)/R^2 for a hollow shell with continuous V at R."""
    rows = []
    for g,r in ((.15,30.),(1.,3.),(MAGNETIC_ALPHA,18.)):
        delta = r*1e-4
        obs = bare_ground(g,r,"shell",cells)
        e_plus = bare_ground(g,r+delta,"shell",cells)["eps_1s_over_m"]
        e_minus = bare_ground(g,r-delta,"shell",cells)["eps_1s_over_m"]
        slopes = (e_plus-e_minus)/(2*delta), g*(1-obs["probability_outside"])/r**2
        rows.append(dict(Z_alpha=g,R=r,P1s_exterior=obs["probability_outside"],
                         dE_dR_centered=slopes[0],dE_dR_from_moment=slopes[1],
                         relative_difference=(slopes[0]-slopes[1])/slopes[1]))
    return rows


def primary_checks(cells):
    godunov = []
    for z, published in [(160,-.296), (170,-.664), (175,-.883), (177,-.978)]:
        coarse = bare_ground(z*ALPHA_E, .031, "shell", cells)["eps_1s_over_m"]
        e = bare_ground(z*ALPHA_E, .031, "shell", 8*cells)["eps_1s_over_m"]
        godunov.append(dict(Z=z, published=published, grid_energy=coarse,
                            refined_cells=8*cells, energy=e, difference=e-published))
    tests = []
    for g in (ALPHA_E, .1, .3):
        state = bare_ground(g, .05, "ball", cells)
        point = math.sqrt(1-g*g)
        tests.append(dict(alpha=g, radius=.05, exact_point_eps=point,
                          finite_ball_eps=state["eps_1s_over_m"],
                          finite_minus_point=state["eps_1s_over_m"]-point))
    return dict(Godunov_Table_I_shell_mR_0p031=godunov,
                shell_Hellmann_Feynman=shell_hellmann_feynman(cells),
                Godunov_source="https://arxiv.org/abs/1707.07497",
                finite_radius_point_Coulomb_comparison=tests)


def historical_points(cells):
    n1 = MAGNETIC_ALPHA
    alpha_ln = 1500*10000/(4*math.pi*246.22**2)
    alpha_nn = 10000**2/(4*math.pi*246.22**2)
    sample = {}
    for p in PROFILES:
        phase = prufer_mismatch(-1., -1, R2014, n1, p, alpha_s=alpha_ln,
                               m_s_over_m1=125.25/1500)
        sample[p] = dict(C1_pure_vector=bare_ground(n1,R2014,p,cells)["subcritical"],
                         C1_vector_plus_scalar=phase > 0,
                         dived_s_radial_levels_regularized_scalar=max(0, math.floor(-phase/math.pi)+1))
    strong = {}
    for label, number in (("Dirac",1),("Schwinger",2),("color_singlet",3)):
        g = number**2*n1
        strong[label] = dict(n_Dirac=number, alpha=g, Z=1,
                             radius_dive={p:critical_radius(g,p,cells) for p in PROFILES},
                             prescribed_R137p036={p:bare_ground(g,137.036,p,cells) for p in PROFILES})
    return dict(
        Campbell_2008=dict(Z=1, alpha=n1, m1_GeV=500., mass_ratio=20., R=None,
                           eta=0., source_model="Unregularized point magnetic Coulomb in a nonrelativistic Bohr calculation. No finite nuclear radius specified.",
                           physical_classification="No distinguished subcritical point-Coulomb 1s at this coupling. Every sufficiently small regularized core has a dived 1s.",
                           finite_core_Rcrit=strong["Dirac"]["radius_dive"]),
        Campbell_2014_SM_Higgs=dict(Z=1, alpha_IR=n1, m1_GeV=1500., mass_ratio=10000/1500,
                                   reported_atom_diameter_m=3e-19, R_specified=None,
                                   nuclear_R_proxy=R2014, mS_R_proxy=125.25/1500*R2014,
                                   alpha_light_heavy_mass_proportional=alpha_ln,
                                   alpha_heavy_heavy_mass_proportional=alpha_nn, eta_NN=alpha_nn/n1,
                                   unscreened_IR_charge_with_radius_proxy=sample,
                                   nuclear_force_with_radius_proxy=scalar_force(alpha_nn/n1,125.25/1500*R2014),
                                   source_model="Screening function and the nuclear radius are unspecified. Proxy uses half the quoted atomic diameter; the scalar mass-profile regularization follows the radial solver."),
        Dirac_charge_slices=strong,
        tHooft_Polyakov=dict(alpha=n1, Z=1, R=137.036,
                             meaning="Prescribed-core slice assumes m1 times the heavy core radius equals 137.036. A monopole's own mass-radius product alone does not fix this cross-species product.",
                             profiles=strong["Dirac"]["prescribed_R137p036"]))


def bare_map(cells):
    return dict(schema_version=1, units="m1=hbar=c=1", axes=dict(
        alpha=ALPHAS, Z=CHARGES, m1_R=RADII, profile=PROFILES, mass_ratio=MASS_RATIOS,
        alphaS_NN_over_alpha=SCALAR_STRENGTHS, mS_R=SCALAR_RANGES),
        assumptions=dict(
            atomic="Clamped single-center vector core. C1_bare refers to the adiabatic bare 1s. C1_neutral and C3 use the neutral occupation.",
            molecular="C2_exterior_bound concerns the bare one-magtron 1sigma_g branch conditional on any d>2R. A result at equilibrium additionally requires a potential minimum.",
            scalar="The variable eta is the strength between two nuclei in the specified V_NN. Light-heavy and light-light scalar couplings vanish on this map except in the labeled 2014 sensitivity calculation.",
            mass="Clamped electronic observables are independent of nuclear mass. Mass ratio enters the vibrational criterion on each calculated potential curve.",
            nulls="A null denotes undefined or unresolved; a dived level has no normalized bound orbital."),
        atomic_cells=cells*2, atomic=atomic_rows(2*cells),
        one_particle_boundaries=one_particle_boundaries(cells),
        one_particle_spill_at_dive=spill_at_dive(cells),
        scalar_nuclear_boundaries=[dict(mS_R=y, eta_force_reversal_at_contact=math.exp(2*y)/(1+2*y),
                                        eta_negative_V_at_contact=math.exp(2*y)) for y in SCALAR_RANGES],
        scalar_nuclear_grid=[scalar_force(eta,y) for eta in SCALAR_STRENGTHS for y in SCALAR_RANGES],
        named_points=historical_points(2*cells), benchmarks=primary_checks(2*cells))


def neutral_grid_points():
    # Interleave charge and length scales between shards.
    return [(alpha, z, p, r) for r in RADII for z in CHARGES if z > 1
            for p in PROFILES for alpha in ALPHAS]


def neutral_dhf_point(point, grid, radial_solver=None):
    if radial_solver is None:
        from periodic_table import radial_atom
        radial_solver = radial_atom
    alpha, z, p, r = point
    def solve(cells):
        return radial_solver(z, z, r, p, alpha=alpha, grid=cells, search_depth=1,
                             keep_alternatives=2, include_transverse=False)
    sol = solve(grid)
    data = dict(alpha=alpha, Z=z, profile=p, R=r, neutral_status=sol["status"],
                neutral_grid=grid, neutral_trials=sol.get("attempts_by_status",{}))
    if sol["status"] != "converged":
        return data
    prob = sol["homo_p_out"]
    energy = sol.get("neutral_1s")
    if not 0 <= prob <= 1:
        raise ArithmeticError("invalid exterior probability")
    p_shift = e_shift = None
    if abs(prob - .5) <= .08 or (energy is not None and energy+1 < .08):
        fine = solve(grid+24)
        data.update(refined_neutral_grid=grid+24, refinement_status=fine["status"])
        if fine["status"] != "converged":
            data.update(neutral_status="refinement_unresolved",coarse_P_HOMO=prob,
                        coarse_neutral_eps1s=energy)
            return data
        p_shift = fine["homo_p_out"]-prob
        if energy is not None and fine.get("neutral_1s") is not None:
            e_shift = fine["neutral_1s"]-energy
        sol, prob, energy = fine, fine["homo_p_out"], fine.get("neutral_1s")
        data.update(P_HOMO_mesh_change=p_shift,eps1s_mesh_change=e_shift)
    label = sol.get("spectroscopic_1s_status","untracked")
    c1 = energy is not None and label != "untracked" and energy+1 > abs(e_shift or 0.)
    c3 = (prob>.5 if p_shift is None or abs(prob-.5) > abs(p_shift) else None)
    status = "boundary_mesh_sensitive" if c3 is None else "AOC_converged" if c1 else "unresolved_1s"
    data.update(C1_neutral=True if c1 else None, neutral_eps1s=energy, P_HOMO=prob,
                C3=c3, neutral_status=status,
                spectroscopic_1s_status=label,orbital_stability_check=sol.get("stability_verified"),
                virial_mismatch_over_m1=sol.get("virial_mismatch"),
                neutral_subshells=[[o["nr"],o["kappa"],o["q"]] for o in sol["configuration"]],
                SCF_residual=sol["residual"])
    return data


def neutral_spill_radius(alpha,z,profile,lo,hi,configuration,grids=(48,64)):
    """Follow a specified subshell configuration through P_HOMO=1/2, then relax competitors."""
    from functools import cache
    from periodic_table import radial_atom
    cfg = {(nr,k):q for nr,k,q in configuration}
    levels = []
    for n in grids:
        @cache
        def evaluate(radius):
            sol = radial_atom(z,z,radius,profile,alpha=alpha,grid=n,config=cfg,include_transverse=False)
            if sol["status"] != "converged" or sol.get("homo_p_out") is None:
                raise ArithmeticError(f"fixed configuration failed near spill crossing at R={radius:g}")
            return sol["homo_p_out"]-.5
        a,b = evaluate(lo),evaluate(hi)
        if a*b > 0:
            levels.append(dict(grid=n,status="unbracketed",P_at_ends=[a+.5,b+.5]))
            continue
        root = brentq(evaluate,lo,hi,xtol=.005)
        competing = radial_atom(z,z,root,profile,alpha=alpha,grid=n,search_depth=1,
                                keep_alternatives=2,include_transverse=False)
        lower = sorted([[o["nr"],o["kappa"],o["q"]] for o in competing.get("configuration",[])])
        levels.append(dict(grid=n,fixed_R_half=root,P_at_ends=[a+.5,b+.5],
                           lowest_tested_configuration=lower,
                           P_HOMO_after_configuration_search=competing.get("homo_p_out"),
                           competing_search_status=competing["status"],
                           same_configuration=(lower==sorted(configuration))))
    return dict(alpha=alpha,Z=z,profile=profile,bracket=[lo,hi],
                followed_configuration=configuration,levels=levels)


def grid_key(row):
    return row["alpha"], row["Z"], row["profile"], row["R"]


def neutral_shard(index, count, grid, checkpoint, radial_solver=None):
    if not 0 <= index < count:
        raise ValueError("neutral shard index must be between 0 and count-1")
    rows = []
    if checkpoint.exists():
        previous = json.loads(checkpoint.read_text())
        if (previous["index"],previous["count"],previous["grid"]) != (index,count,grid):
            raise ValueError("incompatible neutral checkpoint")
        rows = previous["rows"]
    done = {grid_key(row) for row in rows}
    for point in neutral_grid_points()[index::count]:
        if point not in done:
            rows.append(neutral_dhf_point(point,grid,radial_solver))
            write_json(checkpoint,dict(index=index,count=count,grid=grid,rows=rows))
    return rows


def attach_neutrals(base, rows):
    targets = {grid_key(row):row for row in base["atomic"]}
    for row in rows:
        target = targets[grid_key(row)]
        if target["Z"] == 1:
            raise ValueError("use the one-particle state for neutral Z=1")
        if target["neutral_status"] == "uncomputed":
            target.update(row)
            continue
        if row["neutral_grid"] == target.get("neutral_grid"):
            raise ValueError(f"duplicate mesh at {grid_key(row)}")
        coarse,fine = sorted((row,target),key=lambda value:value["neutral_grid"])
        comparisons = dict(coarse_grid=coarse["neutral_grid"],fine_grid=fine["neutral_grid"],
                           coarse_P_HOMO=coarse.get("P_HOMO"),coarse_eps1s=coarse.get("neutral_eps1s"),
                           coarse_status=coarse["neutral_status"])
        decision = fine.get("C3")
        if decision is not None and coarse.get("C3") is not None and decision != coarse["C3"]:
            decision = None
        if fine is row:
            preserve = {k:target[k] for k in ("alpha","Z","profile","R","C1_bare","bare_eps1s",
                                             "bare_P1s","C2_exterior_bound")}
            target.clear()
            target.update(preserve,C1_neutral=None,neutral_eps1s=None,P_HOMO=None)
            target.update(row)
        target.update(C3=decision, mesh_comparison=comparisons)


# Relativistic two-centre Born–Oppenheimer surfaces in magnetic atomic units.
# Length a = 1/(m1 alpha), energy Eh = m1 alpha^2.
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
from scipy.interpolate import CubicSpline


def _mol_finite_core(mol, alpha, radius, profile, radial_order=18, indices=None):
    """Replace the analytical point-nucleus LL and SS integrals inside each core."""
    from pyscf.scf import dhf
    from scipy.special import roots_legendre

    h = dhf.get_hcore(mol)
    n = mol.nao_2c()
    if indices is None:
        indices = np.arange(n)
    else:
        rows = np.r_[indices, n + indices]
        h = h[np.ix_(rows, rows)]
        n = len(indices)
    if radius == 0:
        return h
    t, wt = roots_legendre(radial_order)
    t, wt = (1 + t) / 2, wt / 2
    ct, wct = roots_legendre(14)
    # Azimuth integration projects exactly onto equal m_j for axial nuclei.
    directions = np.column_stack((np.sqrt(1 - ct**2), np.zeros_like(ct), ct))
    angular_w = 2 * np.pi * wct
    mj = np.array([label[-1] for label in mol.spinor_labels(fmt=False)])
    mj = mj[indices]
    same_m = mj[:, None] == mj
    # Splitting the ball into panels also resolves a compact orbital in a broad core.
    boundaries = np.array([0.0, 0.08, 0.25, 0.55, 1.0]) * radius
    for center, charge in zip(mol.atom_coords(), mol.atom_charges()):
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            r = a + (b - a) * t
            potential = (
                (1.5 - 0.5 * (r / radius) ** 2)
                if profile == "ball"
                else np.ones_like(r)
            )
            weights = (charge * (b - a) * wt * (r - r * r * potential / radius))[
                :, None
            ] * angular_w
            pts = (center + r[:, None, None] * directions[None, :, :]).reshape(-1, 3)
            for name, sl, fac in [
                ("GTOval_spinor", slice(0, n), 1.0),
                ("GTOval_sp_spinor", slice(n, None), (0.5 * alpha) ** 2),
            ]:
                spinors = mol.eval_gto(name, pts)
                for block in spinors:
                    block = block[:, indices]
                    h[sl, sl] += (
                        fac
                        * same_m
                        * (block.conj().T @ (block * weights.reshape(-1, 1)))
                    )
    return (h + h.conj().T) * 0.5


def _mol_basis(z, alpha, radius, profile, quality):
    from pyscf.data.elements import ELEMENTS

    elem = ELEMENTS[z]
    if quality in ("gap1", "gap2"):
        g = z * alpha
        radial = max(1 / g, (radius**3 / g) ** 0.25 if profile == "ball" else radius)
        narrow = min(radius, radial)
        ns, np_, nd = (8, 3, 1) if quality == "gap1" else (13, 5, 2)
        basis = []
        for l, num, low, high in [
            (0, ns, 0.13, 16.0),
            (1, np_, 0.25, 3.0),
            (2, nd, 0.8, 2.0),
        ]:
            exps = np.geomspace(
                low / (alpha * radial) ** 2, high / (alpha * narrow) ** 2, num
            )
            basis.extend([[l, [float(q), 1.0]] for q in exps])
        return elem, {elem: basis}
    if alpha * radius < 0.75 / z:
        return elem, {"dz": "cc-pvdz", "tz": "cc-pvtz"}[quality]
    # Construct smooth uncontracted radial functions on the finite-core scale.
    natural = (radius**3 / (z * alpha)) ** 0.25 if profile == "ball" else radius
    width = max(0.35 / z, alpha * natural)
    ns, np_ = (5, 2) if quality == "dz" else (7, 3)
    s_exp = np.geomspace(0.18, 40.0, ns) / width**2
    p_exp = np.geomspace(0.35, 8.0, np_) / width**2
    basis = [[0, [float(q), 1.0]] for q in s_exp] + [
        [1, [float(q), 1.0]] for q in p_exp
    ]
    if quality == "tz":
        basis.append([2, [1.5 / width**2, 1.0]])
    return elem, {elem: basis}


def _mol_two_electrons(mol, alpha, orbital_e, coeff, nactive, parity_density=False):
    """Exact antisymmetrized Coulomb Hamiltonian on the supplied no-pair subspace."""
    from pyscf.ao2mo import r_outcore
    from scipy.sparse.linalg import eigsh

    n = min(len(orbital_e), nactive)
    # Preserve Kramers and spatial multiplets when applying an active-space cutoff.
    while n < len(orbital_e) and abs(orbital_e[n] - orbital_e[n - 1]) < 1e-9 * max(
        1.0, abs(orbital_e[n])
    ):
        n += 1
    l, s = np.split(coeff[:, :n], 2)
    s = s * (alpha * 0.5)

    def block(intor, co):
        return r_outcore.general_iofree(mol, co, intor=intor).reshape([n] * 4)

    eri = block("int2e_spinor", (l, l, l, l))
    mixed = block("int2e_spsp1_spinor", (s, s, l, l))
    eri += mixed + mixed.transpose(2, 3, 0, 1)
    del mixed
    eri += block("int2e_spsp1spsp2_spinor", (s, s, s, s))
    i, j = np.triu_indices(n, k=1)
    h = (
        eri[i[:, None], i[None, :], j[:, None], j[None, :]]
        - eri[i[:, None], j[None, :], j[:, None], i[None, :]]
    )
    h[np.diag_indices_from(h)] += orbital_e[i] + orbital_e[j]
    if np.max(abs(h - h.conj().T)) > 1e-8 * max(1, np.max(abs(h))):
        raise ArithmeticError(
            f"non-Hermitian determinant matrix at {mol.atom_coords()!r}, defect {np.max(abs(h - h.conj().T))!r}"
        )
    if len(i) < 320:
        if parity_density:
            vals, vecs = eigh(h, subset_by_index=(0, 0))
            eigenvalue, state = vals[0], vecs[:, 0]
        else:
            eigenvalue = eigh(h, eigvals_only=True, subset_by_index=(0, 0))[0]
    else:
        # Remove noise from magnetic sectors that decouple for the axial dimer.
        from scipy.sparse import csr_matrix

        h[abs(h) < 2e-13] = 0.0
        vals, vecs = eigsh(csr_matrix(h), k=1, which="SA", tol=1e-10)
        eigenvalue, state = vals[0], vecs[:, 0]
    populations = None
    if parity_density:
        from pyscf.scf import dhf

        slater = np.zeros((n, n), dtype=complex)
        slater[i, j] = state
        slater[j, i] = -state
        density = slater @ slater.conj().T
        n2 = mol.nao_2c()
        signs = np.repeat(
            [(-1) ** mol.bas_angular(k) for k in range(mol.nbas)],
            np.diff(mol.ao_loc_2c()),
        )
        # Inversion interchanges the identical sites with (-1)^l. The beta
        # sign of the lower block cancels the parity flip of sigma dot p.
        reflected = np.vstack(
            [
                np.roll(block, n2 // 2, axis=0) * signs[:, None]
                for block in np.split(coeff[:, :n], 2)
            ]
        )
        parity = coeff[:, :n].conj().T @ dhf.get_ovlp(mol) @ reflected
        difference = np.trace(density @ parity).real
        populations = {
            "even_population": float(1 + difference / 2),
            "odd_population": float(1 - difference / 2),
            "trace_one_particle_density": float(np.trace(density).real),
        }
    return float(eigenvalue), n, populations


@lru_cache(maxsize=1500)
def _mol_surface(
    alpha, radius, profile, z, d_au, quality, nactive, neutral, parity_density=False
):
    """Electronic energy (rest masses removed) in Eh; None separation denotes an atom."""
    from pyscf import gto, lib
    from pyscf.scf import dhf

    elem, basis = _mol_basis(z, alpha, radius, profile, quality)
    atoms = (
        [(elem, (0.0, 0.0, 0.0))]
        if d_au is None
        else [(elem, (0.0, 0.0, -0.5 * d_au)), (elem, (0.0, 0.0, 0.5 * d_au))]
    )
    n_el = z if d_au is None else 2 * z
    mol = gto.M(
        atom=atoms, basis=basis, unit="Bohr", spin=n_el % 2, verbose=0, max_memory=1400
    )
    with lib.temporary_env(lib.param, LIGHT_SPEED=1 / alpha):
        is_sigma_only = not neutral
        n2 = mol.nao_2c()
        indices = (
            np.array(
                [
                    i
                    for i, label in enumerate(mol.spinor_labels(fmt=False))
                    if label[-1] == "1/2"
                ]
            )
            if is_sigma_only
            else None
        )
        h = _mol_finite_core(mol, alpha, alpha * radius, profile, indices=indices)
        s = dhf.get_ovlp(mol)
        if indices is not None:
            rows = np.r_[indices, n2 + indices]
            s = s[np.ix_(rows, rows)]
            n2 = len(indices)
        from scipy.linalg import block_diag

        # Near the united-atom limit, translated functions become duplicates.
        # Remove dependent large functions and their matched kinetic partners.
        overlap, vectors = eigh(s[:n2, :n2])
        keep = overlap > overlap[-1] * (
            1e-4 if d_au is not None and d_au < 0.13 else 1e-8
        )
        n = int(keep.sum())
        if n < n2:
            rotation = block_diag(vectors[:, keep], vectors[:, keep])
            all_e, small_c = eigh(
                rotation.conj().T @ h @ rotation, rotation.conj().T @ s @ rotation
            )
            all_c = rotation @ small_c
        else:
            all_e, all_c = eigh(h, s)
        eps = all_e[n]
        # In a finite RKB basis the lower block is wholly below the edge;
        # its Schur complement fixes the count across the lower continuum.
        if eps * alpha**2 <= -2:
            return {
                "one": None,
                "neutral": None,
                "electronic_branch": "below_lower_threshold",
                "nactive": 0,
            }
        energies, coeff = all_e[n:], all_c[:, n:]
        ene = None
        active = 0
        population = None
        if neutral:
            if n_el == 1:
                ene = eps
            elif n_el == 2:
                ene, active, population = _mol_two_electrons(
                    mol, alpha, energies, coeff, nactive, parity_density
                )
        result = {
            "one": float(eps),
            "neutral": ene,
            "electronic_branch": "gap",
            "nactive": active,
        }
        if parity_density:
            result["inversion_parity"] = population
        return result


def _mol_curve(
    alpha,
    radius,
    profile,
    z,
    quality="dz",
    nactive=24,
    neutral=True,
    ds_au=None,
    ratios=(0.0, 0.25, 1.2),
    ranges=(0.0, 0.01, 1.0),
):
    """Exterior two-centre curves and stable minima in the specified finite basis."""
    if neutral and z != 1:
        raise ValueError("the correlated neutral solver requires two magtrons")
    x = alpha * radius
    natural = max(1 / z, x)
    if ds_au is None:
        ds_au = sorted(
            set(
                [2 * x]
                + [
                    float(t * natural)
                    for t in (
                        0.55,
                        0.75,
                        0.9,
                        1.05,
                        1.2,
                        1.35,
                        1.5,
                        1.7,
                        2.0,
                        2.35,
                        2.8,
                        3.5,
                        5.0,
                        8.0,
                    )
                    if t * natural > 2 * x
                ]
                + [2 * x + t * natural for t in (0.06, 0.20, 0.48, 1.0, 2.0, 5.0)]
            )
        )
    atom = _mol_surface(alpha, radius, profile, z, None, quality, nactive, neutral)
    obs = [
        _mol_surface(alpha, radius, profile, z, float(d), quality, nactive, neutral)
        for d in ds_au
    ]
    data = {
        "alpha": alpha,
        "R": radius,
        "profile": profile,
        "Z": z,
        "basis": quality,
        "max_active_spinors": nactive,
        "state": "neutral two-electron" if neutral else "one-electron molecular ion",
        "separation_a0": ds_au,
        "atomic": atom,
        "electronic_Eh": obs,
        "scalar_channels": [],
    }
    if atom["one"] is None:
        data["status"] = "isolated one-electron branch dived"
        return data
    surface = "neutral" if neutral else "one"
    diss = atom["one"] * (2 if neutral else 1)
    if any(r[surface] is None for r in obs):
        # Continue on the connected interval from dissociation down to the first dive.
        start = max(i for i, r in enumerate(obs) if r[surface] is None) + 1
    else:
        start = 0
    xs = np.array(ds_au[start:])
    electronic = np.array([r[surface] for r in obs[start:]])
    if len(xs) < 4:
        data["status"] = "insufficient points on the subcritical molecular branch"
        return data
    energies = CubicSpline(xs, electronic)
    for ratio, sr in [(0.0, 0.0)] + [(a, b) for a in ratios if a for b in ranges]:

        def scalar(d):
            return z * z * (1 - ratio * np.exp(-sr * d / x)) / d

        def u(d, exact=False):
            el = (
                _mol_surface(
                    alpha, radius, profile, z, float(d), quality, nactive, neutral
                )[surface]
                if exact
                else energies(d)
            )
            if el is None:
                return np.inf
            return el + scalar(d) - diss

        tab = electronic + scalar(xs) - diss
        minima = []
        for i in range(1, len(xs) - 1):
            if tab[i] >= min(tab[i - 1], tab[i + 1]):
                continue
            # A spline is used only to locate the neighbourhood. Fit a shrinking
            # quadratic to independently diagonalized energies for stationarity.
            d = minimize_scalar(u, method="bounded", bounds=(xs[i - 1], xs[i + 1])).x
            valid = True
            changes = []
            for frac in (0.022, 0.009, 0.004):
                step = min(frac * d, 0.3 * (d - 2 * x), 0.3 * (d - xs[0]))
                if step < 1e-7 * natural:
                    valid = False
                    break
                left, mid, right = [u(a, True) for a in (d - step, d, d + step)]
                k = (left + right - 2 * mid) / step**2
                if not np.isfinite(k) or k <= 0:
                    valid = False
                    break
                correction = -(right - left) / (2 * step * k)
                if abs(correction) > 0.15 * d:
                    valid = False
                    break
                changes.append(float(correction))
                d += correction
            if not valid or d <= 2 * x:
                continue
            step = min(0.002 * d, 0.3 * (d - 2 * x), 0.3 * (d - xs[0]))
            if step <= 0:
                continue
            left, mid, right = [u(a, True) for a in (d - step, d, d + step)]
            k = (left + right - 2 * mid) / step**2
            if not (left > mid < right and k > 0):
                continue
            de = -mid
            critical_mass = k / (2 * de**2) if de > 0 else None
            vals = {
                str(m): float((de - 0.5 * np.sqrt(2 * k / m)) * alpha**2)
                for m in (1.0, 2.0, 20 / 3, 10.0, 20.0, 50.0, 100.0)
            }
            eps1 = (
                1
                + alpha**2
                * _mol_surface(
                    alpha, radius, profile, z, float(d), quality, nactive, neutral
                )["one"]
            )
            minima.append(
                {
                    "d_eq_a0": float(d),
                    "d_eq_over_R": float(d / x),
                    "De_Eh": float(de),
                    "De_over_m1": float(alpha**2 * de),
                    "curvature_Eh_per_a0_squared": float(k),
                    "left_center_right_Eh": [float(t) for t in (left, mid, right)],
                    "verification_half_step_a0": float(step),
                    "last_Newton_step_a0": changes[-1],
                    "bare_eps_1sigma_over_m1": float(eps1),
                    "C2": bool(eps1 > -1),
                    "harmonic_D0_positive_above_mass_ratio": None
                    if critical_mass is None
                    else float(critical_mass),
                    "D0_over_m1_by_mass_ratio": vals,
                }
            )
        data["scalar_channels"].append(
            {"alpha_S_over_alpha": ratio, "mS_R": sr, "minima": minima}
        )
    data["status"] = "sampled"
    return data


def molecular_phase_cases():
    """Inputs for the sampled neutral curves and basis checks (R in 1/m1)."""
    q = 1 / 137.035999084
    return [
        ("hydrogen_benchmark", q, 0.05, "ball", "dz", 20, (0.0,), (0.0,)),
        ("weak_ball", 0.1, 0.05, "ball", "dz", 20, (0.0, 0.25, 1.2), (0.001, 0.01)),
        ("weak_shell", 0.1, 0.05, "shell", "dz", 20, (0.0, 0.25), (0.001,)),
        ("intermediate", 0.3, 0.3, "ball", "dz", 20, (0.0, 0.25), (0.01,)),
        ("extended_shell", 0.1, 3.0, "shell", "dz", 20, (0.0, 0.25), (0.1,)),
        ("minimal_dirac_ball", 34.258999771, 30.0, "ball", "dz", 24, (0.0,), ()),
        ("minimal_dirac_shell", 34.258999771, 18.0, "shell", "dz", 24, (0.0,), ()),
        ("soliton_ball", 34.258999771, 137.036, "ball", "dz", 24, (0.0,), ()),
        ("unit_coupling", 1.0, 0.3, "ball", "dz", 20, (0.0, 0.5), (0.1,)),
        (
            "unit_extended",
            1.0,
            1.140239411477864,
            "shell",
            "dz",
            24,
            (0.0, 0.5),
            (0.1,),
        ),
        ("strong_extended", 3.0, 3.0, "shell", "dz", 24, (0.0, 0.5), (0.1,)),
    ]


def _mol_run_case(case):
    key, alpha, r, p, basis, nactive, ratios, ranges = case
    x = alpha * r
    if x < 0.35:
        ds = sorted(
            set(
                [2 * x]
                + [
                    d
                    for d in (
                        0.45,
                        0.65,
                        0.85,
                        1.05,
                        1.23,
                        1.4,
                        1.65,
                        1.95,
                        2.4,
                        3.1,
                        4.0,
                        6.0,
                        10.0,
                    )
                    if d > 2 * x
                ]
            )
        )
    else:
        ratios_d = (2.0, 2.04, 2.12, 2.25, 2.5, 3.0, 4.0, 6.0, 10.0)
        if key in ("minimal_dirac_ball", "minimal_dirac_shell"):
            ratios_d = sorted(
                set(ratios_d + (3.5, 5.0, 8.0, 12.0, 15.0, 18.0, 20.0, 25.0, 32.0))
            )
        ds = [float(x * t) for t in ratios_d]
    out = _mol_curve(alpha, r, p, 1, basis, nactive, True, ds, ratios, ranges)
    out["case_id"] = key
    return out


def molecular_basis_refinement():
    """Recompute a weak-coupling working point in a larger polarized spinor space."""
    alpha, r = 0.1, 0.05
    energy = lambda d: _mol_surface(alpha, r, "ball", 1, d, "tz", 32, True)
    diss = 2 * energy(None)["one"]

    def potential(d):
        return energy(d)["neutral"] + 1 / d - diss

    d = 1.4
    for step in (0.04, 0.012):
        left, mid, right = [potential(d + t) for t in (-step, 0.0, step)]
        curvature = (left + right - 2 * mid) / step**2
        d -= (right - left) / (2 * step * curvature)
    step = 0.005
    left, mid, right = [potential(d + t) for t in (-step, 0.0, step)]
    curvature = (left + right - 2 * mid) / step**2
    return {
        "alpha": alpha,
        "R": r,
        "Z": 1,
        "profile": "ball",
        "basis": "cc-pVTZ",
        "max_active_spinors": 32,
        "d_eq_a0": float(d),
        "d_eq_over_R": d / (alpha * r),
        "De_Eh": -mid,
        "verification_half_step_a0": step,
        "left_center_right_Eh": [left, mid, right],
        "curvature_Eh_per_a0_squared": curvature,
        "bare_eps_1sigma_over_m1": 1 + alpha**2 * energy(d)["one"],
        "harmonic_D0_positive_above_mass_ratio": curvature / (2 * mid**2),
    }


def molecular_nr_benchmark():
    """Nonrelativistic point-nucleus CI at the reference H2 equilibrium separation."""
    from pyscf import gto, scf, fci

    results = []
    for basis in ("cc-pVDZ", "cc-pVTZ", "cc-pVQZ"):
        d = 1.4011
        mol = gto.M(
            atom=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, d))],
            basis=basis,
            unit="Bohr",
            verbose=0,
            max_memory=1400,
        )
        mf = scf.RHF(mol).run()
        ci = fci.FCI(mf)
        energy = ci.kernel()[0]
        results.append(
            {
                "basis": basis,
                "U_bo_Eh": float(energy),
                "error_Eh": float(energy + 1.1744759314002167),
            }
        )
    return {
        "d_a0": d,
        "reference_U_bo_Eh": -1.1744759314002167,
        "source": "https://doi.org/10.1103/PhysRevA.82.032509",
        "results": results,
    }


def molecular_phase_map(atomic_points=()):
    return _mol_package(
        {
            "units": "magnetic atomic units: a0=1/(m1 alpha), Eh=m1 alpha^2",
            "curves": [_mol_run_case(case) for case in molecular_phase_cases()],
            "basis_refinement": molecular_basis_refinement(),
            "nonrelativistic_H2": molecular_nr_benchmark(),
            "gap_contours": molecular_gap_contours(atomic_points),
            "two_center_gap_benchmark": molecular_gap_benchmark(),
            "bond_parity": molecular_bond_parity(),
        }
    )


def _mol_axial_gap(g, rcore, separation, profile, fine, threshold=False):
    """Galerkin gerade 1sigma on two-center spin Gaussians with restricted kinetic balance."""
    from scipy.special import roots_legendre

    natural = max(1 / g, (rcore**3 / g) ** 0.25 if profile == "ball" else rcore)
    lower = 0.23 * min(rcore, natural)
    upper = 3 * max(natural, 1 / g)
    fine = bool(fine)
    widths = np.geomspace(lower, upper, 12 if fine else 8)
    rnodes, rweights = roots_legendre(13 if fine else 9)
    cnodes, cweights = roots_legendre(19 if fine else 13)
    ends = np.unique(
        np.r_[0.0, rcore, np.geomspace(lower * 0.7, upper * 9.0, 16 if fine else 11)]
    )
    if separation is not None and separation / 2 < ends[-1]:
        ends = np.unique(np.r_[ends, separation / 2])
    rr = (
        ends[1:, None] + ends[:-1, None] + np.diff(ends)[:, None] * rnodes[None, :]
    ) / 2
    wr = np.diff(ends)[:, None] * rweights / 2
    r = rr.ravel()[:, None]
    maxcos = (
        np.ones_like(r) if separation is None else np.minimum(1.0, separation / (2 * r))
    )
    c = (maxcos - 1 + (maxcos + 1) * cnodes) / 2
    w = (wr.ravel()[:, None] * r * r * (1 + maxcos) * 0.5 * cweights).ravel()
    z = (r * c).ravel()
    rho = (r * np.sqrt(1 - c * c)).ravel()

    def potential(dist):
        shape = (1.5 - 0.5 * (dist / rcore) ** 2) if profile == "ball" else 1.0
        return -g * np.where(dist <= rcore, shape / rcore, 1 / np.maximum(dist, 1e-14))

    vv = potential(np.hypot(z, rho))
    if separation is not None:
        vv += potential(np.hypot(z - separation, rho))
    large = []
    small = []
    specs = [(0, 0, widths)]
    if separation is not None:
        plo = np.geomspace(max(lower, natural * 0.14), upper, 5 if fine else 3)
        specs.extend([(1, 0, plo), (0, 1, plo)])
        if fine:
            specs.extend([(2, 0, plo[1::2]), (1, 1, plo[1::2])])
    for power, m, scales in specs:
        for width in scales:

            def localized(center):
                zz = (z - center) / width
                pp = rho / width
                e = np.exp(-0.5 * (zz * zz + pp * pp))
                f = (zz**power) * (pp**m) * e
                fz = (
                    -zz * f + (power * zz ** (power - 1) * pp**m * e if power else 0.0)
                ) / width
                fr = (-pp * f + (zz**power * e if m else 0.0)) / width
                if m:
                    return f, fr + f / rho, -fz
                return f, fz, fr

            vals = localized(0.0)
            if separation is not None:
                sign = (-1) ** (power + m)
                vals = [a + sign * b for a, b in zip(vals, localized(separation))]
            f, s0, s1 = vals
            zero = np.zeros_like(f)
            large.append(np.r_[zero, f] if m else np.r_[f, zero])
            small.append(np.r_[s0, s1])
    w2 = np.sqrt(np.tile(w, 2))

    def normalize(raw):
        b = np.array(raw) * w2
        b /= np.sqrt((b * b).sum(axis=1))[:, None]
        overlap, rot = eigh(b @ b.T)
        keep = overlap > 1e-9 * overlap[-1]
        return (rot[:, keep].T / np.sqrt(overlap[keep])[:, None]) @ b

    S = normalize(small)
    # Apply the same canonical rotation to the derivative of each large function.
    raw_l = np.array(large) * w2
    row_norm = np.linalg.norm(raw_l, axis=1)
    raw_l /= row_norm[:, None]
    eig, rot = eigh(raw_l @ raw_l.T)
    keep = eig > 1e-9 * eig[-1]
    lift = rot[:, keep].T / np.sqrt(eig[keep])[:, None]
    L = lift @ raw_l
    derivative = lift @ ((np.array(small) * w2) / row_norm[:, None])
    V = np.tile(vv, 2)
    t = S @ derivative.T
    h = np.block([[(L * (1 + V)) @ L.T, t.T], [t, (S * (V - 1)) @ S.T]])
    level = float(eigh(h, eigvals_only=True, subset_by_index=(len(S), len(S)))[0])
    if threshold:
        return level + 1
    return level if level > -1 else None


def molecular_gap_contours(atomic_points):
    """Bare gap checks on cells where the uniform exterior bound is inconclusive."""
    rows = []
    for point in atomic_points:
        if (
            not point["C1_bare"]
            or point["C2_exterior_bound"] == "subcritical_for_all_exterior_d"
        ):
            continue
        a, r, z, p = (point[key] for key in ("alpha", "R", "Z", "profile"))
        record = {
            key: point[key] for key in ("alpha", "R", "Z", "profile", "bare_eps1s")
        }

        def energy(distance, fine):
            return _mol_axial_gap(z * a, r, distance, p, fine)

        record["atomic_eps_by_basis"] = [energy(None, f) for f in (False, True)]
        record["eps_by_d_over_R"] = [
            [d, energy(d * r, False), energy(d * r, True)]
            for d in (2.0, 2.25, 3.0, 4.0, 6.0, 10.0)
        ]
        rows.append(record)
    return {
        "definition": "Bare 1sigma_g energy in m1 at each sampled d/R, coarse and extended spin-Gaussian RKB bases in axial quadrature. Null denotes a lower-threshold crossing in that basis.",
        "rows": rows,
    }


def _mol_package(data):
    """Factorize scalars and nuclear masses on the same electronic BO surfaces."""
    from scipy.optimize import brentq

    if "critical_separations" not in data:
        data["critical_separations"] = molecular_critical_separations(
            data["gap_contours"]["rows"]
        )
    for curve in data["curves"]:
        alpha, r, z = curve["alpha"], curve["R"], curve["Z"]
        x = alpha * r
        diss = (
            2 * curve["atomic"]["one"] if curve["atomic"]["one"] is not None else None
        )
        if diss is None:
            continue
        nodes = {
            d: v["neutral"]
            for d, v in zip(curve["separation_a0"], curve["electronic_Eh"])
        }
        first = max((d for d, v in nodes.items() if v is None), default=-1)
        nodes = {d: v for d, v in nodes.items() if d > first}
        for channel in curve["scalar_channels"]:
            eta, y = channel["alpha_S_over_alpha"], channel["mS_R"]
            for m in channel["minima"]:
                d = m["d_eq_a0"]
                step = m["verification_half_step_a0"]
                e = m["left_center_right_Eh"]
                for i, xx in enumerate([d - step, d, d + step]):
                    nodes[xx] = (
                        e[i] + diss - z * z * (1 - eta * np.exp(-y * xx / x)) / xx
                    )
                de, k = m["De_Eh"], m["curvature_Eh_per_a0_squared"]
                m["D0_over_m1_by_mass_ratio"] = {
                    str(ratio): float((de - 0.5 * np.sqrt(2 * k / ratio)) * alpha**2)
                    for ratio in (1.0, 2.0, 20 / 3, 10.0, 20.0, 50.0, 100.0)
                }
        if len(nodes) < 4:
            continue
        grid = []
        for d in sorted(nodes):
            if not grid or d - grid[-1] > 1e-6 * max(1.0, d):
                grid.append(d)
        # Interpolate d * U_neutral: nuclear and electronic monopoles cancel analytically.
        from scipy.interpolate import PchipInterpolator

        scaled = PchipInterpolator(grid, [d * (nodes[d] - diss) + z * z for d in grid])
        scan = np.unique(np.r_[grid, np.geomspace(grid[0], grid[-1], 1001)])
        slices = []
        for eta in (0.0, 0.5, 1.0, 1.2, 2.0, 4.0, 10.0):
            for y in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0):

                def slope(d):
                    t = y * d / x
                    return (
                        d * scaled(d, 1)
                        - scaled(d)
                        + z * z * eta * (1 + t) * np.exp(-t)
                    ) / d**2

                slopes = slope(scan)
                candidates = []
                for i in np.flatnonzero((slopes[:-1] < 0) & (slopes[1:] > 0)):
                    d = brentq(slope, scan[i], scan[i + 1])
                    t = y * d / x
                    k = float(
                        scaled(d, 2) / d
                        - 2 * scaled(d, 1) / d**2
                        + (
                            2 * scaled(d)
                            - z * z * eta * (2 + 2 * t + t * t) * np.exp(-t)
                        )
                        / d**3
                    )
                    de = float((z * z * eta * np.exp(-t) - scaled(d)) / d)
                    if k > 0 and d > 2 * x:
                        candidates.append(
                            [d / x, de * alpha**2, k / (2 * de**2) if de > 0 else None]
                        )
                slices.append(
                    {"eta": eta, "mS_R": y, "stationary_candidates": candidates}
                )
        curve["interpolated_scalar_slices"] = {
            "d_over_R_interval": [grid[0] / x, grid[-1] / x],
            "candidate_columns": [
                "d_over_R",
                "De_over_m1",
                "harmonic_positive_above_mass_ratio",
            ],
            "meaning": "Stationarity on a shape-preserving interpolation of d times the neutral scalar-free interaction, with the analytic scalar NN term added. Direct three-energy checks are recorded under scalar_channels. Empty lists cover this sampled interval only.",
            "rows": slices,
        }
    return data


def molecular_gap_benchmark():
    """Independent analytical-integral RKB cross-check of the axial gap evaluator."""
    result = []
    for a, r, z, p, ratio in [
        (1 / 137.035999084, 0.05, 8, "shell", 2.0),
        (0.3, 0.3, 1, "ball", 3.0),
        (34.258999771, 30.0, 1, "ball", 4.0),
        (34.258999771, 18.0, 1, "shell", 18.0),
    ]:
        one = _mol_surface(a, r, p, z, ratio * r * a, "gap2", 0, False)["one"]
        result.append(
            {
                "alpha": a,
                "R": r,
                "Z": z,
                "profile": p,
                "d_over_R": ratio,
                "axial_gap": _mol_axial_gap(z * a, r, ratio * r, p, True),
                "pyscf_gap": None if one is None else 1 + a * a * one,
            }
        )
    return result


def molecular_bond_parity():
    """Relativistic one-body inversion populations for a neutral two-electron dimer."""
    result = []
    for d in (1.4355, 1.1368, 10.0):
        out = _mol_surface(
            0.1, 0.05, "shell", 1, d, "dz", 20, True, parity_density=True
        )
        result.append(dict(d_a0=d, **out["inversion_parity"]))
    return {
        "alpha": 0.1,
        "R": 0.05,
        "profile": "shell",
        "basis": "cc-pVDZ",
        "points": result,
        "separations": "pure-vector minimum, scalar-assisted minimum, stretched dimer",
    }


def molecular_critical_separations(rows):
    """Locate the d = d_crit crossing on the branch connected to separated atoms."""
    from scipy.optimize import brentq

    out = []
    for row in rows:
        a, r, z, p = (row[key] for key in ("alpha", "R", "Z", "profile"))
        points = row["eps_by_d_over_R"]
        if all(v[1] is not None and v[2] is not None for v in points):
            continue
        item = {key: row[key] for key in ("alpha", "R", "Z", "profile")}
        roots = []
        checks = []
        for q, fine in enumerate((False, True), start=1):
            ds = [v[0] for v in points if v[q] is None]
            if not ds:
                roots.append(None)
                continue
            lo = max(ds)
            hi = min(
                (v[0] for v in points if v[0] > lo and v[q] is not None), default=lo * 2
            )

            def f(d):
                return _mol_axial_gap(z * a, r, d * r, p, fine, threshold=True)

            while f(hi) <= 0 and hi < 1e5:
                hi *= 2
            roots.append(float(brentq(f, lo, hi, xtol=0.0003)) if f(hi) > 0 else None)
        for d, c, fine_gap in points:
            if (c is None) != (fine_gap is None):
                one = _mol_surface(a, r, p, z, d * r * a, "gap2", 0, False)["one"]
                checks.append([d, None if one is None else 1 + a * a * one])
        item["dcrit_over_R_coarse_fine"] = roots
        item["pyscf_checks_at_disputed_d_over_R_eps"] = checks
        out.append(item)
    return out


# Neutral many-magtron dimers in a finite external-field no-pair spinor basis.


def _multi_occupy(fock, n_el):
    import numpy as np
    from scipy.linalg import eigh
    eig, co = eigh(fock, check_finite=False)
    occ = co[:, :n_el]
    return occ @ occ.conj().T


def _multi_determinant(one, g, n_el, mj):
    """Minimize the unrestricted no-pair Slater determinant for several initial fillings."""
    import numpy as np
    import warnings
    from scipy.linalg import solve, LinAlgError, LinAlgWarning
    h = np.diag(one).astype(complex)
    # g[p,q,r,s] uses the chemist's convention. J-K contracted with D[s,r].
    jk = np.ascontiguousarray(g - g.transpose(0,3,2,1)).reshape(len(h)**2,-1)
    space = max(1e-5, min(1., abs(one[min(n_el, len(h)-1)]-one[0])*.08))
    solutions = []
    for bias in (0., .1*space, space):
        dm = _multi_occupy(h - bias*mj, n_el)
        prev = None
        focks, errors = [], []
        for it in range(130):
            f = h + (jk @ dm.T.ravel()).reshape(h.shape)
            f = (f + f.conj().T)*.5
            error = f @ dm - dm @ f
            ene = .5*np.einsum('pq,qp',h+f,dm).real
            norm = np.linalg.norm(error)
            if prev is not None and abs(prev-ene) < 2e-10 and norm < 3e-8:
                break
            prev = ene
            if it > 1:
                focks, errors = (focks + [f])[-8:], (errors + [error.ravel()])[-8:]
                sz=len(focks)
                if sz>1:
                    ee=np.array(errors)
                    system=np.full((sz+1,sz+1),-1.)
                    system[:-1,:-1]=(ee @ ee.conj().T).real
                    system[-1,-1]=0.
                    rhs=np.zeros(sz+1)
                    rhs[-1]=-1
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore',LinAlgWarning)
                            co=solve(system,rhs,assume_a='sym',check_finite=False)
                        if max(abs(co))<100:
                            f=sum(c*ff for c,ff in zip(co,focks))
                    except LinAlgError:
                        pass
            dm_new = _multi_occupy(f,n_el)
            dm = (.6*dm+.4*dm_new) if it < 10 or norm>.1 else dm_new
        # A mixture of determinants is inadmissible. Check idempotency, stationarity and gap.
        purity = np.linalg.norm(dm@dm-dm)
        f=h+(jk @ dm.T.ravel()).reshape(h.shape)
        f=(f+f.conj().T)*.5
        err=float(np.linalg.norm(f@dm-dm@f))
        ene=float(.5*np.einsum('pq,qp',h+f,dm).real)
        if purity<5e-7 and err<1e-7:
            solutions.append((ene,err,float(np.einsum('pq,qp',dm,mj).real),it+1))
    return min(solutions) if solutions else None


@lru_cache(maxsize=2400)
def _multi_surface(z, alpha, radius, profile, d, quality="dz", nvirt=14, fit=False, virtual_per_center=True):
    """Fully relaxed determinant in a finite bare positive-branch subspace. Magnetic Eh."""
    import numpy as np
    from pyscf import gto, lib
    from pyscf.scf import dhf
    from pyscf.ao2mo import r_outcore
    from scipy.linalg import eigh
    elem,basis = _mol_basis(z,alpha,radius,profile,quality)
    if z in (14,20) and isinstance(basis,str):
        basis = {"dz":"def2-svp","tz":"def2-tzvp"}[quality]
    atoms = [(elem,(0.,0.,0.))] if d is None else [(elem,(0.,0.,-.5*d)),(elem,(0.,0.,.5*d))]
    mol=gto.M(atom=atoms,basis=basis,unit="Bohr",spin=0,verbose=0,max_memory=1100)
    with lib.temporary_env(lib.param,LIGHT_SPEED=1/alpha):
        h=_mol_finite_core(mol,alpha,alpha*radius,profile)
        s=dhf.get_ovlp(mol)
        e,c=eigh(h,s,check_finite=False)
        half=mol.nao_2c()
        e, c = e[half:], c[:,half:]
        eps=float(1+alpha**2*e[0])
        if eps<=-1:
            return {"energy_Eh":None,"bare_epsilon_over_m1":eps,"status":"bare lower continuum"}
        ne=mol.nelectron
        # nvirt counts virtual spinors per occupied centre. This gives a
        # complete pair of fragment spaces at dissociation when neither lies
        # on a multiplet boundary.
        n=min(len(e),ne+nvirt*(len(atoms) if virtual_per_center else 1))
        while n<len(e) and abs(e[n]-e[n-1])<1e-8*max(1.,abs(e[n-1])):
            n+=1
        c=c[:,:n]
        from fractions import Fraction
        mz=np.array([float(Fraction(t[-1])) for t in mol.spinor_labels(fmt=False)])
        mj=c.conj().T @ s @ (c*np.tile(mz,2)[:,None])
        large, small=np.split(c,2)
        small=small*(alpha/2)
        def integral(name, basis4):
            eri=r_outcore.general_iofree(mol,basis4,intor=name,max_memory=600,ioblk_size=80)
            return eri.reshape((n,)*4)
        if fit:
            g=_multi_density_fitted(mol,large,small,alpha*radius>=.75/z)
        else:
            g=integral("int2e_spinor",(large,)*4)
            cross=integral("int2e_spsp1_spinor",(small,small,large,large))
            g+=cross+cross.transpose(2,3,0,1)
            del cross
            g+=integral("int2e_spsp1spsp2_spinor",(small,)*4)
        solution = _multi_determinant(e[:n],g,ne,mj)
        if solution is None:
            return {"energy_Eh":None,"bare_epsilon_over_m1":eps,"status":"SCF not stationary"}
        energy,err,jz,it=solution
        return {"energy_Eh":energy,"bare_epsilon_over_m1":eps,"status":"stationary determinant",
                "active_spinors":n,"commutator_Eh":err,"Jz":jz,"iterations":it}


def _multi_separations(z,alpha,radius):
    x=alpha*radius
    length={2:3.,6:2.4,8:2.25,14:4.3,20:7.}[z]
    natural=max(length,x)
    return sorted(set([2*x]+[t*natural for t in (.65,.8,.9,1.,1.15,1.35,1.7,2.1,2.7,3.8,5.5)
                             if t*natural>2*x]+[2*x+t*natural for t in (.06,.26,.55,1.1,2.3)]))


def multi_neutral_curve(z,alpha,radius,profile,quality="dz",nvirt=14,separations=None,method="4c",scalar_points=None,virtual_per_center=True,stationary_search="local"):
    """Finite-basis neutral BO curve, including strictly exterior scalar interactions."""
    import numpy as np
    from scipy.interpolate import CubicSpline
    from scipy.optimize import brentq
    from functools import partial
    surface={"4c":partial(_multi_surface,virtual_per_center=virtual_per_center),
             "df-4c":partial(_multi_surface,fit=True,virtual_per_center=virtual_per_center),
             "sf-mp2":_multi_sf_surface,"sf-casscf":partial(_multi_sf_surface,correlation="casscf")}[method]
    ds=_multi_separations(z,alpha,radius) if separations is None else separations
    data={"Z":z,"alpha":alpha,"R":radius,"profile":profile,"basis":quality,
          "integrals":method,"state":("neutral unrestricted projected Dirac-Coulomb Hartree-Fock" if not method.startswith("sf-")
                   else ("spin-free X2C restricted HF with MP2 correlation" if method=="sf-mp2"
                         else "spin-free X2C full-valence CASSCF")),
          "requested_virtual_spinors":nvirt,"virtual_per_center":virtual_per_center,"atomic":None,"separation_a0":[],"electronic":[],
          "scalar_channels":[]}
    try:
        from periodic_table import bare_subcritical
    except ImportError:
        from src.periodic_table import bare_subcritical
    if not bare_subcritical(z*alpha,radius,profile,320):
        data["atomic"]={"status":"dived radial 1s","energy_Eh":None,"bare_epsilon_over_m1":None}
        data["status"]="isolated bare 1s dived"
        return data
    atom=surface(z,alpha,radius,profile,None,quality,nvirt)
    data["atomic"]=atom
    if atom["energy_Eh"] is None:
        data["status"]="isolated atom unresolved or dived"
        return data
    obs=[surface(z,alpha,radius,profile,float(d),quality,nvirt) for d in ds]
    data.update(separation_a0=ds,electronic=obs)
    # Require a connected path to dissociation. Skip any interval separated by a failed root.
    start=max((i+1 for i,v in enumerate(obs) if v["energy_Eh"] is None),default=0)
    ds=np.array(ds[start:])
    obs=obs[start:]
    if len(ds)<5:
        data["status"]="insufficient stationary solutions connected to dissociation"
        return data
    x=alpha*radius
    eis=np.array([v["energy_Eh"] for v in obs])
    atom_e=atom["energy_Eh"]
    # Subtract the isolated determinant and the known 1/d nuclear repulsion before fitting.
    unpert=eis+z*z/ds-2*atom_e
    spl=CubicSpline(ds,unpert)
    if scalar_points is None:
        scalar_points=[(0.,0.)]+[(eta,y) for eta in (.5,1.,1.2,2.,4.,10.)
                                 for y in (0.,.01,.1,.5,1.,2.,5.)]
    for eta,y in scalar_points:
        b=y/x
        def u(d,exact=False):
            if exact:
                e=surface(z,alpha,radius,profile,float(d),quality,nvirt)["energy_Eh"]
                if e is None: return np.nan
                base=e+z*z/d-2*atom_e
            else:
                base=spl(d)
            return base-z*z*eta*np.exp(-b*d)/d
        def grad(d):
            return spl(d,1)+z*z*eta*np.exp(-b*d)*(1+b*d)/d**2
        samples=[float(u(d)) for d in ds]
        minima=[]
        for i in range(1,len(ds)-1):
            if samples[i]>=min(samples[i-1],samples[i+1]):
                continue
            # The contact point can be thousands of Hartrees above the well.
            # A local quadratic avoids a spline oscillation propagating from it.
            offset=ds[i]
            p=np.polyfit(ds[i-1:i+2]-offset,samples[i-1:i+2],2)
            d=float(offset-p[1]/(2*p[0])) if p[0]>0 else float(offset)
            if not ds[i-1]<d<ds[i+1]: d=float(offset)
            # Distinct strong-force channels are evaluated at their own geometry.
            if stationary_search=="spline":
                if not grad(ds[i-1])<0<grad(ds[i+1]): continue
                d=brentq(grad,ds[i-1],ds[i+1])
            elif stationary_search!="local":
                raise ValueError(stationary_search)
            for frac in (.015,.006,.002):
                delta=min(frac*d,.25*(d-ds[0]))
                if delta<=0: break
                left,center,right=[u(d+t*delta,True) for t in (-1,0,1)]
                k=(left+right-2*center)/delta**2
                if not np.isfinite(k) or k<=0: break
                step=(left-right)/(2*k*delta)
                if abs(step)>.08*d: break
                if abs(step)<.15*delta and left>center<right:
                    mass={str(m):float((-center-.5*np.sqrt(2*k/m))*alpha**2)
                          for m in (1.,2.,10000/1500,10.,20.,50.,100.)}
                    if not method.startswith("sf-"):
                        eps=surface(z,alpha,radius,profile,float(d),quality,nvirt)["bare_epsilon_over_m1"]
                    else:
                        bare=_mol_surface(alpha,radius,profile,z,round(float(d),9),quality,0,False)
                        eps=None if bare["one"] is None else 1+alpha**2*bare["one"]
                    minima.append({"d_eq_over_R":float(d/x),"d_eq_a0":float(d),
                                   "curvature_Eh_per_a0_squared":float(k),"De_Eh":float(-center),
                                   "D0_over_m1_by_mass_ratio":mass,"bare_epsilon_over_m1":eps,
                                   "left_center_right_Eh":[float(left),float(center),float(right)],
                                   "half_step_a0":float(delta),"newton_residual_a0":float(step)})
                    break
                d+=step
        data["scalar_channels"].append({"alpha_S_over_alpha":eta,"mS_R":y,"minima":minima})
    data["status"]="sampled finite-basis curves"
    return _multi_dissociation(data)


@lru_cache(maxsize=2500)
def _multi_sf_surface(z,alpha,radius,profile,d,quality,nvirt,correlation="mp2"):
    """Spin-free one-electron X2C + spin-restricted HF/second-order correlation."""
    import numpy as np
    from scipy.special import roots_legendre
    from scipy.linalg import eigh
    from pyscf import gto, scf, mp
    from pyscf.x2c.x2c import _x2c1e_get_hcore
    from pyscf.data.elements import ELEMENTS
    if z*alpha>.2:
        raise ValueError("spin-free weak-coupling map requires Z alpha <= 0.2")
    el=ELEMENTS[z]
    basis={"dz":"def2-svp","tz":"def2-tzvp"}[quality]
    atoms=[(el,(0.,0.,0.))] if d is None else [(el,(0.,0.,-.5*d)),(el,(0.,0.,.5*d))]
    spin=({2:0,6:2,8:2,14:2,20:0} if d is None else {2:0,6:0,8:2,14:2,20:0})[z]
    mol=gto.M(atom=atoms,basis=basis,unit='Bohr',spin=spin,verbose=0,max_memory=1100)
    t,v,w,s=[mol.intor_symmetric(k) for k in ("int1e_kin","int1e_nuc","int1e_pnucp","int1e_ovlp")]
    rr=alpha*radius
    qr,wr=roots_legendre(12)
    ct,wct=roots_legendre(14)
    phi=np.arange(12)*2*np.pi/12
    rrgrid=(qr+1)*rr*.5
    pot=(1.5-.5*(rrgrid/rr)**2) if profile=="ball" else np.ones_like(rrgrid)
    ang=np.stack(np.broadcast_arrays(np.sqrt(1-ct[:,None]**2)*np.cos(phi),
                 np.sqrt(1-ct[:,None]**2)*np.sin(phi),ct[:,None]),axis=-1).reshape(-1,3)
    weights=(z*(rr/2)*wr*(rrgrid-rrgrid**2*pot/rr))[:,None]*np.repeat(wct*2*np.pi/12,12)
    for center in mol.atom_coords():
        pts=(center+rrgrid[:,None,None]*ang[None,:,:]).reshape(-1,3)
        vals=mol.eval_gto("GTOval_sph_deriv1",pts)
        for i,block in enumerate(vals):
            change=block.T@(block*weights.ravel()[:,None])
            if i==0:
                v+=change
            else:
                w+=change
    h=_x2c1e_get_hcore(t,v,w,s,1./alpha)
    # C2 is separately evaluated with a full four-component Dirac Hamiltonian at minima.
    estimate=float(1+alpha**2*eigh(h,s,eigvals_only=True,subset_by_index=(0,0))[0])
    mf=(scf.ROHF(mol) if spin else scf.RHF(mol))
    mf.get_hcore=lambda mol=None:h
    mf.conv_tol=2e-10
    mf.kernel()
    if not mf.converged:
        mf=mf.newton()
        mf.kernel()
    if not mf.converged:
        return {"energy_Eh":None,"bare_epsilon_over_m1":estimate,"status":"SCF not converged"}
    hf=mf.e_tot-mol.energy_nuc()
    if correlation=="casscf":
        from pyscf import mcscf
        if z not in (6,8,14): raise ValueError("full-valence CASSCF available for C, O and Si")
        n_centers=len(atoms)
        n_valence={6:4,8:6,14:4}[z]*n_centers
        casscf=mcscf.CASSCF(mf,4*n_centers,n_valence)
        casscf.fix_spin_(shift=.5,ss=(spin/2)*(spin/2+1))
        casscf.conv_tol=2e-9
        casscf.max_cycle_macro=100
        casscf.kernel()
        if not casscf.converged:
            return {"energy_Eh":None,"bare_epsilon_over_m1":estimate,"status":"CASSCF not converged"}
        corr=casscf.e_tot-mol.energy_nuc()-hf
    else:
        corr=mp.MP2(mf).run(verbose=0).e_corr
    return {"energy_Eh":float(hf+corr),"bare_epsilon_over_m1":estimate,
            "electronic_HF_Eh":float(hf),"correlation_Eh":float(corr),
            "spin_multiplicity":spin+1,"status":"spin-free X2C "+correlation.upper()}


def _multi_density_fitted(mol, large, small, scaled_core):
    """Coulomb-metric fit of the combined LL and RKB-SS transition density."""
    import numpy as np
    from pyscf import df
    from pyscf.df.r_incore import aux_e2
    from scipy.linalg import eigh
    auxbasis = df.addons.aug_etb(mol,beta=1.8) if scaled_core else "def2-universal-jkfit"
    aux=df.addons.make_auxmol(mol,auxbasis)
    metric, rotation=eigh(aux.intor("int2c2e_sph"))
    keep=metric>1e-13*max(metric)
    whitening=rotation[:,keep].T/np.sqrt(metric[keep,None])
    n=large.shape[1]
    b=None
    for opname,c in (("int3c2e_spinor",large),("int3c2e_spsp1_spinor",small)):
        raw=np.moveaxis(aux_e2(mol,aux,intor=opname),2,0)
        factors=(c.conj().T @ raw @ c).reshape(len(raw),-1)
        if b is None: b=factors
        else: b+=factors
    b=whitening@b
    return (b.T@b).reshape((n,)*4)


def _multi_dissociation(data):
    """Preserve raw wells while flagging a finite-space/MP2 dissociation mismatch."""
    if not data.get("separation_a0") or data["atomic"]["energy_Eh"] is None:
        return data
    rows=[(d,e["energy_Eh"]) for d,e in zip(data["separation_a0"],data["electronic"])
          if e["energy_Eh"] is not None]
    if not rows: return data
    d,e=rows[-1]
    residual=e+data["Z"]**2/d-2*data["atomic"]["energy_Eh"]
    data["furthest_geometry_B0_minus_separated_atoms_Eh"]=residual
    for channel in data["scalar_channels"]:
        for well in channel["minima"]:
            depth=well["De_Eh"]
            well["harmonic_D0_positive_above_mass_ratio"]=(well["curvature_Eh_per_a0_squared"]/(2*depth**2)
                                                          if depth>0 else None)
            well["dissociation_residual_fraction_of_De"]=abs(residual/depth) if depth else None
            well["dissociation_check"]=("tail within five percent of well depth"
                    if depth>0 and abs(residual)<.05*depth else "unresolved dissociation asymptote")
            # Huber & Herzberg ground-state spectroscopic constants in NIST SRD 69.
            # Convert the computed curvature with the physical isotope reduced mass.
            if (data["Z"] in (6,8) and abs(data["alpha"]-.00729735257)<1e-9
                    and channel["alpha_S_over_alpha"]==0.):
                z=data["Z"]
                isotope,reference_r,reference_frequency,nist_id={
                    6:(12.,1.24253,1854.71,"C12070154"),8:(15.994915,1.20752,1580.193,"C7782447")
                }[z]
                import math
                well["ordinary_isotope_comparison"]={
                    "reference":"https://webbook.nist.gov/cgi/cbook.cgi?ID="+nist_id+"&Mask=1000",
                    "computed_r_Angstrom":well["d_eq_a0"]*.529177210903,
                    "reference_r_Angstrom":reference_r,
                    "computed_harmonic_cm_inverse":219474.6313705*math.sqrt(
                        well["curvature_Eh_per_a0_squared"]/(.5*isotope*1822.888486)),
                    "reference_harmonic_cm_inverse":reference_frequency}
    return data


def multi_phase_cases():
    """Arguments for the sampled many-electron BO cuts, including basis comparisons."""
    ordinary=1/137.035999084
    minimal=34.2589998
    cases=[]
    full=[(0.,0.)]+[(eta,y) for eta in (.5,1.,1.2,2.,4.,10.) for y in (0.,.01,.1,.5,1.,2.,5.)]
    def add(z,alpha,radius,profile,quality,nvirt,method,ds,scalars,per_center,search):
        cases.append(dict(z=z,alpha=alpha,radius=radius,profile=profile,quality=quality,nvirt=nvirt,
                          method=method,separations=ds,scalar_points=scalars,
                          virtual_per_center=per_center,stationary_search=search))
    for z,alpha,radius,profile,nvirt,method in (
        (2,.1,.05,"ball",12,"4c"),(2,minimal,137.036,"ball",12,"4c"),
        (2,minimal,137.036,"shell",12,"4c"),(6,.1,.05,"ball",14,"df-4c"),
        (8,.1,.05,"shell",18,"df-4c"),
        *((z,.0072973525693,.05,p,0,"sf-mp2")
          for z,p in ((2,"ball"),(6,"ball"),(8,"shell"),(14,"ball"),(20,"shell")))):
        add(z,alpha,radius,profile,"dz",nvirt,method,_multi_separations(z,alpha,radius),full,False,"spline")
    for z,profile,quality in ((6,"ball","dz"),(8,"shell","dz"),(6,"ball","tz"),(14,"ball","dz")):
        lengths={6:2.4,8:2.28,14:4.29}
        ds=[t*lengths[z] for t in (.7,.85,.95,1.,1.1,1.25,1.6,2.2,3.5,6.)]
        add(z,ordinary,.05,profile,quality,0,"sf-casscf",ds,[(0.,0.),(.5,.01),(1.2,.5)],True,"local")
    for profile in ("shell","ball"):
        for quality in ("dz","tz"):
            ds=[t*minimal*137.036 for t in (2.,2.025,2.07,2.14,2.3,2.6,3.,4.,5.5,9.,16.)]
            add(2,minimal,137.036,profile,quality,80,"df-4c",ds,
                [(0.,0.),(.5,.5),(1.2,.5),(2.,1.),(4.,2.)],True,"local")
    for z,radius,profile,quality,nvirt in (
        (6,.05,"ball","dz",14),(8,.05,"shell","dz",14),(14,.05,"ball","dz",6),
        (20,.05,"ball","dz",6),(14,10.,"ball","tz",8),(20,10.,"shell","tz",8)):
        contact=2*.1*radius
        scale=max(contact,{6:2.4,8:2.25,14:4.3,20:7.}[z])
        ds=sorted({max(t*scale,contact) for t in (.6,.75,.9,1.,1.12,1.4,2.,3.5,7.,14.)})
        add(z,.1,radius,profile,quality,nvirt,"df-4c",ds,[(0.,0.),(.5,.5),(1.2,.5),(2.,1.)],True,"local")
    return cases


def multi_phase_map():
    curves=[]
    for kwargs in multi_phase_cases():
        result=multi_neutral_curve(**kwargs)
        result["reproduce"]=kwargs
        curves.append(result)
    return curves


def exterior_vibration(curve, masses=MASS_RATIOS):
    """J=0 nuclear eigenvalue on the computed exterior two-electron BO curve."""
    from scipy.interpolate import PchipInterpolator
    from scipy.linalg import eigh_tridiagonal
    if curve.get("state") != "neutral two-electron" or not curve.get("scalar_channels"):
        return None
    ds = np.asarray(curve["separation_a0"])
    neutral = [v["neutral"] for v in curve["electronic_Eh"]]
    start = max((i+1 for i,e in enumerate(neutral) if e is None), default=0)
    ds = ds[start:]
    if len(ds) < 5:
        return None
    diss = 2*curve["atomic"]["one"]
    # Interpolate the full Born–Oppenheimer potential, which is regular in the
    # well; interpolation of a large electronic+nuclear cancellation is ill-conditioned.
    net = np.asarray(neutral[start:]) + 1/ds - diss
    interp = PchipInterpolator(ds,net,extrapolate=False)
    alpha = curve["alpha"]
    x = alpha*curve["R"]
    channels = []
    for channel in curve["scalar_channels"]:
        if not channel["minima"]:
            continue
        results = []
        eta, y = channel["alpha_S_over_alpha"], channel["mS_R"]
        for m in masses:
            energies = []
            for n in (321,641):
                r = np.linspace(ds[0],ds[-1],n+2)
                h = r[1]-r[0]
                t = 1 / (m*h*h)
                v = interp(r[1:-1]) - eta*np.exp(-y*r[1:-1]/x)/r[1:-1]
                energies.append(float(eigh_tridiagonal(v+2*t,np.full(n-1,-t),
                    eigvals_only=True,select="i",select_range=(0,0))[0]))
            results.append(dict(mass_ratio=m, E0_over_m1=alpha**2*energies[1],
                                mesh_change=alpha**2*(energies[1]-energies[0])))
        channels.append(dict(eta=eta,mS_R=y,energies=results))
    return dict(interval_a0=[float(ds[0]),float(ds[-1])],
                interpretation="Dirichlet J=0 box on interpolated clamped-nuclei FCI surface. Negative energy tests binding with nuclear support confined outside contact. Mesh change tests the nuclear eigenproblem only.",
                channels=channels)


def minimum_observables(well, alpha, mass_ratio):
    k, de = well["curvature_Eh_per_a0_squared"], well["De_Eh"]
    eps = well.get("bare_eps_1sigma_over_m1",well.get("bare_epsilon_over_m1"))
    d0 = alpha**2*(de - .5*math.sqrt(2*k/mass_ratio))
    match = well.get("dissociation_check")
    tail_ok = match is None or match == "tail within five percent of well depth"
    bounds = well.get("basis_critical_mass_interval")
    common_sign = not (bounds and bounds[0] <= mass_ratio <= bounds[1])
    return dict(d_over_R=well["d_eq_over_R"], De_over_m1=de*alpha**2, D0_over_m1=d0,
                eps_1sigma_over_m1=eps, critical_mass_ratio=k/(2*de**2) if de>0 else None,
                C2=eps>-1 if eps is not None else None, C4=d0>0 if tail_ok and common_sign else None,
                basis_critical_mass_interval=bounds, dissociation_check=match)


def same_atomic_point(a,b):
    return (a["Z"] == b["Z"] and a["profile"] == b["profile"] and
            math.isclose(a["alpha"],b["alpha"],rel_tol=1e-8) and
            math.isclose(a["R"],b["R"],rel_tol=1e-8))


def attach_periodic_slices(data, periodic):
    """Use computed neutral paths at the minimal Dirac coupling, including off-grid R."""
    slices = []
    targets = {grid_key(row):row for row in data["atomic"]}
    for name,family in periodic.get("periodic",{}).get("families",{}).items():
        profile = name.split("_")[0]
        for raw in family["rows"]:
            z,r = raw["Z"],raw["R"]
            if z == 1 or z not in CHARGES or not min(RADII)<=r<=max(RADII):
                continue
            neutral = raw["neutral"]
            converged = neutral["status"]=="converged"
            bare = periodic["bare_1s"][name][str(z)]
            eps = neutral.get("neutral_1s") if converged else None
            probability = neutral.get("homo_p_out") if converged else None
            row = dict(alpha=MAGNETIC_ALPHA,Z=z,profile=profile,R=r,family=name,
                       neutral_grid=raw["grid_cells"],neutral_status="periodic_"+neutral["status"],
                       C1_bare=bare["subcritical"],bare_eps1s=bare["eps_1s_over_m"],
                       C1_neutral=eps>-1 if eps is not None else None,
                       neutral_eps1s=eps,P_HOMO=probability,C3=probability>.5 if probability is not None else None,
                       C2_exterior_bound=molecular_spectral_bound(z*MAGNETIC_ALPHA,r,profile,bare["subcritical"]))
            slices.append(row)
            target = next((v for k,v in targets.items() if k[1] == z and same_atomic_point(v,row)),None)
            if target is not None:
                target["periodic_comparison"] = dict(family=name,P_HOMO=probability,neutral_eps1s=eps,
                                                       grid=raw["grid_cells"])
                if target["neutral_status"] == "uncomputed" and converged:
                    for key in ("C1_neutral","neutral_eps1s","P_HOMO","C3","neutral_grid","neutral_status"):
                        target[key] = row[key]
    data["periodic_neutral_slices"] = slices


def neutral_spill_brackets(rows):
    """Give only crossings bounded by adjacent, resolved sampled radii."""
    from collections import defaultdict
    by_atom = defaultdict(list)
    for row in rows:
        by_atom[row["alpha"],row["Z"],row["profile"]].append(row)
    out = []
    for (alpha,z,profile), group in by_atom.items():
        ordered = sorted(group,key=lambda v:v["R"])
        for left,right in zip(ordered,ordered[1:]):
            if left["C3"] is None or right["C3"] is None or left["C3"] == right["C3"]:
                continue
            out.append(dict(alpha=alpha,Z=z,profile=profile,
                            R_bracket=[left["R"],right["R"]],
                            P_HOMO_at_ends=[left["P_HOMO"],right["P_HOMO"]]))
    return out


def summarize_map(data):
    from collections import Counter
    for row in data["atomic"]:
        g = row["Z"]*row["alpha"]
        limits = depth_bounds(g,row["R"],row["profile"])
        lower,upper = limits["threshold_form_lower_bound"],limits["threshold_form_trial_upper_bound"]
        if g <= 1:
            proof = "point_Coulomb_comparison"
        elif lower > 0:
            proof = "positive_global_threshold_form_bound"
        elif upper < 0:
            proof = "negative_compact_trial_threshold_form"
        else:
            proof = "numerical_radial_gap_test"
        if (upper < 0 and row["C1_bare"]) or ((lower > 0 or g <= 1) and not row["C1_bare"]):
            raise ArithmeticError("analytical threshold test contradicts finite-element classification")
        row.update(bare_threshold_form_bounds=[lower,upper],C1_method=proof)
    data["bare_C1_method_counts"] = dict(Counter(r["C1_method"] for r in data["atomic"]))
    counts = Counter(r["neutral_status"] for r in data["atomic"])
    data["neutral_status_counts"] = dict(counts)
    data["neutral_spill_brackets"] = neutral_spill_brackets(data["atomic"])
    data["classification"] = dict(
        C1_bare="Bare 1s gap test. For multimagtron neutral screening use C1_neutral.",
        C2="Bare one-magtron 1sigma_g at an exterior molecular minimum. Analytic all-distance exclusions are recorded separately.",
        C3="Neutral HOMO probability strictly greater than 0.5. A configuration or radial branch may remain unresolved.",
        C4="At least one sampled exterior stationary minimum with positive curvature, De>0 and harmonic D0>0. Local multi-electron minima with incompatible asymptotes remain unresolved.",
        interpretation="A well depth at contact alone cannot establish C4. The interior core stiffness is unspecified, so an exterior local minimum does not determine the global energy at overlap.",
        evaluation="Use --stage lookup to combine any stored electronic curve with a continuous nuclear mass ratio, or --stage point to solve at new coordinates.")
    mol = data.get("molecular",{})
    basis_ref = mol.get("basis_refinement",{})
    for c in mol.get("curves",[]):
        if basis_ref and same_atomic_point(c,basis_ref):
            for ch in c["scalar_channels"]:
                if ch["alpha_S_over_alpha"] == 0:
                    for w in ch["minima"]:
                        if w.get("harmonic_D0_positive_above_mass_ratio") is not None:
                            w["basis_critical_mass_interval"] = sorted([
                                w["harmonic_D0_positive_above_mass_ratio"],
                                basis_ref["harmonic_D0_positive_above_mass_ratio"]])
    examples = []
    curves = data.get("molecular",{}).get("curves",[]) + data.get("multi_molecular",{}).get("curves",[])
    for curve in curves:
        atomic = next((r for r in data["atomic"] if same_atomic_point(r,curve)),None)
        if atomic is None:
            continue
        for channel in curve["scalar_channels"]:
            for w in channel["minima"]:
                results = minimum_observables(w,curve["alpha"],100.)
                if results["C2"] and results["C4"] and atomic["C3"] and atomic["C1_neutral"]:
                    examples.append(dict(alpha=curve["alpha"],Z=curve["Z"],profile=curve["profile"],
                        R=curve["R"],eta=channel["alpha_S_over_alpha"],mS_R=channel["mS_R"],
                        mass_ratio=100., C1_neutral=True,C1_bare=atomic["C1_bare"],
                        P_HOMO=atomic["P_HOMO"],C3=True,method=curve["state"],**results))
    data["working_exterior_points_at_mass_100"] = examples


def point_criteria(out):
    atom = out.get("atom") or {}
    checks = dict(C1_bare=atom.get("C1_bare"),C1_neutral=atom.get("C1_neutral"),
                  C2=out.get("C2"),C3=atom.get("C3"),C4=out.get("C4"))
    checks["passes_all_four_for_neutral"] = (False if False in
        (checks["C1_neutral"],checks["C2"],checks["C3"],checks["C4"]) else
        True if all([checks["C1_neutral"],checks["C2"],checks["C3"],checks["C4"]]) else None)
    return dict(out,criteria=checks)


def scalar_stationary_boundary(curve, x, y):
    """Parametric eta(x,y) for an exterior stationary point on a sampled BO curve."""
    from scipy.interpolate import CubicSpline
    if x <= 2 or min(x,y) < 0 or not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("the parametric boundary requires d/R>2 and mS R>=0")
    length = curve["alpha"]*curve["R"]
    z = curve["Z"]
    if "electronic_Eh" in curve:
        atom = curve["atomic"]["one"]
        electronic = [v["neutral"] for v in curve["electronic_Eh"]]
    else:
        atom = curve["atomic"]["energy_Eh"]
        electronic = [v["energy_Eh"] for v in curve["electronic"]]
    if atom is None:
        return None
    start = max((i+1 for i,v in enumerate(electronic) if v is None),default=0)
    xx = np.array(curve["separation_a0"][start:])/length
    if len(xx) < 4 or not xx[0] < x < xx[-1]:
        return None
    e = length*(np.array(electronic[start:])-2*atom)/z**2
    # Fit x times the neutral interaction to cancel the known Coulomb tail.
    h = CubicSpline(xx,1+xx*e,extrapolate=False)
    b = h(x)/x
    slope = (h(x,1)-b)/x
    curvature = (h(x,2)-2*slope)/x
    if slope > 0:
        return dict(eta=None,reason="positive scalar attraction cannot cancel this force")
    t = x*y
    log_eta = None if slope==0 else math.log(-x*x*slope)+t-math.log1p(t)
    eta = (0. if log_eta is None else math.exp(log_eta) if log_eta < 709. else None)
    u2 = curvature+slope*(x*y*y+2*y+2/x)/(1+t)
    u = b+x*slope/(1+t)
    return dict(d_over_R=x,mS_R=y,eta=eta,log_eta=log_eta,
                scaled_well_depth=-u,scaled_curvature=u2,
                stationary_type="minimum" if u2>0 else "maximum" if u2<0 else "degenerate",
                interpretation="Spline of published electronic nodes. Confirm a candidate with --stage point.")


def lookup_point(data,alpha,z,radius,profile,eta=0.,mS_R=0.,mass_ratio=100.,stationary_x=None):
    if min(alpha,radius,mass_ratio) <= 0 or not all(math.isfinite(x) for x in (alpha,radius,mass_ratio)):
        raise ValueError("alpha, radius and mass ratio must be finite and positive")
    point = dict(alpha=alpha,Z=z,R=radius,profile=profile)
    atom = next((r for r in data["atomic"]+data.get("periodic_neutral_slices",[])
                 if same_atomic_point(r,point)),None)
    out = dict(atom=atom,scalar_nuclear=scalar_force(eta,mS_R),mass_ratio=mass_ratio,
               molecular_results=[],interpolated_scalar_candidates=[],C2=None,C4=None)
    mol = data.get("molecular",{})
    for key, dest in (("gap_contours","bare_two_center_spectrum"),("critical_separations","critical_separation")):
        records = mol.get(key,[])
        if isinstance(records,dict):
            records = records.get("rows",[])
        out[dest] = next((r for r in records if same_atomic_point(r,point)),None)
    curves = data.get("molecular",{}).get("curves",[]) + data.get("multi_molecular",{}).get("curves",[])
    for c in curves:
        if not same_atomic_point(c,point):
            continue
        if stationary_x is not None:
            value = scalar_stationary_boundary(c,stationary_x,mS_R)
            out.setdefault("parametric_scalar_boundary",[]).append(dict(method=c["state"],boundary=value))
        table = c.get("interpolated_scalar_slices",{})
        for slice_row in table.get("rows",[]):
            if math.isclose(slice_row["eta"],eta) and math.isclose(slice_row["mS_R"],mS_R):
                out["interpolated_scalar_candidates"].append(dict(columns=table["candidate_columns"],
                    values=slice_row["stationary_candidates"],note=table["meaning"]))
        for channel in c["scalar_channels"]:
            if not math.isclose(channel["alpha_S_over_alpha"],eta):
                continue
            if eta and not math.isclose(channel["mS_R"],mS_R):
                continue
            wells = [minimum_observables(w,alpha,mass_ratio) for w in channel["minima"]]
            out["molecular_results"].append(dict(method=c["state"],basis=c["basis"],wells=wells))
    wells = [w for res in out["molecular_results"] for w in res["wells"]]
    if wells:
        bound = [w for w in wells if w["C4"]]
        if bound:
            deepest = max(bound,key=lambda w:w["D0_over_m1"])
            out.update(C2=deepest["C2"], C4=True)
        else:
            out["C2"] = max(wells,key=lambda w:w["D0_over_m1"])["C2"]
    elif atom and not atom["C1_bare"]:
        out["C2"] = False
    return point_criteria(out)


def phase_point(alpha, z, radius, profile, eta=0., mS_R=0., mass_ratio=100.,
                cells=192, neutral_grid=48, molecular=True, basis="dz",
                many_electron_method="df-4c"):
    """Evaluate one finite-core point, with mass-continuous zero-point energies."""
    if (not all(math.isfinite(v) for v in (alpha,radius,eta,mS_R,mass_ratio)) or
            min(alpha,radius,mass_ratio) <= 0 or min(eta,mS_R) < 0 or
            z < 1 or z != int(z) or profile not in PROFILES):
        raise ValueError("positive alpha, integer Z, R and mass ratio, nonnegative scalar parameters required")
    z = int(z)
    atom = bare_ground(z*alpha,radius,profile,cells)
    point = (alpha,z,profile,radius)
    row = dict(alpha=alpha,Z=z,profile=profile,R=radius,mass_ratio=mass_ratio,
               C1_bare=atom["subcritical"],bare_eps1s=atom["eps_1s_over_m"],
               bare_P1s=atom["probability_outside"],
               C2_exterior_bound=molecular_spectral_bound(z*alpha,radius,profile,atom["subcritical"]),
               C1_neutral=None,neutral_eps1s=None,P_HOMO=None,C3=None)
    if z == 1:
        p = atom["probability_outside"]
        row.update(C1_neutral=atom["subcritical"], neutral_eps1s=atom["eps_1s_over_m"],
                   P_HOMO=p, C3=None if p is None else p > .5, neutral_status="one_particle")
    else:
        row.update(neutral_dhf_point(point,neutral_grid))
    out = dict(atom=row, scalar_nuclear=scalar_force(eta,mS_R), C2=None, C4=None,
               exterior_minima=[])
    if not molecular:
        out["molecular_status"] = "atomic slice"
        return point_criteria(out)
    if not row["C1_bare"]:
        out["molecular_status"] = "bare 1sigma branch already dived at dissociation"
        out["C2"] = False
        return point_criteria(out)
    if z == 1:
        cover = _mol_curve(alpha,radius,profile,z,basis,20,True,ratios=[eta],ranges=[mS_R])
    elif z in CHARGES:
        if many_electron_method.startswith("sf-") and z*alpha > .2:
            out["molecular_status"] = "spin-free weak-coupling method requires Z alpha <= 0.2"
            return point_criteria(out)
        if many_electron_method == "sf-casscf" and z not in (6,8,14):
            out["molecular_status"] = "valence CASSCF active space specified for Z=6,8,14"
            return point_criteria(out)
        cover = multi_neutral_curve(z,alpha,radius,profile,quality=basis,method=many_electron_method,
                                    scalar_points=[(eta,mS_R)])
    else:
        out["molecular_status"] = "molecular occupations specified for Z=1,2,6,8,14,20"
        return point_criteria(out)
    out["molecular_status"] = cover["status"]
    for channel in cover["scalar_channels"]:
        if channel["alpha_S_over_alpha"] != eta or (eta and channel["mS_R"] != mS_R):
            continue
        for minimum in channel["minima"]:
            out["exterior_minima"].append(minimum_observables(minimum,alpha,mass_ratio))
    if out["exterior_minima"]:
        verified = [w for w in out["exterior_minima"] if w["C4"]]
        choice = max(verified or out["exterior_minima"],key=lambda w:w["D0_over_m1"])
        out.update(C2=choice["C2"],C4=True if verified else None)
    if z == 1:
        out["exterior_vibration"] = exterior_vibration(cover, (mass_ratio,))
    out["molecular_curve"] = cover
    return point_criteria(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=96, help="coarse Schur cells each side of the core")
    parser.add_argument("--neutral-grid", type=int, default=40, help="radial DHF grid size")
    parser.add_argument("--stage", choices=("point","lookup","bare","neutral","molecular","assemble","all"), default="all")
    parser.add_argument("--shard", nargs=2, metavar=("INDEX","COUNT"), default=(0,1), type=int)
    parser.add_argument("--bare-input", type=Path, help="previously calculated atomic and scalar map")
    parser.add_argument("--neutral-input", type=Path, nargs="*", default=[])
    parser.add_argument("--molecular-input",type=Path,help="two-magtron curves and gap contours")
    parser.add_argument("--periodic-input",type=Path,help="matching periodic-table neutral occupations")
    parser.add_argument("--spill-input",type=Path,help="precomputed multi-electron spill-radius continuation")
    parser.add_argument("--multi-input",type=Path,help="neutral many-magtron curves")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stationary-x",type=float,help="in lookup mode solve for eta at this d/R and mS R")
    parser.add_argument("--alpha",type=float,default=MAGNETIC_ALPHA)
    parser.add_argument("--Z",type=int,default=1)
    parser.add_argument("--R",type=float,default=30.)
    parser.add_argument("--profile",choices=PROFILES,default="ball")
    parser.add_argument("--eta",type=float,default=0.,help="nucleus-nucleus scalar/vector coupling")
    parser.add_argument("--mS-R",type=float,default=0.)
    parser.add_argument("--mass-ratio",type=float,default=100.)
    parser.add_argument("--atom-only",action="store_true",help="omit the dimer of a single-point run")
    parser.add_argument("--basis",choices=("dz","tz"),default="dz")
    parser.add_argument("--dimer-method",choices=("4c","df-4c","sf-mp2","sf-casscf"),default="df-4c")
    args = parser.parse_args()
    if args.stage == "lookup":
        path = args.bare_input or RESULTS/"inverse_design_results.json"
        point = lookup_point(json.loads(path.read_text()),args.alpha,args.Z,args.R,args.profile,
                             args.eta,args.mS_R,args.mass_ratio,args.stationary_x)
        if args.output:
            write_json(args.output,point)
        else:
            print(json.dumps(point,indent=2,allow_nan=False))
        return
    if args.stage == "point":
        point = phase_point(args.alpha,args.Z,args.R,args.profile,args.eta,args.mS_R,args.mass_ratio,
                            2*args.cells,args.neutral_grid,not args.atom_only,args.basis,args.dimer_method)
        if args.output:
            write_json(args.output,point)
        else:
            print(json.dumps(point,indent=2,allow_nan=False))
        return
    if args.stage == "neutral":
        if args.output is None:
            parser.error("a neutral shard requires an explicit --output checkpoint")
        neutral_shard(*args.shard,args.neutral_grid,args.output)
        return
    result = json.loads(args.bare_input.read_text()) if args.bare_input else bare_map(args.cells)
    for path in args.neutral_input:
        attach_neutrals(result,json.loads(path.read_text())["rows"])
    periodic_path = args.periodic_input or (RESULTS/"periodic_table_results.json" if args.stage=="all" else None)
    if periodic_path:
        attach_periodic_slices(result,json.loads(periodic_path.read_text()))
    if args.stage == "all":
        missing = [grid_key(row) for row in result["atomic"] if row["neutral_status"]=="uncomputed"]
        attach_neutrals(result,(neutral_dhf_point(point,args.neutral_grid) for point in missing))
    if args.spill_input:
        result["neutral_shell_crossing"] = json.loads(args.spill_input.read_text())
    elif args.stage == "all":
        result["neutral_shell_crossing"] = neutral_spill_radius(
            1.,14,"shell",18.,30.,[[0,-3,6],[0,-2,4],[0,-1,2],[0,1,2]])
    if args.molecular_input:
        result["molecular"] = json.loads(args.molecular_input.read_text())
    elif args.stage in ("all","molecular"):
        result["molecular"] = molecular_phase_map(result["atomic"])
    if args.multi_input:
        curves = json.loads(args.multi_input.read_text())
        result["multi_molecular"] = dict(curves=curves) if isinstance(curves,list) else curves
    elif args.stage in ("all","molecular"):
        result["multi_molecular"] = dict(curves=multi_phase_map())
    for curve in result.get("molecular",{}).get("curves",[]):
        curve["exterior_vibration"] = exterior_vibration(curve)
    summarize_map(result)
    write_json(args.output or RESULTS/"inverse_design_results.json",result)


if __name__ == "__main__":
    main()
