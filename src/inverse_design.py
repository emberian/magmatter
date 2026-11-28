#!/usr/bin/env python3
"""Finite-core atomic and molecular phase boundaries in light-particle Compton units."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from dirac_salpeter import ALPHA_E, HBAR_C_GEV_M, prufer_mismatch
from periodic_table import (GroundStateElements, MAGNETIC_ALPHA, bare_ground,
                            bare_threshold_eigenvalue)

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
    if min(eta, y) < 0:
        raise ValueError("use nonnegative scalar strengths and masses")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=96, help="coarse cells each side of the core")
    parser.add_argument("--output", type=Path, default=RESULTS/"inverse_design_results.json")
    args = parser.parse_args()
    result = bare_map(args.cells)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
