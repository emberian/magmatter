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


def bare_benchmarks():
    rows = []
    for z, published in ((160,-0.296), (170,-0.664), (175,-0.883), (177,-0.978)):
        energies = [bare_ground(z/137.035999084, 0.031, "shell", n)["eps_1s_over_m"]
                    for n in (400, 800, 1600)]
        rows.append({"Z": z, "published": published, "eps": energies,
                     "abs_difference_finest": abs(energies[-1] - published)})
    return {"godunov_table_I": rows, "mR": 0.031, "cells_per_region": [400,800,1600]}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=["bare"], default="bare")
    parser.add_argument("--cells", type=int, default=160, help="elements per radial region")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = {"bare_1s": bare_table(args.cells), "bare_benchmarks": bare_benchmarks()}
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
