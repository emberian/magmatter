"""Two fixed finite charge distributions in Compton units (hbar=c=m=1).

At E=-1 the lower spinor can be eliminated exactly because W=-V>0.
The first zero of the lowest eigenvalue of the resulting elliptic form
locates the 1-sigma-g threshold without representing the negative continuum.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh, splu


def core_strength(s, radius, charge, profile):
    """Positive magnitude of a single finite-core vector potential."""
    s = np.asarray(s)
    exterior = charge / np.maximum(s, radius)
    if profile == "shell":
        return exterior
    if profile == "ball":
        return np.where(s < radius, charge * (3 - (s / radius)**2) / (2 * radius), exterior)
    raise ValueError("expected ball or shell")


def monopole_strength(r, d, radius, charge, profile):
    """Exact spherical average at radius r measured from the midpoint."""
    r = np.asarray(r, dtype=float)
    a = d / 2
    if a == 0:
        return 2 * core_strength(r, radius, charge, profile)

    def primitive(s):
        if profile == "ball":
            t = np.minimum(s / radius, 1)
            return radius * (0.75*t*t - 0.125*t**4) + np.maximum(s-radius, 0)
        if profile == "shell":
            return np.minimum(s, radius)**2 / (2*radius) + np.maximum(s-radius, 0)
        raise ValueError("expected ball or shell")

    s1, s2 = abs(r-a), r+a
    # When the whole integration segment is inside or outside, use the
    # simplified mean directly. This is also stable at the origin.
    mean = charge * (primitive(s2)-primitive(s1)) / (np.maximum(r, 1e-300)*a)
    inside = (charge/radius * (3-(r*r+a*a)/radius**2)
              if profile == "ball" else 2*charge/radius)
    return np.where(s1 >= radius, 2*charge/np.maximum(r, a),
                    np.where(s2 <= radius, inside, mean))


def _quadratic_elements(edges, order):
    """Gauss quadrature of continuous, piecewise quadratic nodal functions."""
    t, wt = np.polynomial.legendre.leggauss(order)
    length = np.diff(edges)
    nodes = edges[:-1, None] + (1+t)*length[:, None]/2
    weights = wt*length[:, None]/2
    shape = np.array([0.5*t*(t-1), 1-t*t, 0.5*t*(t+1)]).T
    derivative = (np.array([t-0.5, -2*t, t+0.5]).T
                  * (2/length)[:, None, None])
    ids = 2*np.arange(len(length))[:, None] + np.arange(3)
    return nodes, weights, shape, derivative, ids


def _graded_axis(length, scale, refinement):
    if length == 0:
        return np.zeros(1)
    stretch = np.log1p(length / scale)
    intervals = max(1, int(np.ceil(stretch * refinement / 0.4)))
    return scale * np.expm1(np.linspace(0, stretch, intervals+1))


def _inertia_residual(matrix, rhs):
    """Same-sign continuous residual near the first zero of the form.

    The inertia identifies the lowest crossing even if an inner trial point
    already supports excited negative modes. The inverse quadratic form
    vanishes linearly at a simple zero and accelerates scalar root finding.
    """
    lu = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A",
              diag_pivot_thresh=0, options={"SymmetricMode": True, "Equil": False})
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise ArithmeticError("LDL inertia unavailable after a row interchange")
    positive = np.all(lu.U.diagonal() > 0)
    magnitude = rhs.dot(rhs) / max(abs(rhs.dot(lu.solve(rhs))), 1e-300)
    return magnitude if positive else -magnitude


def _assemble(blocks, ids, dimension):
    rows = np.broadcast_to(ids[:, :, None], blocks.shape)
    cols = np.broadcast_to(ids[:, None, :], blocks.shape)
    return coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())),
                      shape=(dimension, dimension)).tocsr()


def _radial_residual(d, radius, charge, profile, refinement=2.0):
    a = d/2
    scale = min(radius, (radius**3 / charge)**0.25)
    outer = a + radius + max(40.0/charge, radius, 40.0)
    breaks = np.unique([0, abs(a-radius), a+radius, outer])
    # Put both changes of analytic form on element boundaries.
    pieces = [l + _graded_axis(h-l, scale, 3*refinement)[1:]
              for l, h in zip(breaks[:-1], breaks[1:])]
    edges = np.concatenate(([0.0], *pieces))
    r, weight, n, dn, ids = _quadratic_elements(edges, 6)
    w = monopole_strength(r, d, radius, charge, profile)
    measure = r*r*weight
    blocks = (dn.swapaxes(1, 2) @ (dn*(measure/w)[:, :, None])
              + n.T @ (n*(measure*(2-w))[:, :, None]))
    matrix = _assemble(blocks, ids, 2*len(r)+1)[:-1, :-1]
    rhs = np.zeros(matrix.shape[0]+1)
    np.add.at(rhs, ids, (measure*np.exp(-(r/max(radius, a, 1))**2)) @ n)
    return _inertia_residual(matrix, rhs[:-1])


def _axial_residual(d, radius, charge, profile, refinement=1.5, box_scale=1.0,
                    overlap_shape=None, field_order=24, energy=-1., barrier_offset=None):
    """Threshold Schur form on (rho,z>=0) with full two-center potential.

    Upper Pauli spinor is (u, exp(i phi)v). In this even, m_j=1/2 sector,
    v=0 on the axis and reflection plane. Both components vanish at the box.
    The angular channels mix through the physical potential at every point.
    """
    a = d/2
    scale = min(radius, (radius**3/charge)**0.25)
    tail = (radius + max(40.0/charge, radius, 40.0)) * box_scale
    re = _graded_axis(tail, scale, refinement)
    left = np.maximum(0, a - _graded_axis(a, scale, refinement)[::-1])
    left[0] = 0
    ze = np.concatenate((left, a+re[1:]))
    nd_r, nd_z = 2*len(re)-1, 2*len(ze)-1
    size = nd_r*nd_z
    nr, nz = len(re)-1, len(ze)-1
    # Separate reference quadrature from cell metrics.
    rq, wr, n, dr, ir = _quadratic_elements(re, 5)
    zq, wz, _, dz, iz = _quadratic_elements(ze, 5)
    nq = n.shape[0]
    shape = np.einsum("ki,lj->klij", n, n).reshape(nq*nq, 9)
    shape_zero = np.zeros_like(shape)
    values_u = np.concatenate((shape, shape_zero), axis=1)
    values_v = np.concatenate((shape_zero, shape), axis=1)
    cell_r, cell_z = np.indices((nr, nz)).reshape(2, -1)
    ids_u = (ir[cell_r, :, None]*nd_z + iz[cell_z, None, :]).reshape(-1, 9)
    ids = np.column_stack((ids_u, ids_u+size))
    blocks = np.empty((len(cell_r), 18, 18))
    rhs = np.zeros(2*size)
    if overlap_shape is not None:
        field = np.array([overlap_shape.field(rq.ravel()/radius, z/radius, n=field_order)[
            int(profile == "shell")] for z in zq.ravel()])
        field = field.reshape(nz, nq, nr, nq).transpose(2, 0, 3, 1) * charge/radius
        mass = np.empty_like(blocks)
    # Bound temporary storage on fine grids.
    for start in range(0, len(cell_r), 128):
        stop = min(len(cell_r), start+128)
        rr, zz = cell_r[start:stop], cell_z[start:stop]
        rho = rq[rr, :, None]
        z = zq[zz, None, :]
        s_near, s_far = np.hypot(rho, z-a), np.hypot(rho, z+a)
        if overlap_shape is None:
            w = core_strength(s_near, radius, charge, profile) + core_strength(
                s_far, radius, charge, profile)
        else:
            w = field[rr, zz]

        measure = wr[rr, :, None] * wz[zz, None, :] * rho
        drho = np.einsum("cki,lj->cklij", dr[rr], n).reshape(-1, nq*nq, 9)
        dzed = np.einsum("ki,clj->cklij", n, dz[zz]).reshape(-1, nq*nq, 9)
        angular = (shape.reshape(nq, nq, 9) / rho[..., None]).reshape(-1, nq*nq, 9)
        first = np.concatenate((dzed, drho+angular), axis=2)
        second = np.concatenate((drho, -dzed), axis=2)
        if barrier_offset is not None:
            # RMG localized reference: continue the potential as a constant
            # inside the forbidden gap, giving an isolated eigenvalue.
            w = np.maximum(w, -energy+barrier_offset)
        kinetic = (measure/(1+energy+w)).reshape(-1, nq*nq, 1)
        potential = (measure*(1-energy-w)).reshape(-1, nq*nq, 1)
        blocks[start:stop] = (
            first.swapaxes(1, 2) @ (kinetic*first)
            + second.swapaxes(1, 2) @ (kinetic*second)
            + values_u.T @ (potential*values_u)
            + values_v.T @ (potential*values_v))
        if overlap_shape is not None:
            mass_weight = measure.reshape(-1, nq*nq, 1)
            mass[start:stop] = (values_u.T @ (mass_weight*values_u)
                                + values_v.T @ (mass_weight*values_v))
        source = measure*np.exp(-(s_near/max(radius, 1))**2)
        np.add.at(rhs, ids_u[start:stop], source.reshape(-1, nq*nq) @ shape)
    grid = np.ones((nd_r, nd_z), dtype=bool)
    grid[-1, :] = False
    grid[:, -1] = False
    keep_u = grid.ravel().copy()
    grid[0, :] = False
    grid[:, 0] = False
    keep = np.concatenate((keep_u, grid.ravel()))
    matrix = _assemble(blocks, ids, 2*size)[keep][:, keep]
    if overlap_shape is None:
        return _inertia_residual(matrix, rhs[keep])
    # At fixed d/R both -W and the threshold kinetic operator scale as 1/R.
    # If lambda is the lowest Schur eigenvalue at this reference radius,
    # the critical constituent radius for this shape is R*(1-lambda/2).
    metric = _assemble(mass, ids, 2*size)[keep][:, keep]
    lower_bound = 2-field.max()-1.e-6
    eigenvalue = eigsh(matrix, k=1, M=metric, sigma=lower_bound,
                       v0=rhs[keep], return_eigenvectors=False, tol=1e-10)[0]
    return float(radius*(1-eigenvalue/2))


def spherical_critical_radius(charge, profile):
    return brentq(lambda radius: _radial_residual(0, radius, charge/2, profile),
                  0.3*charge, charge, xtol=2e-8)


def _solve_separation(residual, radius, hint=None):
    residual = lru_cache(maxsize=None)(residual)
    # Reuse nearby roots from a lower-dimensional or coarser calculation.
    if hint is not None and hint > 0:
        lo, hi = hint*0.98, hint*1.02
        if residual(lo) < 0 and residual(hi) > 0:
            return brentq(residual, lo, hi, xtol=1e-8, rtol=3e-8)
    lo = 0.
    hi = max(2*radius, (hint or 0)*1.15)
    while residual(hi) < 0:
        hi *= 2
        if hi > 1e6*radius:
            raise ArithmeticError("finite approach crossing could not be bracketed")
    return brentq(residual, lo, hi, xtol=1e-8, rtol=3e-8)


def _threshold_row(radius, charge, profile, compton_fm, isolated, united,
                   refinement=(1., 1.65, 2.5, 3.7)):
    row = {"profile": profile, "radius_lambda": radius, "single_center_Zalpha": charge}
    if radius >= united:
        row["status"] = "united_atom_subcritical"
        return row
    mono = _solve_separation(lambda d: _radial_residual(d, radius, charge, profile), radius)
    row["midpoint_monopole_d_lambda"] = mono
    row["midpoint_monopole_d_fm"] = mono*compton_fm
    row["midpoint_monopole_d_over_R"] = mono/radius
    if radius <= isolated:
        row["status"] = "separated_centers_already_supercritical"
        return row
    full = mono
    roots = []
    for factor in refinement:
        full = _solve_separation(lambda d: _axial_residual(d, radius, charge, profile,
                                                             refinement=factor),
                                 radius, hint=full)
        roots.append(float(full))
    row.update(status="finite_approach_crossing", full_d_lambda=full,
               full_d_over_R=full/radius, full_d_fm=full*compton_fm,
               full_minus_monopole_lambda=full-mono, full_refinements=roots,
               refinement_factors=list(refinement), rigid_overlap=(full < 2*radius))
    return row


def neck_critical_radius(x, charge, profile, refinement, field_order=24):
    """Return the critical constituent radius at fixed volume-conserving shape."""
    reference_radius = charge
    return _axial_residual(x*reference_radius, reference_radius, charge, profile,
                           refinement=refinement, overlap_shape=OverlapCore(x), field_order=field_order)


def overlap_thresholds(rigid_data):
    """Map the threshold surface, including reverse crossings on compression."""
    from scipy.interpolate import PchipInterpolator
    alpha = 137.035999/4
    records = []
    for z in (1, 2):
        for profile in ("ball", "shell"):
            x = np.linspace(0., 2., 25)
            samples = [neck_critical_radius(separation, z*alpha, profile, 2.5)
                       for separation in x]
            interpolant = PchipInterpolator(x, samples)
            radii = [row["radius_lambda"] for row in rigid_data["rigid_core_pairs"]
                     if row["profile"] == profile and row["Z_per_center"] == z]
            roots = []
            for radius in radii:
                for left, right, va, vb in zip(x[:-1], x[1:], samples[:-1], samples[1:]):
                    if (va-radius)*(vb-radius) >= 0:
                        continue
                    est = brentq(lambda t: interpolant(t)-radius, left, right)
                    f = lambda t: neck_critical_radius(t, z*alpha, profile, 2.5)-radius
                    coarse = brentq(f, left, right, xtol=2e-5)
                    fine = lambda t: neck_critical_radius(t, z*alpha, profile, 3.7, 32)-radius
                    root = brentq(fine, left, right, xtol=2e-5)
                    roots.append(dict(radius_lambda=radius, d_over_R=root, d_lambda=root*radius,
                                      d_fm=root*radius*rigid_data["length_unit_fm_at_1500_GeV"],
                                      coarse_d_over_R=coarse,
                                      interpolation_crosscheck_d_over_R=float(est),
                                      compression_transition="enters_continuum" if va>vb
                                      else "returns_to_gap"))
            records.append(dict(profile=profile, Z_per_center=z, d_over_R=x.tolist(),
                                critical_constituent_R_lambda=samples, crossings=roots))
    return records


def threshold_results():
    """Rigid-core thresholds and independently calculated spherical end points."""
    alpha = 137.035999/4
    lambda_e_fm = 386.15926764
    lambda_mag_fm = 0.1973269804/1500
    systems = {"ball": [26, 28, 30, 35, 40, 45, 50, 53.795],
               "shell": [18, 20, 24, 28, 32, 36]}
    # A subcritical point uranium nucleus (Z alpha < 1) has no radius at
    # which it dives. The chosen finite fused system is supercritical.
    benchmark = _threshold_row(1.2*238**(1/3)/lambda_e_fm, 92/137.035999,
                               "ball", lambda_e_fm, 0, np.inf,
                               refinement=(1.2, 2., 3.2, 4.4))
    benchmark["angular_convergence"] = uranium_angular_convergence(
        benchmark["radius_lambda"], benchmark["single_center_Zalpha"], lambda_e_fm,
        benchmark["full_d_lambda"])
    # Match rms charge radius 5.8569 fm used in Tupitsyn et al.
    # A sharp uniform sphere has R=sqrt(5/3)*r_rms.
    r_match = 5.8569*np.sqrt(5/3)/lambda_e_fm
    benchmark["matched_rms_radius_5p8569_fm"] = _threshold_row(
        r_match, 92/137.035999, "ball", lambda_e_fm, 0., np.inf,
        refinement=(2., 3.2, 4.4))
    test_d = benchmark["full_d_lambda"]
    benchmark["expanded_box_d_fm"] = lambda_e_fm * _solve_separation(
        lambda d: _axial_residual(d, benchmark["radius_lambda"], 92/137.035999,
                                  "ball", refinement=4.4, box_scale=1.5),
        benchmark["radius_lambda"], hint=test_d)
    boundaries = {}
    magnetic = []
    for profile, radii in systems.items():
        critical = {z: spherical_critical_radius(z*alpha, profile) for z in (1, 2, 4)}
        boundaries[profile] = {str(z): {"rigid_single_radius_lambda": r,
                                        "const_volume_constituent_radius_lambda": r/2**(1/3)}
                               for z, r in critical.items()}
        for z in (1, 2):
            for radius in radii:
                row = _threshold_row(radius, z*alpha, profile, lambda_mag_fm,
                                     critical[z], critical[2*z])
                row["Z_per_center"] = z
                magnetic.append(row)
    data = {"length_unit_fm_at_1500_GeV": lambda_mag_fm,
            "uniform_sphere_U238_U238": benchmark,
            "spherical_critical_radii_by_total_Z": boundaries, "rigid_core_pairs": magnetic}
    data["volume_conserving_overlap"] = overlap_thresholds(data)
    data["full_axial_quasibound_references"] = full_axial_references()
    return data


def _spinor_angular(kappa, cosine):
    """Two real components of Omega_(kappa,1/2) with the azimuth integrated."""
    from scipy.special import lpmv
    ell = kappa if kappa > 0 else -kappa-1
    y0 = np.sqrt((2*ell+1)/2)*lpmv(0, ell, cosine)
    y1 = (np.sqrt((2*ell+1)/(2*ell*(ell+1)))*lpmv(1, ell, cosine)
          if ell else np.zeros_like(cosine))
    if kappa < 0:
        return np.stack((np.sqrt((ell+1)/(2*ell+1))*y0, np.sqrt(ell/(2*ell+1))*y1))
    return np.stack((-np.sqrt(ell/(2*ell+1))*y0, np.sqrt((ell+1)/(2*ell+1))*y1))


def _partial_wave_residual(d, radius, charge, kappas, lmax, profile="ball", refinement=2.8):
    """Project the Dirac blocks before eliminating the lower component.

    This ordering reproduces a specified relativistic angular-channel
    truncation; inverse multiplication by W and angular projection do not
    commute. Upper radial unknowns are u_k=G_k/r.
    """
    from scipy.special import eval_legendre
    k = np.asarray(kappas)
    a = d/2
    scale = min(radius, (radius**3 / charge)**0.25)
    ends = np.unique([0, abs(a-radius), a+radius, a+radius+max(40./charge, radius, 40.)])
    pieces = [lo+_graded_axis(hi-lo, scale, 3*refinement)[1:]
              for lo, hi in zip(ends[:-1], ends[1:])]
    edges = np.concatenate(([0.], *pieces))
    r, w, n, dn, radial_ids = _quadratic_elements(edges, 6)
    ncell, nq = r.shape
    cosine, gauss_weights = np.polynomial.legendre.leggauss(96)
    upper = np.stack([_spinor_angular(int(j), cosine) for j in k])
    lower = np.stack([_spinor_angular(-int(j), cosine) for j in k])
    powers = np.arange(0, lmax+1, 2)
    p = eval_legendre(powers[:, None], cosine)
    s1 = np.sqrt((r[..., None]-a)**2 + 2*r[..., None]*a*(1-cosine))
    s2 = np.sqrt((r[..., None]-a)**2 + 2*r[..., None]*a*(1+cosine))
    field = core_strength(s1, radius, charge, profile) + core_strength(s2, radius, charge, profile)
    moments = (field @ (p*gauss_weights).T) * (powers+.5)
    # The analytic monopole avoids loss of precision at the finite-core transition.
    moments[..., 0] = monopole_strength(r, d, radius, charge, profile)

    def project(angular):
        elements = np.einsum("isx,jsx,lx,x->lij", angular, angular, p, gauss_weights)
        return np.einsum("eql,lij->eqij", moments, elements)

    wu, wf = project(upper), project(lower)
    kinetic = np.linalg.inv(wf)
    potential = 2*np.eye(len(k))-wu
    measure = r*r*w
    grad = dn[..., None]+(k+1)*n[None, :, :, None]/r[:, :, None, None]
    block = np.einsum("eq,eqik,eqkh,eqjh->eikjh", measure, grad, kinetic, grad,
                      optimize=True)
    block += np.einsum("eq,qi,eqkh,qj->eikjh", measure, n, potential, n, optimize=True)
    dim = (2*ncell+1)*len(k)
    ids = (len(k)*radial_ids[:, :, None]+np.arange(len(k))).reshape(ncell, -1)
    matrix = _assemble(block.reshape(ncell, 3*len(k), 3*len(k)), ids, dim)
    rhs = np.zeros(dim)
    np.add.at(rhs, len(k)*radial_ids, (measure*np.exp(-(r/max(a,radius,1))**2)) @ n)
    keep = np.ones(dim, dtype=bool)
    keep[:len(k)] = (k == -1)
    keep[-len(k):] = False
    return _inertia_residual(matrix[keep][:, keep], rhs[keep])


def uranium_angular_convergence(radius, charge, compton_fm, hint):
    results = []
    settings = [([-1], 0), ([-1, 2, -3], 2), ([-1, 2, -3, 4], 4)]
    settings.extend((list(range(-1, -order-1, -2)) + list(range(2, order+1, 2)), order)
                    for order in (8, 12))
    for k, lmax in settings:
        root = _solve_separation(lambda d: _partial_wave_residual(d, radius, charge, k, lmax),
                                 radius, hint=hint)
        results.append(dict(kappas=k, max_potential_multipole=lmax, d_fm=root*compton_fm))
    return results


def _outgoing_ray_gaps(d, radius, charge, profile, energy):
    """Geometrical Klein turning widths and WKB actions along two named rays."""
    from scipy.integrate import quad
    from scipy.optimize import minimize_scalar
    a = d/2
    def field(rho, z):
        return (core_strength(np.hypot(rho, z-a), radius, charge, profile)
                + core_strength(np.hypot(rho, z+a), radius, charge, profile))
    # Include shell kinks explicitly in locating the well on the symmetry axis.
    inner_surface = max(0., a-radius)
    extremum = minimize_scalar(lambda z: -field(0, z), bounds=(inner_surface, a),
                               method="bounded", options={"xatol": 1e-9})
    start = max((0., inner_surface, extremum.x, a), key=lambda z: field(0, z))
    rays = {}
    for name, ray in (("outward_axis", lambda s: field(0, start+s)),
                      ("perpendicular", lambda s: field(s, start))):
        limit = 2*(a+radius)+4*charge/(-1-energy)
        r1 = brentq(lambda s: ray(s)-(1-energy), 0., limit)
        r2 = brentq(lambda s: ray(s)-(-1-energy), r1, limit)
        def under_barrier(s):
            return np.sqrt(max(0., 1-(energy+ray(s))**2))
        action = quad(under_barrier, r1, r2, epsrel=2e-8, limit=160)[0]
        rays[name] = dict(inner_distance_lambda=r1, outer_distance_lambda=r2,
                          thickness_lambda=r2-r1, dimensionless_ray_action=action)
    return dict(start_z_lambda=start, rays=rays)


def axial_reference_row(radius, profile, x, charge=137.035999/4):
    """Full two-center localized state; square-integrable barrier continuation."""
    d = x*radius
    lower = 1 - 2*charge*(1.5 if profile=="ball" else 1.)/radius - 0.001
    def root(refinement, offset, estimate=None):
        @lru_cache(maxsize=None)
        def residual(e):
            return _axial_residual(d, radius, charge, profile, refinement=refinement,
                                   energy=e, barrier_offset=offset)
        lo, hi = lower, -1.
        if estimate is not None:
            l, h = max(lo, estimate-.004), min(hi, estimate+.004)
            if residual(l)*residual(h) < 0:
                lo, hi = l, h
        return brentq(residual, lo, hi, xtol=1e-11, rtol=1e-12)
    coarse = root(1.65, 0.)
    fine = root(3., 0., coarse)
    offsets = [-0.5, 0., 0.5]
    levels = [root(3., offsets[0], fine), fine, root(3., offsets[2], fine)]
    row = dict(profile=profile, radius_lambda=radius, d_over_R=x, d_lambda=d,
                reference_energy_m=fine, coarse_reference_energy_m=coarse,
                closure_offsets_m=offsets, closure_energies_m=levels,
                klein_gap=_outgoing_ray_gaps(d, radius, charge, profile, fine))
    if x == 2.:
        row["contact_mesh_4p5_reference_energy_m"] = root(4.5, 0., fine)
    return row


def full_axial_references():
    cases = [(30., "ball", x) for x in (2., 2.2, 2.6, 3., 3.25)]
    cases += [(18., "shell", x) for x in (2., 2.5, 3., 4., 8., 12., 16.)]
    return [axial_reference_row(*case) for case in cases]
# Finite-source continuum matching for the gerade M=1/2 channels.
from functools import lru_cache
import math
import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import eval_legendre, lpmv, spherical_kn


def _res_spinors(kappas, x):
    """Azimuth-integrated spinor harmonics in the Condon–Shortley convention."""
    spin = []
    for k in kappas:
        l = k if k > 0 else -k - 1
        if k < 0:
            up, dn = np.sqrt((l+1)/(2*l+1)), np.sqrt(l/(2*l+1))
        else:
            up, dn = -np.sqrt(l/(2*l+1)), np.sqrt((l+1)/(2*l+1))
        y0 = np.sqrt((2*l+1)/2)*eval_legendre(l, x)
        y1 = np.sqrt((2*l+1)/(2*l*(l+1)))*lpmv(1, l, x) if l else x*0
        spin.append([up*y0, dn*y1])
    return np.asarray(spin)


class _ResPotential:
    """Monopole plus exact quadrupole coefficient of two identical rigid cores."""
    def __init__(self, radius, distance, charge, profile, kappas=(-1,)):
        self.R, self.a, self.q = radius, distance/2, 2*charge
        self.d, self.profile = distance, profile
        self.ks = np.asarray(kappas)
        self.n = len(kappas)
        self.eye = np.eye(self.n)
        x, w = np.polynomial.legendre.leggauss(20)
        spin = _res_spinors(kappas, x)
        self.c2 = np.einsum('imx,jmx,x->ij', spin, spin, w*eval_legendre(2,x))
        self.end = self.a + radius
        self.rmin = max(1e-9, min(self.R,1)*1e-6)
        self.rm = max(.22*radius, .18*self.a) if charge > 2 else max(.8*self.end,.03)
        # Integrate in cos(theta) with a break at the finite-core surface.
        # d/rho of a spherical shell has a cusp, and the analytic angular
        # monopole alone cannot represent the d-wave attraction.
        segments = np.unique([0., abs(self.a-radius), self.a, self.end])
        grid = np.unique(np.concatenate([np.linspace(i,j,181) for i,j in zip(segments[:-1], segments[1:])]))
        if self.a == 0:
            inside = -self.q*(1/radius if profile=='shell' else (1.5-.5*(grid/radius)**2)/radius)
            self.spl = CubicSpline(grid,np.stack((np.broadcast_to(inside,grid.shape),0*grid),axis=-1))
        else:
            # Change variable to source distance s. The Coulomb singularity and
            # both profile joins are then integrated by polynomial quadrature.
            coeffs = []
            for r in grid:
                if r < 1e-7*self.end:
                    s = self.a
                    v = -self.q*(1/s if s>=radius else ((1 if profile=='shell' else 1.5-.5*(s/radius)**2)/radius))
                    coeffs.append([v,0.])
                    continue
                lo, hi = abs(r-self.a), r+self.a
                cuts = np.unique([lo,np.clip(radius,lo,hi),hi])
                v = np.zeros(2)
                for l,h in zip(cuts[:-1],cuts[1:]):
                    s = (h+l)/2 + (h-l)/2*x
                    u = (r*r+self.a*self.a-s*s)/(2*r*self.a)
                    vs = 1/s if l>=radius else (1 if profile=='shell' else 1.5-.5*(s/radius)**2)/radius
                    val = -self.q*(h-l)/2*s*vs*w/(2*r*self.a)
                    v += [sum(val), 5*sum(val*eval_legendre(2,u))]
                coeffs.append(v)
            self.spl = CubicSpline(grid,np.array(coeffs))
        self.strength = 1.

    def coeff(self,r):
        if r >= self.end:
            return -self.q/r, -self.q*self.a**2/r**3
        return self.spl(r)

    def mat(self,r):
        v0,v2=self.coeff(r)
        return v0*self.eye + self.strength*v2*self.c2

    def rhs(self,r,y,e):
        n=self.n
        Y=y.reshape(2*n,-1)
        g,f=Y[:n],Y[n:]
        v=self.mat(r)
        k=self.ks[:,None]/r
        return np.vstack((-k*g+(e+1)*f-v@f, k*f+(1-e)*g+v@g)).ravel()

    def regular(self,e):
        g, f = np.eye(self.n), np.eye(self.n)
        v = self.coeff(0.)[0]
        for j,k in enumerate(self.ks):
            if k < 0:
                f[j,j] = -(e-1-v)*self.rmin/(1-2*k)
            else:
                g[j,j] = (e+1-v)*self.rmin/(1+2*k)
        return np.vstack((g,f))


def _res_transport(p,e,initial,start,stop):
    """Ordered RK4 propagator on a mesh resolving both r and log(r).

    All local matrices are independent until their ordered product. The
    fixed mesh is shared by the neighboring energies in the phase derivative.
    """
    lo,hi=sorted((start,stop))
    mesh=getattr(p,'transport_mesh',{})
    scale=getattr(p,'mesh_step',1.)
    key=(lo,hi,start<stop,scale,p.strength)
    if key not in mesh:
        # Avoid differentiating the Coulomb endpoint mesh against E.
        absolute=.045*scale/max(abs(e),1.)
        geometric=.012*scale
        r=np.unique(np.r_[np.geomspace(lo,hi,max(2,math.ceil(math.log(hi/lo)/geometric)+1)),
                           np.linspace(lo,hi,max(2,math.ceil((hi-lo)/absolute)+1)),
                           np.clip([abs(p.a-p.R),p.a,p.end],lo,hi)])
        if start>stop:
            r=r[::-1]
        n=p.n
        def mats(rad):
            inside=rad<=p.end
            coeff=np.empty((len(rad),2))
            coeff[inside]=p.spl(rad[inside])
            coeff[~inside,0]=-p.q/rad[~inside]
            coeff[~inside,1]=-p.q*p.a**2/rad[~inside]**3
            v=coeff[:,0,None,None]*p.eye+coeff[:,1,None,None]*(p.strength*p.c2)
            y=np.zeros((len(rad),2*n,2*n))
            kk=np.diag(p.ks)[None,:,:]/rad[:,None,None]
            y[:,:n,:n]=-kk
            y[:,:n,n:]=p.eye-v
            y[:,n:,:n]=p.eye+v
            y[:,n:,n:]=kk
            return y
        av=mats(r)
        mid=mats((r[:-1]+r[1:])/2)
        if len(mesh)>5:
            mesh.clear()
        mesh[key]=(np.diff(r)[:,None,None],av,mid)
        p.transport_mesh=mesh
    h,av,mid=mesh[key]
    n=p.n
    identity=np.eye(2*n)
    je=np.zeros((2*n,2*n))
    je[:n,n:]=e*p.eye
    je[n:,:n]=-e*p.eye
    hmid=h*(mid+je)
    k1=h*(av[:-1]+je)
    k2=hmid@(identity+k1/2)
    k3=hmid@(identity+k2/2)
    k4=(h*(av[1:]+je))@(identity+k3)
    mat=identity+(k1+2*k2+2*k3+k4)/6
    # The first propagator on the path acts on the right.
    while len(mat)>1:
        product=mat[1::2]@mat[:len(mat)-1:2]
        mat=np.concatenate([product,mat[-1:]]) if len(mat)%2 else product
    return mat[0]@initial


def _res_integrate(pot, e, initial, start, stop, dense=False):
    if not dense and pot.n > 1:
        return _res_transport(pot, e, initial, start, stop)
    sol = solve_ivp(pot.rhs, (start,stop), initial.ravel(), args=(e,),
                    method='DOP853', rtol=8e-10, atol=2e-12, dense_output=dense)
    if not sol.success:
        raise ArithmeticError(sol.message)
    return sol if dense else sol.y[:,-1].reshape(initial.shape)


@lru_cache(maxsize=1024)
def _coulomb_jost(e,q,kappa,r):
    """Flux-normalized to unit large-component plane-wave amplitude at infinity.

    The outgoing e^{+ikr} solution carries *negative* electron flux at E<-1.
    Return values are rescaled by exp(-log_scale) to avoid overflow.
    """
    from flint import acb, arb, ctx
    k=math.sqrt((e+1)*(e-1))
    eta=e*q/k
    beta=k/(e+1)
    # Tricomi U can lose precision to internal cancellation for large q.
    for bits in (120,320,720,1500,3200):
        with ctx.workprec(bits):
            z=acb(0,-2*k*r)
            mu=acb(kappa*kappa-q*q).sqrt()
            a,b=mu-acb(0,eta),2*mu+1
            u=z.hypgeom_u(a,b)
            up=-a*z.hypgeom_u(a+1,b+1)
            # W and Z in P=W+Z, Q=i beta(W-Z).
            pref=(acb(0,k*r)+mu*z.log()-math.pi*eta/2).exp()
            h=pref*u
            j=pref*((mu-acb(0,eta))*u+z*up)/acb(-kappa,q/k)
            g,f=h+j,acb(0,beta)*(h-j)
            if min(g.rel_accuracy_bits(),f.rel_accuracy_bits())>45:
                sc=abs(g).log()
                scale=sc.exp()
                return complex(g/scale),complex(f/scale),float(sc)
    raise ArithmeticError(f'Coulomb wave unresolved at E={e}, r={r}')


def _res_boundary(p,e,outer_factor=1.):
    # For quadrupole rows move the truncation far outside both charge cores.
    stop=p.end if p.n==1 else outer_factor*max(8*p.end, min(1.3*p.q/(-e-1), 250*p.end),2.)
    vals=[_coulomb_jost(e,p.q,int(k),stop) for k in p.ks]
    scale=max(v[2] for v in vals)
    y=np.vstack([np.diag([v[i]*math.exp(v[2]-scale) for v in vals]) for i in (0,1)])
    out=_res_integrate(p,e,y,stop,p.rm)
    return out, scale


def _res_match(p,e,outer_factor=1.):
    reg=_res_integrate(p,e,p.regular(e),p.rmin,p.rm)
    out,logscale=_res_boundary(p,e,outer_factor)
    n=p.n
    y_in=np.linalg.solve(reg[:n].T,reg[n:].T).T
    y_out=np.linalg.solve(out[:n].T,out[n:].T).T
    diff=y_in-y_out.real
    vals,vec=np.linalg.eigh((diff+diff.T)/2)
    return vals,vec,out,logscale


def _res_mono_seed(p):
    """Ground gap state with exterior V held fixed in the tunneling barrier."""
    r0=p.rmin
    def mismatch(e):
        # Pick a matching point where V=e, with subcritical gap asymptotics.
        clip=max(p.end, p.q/abs(e))
        vclip=p.coeff(clip)[0]
        if abs(e-vclip)>=1:
            clip=brentq(lambda r:p.coeff(r)[0]-e,0,clip)
            vclip=e
        decay=np.sqrt(1-(e-vclip)**2)
        k=-1
        th_right=np.arctan2(-decay-1/clip,e+1-vclip)
        def rhs(r,th):
            t=2*th[0]
            return [k/r*np.sin(t)-(e-p.coeff(r)[0])+np.cos(t)]
        def phase(start,end,init):
            return solve_ivp(rhs,(start,end),[init],method='DOP853',rtol=3e-9,atol=2e-11).y[0,-1]
        rm=min(clip*.8,p.rm)
        left=phase(r0,rm,math.atan2(-(e-1-p.coeff(0)[0])*r0/3,1))
        return left-phase(clip,rm,th_right)
    lo=p.coeff(0.)[0]+1
    if lo>=-1 or mismatch(-1.000001)>0:
        return None
    return brentq(mismatch,lo-1e-8,-1.000001,xtol=2e-11)


def _res_find(p,seed,outer_factor=1.):
    e=seed
    for _ in range(15):
        vals,vec,_,_=_res_match(p,e,outer_factor)
        j=np.argmin(abs(vals))
        residual=vals[j]
        h=min(5e-6,max(1e-8,(-1-e)/10))
        v1=_res_match(p,e+h,outer_factor)[0]
        v2=_res_match(p,e-h,outer_factor)[0]
        slope=(v1[j]-v2[j])/(2*h)
        step=residual/slope
        if abs(step)<2e-10:
            e-=step
            break
        e-=np.clip(step,-.04,.04)
        if e>=-1:
            raise ValueError('left lower continuum during pole search')
    else:
        raise ArithmeticError(f'resonance matching failed at {e}')
    vals,vec,out,scale=_res_match(p,e,outer_factor)
    j=np.argmin(abs(vals))
    # Negative energy standing-wave amplitude sqrt(1/(pi |beta|)).
    beta=np.sqrt((e-1)/(e+1))
    ampl=np.linalg.solve(out[:p.n],vec[:,j])
    logwidth=math.log(2*beta*np.linalg.norm(ampl)**2/abs(slope))-2*scale
    return e,logwidth,vec[:,j]


def _ws_localized(p,seed):
    """Regular confined 1s with V frozen in the gap, smoothly windowed outside."""
    clip=max(p.end,p.q/abs(seed))
    if abs(seed-p.coeff(clip)[0])>=1:
        clip=brentq(lambda r:p.coeff(r)[0]-seed,0.,clip)
    vc=p.coeff(clip)[0]
    decay=np.sqrt(1-(seed-vc)**2)
    rm=min(.8*clip,p.rm)
    left=_res_integrate(p,seed,p.regular(seed),p.rmin,rm,True)
    b=np.array([[1.],[(-decay-1/clip)/(seed+1-vc)]])
    right=_res_integrate(p,seed,b,clip,rm,True)
    fac=left.sol(rm)[0]/right.sol(rm)[0]
    end=clip+11/decay

    def original(r):
        if r<=rm:
            return left.sol(r)
        if r<=clip:
            return fac*right.sol(r)
        u=decay*(r-clip)
        window=1. if u<8 else .5*(1+np.cos(np.pi*min(1.,(u-8)/3)))
        return fac*window*np.exp(-u)*np.array([1.,(-decay-1/r)/(seed+1-vc)])
    pts=np.unique(np.concatenate([np.linspace(lo,hi,401) for lo,hi in ((p.rmin,rm),(rm,clip),(clip,end))]))
    vals=np.array([original(r) for r in pts])
    norm=np.sqrt(simpson(np.sum(vals*vals,axis=1),x=pts))
    vals/=norm
    ephi=seed+simpson(np.sum(vals*vals,axis=1)*np.array([0. if r<=clip else p.coeff(r)[0]-vc for r in pts]),x=pts)
    return CubicSpline(pts,vals),end,ephi


def _ws_amplitudes(p,e,phi,end):
    """Wang–Shakin's gamma=0,1 integrations with explicit orthogonality."""
    def rhs(r,y):
        g,f,x,z,h,b=y
        ph=phi(r)
        v=p.coeff(r)[0]
        ap,am=e+1-v,1-e+v
        return [g/r+ap*f,-f/r+am*g,x/r+ap*z+ph[1],-z/r+am*x-ph[0],
                g*ph[0]+f*ph[1],x*ph[0]+z*ph[1]]
    initial=[1.,p.regular(e)[1,0],0.,0.,0.,0.]
    ret=solve_ivp(rhs,(p.rmin,end),initial,method='DOP853',rtol=6e-11,atol=6e-13)
    if not ret.success:
        raise ArithmeticError(ret.message)
    g,f,x,z,h,b=ret.y[:,-1]
    j,k,sc=_coulomb_jost(e,p.q,-1,max(end,p.end))
    if end<p.end:
        j,k=_res_integrate(p,e,np.array([[j],[k]]),p.end,end)[:,0]
    wr=g*k-f*j
    wp=x*k-z*j
    orth_wr=wp-wr*b/h
    # g_phi=<phi|(H-E-i0)^-1|phi>; compute its reciprocal as a quotient
    # to remain finite at the spectral peak. Wronskians share a Jost scale.
    inv=-wr/(h*orth_wr)
    beta=np.sqrt((e-1)/(e+1))
    logwidth=math.log(2*beta)-2*(sc+np.log(abs(orth_wr)))
    return inv.real,logwidth


def _ws_resonance(p,seed):
    phi,end,ephi=_ws_localized(p,seed)
    e=seed
    for _ in range(16):
        h=min(1e-5,(-1-e)*.1)
        inv,logwidth=_ws_amplitudes(p,e,phi,end)
        slope=(_ws_amplitudes(p,e+h,phi,end)[0]-_ws_amplitudes(p,e-h,phi,end)[0])/(2*h)
        step=inv/slope
        if abs(step)<2e-9:
            break
        e-=np.clip(step,-.03,.03)
    else:
        raise ArithmeticError(f'WS resonance failed to converge at {e}')
    return dict(E_over_m=float(e),expectation_H_over_m=float(ephi),
                dispersive_shift_over_m=float(e-ephi+inv),log10_Gamma_over_m=logwidth/math.log(10),
                spectral_weight=float(1/abs(slope)),log10_dressed_Gamma_over_m=(logwidth-math.log(abs(slope)))/math.log(10))


def _res_monopole_row(radius,d,charge,profile,project=False,mass_keV=None):
    p=_ResPotential(radius,d,charge,profile)
    seed=_res_mono_seed(p)
    row=dict(profile=profile,radius_over_lambda=radius,d_over_lambda=d,d_over_R=d/radius,
             source_charge_Zalpha=charge)
    if seed is None:
        row['status']='no confined lower-continuum seed'
        return row
    e,w,_=_res_find(p,seed)
    rm=p.rm
    p.rm=rm*1.22
    e1,w1,_=_res_find(p,e)
    p.rm=rm
    row.update(E_over_m=e,log10_Gamma_over_m=w/math.log(10),match_radius_over_lambda=rm,
               match_radius_check=dict(E_difference_over_m=e1-e,log10_width_difference=(w1-w)/math.log(10)))
    if max(abs(w-w1),abs(e-e1))>3e-3:
        raise ArithmeticError(f'Monopole matching radius dependence at {radius, d}: {w-w1}')
    if mass_keV:
        row.update(width_keV=mass_keV*math.exp(w),d_fm=d*386.15926764)
    def turning(level):
        upper=max(p.end,1.01*p.q/abs(level))
        return brentq(lambda r:p.coeff(r)[0]-level,0,upper)
    inner,outer=turning(e-1),turning(e+1)
    row.update(klein_r_inner=inner,klein_r_outer=outer,klein_gap_thickness=outer-inner)
    if project:
        row['wang_shakin']=_ws_resonance(p,seed)
    if mass_keV and math.exp(w)>1e-8:
        # Subtract the smooth background phase defined by G_J(r_match).
        # The sign is chosen for increasing electron energy.
        phases=[]
        for offset in [-1.,-.5,0.,.5,1.]:
            x=e+offset*math.exp(w)
            vals,_,out,sc=_res_match(p,x)
            b=np.sqrt((x-1)/(x+1))*math.exp(-2*sc)/abs(out[0,0])**2
            phases.append(float(np.arctan2(b,vals[0])))
        row['phase_offsets_in_widths']=[-1.,-.5,0.,.5,1.]
        row['background_removed_phase_radians']=phases
    return row


def _res_mono_specs():
    q=137.035999/4
    fm=386.15926764
    out=[]
    for d in (16.,20.,24.):
        out.append((7.437/fm,d/fm,92/137.035999,'ball',True,510.99895))
    for rad,profile,ratios in [
        (30.,'ball',[1.9,2.,2.005,2.015,2.03,2.06,2.12,2.18]),
        (18.,'shell',[1.9,2.,2.005,2.015,2.03,2.06,2.12,2.18,2.20,2.22,2.24,2.30,2.50,3.0])]:
        for ratio in ratios:
            out.append((rad,ratio*rad,q,profile,ratio in (2.,2.12,2.50),None))
    return out


def _res_wkb(row):
    from scipy.integrate import quad
    if 'E_over_m' not in row:
        return
    p=_ResPotential(row['radius_over_lambda'],row['d_over_lambda'],row['source_charge_Zalpha'],row['profile'])
    e=row['E_over_m']
    lo,hi=row['klein_r_inner'],row['klein_r_outer']
    def integrand(r):
        return math.sqrt(max(0.,1-(e-p.coeff(r)[0])**2))
    pts=[v for v in [abs(p.a-p.R),p.a,p.end] if lo<v<hi]
    action=quad(integrand,lo,hi,points=pts,epsabs=2e-7,limit=150)[0]
    row['radial_WKB_barrier_action']=action
    row['log10_WKB_transmission']=-2*action/math.log(10)


def _res_confined_seed(p,monopole):
    """Nodeless large-component min–max root on the inner side of the gap.

    Linear radial elements, two Gauss points per element, Dirichlet endpoints.
    This seed selects the lowest electron branch in a multichannel calculation.
    """
    from scipy.linalg import eig_banded
    # All eigenvalues of E+1−V must be positive inside the auxiliary domain.
    def upper(r):
        return np.linalg.eigvalsh(p.mat(r))[-1]
    clip=brentq(lambda r:upper(r)-monopole-.25,0.,max(p.end,3*p.q/abs(monopole)))
    n=p.n
    nel=180
    mesh=np.linspace(0.,clip,nel+1)
    h=clip/nel
    dim=(nel-1)*n
    k=np.diag(p.ks)
    local=[]
    for x in ((1-1/np.sqrt(3))/2,(1+1/np.sqrt(3))/2):
        rs=mesh[:-1]+x*h
        v=np.array([p.mat(r) for r in rs])
        shape=[1-x,x]
        op=[-p.eye/h + (1-x)*k/rs[:,None,None],p.eye/h + x*k/rs[:,None,None]]
        local.append((v,shape,op))
    def lam(e):
        diag=np.zeros((nel+1,n,n))
        lower=np.zeros((nel,n,n))
        for v,shape,op in local:
            gap=np.linalg.inv((e+1)*p.eye-v)
            mass=(1-e)*p.eye+v
            for a in range(2):
                diag[a:a+nel] += op[a]@gap@op[a]+shape[a]**2*mass
            lower+=op[1]@gap@op[0]+shape[0]*shape[1]*mass
        band=np.zeros((2*n,dim))
        starts=n*np.arange(nel-1)
        for i in range(n):
            for j in range(n):
                if i>=j:
                    band[i-j,starts+j]=diag[1:-1,i,j]
                band[n+i-j,starts[:-1]+j]=lower[1:-1,i,j]
        return eig_banded(band,lower=True,eigvals_only=True,select='i',select_range=(0,0),check_finite=False)[0]
    lo=upper(clip)-.995
    hi=monopole+.05
    if lam(lo)*lam(hi)>0:
        raise ArithmeticError('Unable to bracket lowest confined angular mode')
    return brentq(lam,lo,hi,xtol=5e-10)



def _res_quad_row(row,kappas,energy_guess=None):
    p=_ResPotential(row['radius_over_lambda'],row['d_over_lambda'],row['source_charge_Zalpha'],row['profile'],kappas)
    e=row['E_over_m']
    # Pick the ground positive-branch solution even across narrow avoided
    # crossings. A pole-finder initialized from the previous coupling can
    # otherwise lock to an excited mode in a strong deformed field.
    if energy_guess is None:
        energy_guess=_res_confined_seed(p,e) if p.R>1 else e
    e,w,_=_res_find(p,energy_guess)
    # Move both the Coulomb boundary and matching surface; refine RK4.
    p.mesh_step=.72
    p.rm*=1.12
    e1,w1,_=_res_find(p,e,1.25)
    return dict(profile=p.profile,radius_over_lambda=p.R,d_over_lambda=p.d,
                kappas=list(kappas),highest_potential_multipole=2,E_over_m=e1,
                log10_Gamma_over_m=w1/math.log(10),
                shift_from_monopole_over_m=e1-row['E_over_m'],
                log10_width_ratio_to_monopole=w1/math.log(10)-row['log10_Gamma_over_m'],
                confined_seed_over_m=energy_guess if p.R>1 else None,
                refinement=dict(E_difference_over_m=e1-e,log10_width_difference=(w1-w)/math.log(10)))


def _res_package(mono,quad):
    for row in mono:
        _res_wkb(row)
    for row in [*mono,*quad]:
        if 'log10_Gamma_over_m' in row:
            exponent=math.floor(row['log10_Gamma_over_m'])
            mantissa=10**(row['log10_Gamma_over_m']-exponent)
            row['Gamma_over_m_decimal']=f'{mantissa:.8g}e{exponent:+d}'
        if 'wang_shakin' in row:
            projected=row['wang_shakin']
            # The independent reintegrations determine the energy precision.
            # A tiny difference of shots at two energies is not a resolved shift.
            resolution=max(5e-9, abs(row['match_radius_check']['E_difference_over_m']),
                           abs(projected['E_over_m']-row['E_over_m']))
            projected['shift_resolved']=abs(projected['dispersive_shift_over_m'])>resolution
            projected['energy_resolution_over_m']=resolution
    return dict(monopole=mono,quadrupole=quad,
                benchmark_source='Marsman & Horbatsch, Phys. Rev. A 84, 032517 (2011), Table IV, https://doi.org/10.1103/PhysRevA.84.032517',
                reference_U_U=[dict(d_fm=d,E_over_m=em,width_keV=wm,sd_E_over_m=ed,sd_width_keV=wd)
                               for d,em,wm,ed,wd in [(16.,-1.58929,1.9849,-1.61287,2.2319),
                                                      (20.,-1.39629,.5050,-1.42778,.6752),
                                                      (24.,-1.24204,.05332,-1.27853,.1085)]])


def resonance_results():
    """Static lower-continuum poles. Energy includes rest mass; log widths use base 10."""
    mono=[_res_monopole_row(*spec) for spec in _res_mono_specs()]
    quad=[]
    for row in mono:
        benchmark=row.get('d_fm') in (16.,20.,24.)
        contact=abs(row['d_over_R']-2.)<1e-10
        if benchmark or contact or (row['radius_over_lambda'] > 1 and abs(row['d_over_R']-2.12)<1e-10):
            for ks in [(-1,2),(-1,2,-3)]:
                quad.append(_res_quad_row(row,ks))
    return _res_package(mono,quad)

# Symmetric two-center core shapes and shell correction
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import ellipe, ellipkm1, erf, eval_hermite
from scipy.sparse.linalg import eigsh


@lru_cache(maxsize=32)
def _neck_gauss(n):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    return (1 + nodes) / 2, weights / 2


class OverlapCore:
    """Volume-conserving symmetric quartic two-center shape in units of R_N.

    Charge is two Dirac units, distributed uniformly through the volume (ball)
    or over the surface (shell). The surface of the undeformed member at each
    endpoint is handled analytically by field().
    """
    def __init__(self, separation, neck_fraction=1.0):
        if not 0 <= separation <= 2 or not 0 < neck_fraction <= 1:
            raise ValueError("use 0 <= d/R <= 2 and 0 < neck_fraction <= 1")
        self.a = separation / 2
        self.w = neck_fraction * self.a * (1 - self.a)
        # Integrate pi*(b^2-q(z)) on the two halves. q=(z-a)^2
        # outside the quartic patch. Integral of psi(t)-t on [0,1] is 1/10.
        a, w = self.a, self.w
        def half_volume(b):
            return 2*b**3/3 + a*b*b - a**3/3 + a*w*w/5
        self.b = brentq(lambda b: half_volume(b)-4/3, 0.8, 1.4, xtol=2e-15)
        self.separation = separation
        self.volume = 2*np.pi*half_volume(self.b)
        self.zmax = a + self.b
        zs, weights = self._nodes_without_target(56)
        b2, b2p = self.profile(zs)
        self.area = float(np.pi*np.dot(weights, np.sqrt(4*b2+b2p*b2p)))

    def profile(self, z):
        """Squared cross-sectional radius and its signed z derivative."""
        z = np.asarray(z)
        t = np.abs(z)
        q = (t-self.a)**2
        qp = 2*(t-self.a)
        if self.w > 0:
            u = np.minimum(t/self.w, 1.)
            psi = (3 + 6*u*u - u**4)/8
            inside = t < self.w
            q = np.where(inside, t*t+self.a**2-2*self.a*self.w*psi, q)
            qp = np.where(inside, 2*t-self.a*(3*u-u**3), qp)
        return np.maximum(0., self.b**2-q), -np.sign(z)*qp

    def _nodes_without_target(self, n):
        cuts = np.unique([-self.zmax, -self.w, 0, self.w, self.zmax])
        g, wg = _neck_gauss(n)
        return (np.concatenate([l+(r-l)*g for l,r in zip(cuts[:-1],cuts[1:])]),
                np.concatenate([(r-l)*wg for l,r in zip(cuts[:-1],cuts[1:])]))

    def field(self, rho, z, n=16):
        """Positive potentials integral dq/|r-r'| for ball and shell."""
        rho = np.atleast_1d(np.asarray(rho))
        if self.a == 0 or self.a == 1:
            ball = np.zeros_like(rho, dtype=float)
            shell = ball.copy()
            for center in [-self.a,self.a]:
                r = np.hypot(rho,z-center)
                ball += np.where(r<=self.b,
                                 (3-(r/self.b)**2)/(2*self.b),
                                 1/np.maximum(r,1e-250))
                shell += 1/np.maximum(r,self.b)
            return ball,shell

        cuts = np.unique(np.clip([-self.zmax,-self.w,0,self.w,self.zmax,z],
                                 -self.zmax,self.zmax))
        g, wg = _neck_gauss(n)
        # Cluster at the closest point to integrate the ring log singularity.
        nodes, weights = [], []
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            nodes.append(lo+(hi-lo)*g*g if z<=lo else hi-(hi-lo)*g*g)
            weights.append(2*(hi-lo)*wg*g)
        zp = np.concatenate(nodes)
        weights = np.concatenate(weights)
        b2, derivative = self.profile(zp)
        b = np.sqrt(b2)
        rp = rho[:,None]
        dz = zp-z
        big2 = (b+rp)**2+dz**2
        complementary = ((b-rp)**2+dz**2)/big2
        d = np.sqrt(big2)
        i0 = 4*ellipkm1(np.maximum(complementary,1e-300))/d
        # Divergence theorem turns the volume integral into a surface integral.
        ball_integrand = (b2-rp**2-dz**2-derivative*dz)*i0/4 + d*ellipe(1-complementary)
        shell_integrand = 0.5*np.sqrt(4*b2+derivative**2)*i0
        return (ball_integrand @ weights)*(2/self.volume), (shell_integrand @ weights)*(2/self.area)

    def self_energies(self):
        """Maxwell energy in units alpha_g/R_N for either charge profile."""
        if self.a == 0:
            return 12/(5*self.b), 2/self.b
        if self.a == 1:
            return 6/5+0.5, 1+0.5
        zs, wz = self._nodes_without_target(20)
        t, wt = _neck_gauss(20)
        total = np.zeros(2)
        for z,w in zip(zs,wz):
            b2, dp = self.profile(z)
            radii = np.sqrt(b2*np.append(t,1.))
            ball,shell = self.field(radii,z,24)
            total += w*np.array([np.pi*b2*(wt @ ball[:-1])/self.volume,
                                 np.pi*np.sqrt(4*b2+dp**2)*shell[-1]/self.area])
        return tuple(total)


def _neck_grid_field(shape, step, nr, nz):
    """Common potential on the four staggered spinor grids."""
    rs = np.arange(1,2*nr+1)*step/2
    zs = np.arange(1,2*nz+1)*step/2
    data = np.array([shape.field(rs,z) for z in zs])
    return data.transpose(1,2,0)


def _neck_gradient(n,h):
    # Centers -> right faces. Odd reflection sets the outer Dirichlet value.
    main = -np.ones(n)
    main[-1] = -2.
    return sparse.diags([main,np.ones(n-1)],[0,1],format="csr")/h


def _neck_sector(field, step, radius, m, parity, count, screening=None, return_state=False):
    """Real symmetric Dirac matrix in the +|J_z|=m+1/2 sector.

    Upper spin-up lives on radial cell centers, spin-down on faces.
    sigma.p maps each to the other grids. The exact discrete adjoint supplies
    the reverse block. Opposite z parity swaps face and center grids.
    """
    nr,nz = np.array(field.shape)//2
    h = step*radius
    cell = (np.arange(nr)+.5)*h
    face = (np.arange(nr)+1.)*h
    rr = _neck_gradient(nr,h).tolil()
    # Centered evaluation of m*u/r at the face, zero at the outer wall.
    i = np.arange(nr-1)
    rr[i,i] = -1/h - m/(2*face[:-1])
    rr[i,i+1] = 1/h - m/(2*face[:-1])
    rr = sparse.diags(np.sqrt(face)) @ rr.tocsr() @ sparse.diags(1/np.sqrt(cell))
    zr = _neck_gradient(nz,h)
    even = (m+parity)%2 == 0
    iz = 0 if even else 1
    if not even:
        zr = -zr.T
    rd = sparse.kron(rr,sparse.eye(nz),format="csr")
    zd = sparse.kron(sparse.eye(nr),zr,format="csr")
    # Lower spinor factors multiply -i. Radial reverse derivative is -rr.T.
    deriv = sparse.bmat([[zd,-rd.T],[rd,zd.T]],format="csc")
    v = -34.258999771/radius*field
    if screening is not None:
        v = v+screening
    upper = np.concatenate([v[::2,iz::2].ravel(),v[1::2,1-iz::2].ravel()])
    lower = np.concatenate([v[::2,1-iz::2].ravel(),v[1::2,iz::2].ravel()])
    bound = 1+v.min()
    if bound <= -1:
        raise ValueError("lowest gap branch cannot be isolated with the core-depth bound")
    operator = sparse.bmat([[sparse.diags(1.+upper),deriv.T],
                            [deriv,sparse.diags(-1.+lower)]],format="csc")
    # The gap variational bound selects the first electron levels. Count
    # enough states on both sides and reject near-wall continuum levels.
    eigenpairs = eigsh(operator,k=count,sigma=bound-1.e-6,return_eigenvectors=return_state,
                       tol=2.e-10,v0=np.sin(np.arange(operator.shape[0])+.7))
    if return_state:
        vals, vectors = eigenpairs
        if count != 1 or not bound-1e-8 <= vals[0] < 1:
            raise ArithmeticError("expected one bound Kramers orbital")
        return float(vals[0]), vectors[:,0].reshape(4,nr,nz)
    vals = eigenpairs
    return np.sort(vals[(vals>=bound-1e-8)&(vals<1)])


def _neck_strutinsky(levels,nf,width,order=6):
    """Particle-number conserving Gaussian curvature-corrected smoothing."""
    from math import factorial
    def integral(mu,energy=False):
        x = np.clip((mu-levels)/width,-28,28)
        gauss = np.exp(-x*x)/np.sqrt(np.pi)
        occupation = (1+erf(x))/2
        first_moment = -gauss/2
        for k in range(1,order//2+1):
            coeff = (-1.)**k/(4**k*factorial(k))
            occupation -= coeff*gauss*eval_hermite(2*k-1,x)
            # x H_n = H_(n+1)/2 + n H_(n-1)
            first_moment -= coeff*gauss*(eval_hermite(2*k,x)/2
                                          +2*k*eval_hermite(2*k-2,x))
        return float(np.sum(occupation*levels+width*first_moment) if energy
                     else np.sum(occupation)-nf)
    fermi = brentq(integral,levels[0]-width,levels[nf-1]+2*width)
    shell = levels[:nf].sum() - integral(fermi,True)
    return float(shell), fermi

def _neck_case(profile, radius, d_over_r, step, neck_fraction=1., count=26, max_m=10):
    """Discrete gap spectrum, smoothing sensitivity and Maxwell deformation energy."""
    shape = OverlapCore(d_over_r,neck_fraction)
    nr,nz = round(2.2/step),round(2.8/step)
    field = _neck_grid_field(shape,step,nr,nz)[int(profile=="shell")]
    bare_width = (np.sqrt(34.258999771/radius**3) if profile=="ball"
                  else 5./(2**(2/3)*radius**2))
    band_scales = (1.,1.2,1.4)
    states, cutoffs = [], []
    for m in range(max_m+1):
        sector_bottom = []
        for parity in range(2):
            levels = _neck_sector(field,step,radius,m,parity,count)
            if not len(levels):
                raise ArithmeticError("empty gap spectrum")
            states.extend(np.repeat(levels,2))
            sector_bottom.append(levels[0])
            cutoffs.append(levels[-1])
        occupied = np.sort(states)
        if min(sector_bottom)>occupied[19]+5.5*max(band_scales)*bare_width:
            break
    levels = np.sort(states)
    cutoff = min(min(cutoffs),min(sector_bottom))
    electrostatic = shape.self_energies()[int(profile=="shell")]*34.258999771/radius
    rows = []
    for nf in (2,4,8,12,16,20):
        shifts = []
        for scale in band_scales:
            val,mu = _neck_strutinsky(levels,nf,scale*bare_width)
            shifts.append(1500*val)
        val,mu = _neck_strutinsky(levels,nf,1.2*bare_width)
        p4,_ = _neck_strutinsky(levels,nf,1.2*bare_width,4)
        energy = np.sum(levels[:nf])
        rows.append(dict(N_f=nf,fermi_over_m1=mu,
                         shell_GeV_width_1_0_1_2_1_4=shifts,
                         shell_GeV_order_4=float(1500*p4),
                         gap_after_filling_GeV=float(1500*(levels[nf]-levels[nf-1])),
                         upper_spectrum_margin_in_max_width=(cutoff-mu)/(1.4*bare_width),
                         occupied_energy_over_m1=float(energy),
                         core_plus_levels_GeV=1500*(electrostatic+energy)))
    return dict(d_over_R=d_over_r,neck_fraction=neck_fraction,step_over_R=step,
                nr=nr,nz=nz,max_twice_Jz=2*m+1,states_per_symmetry=count,
                core_volume_over_R3=shape.volume,core_surface_over_R2=shape.area,
                lobe_radius_over_R=shape.b,neck_radius_over_R=float(np.sqrt(shape.profile(0)[0])),
                core_Maxwell_energy_GeV=1500*electrostatic,
                width_unit_over_m1=bare_width,levels_over_m1=levels[:28].tolist(), fillings=rows)


def _neck_minima(x, y):
    """Strict interior grid wells with two adjacent sampled maxima/endpoints."""
    extrema = []
    for i in range(1,len(x)-1):
        if y[i]<min(y[i-1],y[i+1]):
            lo = i-1
            while lo>0 and y[lo-1]>y[lo]:
                lo-=1
            hi = i+1
            while hi+1<len(y) and y[hi+1]>y[hi]:
                hi+=1
            extrema.append(dict(d_over_R=x[i],left_barrier_GeV=y[lo]-y[i],
                                right_barrier_GeV=y[hi]-y[i]))
    return extrema


def neck_analysis(case_rows, isolated_tension_R2_GeV):
    """Parameterize unresolved core surface tension through energy per R_N^2."""
    case_rows = sorted(case_rows,key=lambda x:x["d_over_R"])
    x = [row["d_over_R"] for row in case_rows]
    area = np.array([row["core_surface_over_R2"] for row in case_rows])
    summaries = []
    for k,filling in enumerate(case_rows[0]["fillings"]):
        nf = filling["N_f"]
        total = np.array([row["fillings"][k]["core_plus_levels_GeV"] for row in case_rows])
        shell = np.array([row["fillings"][k]["shell_GeV_width_1_0_1_2_1_4"][1]
                         for row in case_rows])
        # Energy at surface tension tau equals total + (tau R_N^2)*area.
        # Each local minimum requires two independent adjacent-slope inequalities.
        intervals = []
        for i in range(1,len(x)-1):
            low = -(total[i+1]-total[i])/(area[i+1]-area[i])
            high = -(total[i]-total[i-1])/(area[i]-area[i-1])
            if high>max(0.,low):
                intervals.append(dict(d_over_R=x[i],
                                      tau_R2_lower_GeV=max(0.,low),tau_R2_upper_GeV=high))
        smooth = total-shell
        tension_energy = isolated_tension_R2_GeV*area
        summaries.append(dict(N_f=nf,shell_only_minima=_neck_minima(x,shell),
                              smooth_zero_tension_minima=_neck_minima(x,smooth),
                              smooth_pressure_balanced_minima=_neck_minima(x,smooth+tension_energy),
                              pressure_balanced_minima=_neck_minima(x,total+tension_energy),
                              zero_surface_tension_minima=_neck_minima(x,total),
                              positive_surface_tension_minimum_intervals=intervals))
    return summaries

def neck_field_checks():
    """Check geometry, central far-field charge, and independent volume quadrature."""
    rows = []
    for d in (0.,.5,1.,1.5,2.):
        core = OverlapCore(d)
        # z=u^2 resolves the integrable contact singularity of a shell.
        u,wu = _neck_gauss(72)
        knots = np.unique([0., core.w, core.zmax])
        z = np.concatenate([lo+(hi-lo)*u**2 for lo,hi in zip(knots[:-1],knots[1:])])
        wz = np.concatenate([4*(hi-lo)*u*wu for lo,hi in zip(knots[:-1],knots[1:])])
        b2,b2prime = core.profile(z)
        numer_volume = np.pi*(wz @ b2)
        # Direct axial integral: integrating rho d(rho)/sqrt(rho^2+s^2)
        # gives hypot(b,s)-|s| for each uniform disk.
        ball_direct = (4*np.pi/core.volume)*np.dot(wz,np.hypot(np.sqrt(b2),z)-abs(z))
        shell_direct = (2*np.pi/core.area)*np.dot(wz,np.sqrt(4*b2+b2prime**2)
                                                  /np.sqrt(b2+z*z))
        ball,shell = core.field(np.array([0.,1000.]),0.)
        rows.append(dict(d_over_R=d,volume_error=numer_volume-8*np.pi/3,
                         center_ball_abs_error=abs(ball[0]-ball_direct),
                         center_shell_abs_error=abs(shell[0]-shell_direct),
                         far_equatorial_ball_r_times_field=1000*ball[1],
                         far_equatorial_shell_r_times_field=1000*shell[1]))
    return rows

def neck_results(case_solver=_neck_case, radial_reference=None, neutral_solver=None):
    """Compute the volume-conserving deformation curves in units m1=1500 GeV."""
    if neutral_solver is None:
        neutral_solver = neck_hartree
    if radial_reference is None:
        if __package__:
            from .dirac_salpeter import solve_dirac_eigenstate
        else:
            from dirac_salpeter import solve_dirac_eigenstate
        def radial_reference(profile,radius):
            energies = {}
            for kappa in (-1,-2,1):
                state = solve_dirac_eigenstate(0,kappa,radius*2**(1/3),
                                               2*34.258999771,profile=profile)
                energies[str(kappa)] = state.eps_over_m1
            return energies

    result = dict(charge_per_fragment=1, m1_GeV=1500.,
                  occupations_model="Independent magtrons in the external core field. "
                                    "Mutual Coulomb repulsion is included separately for N_f=2.",
                  shell_smoothing="Order 6, three widths relative to the spherical level scale; order 4 comparison at 1.2.",
                  shape="symmetric quartic neck; width/R=a*(1-a); a=d/(2R)",
                  geometry_checks=neck_field_checks(), systems={})
    for profile,radius in (("ball",60),("shell",36)):
        rows = [case_solver(profile,radius,d,.065,1.,26) for d in np.linspace(0,2,9)]
        fine = [case_solver(profile,radius,d,.045,1.,28) for d in (0.,1.)]
        neutral = [neutral_solver(profile,radius,d,.065) for d in np.linspace(0,2,9)]
        # For an isolated drop with only Maxwell + surface energies, dE/dR=0
        # gives tau R^2=E_Maxwell/(8*pi). The actual tension is an input.
        isolated = (.6 if profile=="ball" else .5)*34.258999771*1500/radius
        sigma = isolated/(8*np.pi)
        result["systems"][f"{profile}_R{radius}"] = dict(
            isolated_pressure_balanced_tau_R2_GeV=sigma,
            spherical_radial_reference_over_m1=radial_reference(profile,radius),
            shape_curve=rows, mesh_refinements=fine,
            neutral_restricted_Dirac_Hartree=neutral,
            deformation_minima=neck_analysis(rows,sigma))
    return result

class _NeckPoisson:
    """Cylindrical finite-volume Poisson operator with vacuum multipole boundary."""
    def __init__(self,nr,nz,h):
        from scipy.sparse.linalg import factorized
        from scipy.special import eval_legendre
        r = (np.arange(nr)+.5)*h
        z = (np.arange(nz)+.5)*h
        # Cell-centered Neumann condition at the symmetry axis and midplane.
        ap = (r+h/2)/r
        am = (r-h/2)/r
        diag = ap+am
        diag[-1] += ap[-1]
        radial = sparse.diags([-am[1:],diag,-ap[:-1]],[-1,0,1])
        diag_z = np.full(nz,2.)
        diag_z[[0,-1]] = [1.,3.]
        axial = sparse.diags([-np.ones(nz-1),diag_z,-np.ones(nz-1)],[-1,0,1])
        self.solve = factorized((sparse.kronsum(axial,radial,format="csc")))
        self.r = r[:,None]
        rad = np.hypot(self.r,z)
        rside = np.hypot(nr*h,z)
        rtop = np.hypot(self.r[:,0],nz*h)
        self.moments = []
        self.side, self.top = [],[]
        for ell in range(0,19,2):
            self.moments.append(rad**ell*eval_legendre(ell,z/rad))
            self.side.append(2*ap[-1]*eval_legendre(ell,z/rside)/rside**(ell+1))
            self.top.append(2*eval_legendre(ell,nz*h/rtop)/rtop**(ell+1))
        self.moments = np.asarray(self.moments)
        self.side, self.top = np.array(self.side),np.array(self.top)

    def __call__(self,measure):
        # measure integrates to unity on mirrored +/-z. The full cell
        # volume is 4*pi*r*h^2. The discrete operator includes the h^2.
        rhs = measure/self.r
        moments = self.moments.reshape(len(self.moments),-1) @ measure.ravel()
        rhs[-1,:] += moments @ self.side
        rhs[:,-1] += moments @ self.top
        return self.solve(rhs.ravel()).reshape(measure.shape)


def _neck_cell_density(spinor):
    """Conservatively deposit the four staggered components onto cell centers."""
    density = np.zeros_like(spinor[0])
    for psi,(rf,zf) in zip(spinor,((0,0),(1,1),(0,1),(1,0))):
        part = psi*psi
        for axis,faces in enumerate((rf,zf)):
            if faces:
                # A face at the outer boundary deposits into the final cell.
                shifted = np.moveaxis(part.copy(),axis,0)
                shifted[1:] = shifted[:-1].copy()
                shifted[0] = 0.
                shifted[-1] += np.moveaxis(part,axis,0)[-1]
                part = (part+np.moveaxis(shifted,0,axis))/2
        density+=part
    return density


def _neck_staggered_field(field):
    """Adjoint of deposition, shared by Dirac energies and Coulomb integrals."""
    out=np.empty(np.array(field.shape)*2)
    out[::2,::2]=field
    out[1::2,::2]=(field+field[np.minimum(np.arange(len(field))+1,len(field)-1),:])/2
    out[:,1::2]=(out[:,::2]+out[:,::2][:,np.minimum(np.arange(field.shape[1])+1,
                                                     field.shape[1]-1)])/2
    return out


def neck_hartree(profile,radius,d_over_r,step=.065):
    """Self-consistent restricted neutral Kramers pair in the deformed source."""
    core = OverlapCore(d_over_r)
    nr,nz = round(2.2/step),round(2.8/step)
    field = _neck_grid_field(core,step,nr,nz)[int(profile=="shell")]
    poisson = _NeckPoisson(nr,nz,step)
    rr = (np.arange(nr)[:,None]+.5)*step
    zz = (np.arange(nz)+.5)*step
    initial = rr*(np.exp(-3*(rr**2+(zz-core.a)**2))
                +np.exp(-3*(rr**2+(zz+core.a)**2)))
    scale = 34.258999771/radius
    screened = scale*poisson(initial/np.sum(initial))
    eps_m, residual = 0., np.inf
    history = []
    for iteration in range(1,161):
        eps_m, wave = _neck_sector(field,step,radius,0,0,1,
                                   _neck_staggered_field(screened),True)
        density = _neck_cell_density(wave)
        new = scale*poisson(density)
        diff = new-screened
        residual = np.max(abs(diff))
        if residual<2e-8:
            break
        history.append((screened,diff))
        history = history[-7:]
        rh = np.array([d.ravel() for _,d in history])
        gram = rh @ rh.T
        gram += 1e-10*np.trace(gram)/len(history)*np.eye(len(history))
        coeff = np.linalg.solve(gram,np.ones(len(history)))
        coeff /= np.sum(coeff)
        screened = sum(w*(v+.28*dd) for w,(v,dd) in zip(coeff,history))
    direct = np.sum(density*new)
    # Evaluate the energy functional on this orbital even off self-consistency.
    one_body = eps_m - np.sum(density*screened)
    maxwell = core.self_energies()[int(profile=="shell")]*scale
    edge_mask = (rr>=(nr-3)*step) | (zz>=(nz-3)*step)
    return dict(d_over_R=d_over_r,step_over_R=step, iterations=iteration,
                converged=bool(residual<2e-8), field_residual_over_m1=residual,
                charge_norm_error=abs(density.sum()-1),
                outer_three_cells_probability=float(np.sum(density[edge_mask])),
                occupied_orbital_over_m1=eps_m,one_body_over_m1=one_body,
                direct_repulsion_GeV=1500*direct,
                total_including_core_GeV=1500*(2*one_body+direct+maxwell))
