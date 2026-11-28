"""Two-centre, no-pair Dirac calculations in units of the light-particle mass.

Orbitals are indexed by twice J_z and full Dirac inversion parity. Two-particle
energies use every determinant in each indicated symmetry sector of the chosen
orbital basis. Lengths supplied to libcint are expressed in units of the core
radius (electronic benchmark: the Bohr radius). No change to PySCF's global
speed of light is necessary.
"""
from dataclasses import dataclass
from fractions import Fraction
import re

import numpy as np
from scipy.linalg import block_diag, eigh
from scipy.special import roots_legendre


def _gaussians(shells):
    return [[l, [float(a), 1.0]] for l, exponents in enumerate(shells)
            for a in exponents]


def _mag_molecule(profile, radius, separation, basis_level):
    from pyscf import gto

    if profile == "point":
        basis = {"H": "aug-cc-pvtz"}
        auxiliaries = {"H": "aug-cc-pvqz-ri"}
        z = [-separation / 2, separation / 2]
        labels = ["H", "H"]
    else:
        # For a ball the oscillator-length scale follows from the curvature of
        # the finite charge potential. The hollow shell has its own radial scale.
        width = np.sqrt(34.259 * radius) / 2 if profile == "ball" else 2.0
        if basis_level == 0:
            shells = [width * np.array([.4, 1, 2.5]), [width], [width]]
        else:
            shells = [width * np.array([.28, .55, 1, 1.8, 3.4]),
                      width * np.array([.55, 1.3, 3]), width * np.array([.6, 1.6])]
            if basis_level >= 2:
                shells[0] = width * np.array([.23, .46, .85, 1.4, 2.3, 4.3, 8])
                shells[1] = width * np.array([.4, .8, 1.4, 2.7, 5.5])
                shells[2] = width * np.array([.55, 1.15, 2.4])
                shells.append([width, 2.4 * width])
        basis = {"H": _gaussians(shells)}
        max_l = len(shells) - 1
        auxiliaries = {"H": _gaussians([
            2 * width * np.geomspace(.16, 9, 9 if l < 3 else 6)
            for l in range(2 * max_l + 1)])}
        z = [-separation / 2, separation / 2]
        labels = ["H", "H"]
        if profile == "ball" and basis_level >= 3:
            from scipy.optimize import brentq
            # Inside one ball the other core shifts the classical minimum to
            # x*(d-x)^2=1 (x and d in units of R). Equal inner/outer sites
            # resolve that displaced oscillator without a long angular series.
            shift = brentq(lambda x: x * (separation - x) ** 2 - 1,
                           0, min(1., separation / 3))
            for sign in (-1, 1):
                z.extend([-separation / 2 + sign * shift, separation / 2 - sign * shift])
                labels.extend(["X-H", "X-H"])
            basis["X-H"] = _gaussians([width * np.array([.5, 1., 2.5]),
                                        width * np.array([.65, 1.6]), [width]])
            auxiliaries["X-H"] = _gaussians([
                width * np.geomspace(.4, 6, 6 if l < 2 else 4) for l in range(5)])
        if profile == "shell" and basis_level >= 1:
            # Surface polarization is expensive to represent solely by angular
            # momentum around the nucleus. Add identical inner/outer axial sites.
            # Each inversion partner has the same radial primitives.
            center = separation / 2
            for sign in (-1, 1):
                z.extend([-center + sign * .72, center - sign * .72])
                labels.extend(["X-H", "X-H"])
            surface = [[3, 9], [4]] if basis_level == 1 else [[2, 5, 13], [3, 8], [5]]
            basis["X-H"] = _gaussians(surface)
            auxiliaries["X-H"] = _gaussians([
                np.geomspace(2.5, 36, 6 if l < 2 else 4)
                for l in range(2 * len(surface) - 1)])
            if basis_level >= 3:
                for sign in (-1, 1):
                    z.extend([-center + sign * .91, center - sign * .91])
                    labels.extend(["X-He", "X-He"])
                basis["X-He"] = _gaussians([[5, 15], [7]])
                auxiliaries["X-He"] = _gaussians([[5, 10, 20, 40], [6, 15, 35], [12, 30]])
                if basis_level >= 4:
                    # The strong axial field produces a much shorter
                    # longitudinal Airy scale than the diffuse atomic 1s.
                    basis["X-He"] = _gaussians([[5, 15, 40, 100], [7, 25], [18]])
                    auxiliaries["X-He"] = _gaussians([
                        np.geomspace(3, 220, 9 if l < 3 else 5) for l in range(5)])
                if basis_level >= 5:
                    for sign in (-1, 1):
                        z.extend([-center + sign * .985, center - sign * .985])
                        labels.extend(["X-Li", "X-Li"])
                    basis["X-Li"] = _gaussians([[12, 40, 100], [18]])
                    auxiliaries["X-Li"] = _gaussians([
                        np.geomspace(10, 220, 6), np.geomspace(15, 180, 5), [30, 90]])
    mol = gto.M(atom=[(label, (0., 0., pos)) for label, pos in zip(labels, z)],
                basis=basis, unit="Bohr", verbose=0)
    return mol, auxiliaries


def _mag_spin_labels(mol):
    m = np.array([int(2 * Fraction(t[3])) for t in mol.spinor_labels(fmt=False)])
    parity = np.concatenate([np.full((mol.ao_loc_2c()[i+1] - mol.ao_loc_2c()[i]),
                                     (-1) ** mol.bas_angular(i)) for i in range(mol.nbas)])
    return m, parity


def _mag_core(mol, pos, profile, m, nrad=32, nangle=36):
    """Coulomb point integrals plus compact-support corrections at one centre."""
    with mol.with_rinv_origin(pos):
        v = -mol.intor("int1e_rinv_spinor").real
        w = -mol.intor("int1e_sprinvsp_spinor").real
    if profile == "point":
        return v, w
    t, wr = roots_legendre(nrad)
    r = .5 * (t + 1)
    u, wu = roots_legendre(nangle)
    rad, mu = np.meshgrid(r, u, indexing="ij")
    xyz = pos + np.stack([rad * np.sqrt(1 - mu ** 2), np.zeros_like(rad),
                          rad * mu], axis=-1).reshape(-1, 3)
    pot = 1 / r - (np.ones_like(r) if profile == "shell" else 1.5 - .5 * r ** 2)
    weight = (np.pi * (wr * r ** 2 * pot)[:, None] * wu[None, :]).ravel()
    for name, matrix in [("GTOval_spinor", v), ("GTOval_sp_spinor", w)]:
        ao = mol.eval_gto(name, xyz)
        for mj in np.unique(m):
            idx = np.flatnonzero(m == mj)
            sub = ao[:, :, idx].reshape(-1, len(idx))
            matrix[np.ix_(idx, idx)] += (
                sub.conj().T @ (sub * np.tile(weight, 2)[:, None])).real
    return v, w


@dataclass
class _MagChannel:
    ao: np.ndarray
    large: np.ndarray
    small: np.ndarray
    energy: np.ndarray


def _mag_project(mol, matrices, m, parity, both_centres):
    """Free-connected branch in each RKB block. In the gap, its first level
    is separated from the electron sea. A threshold crossing invalidates the
    bare no-pair ground-state calculation."""
    s, p2, v, w, inv_length = matrices
    output = {}
    slices = mol.aoslice_2c_by_atom()[:, 2:4]
    idx_by_m = {mj: np.flatnonzero(m == mj) for mj in np.unique(m)}
    labels = mol.spinor_labels(fmt=False)
    twice_j = np.array([int(re.search(r"(\d+)/2$", label[2]).group(1)) for label in labels])
    for mj, rows in idx_by_m.items():
        if mj < 0:
            continue
        ix = np.ix_(rows, rows)
        s0, q0 = s[ix], p2[ix]
        h0 = np.block([[s0 + v[ix], inv_length * q0],
                       [inv_length * q0, w[ix] - q0]])
        s4 = block_diag(s0, q0)
        for eta in ([1, -1] if both_centres else [0]):
            if both_centres:
                left = np.concatenate([np.arange(a, b) for a,b in slices[::2]])
                right = np.concatenate([np.arange(a, b) for a,b in slices[1::2]])
                mask = m[left] == mj
                l, r = np.searchsorted(rows, left[mask]), np.searchsorted(rows, right[mask])
                t = np.zeros((len(rows), len(l)))
                t[l, np.arange(len(l))] = 1 / np.sqrt(2)
                t[r, np.arange(len(l))] = eta * parity[left[mask]] / np.sqrt(2)
            else:
                t = np.eye(len(rows))
            t4 = block_diag(t, t)
            overlap = t4.T @ s4 @ t4
            try:
                vals, vec = eigh(t4.T @ h0 @ t4, overlap)
            except np.linalg.LinAlgError as exc:
                raise ValueError("Nearly dependent orbital basis at this geometry") from exc
            n = t.shape[1]
            spinor = t4 @ vec[:, n:]
            output[int(mj),eta] = _MagChannel(rows, spinor[:len(rows)], spinor[len(rows):],
                                               vals[n:])
            # Mirror in the xz plane. Its square on a single spinor is -1.
            # This phase choice makes its action on determinants a simple swap.
            phase = parity[rows] * (-1) ** ((twice_j[rows] - mj) // 2)
            output[-int(mj), eta] = _MagChannel(idx_by_m[-mj],
                phase[:,None] * spinor[:len(rows)], phase[:,None] * spinor[len(rows):],
                vals[n:])
    return output


_MAG_PROFILES = (("ball", 30), ("ball", 60), ("shell", 18), ("shell", 36),
                 ("ball", 137), ("shell", 137))
_MAG_SEPARATIONS = (2, 2.1, 2.25, 2.5, 3, 4, 6, 8)


def magnetic_diatomic_curves(point_solver=None, current_solver=None, split_solver=None):
    """All bare-core diatomic curves, counterpoise references and current checks.

    The optional callables can read completed individual calculations. The
    default solves the entire two-centre problem with the stated Gaussian spaces.
    """
    point_solver = point_solver or magnetic_diatomic_point
    current_solver = current_solver or magnetic_breit_check
    if split_solver is None:
        def split_solver(profile, radius, separation):
            return magnetic_diatomic_point(profile, radius, separation, triplet_fine_structure=True)
    curves, extended = {}, {}
    for profile, radius in _MAG_PROFILES:
        name = f"{profile}_R{radius}"
        curves[name] = {"curve": [point_solver(profile, radius, d, 1) for d in _MAG_SEPARATIONS]}
        extended[name] = {"curve": [point_solver(profile, radius, d, 2) for d in _MAG_SEPARATIONS]}
    return dict(mass_light_GeV=1500., mass_heavy_GeV=10000., alpha=34.259,
                energy_reference="Ghost-basis A+A for the neutral, A+bare core for the ion",
                symmetry_labels={"U_singlet_GeV": "0g+", "U_triplet_GeV": "0u-",
                                 "U_lowest_1u_GeV": "1u"},
                electronic_four_component=[point_solver("point", 137.035999, d, 1)
                                           for d in [1.401, 1.997]],
                profiles=curves, extended_basis_profiles=extended,
                enriched_coulomb_fit=[point_solver("shell", 36, 2, level, refine_auxiliary=True)
                                      for level in [1,2]],
                triplet_sublevels=[split_solver(p,r,d) for p,r,d in [
                    ("shell",36,2), ("ball",60,2), ("shell",137,2),
                    ("ball",137,2), ("ball",30,4), ("point",137.035999,1.401)]],
                contact_basis_checks=[point_solver(p,r,d,2) for p,r,d in [
                    ("ball",60,2), ("ball",137,2), ("ball",30,4), ("shell",137,2)]],
                ball_displaced_oscillator_checks=[point_solver("ball", r, d, 3)
                                                  for r,d in [(60,2), (137,2), (30,4)]],
                shell_R36_basis_variation=[point_solver("shell",36,2,level) for level in [0,1,2,3,4,5]],
                shell_R36_refined_near_contact=[point_solver("shell",36,d,2)
                                                for d in [2,2.1,2.25]],
                current_checks=[current_solver(p,r,d) for p,r,d in [
                    ("shell",36,2), ("ball",60,2), ("shell",137,2),
                    ("ball",137,2), ("ball",30,4)]])


def magnetic_breit_check(profile, radius, separation):
    """Exact four-centre Coulomb, Gaunt and static Breit in the compact space.

    Small components are expanded in sigma.p times the scalar-coordinate
    Gaussian (no implicit 1/(2c)). Their normalized coefficients already carry
    the kinetic balance scale. Integral signs follow the libcint convention.
    """
    result = magnetic_diatomic_point(profile, radius, separation, 0, return_spinors=True)
    if isinstance(result, dict):
        return result
    mol, ch, row = result
    alpha = 1 / 137.035999 if profile == "point" else 34.259
    scale = alpha / radius
    mass = .00051099895 if profile == "point" else 1500.
    # Direct Slater-determinant contractions only need the Omega=0 blocks.
    # The AO ordering already has definite Jz; neither a generic spin-orbital
    # (2N)^4 transformation nor an expansion in all Slater determinants is needed.
    n = mol.nao_2c()
    matrix = {}
    sectors = {}
    for parity in [1, -1]:
        det = [(a, (-a[0], a[1] * parity)) for a in ch if a[0] > 0]
        edge = np.cumsum([0] + [len(ch[a].energy) * len(ch[b].energy) for a,b in det])
        sectors[parity] = det, edge
        diagonal = np.concatenate([(ch[a].energy[:,None] + ch[b].energy).ravel()
                                   for a,b in det])
        matrix[parity] = np.diag(diagonal)

    def add(integrals, components, target, factor):
        for parity, (det, edge) in sectors.items():
            for i, (a,b) in enumerate(det):
                for j, (c,d) in enumerate(det[:i+1]):
                    block = 0
                    for sign, order in [(1, (a,c,b,d)), (-1, (a,d,b,c))]:
                        orbitals = [ch[k] for k in order]
                        sub = integrals[np.ix_(*[orb.ao for orb in orbitals])]
                        coeffs = [getattr(orb, typ) for orb,typ in zip(orbitals,components)]
                        term = np.einsum("ijkl,ia,jb,kc,ld->abcd",sub,*coeffs,optimize=True)
                        perm = (0,2,1,3) if sign == 1 else (0,2,3,1)
                        block = block + sign * term.real.transpose(perm)
                    x, y = slice(edge[i],edge[i+1]), slice(edge[j],edge[j+1])
                    delta = factor * scale * block.reshape(edge[i+1]-edge[i],edge[j+1]-edge[j])
                    target[parity][x,y] += delta
                    if i != j:
                        target[parity][y,x] += delta.T

    def energies(h, vectors=None):
        out = {}
        for parity, matrix_for_sector in h.items():
            det, edges = sectors[parity]
            resolved = _mag_reflect(matrix_for_sector, det, ch, parity, edges)
            level, state = eigh(resolved, subset_by_index=(0,0))
            energy = level[0]
            if vectors is not None:
                vectors[parity] = state[:, 0]
            out[str(parity)] = float((energy - 2 * row["eps_atom_counterpoise_over_m1"]
                                      + scale / separation) * mass)
        return out

    ll, ss = "large", "small"
    add(mol.intor("int2e_spinor"), [ll]*4, matrix, 1)
    two_small = mol.intor("int2e_spsp1_spinor")
    add(two_small, (ss,ss,ll,ll), matrix, 1)
    add(two_small.transpose(2,3,0,1), (ll,ll,ss,ss), matrix, 1)
    del two_small
    add(mol.intor("int2e_spsp1spsp2_spinor"), [ss]*4, matrix, 1)
    unperturbed = {}
    out = dict(d_over_R=separation, R=radius, profile=profile,
               n_positive_spinors=n, dirac_coulomb_U_GeV=energies(matrix, unperturbed))
    for label, prefix, sign in [("gaunt","int2e_",-1), ("breit","int2e_breit_",1)]:
        target = {p:h.copy() for p,h in matrix.items()}
        lsls = mol.intor(prefix + "ssp1ssp2_spinor", comp=1)
        add(lsls, (ll,ss,ll,ss), target, sign)
        add(lsls.transpose(1,0,3,2).conj(), (ss,ll,ss,ll), target, sign)
        del lsls
        lssl = mol.intor(prefix + "ssp1sps2_spinor", comp=1)
        add(lssl,(ll,ss,ss,ll),target,sign)
        add(lssl.transpose(2,3,0,1),(ss,ll,ll,ss),target,sign)
        del lssl
        out["dirac_coulomb_" + label + "_U_GeV"] = energies(target)
        first_order = {}
        for parity, vector in unperturbed.items():
            det, edges = sectors[parity]
            operator = _mag_reflect(target[parity] - matrix[parity], det, ch, parity, edges)
            first_order[str(parity)] = float(mass * (vector @ operator @ vector))
        out[label + "_first_order_shift_GeV"] = first_order
    return out


def _mag_three_centre_slices(mol, aux, integral, max_bytes=384 * 1024 ** 2):
    """Relativistic primary AO indices, real spherical auxiliary indices."""
    from pyscf import gto

    atm, bas, env = gto.mole.conc_env(mol._atm, mol._bas, mol._env,
                                     aux._atm, aux._bas, aux._env)
    primary = mol.ao_loc_2c()
    auxiliary = aux.ao_loc_nr()
    offsets = np.append(primary, auxiliary[1:] + primary[-1])
    max_auxiliary = max(1, max_bytes // (16 * int(primary[-1]) ** 2))
    start = 0
    while start < aux.nbas:
        stop = max(start + 1, np.searchsorted(auxiliary, auxiliary[start] + max_auxiliary,
                                               side="right") - 1)
        shls = (0, mol.nbas, 0, mol.nbas, mol.nbas + start, mol.nbas + stop)
        integrals = gto.moleintor.getints3c(integral, atm, bas, env, shls, 1,
                                            "s1", ao_loc=offsets)
        yield auxiliary[start], auxiliary[stop], integrals
        start = stop


def _mag_fit(mol, auxiliary, channels):
    """Whiten charge-density integrals in a real Gaussian auxiliary basis.
    Axial symmetry restricts each transition to |m_aux|=|m_i-m_j|.
    """
    from pyscf.df import addons

    aux = addons.make_auxmol(mol, auxiliary)
    ax = []
    for sh in range(aux.nbas):
        l = aux.bas_angular(sh)
        values = [1, -1, 0] if l == 1 else list(range(-l, l + 1))
        ax.extend(values * aux.bas_nctr(sh))
    ax = np.asarray(ax)
    metric = aux.intor("int2c2e_sph")
    rotations = {}
    for order in np.unique(ax[ax >= 0]):
        idx = np.flatnonzero(ax == order)
        ev, u = eigh(metric[np.ix_(idx, idx)])
        keep = ev > np.max(ev) * 1e-12
        rotations[order] = idx, u[:, keep] / np.sqrt(ev[keep])
    # Contract the LL and SS terms successively to bound peak memory.
    factors = {}
    # Opposite azimuthal orders enter a scalar, Omega-conserving matrix
    # element. The sine and cosine auxiliary functions then contribute
    # equally (only cosine survives on axis for order=0).
    groups = {}
    for mj in sorted({k[0] for k in channels}):
        keys = [k for k in channels if k[0] == mj]
        groups[mj] = keys
    raw = {}
    for name, component in [("int3c2e_spinor", "large"),
                            ("int3c2e_spsp1_spinor", "small")]:
        columns = {mj: np.column_stack([getattr(channels[k], component) for k in keys])
                   for mj, keys in groups.items()}
        for first, last, integrals in _mag_three_centre_slices(mol, aux, name):
            for mi, keys_i in groups.items():
                for mj, keys_j in groups.items():
                    order = (mi - mj) // 2
                    if order not in rotations:
                        continue
                    idx = rotations[order][0]
                    lo, hi = np.searchsorted(idx, [first, last])
                    if lo == hi:
                        continue
                    rows_i, rows_j = channels[keys_i[0]].ao, channels[keys_j[0]].ao
                    block = integrals.real[np.ix_(rows_i, rows_j, idx[lo:hi] - first)]
                    density = np.einsum("ijP,ia,jb->abP", block, columns[mi], columns[mj],
                                        optimize=True)
                    key = mi, mj
                    if key not in raw:
                        raw[key] = np.zeros((*density.shape[:2], len(idx)))
                    raw[key][:, :, lo:hi] += density
            del integrals
    for (mi, mj), density in raw.items():
        order = (mi - mj) // 2
        fitted = density @ rotations[order][1]
        if order:
            fitted *= np.sqrt(2.)
        start_i = 0
        for ki in groups[mi]:
            stop_i = start_i + len(channels[ki].energy)
            start_j = 0
            for kj in groups[mj]:
                stop_j = start_j + len(channels[kj].energy)
                factors[ki, kj] = fitted[start_i:stop_i, start_j:stop_j]
                if mi != mj:
                    factors[kj, ki] = factors[ki, kj].swapaxes(0, 1)
                start_j = stop_j
            start_i = stop_i
    return factors


def _mag_reflect(matrix, sectors, channels, parity, edge):
    # The two-body mirror maps (a+, b-) to (b+, a-). Select 0g+
    # or 0u-, the components connected to 1-Sigma-g+ and 3-Sigma-u+.
    reflection_indices = []
    for a, b in sectors:
        partner = sectors.index(((-b[0], b[1]), (-a[0], a[1])))
        sa, sb = len(channels[a].energy), len(channels[b].energy)
        reflection_indices.extend((edge[partner] + np.arange(sa * sb).reshape(sb, sa).T).ravel())
    mirror = np.asarray(reflection_indices)
    i = np.arange(len(mirror))
    reps = i[i <= mirror] if parity == 1 else i[i < mirror]
    partners = mirror[reps]
    norm = np.sqrt(2 * (1 + parity * (reps == partners)))
    reduced = matrix[np.ix_(reps, reps)] + matrix[np.ix_(partners, partners)]
    reduced += parity * (matrix[np.ix_(reps, partners)] + matrix[np.ix_(partners, reps)])
    return reduced / (norm[:,None] * norm)


def _mag_ci(channels, factors, parity, repulsion, omega=0):
    """Two-electron symmetry sector in the positive-branch spinor basis."""
    if omega == 0:
        sectors = [(a, (-a[0], a[1] * parity)) for a in channels if a[0] > 0]
    elif omega == 1 and parity == -1:
        sectors = [(a, b) for a in channels for b in channels
                   if a < b and a[0] + b[0] == 2 and a[1] * b[1] == -1]
    else:
        raise ValueError("Available sectors are 0g+, 0u- and 1u")
    # Work directly in mirror-adapted determinants. In 0g+ the orbital
    # index pair is triangular. In 0u- reflection interchanges the two
    # inversion assignments, so we need just one assignment for each m.
    if omega == 0 and parity == -1:
        sectors = [(a, b) for a, b in sectors if a[1] == 1]
    representatives = []
    for a, b in sectors:
        na, nb = len(channels[a].energy), len(channels[b].energy)
        if omega == 0 and parity == 1:
            i, j = np.triu_indices(na)
            norm = np.sqrt(2. * (1. + (i == j)))
        else:
            i, j = np.indices((na, nb)).reshape(2, -1)
            norm = np.full(len(i), np.sqrt(2.))
        representatives.append((i, j, norm))
    edge = np.cumsum([0] + [len(i) for i,j,norm in representatives])
    matrix = np.zeros((edge[-1], edge[-1]))

    def coulomb_block(a, b, c, d):
        shape = tuple(len(channels[key].energy) for key in (a, b, c, d))
        block = np.zeros(shape)
        if (a,c) in factors:
            block += np.einsum("ikP,jlP->ijkl", factors[a,c], factors[b,d], optimize=True)
        if (a,d) in factors:
            block -= np.einsum("ilP,jkP->ijkl", factors[a,d], factors[b,c], optimize=True)
        return block

    for si, (a,b) in enumerate(sectors):
        i, j, nbra = representatives[si]
        x = slice(edge[si], edge[si+1])
        for sj, (c,d) in enumerate(sectors[:si+1]):
            k, l, nket = representatives[sj]
            block = coulomb_block(a,b,c,d)
            h = block[i[:,None], j[:,None], k, l]
            if omega == 0:
                mirrored = ((-d[0], d[1]), (-c[0], c[1]))
                if mirrored != (c,d):
                    block = coulomb_block(a, b, *mirrored)
                h += parity * block[i[:,None], j[:,None], l, k]
                h *= 2. / (nbra[:,None] * nket)
            y = slice(edge[sj], edge[sj+1])
            matrix[x,y] = repulsion * h
            if si != sj:
                matrix[y,x] = matrix[x,y].T
        diag = np.arange(edge[si], edge[si+1])
        matrix[diag,diag] += channels[a].energy[i] + channels[b].energy[j]
    if len(matrix) < 350:
        lowest = eigh(matrix, subset_by_index=[0,0], eigvals_only=True)[0]
    else:
        from scipy.sparse.linalg import eigsh
        start_vector = np.random.default_rng(23).standard_normal(len(matrix))
        lowest = eigsh(matrix, k=1, which="SA", v0=start_vector, tol=3e-14,
                       return_eigenvectors=False)[0]
    return float(lowest), len(matrix)


def magnetic_diatomic_point(profile, radius, separation, basis_level=1,
                            return_spinors=False, triplet_fine_structure=False, core_quadrature=(32, 36),
                            refine_auxiliary=False):
    """Counterpoise-corrected U(d) relative to one or two separated atoms.

    radius is m1*R (point H uses 1/alpha_e). separation is d/R. A dived
    bare ground branch has no ion or neutral BO energy in this prescription.
    """
    if profile not in {"ball", "shell", "point"} or radius <= 0 or separation <= 0:
        raise ValueError("Choose a positive length and a ball, shell, or point core")
    if profile != "point" and separation < 2:
        raise ValueError("The separated-core repulsion requires d/R >= 2")
    if basis_level not in range(6):
        raise ValueError("Supported Gaussian basis levels are 0 through 5")
    alpha = 1 / 137.035999 if profile == "point" else 34.259
    mass = .00051099895 if profile == "point" else 1500.
    mol, aux = _mag_molecule(profile, radius, separation, basis_level)
    if refine_auxiliary:
        if profile == "point":
            raise ValueError("Auxiliary refinement uses the finite-core even-tempered families")
        enlarged = {}
        for label, primitives in aux.items():
            max_l = max(shell[0] for shell in primitives)
            shells = []
            for l in range(max_l + 1):
                exps = np.sort([shell[1][0] for shell in primitives if shell[0] == l])
                midway = np.sqrt(exps[1:] * exps[:-1])
                shells.append(np.sort(np.r_[exps, midway]))
            # RKB small components can raise the angular order of a transition
            # density by two relative to its large-component counterpart.
            high_l = np.geomspace(shells[-1][0], shells[-1][-1], 5)
            enlarged[label] = _gaussians(shells + [high_l, high_l])
        aux = enlarged
    m, orbpar = _mag_spin_labels(mol)
    s, p2 = (mol.intor(name).real for name in ("int1e_ovlp_spinor", "int1e_spsp_spinor"))
    a, b = (_mag_core(mol, pos, profile, m, *core_quadrature) for pos in mol.atom_coords()[:2])
    scale = alpha / radius
    atom = _mag_project(mol, (s,p2,scale*a[0],scale*a[1],1/radius), m, orbpar, False)
    ref = float(min(np.min(v.energy) for v in atom.values()))
    ch = _mag_project(mol,(s,p2,scale*(a[0]+b[0]),scale*(a[1]+b[1]),1/radius),
                      m,orbpar,True)
    ground = min(np.min(v.energy) for v in ch.values())
    row = dict(d_over_R=separation, basis_level=basis_level, n_positive_spinors=mol.nao_2c(),
               eps_atom_counterpoise_over_m1=ref, dived=bool(ground <= -1),
               eps_ion_over_m1=None, U_ion_GeV=None, U_singlet_GeV=None, U_triplet_GeV=None)
    if ground <= -1:
        return row
    row["eps_ion_over_m1"] = float(ground)
    row["U_ion_GeV"] = float((ground - ref + scale / separation) * mass)
    if return_spinors:
        return mol, ch, row
    factors = _mag_fit(mol, aux, ch)
    for parity, key in [(1, "singlet"), (-1, "triplet")]:
        e, dim = _mag_ci(ch, factors, parity, scale)
        row["U_" + key + "_GeV"] = (e - 2 * ref + scale / separation) * mass
        row["determinants_Omega0_" + ("g" if parity == 1 else "u")] = dim
    if triplet_fine_structure:
        e, dim = _mag_ci(ch, factors, -1, scale, omega=1)
        row["U_lowest_1u_GeV"] = (e - 2 * ref + scale / separation) * mass
        row["determinants_Omega1_u"] = dim
    return row


def electronic_reference_curves():
    """Spin-free one-electron X2C, exact two-electron Coulomb CI in the AO span."""
    from pyscf import ao2mo, fci, gto, scf
    import pyscf
    from scipy.constants import physical_constants
    from scipy.linalg import eigh

    hartree_ev = physical_constants["Hartree energy in eV"][0]
    references = {"H2": -1.1744759314002167, "H2_plus": -0.60263461910654}
    rows = []

    for name in ("cc-pvtz", "aug-cc-pvtz", "cc-pvqz"):
        basis = {"H": gto.uncontract(gto.basis.load(name, "H"))}

        def hamiltonian(atom, charge, spin):
            molecule = gto.M(atom=atom, unit="Bohr", basis=basis, charge=charge,
                             spin=spin, verbose=0, max_memory=2200)
            method = scf.RHF(molecule).sfx2c1e()
            method.with_x2c.xuncontract = False  # all primitives already explicit
            levels, orbitals = eigh(method.get_hcore(), method.get_ovlp())
            return molecule, levels, orbitals

        _, atomic_levels, _ = hamiltonian("H 0 0 0", 0, 1)
        atomic_energy = float(atomic_levels[0])
        for species, r_grid in (("H2", (1.375, 1.4011, 1.430)),
                                ("H2_plus", (1.970, 1.997193, 2.025))):
            electrons = 2 if species == "H2" else 1
            points = []
            for separation in r_grid:
                coords = [("H", (0, 0, 0)), ("H", (0, 0, separation))]
                mol, levels, orbitals = hamiltonian(coords, 2 - electrons, electrons % 2)
                residual = None
                if electrons == 1:
                    molecular_energy = levels[0] + mol.energy_nuc()
                else:
                    n = len(levels)
                    two_electron = ao2mo.kernel(mol, orbitals)
                    solver = fci.direct_spin0.FCI()
                    solver.conv_tol = 1e-12
                    solver.max_cycle = 350
                    solver.max_space = 28
                    molecular_energy, state = solver.kernel(
                        np.diag(levels), two_electron, n, (1, 1), ecore=mol.energy_nuc())
                    if not solver.converged:
                        raise RuntimeError(f"Electronic CI failed to converge at {separation} bohr")
                    # Direct opposite-spin product-basis action in the same integrals.
                    eri = ao2mo.restore(1, two_electron, n)
                    hc = ((levels[:, None] + levels[None, :] + mol.energy_nuc()) * state
                          + np.einsum("ikjl,kl->ij", eri, state, optimize=True))
                    residual = float(np.linalg.norm(hc - molecular_energy * state))
                    del eri, two_electron, hc

                _, ghost_levels, _ = hamiltonian([coords[0], ("ghost-H", coords[1][1])], 0, 1)
                points.append(dict(d_bohr=separation, E_BO_hartree=float(molecular_energy),
                    n_spatial_orbitals=len(levels), CI_residual_hartree=residual,
                    De_eV=float((electrons * atomic_energy - molecular_energy) * hartree_ev),
                    De_counterpoise_eV=float((electrons * ghost_levels[0] - molecular_energy) * hartree_ev)))
            x = np.asarray(r_grid) - r_grid[1]
            a, b, c = np.polyfit(x, [p["E_BO_hartree"] for p in points], 2)
            if a <= 0 or abs(b / (2 * a)) > max(abs(x)):
                raise RuntimeError("Equilibrium lies outside the local quadratic fit")
            rows.append(dict(species=species, uncontracted_basis=name,
                atomic_E_X2C_hartree=atomic_energy, points=points,
                quadratic_Re_bohr=float(r_grid[1] - b / (2 * a)),
                quadratic_De_eV=float((electrons * atomic_energy - c + b*b / (4*a)) * hartree_ev),
                published_nonrelativistic_Emin_hartree=references[species]))
    return dict(pyscf_version=pyscf.__version__, hartree_eV=hartree_ev,
                hamiltonian="Point nuclei, spin-free one-electron X2C and untransformed Coulomb repulsion",
                rows=rows)


def nuclear_dimer_levels(rows, radius, field="U_singlet_GeV", heavy_mass_GeV=10000.0):
    """Solve the J=0 radial nuclear equation on the usable nonoverlap interval.

    Dirichlet walls on both ends give a confined trial state. Its negative
    energy suffices for binding on any continuation of the same BO curve.
    The lower wall can be outside contact if the bare no-pair space dives.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.linalg import eigh_tridiagonal

    ordered = sorted(rows, key=lambda row: row["d_over_R"])
    # Retain only the connected sheet extending to the largest separation.
    usable = []
    for row in reversed(ordered):
        if row.get(field) is None or row.get("dived"):
            break
        usable.append(row)
    if len(usable) < 3:
        return {"status": "insufficient_contiguous_subcritical_points"}
    x, u = np.array([(row["d_over_R"], row[field]) for row in usable[::-1]]).T
    if not np.all(np.diff(x) > 0):
        raise ValueError("Duplicate nuclear separation")
    # x=d/R_N, R_N=radius/m1, reduced mass = heavy_mass/2.
    kinetic = (1500.0 / radius)**2 / heavy_mass_GeV
    curve = PchipInterpolator(x, u)

    def solve(n, linear=False):
        grid, dx = np.linspace(x[0], x[-1], n + 2, retstep=True)
        grid = grid[1:-1]
        potential = np.interp(grid, x, u) if linear else curve(grid)
        t = kinetic / dx**2
        values, states = eigh_tridiagonal(potential + 2*t, np.full(n-1, -t),
                                           select="i", select_range=(0, 0))
        w = states[:, 0]**2
        return float(values[0]), float(w @ grid)

    e, mean_x = solve(2047)
    e_coarse, _ = solve(1023)
    e_linear, _ = solve(2047, linear=True)
    imin = int(np.argmin(u))
    return dict(d_inner_wall_over_R=float(x[0]), d_outer_wall_over_R=float(x[-1]),
                lowest_sampled_U_GeV=float(u[imin]), BO_minimum_on_wall=imin in (0, len(u)-1),
                J0_energy_vs_dissociation_GeV=e, mean_d_over_R=mean_x,
                J0_above_lowest_sampled_U_GeV=float(e-u[imin]),
                grid_change_GeV=e-e_coarse, linear_interpolation_shift_GeV=e_linear-e,
                both_interpolants_bind=bool(max(e, e_linear) < 0))


def ionic_gap_references():
    """Continuum-free FEM comparison of the subcritical one-particle ion energy."""
    from dirac_salpeter import prufer_mismatch
    from supercritical_molecules import _axial_residual
    from scipy.optimize import brentq

    alpha = 137.035999 / 4
    data = []
    cases = (("shell", 36., (2., 2.1, 2.25, 2.5, 3., 4., 6., 8.)),
             ("shell", 137., (2., 3.)), ("ball", 137., (2.,)),
             ("ball", 60., (2., 3.)), ("ball", 30., (4.,)))
    for profile, radius, spacings in cases:
        atom = brentq(lambda e: prufer_mismatch(e, -1, radius, alpha, profile),
                      -1+1e-10, .999, xtol=2e-13)
        for x in spacings:
            d = x * radius
            levels = []
            for resolution in (1.8, 3.0, 4.4):
                def residual(e):
                    return _axial_residual(d, radius, alpha, profile,
                                           refinement=resolution, energy=e)
                delta = .004
                lo, hi = -1., atom
                if levels:
                    a, b = max(lo, levels[-1]-delta), min(hi, levels[-1]+delta)
                    if residual(a) > 0 and residual(b) < 0:
                        lo, hi = a, b
                levels.append(brentq(residual, lo, hi, xtol=3e-12))
            data.append(dict(profile=profile, radius_lambda=radius, d_over_R=x,
                             atom_eps_over_m1=atom, electronic_energies_over_m1=levels,
                             U_ion_GeV=(levels[-1] - atom + alpha/d)*1500.,
                             last_refinement_change_GeV=(levels[-1]-levels[-2])*1500.))
            if (profile, radius, x) == ("shell", 36., 2.):
                data[-1]["contact_refinement"] = ionic_shell_contact_refinement(
                    atom, levels[-1], alpha)
    return dict(refinements=[1.8, 3.0, 4.4], points=data)


def ionic_shell_contact_refinement(atom, seed, alpha=137.035999/4):
    """Resolve the surface cusp of the hollow core at contact."""
    from supercritical_molecules import _axial_residual
    from scipy.optimize import brentq

    output = []
    for resolution in (6.2, 8.4):
        def residual(energy):
            return _axial_residual(72., 36., alpha, "shell",
                                   refinement=resolution, energy=energy)
        seed = brentq(residual, seed-.002, seed+.002, xtol=3e-12)
        output.append(dict(refinement=resolution, eps_over_m1=seed,
                           U_ion_GeV=1500.*(seed-atom+alpha/72)))
    return output
# Neutral-cell Dirac band estimates, in units of the magtron mass.
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

_FCC_CELL_RADIUS = (3 / (4 * math.pi * math.sqrt(2)))**(1 / 3)
_BAND_ALPHA = 137.035999084 / 4


def _cell_potential(r, core, cell, charge, profile):
    """Finite core plus a uniform compensating sphere. A neutral site has V=0 outside."""
    if r >= cell:
        return 0.0
    if r < core:
        nuclear = -1 / core if profile == "shell" else -(3 - (r / core)**2) / (2 * core)
    else:
        nuclear = -1 / r
    return charge * (nuclear + (3 - (r / cell)**2) / (2 * cell))


def _fcc_field_bounds(d, core, charge, profile):
    """Pointwise enclosure, including all overlapping neutral-site tails."""
    cell = _FCC_CELL_RADIUS * d
    if d < 2 * core:
        raise ValueError("The ion spheres require nonoverlapping cores.")
    single = [_cell_potential(r, core, cell, charge, profile) for r in (0, core, cell)]
    # Three distinct fcc sites cannot approach a common point within d/sqrt(3).
    # Each site in a double overlap is at r >= d-cell. Replace its finite
    # nucleus by a point charge to lower bound it; the exterior lower bound
    # increases monotonically to zero. For the upper bound include all extrema.
    inner = d - cell
    lower_tail = charge * (-1 / inner + (3 - (inner / cell)**2) / (2 * cell))
    upper_tail = max(0.0, _cell_potential(inner, core, cell, charge, profile))
    return min(*single, 2 * lower_tail), max(*single, 2 * upper_tail)


def _ws_edge(core, d, charge, profile, upper, tolerance=2e-9):
    """First nodeless kappa=-1 root with reflecting or nodal cell boundary."""
    cell = _FCC_CELL_RADIUS * d
    potential = lambda r: _cell_potential(r, core, cell, charge, profile)
    v_min = min(potential(0), potential(core), 0.0)
    # Match inside the classically important region to avoid unstable outward
    # shooting in the forbidden outer tail of a tightly localized state.
    match = core * (0.45 if profile == "ball" else 0.9)
    origin = 1e-6
    def mismatch(energy):
        def ode(r, theta):
            return [-math.sin(2 * theta[0]) / r + math.cos(2 * theta[0]) - energy + potential(r)]
        def propagate(left, right, angle):
            return solve_ivp(ode, (left, right), [angle], rtol=tolerance,
                             atol=tolerance * 0.03, method="DOP853").y[0, -1]
        inside = propagate(origin, match, (1 + potential(0) - energy) * origin / 3)
        outside = propagate(cell, core, -math.pi / 2 if upper else 0.0)
        return inside - propagate(core, match, outside)
    # For a free Neumann cell the lower edge equals one, and the nodal
    # upper edge has momentum pi/cell. The min/max potential brackets follow
    # by monotonicity of the no-node phase in E and in the potential.
    free = math.hypot(1.0, math.pi / cell) if upper else 1.0
    v_max = max(potential(0), potential(core), 0.0)
    return brentq(mismatch, free + v_min - 1e-8, free + v_max + 1e-8, xtol=2e-11)


def crystal_diving_results(with_bloch=True, with_frozen=True):
    """Frozen compensating charge model, with an all-k exclusion through contact."""
    profiles = [("ball", 30., 1), ("shell", 18., 1), ("shell", 36., 1),
                ("ball", 60., 1), ("shell", 137., 1), ("ball", 137., 1),
                ("shell", 36., 2), ("ball", 60., 2),
                ("shell", 137., 2), ("ball", 137., 2)]
    out = []
    for profile, core, z in profiles:
        charge = z * _BAND_ALPHA
        density_factor = math.sqrt(2) * (11500.0 * z) * 1.7826619216e-24
        rows = []
        for ratio in (2., 2.25, 2.5, 3., 4., 6., 8.):
            d = core * ratio
            bounds = _fcc_field_bounds(d, core, charge, profile)
            edges = [_ws_flux_edge(core, d, charge, profile, upper, 320) for upper in (False, True)]
            coarser = [_ws_flux_edge(core, d, charge, profile, upper, 160) for upper in (False, True)]
            if edges[0] > edges[1] + 1e-8:
                raise ArithmeticError("Cell edge order failed.")
            rows.append(dict(d_over_R=ratio, number_density_fm3=math.sqrt(2)/(d*0.1973269804/1500)**3,
                             constituent_mass_density_g_cm3=density_factor/(d*0.1973269804e-13/1500)**3,
                             fcc_potential_bounds_m1=list(bounds), fcc_matter_edge_lower_bound_m1=1+bounds[0],
                             fcc_branch_gap_lower_bound_m1=2+bounds[0]-bounds[1],
                             radial_refinement_change_m1=max(abs(a-b) for a,b in zip(edges, coarser)),
                             sphere_neumann_edge_m1=edges[0], sphere_dirichlet_edge_m1=edges[1],
                             sphere_width_GeV=max(0.0, edges[1]-edges[0])*1500))
        # Uniform bound for every d>=2R. For L>=3R/2 there are no positive wells.
        # For 2cR<=L<3R/2 the shell minimum is >=-4g/(27R), every double
        # overlap is >= -u*g/R, and Vmax <= max(central, twice the tail).
        c = _FCC_CELL_RADIUS
        u = 1 / (1-c) - (3 - ((1-c)/c)**2) / (2*c)
        tail_upper = max(0., -1 + (3 - ((1-c)/c)**2) / (4*c))
        compact_width = max(4/27, u) + max(0., -1 + 3/(4*c), 2*tail_upper)
        osc_factor = 1.5 if profile == "ball" else max(1.0, compact_width)
        uniform_gap = 2 - osc_factor * charge/core
        if uniform_gap <= 0:
            raise ArithmeticError("No all-density exclusion from this bound.")
        out.append(dict(profile=profile, R_over_lambda=core, Z=z,
                        frozen_1s_cloud=_frozen_atomic_cells(profile, core) if z == 1 and with_frozen else None,
                        all_nonoverlap_fcc_gap_at_least_m1=uniform_gap,
                        all_nonoverlap_matter_edge_above_vacuum_sea_by_m1=uniform_gap,
                        d_dive_fcc_over_R=None, pressure_at_dive_Pa=None,
                        upper_density_at_contact_g_cm3=rows[0]['constituent_mass_density_g_cm3'],
                        rows=rows))
    free_n, free_d = [_ws_edge(18., 36., 0., "shell", upper) for upper in (False, True)]
    check = max(abs(1-free_n), abs(free_d - math.hypot(1, math.pi/(_FCC_CELL_RADIUS*36))))
    if check > 1e-8:
        raise ArithmeticError("Free Dirac spherical cell failed its analytic check.")
    return dict(radial_shooting_crosschecks=_ws_shooting_checks(), fcc_contact_bloch_grid=_fcc_contact_check() if with_bloch else [], model="fcc array of finite spherical cores, each with a static uniform compensating cloud of equal-cell volume",
                units="hbar=c=m1=1; constituent-mass densities use 10 TeV per unit of core charge",
                potential_zero="outside each neutral site; finite crystallite of complete spherical charges",
                amplitude="test magtron added to neutral matter; exchange, correlation and surface charge rearrangement omitted",
                spherical_edges="first kappa=-1 matter roots with F(L)=0 and G(L)=0 by radial finite-volume Dirac Schur complement",
                periodic_bounds="all fcc Bloch momenta and bands, independent of the spherical edge approximation",
                domain="d >= 2 R_N; no crossing in this model before rigid cores touch",
                free_cell_max_error_m1=check, profiles=out)

def _fcc_plane_wave_edge(core, ratio, charge, profile, grid, k_fraction):
    """Lowest positive-branch eigenvalue via the Dirac Schur complement on a primitive fcc grid."""
    from itertools import product
    from scipy.sparse.linalg import LinearOperator, eigsh
    distance = core * ratio
    lattice = distance / math.sqrt(2) * (np.ones((3, 3)) - np.eye(3))
    reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    coords = (np.arange(grid) - grid // 2) / grid
    frac = np.stack(np.meshgrid(coords, coords, coords, indexing="ij"), axis=-1)
    v = np.zeros((grid, grid, grid))
    cell = _FCC_CELL_RADIUS * distance
    # In centered primitive coordinates a Cartesian site less than L from a
    # point has fractional difference <=sqrt(3/2)*L/d <1 (dual basis norm).
    for center in product((-1, 0, 1), repeat=3):
        radii = np.linalg.norm((frac - center) @ lattice, axis=-1)
        inside = radii < cell
        r = radii[inside]
        inv_r = 1 / np.maximum(r, core)
        if profile == "ball":
            inv_r = np.where(r < core, (3 - (r/core)**2)/(2*core), inv_r)
        v[inside] += charge * ((3-(r/cell)**2)/(2*cell) - inv_r)
    grid_k = np.fft.fftfreq(grid) * grid
    freq = np.stack(np.meshgrid(grid_k, grid_k, grid_k, indexing="ij"), axis=-1)
    p = (freq + np.asarray(k_fraction)) @ reciprocal
    transverse = p[..., 0] + 1j * p[..., 1]
    pz = p[..., 2]
    shape = (2, grid, grid, grid)
    axes = (-3, -2, -1)

    def sigma_p(kspin):
        return np.stack([pz*kspin[0] + transverse.conj()*kspin[1],
                         transverse*kspin[0] - pz*kspin[1]])

    def fft(spin):
        return np.fft.fftn(spin, axes=axes, norm="ortho")

    def ifft(kspin):
        return np.fft.ifftn(kspin, axes=axes, norm="ortho")

    # By bounded perturbation the matter branch lies above 1+min(V).
    # E+1-V stays positive throughout the analytic band bracket.
    energy = 1 + v.min()
    initial = np.zeros(shape, complex)
    initial[0] = 1 / grid**1.5
    for _ in range(12):
        inv = 1 / (energy + 1 - v)
        if inv.min() <= 0:
            raise ValueError("Cell too deep for this gap Schur complement.")
        def apply(vec):
            spin = vec.reshape(shape)
            lower = ifft(sigma_p(fft(spin))) * inv
            return ((1+v)*spin + ifft(sigma_p(fft(lower)))).ravel()
        n = initial.size
        op = LinearOperator((n, n), matvec=apply, dtype=complex)
        values, states = eigsh(op, k=1, which="SA", v0=initial.ravel(), tol=4e-9)
        initial = states[:, 0].reshape(shape)
        residual = float(values[0] - energy)
        if abs(residual) < 2e-9:
            return float(energy)
        # Hellmann-Feynman derivative d lambda / dE = -||lower||^2.
        lower = ifft(sigma_p(fft(initial))) * inv
        energy += residual / (1+np.vdot(lower, lower).real)
    raise ArithmeticError("Bloch-band Schur root failed to converge.")


def _fcc_contact_check():
    # Irreducible fcc points in primitive reciprocal coordinates.
    points = {"Gamma": (0.,0.,0.), "X": (0.5,0.,0.5), "L": (0.5,0.5,0.5)}
    rows = []
    for profile, core in (("shell",18.), ("shell",36.), ("ball",60.)):
        for grid in (15, 23, 31):
            values = {name: _fcc_plane_wave_edge(core, 2., _BAND_ALPHA, profile, grid, k)
                      for name, k in points.items()}
            rows.append(dict(profile=profile, R_over_lambda=core, d_over_R=2.,
                             primitive_grid=grid, positive_band_m1=values))
    return rows

def _frozen_atomic_cells(profile, core):
    """Replace the uniform cloud by the occupied isolated 1s Dirac density (Z=1)."""
    from dirac_salpeter import prufer_mismatch, reconstruct_moments
    from scipy.integrate import cumulative_trapezoid

    g = _BAND_ALPHA
    atomic_energy = brentq(lambda e: prufer_mismatch(e, -1, core, g, profile),
                           -1., .9999, xtol=2e-12)
    support, weights, _, _, _, _ = reconstruct_moments(atomic_energy, -1, core, g, profile)
    result = []
    for ratio in (2., 3., 8.):
        d = ratio * core
        cell = d * _FCC_CELL_RADIUS
        r = np.unique(np.concatenate(([0., core, d-cell, cell], support[support < cell],
                                      np.linspace(0., cell, 1501))))
        p = np.interp(r, support, weights, left=0., right=0.)
        q = cumulative_trapezoid(p, r, initial=0.)
        retained = q[-1]
        inv_rp = np.divide(p, r, out=np.zeros_like(r), where=(r>0))
        exterior = -cumulative_trapezoid(inv_rp[::-1], r[::-1], initial=0.)[::-1]
        hartree = g * (exterior + np.divide(q, r, out=np.zeros_like(r), where=(r>0))) / retained
        nuc = -g / np.maximum(r, core)
        if profile == "ball":
            interior = r < core
            nuc[interior] = -g * (3 - (r[interior]/core)**2) / (2*core)
        v = hartree + nuc
        tail = v[r>=d-cell]
        vmin = min(v.min(), 2*tail.min(), 0.)
        vmax = max(v.max(), 2*tail.max(), 0.)
        def ode(x, theta):
            return [-math.sin(2*theta[0])/x + math.cos(2*theta[0]) + 1 + np.interp(x,r,v)]
        offset = 1e-6
        sol = solve_ivp(ode, (offset,cell), [(2+v[0])*offset/3],
                        rtol=5e-9, atol=2e-10, method="DOP853")
        if not sol.success:
            raise ArithmeticError(sol.message)
        result.append(dict(d_over_R=ratio, isolated_1s_energy_m1=atomic_energy,
                           retained_1s_probability=min(1.,float(retained)),
                           sampled_fcc_field_enclosure_m1=[float(vmin),float(vmax)],
                           sufficient_gap_estimate_m1=max(0., 2.+vmin-vmax),
                           threshold_phase_over_pi=float(sol.y[0,-1]/np.pi)))
    return result

def _ws_flux_edge(core, d, charge, profile, upper, cells_per_radius):
    """Independent finite-volume s-wave Schur complement, including half-cell nodal flux."""
    from scipy.linalg import eigh_tridiagonal
    cell = _FCC_CELL_RADIUS * d
    n = math.ceil(cell/core*cells_per_radius)
    faces = np.linspace(0., cell, n+1)
    h = faces[1]
    centers = faces[:-1]+h/2
    weights = np.diff(faces**3)/3
    v = np.array([_cell_potential(r, core, cell, charge, profile) for r in centers])
    vf = np.array([_cell_potential(r, core, cell, charge, profile) for r in faces])
    def mismatch(energy):
        flux = faces**2 / ((energy+1-vf)*h)
        flux[-1] *= 2 if upper else 0
        diagonal = (1+v) + (flux[1:]+flux[:-1])/weights
        off_diagonal = -flux[1:-1] / np.sqrt(weights[1:]*weights[:-1])
        value = eigh_tridiagonal(diagonal, off_diagonal, select="i", select_range=(0,0),
                                 eigvals_only=True)[0]
        return value - energy
    free = math.hypot(1,math.pi/cell) if upper else 1.
    return brentq(mismatch, free+v.min()-1e-5, free+v.max()+1e-5, xtol=2e-11)

def _ws_shooting_checks():
    rows = []
    for profile, core, ratio in (("shell", 18., 2.), ("ball", 60., 2.), ("shell", 137., 3.)):
        for upper in (False, True):
            d = ratio*core
            dr = _ws_edge(core, d, _BAND_ALPHA, profile, upper)
            fv = _ws_flux_edge(core, d, _BAND_ALPHA, profile, upper, 320)
            if abs(dr-fv) > 3e-5:
                raise ArithmeticError("Independent radial Dirac energies disagree.")
            rows.append(dict(profile=profile,R_over_lambda=core,d_over_R=ratio,
                             boundary="Dirichlet" if upper else "Neumann",
                             prufer_energy_m1=dr, finite_volume_energy_m1=fv))
    return rows
# Closed-shell charge-two atoms in the spin-independent Salpeter-Coulomb model.
# The light mass, Compton wavelength and rest energy are one.
from functools import lru_cache
import math
import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigsh
from scipy.special import roots_legendre
from pyscf import ao2mo, fci, gto

_CS_G = 137.035999084 / 4
_CS_MASS = 1500.


def _cs_basis(radius, quality):
    # Even-tempered radial scales in units of the core radius. Each entry is
    # a whole spherical harmonic manifold, including all its polarizations.
    exponents = [
        [.35, 1., 2.8, 7.84, 21.952],
        [.60, 1.68, 4.704, 13.1712],
        [.85, 2.38, 6.664],
        [1.3, 3.64],
        [1.7, 4.76],
    ]
    limits = ([4, 3, 2], [5, 4, 3, 2], [5, 4, 3, 2, 2])[quality]
    return [[ell, [value / radius**2, 1.]]
            for ell, count in enumerate(limits) for value in exponents[ell][:count]]


def _cs_molecule(radius, distance, quality):
    z = [0.] if distance is None else [-distance / 2, distance / 2]
    return gto.M(atom=[('He', (0, 0, a)) for a in z], unit='Bohr',
                 basis={'He': _cs_basis(radius, quality)}, spin=0,
                 symmetry='D2h', verbose=0, max_memory=1500)


def _cs_one_body(mol, radius, shape, radial_order=36, return_centers=False):
    # Spinless relativistic kinetic energy, spectral restriction of p^2.
    overlap = mol.intor_symmetric('int1e_ovlp')
    kinetic, c = linalg.eigh(mol.intor_symmetric('int1e_kin'), overlap)
    sc = overlap @ c
    t = (sc * (2*kinetic / (1 + np.sqrt(1 + 2*kinetic)))) @ sc.T
    # Replace the point field inside each charged core. The correction below
    # integrates only its compact support, split exactly at the radial kink.
    correction = np.zeros_like(t)
    nodes, weights = roots_legendre(radial_order)
    radial = radius * (nodes + 1) / 2
    radial_weights = radius * weights / 2
    cosines, angular_w = roots_legendre(2*radial_order)
    ellmax = max(mol.bas_angular(i) for i in range(mol.nbas))
    az = 2 * np.pi * np.arange(4 * ellmax + 4) / (4 * ellmax + 4)
    ca, sa = np.cos(az), np.sin(az)
    sn = np.sqrt(1 - cosines**2)
    direction = np.stack(np.broadcast_arrays(sn[:, None]*ca, sn[:, None]*sa,
                                               cosines[:, None]), axis=-1).reshape(-1, 3)
    omega_weights = np.repeat(angular_w, len(az))*2*np.pi/len(az)
    field = np.ones_like(radial) if shape == 'shell' else (3 - (radial/radius)**2)/2
    rweight = radial**2 * radial_weights * (1/radial - field/radius)
    centers = []
    for xyz in mol.atom_coords():
        correction.fill(0.)
        for r, w in zip(radial, rweight):
            ao = mol.eval_gto('GTOval_sph', xyz + r * direction)
            correction += (w*2*_CS_G) * ((ao.T*omega_weights) @ ao)
        with mol.with_rinv_origin(xyz):
            centers.append(correction - (2*_CS_G)*mol.intor_symmetric('int1e_rinv'))
    return (t, centers) if return_centers else t + sum(centers)


def _cs_lanczos(action, vector, nstep):
    # Gauss quadrature of the dipole spectral measure. Reorthogonalization
    # keeps the lowest excitation from appearing twice in the quadrature.
    history, diagonal, links = [], [], []
    norm = np.linalg.norm(vector)
    v, previous, beta = vector / norm, 0., 0.
    for index in range(nstep):
        z = action(v) - beta*previous
        a = np.dot(v, z)
        z -= a*v
        for q in history:
            z -= np.dot(q, z)*q
        diagonal.append(a)
        history.append(v)
        beta = np.linalg.norm(z)
        if beta < 1e-13 or index + 1 == nstep:
            break
        links.append(beta)
        previous, v = v, z/beta
    e, u = linalg.eigh_tridiagonal(diagonal, links)
    return e, norm**2 * u[0]**2


@lru_cache(maxsize=12)
def _cs_atom(radius, shape, quality):
    mol = _cs_molecule(radius, None, quality)
    s = mol.intor_symmetric('int1e_ovlp')
    h = _cs_one_body(mol, radius, shape)
    eps, c = linalg.eigh(h, s)
    n = len(eps)
    eri = ao2mo.restore(1, ao2mo.kernel(mol,c), n)
    interaction = np.ascontiguousarray(eri.transpose(0,2,1,3)).reshape(n*n,n*n)*_CS_G
    sums = (eps[:,None]+eps[None,:]).ravel()
    def action(v):
        return sums*v + interaction @ v
    v0 = np.zeros(n*n)
    v0[0] = 1.
    eigen, gs = eigsh(LinearOperator((n*n,n*n), matvec=action), k=1, which='SA',
                      v0=v0, tol=5e-13, maxiter=4000)
    en = eigen[0]
    ci = gs[:,0].reshape(n,n)
    dipole = c.T @ mol.intor_symmetric('int1e_r', comp=3)[2] @ c
    rhs = (dipole @ ci + ci @ dipole).ravel()
    rhs -= np.dot(rhs, gs[:,0])*gs[:,0]
    def response(steps):
        e, w = _cs_lanczos(lambda v: action(v)-en*v, rhs, steps)
        mask = w > 1e-13 * w.sum()
        e, w = e[mask], w[mask]
        if e.min() <= 0:
            raise ArithmeticError('unphysical dipole excitation')
        alpha = 2*_CS_G*np.sum(w/e)
        c6 = 6*_CS_G**2 * np.sum(w[:,None]*w[None,:]/(e[:,None]+e[None,:]))
        return alpha/radius**3, c6*_CS_MASS/radius**6
    a, c6 = response(90)
    a45, c645 = response(45)
    # Diagonalize the atomic density by l and m to keep complete angular
    # multiplets in the contracted dimer space, including degenerate p,d,f.
    density = 2*(c @ ci @ ci.T @ c.T)
    scf_density = s @ density @ s
    blocks = []
    offset = mol.ao_loc_nr()
    for ell in range(max(mol.bas_angular(i) for i in range(mol.nbas)) + 1):
        starts = np.array([offset[i] for i in range(mol.nbas) if mol.bas_angular(i)==ell])
        radial = np.ix_(starts, starts)
        # Rotational averaging removes the arbitrary member at roundoff.
        avg = sum(scf_density[np.ix_(starts+m, starts+m)] for m in range(2*ell+1))/(2*ell+1)
        occ, coef = linalg.eigh(avg, s[radial])
        blocks.append((starts, coef[:,::-1], occ[::-1]))
    obs = dict(radius=radius, profile=shape, Z_m=2, n_orbitals=n, energy_without_rest_over_m1=en,
               mass_atom_GeV=20_000 + (2+en)*_CS_MASS,
               alpha_R3=a, C6_GeV_R6=c6, alpha_R3_45_nodes=a45, C6_GeV_R6_45_nodes=c645)
    return obs, blocks


def _cs_two_particle_singlet(h, eri):
    """Ground pair energy in the complete symmetric spatial tensor space."""
    n=len(h)
    v=ao2mo.restore(1,eri,n).transpose(0,2,1,3).reshape(n*n,n*n)
    unprojected=v + np.kron(np.eye(n),h) + np.kron(h,np.eye(n))
    i,j=np.triu_indices(n)
    ij,ji=i*n+j,j*n+i
    norm=np.sqrt(1.+(i==j))
    sym=(unprojected[np.ix_(ij,ij)] + unprojected[np.ix_(ij,ji)])/(norm[:,None]*norm)
    return linalg.eigh(sym,subset_by_index=[0,0],eigvals_only=True)[0]


@lru_cache(maxsize=128)
def _cs_contracted_energy(radius, shape, distance, quality, limits, reference_only=False):
    obs, blocks = _cs_atom(radius, shape, quality)
    primitive = _cs_basis(radius, quality)
    basis = []
    for ell, (_, coeff, _) in enumerate(blocks[:len(limits)]):
        exps = [row[1][0] for row in primitive if row[0] == ell]
        # PySCF input order matches its shell ordering for singly primitive
        # shells of a common l. Rebuild the natural orbitals as contractions
        # before integral evaluation to avoid a four-index primitive transform.
        count = min(limits[ell], coeff.shape[1])
        basis.append([ell, *[[exp, *v[:count]] for exp,v in zip(exps,coeff)]])
    z = [0.] if distance is None else [-distance/2, distance/2]
    mol = gto.M(atom=[('He',(0.,0.,a)) for a in z], basis={'He':basis}, unit='Bohr',
                symmetry='D2h', verbose=0, max_memory=1500)
    s = mol.intor_symmetric('int1e_ovlp')
    t, centers = _cs_one_body(mol, radius, shape, return_centers=True)
    h = t + sum(centers)
    vectors, sym = [], []
    for ir, so in zip(mol.irrep_id, mol.symm_orb):
        _, v = linalg.eigh(so.T @ h @ so, so.T @ s @ so)
        vectors.append(so @ v)
        sym.extend([ir] * len(v))
    c = np.column_stack(vectors)
    n = len(sym)
    h = c.T @ h @ c
    eri = ao2mo.kernel(mol,c)*_CS_G
    ref = _cs_two_particle_singlet(c.T @ (t+centers[0]) @ c,eri)
    if distance is None or reference_only:
        return ref, n, ref, 0.
    cisolver=fci.direct_spin0_symm.FCISolver(mol)
    cisolver.orbsym=np.array(sym)
    cisolver.wfnsym=0
    cisolver.max_cycle=350
    cisolver.max_space=36
    cisolver.pspace_size=300
    cisolver.conv_tol=2e-11
    ndet=n*(n-1)//2
    guess=np.random.default_rng(382104).normal(size=(ndet,ndet))
    guess+=guess.T.copy()
    # A full-support seed reaches states orthogonal to a closed-shell
    # determinant. Atom-only Davidson can otherwise lock on an excited Ag root.
    guess/=np.linalg.norm(guess)
    en, ci = cisolver.kernel(h,eri,n,(2,2),ci0=guess,tol=2e-11)
    if not cisolver.converged:
        raise ArithmeticError('charge-two singlet dimer failed to converge')
    ss = fci.spin_op.spin_square0(ci, n, (mol.natm,mol.natm))[0]
    if ss > 1e-6:
        # Even spin-adaptation can also contain S=2 for four fermions.
        fci.addons.fix_spin_(cisolver, shift=0.5, ss=0)
        en, ci = cisolver.kernel(h,eri,n,(2,2),ci0=guess,tol=2e-11)
        ss = fci.spin_op.spin_square0(ci, n, (mol.natm,mol.natm))[0]
        if ss>1e-6 or not cisolver.converged:
            raise ArithmeticError('unable to isolate charge-two singlet')
    return en + 4*_CS_G/distance, n, ref, ss


def closed_shell_atom_response(radius=137, shape='ball', quality=2):
    """Correlated, spin-independent two-body polarizability and Casimir–Polder C6."""
    if radius <= 0 or shape not in ('ball','shell') or quality not in (0,1,2):
        raise ValueError('invalid radius, core shape or basis quality')
    return dict(_cs_atom(radius,shape,quality)[0])


def closed_shell_pair_curve(radius=137, shape='ball', quality=1, rank=0,
                            spacings=(2,2.1,2.25,2.5,3,4,6,8)):
    """Four fermions in a symmetric finite-core Coulomb natural-orbital basis."""
    if not 0 <= rank <= 3 or quality not in (0,1,2) or radius <= 0 or shape not in ('ball','shell'):
        raise ValueError('invalid core or Gaussian basis')
    spacings = tuple(spacings)
    if any(not np.isfinite(x) or x < 2 for x in spacings):
        raise ValueError('rigid dimer requires finite spacings at or beyond contact')
    limits = ((2,1,1), (2,2,1), (2,1,1,1), (2,2,2,1))[rank]
    eat, na, _, _ = _cs_contracted_energy(radius, shape, None, quality, limits)
    curve = []
    for r in spacings:
        energy, nd, ref, ss = _cs_contracted_energy(radius, shape, radius*r, quality, limits)
        curve.append(dict(d_over_R=r, U_singlet_GeV=(energy-2*ref)*_CS_MASS,
                          U_raw_GeV=(energy-2*eat)*_CS_MASS,
                          bsse_per_atom_GeV=(eat-ref)*_CS_MASS,
                          n_spatial_orbitals=nd, spin_squared=ss))
    return dict(**closed_shell_atom_response(radius,shape,quality), radial_basis_quality=quality,
                active_radial_multiplets_by_l=limits, n_active_atomic_orbitals=na,
                active_atom_E_without_rest_over_m1=eat, curve=curve)

# Coupled spherical harmonics resolve angular correlation in the isolated
# two-particle atom. Fields and dipole transitions use the same basis.
from scipy.special import eval_legendre, sph_harm_y
from math import factorial


@lru_cache(maxsize=None)
def _cs_clebsch(l, m, k, n, L, M):
    if M != m+n or abs(m)>l or abs(n)>k or not abs(l-k)<=L<=l+k:
        return 0.
    # Integer Racah sum, small l; factorials in the summand are exact.
    f = factorial
    norm = math.sqrt((2*L+1)*f(L+l-k)*f(L-l+k)*f(l+k-L)/f(l+k+L+1)
                     *f(L+M)*f(L-M)*f(l-m)*f(l+m)*f(k-n)*f(k+n))
    lo, hi = max(0, k-L-m, l+n-L), min(l+k-L, l-m, k+n)
    return norm*sum((-1)**t/(f(t)*f(l+k-L-t)*f(l-m-t)*f(k+n-t)*
                          f(L-k+m+t)*f(L-l-n+t)) for t in range(lo,hi+1))


def _cs_channels(lmax, L):
    return [(l,k) for l in range(lmax+1) for k in range(lmax+1)
            if abs(l-k)<=L<=l+k and (l+k)%2 == L%2]


def _cs_angular_coulomb(channels, L):
    # Integrate over orientation of the triangle (r1,r2,r12). After SO(3)
    # averaging each magnetic component gives the same scalar integral.
    lmax = max(max(channel) for channel in channels)
    x, w = roots_legendre(2*lmax+4)
    a = []
    for M in range(-L,L+1):
        a.append(np.stack([np.sqrt((2*l+1)/(4*np.pi))*_cs_clebsch(l,0,k,M,L,M)
                            *sph_harm_y(k,M,np.arccos(x),0.).real
                            if k>=abs(M) else np.zeros_like(x) for l,k in channels]))
    a=np.array(a)
    operators=[]
    for degree in range(2*lmax+1):
        ww = w * eval_legendre(degree, x) * (8*np.pi**2/(2*L+1))
        operators.append(np.einsum('Mia,a,Mja->ij',a,ww,a))
    if np.max(abs(operators[0]-np.eye(len(channels))))>3e-11:
        raise ArithmeticError('coupled spherical harmonics normalization')
    return np.array(operators)


def _cs_radial_operator(radius, shape, intervals, lmax, L, box):
    channels=_cs_channels(lmax,L)
    r=np.arange(1,intervals)*radius*box/intervals
    step=radius*box/intervals
    kinetic=[]
    for l in range(lmax+1):
        eig,c=linalg.eigh_tridiagonal(2/step**2 + l*(l+1)/r**2,
                                      -np.ones(len(r)-1)/step**2)
        kinetic.append((c*(eig/(1+np.sqrt(1+eig))))@c.T)
    v = -2*_CS_G/np.maximum(r,radius)
    if shape=='ball':
        v = np.where(r<radius,-_CS_G/radius*(3-(r/radius)**2),v)
    ratios=np.minimum.outer(r,r)/np.maximum.outer(r,r)
    pk=_CS_G/np.maximum.outer(r,r)
    angular = _cs_angular_coulomb(channels,L)
    # Precompute each potential block on the two radial coordinates.
    mat = np.zeros((len(r),len(r),len(channels),len(channels)))
    for op in angular:
        mat += pk[:,:,None,None] * op
        pk=pk*ratios
    mat += (v[:,None]+v[None,:])[:,:,None,None]*np.eye(len(channels))
    def action(vec):
        u=vec.reshape(len(r),len(r),len(channels))
        y=(mat @ u[...,None])[...,0]
        for i,(a,b) in enumerate(channels):
            cc=np.ascontiguousarray(u[:,:,i])
            y[:,:,i] += kinetic[a]@cc + cc@kinetic[b]
        return y.ravel()
    return r, channels, action


def _cs_dipole_transition(ch_g, ch_p):
    coeff=np.zeros((2,len(ch_p),len(ch_g)))
    for i,(k,h) in enumerate(ch_p):
        for j,(l,s) in enumerate(ch_g):
            for m in range(-l,l+1):
                cc=_cs_clebsch(l,m,s,-m,0,0)*_cs_clebsch(k,m,h,-m,1,0)
                for particle,(upper,lower,fix) in enumerate(((k,l,h==s),(h,s,k==l))):
                    n=max(upper,lower)
                    if fix and abs(upper-lower)==1 and n>=abs(m):
                        coeff[particle,i,j] += cc*np.sqrt((n**2-m*m)/(4*n**2-1))
    return coeff


def closed_shell_radial_response(radius,shape,lmax=10,intervals=48,box=2.,lanczos_steps=110):
    """Static dipole response and nonretarded C6 in correlated L=0,1 sectors."""
    if radius <= 0 or shape not in ('ball','shell') or lmax < 1 or intervals < 8 or box <= 1. or lanczos_steps < 4:
        raise ValueError('invalid spherical core, radial box, or angular grid')
    r, ch_g, H0 = _cs_radial_operator(radius,shape,intervals,lmax,0,box)
    # The spin-singlet 1S ground state is even under exchange.
    trial=np.zeros((len(r),len(r),len(ch_g)))
    center=0.5 if shape=='ball' else 0.9
    radial=np.exp(-((r/radius-center)/.18)**2)
    trial[:,:,0]=radial[:,None]*radial
    ev, vec = eigsh(LinearOperator((trial.size,)*2, matvec=H0), k=1, which='SA',
                    v0=trial.ravel(), tol=2e-11, maxiter=4000)
    gs=vec[:,0].reshape(trial.shape)
    en=ev[0]
    resid=np.linalg.norm(H0(gs.ravel())-en*gs.ravel())
    del H0
    _, ch_p, H1 = _cs_radial_operator(radius,shape,intervals,lmax,1,box)
    z1,z2=_cs_dipole_transition(ch_g,ch_p)
    rhs=(r[:,None,None]*(gs @ z1.T)+r[None,:,None]*(gs @ z2.T)).ravel()
    def spectrum(steps):
        e,w = _cs_lanczos(lambda v:H1(v)-en*v,rhs,steps)
        mask=w>1e-13*w.sum()
        e,w=e[mask],w[mask]
        if e.min()<=0: raise ArithmeticError('negative dipole-active gap')
        return (2*_CS_G*np.sum(w/e)/radius**3,
                6*_CS_G**2*_CS_MASS*np.sum(w[:,None]*w[None,:]/(e[:,None]+e[None,:]))/radius**6,
                float(w@e), _CS_MASS*np.sum(w/e)/np.sum(w/e**2))
    a,c6,fsum,bright=spectrum(lanczos_steps)
    a2,c62,_,_=spectrum(lanczos_steps//2)
    return dict(radius=radius,profile=shape,Z_m=2,mass_atom_GeV=20_000+_CS_MASS*(2+en),
                alpha_R3=a,C6_GeV_R6=c6,alpha_R3_half_iterations=a2,C6_GeV_R6_half_iterations=c62,
                energy_without_rest_over_m1=en,energy_residual=resid,energy_weighted_z_strength=fsum, bright_gap_GeV=bright,
                probability_radial_nodes_strictly_outside_one_core=np.sum(gs[r>radius,:,:]**2),radial_intervals=intervals,
                box_over_R=box,lmax=lmax,lanczos_steps=lanczos_steps)

def _cs_collect_profiles(atom_grids, dimer_grids):
    profiles={}
    for profile in ('ball','shell'):
        atom = atom_grids[profile + '_R137']
        dims = dimer_grids[profile]
        if not dims:
            continue
        coarse=dims['spd']
        profiles[profile+'_R137_Z2'] = {
            **{k:atom[-1][k] for k in ('radius','Z_m','profile','mass_atom_GeV','alpha_R3','C6_GeV_R6','bright_gap_GeV') if k in atom[-1]},
            'curve':coarse['curve'], 'radial_multiplets_by_l':coarse['active_radial_multiplets_by_l'],
            'dimer_basis_checks':{k:v['curve'] for k,v in dims.items() if k!='spd'},
            'atom_response_method':'Coupled L=0,1 spherical harmonics; direct radial Salpeter kinetic and the interacting dipole spectral measure.',
            'two_body_curve_method':'Antisymmetric four-fermion 1Ag finite-orbital-space FCI; ghost counterpoise. Shape dependence and independent atomic C6 quantify truncation.',
        }
    return {
        'hamiltonian':'Spin-independent Salpeter-Coulomb with rigid finite nuclei, point light fermions, 1.5 TeV light mass and 20 TeV core mass. Both particles in an atom share a correlated spin singlet.',
        'subcritical_domain':'The R137 pair obeys ||V_core-pair||_infinity <= 2 Z alpha/R for a shell and <= 3 Z alpha/R for a ball; both bounds are below 2 light rest masses. These pair fields cannot dive.',
        'radial_atom_grids':atom_grids,'profiles':profiles,
        'harmonic_ball_reference': {
            'radius':137,'alpha_R3':1.,
            'C6_GeV_R6':0.75*_CS_MASS*np.sqrt(2*_CS_G/137**3),
            'conditions':'Quadratic kinetic energy, uniform-ball quadratic interior extended to all radii. Static response is exact also for a translation-invariant relativistic kinetic energy in this globally quadratic trap.',
        },
    }


def closed_shell_results():
    """Charge-two data used for the conditional lattice calculation."""
    atom_grids={}
    dimer_grids={}
    for shape, radii in [('ball',(60,137)),('shell',(36,137))]:
        for radius in radii:
            atom_grids[shape+'_R'+str(radius)]=[
                closed_shell_radial_response(radius,shape,l,n)
                for l,n in ((4,28),(7,40),(10,48),(13,64),(15,80))]
        dimer_grids[shape]={
           'spd':closed_shell_pair_curve(137,shape,1,0,(2,2.05,2.1,2.2,2.35,2.5,2.75,3,3.5,4,5,6,8)),
           'spd_extra_p':closed_shell_pair_curve(137,shape,1,1,(2,2.2,2.5,3,4)),
           'spdf':closed_shell_pair_curve(137,shape,1,2,(2,2.2,2.5,3,4)),
        }
    return _cs_collect_profiles(atom_grids,dimer_grids)


def screened_neutral_dimer(profile, radius, separation, basis_level=1, spectator_fraction=0.5):
    """Full neutral Dirac–Coulomb CI in a specified subcritical Furry projector.

    The auxiliary field (1-f)*V uses a compensating charge of f per core
    with the same spatial density as that core. At f=1/2 its total charge
    is one spectator magtron. f=1 gives the free Dirac projector. The
    compensator enters only the projector. The Hamiltonian and its atomic
    dissociation reference contain the full source charge.
    """
    if profile not in ("ball", "shell") or radius <= 0 or separation < 2:
        raise ValueError("Expected positive radius and nonoverlapping ball or shell cores")
    if not 0 <= spectator_fraction <= 1:
        raise ValueError("spectator_fraction must lie in [0,1]")

    depth_factor = 1.5 if profile == "ball" else 1.
    if 2 * (1-spectator_fraction) * depth_factor * 34.259 / radius >= 2.:
        raise ValueError("Requested projector lies outside the analytic subcritical domain")

    mol, auxiliary = _mag_molecule(profile, radius, separation, basis_level)
    m, parity = _mag_spin_labels(mol)
    s, p2 = (mol.intor(i).real for i in ("int1e_ovlp_spinor", "int1e_spsp_spinor"))
    a, b = [_mag_core(mol, pos, profile, m) for pos in mol.atom_coords()[:2]]
    scale = 34.259 / radius
    f = spectator_fraction

    def physical_channels(v, w, two_centers):
        ref = _mag_project(mol, (s, p2, (1-f)*v, (1-f)*w, 1/radius),
                           m, parity, two_centers)
        edge = min(float(c.energy[0]) for c in ref.values())
        if edge <= -1:
            raise ValueError("Reference projector has a diving branch")
        # Rediagonalize P H_phys P. Only the potential difference between
        # H_phys and H_ref is absent from the stored reference eigenvalues.
        for (mj, eta), c in ref.items():
            if mj < 0:
                continue
            ix = np.ix_(c.ao, c.ao)
            h = np.diag(c.energy) + f * (c.large.T @ v[ix] @ c.large
                                          + c.small.T @ w[ix] @ c.small)
            energies, rotation = eigh(h)
            for partner in (c, ref[-mj, eta]):
                partner.energy = energies
                partner.large = partner.large @ rotation
                partner.small = partner.small @ rotation
        return ref, edge

    atomic, atomic_edge = physical_channels(scale*a[0], scale*a[1], False)
    ea = min(float(c.energy[0]) for c in atomic.values())
    dimer, dimer_edge = physical_channels(scale*(a[0]+b[0]), scale*(a[1]+b[1]), True)
    factors = _mag_fit(mol, auxiliary, dimer)
    row = dict(profile=profile, R=radius, d_over_R=separation, basis_level=basis_level,
               spectator_fraction=f, eps_reference_atom_over_m1=atomic_edge,
               eps_reference_dimer_over_m1=dimer_edge, eps_atom_counterpoise_over_m1=ea,
               n_positive_spinors=mol.nao_2c())
    for p, name in [(1, "singlet"), (-1, "triplet")]:
        energy, dim = _mag_ci(dimer, factors, p, scale)
        row["U_" + name + "_GeV"] = float((energy - 2*ea + scale/separation) * 1500)
        row["determinants_Omega0_" + ("g" if p == 1 else "u")] = dim
    return row


def screened_neutral_curves():
    rows = []
    for profile, radius, grid in (("shell", 18, (2, 2.25, 2.5, 3, 4, 6, 8)),
                                  ("ball", 30, (2, 2.25, 2.5, 3, 3.5, 4, 5, 6, 8)),
                                  ("shell", 36, (2, 3))):
        for separation in grid:
            rows.append(screened_neutral_dimer(profile, radius, separation))
        for f, level in ((1., 1), (.5, 0)):
            rows.append(screened_neutral_dimer(profile, radius, 2., level, f))
    return sorted(rows, key=lambda row: (row['profile'], row['R'], row['basis_level'],
                                         row['spectator_fraction'], row['d_over_R']))


def hard_wall_binding_trace(rows, radius, field="U_singlet_GeV", heavy_mass_GeV=10000.):
    """J=0 zero-energy Birman–Schwinger trace for a hard wall and a fitted dispersion tail.

    Trace below unity excludes binding. The upper step envelope assumes that
    U lies between its sampled endpoint values on each interval; the last
    negative sample fixes the x^-6 tail for all three evaluations.
    """
    from scipy.interpolate import PchipInterpolator
    from scipy.integrate import quad

    points = sorted((float(row["d_over_R"]), float(row[field])) for row in rows
                    if row.get(field) is not None)
    if len(points) < 2:
        return None
    x, u = np.asarray(points).T
    x0, x1 = x[0], x[-1]
    if np.any(np.diff(x) <= 0) or u[-1] >= 0:
        return None
    kinetic = (1500./radius)**2 / heavy_mass_GeV
    tail = -u[-1]*(x1*x1/4 - x0*x1/5)
    upper = tail
    estimates = []
    for interpolant in (PchipInterpolator(x,u), lambda t: np.interp(t,x,u)):
        area = sum(quad(lambda t: (t-x0)*max(-float(interpolant(t)),0), a, b)[0]
                   for a,b in zip(x[:-1],x[1:]))
        estimates.append(float((area+tail)/kinetic))
    for i,(a,b) in enumerate(zip(x[:-1],x[1:])):
        upper += max(-u[i],-u[i+1],0)*((b-x0)**2 - (a-x0)**2)/2
    return dict(d_wall_over_R=float(x0), tail_start_over_R=float(x1),
                matched_xminus6_tail_trace=float(tail/kinetic),
                pchip_trace=estimates[0], linear_trace=estimates[1],
                endpoint_envelope_trace=float(upper/kinetic),
                excludes_binding_on_monotone_segments=bool(upper < kinetic))


# Periodic insulating-atom crystal in units of R_N, GeV and the nearest spacing.
from itertools import product as crystal_product
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import erfc
from scipy.interpolate import CubicSpline


def crystal_atom_response(profile, radius, p_shells=3):
    """No-pair E1 response bounds from radial Dirac states and dipole closure."""
    from dirac_salpeter import ALPHA_G, prufer_mismatch, v_vec_dimless
    m1 = 1500.
    def radial(k, n):
        def phase(e):
            return prufer_mismatch(e, k, radius, ALPHA_G, profile) + n*np.pi
        eps = brentq(phase, -1.+1.e-8, .999, xtol=1.e-11)
        # Match at the outer classical turning point for buried oscillator states.
        turn = 3.-2.*radius*(1.-eps)/ALPHA_G
        match = radius*np.sqrt(np.clip(turn, .015, 1.)) if profile == 'ball' else radius
        limit = max(radius, match) + 35./np.sqrt(1.-eps**2)
        rmin = 1.e-6
        v0 = v_vec_dimless(rmin, radius, ALPHA_G, profile)
        th0 = (np.arctan(-(eps-1.-v0)*rmin/(-2*k+1)) if k < 0 else
               np.arctan2(1., (eps+1.-v0)*rmin/(2*k+1)))
        def ode(r, y):
            c, s = np.cos(2*y[0]), np.sin(2*y[0])
            v = v_vec_dimless(r, radius, ALPHA_G, profile)
            return [k*s/r-eps+v+c, -k*c/r+s]
        def side(start, theta):
            sol = solve_ivp(ode, (start, match), (theta, 0.), method='DOP853',
                            rtol=8.e-10, atol=2.e-11, dense_output=True)
            if not sol.success:
                raise ArithmeticError(sol.message)
            return sol
        a = side(rmin, th0)
        b = side(limit, -.5*np.arccos(eps))
        sign = (-1.)**round((a.y[0,-1]-b.y[0,-1])/np.pi)
        def val(r):
            left = r <= match
            out = np.zeros((2, len(r)))
            for cut, sol, ph in ((left, a, 1.), (~left & (r <= limit), b, sign)):
                t, logamp = sol.sol(r[cut]) if np.any(cut) else ([], [])
                if np.any(cut):
                    out[:,cut] = ph*np.exp(logamp-sol.y[1,-1])*np.array([np.cos(t), np.sin(t)])
            return out
        return eps, val, limit
    e0, f0, limit0 = radial(-1, 0)
    r = np.linspace(1.e-6, limit0, 4501)
    state = f0(r)
    norm = np.trapezoid(np.sum(state**2, axis=0), r)
    state /= np.sqrt(norm)
    r2 = np.trapezoid(np.sum(state**2,axis=0)*r**2, r)
    lines = []
    for k, w in ((1,1/9),(-2,2/9)):
        for n in range(p_shells):
            e, f, limit = radial(k, n)
            rr = np.linspace(1.e-6, limit, 4501)
            p = f(rr)
            p_norm = np.trapezoid(np.sum(p**2, axis=0), rr)
            moment = np.trapezoid(np.sum(state*f(r),axis=0)*r,r)/np.sqrt(p_norm)
            lines.append((float((e-e0)*m1), float(w*moment**2)))
    weights = np.array([v for _,v in lines])
    de = np.array([v for v,_ in lines])
    # In volume units R_N^3. alpha(iu) = sum_j a_j w_j^2/(w_j^2+u^2).
    aj = 2*ALPHA_G*m1*weights/(de*radius**3)
    alpha = aj.sum()
    closure = alpha + 2*ALPHA_G*m1*max(0., r2/3-weights.sum())/(de.min()*radius**3)
    c6 = 1.5*np.sum(np.outer(aj*de,aj*de)/(de[:,None]+de))
    return dict(alpha_R3=float(alpha), alpha_closure_upper_R3=float(closure),
                effective_gap_GeV=float(4*c6/(3*alpha**2)), C6_GeV_R6=float(c6),
                rms_over_R=float(np.sqrt(r2)/radius), eps_1s=float(e0),
                lines=[dict(gap_GeV=float(g), alpha_R3=float(p)) for g,p in zip(de,aj)])


def crystal_cell(lattice):
    if lattice == 'fcc':
        return np.array([[0,1,1],[1,0,1],[1,1,0]])/np.sqrt(2), np.zeros((1,3))
    if lattice == 'bcc':
        return np.array([[-1,1,1],[1,-1,1],[1,1,-1]])/np.sqrt(3), np.zeros((1,3))
    if lattice == 'hcp':
        cell = np.array([[1.,0,0],[-.5,np.sqrt(3)/2,0],[0,0,np.sqrt(8/3)]])
        return cell, np.array([[0.,0,0],[2/3,1/3,.5]]) @ cell
    raise ValueError(lattice)


def crystal_integer_points(n):
    return np.array(list(crystal_product(range(-n,n+1), repeat=3)))


def crystal_dipoles(cell, basis, mesh, eta=2., target=1.e-11):
    """Eigenvalues of the infinite, conducting-boundary Bloch dipole tensor."""
    # Coordinates use the unstrained nearest-neighbor spacing as length unit.
    recip = 2*np.pi*np.linalg.inv(cell).T
    if mesh % 2 or mesh < 2:
        raise ValueError('Use an even midpoint mesh to avoid the nonanalytic Gamma point.')
    cube = np.array(list(crystal_product((np.arange(mesh)+.5)/mesh-.5, repeat=3)))
    wave = np.vstack((np.zeros(3), cube @ recip))
    nsite = len(basis)
    vol = abs(np.linalg.det(cell))
    size = np.sqrt(-np.log(target))
    rcut, gcut = size/eta, 2*eta*size
    longest = np.max(np.linalg.norm(basis[:,None]-basis,axis=2))
    ga = np.linalg.svd(recip,compute_uv=False)[-1]
    ra = np.linalg.svd(cell,compute_uv=False)[-1]
    gv = crystal_integer_points(math.ceil((gcut+np.max(np.linalg.norm(wave,axis=1)))/ga)) @ recip
    rv = crystal_integer_points(math.ceil((rcut+longest)/ra)) @ cell
    gv = gv[np.linalg.norm(gv,axis=1) < gcut+np.max(np.linalg.norm(wave,axis=1))]
    ident = np.eye(3)
    bloch = np.zeros((len(wave),3*nsite,3*nsite),complex)
    for i,site in enumerate(basis):
        for j,other in enumerate(basis):
            shift = other-site
            rr = rv+shift
            r = np.linalg.norm(rr, axis=1)
            ok = (r > 1.e-8) & (r < rcut)
            r, rr = r[ok], rr[ok]
            exp = np.exp(-(r*eta)**2)/np.sqrt(np.pi)
            b = erfc(r*eta)/r**3+2*eta*exp/r**2
            c = (3*b+4*eta**3*exp)/r**2
            real = b[:,None,None]*ident-c[:,None,None]*rr[:,:,None]*rr[:,None,:]
            block = (np.exp(1j*wave@rr.T) @ real.reshape(-1,9)).reshape(-1,3,3)
            gp = np.exp(-1j*gv@shift)
            for first in range(0,len(wave),48):
                q = wave[first:first+48,None,:]+gv
                q2 = np.sum(q*q,axis=-1)
                mask = (q2>1.e-14) & (q2<gcut**2)
                coef = (4*np.pi/vol)*np.exp(-q2/(4*eta**2))*mask/np.where(mask,q2,1.)*gp
                block[first:first+48] += np.einsum('qg,qgi,qgj->qij',coef,q,q,optimize=True)
            if i==j:
                block -= 4*eta**3/(3*np.sqrt(np.pi))*ident
            bloch[:,3*i:3*i+3,3*j:3*j+3] = block
    eig = np.linalg.eigvalsh(bloch)
    return eig[1:], min(eig[0].min(),eig[1:].min())


def crystal_geometry(lattice, strain, mesh, shell_cut=16):
    cell, basis = crystal_cell(lattice)
    cell, basis = cell@strain.T, basis@strain.T
    vol = abs(np.linalg.det(cell))/len(basis)
    av = np.linalg.svd(cell,compute_uv=False)[-1]
    cell_indices = crystal_integer_points(math.ceil((shell_cut+2)/av))
    rv = cell_indices@cell
    # All sites in these three lattices have equivalent radial coordination.
    r = np.linalg.norm((rv[:,None,:]+basis[None,:,:]-basis[0]).reshape(-1,3),axis=1)
    # Cut by undeformed shells to keep neighbor lists fixed on differentiation.
    ideal_cell, ideal_basis = crystal_cell(lattice)
    r0 = np.linalg.norm((cell_indices[:,None,:]@ideal_cell+ideal_basis[None,:,:]-ideal_basis[0]).reshape(-1,3),axis=1)
    lengths, counts = np.unique(np.round(r[(r0>1.e-8)&(r0<=shell_cut+1.e-8)],12),return_counts=True)
    eig, soft = crystal_dipoles(cell,basis,mesh)
    return dict(volume=vol, r=lengths, z=counts, eig=eig, soft=soft, nsite=len(basis))

def crystal_reference_curve(rows, atom):
    """Zero-spin-order average of the supplied singlet/triplet pair Hamiltonian."""
    data = []
    for row in rows:
        singlet = row.get('U_singlet_GeV')
        if singlet is None or row.get('dived', False):
            continue
        triplet = row.get('U_triplet_GeV')
        data.append((row['d_over_R'],singlet,triplet if triplet is not None else singlet))
    data.sort()
    alpha, w, c6 = (atom[k] for k in ('alpha_R3','effective_gap_GeV','C6_GeV_R6'))
    def two_level(x):
        # Lowest eigenvalue in {|ss>, sum_i T_ii |p_i p_i>} relative to 2s.
        z = 1.5*(alpha/x**3)**2
        return -w*z/(1.+np.sqrt(1.+z))
    if len(data)<3:
        return two_level, 2., dict(model='single-excitation-per-site isotropic E1 dimer',
                                   valid_measured_pair=False, n_rows=len(data))
    x,s,t = np.array(data).T
    if np.min(np.diff(x)) <= 0:
        raise ValueError('duplicate dimer separations')
    # A log-energy ratio interpolates an attractive curve spanning many decades.
    # Interpolating raw energies here can insert a fictitious repulsive shoulder.
    centroid=.25*s+.75*t
    log_fit=np.all(centroid < 0)
    residual=(np.log(centroid/two_level(x)) if log_fit else centroid-two_level(x))
    p=CubicSpline(np.log(x),residual,bc_type='natural')
    def pair(dist):
        dist=np.asarray(dist)
        out=np.array(two_level(dist),copy=True)
        width=max(.5,x[-1]*.25)
        inside=dist < x[-1]+width
        loc=dist[inside]
        xx=np.clip(loc,x[0],x[-1])
        clamp=np.maximum(0.,loc-x[-1])
        y=clamp/width
        fade=1-y**3*(10-15*y+6*y**2)
        res=(p(np.log(xx))+np.log1p(clamp/x[-1])*p(np.log(x[-1]),1))*fade
        if log_fit:
            out[inside]*=np.exp(res)
        else:
            out[inside]+=res
        return out
    return pair, float(x[0]), dict(model='CI spin centroid plus E1 tail', log_energy_ratio_interpolation=bool(log_fit),n_rows=len(x),
                                  valid_measured_pair=True, distance_range_over_R=[float(x[0]),float(x[-1])],
                                  max_singlet_triplet_split_GeV=float(max(abs(s-t))),
                                  lowest_sampled_dimer_per_atom_GeV=float(min(s.min(),t.min())/2))


def crystal_wall(x, energy, length):
    return energy*np.exp(-np.maximum(-20., (x-2.)/length))


def crystal_components(g, x, pair, atom, screening, wall_energy, wall_len):
    """All energies per atom in GeV. Subtract the same oscillator dimer from MBD."""
    d = g['r']*x
    alpha, gap = atom['alpha_R3'], atom['effective_gap_GeV']
    bare = alpha/x**3
    cm = 4*np.pi*bare/(3*g['volume'])
    stiffness = 1.+screening*cm
    y = bare/stiffness
    min2 = 1.+y*g['soft']
    if min2 <= 0 or 2*y/g['r'][0]**3 >= 1:
        return None
    # Rationalizing sqrt(1+z)-1-z/2 removes cancellation at large volume.
    # The Brillouin integral of the linear self term vanishes.
    z = y*g['eig']
    corr = -.5*z*z/(1.+np.sqrt(1.+z))**2
    gap_eff = gap*np.sqrt(stiffness)
    mbd = gap_eff/(2*g['nsite'])*corr.sum(axis=1).mean()
    t = y/g['r']**3
    # sqrt(1+t)+sqrt(1-t)-2 evaluated stably. Check against second order.
    def pair_branches(t):
        return -.5*t*t*((1.+np.sqrt(1.+t))**-2+(1.+np.sqrt(1.-t))**-2)
    oscillator_pairs = .25*gap_eff*np.dot(g['z'], 2*pair_branches(t)+pair_branches(2*t))
    if g.get('_pair_source') is not pair:
        g['_pair_source']=pair
        g['_pair_cache']={}
        g['_wall_cache']={}
    if x not in g['_pair_cache']:
        g['_pair_cache'][x]=.5*np.dot(g['z'],pair(d))
    two=g['_pair_cache'][x]
    wall_key=(x,wall_len)
    if wall_key not in g['_wall_cache']:
        g['_wall_cache'][wall_key]=.5*np.dot(g['z'],crystal_wall(d,1.,wall_len))
    wall=wall_energy*g['_wall_cache'][wall_key]
    return dict(pair_GeV=two, wall_GeV=wall, MBD_GeV=mbd,
                oscillator_pair_subtraction_GeV=oscillator_pairs,
                beyond_pair_GeV=mbd-oscillator_pairs, static_GeV=two+wall+mbd-oscillator_pairs,
                min_electronic_frequency_squared_over_in_medium_gap_squared=min2)


def crystal_deformations(lattice):
    ex,ey,ez=np.eye(3)
    xz=(ex+ez)/np.sqrt(2)
    xy=(ex+ey)/np.sqrt(2)
    if lattice in ('fcc','bcc'):
        return [('xx',ex,ex),('yx',ey,ex),('ll',xy,xy)]
    return [('xx',ex,ex),('zz',ez,ez),('yx',ey,ex),('xz',ex,ez),('zx',ez,ex),('ll',xz,xz)]


def crystal_elastic_geometries(lattice,mesh=6,step=.0015):
    geom={'center':crystal_geometry(lattice,np.eye(3),mesh)}
    for key,u,n in crystal_deformations(lattice):
        strain=step*np.outer(u,n)
        geom[key]=[crystal_geometry(lattice,np.eye(3)+i*strain,mesh) for i in (-1,1)]
    return geom


def crystal_acoustic(curv,lattice,mass,n_dir=300,fastest=False):
    # Christoffel matrix of rank-one affine distortions, including prestress.
    # Fibonacci sphere directions supplement the symmetry axes for positive mode checks.
    z=1.-2.*(np.arange(n_dir)+.5)/n_dir
    phi=np.pi*(3.-np.sqrt(5))*np.arange(n_dir)
    n=np.vstack((np.eye(3),[1/np.sqrt(2),1/np.sqrt(2),0],[1/np.sqrt(3)]*3,
                 np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))))
    x,y,z=n.T
    mats=np.zeros((len(n),3,3))
    if lattice in ('fcc','bcc'):
        a,b=curv['xx'],curv['yx']
        k=2*curv['ll']-a-b
        mats=k*n[:,:,None]*n[:,None,:]
        for i in range(3):
            mats[:,i,i]=b+(a-b)*n[:,i]**2
    else:
        a,b=curv['xx'],curv['yx']
        d,e,f=curv['xz'],curv['zx'],curv['zz']
        k=2*curv['ll']-.5*(a+d+e+f)
        mats[:,0,0]=a*x*x+b*y*y+d*z*z
        mats[:,1,1]=b*x*x+a*y*y+d*z*z
        mats[:,2,2]=e*(x*x+y*y)+f*z*z
        mats[:,0,1]=mats[:,1,0]=(a-b)*x*y
        mats[:,0,2]=mats[:,2,0]=k*x*z
        mats[:,1,2]=mats[:,2,1]=k*y*z
    modes=np.linalg.eigvalsh(mats)/mass
    m=modes.min()
    if m <= 0:
        return dict(min_acoustic_c2=float(m), v_D_over_c=None)
    extra={'fastest_sampled_c_over_c':float(np.sqrt(modes.max()))} if fastest else {}
    return dict(**extra,min_acoustic_c2=float(m),v_D_over_c=float((modes[5:]**-1.5).mean()**(-1/3)),
                c_L_x_over_c=float(np.sqrt(curv['xx']/mass)),
                c_L_z_over_c=float(np.sqrt(curv.get('zz',curv['xx'])/mass)))


def crystal_point(x, geometry, lattice, pair, atom, model, step, fastest=False):
    center=geometry['center']
    V=center['volume']*x**3
    radial=atom['radius']
    fm3=V*(.1973269804*radial/1500)**3
    rho=atom['mass_atom_GeV']*1.78266192e15/fm3
    out=dict(d_over_R=float(x),volume_R3=float(V),volume_fm3=float(fm3),
             d_fm=float(x*.1973269804*radial/1500), atomic_mass_density_g_cm3=float(rho))
    args=(x,pair,atom,model['stiffening_eta'],model['contact_wall_GeV'],model['wall_efold_R'])
    co=crystal_components(center,*args)
    if co is None:
        out.update(status='unstable_electronic_dipole_mode', E_GeV=None)
        return out
    out.update(co)
    if x <= model['minimum_pair_distance_over_R']*(1+step):
        out.update(status='hard_contact_or_pair_domain_boundary',E_GeV=None)
        return out
    central=co['static_GeV']
    curv={}
    for k,g in geometry.items():
        if k=='center':
            continue
        side=[crystal_components(z,*args) for z in g]
        if any(s is None for s in side):
            out.update(status='strain_crosses_dipole_instability', E_GeV=None)
            return out
        curv[k]=(side[0]['static_GeV']+side[1]['static_GeV']-2*central)/step**2
    a=crystal_acoustic(curv,lattice,atom['nuclear_mass_GeV'],fastest=fastest)
    out.update(a)
    if a['v_D_over_c'] is None:
        out.update(status='unstable_acoustic_mode', E_GeV=None)
        return out
    kD=(6*np.pi**2/V)**(1/3)*1500./radial
    zpe=9/8*kD*a['v_D_over_c']
    out.update(status='acoustic_Debye_branch',omega_D_GeV=kD*a['v_D_over_c'],ZPE_GeV=zpe,
               E_GeV=zpe+central)
    return out


def crystal_minimum(points, energy, start, stop):
    candidates=[]
    for a,b,c in zip(points, points[1:], points[2:]):
        if any(v.get('E_GeV') is None for v in (a,b,c)):
            continue
        if b['E_GeV']>min(a['E_GeV'],c['E_GeV']):
            continue
        def val(x):
            y=energy(x).get('E_GeV')
            return 1.e12 if y is None else y
        opt=minimize_scalar(val,bounds=(a['d_over_R'],c['d_over_R']),method='bounded',
                            options={'xatol':1.e-6})
        x=opt.x
        h=.001*x
        s=energy(x)
        if not start < x-2*h < x+2*h < stop:
            continue
        left2,left,right,right2=(val(x+k*h) for k in (-2,-1,1,2))
        if max(left2,left,right,right2)>=1.e11:
            continue
        # A cusp where a phonon softens is a phase boundary, outside harmonic theory.
        if abs((right-left)/(2*h)) > max(.02,abs(s['E_GeV'])*.01):
            continue
        k2=(left+right-2*s['E_GeV'])/h**2
        coarse=(left2+right2-2*s['E_GeV'])/(4*h*h)
        if k2<=0 or abs(k2-coarse)> .15*max(k2,1.e-5):
            continue
        B=x*x*k2/(9*s['volume_fm3'])
        energy_density=s['atomic_mass_density_g_cm3']/1.78266192e15+s['E_GeV']/s['volume_fm3']
        candidates.append(dict(**s,cohesive_energy_GeV=-s['E_GeV'],B0_GeV_fm3=B,B0_Pa=B*1.602176634e35,
                               c_bulk_over_c=np.sqrt(B/energy_density),
                               energy_mass_density_g_cm3=energy_density*1.78266192e15,
                               B_relative_two_step_change=abs(k2-coarse)/k2,
                               causal_bulk_and_sampled_longitudinal=bool(B/energy_density<1 and
                                   max(s['c_L_x_over_c'],s['c_L_z_over_c'])<1)))
    return sorted(candidates,key=lambda s:s['E_GeV'])

def crystal_profile_eos(profile, atom, rows, geometries, mesh=6, step=.0015):
    atom = atom.copy()
    atom.setdefault('effective_gap_GeV',4.*atom['C6_GeV_R6']/(3*atom['alpha_R3']**2))
    pair, start, source = crystal_reference_curve(rows,atom)
    upper_pair=crystal_spin_upper_pair(rows,atom)
    charge=atom.get('nuclear_charge',1)
    wallscale=34.258999771*1500*charge**2/atom['radius']
    result=dict(atom=atom,pair_input=source,lattices={})
    if profile.startswith('ball_R'):
        result['hard_core_upper_spin_scattering']=crystal_radial_scattering(upper_pair,atom,start)
    for lattice,geometry in geometries.items():
        g=geometry['center']
        alpha=atom['alpha_R3']
        xmin=(abs(g['soft'])*alpha)**(1/3)
        d_H=(4*np.pi*alpha/(3*g['volume']))**(1/3)
        item=dict(unit_volume_per_atom=float(g['volume']),coordination=int(g['z'][0]),
                  d_H_over_R=d_H,d_MBD_soft_over_R=xmin,
                  atomic_mass_density_at_H_g_cm3=atom['mass_atom_GeV']*1.78266192e15 /
                  (g['volume']*(d_H*atom['radius']*.1973269804/1500)**3),
                  d_H_closure_upper_over_R=((4*np.pi*atom['alpha_closure_upper_R3']/(3*g['volume']))**(1/3)
                                           if 'alpha_closure_upper_R3' in atom else None),
                  CM_at_contact=4*np.pi*alpha/(3*g['volume']*8),models=[])
        result['lattices'][lattice]=item
        item['hard_core_nuclear_packet_pair_energy']=crystal_hard_core_packets(upper_pair,atom,g,start)
        item['polarized_finite_level_dipole_packet']=crystal_polarized_packets(atom,g)
        # eta=0 is the ab initio isolated-atom response in a dipole lattice.
        # eta>0 models an in-medium restoring force proportional to number density.
        params=[('rigid',0.,0.,.075),('wall_only',0.,1.,.075),
                ('screened_wall',1.5,1.,.075),('softer_surface',1.5,.25,.05),
                ('longer_surface',1.5,1.,.125),('stronger_stiffening',3.,1.,.075)]
        for name,eta,amp,ell in params:
            model=dict(name=name,stiffening_eta=eta,contact_wall_GeV=amp*wallscale,wall_efold_R=ell,
                       minimum_pair_distance_over_R=start)
            def energy(x):
                return crystal_point(float(x),geometry,lattice,pair,atom,model,step)
            # Dense scan for stationary points; only the sampled equation of state is retained.
            stop=max(12.,1.6*xmin,start+5)
            scan=np.unique(np.r_[np.linspace(start,min(start+2,stop),65),
                                 np.linspace(min(start+2,stop),stop,45)])
            sampled=[energy(x) for x in scan]
            mins=crystal_minimum(sampled,energy,start,stop)
            for m in mins:
                fast=crystal_point(m['d_over_R'],geometry,lattice,pair,atom,model,step,fastest=True)
                m['fastest_sampled_c_over_c']=fast['fastest_sampled_c_over_c']
                m['passes_sampled_causality_check']=bool(max(m['c_bulk_over_c'],m['fastest_sampled_c_over_c'])<1)
                m['finite_q_pair_and_wall_phonons']=crystal_pair_phonons(lattice,m['d_over_R'],atom,pair,model)
                if 'lowest_sampled_dimer_per_atom_GeV' in source:
                    m['E_minus_lowest_sampled_free_dimer_per_atom_GeV']=m['E_GeV']-source['lowest_sampled_dimer_per_atom_GeV']
                # Integral of 3 Debye acoustic branches, per atom, in natural units.
                spacing_inv_GeV=m['d_over_R']*atom['radius']/1500.
                m['Debye_rms_displacement_over_d']=np.sqrt(9./(4.*atom['nuclear_mass_GeV']*m['omega_D_GeV']))/spacing_inv_GeV
            points=np.unique(np.r_[start,[x for x in (2.1,2.25,2.5,2.75,3.,3.5,4.,5.,6.,8.,10.,12.) if start <= x <= stop],
                                   [x for x in (.98*xmin,1.02*xmin) if start<x<stop]])
            model['negative_energy_smooth_minima']= [m for m in mins if m['E_GeV']<0]
            model['positive_energy_smooth_minima']= [m for m in mins if m['E_GeV']>=0]
            model['EOS']=[]
            for x in points:
                row=energy(x)
                h=.001*x
                if x-h > start:
                    lft,rgt=energy(x-h),energy(x+h)
                    for field,out in (('static_GeV','static_pressure_GeV_fm3'),('E_GeV','pressure_GeV_fm3')):
                        if lft.get(field) is not None and rgt.get(field) is not None:
                            row[out]=-(rgt[field]-lft[field])/(2*h)*x/(3*row['volume_fm3'])
                model['EOS'].append(row)
            item['models'].append(model)
    return result

def crystal_results(magnetic_profiles, closed_shell_profiles=None, mesh=6, atoms=None, geometries=None,
                    neutral_reference_profiles=None, extended_pair_profiles=None):
    """Construct zero-temperature equations of state from the supplied molecular curves.

    The optional precomputed atom responses and geometries implement the same calculation.
    Z=2 inputs supply the interacting, neutral atom's response and relativistic mass.
    """
    if geometries is None:
        geometries={l:crystal_elastic_geometries(l,mesh) for l in ('fcc','hcp','bcc')}
    neutral_reference_profiles=neutral_reference_profiles or {}
    result={}
    for key, spec in [('shell_R18',('shell',18)),('shell_R36',('shell',36)),
                      ('ball_R60',('ball',60)),('shell_R137',('shell',137)),('ball_R137',('ball',137))]:
        profile,radius=spec
        atom = (atoms[key].copy() if atoms is not None else crystal_atom_response(profile,radius))
        atom.update(radius=radius,nuclear_charge=1,nuclear_mass_GeV=10000.,
                    mass_atom_GeV=10000.+1500*atom['eps_1s'])
        declared=neutral_reference_profiles.get(key,magnetic_profiles.get(key,{}))
        rows=declared.get('curve',[])
        result[key]=crystal_profile_eos(key,atom,rows,geometries,mesh)
        if key in neutral_reference_profiles:
            result[key]['pair_input']['reference_projector']=declared.get('reference_projector','neutral spectator reference f=0.5')
    for key,p in (closed_shell_profiles or {}).items():
        info=p.get('atom',p)
        atom={k:info[k] for k in ('radius','alpha_R3','C6_GeV_R6','mass_atom_GeV','bright_gap_GeV')
              if k in info}
        atom['nuclear_charge']=2
        atom['nuclear_mass_GeV']=20000.
        result[key]=crystal_profile_eos(key,atom,p['curve'],geometries,mesh)
    extended={}
    for key,declared in (extended_pair_profiles or {}).items():
        atom=result[key]['atom']
        extended[key]=crystal_profile_eos(key,atom,declared['curve'],geometries,mesh)
        extended[key]['pair_input']['basis_level']=declared.get('basis_level',2)
        extended[key]['pair_input']['n_positive_spinors']=declared.get('n_positive_spinors',316)
    coarse_mesh=max(2,mesh-2)
    coarse={l:{'center':crystal_geometry(l,np.eye(3),coarse_mesh)} for l in geometries}
    return dict(temperature_K=0,mesh_per_direction=mesh,neighbor_cut_in_nearest_distances=16,
                elastic_difference_step=.0015,lattice_sum_checks=crystal_mesh_checks(geometries,mesh,coarse),
                profiles=result,extended_basis_profiles=extended)


def crystal_mesh_checks(geometries,mesh,reference):
    """Direct infinite-lattice tensor, radial-shell sum and integration diagnostics."""
    output={}
    for name,geom in geometries.items():
        g=geom['center']
        t=g['eig']
        # Weak-coupling tr(T^2)/(12*Nsite) equals the sum of r^-6/2 per site.
        # tr(T_ij^2)=6/r^6; BZ Fourier trace counts each neighbor.
        per_atom_sum=np.mean((t*t).sum(axis=1))/(6*g['nsite'])
        finite=np.dot(g['z'],g['r']**-6)
        expected=4*np.pi/(3*g['volume'])
        t2_shift=None
        if reference and name in reference:
            z=reference[name]['center']['eig']
            t2_shift=abs(np.mean((z*z).sum(axis=1))/np.mean((t*t).sum(axis=1))-1.)
        output[name]=dict(mesh=mesh,C6_lattice_sum_from_Ewald=float(per_atom_sum),
                          C6_lattice_sum_explicit_spheres=float(finite),
                          coarse_BZ_relative_second_moment_change=t2_shift,
                          soft_T_eigenvalue=float(g['soft']),CM_eigenvalue=-expected,
                          max_trace_per_q=float(np.max(abs(t.sum(axis=1)))))
    return output

def crystal_packet_distribution(order=20):
    """Relative radius and orientation quadrature for two unit-ball 1s packets."""
    t, wt=np.polynomial.legendre.leggauss(order)
    def sub(a,b):
        return .5*(b-a)*t+.5*(b+a), .5*(b-a)*wt
    # radial PDF for either particle is 2 sin^2(pi*r) on (0,1).
    ss=[]; ww=[]
    for slo,shi in ((0.,1.),(1.,2.)):
        s,ws=sub(slo,shi)
        for y,dy in zip(s,ws):
            edges=sorted({0.,1.,*([y] if y<1 else []),abs(1.-y)})
            total=0.
            for a,b in zip(edges,edges[1:]):
                r,wr=sub(a,b)
                for R,W in zip(r,wr):
                    lo,hi=abs(R-y),min(1.,R+y)
                    if hi<=lo:
                        continue
                    u,wu=sub(lo,hi)
                    total+=W*(2*np.sin(np.pi*R)**2/R)*np.dot(wu,2*np.sin(np.pi*u)**2/u)
            ss.append(y); ww.append(dy*.5*y*total)
    ss=np.array(ss); ww=np.array(ww)
    if abs(ww.sum()-1)>1.e-9:
        raise ArithmeticError('hard-sphere packet radial convolution normalization failed')
    return ss[:,None],t,ww[:,None]*wt[None,:]*.5


def crystal_hard_core_packets(pair,atom,g,start):
    """Disjoint support trial wave function for clamped electronic pair forces only."""
    s,ct,weight=crystal_packet_distribution()
    # Omitted far pairs are attractive for the analytic E1 tail. Omitting them
    # gives an upper estimate to the energy and is safe for a binding test.
    keep=g['r']<=8.+1.e-8
    r,z=g['r'][keep,None,None],g['z'][keep]
    energy_scale=1500./atom['radius']
    mass=atom['nuclear_mass_GeV']
    def value(x,fraction):
        w=.5*(x-start)*fraction
        kin=(np.pi*energy_scale/w)**2/(2*mass)
        rr=x*r
        disp=w*s
        actual=np.sqrt(rr**2+disp**2+2*rr*disp*ct)
        avg=(pair(actual)*weight).sum(axis=(1,2))
        return kin+.5*np.dot(z,avg),kin
    results=[]
    for frac in (.75,1.):
        xs=np.geomspace(.012,22.,57)+start
        energies=np.array([value(x,frac)[0] for x in xs])
        minima=[]
        for i in range(1,len(xs)-1):
            if energies[i]<0 and energies[i] < min(energies[i-1],energies[i+1]):
                opt=minimize_scalar(lambda x:value(x,frac)[0],bounds=(xs[i-1],xs[i+1]),method='bounded')
                e,kin=value(opt.x,frac)
                minima.append(dict(d_over_R=float(opt.x),E_upper_GeV=float(e),
                                   confinement_GeV=float(kin),packet_radius_over_R=.5*(opt.x-start)*frac))
        results.append(dict(fraction_of_hard_core_free_radius=frac,minimum_negative_upper_bounds=minima,
                            sampled_energy_GeV=[[float(x),float(e)] for x,e in zip(xs[::4],energies[::4])]))
    return results

def crystal_polarized_packets(atom, g):
    """Broken-symmetry variational energy of hard-core nuclei and finite-level dipoles.

    For one ground state s and one normalized bright linear combination of p
    states, the energy of a common mixing angle theta is Delta*sin^2(theta) -
    (Delta*X/4)*sin^2(2*theta). X=4*pi*n*alpha/3 is exact for cubic sites.
    For hcp the orientation-averaged dipole tensor provides an upper estimate
    on the best orientational energy. The conducting boundary permits a uniform
    domain. No macroscopic depolarization field, dimers, or other orders are imposed.
    """
    alpha=atom['alpha_R3']
    lines=atom.get('lines',[])
    delta=(alpha/sum(z['alpha_R3']/z['gap_GeV'] for z in lines)
           if lines else atom.get('bright_gap_GeV',atom['effective_gap_GeV']))
    X0=4*np.pi*alpha/(3*g['volume'])
    K=2*np.pi**2*(1500./atom['radius'])**2/atom['nuclear_mass_GeV']
    def energy(x):
        X=X0/x**3
        return K/(x-2.)**2 - (delta*(X-1.)**2/(4.*X) if X>1. else 0.)
    limit=X0**(1/3)
    out=dict(bright_gap_GeV=delta,polarization_onset_over_R=limit,minimum_negative_upper_bound=None,
             response_model=('resolved dipole strengths' if lines or 'bright_gap_GeV' in atom else 'calibrated single pole'))
    if limit<=2:
        return out
    r=minimize_scalar(energy,bounds=(2.+1.e-6,limit),method='bounded')
    if r.fun<0:
        x=float(r.x)
        X=X0/x**3
        fm=x*atom['radius']*.1973269804/1500.
        volume=g['volume']*fm**3
        curvature=6*K/(x-2.)**4-delta*(12*X+6/X)/(4*x**2)
        B=x*x*curvature/(9*volume)
        mass_density=(atom['mass_atom_GeV']+r.fun)/volume
        out['minimum_negative_upper_bound']=dict(d_over_R=x,E_upper_GeV=float(r.fun),
                    d_fm=fm,volume_fm3=volume,trial_cohesive_energy_GeV=-r.fun,
                    trial_B0_GeV_fm3=B,trial_B0_Pa=B*1.602176634e35,
                    trial_energy_mass_density_g_cm3=mass_density*1.78266192e15,
                    trial_c_bulk_over_c=np.sqrt(B/mass_density),trial_bulk_speed_below_c=bool(B<mass_density),
                    confinement_GeV=K/(x-2.)**2,dipole_over_saturated=np.sqrt(1.-1./X**2),
                    packet_radius_over_R=(x-2.)/2)
    return out



def crystal_spin_upper_pair(rows,atom):
    channels=[]
    for spin in ('U_singlet_GeV','U_triplet_GeV'):
        data=[]
        for row in rows:
            en=row.get(spin)
            if en is None:
                en=row.get('U_singlet_GeV')
            data.append(dict(row,U_singlet_GeV=en,U_triplet_GeV=en))
        channels.append(crystal_reference_curve(data,atom)[0])
    return lambda r:np.maximum(channels[0](r),channels[1](r))
def crystal_radial_scattering(upper_pair,atom,start):
    """Nuclear zero-energy hard-core scattering in the upper spin potential."""
    factor=atom['nuclear_mass_GeV']*(atom['radius']/1500.)**2
    def ode(x,y):
        return y[1],factor*float(upper_pair(x))*y[0]
    def node(x,y):
        return y[0]
    sol=solve_ivp(ode,(start,200.),(0.,1.),method='DOP853',rtol=2.e-9,atol=1.e-11,
                  max_step=1.,dense_output=True,events=node)
    if not sol.success:
        raise ArithmeticError(sol.message)
    out={}
    for outer in (100,200):
        u,up=sol.sol(outer)
        a=outer-u/up
        out[str(outer)]=dict(scattering_length_over_R=float(a),
                    radial_nodes=int(np.sum((sol.t_events[0]>start+1.e-8)&(sol.t_events[0]<outer))),
                    log_derivative_surface_flux_over_4pi_RN=float(outer*a/(outer-a)))
    return out

from functools import lru_cache as crystal_cache


@crystal_cache(maxsize=6)
def crystal_neighbor_phases(lattice,mesh=6,cut=8):
    """Shell-resolved Bloch Hessian for central forces in an ideal lattice."""
    cell,basis=crystal_cell(lattice)
    G=2*np.pi*np.linalg.inv(cell).T
    grid=np.array(list(crystal_product((np.arange(mesh)+.5)/mesh-.5,repeat=3))) @ G
    special=np.array(list(crystal_product((0.,.5),repeat=3))) @ G
    qs=np.vstack((special,grid))
    L=crystal_integer_points(math.ceil((cut+2)/np.linalg.svd(cell,compute_uv=False)[-1]))@cell
    out={}
    for i,a in enumerate(basis):
        for j,b in enumerate(basis):
            rr=L+b-a
            norm=np.linalg.norm(rr,axis=1)
            use=(norm<cut+1.e-8)&(norm>1.e-8)
            rr=rr[use];norm=norm[use]
            unit=rr/norm[:,None]
            uij=unit[:,:,None]*unit[:,None,:]
            lengths,inverse=np.unique(np.round(norm,11),return_inverse=True)
            t0=[];t2=[]
            for k,radius in enumerate(lengths):
                subset=inverse==k
                phase=np.exp(1j*qs@rr[subset].T)
                t0.append(phase.sum(axis=1))
                t2.append((phase@uij[subset].reshape(-1,9)).reshape(-1,3,3))
            out[i,j]=(lengths,np.array(t0),np.array(t2))
    return out,len(basis),len(special),len(qs)


def crystal_pair_phonons(lattice,x,atom,pair,model):
    """Full BZ acoustic and optical modes of the pair + wall force terms.

    The Debye EOS additionally differentiates the electronic many-body energy
    in the long-wavelength limit. This separate spectrum checks finite q for
    the central-force part and includes both optical and acoustic hcp branches.
    """
    phase,n,nextra,nq=crystal_neighbor_phases(lattice)
    D=np.zeros((nq,3*n,3*n),complex)
    def pot(r):
        return pair(r)+crystal_wall(r,model['contact_wall_GeV'],model['wall_efold_R'])
    for (i,j),(length,t0,t2) in phase.items():
        r=length*x
        h=.00015*r
        l,c,u=pot(r-h),pot(r),pot(r+h)
        tr=(u-l)/(2*h*r)
        long=(u+l-2*c)/h**2
        hf=np.einsum('s,sq->q',tr,t0)[:,None,None]*np.eye(3)
        hf+=np.einsum('s,sqij->qij',long-tr,t2)
        D[:,3*i:3*i+3,3*i:3*i+3]+=hf[0]
        D[:,3*i:3*i+3,3*j:3*j+3]-=hf
    modes=np.linalg.eigvalsh(D)*(1500./atom['radius'])**2/atom['nuclear_mass_GeV']
    # Only the three translational zero modes at Gamma are excluded.
    optical=modes[0,np.argsort(abs(modes[0]))[3:]]
    least=min(modes[1:].min(),optical.min(initial=np.inf))
    return dict(mesh=6,neighbor_cut=8,min_sampled_omega2_GeV2=float(least),
                pair_wall_ZPE_GeV=(float(np.sqrt(modes[nextra:]).sum(axis=1).mean()/(2*n)) if least>=0 else None),
                Gamma_optical_omega2_GeV2=optical.tolist())


def nuclear_motion_results(magnetic, screened):
    """Nuclear localization on bare gap sheets and the specified screened sheet."""
    bare = {}
    for name, profile in magnetic["profiles"].items():
        radius = float(name.split("_R")[1])
        bare[name] = nuclear_dimer_levels(profile["curve"], radius)
    alternative = {}
    for name, radius in (("shell", 18), ("ball", 30)):
        rows = [r for r in screened if r["profile"] == name and r["R"] == radius
                and r["spectator_fraction"] == .5 and r["basis_level"] == 1]
        alternative[f"{name}_R{radius}"] = {
            "hard_wall_levels": nuclear_dimer_levels(rows, radius),
            "hard_wall_Birman_Schwinger": hard_wall_binding_trace(rows, radius)}
    finer = {name: nuclear_dimer_levels(profile["curve"], float(name.split("_R")[1]))
             for name, profile in magnetic.get("extended_basis_profiles", {}).items()}
    return {"bare_ground_state_projection": bare, "spectator_half_charge": alternative,
            "extended_bare_ground_state_projection": finer}


def crystal_interaction_inputs(magnetic, screened, closed):
    """Select the physical sheets used by the lattice models."""
    spectator = {"shell_R18": {"curve": [r for r in screened if r["profile"] == "shell"
        and r["R"] == 18 and r["spectator_fraction"] == .5 and r["basis_level"] == 1],
        "reference_projector": "neutral spectator reference f=0.5"}}
    two_charge = {}
    for name, profile in closed["profiles"].items():
        key = name.removesuffix("_Z2")
        # Use the common grid on which both correlated atoms have their
        # energy, dynamic polarizability and bright-state energy evaluated.
        atom = next(row for row in closed["radial_atom_grids"][key]
                    if row["lmax"] == 13 and row["radial_intervals"] == 64)
        two_charge[name] = {"atom": atom, "curve": profile["curve"]}
    return magnetic["profiles"], two_charge, spectator


def shell_solid_results(section=None, inputs=None):
    """Recalculate selected observables, reusing explicitly supplied upstream data."""
    available = dict(inputs or {})
    requested = ([section] if section is not None else list(SOLID_SECTIONS))
    output = {}

    def calculate(name):
        if name in available:
            return available[name]
        if name == "electronic_benchmark":
            value = electronic_reference_curves()
        elif name == "magnetic_diatomics":
            value = magnetic_diatomic_curves()
        elif name == "ionic_gap_reference":
            value = ionic_gap_references()
        elif name == "screened_neutral_diatomics":
            value = screened_neutral_curves()
        elif name == "closed_shell":
            value = closed_shell_results()
        elif name == "crystal_bands":
            value = crystal_diving_results()
        elif name == "nuclear_motion":
            value = nuclear_motion_results(calculate("magnetic_diatomics"),
                                          calculate("screened_neutral_diatomics"))
        elif name == "crystal_eos":
            pairs, closed, spectator = crystal_interaction_inputs(calculate("magnetic_diatomics"),
                            calculate("screened_neutral_diatomics"), calculate("closed_shell"))
            finer = {key: value for key, value in calculate("magnetic_diatomics")
                     .get("extended_basis_profiles", {}).items() if key in ("shell_R36", "shell_R137")}
            value = crystal_results(pairs, closed, neutral_reference_profiles=spectator,
                                    extended_pair_profiles=finer)
        else:
            raise ValueError(f"Unknown calculation {name}")
        available[name] = value
        return value

    for name in requested:
        available.pop(name, None)
        output[name] = calculate(name)
    return output


SOLID_SECTIONS = ("electronic_benchmark", "magnetic_diatomics", "ionic_gap_reference",
                  "screened_neutral_diatomics", "closed_shell", "crystal_bands",
                  "nuclear_motion", "crystal_eos")


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--section", choices=SOLID_SECTIONS)
    parser.add_argument("--inputs", type=Path, help="Published JSON for upstream inputs only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_text()) if args.inputs else {}
    values = shell_solid_results(args.section, inputs)
    dest = args.output
    if dest is None and args.section is None:
        dest = Path(__file__).resolve().parents[1] / "results" / "shell_core_solid_results.json"
    serialized = json.dumps(values, indent=2, allow_nan=False, default=lambda x: x.tolist()) + "\n"
    if dest:
        dest.write_text(serialized)
    else:
        print(serialized, end="")
