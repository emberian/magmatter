"""Classical embedded SU(3) monopoles and scalar Taub-NUT quantization.

Natural units. The outer driver writes only the requested JSON destination.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import brentq
from scipy.linalg import eigh
from scipy.special import eval_genlaguerre, roots_genlaguerre

ALPHA = 1 / 137.035999084
G = np.sqrt(4 * np.pi * ALPHA)
M1, M2 = 1500., 10000.
MU = M1 * M2 / (M1 + M2)
R0 = 1 / (2 * ALPHA * MU)
SCALE = 1 / (MU * R0**2)
ETA = (0., .1, .3, .5, 1., 2., 4.)


def vacuum(ratio):
    return np.array([0., 1., 1. + ratio]) - (2. + ratio) / 3.


def radial(s, pair, eta, tol=2e-7):
    """r in inverse embedded W masses; fields in units of the eigenvalue gap."""
    i, j = pair
    gap = s[j] - s[i]
    q0 = -np.sqrt(3.) * s[3-i-j] / gap
    norm = np.hypot(1., q0)
    parallel = np.array([1., q0]) / norm
    tangent = np.array([-q0, 1.]) / norm
    mass = eta / gap
    lam = mass**2 / (2 * norm**2)
    left, right = 1.e-3, max(350., 30. / mass if mass else 350.)
    mesh = np.geomspace(left, right, 350)

    def profiles(x):
        w = 2*x*np.exp(-x) / (-np.expm1(-2*x))
        h = 1/np.tanh(x) - 1/x
        h = np.where(x < .003, x/3-x**3/45, h)
        return w, h

    def ode(x, y):
        w, dw, h, dh, q, dq = y
        force = lam * (h*h + q*q - norm*norm)
        return np.array([dw, w*((w*w-1)/x**2+h*h),
                         dh, 2*w*w*h/x**2+force*h-2*dh/x,
                         dq, force*q-2*dq/x])

    def bc(a, b):
        # Outgoing Coulomb/Yukawa conditions in polar Higgs coordinates.
        u = np.array([b[2], b[4]])
        du = np.array([b[3], b[5]])
        modulus = np.linalg.norm(u)
        angle = np.arctan2(tangent @ u, parallel @ u)
        return [a[0]-1-left*a[1]/2, a[2]-left*a[3], a[5],
                b[0], u @ du/modulus+(mass+1/right)*(modulus-norm),
                (u[0]*du[1]-u[1]*du[0])/modulus**2 + angle/right]

    w, h = profiles(mesh)
    guess = np.array([w, -w*h, h, (1-w*w)/mesh**2, q0+0*mesh, 0*mesh])
    # At zero coupling use the exact Cartesian Coulomb boundary condition.
    def bps_bc(a, b):
        return [a[0]-1-left*a[1]/2, a[2]-left*a[3], a[5],
                b[0], b[2]+right*b[3]-1, b[4]+right*b[5]-q0]

    sol = solve_bvp(ode, bc if mass else bps_bc, mesh, guess,
                    tol=tol, max_nodes=12000)
    if not sol.success:
        raise RuntimeError(f"{pair=} {eta=} {gap=} {sol.message}")
    nodes, weights = np.polynomial.legendre.leggauss(6)
    widths = np.diff(sol.x)
    x = sol.x[:-1,None] + widths[:,None]*(1+nodes)/2
    w, dw, h, dh, q, dq = sol.sol(x)
    energy = (dw**2+(1-w*w)**2/(2*x*x)+w*w*h*h
              +x*x*((dh*dh+dq*dq)/2+lam*(h*h+q*q-norm**2)**2/4))
    tail_slope = right**2 * sol.sol(right)[[3,5]]
    tail = (1 + tail_slope @ tail_slope)/(2*right)
    energy_total = np.sum(widths/2*(energy @ weights)) + tail
    core = brentq(lambda x: sol.sol(x)[0]-.5, left, right)
    # Convert the massless scalar charge to a shared diagonal matrix basis.
    hgen = np.zeros(3)
    hgen[[i,j]] = [-.5, .5]
    qgen = np.full(3, .5/np.sqrt(3.))
    qgen[3-i-j] *= -2
    charge = tail_slope[0]*hgen + tail_slope[1]*qgen
    out = dict(gap=gap, f=energy_total, core_mW=core, q_center=sol.sol(left)[4],
               q_infinity=q0, scalar_charge=charge.tolist(),
               MRcore=core*energy_total/ALPHA, outer_x=right, tail=tail,
               residual=float(max(sol.rms_residuals)))
    if mass == 0:
        sample = np.geomspace(.003, 30, 80)
        wa, ha = profiles(sample)
        out['bps_max_profile_error'] = float(max(abs(sol.sol(sample)[0]-wa).max(),
                                                  abs(sol.sol(sample)[2]-ha).max()))
    return out


def radial_row(ratio, eta):
    s = vacuum(ratio)
    roots = [radial(s, ij, eta) for ij in [(0,1), (1,2), (0,2)]]
    w1 = ALPHA*M1/roots[0]['f']
    for p in roots:
        p['mass_GeV'] = w1*p['gap']*p['f']/ALPHA
        p['Rhalf_GeV_inv'] = p['core_mW']/(w1*p['gap'])
    q1, q2 = [np.array(r['scalar_charge']) for r in roots[:2]]
    return dict(gap_ratio=ratio, eta=eta, mW1_GeV=w1, mH_GeV=eta*w1,
                roots=roots, B_GeV=sum(p['mass_GeV'] for p in roots[:2])-roots[2]['mass_GeV'],
                coulomb_12=(-.5-2*q1@q2)/ALPHA, coulomb_22=(1-2*q2@q2)/ALPHA)


def calibrated_row(eta):
    def mismatch(r):
        s = vacuum(r)
        return r*radial(s,(1,2),eta)['f']/radial(s,(0,1),eta)['f']-M2/M1
    return radial_row(brentq(mismatch, 3., 14., xtol=1.e-8), eta)


def laguerre_spectrum(a, s, j, count=3, size=48):
    """Galerkin pencil for u=rR in x=r/r0 with the continuum subtracted.

    Basis x^(j+1) exp(-b*x/2) L_k^(2j+1)(b*x). The integration by
    parts uses the Coulomb Sturmian differential identity. One length is
    chosen per angular channel, independently of the target eigenvalues.
    """
    b = (a*a-s*s)/(1+a)
    k = np.arange(size)
    l = 2*j+1
    # Overlap matrices for integrals u*v/x and u*v, respectively, in a
    # basis orthonormal with weight 1/x. Multiplication by y=b*x is Jacobi.
    eye = np.eye(size)
    diag = (2*k+l+1)/b
    off = -np.sqrt((k[1:])*(k[1:]+l))/b
    flat = np.diag(diag) + np.diag(off,1) + np.diag(off,-1)
    weight = flat+eye
    kinetic = np.diag(b*(k+j+1)) - b*b/4*flat
    pencil = (kinetic + (s*s-a*a)*eye)/2
    levels = eigh(pencil, weight, subset_by_index=(0,count-1), eigvals_only=True)
    rows = []
    for m, level in enumerate(levels):
        n = j+1+m
        invsize = (a*a-s*s)/(np.sqrt(n*n-s*s+a*a)+n)
        exact_B = invsize**2/2
        rows.append(dict(n=n,j=j,s=s,a=a,E=(s*s+a*a)/2+level,
                         binding=-level, exact_binding=exact_B,
                         relative_binding_error=abs(level+exact_B)/exact_B,
                         degeneracy=int(round(n*n-s*s))))
    return rows


def ll_observables(a, n, j):
    """Moments in the normalized physical s=0 Taub-NUT measure."""
    kappa = a*a/(np.hypot(n,a)+n)
    m = n-j-1
    y,w = roots_genlaguerre(48,2*j+1)
    radial_weight = w*eval_genlaguerre(m,2*j+1,y)**2
    x = y/(2*kappa)
    norm = np.sum(radial_weight*(1+x))
    return dict(rms_GeV_inv=R0*np.sqrt(np.sum(radial_weight*(1+x)*x*x)/norm),
                inverse_length_GeV=kappa/R0)


def ll_results():
    rows = []
    for a in [.05,.2,1.,3.,10.,50.]:
        for s in [0.,.5,1.]:
            if s < a:
                for j in [s,s+1]:
                    rows.extend(laguerre_spectrum(a,s,j))
    targets = []
    for B in [.001,1.,300.]:
        k = np.sqrt(2*B/SCALE)
        a = np.sqrt(k*k+2*k)
        # The small-angle excess of the sum of BPS masses above the total
        # central charge is mu*(delta theta)^2/2. Subtract the COM tilt.
        angle = a/(MU*R0)
        delta = G*np.array([M1,M2])/(4*np.pi)
        sec = delta*angle*np.array([M2,-M1])/(M1+M2)
        targets.append(dict(binding_GeV=B,a=a,relative_slope=angle,
                            secondary_gaps_GeV=sec.tolist(),**ll_observables(a,1,0)))
    return dict(scale_GeV=SCALE,r0_GeV_inv=R0,mu_GeV=MU, levels=rows, targets=targets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('part',choices=['ll','radial'])
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.part=='ll':
        data = ll_results()
    else:
        data = {str(r):[radial_row(r,e) for e in ETA] for r in [1.,20/3]}
        data['fixed_masses'] = [calibrated_row(e) for e in ETA]
        sm_eta = brentq(lambda e: calibrated_row(e)['mH_GeV']-125.25, 8., 30.)
        data['fixed_masses'].append(calibrated_row(sm_eta))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
