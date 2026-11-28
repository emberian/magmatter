/*
 * Non-perturbative strong-coupling solvers for magnetic hydrogen (alpha_g = 34.259):
 *   1. Coupled 4D Euclidean Dyson-Schwinger gap equation for (A(p^2), B(p^2)),
 *      measuring both the unrenormalized electromagnetic self-mass M_dyn(0) and
 *      MOM-renormalized running mass/wavefunction functions.
 *   2. 4D homogeneous Euclidean Bethe-Salpeter equation (including full q_4
 *      retardation across all 4 Dirac covariants of J^{PC} = 0^{-+}) with
 *      monopole core form factors in Landau and Feynman gauges.
 *   3. All-orders Feynman-Schwinger 4D worldline path-integral Monte Carlo via
 *      exact einbein sampling + thermodynamic integration from the static
 *      potential (lambda = 0) to the full 4D retarded + current-current
 *      multi-photon worldline action (lambda = 1, summing all planar and
 *      crossed-ladder photon exchanges to infinite order in alpha_g).
 *
 * Pure ISO C11 + OpenMP + libm (zero external dependencies).
 * Build: gcc -O3 -fopenmp -Wall -Wextra src/bse_worldline.c -lm -o build/bse_worldline
 */

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static const double ALPHA_E_INV = 137.035999084;
static const double ALPHA_G = 137.035999084 / 4.0; /* 34.258999771 */

static void gauss_legendre(int n, double *x, double *w) {
    int m = (n + 1) / 2;
    for (int i = 0; i < m; i++) {
        double z = cos(M_PI * (i + 0.75) / (n + 0.5));
        double z1, pp;
        do {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 0; j < n; j++) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j + 1.0) * z * p2 - j * p3) / (j + 1.0);
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            z1 = z;
            z = z1 - p1 / pp;
        } while (fabs(z - z1) > 1e-15);
        x[i] = -z;
        x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
}

static double alpha_g_running_q2(double q2_gev2) {
    if (q2_gev2 <= 1e-12) return ALPHA_G;
    double q = sqrt(q2_gev2);
    const double mf[7] = {0.000510999, 0.105658, 0.140, 1.27, 1.77686, 4.18, 172.69};
    const double sq2[7] = {1.0, 1.0, 2.0, 4.0 / 3.0, 1.0, 1.0 / 3.0, 4.0 / 3.0};
    double inv_ae = ALPHA_E_INV;
    for (int i = 0; i < 7; i++) {
        if (q > mf[i]) {
            inv_ae -= (2.0 / (3.0 * M_PI)) * sq2[i] * log(q / mf[i]);
        }
    }
    if (inv_ae < 100.0) inv_ae = 100.0;
    return 0.25 * inv_ae;
}

static inline double core_ff_prod(double q2, double R_inv_gev) {
    return 1.0 / (1.0 + q2 * R_inv_gev * R_inv_gev);
}

static double bessel_k1(double x) {
    if (x <= 1e-8) return 1.0 / x;
    if (x > 50.0) return sqrt(M_PI / (2.0 * x)) * exp(-x) * (1.0 + 3.0 / (8.0 * x));
    if (x <= 2.0) {
        double t = (x * x) / 4.0;
        double y = (x / 3.75) * (x / 3.75);
        double i1 = x * (0.5 + y * (0.87890594 + y * (0.51498869 + y * (0.15084934
                    + y * (0.02658733 + y * (0.00301532 + y * 0.00032411))))));
        double k1 = (log(x / 2.0) * i1) + (1.0 / x) * (1.0 + t * (0.15443144
                    + t * (-0.67278579 + t * (-0.18156897 + t * (-0.01919402
                    + t * (-0.00110404 + t * (-0.00004686)))))));
        return k1;
    } else {
        double t = 2.0 / x;
        return (exp(-x) / sqrt(x)) * (1.25331414 + t * (0.23498619
                + t * (-0.03655620 + t * (0.01504268 + t * (-0.00780353
                + t * (0.00325614 + t * (-0.00068245)))))));
    }
}

/* -------------------------------------------------------------------------
 * PART 1: Coupled 4D Euclidean Dyson-Schwinger Gap Solver
 * ------------------------------------------------------------------------- */
typedef struct {
    int n_p;
    double *p;
    double *wp;
    double *A;
    double *B;
    double m_phys_ir;
    double b_ir_unrenorm;
} DseSolution;

static DseSolution solve_dse_gap(double m1_gev, double R_inv_gev, int renormalize_ir) {
    const int n_p = 96;
    const int n_u = 48;
    DseSolution sol;
    sol.n_p = n_p;
    sol.p = calloc(n_p, sizeof(double));
    sol.wp = calloc(n_p, sizeof(double));
    sol.A = calloc(n_p, sizeof(double));
    sol.B = calloc(n_p, sizeof(double));

    double tx[96], tw[96], ux[48], uw[48];
    gauss_legendre(n_p, tx, tw);
    gauss_legendre(n_u, ux, uw);

    double p_scale = fmax(m1_gev, 1.0 / R_inv_gev);
    for (int i = 0; i < n_p; i++) {
        sol.p[i] = p_scale * (1.0 + tx[i]) / (1.0 - tx[i]);
        sol.wp[i] = p_scale * 2.0 / ((1.0 - tx[i]) * (1.0 - tx[i])) * tw[i];
        sol.A[i] = 1.0;
        sol.B[i] = m1_gev;
    }

    double *A_un = calloc(n_p, sizeof(double));
    double *B_un = calloc(n_p, sizeof(double));
    double *A_next = calloc(n_p, sizeof(double));
    double *B_next = calloc(n_p, sizeof(double));
    for (int i = 0; i < n_p; i++) { A_un[i] = 1.0; B_un[i] = m1_gev; }

    for (int iter = 0; iter < 120; iter++) {
        #pragma omp parallel for schedule(static)
        for (int ip = 0; ip < n_p; ip++) {
            double p = sol.p[ip];
            double p2 = p * p;
            double sum_b = 0.0, sum_a = 0.0;
            for (int ik = 0; ik < n_p; ik++) {
                double k = sol.p[ik];
                double k2 = k * k;
                double denom = k2 * A_un[ik] * A_un[ik] + B_un[ik] * B_un[ik];
                double k3_dk = (k2 * k * sol.wp[ik]) / (8.0 * M_PI * M_PI * M_PI);
                double ang_b = 0.0, ang_a = 0.0;
                for (int iu = 0; iu < n_u; iu++) {
                    double u = ux[iu];
                    double w4 = uw[iu] * sqrt(fmax(1.0 - u * u, 0.0));
                    double pk = p * k * u;
                    double q2 = p2 + k2 - 2.0 * pk;
                    if (q2 < 1e-18) continue;
                    double ag = alpha_g_running_q2(q2);
                    double ff = core_ff_prod(q2, R_inv_gev);
                    double d_prop = (4.0 * M_PI * ag * ff) / q2;
                    ang_b += w4 * (3.0 * d_prop);
                    double num_a = pk + 2.0 * (p2 - pk) * (pk - k2) / q2;
                    ang_a += w4 * d_prop * (num_a / p2);
                }
                sum_b += k3_dk * ang_b * (B_un[ik] / denom);
                sum_a += k3_dk * ang_a * (A_un[ik] / denom);
            }
            B_next[ip] = m1_gev + sum_b;
            A_next[ip] = 1.0 + sum_a;
        }
        double err = 0.0;
        for (int i = 0; i < n_p; i++) {
            err = fmax(err, fabs(B_next[i] - B_un[i]) / fmax(B_un[i], 1.0));
            A_un[i] = 0.5 * A_un[i] + 0.5 * A_next[i];
            B_un[i] = 0.5 * B_un[i] + 0.5 * B_next[i];
        }
        if (err < 1e-8) break;
    }
    sol.b_ir_unrenorm = B_un[0] / A_un[0];

    if (!renormalize_ir) {
        memcpy(sol.A, A_un, n_p * sizeof(double));
        memcpy(sol.B, B_un, n_p * sizeof(double));
        sol.m_phys_ir = sol.b_ir_unrenorm;
    } else {
        for (int iter = 0; iter < 150; iter++) {
            double *sig_a = A_next;
            double *sig_b = B_next;
            #pragma omp parallel for schedule(static)
            for (int ip = 0; ip < n_p; ip++) {
                double p = sol.p[ip];
                double p2 = p * p;
                double sum_b = 0.0, sum_a = 0.0;
                for (int ik = 0; ik < n_p; ik++) {
                    double k = sol.p[ik];
                    double k2 = k * k;
                    double denom = k2 * sol.A[ik] * sol.A[ik] + sol.B[ik] * sol.B[ik];
                    double k3_dk = (k2 * k * sol.wp[ik]) / (8.0 * M_PI * M_PI * M_PI);
                    double ang_b = 0.0, ang_a = 0.0;
                    for (int iu = 0; iu < n_u; iu++) {
                        double u = ux[iu];
                        double w4 = uw[iu] * sqrt(fmax(1.0 - u * u, 0.0));
                        double pk = p * k * u;
                        double q2 = p2 + k2 - 2.0 * pk;
                        if (q2 < 1e-18) continue;
                        double ag = alpha_g_running_q2(q2);
                        double ff = core_ff_prod(q2, R_inv_gev);
                        double d_prop = (4.0 * M_PI * ag * ff) / q2;
                        ang_b += w4 * (3.0 * d_prop);
                        double num_a = pk + 2.0 * (p2 - pk) * (pk - k2) / q2;
                        ang_a += w4 * d_prop * (num_a / p2);
                    }
                    sum_b += k3_dk * ang_b * (sol.B[ik] / denom);
                    sum_a += k3_dk * ang_a * (sol.A[ik] / denom);
                }
                sig_b[ip] = sum_b;
                sig_a[ip] = sum_a;
            }
            double z2 = 1.0 - sig_a[0];
            double z2_m0 = m1_gev - sig_b[0];
            double err = 0.0;
            for (int i = 0; i < n_p; i++) {
                double an = fmax(z2 + sig_a[i], 0.1);
                double bn = fmax(z2_m0 + sig_b[i], 1.0);
                err = fmax(err, fabs(bn - sol.B[i]) / m1_gev);
                sol.A[i] = 0.4 * sol.A[i] + 0.6 * an;
                sol.B[i] = 0.4 * sol.B[i] + 0.6 * bn;
            }
            if (err < 1e-8) break;
        }
        sol.m_phys_ir = sol.B[0] / sol.A[0];
    }

    free(A_un); free(B_un); free(A_next); free(B_next);
    return sol;
}

/* -------------------------------------------------------------------------
 * PART 2: 4D Euclidean Rainbow-Ladder BSE
 * ------------------------------------------------------------------------- */
typedef struct { double re, im; } cpx;
static inline cpx c_add(cpx a, cpx b) { return (cpx){a.re + b.re, a.im + b.im}; }
static inline cpx c_mul(cpx a, cpx b) { return (cpx){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
static inline cpx c_scale(cpx a, double s) { return (cpx){a.re * s, a.im * s}; }

typedef struct { cpx m[4][4]; } Mat4;

static Mat4 mat4_zero(void) { Mat4 r; memset(&r, 0, sizeof(r)); return r; }
static Mat4 mat4_add(Mat4 a, Mat4 b) {
    Mat4 r;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) r.m[i][j] = c_add(a.m[i][j], b.m[i][j]);
    return r;
}
static Mat4 mat4_scale(Mat4 a, cpx s) {
    Mat4 r;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) r.m[i][j] = c_mul(a.m[i][j], s);
    return r;
}
static Mat4 mat4_mul(Mat4 a, Mat4 b) {
    Mat4 r = mat4_zero();
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++)
            for (int j = 0; j < 4; j++)
                r.m[i][j] = c_add(r.m[i][j], c_mul(a.m[i][k], b.m[k][j]));
    return r;
}
static cpx mat4_trace(Mat4 a) {
    cpx s = {0.0, 0.0};
    for (int i = 0; i < 4; i++) s = c_add(s, a.m[i][i]);
    return s;
}

static void build_euclidean_gammas(Mat4 g[4], Mat4 *g5, Mat4 *id4) {
    *id4 = mat4_zero();
    for (int i = 0; i < 4; i++) id4->m[i][i] = (cpx){1.0, 0.0};
    for (int mu = 0; mu < 4; mu++) g[mu] = mat4_zero();
    g[0].m[0][3] = (cpx){0, -1}; g[0].m[1][2] = (cpx){0, -1};
    g[0].m[2][1] = (cpx){0,  1}; g[0].m[3][0] = (cpx){0,  1};
    g[1].m[0][3] = (cpx){-1, 0}; g[1].m[1][2] = (cpx){ 1, 0};
    g[1].m[2][1] = (cpx){ 1, 0}; g[1].m[3][0] = (cpx){-1, 0};
    g[2].m[0][2] = (cpx){0, -1}; g[2].m[1][3] = (cpx){0,  1};
    g[2].m[2][0] = (cpx){0,  1}; g[2].m[3][1] = (cpx){0, -1};
    g[3].m[0][0] = (cpx){1, 0};  g[3].m[1][1] = (cpx){1, 0};
    g[3].m[2][2] = (cpx){-1, 0}; g[3].m[3][3] = (cpx){-1, 0};
    *g5 = mat4_mul(mat4_mul(g[0], g[1]), mat4_mul(g[2], g[3]));
}

static cpx *build_bare_bse_kernel_0mp(
    double m1, double R_inv_gev, int landau_gauge, int spatial_3d_ff,
    int n_p, int n_z, double *p_grid_out
) {
    Mat4 g[4], g5, id4;
    build_euclidean_gammas(g, &g5, &id4);

    double *tx = calloc(n_p, sizeof(double)), *tw = calloc(n_p, sizeof(double));
    double *zx = calloc(n_z, sizeof(double)), *zw = calloc(n_z, sizeof(double));
    double cth_x[16], cth_w[16];
    const int n_th = 16;
    gauss_legendre(n_p, tx, tw);
    gauss_legendre(n_z, zx, zw);
    gauss_legendre(n_th, cth_x, cth_w);

    double p_scale = sqrt(m1 / R_inv_gev);
    double *wp_grid = calloc(n_p, sizeof(double));
    for (int i = 0; i < n_p; i++) {
        p_grid_out[i] = p_scale * (1.0 + tx[i]) / (1.0 - tx[i]);
        wp_grid[i] = p_scale * 2.0 / ((1.0 - tx[i]) * (1.0 - tx[i])) * tw[i];
    }

    Mat4 Bp[4];
    Bp[0] = g5;
    Bp[1] = mat4_scale(mat4_mul(g[3], g5), (cpx){0.0, 1.0});
    Bp[2] = mat4_scale(mat4_mul(g[2], g5), (cpx){0.0, 1.0});
    Bp[3] = mat4_scale(mat4_mul(mat4_mul(g[2], g[3]), g5), (cpx){0.0, 1.0});

    int N = 4 * n_p * n_z;
    cpx *V_mat = calloc((size_t)N * (size_t)N, sizeof(cpx));

    #pragma omp parallel for collapse(2) schedule(dynamic)
    for (int ip = 0; ip < n_p; ip++) {
        for (int iz = 0; iz < n_z; iz++) {
            double p = p_grid_out[ip];
            double zp = zx[iz];
            double sp = sqrt(fmax(1.0 - zp * zp, 0.0));
            double p_vec[4] = {0.0, 0.0, p * sp, p * zp};

            for (int ik = 0; ik < n_p; ik++) {
                double k = p_grid_out[ik];
                double k3_dk = (k * k * k * wp_grid[ik]) / (8.0 * M_PI * M_PI * M_PI);

                for (int jz = 0; jz < n_z; jz++) {
                    double zk = zx[jz];
                    double sk = sqrt(fmax(1.0 - zk * zk, 0.0));
                    double wz4 = zw[jz] * sk;

                    cpx accum[4][4];
                    memset(accum, 0, sizeof(accum));

                    for (int ith = 0; ith < n_th; ith++) {
                        double cth = cth_x[ith];
                        double sth = sqrt(fmax(1.0 - cth * cth, 0.0));
                        double wth = cth_w[ith];

                        double k_vec[4] = {k * sk * sth, 0.0, k * sk * cth, k * zk};
                        double q_vec[4] = {
                            p_vec[0] - k_vec[0], p_vec[1] - k_vec[1],
                            p_vec[2] - k_vec[2], p_vec[3] - k_vec[3]
                        };
                        double q2 = q_vec[0]*q_vec[0] + q_vec[1]*q_vec[1] + q_vec[2]*q_vec[2] + q_vec[3]*q_vec[3];
                        if (q2 < 1e-18) continue;

                        Mat4 gk_hat = mat4_add(
                            mat4_scale(g[0], (cpx){sth, 0.0}),
                            mat4_scale(g[2], (cpx){cth, 0.0})
                        );
                        Mat4 Bk[4];
                        Bk[0] = g5;
                        Bk[1] = mat4_scale(mat4_mul(g[3], g5), (cpx){0.0, 1.0});
                        Bk[2] = mat4_scale(mat4_mul(gk_hat, g5), (cpx){0.0, 1.0});
                        Bk[3] = mat4_scale(mat4_mul(mat4_mul(gk_hat, g[3]), g5), (cpx){0.0, 1.0});

                        double ag = alpha_g_running_q2(q2);
                        double q_ff2 = spatial_3d_ff
                            ? (q_vec[0]*q_vec[0] + q_vec[1]*q_vec[1] + q_vec[2]*q_vec[2])
                            : q2;
                        double ff = core_ff_prod(q_ff2, R_inv_gev);
                        double pref = -4.0 * M_PI * ag * ff / q2 * wth;

                        Mat4 q_slash = mat4_zero();
                        if (landau_gauge) {
                            for (int mu = 0; mu < 4; mu++)
                                q_slash = mat4_add(q_slash, mat4_scale(g[mu], (cpx){q_vec[mu], 0.0}));
                        }

                        for (int c = 0; c < 4; c++) {
                            Mat4 M_sum = mat4_zero();
                            for (int mu = 0; mu < 4; mu++) {
                                M_sum = mat4_add(M_sum, mat4_mul(mat4_mul(g[mu], Bk[c]), g[mu]));
                            }
                            if (landau_gauge) {
                                Mat4 lp = mat4_scale(mat4_mul(mat4_mul(q_slash, Bk[c]), q_slash), (cpx){-1.0 / q2, 0.0});
                                M_sum = mat4_add(M_sum, lp);
                            }
                            for (int a = 0; a < 4; a++) {
                                cpx tr = mat4_trace(mat4_mul(Bp[a], M_sum));
                                accum[a][c] = c_add(accum[a][c], c_scale(tr, 0.25 * pref));
                            }
                        }
                    }

                    double meas = k3_dk * wz4;
                    for (int a = 0; a < 4; a++) {
                        int row = ((ip * n_z) + iz) * 4 + a;
                        for (int c = 0; c < 4; c++) {
                            int col = ((ik * n_z) + jz) * 4 + c;
                            V_mat[(size_t)row * N + col] = c_scale(accum[a][c], meas);
                        }
                    }
                }
            }
        }
    }

    free(tx); free(tw); free(zx); free(zw); free(wp_grid);
    return V_mat;
}

static double eval_bse_lambda_from_bare(
    const cpx *V_mat, const double *p_grid, const double *zx,
    double M_B, double m1, double m2, int n_p, int n_z
) {
    Mat4 g[4], g5, id4;
    build_euclidean_gammas(g, &g5, &id4);
    Mat4 B0[4];
    B0[0] = g5;
    B0[1] = mat4_scale(mat4_mul(g[3], g5), (cpx){0.0, 1.0});
    B0[2] = mat4_scale(mat4_mul(g[2], g5), (cpx){0.0, 1.0});
    B0[3] = mat4_scale(mat4_mul(mat4_mul(g[2], g[3]), g5), (cpx){0.0, 1.0});

    double eta1 = m1 / (m1 + m2);
    double eta2 = m2 / (m1 + m2);
    int n_blk = n_p * n_z;
    int N = 4 * n_blk;

    cpx (*P_blk)[4][4] = calloc(n_blk, sizeof(*P_blk));
    for (int ik = 0; ik < n_p; ik++) {
        double k = p_grid[ik];
        for (int jz = 0; jz < n_z; jz++) {
            double zk = zx[jz];
            double sk = sqrt(fmax(1.0 - zk * zk, 0.0));
            double ks = k * sk;
            double k4 = k * zk;

            cpx p1_4 = {k4, +eta1 * M_B};
            cpx p2_4 = {-k4, +eta2 * M_B};
            double ks2 = ks * ks;
            cpx d1 = c_add((cpx){ks2 + m1 * m1, 0.0}, c_mul(p1_4, p1_4));
            cpx d2 = c_add((cpx){ks2 + m2 * m2, 0.0}, c_mul(p2_4, p2_4));
            cpx d12 = c_mul(d1, d2);
            double d12_norm2 = d12.re * d12.re + d12.im * d12.im;
            cpx inv_d12 = {d12.re / d12_norm2, -d12.im / d12_norm2};

            Mat4 N1 = mat4_scale(id4, (cpx){m1, 0.0});
            N1 = mat4_add(N1, mat4_scale(g[2], (cpx){0.0, -ks}));
            N1 = mat4_add(N1, mat4_scale(g[3], c_mul((cpx){0.0, -1.0}, p1_4)));

            Mat4 N2 = mat4_scale(id4, (cpx){m2, 0.0});
            N2 = mat4_add(N2, mat4_scale(g[2], (cpx){0.0, -ks}));
            N2 = mat4_add(N2, mat4_scale(g[3], c_mul((cpx){0.0, +1.0}, p2_4)));

            int blk = ik * n_z + jz;
            for (int b = 0; b < 4; b++) {
                Mat4 Chi = mat4_scale(mat4_mul(mat4_mul(N1, B0[b]), N2), inv_d12);
                for (int c = 0; c < 4; c++) {
                    P_blk[blk][c][b] = c_scale(mat4_trace(mat4_mul(B0[c], Chi)), 0.25);
                }
            }
        }
    }

    cpx *v = calloc(N, sizeof(cpx));
    cpx *w_tmp = calloc(N, sizeof(cpx));
    cpx *v_next = calloc(N, sizeof(cpx));
    for (int i = 0; i < N; i++) v[i] = (cpx){(i % 4 <= 1) ? 1.0 : 0.1, 0.0};

    double lam_re = 0.0;
    for (int it = 0; it < 120; it++) {
        for (int blk = 0; blk < n_blk; blk++) {
            for (int c = 0; c < 4; c++) {
                cpx s = {0.0, 0.0};
                for (int b = 0; b < 4; b++) {
                    s = c_add(s, c_mul(P_blk[blk][c][b], v[4 * blk + b]));
                }
                w_tmp[4 * blk + c] = s;
            }
        }
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < N; i++) {
            cpx s = {0.0, 0.0};
            const cpx *row_ptr = &V_mat[(size_t)i * N];
            for (int j = 0; j < N; j++) s = c_add(s, c_mul(row_ptr[j], w_tmp[j]));
            v_next[i] = s;
        }
        cpx num = {0.0, 0.0};
        double den = 0.0, nrm2 = 0.0;
        for (int i = 0; i < N; i++) {
            cpx vc = {v[i].re, -v[i].im};
            num = c_add(num, c_mul(vc, v_next[i]));
            den += v[i].re * v[i].re + v[i].im * v[i].im;
            nrm2 += v_next[i].re * v_next[i].re + v_next[i].im * v_next[i].im;
        }
        double nrm = sqrt(nrm2);
        double diff = fabs(num.re / den - lam_re);
        lam_re = num.re / den;
        for (int i = 0; i < N; i++) v[i] = c_scale(v_next[i], 1.0 / nrm);
        if (it > 12 && diff < 1e-7) break;
    }

    free(P_blk); free(v); free(w_tmp); free(v_next);
    return lam_re;
}

static double solve_bse_mass(double m1, double m2, double R_inv_gev, int landau_gauge, int spatial_3d_ff) {
    const int np = 44, nz = 18;
    double p_grid[44], zx[18], zw[18];
    gauss_legendre(nz, zx, zw);
    cpx *V_mat = build_bare_bse_kernel_0mp(m1, R_inv_gev, landau_gauge, spatial_3d_ff, np, nz, p_grid);

    double m_thresh = m1 + m2;
    double m_hi = m_thresh - 2.0;
    double l_hi = eval_bse_lambda_from_bare(V_mat, p_grid, zx, m_hi, m1, m2, np, nz);
    if (l_hi < 1.0) { free(V_mat); return -1.0; }

    double m_lo = m2 - m1 + 20.0;
    double l_lo = eval_bse_lambda_from_bare(V_mat, p_grid, zx, m_lo, m1, m2, np, nz);
    if (l_lo > 1.0) { free(V_mat); return -2.0; }

    for (int iter = 0; iter < 20; iter++) {
        double m_mid = 0.5 * (m_lo + m_hi);
        double l_mid = eval_bse_lambda_from_bare(V_mat, p_grid, zx, m_mid, m1, m2, np, nz);
        if (l_mid > 1.0) {
            m_hi = m_mid;
        } else {
            m_lo = m_mid;
        }
        if (m_hi - m_lo < 0.25) break;
    }
    free(V_mat);
    return 0.5 * (m_lo + m_hi);
}

/* -------------------------------------------------------------------------
 * PART 3: All-Orders Feynman-Schwinger 4D Worldline Monte Carlo
 * ------------------------------------------------------------------------- */
typedef struct { uint64_t s; } Rng;
static inline double rng_u01(Rng *r) {
    r->s ^= r->s >> 12;
    r->s ^= r->s << 25;
    r->s ^= r->s >> 27;
    return ((r->s * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}
static inline double rng_norm(Rng *r) {
    double u1 = fmax(rng_u01(r), 1e-15), u2 = rng_u01(r);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

#define NTAB 8192
static double d4_tab[NTAB];
static const double D4_UMAX = 40.0;

static void init_d4_table(void) {
    for (int i = 0; i < NTAB; i++) {
        double u = (i + 0.5) * (D4_UMAX / NTAB);
        d4_tab[i] = (1.0 - u * bessel_k1(u)) / (M_PI * u * u);
    }
}

static inline double eval_4pi_d4_reg(double rho2, double R) {
    double inv_R2 = 1.0 / (R * R);
    double u = sqrt(rho2 * inv_R2);
    if (u >= D4_UMAX) return inv_R2 / (M_PI * u * u);
    double idx_f = u * (NTAB / D4_UMAX) - 0.5;
    if (idx_f <= 0.0) return d4_tab[0] * inv_R2;
    int idx = (int)idx_f;
    if (idx >= NTAB - 1) return d4_tab[NTAB - 1] * inv_R2;
    double frac = idx_f - idx;
    return (d4_tab[idx] * (1.0 - frac) + d4_tab[idx + 1] * frac) * inv_R2;
}

#define WL_NT 96

static double wl_action_inst(const double a1[WL_NT][3], const double a2[WL_NT][3], double dt, double R_inv) {
    double s = 0.0;
    for (int t = 0; t < WL_NT; t++) {
        double dx = a1[t][0] - a2[t][0];
        double dy = a1[t][1] - a2[t][1];
        double dz = a1[t][2] - a2[t][2];
        double r = sqrt(dx*dx + dy*dy + dz*dz + 1e-24);
        s += -dt * ALPHA_G * (1.0 - exp(-r / R_inv)) / r;
    }
    return s;
}

static double wl_action_ret(const double a1[WL_NT][3], const double a2[WL_NT][3], double dt, double T_tot, double R_inv) {
    double s = 0.0;
    for (int t1 = 0; t1 < WL_NT; t1++) {
        int t1p = (t1 + 1) % WL_NT, t1m = (t1 + WL_NT - 1) % WL_NT;
        double v1x = (a1[t1p][0] - a1[t1m][0]) / (2.0 * dt);
        double v1y = (a1[t1p][1] - a1[t1m][1]) / (2.0 * dt);
        double v1z = (a1[t1p][2] - a1[t1m][2]) / (2.0 * dt);
        for (int t2 = 0; t2 < WL_NT; t2++) {
            int t2p = (t2 + 1) % WL_NT, t2m = (t2 + WL_NT - 1) % WL_NT;
            double v2x = (a2[t2p][0] - a2[t2m][0]) / (2.0 * dt);
            double v2y = (a2[t2p][1] - a2[t2m][1]) / (2.0 * dt);
            double v2z = (a2[t2p][2] - a2[t2m][2]) / (2.0 * dt);
            double jdot = 1.0 + (v1x*v2x + v1y*v2y + v1z*v2z);

            double dx = a1[t1][0] - a2[t2][0];
            double dy = a1[t1][1] - a2[t2][1];
            double dz = a1[t1][2] - a2[t2][2];
            double r2 = dx*dx + dy*dy + dz*dz;

            double ker = 0.0;
            for (int img = -2; img <= 2; img++) {
                double dtau = (t1 - t2) * dt + img * T_tot;
                ker += eval_4pi_d4_reg(r2 + dtau * dtau + 1e-24, R_inv);
            }
            s += -(dt * dt) * ALPHA_G * jdot * ker;
        }
    }
    return s;
}

static double wl_action_kin(
    const double a1[WL_NT][3], const double a2[WL_NT][3],
    double e1, double e2, double m1, double m2, double dt, double T_tot
) {
    double k1 = 0.0, k2 = 0.0;
    for (int t = 0; t < WL_NT; t++) {
        int tp = (t + 1) % WL_NT;
        for (int d = 0; d < 3; d++) {
            double d1 = a1[tp][d] - a1[t][d];
            double d2 = a2[tp][d] - a2[t][d];
            k1 += d1 * d1;
            k2 += d2 * d2;
        }
    }
    /* Exact proper-time einbein action including temporal winding T_tot / (2 e_a)
     * and measure (2 pi dt e_a)^{-3 (N_t - 1) / 2} (2 pi T_tot e_a)^{-1/2}: */
    double s1 = k1 / (2.0 * dt * e1) + T_tot / (2.0 * e1) + 0.5 * m1 * m1 * T_tot * e1 + (1.5 * (WL_NT - 1) + 0.5) * log(e1);
    double s2 = k2 / (2.0 * dt * e2) + T_tot / (2.0 * e2) + 0.5 * m2 * m2 * T_tot * e2 + (1.5 * (WL_NT - 1) + 0.5) * log(e2);
    return s1 + s2;
}

typedef struct {
    double R_over_lam;
    double e_bind_inst_gev;
    double e_bind_ret_allorders_gev;
    double delta_ret_crossed_gev;
    double stat_err_gev;
} WorldlineResult;

static WorldlineResult run_worldline_comparison(double m1, double m2, double R_inv_gev) {
    const double dt = 0.35 * R_inv_gev;
    const double T_tot = WL_NT * dt;

    const int n_lam = 8;
    double lam_x[8], lam_w[8];
    gauss_legendre(n_lam, lam_x, lam_w);
    double dS_mean[8] = {0}, dS_err[8] = {0};
    double e_inst_est = 0.0;

    #pragma omp parallel for schedule(dynamic)
    for (int il = 0; il < n_lam; il++) {
        double lam = 0.5 * (1.0 + lam_x[il]);
        Rng rng = { 0x9E3779B97F4A7C15ULL ^ ((uint64_t)(il + 1) * 0xBF58476D1CE4E5B9ULL) };

        double x1[WL_NT][3], x2[WL_NT][3];
        double ein1 = 1.0 / m1, ein2 = 1.0 / m2;
        for (int t = 0; t < WL_NT; t++) {
            for (int d = 0; d < 3; d++) {
                x1[t][d] = 0.15 * R_inv_gev * rng_norm(&rng);
                x2[t][d] = 0.03 * R_inv_gev * rng_norm(&rng);
            }
        }

        double s_kin = wl_action_kin(x1, x2, ein1, ein2, m1, m2, dt, T_tot);
        double s_inst = wl_action_inst(x1, x2, dt, R_inv_gev);
        double s_ret = wl_action_ret(x1, x2, dt, T_tot, R_inv_gev);
        double s_tot = s_kin + (1.0 - lam) * s_inst + lam * s_ret;

        int n_therm = 800, n_meas = 2400;
        double step1 = sqrt(dt * ein1) * 0.65;
        double step2 = sqrt(dt * ein2) * 0.65;

        double sum_ds = 0.0, sum_ds2 = 0.0, sum_etot = 0.0;
        int count = 0;

        for (int sw = 0; sw < n_therm + n_meas; sw++) {
            for (int t = 0; t < WL_NT; t++) {
                double o1[3] = {x1[t][0], x1[t][1], x1[t][2]};
                double o2[3] = {x2[t][0], x2[t][1], x2[t][2]};
                for (int d = 0; d < 3; d++) {
                    x1[t][d] += step1 * rng_norm(&rng);
                    x2[t][d] += step2 * rng_norm(&rng);
                }
                double nk = wl_action_kin(x1, x2, ein1, ein2, m1, m2, dt, T_tot);
                double ni = wl_action_inst(x1, x2, dt, R_inv_gev);
                double nr = (lam > 0.0) ? wl_action_ret(x1, x2, dt, T_tot, R_inv_gev) : s_ret;
                double nt = nk + (1.0 - lam) * ni + lam * nr;
                if (nt - s_tot <= 0.0 || rng_u01(&rng) < exp(-(nt - s_tot))) {
                    s_kin = nk; s_inst = ni; s_ret = nr; s_tot = nt;
                } else {
                    for (int d = 0; d < 3; d++) { x1[t][d] = o1[d]; x2[t][d] = o2[d]; }
                }
            }

            double ne1 = ein1 * exp(0.04 * rng_norm(&rng));
            double ne2 = ein2 * exp(0.04 * rng_norm(&rng));
            double nk_e = wl_action_kin(x1, x2, ne1, ne2, m1, m2, dt, T_tot);
            double nt_e = nk_e + (1.0 - lam) * s_inst + lam * s_ret;
            if (nt_e - s_tot <= 0.0 || rng_u01(&rng) < exp(-(nt_e - s_tot))) {
                ein1 = ne1; ein2 = ne2; s_kin = nk_e; s_tot = nt_e;
                step1 = sqrt(dt * ein1) * 0.65;
                step2 = sqrt(dt * ein2) * 0.65;
            }

            double cm[3] = {0, 0, 0};
            for (int t = 0; t < WL_NT; t++)
                for (int d = 0; d < 3; d++) cm[d] += (m1 * x1[t][d] + m2 * x2[t][d]) / ((m1 + m2) * WL_NT);
            for (int t = 0; t < WL_NT; t++)
                for (int d = 0; d < 3; d++) { x1[t][d] -= cm[d]; x2[t][d] -= cm[d]; }

            if (sw >= n_therm && (sw % 4 == 0)) {
                if (lam == 0.0) s_ret = wl_action_ret(x1, x2, dt, T_tot, R_inv_gev);
                double ds_over_T = (s_ret - s_inst) / T_tot;
                sum_ds += ds_over_T;
                sum_ds2 += ds_over_T * ds_over_T;
                /* Exact proper-time energy estimator (subtracting 3/(2 T_tot) thermal CM drift) */
                sum_etot += (1.0 / ein1) + (1.0 / ein2) + (s_inst / T_tot) - (1.5 / T_tot);
                count++;
            }
        }
        double mean = sum_ds / count;
        double var = fmax(sum_ds2 / count - mean * mean, 0.0);
        dS_mean[il] = mean;
        dS_err[il] = sqrt(var / count);
        if (il == 0) e_inst_est = (m1 + m2) - (sum_etot / count);
    }

    double delta_m = 0.0, var_m = 0.0;
    for (int il = 0; il < n_lam; il++) {
        double w = 0.5 * lam_w[il];
        delta_m += w * dS_mean[il];
        var_m += (w * dS_err[il]) * (w * dS_err[il]);
    }
    WorldlineResult res;
    res.R_over_lam = R_inv_gev * m1;
    res.e_bind_inst_gev = e_inst_est;
    res.delta_ret_crossed_gev = -delta_m;
    res.e_bind_ret_allorders_gev = e_inst_est - delta_m;
    res.stat_err_gev = sqrt(var_m);
    return res;
}

int main(void) {
    init_d4_table();
    const double m1 = 1500.0;
    const double m2 = 10000.0;

    printf("{\n  \"dse_gap\": [\n");
    const double r_list[5] = {1.14, 12.0, 20.0, 30.0, 45.0};
    for (int i = 0; i < 5; i++) {
        double R_inv = r_list[i] / m1;
        DseSolution dse = solve_dse_gap(m1, R_inv, 1);
        printf("    {\"R_over_lambda_c1\": %.2f, \"unrenorm_M_dyn_IR_GeV\": %.2f, \"renorm_A_UV\": %.5f, \"renorm_M_UV_GeV\": %.2f}%s\n",
               r_list[i], dse.b_ir_unrenorm, dse.A[dse.n_p - 1], dse.B[dse.n_p - 1] / dse.A[dse.n_p - 1],
               (i < 4) ? "," : "");
        free(dse.p); free(dse.wp); free(dse.A); free(dse.B);
    }
    fflush(stdout);

    printf("  ],\n  \"bse_4d_0mp\": [\n");
    const double r_bse[5] = {16.0, 20.0, 25.0, 35.0, 50.0};
    for (int i = 0; i < 5; i++) {
        double R_inv = r_bse[i] / m1;
        double mb_landau_4d = solve_bse_mass(m1, m2, R_inv, 1, 0);
        double mb_feynman_4d = solve_bse_mass(m1, m2, R_inv, 0, 0);
        double mb_landau_3d = solve_bse_mass(m1, m2, R_inv, 1, 1);
        double mb_feynman_3d = solve_bse_mass(m1, m2, R_inv, 0, 1);
        printf("    {\"R_over_lambda_c1\": %.1f, \"E_bind_4dFF_landau_GeV\": %.2f, \"E_bind_4dFF_feynman_GeV\": %.2f, \"E_bind_3dSolitonFF_landau_GeV\": %.2f, \"E_bind_3dSolitonFF_feynman_GeV\": %.2f}%s\n",
               r_bse[i],
               (mb_landau_4d > 0 ? (m1 + m2 - mb_landau_4d) : mb_landau_4d),
               (mb_feynman_4d > 0 ? (m1 + m2 - mb_feynman_4d) : mb_feynman_4d),
               (mb_landau_3d > 0 ? (m1 + m2 - mb_landau_3d) : mb_landau_3d),
               (mb_feynman_3d > 0 ? (m1 + m2 - mb_feynman_3d) : mb_feynman_3d),
               (i < 4) ? "," : "");
        fflush(stdout);
    }

    printf("  ],\n  \"worldline_all_orders\": [\n");
    const double r_wl[4] = {20.0, 25.0, 35.0, 50.0};
    for (int i = 0; i < 4; i++) {
        double R_inv = r_wl[i] / m1;
        WorldlineResult wl = run_worldline_comparison(m1, m2, R_inv);
        printf("    {\"R_over_lambda_c1\": %.1f, \"E_bind_static_GeV\": %.2f, \"E_bind_allorders_ret_GeV\": %.2f, \"delta_ret_crossed_GeV\": %.2f, \"stat_err_GeV\": %.2f}%s\n",
               wl.R_over_lam, wl.e_bind_inst_gev, wl.e_bind_ret_allorders_gev,
               wl.delta_ret_crossed_gev, wl.stat_err_gev,
               (i < 3) ? "," : "");
        fflush(stdout);
    }
    printf("  ]\n}\n");
    return 0;
}
