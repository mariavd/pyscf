/* Copyright 2026 The PySCF Developers. All Rights Reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
 */

/*
 * Three-center Coulomb integrals (w_i^* w_j | P) with London orbitals
 *      w_i = chi_i exp(-i A_i.r)
 * and real, spherical auxiliary functions P.
 *
 * McMurchie-Davidson scheme. With k = A_i - A_j and p = a + b, the product of
 * two primitives times exp(i k.r) is a Gaussian at the complex center
 * P1 = P + i k/(2p), times exp(i k.P - k^2/4p). The recursions for the
 * Hermite expansion and for the Hermite Coulomb integrals hold unchanged.
 *
 * A spherical auxiliary function is a solid harmonic of the gradient acting on
 * an s-type Gaussian: Y_l(r) exp(-q r^2) = (2q)^{-l} Y_l(d/dC) exp(-q r^2)
 */

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include "cint.h"
#include "config.h"
#include "gto/zboys.h"

#define LMAX_AO  6
#define LMAX_AUX 8
/* the derivatives need one more */
#define LMAX_E   (LMAX_AO + 1)
#define LMAX_TOT (2*LMAX_AO + 1 + LMAX_AUX)
#define NHERM(l) (((l)+1)*((l)+2)*((l)+3)/6)
#define NCART(l) (((l)+1)*((l)+2)/2)
#define MAX(x, y) ((x) > (y) ? (x) : (y))
#define BAS1(slot, i) bas[BAS_SLOTS*(i)+(slot)]

/* Hermite indices ordered by total degree */
static int htuv[NHERM(LMAX_TOT)][3];
static int hidx[LMAX_TOT+1][LMAX_TOT+1][LMAX_TOT+1];
/* R_{h} = X_dir R_{h1} + fac R_{h2} */
static int hdir[NHERM(LMAX_TOT)], h1[NHERM(LMAX_TOT)], h2[NHERM(LMAX_TOT)];
static double hfac[NHERM(LMAX_TOT)];

__attribute__((constructor))
static void init_hermite(void)
{
        int l, t, u, v, n = 0;
        for (l = 0; l <= LMAX_TOT; l++) {
        for (t = l; t >= 0; t--) {
        for (u = l-t; u >= 0; u--) {
                v = l - t - u;
                htuv[n][0] = t; htuv[n][1] = u; htuv[n][2] = v;
                hidx[t][u][v] = n;
                hdir[n] = 0; h1[n] = 0; h2[n] = 0; hfac[n] = 0;
                if (l > 0) {
                        int d = t > 0 ? 0 : (u > 0 ? 1 : 2);
                        int c[3] = {t, u, v};
                        c[d]--;
                        hdir[n] = d;
                        h1[n] = hidx[c[0]][c[1]][c[2]];
                        if (c[d] > 0) {
                                hfac[n] = c[d];
                                c[d]--;
                                h2[n] = hidx[c[0]][c[1]][c[2]];
                        }
                }
                n++;
        } } }
}

/* E[i][j][t] for one Cartesian direction, without the prefactor */
static void hermite_e(double complex e[LMAX_E+1][LMAX_E+1][2*LMAX_E+1],
                      int li, int lj, double p,
                      double complex xpa, double complex xpb)
{
        double hp = .5 / p;
        int i, j, t;
        memset(e, 0, sizeof(double complex) * (LMAX_E+1)*(LMAX_E+1)*(2*LMAX_E+1));
        e[0][0][0] = 1;
        for (i = 0; i <= li; i++) {
                if (i > 0) {
                        for (t = 0; t <= i; t++) {
                                e[i][0][t] = xpa * e[i-1][0][t];
                                if (t > 0) e[i][0][t] += hp * e[i-1][0][t-1];
                                if (t < i) e[i][0][t] += (t+1) * e[i-1][0][t+1];
                        }
                }
                for (j = 1; j <= lj; j++) {
                        for (t = 0; t <= i+j; t++) {
                                e[i][j][t] = xpb * e[i][j-1][t];
                                if (t > 0) e[i][j][t] += hp * e[i][j-1][t-1];
                                if (t < i+j) e[i][j][t] += (t+1) * e[i][j-1][t+1];
                        }
                }
        }
}

/* Hermite Coulomb integrals up to degree l, times fac * exp(logfac) */
static void hermite_r(double complex *r, double complex *buf, int l,
                      double alpha, double complex *x, double fac, double logfac)
{
        double complex f[LMAX_TOT+1];
        double complex z = alpha * (x[0]*x[0] + x[1]*x[1] + x[2]*x[2]);
        double complex *r0 = r, *r1 = buf, *tmp;
        int m, n;
        GTOzboys(f, &z, l, logfac);
        for (m = 0; m <= l; m++) {
                f[m] *= fac;
                fac *= -2 * alpha;
        }
        if (l % 2) { r0 = buf; r1 = r; }
        r0[0] = f[l];
        for (m = l-1; m >= 0; m--) {
                tmp = r0; r0 = r1; r1 = tmp;
                r0[0] = f[m];
                int nh = NHERM(l-m);
                for (n = 1; n < nh; n++) {
                        r0[n] = x[hdir[n]] * r1[h1[n]] + hfac[n] * r1[h2[n]];
                }
        }
}

/*
 * out   : complex [ntril, naux]
 * bas   : AO shells followed by auxiliary shells, all with one contraction
 * phase : A_i for each AO shell
 * c2s   : for each l, matrix [ncart(l), ncomp(l)] from monomials to the AO
 *         components, starting at c2s_loc[l]; c2s_aux likewise for auxiliaries
 */
void GTOint3c2e_london(double complex *out, int nbas, int naux_bas,
                       int *ao_loc, int *aux_loc, double *phase,
                       double *c2s, int *c2s_loc, double *c2s_aux, int *c2s_aux_loc,
                       int *atm, int *bas, double *env)
{
        const size_t naux = aux_loc[naux_bas];
        const int npair = nbas * (nbas + 1) / 2;
        int ncomp = 0;
        int k;
        for (k = 0; k < nbas; k++) {
                ncomp = MAX(ncomp, ao_loc[k+1] - ao_loc[k]);
        }

#pragma omp parallel
{
        int ij, ish, jsh, ksh, ip, jp, kp, i, j, m, n, d, t, u, v;
        double complex ex[3][LMAX_E+1][LMAX_E+1][2*LMAX_E+1];
        double complex *rbuf = malloc(sizeof(double complex) * NHERM(LMAX_TOT) * 2);
        double complex *rtuv = rbuf + NHERM(LMAX_TOT);
        const int maxc = NCART(LMAX_AO);
        const int maxh = NHERM(2*LMAX_AO);
        double complex *hcart = malloc(sizeof(double complex) * maxc*maxc*maxh);
        double complex *hhalf = malloc(sizeof(double complex) * maxc*maxc*maxh);
        double complex *hsph = malloc(sizeof(double complex) * maxc*maxc*maxh);
        double complex *vh = malloc(sizeof(double complex) * maxh * (2*LMAX_AUX+1));
        double complex *block = malloc(sizeof(double complex) * ncomp*ncomp * naux);

#pragma omp for schedule(dynamic, 1)
        for (ij = npair - 1; ij >= 0; ij--) {
                ish = (int)(sqrt(2*ij + .25) - .5 + 1e-7);
                jsh = ij - ish*(ish+1)/2;
                const int li = BAS1(ANG_OF, ish);
                const int lj = BAS1(ANG_OF, jsh);
                const int nci = NCART(li), ncj = NCART(lj);
                const int ni = ao_loc[ish+1] - ao_loc[ish];
                const int nj = ao_loc[jsh+1] - ao_loc[jsh];
                const int lij = li + lj;
                const int nh = NHERM(lij);
                const double *ci = env + BAS1(PTR_COEFF, ish);
                const double *cj = env + BAS1(PTR_COEFF, jsh);
                const double *ai = env + BAS1(PTR_EXP, ish);
                const double *aj = env + BAS1(PTR_EXP, jsh);
                const double *ri = env + atm[ATM_SLOTS*BAS1(ATOM_OF,ish)+PTR_COORD];
                const double *rj = env + atm[ATM_SLOTS*BAS1(ATOM_OF,jsh)+PTR_COORD];
                const double *ti = c2s + c2s_loc[li];
                const double *tj = c2s + c2s_loc[lj];
                double kv[3], rr = 0, kk = 0;
                for (d = 0; d < 3; d++) {
                        kv[d] = phase[ish*3+d] - phase[jsh*3+d];
                        kk += kv[d] * kv[d];
                        rr += (ri[d]-rj[d]) * (ri[d]-rj[d]);
                }
                memset(block, 0, sizeof(double complex) * ni*nj*naux);

                for (ip = 0; ip < BAS1(NPRIM_OF, ish); ip++) {
                for (jp = 0; jp < BAS1(NPRIM_OF, jsh); jp++) {
                        const double p = ai[ip] + aj[jp];
                        const double cc = ci[ip] * cj[jp] * exp(-ai[ip]*aj[jp]/p * rr);
                        /* no screening by the size of cc: the normalization of a diffuse
                         * function of high angular momentum is tiny, its integrals are not */
                        if (cc == 0) continue;
                        double complex pc[3];
                        double kp0 = 0;
                        for (d = 0; d < 3; d++) {
                                double x = (ai[ip]*ri[d] + aj[jp]*rj[d]) / p;
                                kp0 += kv[d] * x;
                                pc[d] = x + kv[d] * .5 / p * _Complex_I;
                                hermite_e(ex[d], li, lj, p, pc[d]-ri[d], pc[d]-rj[d]);
                        }
                        const double complex pref = cc * cexp(kp0*_Complex_I);
                        /* goes with the Boys function, which grows as its inverse */
                        const double logfac = -kk * .25 / p;

                        /* Hermite expansion of the Cartesian pair, then to AO components */
                        int ic = 0;
                        for (int ix = li; ix >= 0; ix--) {
                        for (int iy = li-ix; iy >= 0; iy--, ic++) {
                                int iz = li - ix - iy, jc = 0;
                                for (int jx = lj; jx >= 0; jx--) {
                                for (int jy = lj-jx; jy >= 0; jy--, jc++) {
                                        int jz = lj - jx - jy;
                                        double complex *h = hcart + (ic*ncj+jc)*nh;
                                        for (n = 0; n < nh; n++) {
                                                t = htuv[n][0]; u = htuv[n][1]; v = htuv[n][2];
                                                h[n] = (t > ix+jx || u > iy+jy || v > iz+jz) ? 0 :
                                                        pref * ex[0][ix][jx][t] * ex[1][iy][jy][u] * ex[2][iz][jz][v];
                                        }
                                } }
                        } }
                        memset(hhalf, 0, sizeof(double complex) * ni*ncj*nh);
                        for (ic = 0; ic < nci; ic++) {
                        for (i = 0; i < ni; i++) {
                                double c = ti[ic*ni+i];
                                if (c == 0) continue;
                                for (n = 0; n < ncj*nh; n++) {
                                        hhalf[i*ncj*nh+n] += c * hcart[ic*ncj*nh+n];
                                }
                        } }
                        memset(hsph, 0, sizeof(double complex) * ni*nj*nh);
                        for (i = 0; i < ni; i++) {
                        for (int jc = 0; jc < ncj; jc++) {
                        for (j = 0; j < nj; j++) {
                                double c = tj[jc*nj+j];
                                if (c == 0) continue;
                                for (n = 0; n < nh; n++) {
                                        hsph[(i*nj+j)*nh+n] += c * hhalf[(i*ncj+jc)*nh+n];
                                }
                        } } }

                        for (ksh = 0; ksh < naux_bas; ksh++) {
                                const int kb = nbas + ksh;
                                const int lk = BAS1(ANG_OF, kb);
                                const int nk = 2*lk + 1;
                                const int k0 = aux_loc[ksh];
                                const double *rk = env + atm[ATM_SLOTS*BAS1(ATOM_OF,kb)+PTR_COORD];
                                const double *tk = c2s_aux + c2s_aux_loc[lk];
                                double complex x[3];
                                for (d = 0; d < 3; d++) x[d] = pc[d] - rk[d];
                                memset(vh, 0, sizeof(double complex) * nh*nk);
                                for (kp = 0; kp < BAS1(NPRIM_OF, kb); kp++) {
                                        const double q = env[BAS1(PTR_EXP, kb) + kp];
                                        double fac = 2 * M_PI*M_PI*sqrt(M_PI) / (p*q*sqrt(p+q));
                                        fac *= env[BAS1(PTR_COEFF, kb) + kp];
                                        fac *= pow(-.5/q, lk);
                                        hermite_r(rtuv, rbuf, lij+lk, p*q/(p+q), x, fac, logfac);
                                        for (int kc = 0; kc < NCART(lk); kc++) {
                                                /* htuv has the order of the Cartesian functions */
                                                const int *tk3 = htuv[(lk > 0 ? NHERM(lk-1) : 0) + kc];
                                                for (m = 0; m < nk; m++) {
                                                        double c = tk[kc*nk+m];
                                                        if (c == 0) continue;
                                                        for (n = 0; n < nh; n++) {
                                                                vh[m*nh+n] += c * rtuv[hidx[htuv[n][0]+tk3[0]][htuv[n][1]+tk3[1]][htuv[n][2]+tk3[2]]];
                                                        }
                                                }
                                        }
                                }
                                for (i = 0; i < ni*nj; i++) {
                                for (m = 0; m < nk; m++) {
                                        double complex s = 0;
                                        for (n = 0; n < nh; n++) {
                                                s += hsph[i*nh+n] * vh[m*nh+n];
                                        }
                                        block[i*naux+k0+m] += s;
                                } }
                        }
                } }

                for (i = 0; i < ni; i++) {
                for (j = 0; j < nj; j++) {
                        size_t i1 = ao_loc[ish] + i;
                        size_t j1 = ao_loc[jsh] + j;
                        if (j1 > i1) continue;
                        memcpy(out + (i1*(i1+1)/2 + j1) * naux,
                               block + (i*nj+j) * naux, sizeof(double complex) * naux);
                } }
        }
        free(rbuf); free(hcart); free(hhalf); free(hsph); free(vh); free(block);
}
}

/* out[n] += fac * in[n] for real fac */
static inline void axpy_real(double complex *out, double fac, double complex *in, int n)
{
        double *o = (double *)out, *x = (double *)in;
        int i;
#pragma omp simd
        for (i = 0; i < 2*n; i++) o[i] += fac * x[i];
}

/* out[n] += fac * in[n] */
static inline void axpy_cplx(double complex *out, double complex fac, double complex *in, int n)
{
        double *o = (double *)out, *x = (double *)in;
        const double a = creal(fac), b = cimag(fac);
        int i;
#pragma omp simd
        for (i = 0; i < n; i++) {
                o[2*i  ] += a * x[2*i] - b * x[2*i+1];
                o[2*i+1] += a * x[2*i+1] + b * x[2*i];
        }
}

static inline double real_of_product(double complex a, double complex b)
{
        return creal(a) * creal(b) - cimag(a) * cimag(b);
}

/* ncart(la)*ncart(lb) by nh from ni*nj by nh, the transpose of the transformation
 * from monomials to AO components */
static void back_to_cart(double complex *out, double complex *buf, double complex *in,
                         const double *ti, const double *tj,
                         int nci, int ncj, int ni, int nj, int nh)
{
        int i, j, ic, jc;
        memset(buf, 0, sizeof(double complex) * nci*nj*nh);
        for (ic = 0; ic < nci; ic++) {
        for (i = 0; i < ni; i++) {
                if (ti[ic*ni+i] != 0) {
                        axpy_real(buf + ic*nj*nh, ti[ic*ni+i], in + i*nj*nh, nj*nh);
                }
        } }
        memset(out, 0, sizeof(double complex) * nci*ncj*nh);
        for (ic = 0; ic < nci; ic++) {
        for (jc = 0; jc < ncj; jc++) {
        for (j = 0; j < nj; j++) {
                if (tj[jc*nj+j] != 0) {
                        axpy_real(out + (ic*ncj+jc)*nh, tj[jc*nj+j], buf + (ic*nj+j)*nh, nh);
                }
        } } }
}

/*
 * Derivatives of sum_{ijP} Re[gamma_ijP (w_i^* w_j | P)] with respect to the
 * positions of the atoms, for the AO shells i in [ish0,ish1) and j <= i.
 *
 * The phase of a London orbital depends on the position of its atom,
 *      dw_i/dR = -[grad chi_i + i/2 ((r-R_i) x B) chi_i] exp(-i A_i.r)
 * A further term -i/2 (R_i x B) w_i is left out. It only changes the phase of the
 * function w_i as a whole, and the SCF energy does not depend on that.
 *
 * grad  : [natm,3], is incremented. natm counts the atoms of the AOs and those of the
 *         auxiliary functions separately
 * gamma : complex [ao_loc[ish1]-ao_loc[ish0], ao_loc[nbra], naux]. Only the blocks of
 *         shells with j <= i are read
 * The other arguments are those of GTOint3c2e_london
 */
void GTOint3c2e_london_ip1(double *grad, double complex *gamma, int ish0, int ish1,
                           int natm, double *B, int nbra, int nbas, int naux_bas,
                           int *ao_loc, int *aux_loc, double *phase,
                           double *c2s, int *c2s_loc, double *c2s_aux, int *c2s_aux_loc,
                           int *atm, int *bas, double *env)
{
        const size_t naux = aux_loc[naux_bas];
        const size_t nao = ao_loc[nbra];
        const int pair0 = ish0 * (ish0 + 1) / 2;
        const int pair1 = ish1 * (ish1 + 1) / 2;

#pragma omp parallel
{
        int ij, ish, jsh, ksh, ip, jp, kp, i, j, m, n, d, t, u, v;
        double complex ex[3][LMAX_E+1][LMAX_E+1][2*LMAX_E+1];
        double complex *rbuf = malloc(sizeof(double complex) * NHERM(LMAX_TOT) * 2);
        double complex *rtuv = rbuf + NHERM(LMAX_TOT);
        const int maxc = NCART(LMAX_AO);
        const size_t maxh = NHERM(2*LMAX_AO + 1);
        const size_t blk = sizeof(double complex) * maxc*maxc*maxh;
        /* potentials of the auxiliary density at the pair: one atom, all atoms */
        double complex *xatm = malloc(blk);
        double complex *xall = malloc(blk);
        double complex *xcart = malloc(blk);
        double complex *buf = malloc(blk);
        double complex *vh = malloc(sizeof(double complex) * maxh * (2*LMAX_AUX+1));
        double *g = calloc(natm*3, sizeof(double));

#pragma omp for schedule(dynamic, 1)
        for (ij = pair1 - 1; ij >= pair0; ij--) {
                ish = (int)(sqrt(2.*ij + .25) - .5 + 1e-7);
                jsh = ij - ish*(ish+1)/2;
                const int li = BAS1(ANG_OF, ish);
                const int lj = BAS1(ANG_OF, jsh);
                const int nci = NCART(li), ncj = NCART(lj);
                const int ni = ao_loc[ish+1] - ao_loc[ish];
                const int nj = ao_loc[jsh+1] - ao_loc[jsh];
                const int lij = li + lj;
                const int nh = NHERM(lij);
                const int nh1 = NHERM(lij+1);
                const double *ci = env + BAS1(PTR_COEFF, ish);
                const double *cj = env + BAS1(PTR_COEFF, jsh);
                const double *ai = env + BAS1(PTR_EXP, ish);
                const double *aj = env + BAS1(PTR_EXP, jsh);
                const double *ri = env + atm[ATM_SLOTS*BAS1(ATOM_OF,ish)+PTR_COORD];
                const double *rj = env + atm[ATM_SLOTS*BAS1(ATOM_OF,jsh)+PTR_COORD];
                const double *ti = c2s + c2s_loc[li];
                const double *tj = c2s + c2s_loc[lj];
                const double complex *gam = gamma +
                        ((ao_loc[ish]-ao_loc[ish0]) * nao + ao_loc[jsh]) * naux;
                double *gi = g + 3*BAS1(ATOM_OF, ish);
                double *gj = g + 3*BAS1(ATOM_OF, jsh);
                double kv[3], rr = 0, kk = 0;
                for (d = 0; d < 3; d++) {
                        kv[d] = phase[ish*3+d] - phase[jsh*3+d];
                        kk += kv[d] * kv[d];
                        rr += (ri[d]-rj[d]) * (ri[d]-rj[d]);
                }

                for (ip = 0; ip < BAS1(NPRIM_OF, ish); ip++) {
                for (jp = 0; jp < BAS1(NPRIM_OF, jsh); jp++) {
                        const double p = ai[ip] + aj[jp];
                        const double cc = ci[ip] * cj[jp] * exp(-ai[ip]*aj[jp]/p * rr);
                        if (cc == 0) continue;
                        double complex pc[3];
                        double kp0 = 0;
                        for (d = 0; d < 3; d++) {
                                double x = (ai[ip]*ri[d] + aj[jp]*rj[d]) / p;
                                kp0 += kv[d] * x;
                                pc[d] = x + kv[d] * .5 / p * _Complex_I;
                                hermite_e(ex[d], li+1, lj+1, p, pc[d]-ri[d], pc[d]-rj[d]);
                        }
                        const double complex pref = cc * cexp(kp0*_Complex_I);
                        const double logfac = -kk * .25 / p;

                        memset(xall, 0, sizeof(double complex) * ni*nj*nh1);
                        for (ksh = 0; ksh < naux_bas; ) {
                                const int katm = BAS1(ATOM_OF, nbas+ksh);
                                const double *rk = env + atm[ATM_SLOTS*katm+PTR_COORD];
                                double complex x[3];
                                for (d = 0; d < 3; d++) x[d] = pc[d] - rk[d];
                                memset(xatm, 0, sizeof(double complex) * ni*nj*nh1);

                                for (; ksh < naux_bas && BAS1(ATOM_OF, nbas+ksh) == katm; ksh++) {
                                        const int kb = nbas + ksh;
                                        const int lk = BAS1(ANG_OF, kb);
                                        const int nk = 2*lk + 1;
                                        const double *tk = c2s_aux + c2s_aux_loc[lk];
                                        memset(vh, 0, sizeof(double complex) * nh1*nk);
                                        for (kp = 0; kp < BAS1(NPRIM_OF, kb); kp++) {
                                                const double q = env[BAS1(PTR_EXP, kb) + kp];
                                                double fac = 2 * M_PI*M_PI*sqrt(M_PI) / (p*q*sqrt(p+q));
                                                fac *= env[BAS1(PTR_COEFF, kb) + kp];
                                                fac *= pow(-.5/q, lk);
                                                hermite_r(rtuv, rbuf, lij+1+lk, p*q/(p+q), x, fac, logfac);
                                                for (int kc = 0; kc < NCART(lk); kc++) {
                                                        const int *tk3 = htuv[(lk > 0 ? NHERM(lk-1) : 0) + kc];
                                                        for (m = 0; m < nk; m++) {
                                                                double c = tk[kc*nk+m];
                                                                if (c == 0) continue;
                                                                for (n = 0; n < nh1; n++) {
                                                                        vh[m*nh1+n] += c * rtuv[hidx[htuv[n][0]+tk3[0]][htuv[n][1]+tk3[1]][htuv[n][2]+tk3[2]]];
                                                                }
                                                        }
                                                }
                                        }
                                        for (i = 0; i < ni; i++) {
                                        for (j = 0; j < nj; j++) {
                                        for (m = 0; m < nk; m++) {
                                                axpy_cplx(xatm + (i*nj+j)*nh1,
                                                          gam[(i*nao+j)*naux + aux_loc[ksh]+m],
                                                          vh + m*nh1, nh1);
                                        } } }
                                }
                                axpy_real(xall, 1., xatm, ni*nj*nh1);

                                /* The center of the auxiliary functions enters as pc - rk */
                                back_to_cart(xcart, buf, xatm, ti, tj, nci, ncj, ni, nj, nh1);
                                double complex sk[3] = {0, 0, 0};
                                double complex *xc = xcart;
                                for (int ix = li; ix >= 0; ix--) {
                                for (int iy = li-ix; iy >= 0; iy--) {
                                int iz = li - ix - iy;
                                for (int jx = lj; jx >= 0; jx--) {
                                for (int jy = lj-jx; jy >= 0; jy--, xc += nh1) {
                                        int jz = lj - jx - jy;
                                        for (n = 0; n < nh; n++) {
                                                t = htuv[n][0]; u = htuv[n][1]; v = htuv[n][2];
                                                if (t > ix+jx || u > iy+jy || v > iz+jz) continue;
                                                double complex e = ex[0][ix][jx][t] * ex[1][iy][jy][u] * ex[2][iz][jz][v];
                                                sk[0] += e * xc[hidx[t+1][u][v]];
                                                sk[1] += e * xc[hidx[t][u+1][v]];
                                                sk[2] += e * xc[hidx[t][u][v+1]];
                                        }
                                } } } }
                                for (d = 0; d < 3; d++) {
                                        g[3*katm+d] -= real_of_product(pref, sk[d]);
                                }
                        }

                        back_to_cart(xcart, buf, xall, ti, tj, nci, ncj, ni, nj, nh1);
                        double complex si[3] = {0, 0, 0};
                        double complex sj[3] = {0, 0, 0};
                        double complex *xc = xcart;
                        int a[3], b[3], h[3];
                        for (a[0] = li; a[0] >= 0; a[0]--) {
                        for (a[1] = li-a[0]; a[1] >= 0; a[1]--) {
                        a[2] = li - a[0] - a[1];
                        for (b[0] = lj; b[0] >= 0; b[0]--) {
                        for (b[1] = lj-b[0]; b[1] >= 0; b[1]--, xc += nh1) {
                                b[2] = lj - b[0] - b[1];
                                /* per direction: the pair, times r - R, minus the gradient */
                                double complex e0[3][2*LMAX_E+1], ri1[3][2*LMAX_E+1], rj1[3][2*LMAX_E+1];
                                double complex di[3][2*LMAX_E+1], dj[3][2*LMAX_E+1];
                                for (d = 0; d < 3; d++) {
                                        for (t = 0; t <= lij+1; t++) {
                                                e0[d][t] = ex[d][a[d]][b[d]][t];
                                                ri1[d][t] = ex[d][a[d]+1][b[d]][t];
                                                rj1[d][t] = ex[d][a[d]][b[d]+1][t];
                                                di[d][t] = 2*ai[ip] * ri1[d][t];
                                                dj[d][t] = 2*aj[jp] * rj1[d][t];
                                                if (a[d] > 0) di[d][t] -= a[d] * ex[d][a[d]-1][b[d]][t];
                                                if (b[d] > 0) dj[d][t] -= b[d] * ex[d][a[d]][b[d]-1][t];
                                        }
                                }
                                for (n = 0; n < nh1; n++) {
                                        const double complex w = xc[n];
                                        if (w == 0) continue;
                                        for (d = 0; d < 3; d++) h[d] = htuv[n][d];
                                        for (d = 0; d < 3; d++) {
                                                const int y = (d+1) % 3, z = (d+2) % 3;
                                                /* ((r-R) x B)_d = (r-R)_y B_z - (r-R)_z B_y */
                                                double complex mi = ri1[y][h[y]] * e0[z][h[z]] * B[z]
                                                                  - e0[y][h[y]] * ri1[z][h[z]] * B[y];
                                                double complex mj = rj1[y][h[y]] * e0[z][h[z]] * B[z]
                                                                  - e0[y][h[y]] * rj1[z][h[z]] * B[y];
                                                double complex yz = e0[y][h[y]] * e0[z][h[z]];
                                                si[d] += w * (di[d][h[d]] * yz + .5*_Complex_I * e0[d][h[d]] * mi);
                                                sj[d] += w * (dj[d][h[d]] * yz - .5*_Complex_I * e0[d][h[d]] * mj);
                                        }
                                }
                        } } } }
                        for (d = 0; d < 3; d++) {
                                gi[d] += real_of_product(pref, si[d]);
                                gj[d] += real_of_product(pref, sj[d]);
                        }
                } }
        }
#pragma omp critical
        for (i = 0; i < natm*3; i++) grad[i] += g[i];
        free(rbuf); free(xatm); free(xall); free(xcart); free(buf); free(vh); free(g);
}
}
