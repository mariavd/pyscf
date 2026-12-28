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
#define LMAX_TOT (2*LMAX_AO + LMAX_AUX)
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
static void hermite_e(double complex e[LMAX_AO+1][LMAX_AO+1][2*LMAX_AO+1],
                      int li, int lj, double p,
                      double complex xpa, double complex xpb)
{
        double hp = .5 / p;
        int i, j, t;
        memset(e, 0, sizeof(double complex) * (LMAX_AO+1)*(LMAX_AO+1)*(2*LMAX_AO+1));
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
        double complex ex[3][LMAX_AO+1][LMAX_AO+1][2*LMAX_AO+1];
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
