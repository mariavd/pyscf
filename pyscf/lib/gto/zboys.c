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
 * Boys function F_m(z) = int_0^1 t^{2m} exp(-z t^2) dt for complex z
 *
 * times exp(logfac). exp(-z) can overflow if Re z is large and negative, while
 * the product is finite.
 *
 * |z| <  36: Gauss-Legendre quadrature. The integrand is an entire function,
 *            the quadrature is accurate to machine precision with a moderate
 *            number of points and has no numerically unstable recursion.
 * |z| >= 36: asymptotic expansion of the error function for F_0 followed by
 *            upward recursion, which is stable for |z| > m.
 */

#include <math.h>
#include <complex.h>
#include "gto/zboys.h"

#define PI_L    3.14159265358979323846264338327950288L
#define NREGION 3
#define MAXPTS  40
#define ASYMP   36.

static const int npts[NREGION] = {20, 28, 40};
static const double border2[NREGION] = {6.*6., 16.*16., ASYMP*ASYMP};
static double nodes2[NREGION][MAXPTS];
static double weights[NREGION][MAXPTS];

/* positive half of the 2n-point Gauss-Legendre rule on [-1,1] */
__attribute__((constructor))
static void init_quadrature(void)
{
        int r, i, k, it;
        for (r = 0; r < NREGION; r++) {
                int n = npts[r] * 2;
                for (i = 0; i < npts[r]; i++) {
                        long double x = cosl(PI_L * (i + .75L) / (n + .5L));
                        long double p0, p1, p2, dp = 1;
                        for (it = 0; it < 100; it++) {
                                p0 = 1; p1 = x;
                                for (k = 2; k <= n; k++) {
                                        p2 = ((2*k-1) * x * p1 - (k-1) * p0) / k;
                                        p0 = p1; p1 = p2;
                                }
                                dp = n * (x * p1 - p0) / (x * x - 1);
                                long double dx = p1 / dp;
                                x -= dx;
                                if (fabsl(dx) < 1e-19L) break;
                        }
                        nodes2[r][i] = (double)(x * x);
                        weights[r][i] = (double)(2 / ((1 - x * x) * dp * dp));
                }
        }
}

void GTOzboys(double complex *f, double complex *pz, int mmax, double logfac)
{
        double complex z = *pz;
        double a2 = creal(z) * creal(z) + cimag(z) * cimag(z);
        int i, m, r;

        if (a2 < border2[NREGION-1]) {
                for (r = 0; a2 >= border2[r]; r++);
                for (m = 0; m <= mmax; m++) f[m] = 0;
                for (i = 0; i < npts[r]; i++) {
                        double t2 = nodes2[r][i];
                        double complex g = weights[r][i] * cexp(logfac - z * t2);
                        for (m = 0; m <= mmax; m++) {
                                f[m] += g;
                                g *= t2;
                        }
                }
                return;
        }

        double complex rz = 1. / z;
        double complex ez = 0;
        double complex s = 0;
        if (creal(z) - logfac < 700) {
                ez = cexp(logfac - z);
                double complex term = 1;
                double last = 1;
                s = 1;
                for (i = 1; i < 60; i++) {
                        term *= -(i - .5) * rz;
                        double size = cabs(term);
                        if (size > last || size < 1e-17) break;
                        s += term;
                        last = size;
                }
        }
        f[0] = .5 * exp(logfac) * csqrt(M_PI * rz) - .5 * ez * rz * s;
        for (m = 0; m < mmax; m++) {
                f[m+1] = ((2*m+1) * f[m] - ez) * .5 * rz;
        }
}
