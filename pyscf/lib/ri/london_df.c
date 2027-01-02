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
 * Exchange matrix from complex density-fitting integrals (London orbitals)
 */

#include <stdlib.h>
#include <string.h>
#include <complex.h>
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_max_threads() 1
#define omp_get_thread_num() 0
#endif
#include "np_helper/np_helper.h"

// products of this many orbitals and auxiliary functions are collected
#define NPRODUCTS       256

void zhemm_(const char*, const char*, const int*, const int*,
            const double complex*, const double complex*, const int*,
            const double complex*, const int*, const double complex*,
            double complex*, const int*);
void zherk_(const char*, const char*, const int*, const int*,
            const double*, const double complex*, const int*,
            const double*, double complex*, const int*);

/*
 * vk_ij += factor * sum_Po x_iPo x_jPo^*  for i <= j,  x_iPo = sum_k (P|ik) c_ko
 *
 * vk    : [ncomp*nao, ncomp*nao]
 * cderi : (P|ik) for i >= k, Hermitian in ik, [naux, nao*(nao+1)/2]
 * c     : complex conjugate of c_ko, [ncomp, nocc, nao], ncomp = 2 for
 *         orbitals with two spin components
 */
void RIlondon_k(double complex *vk, double complex *cderi, double complex *c,
                double factor, int naux, int nao, int nocc, int ncomp)
{
        const int n = nao * ncomp;
        const size_t npair = (size_t)nao * (nao+1) / 2;
        const int step = MAX(1, NPRODUCTS / nocc);
        const int nbatch = (naux + step - 1) / step;
        const char SIDE_L = 'L';
        const char UPLO_L = 'L';
        const char UPLO_U = 'U';
        const char TRANS_N = 'N';
        const double complex Z0 = 0;
        const double complex Z1 = 1;
        const double D1 = 1;
        // the parts of the threads are added in a fixed order, and every thread
        // gets the same batches in every call: the rounding errors are reproducible
        const int nthreads = omp_get_max_threads();
        double complex **parts = calloc(nthreads, sizeof(double complex *));
        int it, i;
        size_t ij;

#pragma omp parallel num_threads(nthreads)
{
        int ib, p, i, s;
        // one (P|ik) at a time is expanded: it stays in the cache
        double complex *b = malloc(sizeof(double complex) * nao * nao);
        double complex *x = malloc(sizeof(double complex) * n * nocc * step);
        double complex *k = calloc((size_t)n * n, sizeof(double complex));
#pragma omp for schedule(static)
        for (ib = 0; ib < nbatch; ib++) {
                const int p0 = ib * step;
                const int p1 = MIN(naux, p0 + step);
                const int m = (p1 - p0) * nocc;
                for (p = p0; p < p1; p++) {
                        const double complex *pb = cderi + npair * p;
                        for (i = 0; i < nao; i++) {
                                memcpy(b + (size_t)i*nao, pb, sizeof(double complex) * (i+1));
                                pb += i + 1;
                        }
                        // rows are columns in Fortran: this gives x^*
                        for (s = 0; s < ncomp; s++) {
                                zhemm_(&SIDE_L, &UPLO_U, &nao, &nocc, &Z1, b, &nao,
                                       c + (size_t)s*nocc*nao, &nao, &Z0,
                                       x + (size_t)(p-p0)*nocc*n + s*nao, &n);
                        }
                }
                zherk_(&UPLO_L, &TRANS_N, &n, &m, &factor, x, &n, &D1, k, &n);
        }
        parts[omp_get_thread_num()] = k;
        free(b);
        free(x);
}
        for (it = 0; it < nthreads; it++) {
                if (parts[it] == NULL) {
                        continue;
                }
                for (i = 0; i < n; i++) {
                        for (ij = (size_t)i*n+i; ij < (size_t)(i+1)*n; ij++) {
                                vk[ij] += parts[it][ij];
                        }
                }
                free(parts[it]);
        }
        free(parts);
}
