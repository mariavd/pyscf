#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ctypes
import unittest
import numpy as np
import scipy.special
from pyscf.gto.moleintor import libcgto

try:
    import mpmath
except ImportError:
    mpmath = None

MMAX = 16


def zboys(z, mmax=MMAX, logfac=0.):
    f = np.empty(mmax+1, dtype=np.complex128)
    z = np.array([z], dtype=np.complex128)
    libcgto.GTOzboys(f.ctypes.data_as(ctypes.c_void_p),
                     z.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(mmax),
                     ctypes.c_double(logfac))
    return f


def reference(z, mmax=MMAX):
    with mpmath.workdps(60):
        z = mpmath.mpc(z)
        return np.array([complex(mpmath.hyp1f1(m+.5, m+1.5, -z) / (2*m+1))
                         for m in range(mmax+1)])


class KnownValues(unittest.TestCase):
    def check(self, zs):
        rel = np.zeros(MMAX+1)
        absl = np.zeros(MMAX+1)
        for z in zs:
            ref = reference(z)
            err = abs(zboys(z) - ref)
            rel = np.maximum(rel, err / abs(ref))
            absl = np.maximum(absl, err / np.exp(max(0, -z.real)))
        print("max relative error by m:", " ".join("%.0e" % x for x in rel))
        print("max scaled abs error by m:", " ".join("%.0e" % x for x in absl))
        return rel, absl

    @unittest.skipIf(mpmath is None, "mpmath not available")
    def test_real_axis(self):
        rel, _ = self.check([complex(x) for x in
                             (0, 1e-9, .1, 1, 5.9, 6.1, 15, 17, 35, 35.9, 36.1, 50, 200)])
        self.assertLess(rel.max(), 1e-13)

    @unittest.skipIf(mpmath is None, "mpmath not available")
    def test_plane(self):
        zs = [complex(x, y) for x in (-20, -5, -.5, 0, 1, 4, 10, 20, 30, 60, 200)
              for y in (-40, -11, -1, 0, .01, 5, 20, 33, 40)]
        _, absl = self.check(zs)
        self.assertLess(absl.max(), 1e-14)
        rel, _ = self.check([z for z in zs if z.real >= 0])
        self.assertLess(rel.max(), 1e-13)

    @unittest.skipIf(mpmath is None, "mpmath not available")
    def test_region_borders(self):
        zs = [r * np.exp(1j*t) for r in (5.999, 6.001, 15.999, 16.001, 35.999, 36.001)
              for t in np.linspace(-np.pi*.75, np.pi*.75, 13)]
        _, absl = self.check(zs)
        self.assertLess(absl.max(), 1e-14)

    def test_error_function(self):
        for x in (0.1, 3, 20, 50):
            for y in (-40, -3, 0, 9, 30):
                z = complex(x, y)
                f = zboys(z)
                ref = .5 * np.sqrt(np.pi/z) * scipy.special.erf(np.sqrt(z))
                self.assertLess(abs(f[0]/ref - 1), 1e-12)
                m = np.arange(MMAX)
                self.assertLess(abs((2*m+1)*f[:-1] - 2*z*f[1:] - np.exp(-z)).max(), 1e-13)

    def test_logfac(self):
        for z in (3-2j, -20+7j, -30-30j, 60+5j):
            self.assertLess(abs(zboys(z, logfac=-25.) / (zboys(z)*np.exp(-25)) - 1).max(), 1e-12)
        # exp(-z) alone overflows
        f = zboys(-900+20j, logfac=-901.)
        self.assertLess(abs(f[0]/(-np.exp(-1-20j)/2/(-900+20j)) - 1), 1e-2)


if __name__ == "__main__":
    print("Full Tests for the complex Boys function")
    unittest.main()
