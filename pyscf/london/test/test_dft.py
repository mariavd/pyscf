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


import unittest
import numpy as np
from pyscf import dft, gto, london
from pyscf.london.dft import eval_ao
from pyscf.london.test.test_scf import benzene, run


def water(shift=(0, 0, 0), **kwargs):
    atoms = [("O", (0, 0, 0)), ("H", (0, 1.43, 1.11)), ("H", (0, -1.43, 1.11))]
    atoms = [(s, np.array(x) + shift) for s, x in atoms]
    kwargs = {"basis": "def2-svp", "verbose": 0, **kwargs}
    return gto.M(atom=atoms, unit="B", **kwargs)


class KnownValues(unittest.TestCase):
    def test_ao_gradient(self):
        B, origin = (.1, -.2, .3), (1, 2, -1)
        coords = np.random.default_rng(1).normal(size=(20, 3)) * 2
        for cart in (False, True):
            mol = water(cart=cart, basis="def2-tzvp")
            ao = eval_ao(mol, coords, B, origin, deriv=1)
            self.assertAlmostEqual(
                abs(ao[0] - eval_ao(mol, coords, B, origin)).max(), 0, 14)
            for x in range(3):
                h = np.eye(3)[x] * 1e-4
                fd = (eval_ao(mol, coords+h, B, origin) -
                      eval_ao(mol, coords-h, B, origin)) / 2e-4
                self.assertLess(abs(fd - ao[x+1]).max(), 1e-6)

    def test_ao_overlap(self):
        # the same phase convention as the analytical integrals
        B, origin = (.1, -.2, .3), (1, 2, -1)
        mol = water()
        grids = dft.Grids(mol).set(level=5).build()
        ao = eval_ao(mol, grids.coords, B, origin)
        s = (ao.conj().T * grids.weights).dot(ao)
        self.assertLess(abs(s - london.int1e.get_ovlp(mol, B, origin)).max(), 1e-5)

    def test_zero_field(self):
        mol = water()
        for xc in ("lda,vwn", "pbe", "pbe0"):
            ref = dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jkfit")
            ref.conv_tol = 1e-10
            e0 = ref.kernel()
            for method in (london.RKS, london.GKS):
                self.assertAlmostEqual(run(method, mol, (0, 0, 0), xc=xc).e_tot, e0, 8)

    def test_turbomole(self):
        # PBE0, RI-J + RI-K, grid 4
        mol = benzene(basis="def2-tzvp")
        e = []
        dm = None
        for bz in (0, .01):
            mf = london.RKS(mol, (0, 0, bz), xc="pbe0")
            mf.grids.level = 5
            mf.conv_tol = 1e-8
            e.append(mf.kernel(dm0=dm))
            dm = mf.make_rdm1()
            self.assertTrue(mf.converged)
        self.assertLess(abs(e[1] - e[0] - 0.00105325), 2e-5)

    def test_shift(self):
        B = (.02, .03, -.05)
        for xc in ("pbe", "pbe0"):
            e0 = run(london.RKS, water(), B, xc=xc).e_tot
            mol = water(shift=(20, -30, 40))
            self.assertAlmostEqual(run(london.RKS, mol, B, xc=xc).e_tot, e0, 6)
            mf = run(london.RKS, water(), B, xc=xc, origin=(5, 5, -9))
            self.assertAlmostEqual(mf.e_tot, e0, 6)
            self.assertAlmostEqual(run(london.GKS, water(), B, xc=xc).e_tot, e0, 6)

    def test_open_shell(self):
        # The energy of an atom does not depend on the direction of the field.
        # Zero field: ordinary UKS. The spin contributes -B/2.
        mol = gto.M(atom="H", spin=1, basis="def2-svp", verbose=0)
        ref = dft.UKS(mol, xc="pbe").density_fit(auxbasis="def2-universal-jkfit")
        ref.conv_tol = 1e-10
        ref.kernel()
        b = 1e-3
        for axis in ((0, 0, 1), (0, 1, 0), (-1, 0, 0), (1, 1, 1)):
            B = b * np.array(axis) / np.linalg.norm(axis)
            e = run(london.GKS, mol, B, xc="pbe").e_tot
            # the diamagnetic energy is about B^2/4
            self.assertAlmostEqual(e, ref.e_tot - b/2, 6)

    def test_unsupported(self):
        mol = water()
        for method in (london.RKS, london.GKS):
            for xc in ("tpss", "camb3lyp", "wb97x-v"):
                self.assertRaises(NotImplementedError, method, mol, (0, 0, .01), xc)
            mf = method(mol, (0, 0, .01), xc="pbe")
            mf.xc = "tpss"
            self.assertRaises(NotImplementedError, mf.kernel)
        mf = london.GKS(mol, (0, 0, .01), xc="pbe")
        mf.collinear = "mcol"
        self.assertRaises(NotImplementedError, mf.kernel)


if __name__ == "__main__":
    print("Full Tests for DFT with London orbitals")
    unittest.main()
