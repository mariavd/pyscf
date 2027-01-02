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
from pyscf.london.test.test_scf import FIT, benzene, run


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
            ref = dft.RKS(mol, xc=xc).density_fit(auxbasis=FIT)
            ref.conv_tol = 1e-10
            e0 = ref.kernel()
            for method in (london.RKS, london.GKS):
                self.assertAlmostEqual(run(method, mol, (0, 0, 0), fit=FIT, xc=xc).e_tot, e0, 8)

    def test_turbomole(self):
        # PBE0, RI-J + RI-K, grid 4. The change of the energy with the field is
        # the same to 1e-8 hartree with grid levels 2, 3 and 5, so the coarse
        # grid keeps this test short.
        mol = benzene(basis="def2-tzvp")
        e = []
        dm = None
        for bz in (0, .01):
            mf = london.RKS(mol, (0, 0, bz), xc="pbe0").density_fit(FIT)
            mf.grids.level = 2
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
        ref = dft.UKS(mol, xc="pbe").density_fit(auxbasis=FIT)
        ref.conv_tol = 1e-10
        ref.kernel()
        b = 1e-3
        for axis in ((0, 0, 1), (0, 1, 0), (-1, 0, 0), (1, 1, 1)):
            B = b * np.array(axis) / np.linalg.norm(axis)
            e = run(london.GKS, mol, B, fit=FIT, xc="pbe").e_tot
            # the diamagnetic energy is about B^2/4
            self.assertAlmostEqual(e, ref.e_tot - b/2, 6)

    def test_mgga_zero_field(self):
        mol = water()
        for xc in ("tpss", "tpssh", "r2scan"):
            ref = dft.RKS(mol, xc=xc).density_fit(auxbasis=FIT)
            ref.conv_tol = 1e-10
            e0 = ref.kernel()
            for method in (london.RKS, london.UKS, london.GKS):
                self.assertAlmostEqual(run(method, mol, (0, 0, 0), fit=FIT, xc=xc).e_tot, e0, 8)

    def test_mgga_potential(self):
        # the matrix is the derivative of the energy, including the term of
        # the paramagnetic current density
        mol = water(charge=1, spin=1)
        mf = london.UKS(mol, (.05, -.1, .2), xc="tpss")
        mf.grids.level = 2
        mf.max_cycle = 3
        mf.kernel()
        dm = np.asarray(mf.make_rdm1())
        rng = np.random.default_rng(0)
        d = rng.normal(size=dm.shape) + 1j * rng.normal(size=dm.shape)
        d = (d + d.conj().transpose(0, 2, 1)) * 1e-2
        ni = mf._numint
        v = ni.nr_uks(mol, mf.grids, "tpss", dm)[2]
        e = [ni.nr_uks(mol, mf.grids, "tpss", dm + h * d)[1] for h in (1e-4, -1e-4)]
        self.assertAlmostEqual((e[0] - e[1]) / 2e-4, np.einsum("sij,sji->", v, d).real, 8)
        dm = dm[0] * 2
        e1, v1 = ni.nr_rks(mol, mf.grids, "tpss", dm)[1:]
        e2, v2 = ni.nr_uks(mol, mf.grids, "tpss", (dm * .5, dm * .5))[1:]
        self.assertAlmostEqual(e1, e2, 12)
        self.assertAlmostEqual(abs(v1 - v2[0]).max(), 0, 12)

    def test_mgga_shift(self):
        # tau - |j_p|^2/(2 rho) does not depend on the gauge origin
        B = (.02, .03, -.05)
        for xc in ("tpss", "tpssh"):
            e0 = run(london.RKS, water(), B, xc=xc).e_tot
            mol = water(shift=(20, -30, 40))
            self.assertAlmostEqual(run(london.RKS, mol, B, xc=xc).e_tot, e0, 8)
            mf = run(london.RKS, water(), B, xc=xc, origin=(5, 5, -9))
            self.assertAlmostEqual(mf.e_tot, e0, 8)
            self.assertAlmostEqual(run(london.GKS, water(), B, xc=xc).e_tot, e0, 8)
            self.assertAlmostEqual(run(london.UKS, water(), B, xc=xc).e_tot, e0, 8)

    def test_mgga_turbomole(self):
        # Turbomole 8.0.1, TPSSh, RI-JK, grid 7, tilted field of 0.1 au
        B = .1 * np.array([2, 3, -5]) / 38**.5
        mf = london.RKS(water(), B, xc="tpssh").density_fit(FIT)
        mf.grids.level = 5
        mf.conv_tol = 1e-10
        self.assertAlmostEqual(mf.kernel(), -76.33946572551, 5)

    def test_mgga_atom(self):
        # The energy of an atom does not depend on the direction of the field,
        # and UKS and GKS give the same energy for the same state
        mol = gto.M(atom="B", spin=1, basis="def2-svp", verbose=0)
        e = []
        for axis in ((0, 0, 1), (1, 1, 1)):
            B = .2 * np.array(axis) / np.linalg.norm(axis)
            mf = run(london.UKS, mol, B, xc="tpss")
            e.append(mf.e_tot)
            g = mf.to_gks()
            self.assertAlmostEqual(g.energy_tot(), e[-1], 8)
            f = g.get_fock()
            c = g.mo_coeff[:, g.mo_occ > 0]
            v = g.mo_coeff[:, g.mo_occ == 0]
            self.assertLess(abs(v.conj().T.dot(f).dot(c)).max(), 1e-4)
        self.assertAlmostEqual(e[0], e[1], 7)

    def test_unsupported(self):
        mol = water()
        for method in (london.RKS, london.GKS):
            for xc in ("mgga_x_br89", "camb3lyp", "wb97x-v"):
                self.assertRaises(NotImplementedError, method, mol, (0, 0, .01), xc)
            mf = method(mol, (0, 0, .01), xc="pbe")
            mf.xc = "camb3lyp"
            self.assertRaises(NotImplementedError, mf.kernel)
        mf = london.GKS(mol, (0, 0, .01), xc="pbe")
        mf.collinear = "mcol"
        self.assertRaises(NotImplementedError, mf.kernel)


if __name__ == "__main__":
    print("Full Tests for DFT with London orbitals")
    unittest.main()
