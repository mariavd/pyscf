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

import math
import unittest
import numpy as np
from pyscf import gto, dft, df, lib
from pyscf.london import int3c

B = np.array([0.03, -0.05, 0.1])
H2O = "O 0 0 0.2; H 0 1.4 -0.9; H 0.3 -1.4 -0.8"


class KnownValues(unittest.TestCase):
    def test_zero_field(self):
        for basis, cart in (("def2-svp", False), ("def2-tzvp", False), ("cc-pvtz", False),
                            ("def2-svp", True)):
            mol = gto.M(atom=H2O, unit="B", basis=basis, cart=cart, verbose=0)
            auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
            auxmol.cart = False
            if cart:
                # compare in the spherical auxiliary basis through s functions only
                auxmol = gto.fakemol_for_charges(mol.atom_coords() + .3, .9)
                auxmol.cart = True
                ref = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s2ij")
                auxmol.cart = False
            else:
                ref = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s2ij")
            dat = int3c.int3c2e(mol, auxmol, B * 0)
            self.assertLess(abs(dat - ref).max(), 1e-12)

    def test_field(self):
        mol = gto.M(atom=H2O, unit="B", basis="def2-svp", verbose=0)
        auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
        dat = int3c.int3c2e(mol, auxmol, B)
        grids = dft.gen_grid.Grids(mol)
        grids.level = 5
        grids.prune = None
        grids.build()
        ao = mol.eval_gto("GTOval_sph", grids.coords)
        R = np.array([mol.atom_coord(l[0]) for l in mol.ao_labels(fmt=None)])
        w = ao * np.exp(-.5j * grids.coords.dot(np.cross(B, R).T))
        # potential of the auxiliary functions
        v = gto.intor_cross("int2c2e", gto.fakemol_for_charges(grids.coords), auxmol)
        i, j = np.tril_indices(mol.nao)
        rho = w[:, i].conj() * w[:, j] * grids.weights[:, None]
        self.assertLess(abs(dat - rho.T.dot(v)).max(), 2e-6)
        self.assertGreater(abs(dat.imag).max(), 1e-3)

    def test_origin_and_threads(self):
        mol = gto.M(atom=H2O, unit="B", basis="def2-svp", verbose=0)
        auxmol = df.addons.make_auxmol(mol, "def2-universal-jkfit")
        dat = int3c.int3c2e(mol, auxmol, B)
        self.assertLess(abs(dat - int3c.int3c2e(mol, auxmol, B, (5, 3, -2))).max(), 1e-13)
        with lib.with_omp_threads(1):
            self.assertEqual(abs(dat - int3c.int3c2e(mol, auxmol, B)).max(), 0)

    def test_strong_field_diffuse(self):
        # Boys argument with a negative real part; an s pair has a closed form
        a, b, q = .05, .07, .6
        mol = gto.M(atom="H 0 0 0; H 0 6 0", unit="B", spin=0, verbose=0,
                    basis={"H": [[0, [a, 1]]]})
        mol2 = gto.M(atom="H 0 0 0; H 0 6 0", unit="B", verbose=0,
                     basis={"H": [[0, [a, 1]], [0, [b, 1]]]})
        for m in (mol, mol2):
            auxmol = gto.fakemol_for_charges(np.array([[.3, 2.5, -.4]]), q)
            dat = int3c.int3c2e(m, auxmol, [0, 0, 1.])
            grids = dft.gen_grid.Grids(m)
            grids.level = 9
            grids.prune = None
            grids.build()
            ao = m.eval_gto("GTOval_sph", grids.coords)
            R = np.array([m.atom_coord(l[0]) for l in m.ao_labels(fmt=None)])
            w = ao * np.exp(-.5j * grids.coords.dot(np.cross([0, 0, 1.], R).T))
            v = gto.intor_cross("int2c2e", gto.fakemol_for_charges(grids.coords), auxmol)
            i, j = np.tril_indices(m.nao)
            ref = (w[:, i].conj() * w[:, j] * grids.weights[:, None]).T.dot(v)
            self.assertLess(abs(dat - ref).max(), 1e-5)

    def test_nuc_zero_field(self):
        mol = gto.M(atom=H2O, unit="B", basis="def2-tzvp", verbose=0)
        v = int3c.get_nuc(mol, B * 0)
        self.assertLess(abs(v - mol.intor("int1e_nuc")).max(), 1e-10)

    def test_strong_field_distant(self):
        # exp(k^2/4p) alone would overflow here
        for r in (24, 30, 60, 400):
            mol = gto.M(atom="H 0 0 0; H 0 %d 0" % r, unit="B", verbose=0,
                        basis={"H": [[0, [.03, 1]], [1, [.025, 1]]]})
            auxmol = gto.fakemol_for_charges(np.array([[.3, r*.5, -.4], [0, 0, 0]]), .6)
            dat = int3c.int3c2e(mol, auxmol, [0, 0, 1.])
            self.assertTrue(np.isfinite(dat).all())
        # The phase of the pair oscillates: far apart only the
        # density on each atom is left
        i, j = np.tril_indices(mol.nao)
        self.assertLess(abs(dat[(i >= 4) & (j < 4)]).max(), 1e-14)
        self.assertAlmostEqual(abs(dat[(i == 0) & (j == 0), 1]).max(),
                               2*(.06*.6/.66/np.pi)**.5, 12)

    def test_diffuse_high_l(self):
        # the normalization of these functions is tiny, their integrals are not:
        # exact attraction of a normalized function to a charge at its centre
        for l in range(7):
            for a in (.001, .002, .005, .1):
                mol = gto.M(atom="He", basis={"He": [[l, (a, 1)]]}, verbose=0)
                v = int3c.get_nuc(mol, np.zeros(3))
                ref = -2 * (2 * a) ** .5 * math.gamma(l + 1) / math.gamma(l + 1.5)
                self.assertLess(abs(v - ref * np.eye(mol.nao)).max(), 1e-10)
        mol = gto.M(atom="He", basis={"He": [[4, (.001, 1)]]}, verbose=0)
        auxmol = gto.fakemol_for_charges(np.zeros((1, 3)), .01)
        i, j = np.tril_indices(mol.nao)
        ref = df.incore.aux_e2(mol, auxmol, "int3c2e", aosym="s2ij")
        self.assertGreater(abs(ref).max(), .02)
        self.assertLess(abs(int3c.int3c2e(mol, auxmol, np.zeros(3)) - ref).max(), 1e-11)

    def test_continuous_in_exponent(self):
        # no jump where a product of prefactors used to be cut off
        for l in range(3, 7):
            v = []
            for a in np.geomspace(.0005, .2, 25):
                mol = gto.M(atom="He", basis={"He": [[l, (a, 1)]]}, verbose=0)
                v.append(int3c.get_nuc(mol, np.zeros(3))[0, 0].real / a ** .5)
            self.assertLess(np.ptp(v), 1e-9)


if __name__ == "__main__":
    print("Full Tests for London 3-center integrals")
    unittest.main()
