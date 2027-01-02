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


import io
import unittest
import numpy as np
from pyscf import gto, scf, london
from pyscf.london import counterpoise, hessian

FIT = "def2-universal-jkfit"


def tight(mf):
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    return mf


def solve(mf):
    tight(mf).kernel()
    assert mf.converged
    return mf


def numerical(cp, shift=4e-3):
    """Derivatives of the corrected energy along a few directions"""
    mol = cp.mol
    rng = np.random.RandomState(1)
    dirs, out = [], []
    for _ in range(3):
        d = rng.rand(mol.natm, 3) - .5
        e = [cp.moved(mol.set_geom_(mol.atom_coords() + k * shift * d, unit="Bohr", inplace=False)).e_tot
             for k in (1, -1, 2, -2)]
        dirs.append(d)
        out.append((8 * (e[0] - e[1]) - (e[2] - e[3])) / (12 * shift))
    return np.array(dirs), np.array(out)


class KnownValues(unittest.TestCase):
    def check(self, cp, tol=1e-7):
        g = cp.nuc_grad_method().kernel()
        d, ref = numerical(cp)
        self.assertLess(abs(np.einsum("nij,ij->n", d, g) - ref).max(), tol)
        self.assertLess(abs(g.sum(axis=0)).max(), 1e-7)
        return g

    def test_hydrogen(self):
        """One-electron fragments against separate calculations with ghost atoms"""
        B = (0, .1, 1)
        x = ((0, 0, 0), (0, 2.7, .1), (2.3, 1.4, 0))
        mol = gto.M(atom=[("H", p) for p in x], unit="B", basis="unc-aug-cc-pvdz", spin=3, verbose=0)
        mf = solve(london.UHF(mol, B).density_fit(FIT))
        cp = mf.counterpoise()
        cp.kernel()
        e_full = e_own = 0
        for i in range(3):
            m = gto.M(atom=[("H" if i == j else "ghost-H", p) for j, p in enumerate(x)], unit="B",
                      basis="unc-aug-cc-pvdz", spin=1, verbose=0)
            e_full += solve(london.UHF(m, B).density_fit(FIT)).e_tot
            m = gto.M(atom=[("H", x[i])], unit="B", basis="unc-aug-cc-pvdz", spin=1, verbose=0)
            e_own += solve(london.UHF(m, B).density_fit(FIT)).e_tot
        self.assertAlmostEqual(cp.e_tot, mf.e_tot - e_full + e_own, 8)
        self.assertAlmostEqual(cp.e_bind, mf.e_tot - e_full, 8)
        self.assertLess(cp.e_bsse, -1e-4)
        g = self.check(cp)
        self.assertGreater(abs(g - mf.nuc_grad_method().kernel()).max(), 1e-5)

    def test_atoms(self):
        """Atoms with several electrons, integrals shared with the molecule"""
        B = (.1, .05, .2)
        mol = gto.M(atom="O 0 0 .1; H .3 1.6 1.1; H .2 -1.5 1", unit="B", basis="6-31g*", verbose=0)
        mf = solve(london.RHF(mol, B, (1, 0, -1)).density_fit(FIT))
        cp = mf.counterpoise(spins=(2, 1, 1))
        cp.kernel()
        self.assertIs(cp.full[0].with_df._cderi, mf.with_df._cderi)
        self.assertIsNone(cp.full[1].with_df._cderi)
        m = gto.M(atom="O 0 0 .1; ghost-H .3 1.6 1.1; ghost-H .2 -1.5 1", unit="B", basis="6-31g*",
                  spin=2, verbose=0)
        ref = solve(london.UHF(m, B).density_fit(FIT))
        self.assertAlmostEqual(cp.full[0].e_tot, ref.e_tot, 7)
        self.check(cp)

    def test_molecules(self):
        """Fragments with several atoms, an ion, a bare nucleus"""
        mol = gto.M(atom="He 0 0 0; H 0 .2 1.6; He 2.9 .3 .8", unit="B", basis="6-31g**", charge=1, verbose=0)
        mf = solve(london.RHF(mol, (.1, 0, .2)).density_fit(FIT))
        cp = mf.counterpoise([[0, 1], [2]], spins=(0, 0), charges=(1, 0))
        self.assertIsInstance(cp.own[0], london.RHF)
        cp.kernel()
        self.check(cp)
        cp = mf.counterpoise(spins=(0, 0, 0), charges=(0, 1, 0))
        cp.kernel()
        self.assertIsNone(cp.full[1])
        self.check(cp)

    def test_state(self):
        """The fragments in the basis of the molecule stay in the selected state"""
        mol = gto.M(atom="He 0 0 0; He 0 0 4", unit="B", basis="6-31g**", spin=2, verbose=0)
        mf = tight(london.UHF(mol, (0, 0, .1)))
        mf.occupy_blocks({0: (3, 1)})
        solve(mf)
        cp = mf.counterpoise(spins=(2, 0))
        cp.own[0].occupy_blocks({0: (1, 0), 1: (1, 0)})
        cp.kernel()
        self.assertGreater(cp.own[0].e_tot, tight(cp.own[0].copy().aufbau()).kernel() + .05)
        self.assertLess(abs(cp.full[0].e_tot - cp.own[0].e_tot), .02)

    def test_excited_atom(self):
        """The SCF calculation of C ends 0.17 hartree too high, in any direction of the field"""
        atom = "C .3 0 0; H .3 0 2.1"
        ref = None
        for B, cart in (((0, 0, .981), False), ((.0875, .0625, .975), False), ((.5, -.6, -.59), True),
                        ((0, 0, -.981), False)):
            B = np.array(B) * .981 / np.linalg.norm(B)
            mol = gto.M(atom=atom, unit="B", basis="cc-pvdz", spin=3, cart=cart, verbose=0)
            mf = london.UHF(mol, B, (.5, 1, 0))
            mf.conv_tol, mf.max_cycle = 1e-10, 200
            mf.kernel()
            cp = mf.counterpoise(spins=(4, 1))
            high = cp.own[0].copy().run()
            cp.verbose, cp.stdout = 3, io.StringIO()
            cp.min_overlap = .8  # a small basis set for the third direction
            cp.kernel()
            self.assertLess(cp.own[0].e_tot, high.e_tot - .1)
            if not cart:
                ref = cp.own[0].e_tot if ref is None else ref
                self.assertAlmostEqual(cp.own[0].e_tot, ref, 7)
            out = cp.stdout.getvalue()
            self.assertIn("ended in an excited state", out)
            self.assertIn("Fragment [0]: (5, 1) electrons", out)

        # a state selected by the user is kept
        cp = mf.counterpoise(spins=(4, 1))
        cp.own[0].kernel()
        cp.own[0].follow_orbitals()
        cp.kernel()
        self.assertAlmostEqual(cp.own[0].e_tot, high.e_tot, 7)

        # the electrons are moved in pairs
        z = london.RHF(gto.M(atom="Be", basis="cc-pvdz", verbose=0), (0, 0, .4)).run()
        low = counterpoise.lower_atom(z)
        self.assertLess(low.e_tot, z.e_tot - .05)
        self.assertEqual(low.mo_occ.sum(), 4)

    def test_lost_state(self):
        """Li in a basis set that is too small for the field: with the functions of
        the other atom it ends up in another state, 0.03 hartree higher"""
        mol = gto.M(atom="Li 0 0 0; H .5 .4 3", unit="B", basis="6-31g", spin=2, verbose=0)
        mf = solve(london.UHF(mol, (.3, .2, .9)))
        cp = mf.counterpoise(spins=(1, 1))
        self.assertRaisesRegex(RuntimeError, "another state", cp.kernel)
        self.assertFalse(cp.converged)
        self.assertIsNone(cp.e_tot)
        cp.min_overlap = 0  # the energy alone
        self.assertRaisesRegex(RuntimeError, "another state", cp.kernel)
        cp.max_rise = .1
        cp.min_overlap = .9  # the overlap alone
        self.assertRaisesRegex(RuntimeError, "another state", cp.kernel)
        cp.min_overlap = .7
        cp.kernel()
        self.assertGreater(cp.full[0].e_tot, cp.own[0].e_tot + .02)

    def test_dft(self):
        mol = gto.M(atom="He 0 0 0; H .3 .2 1.6", unit="B", basis="6-31g", spin=1, verbose=0)
        mf = london.UKS(mol, (0, .1, .1), "pbe")
        mf.grids.level = 1
        solve(mf)
        cp = mf.counterpoise(spins=(0, 1))
        cp.kernel()
        self.assertEqual(cp.full[0].grids.level, 1)
        self.assertEqual(cp.full[0].grids.weights.size, mf.grids.weights.size)
        g = cp.nuc_grad_method().kernel()
        self.assertEqual(g.shape, (2, 3))
        self.assertLess(cp.e_bsse, 0)

    def test_scanner_hessian(self):
        B = (0, 0, 1.)
        mol = gto.M(atom="H 0 0 0; H 2.8 0 .1", unit="B", basis="unc-aug-cc-pvdz", spin=2, verbose=0)
        mf = solve(london.UHF(mol, B))
        cp = mf.counterpoise()
        e0 = cp.kernel()
        try:
            opt = cp.optimizer()
        except ImportError:
            self.skipTest("geomeTRIC is not installed")
        eq = opt.kernel()
        self.assertTrue(opt.converged)
        # the object of the caller is unchanged
        self.assertIs(mf.mol, mol)
        self.assertEqual(cp.e_tot, e0)
        new = solve(london.UHF(eq, B)).counterpoise()
        self.assertLess(new.kernel(), e0)
        g = new.nuc_grad_method().kernel()
        self.assertLess(abs(g).max(), 5e-4)
        h, asym = hessian.hessian(new, return_asymmetry=True)
        self.assertLess(asym, 1e-4)
        res = hessian.analyse(eq, h, B, g)
        self.assertEqual(res["negative"], 0)

    def test_refused(self):
        mol = gto.M(atom="He 0 0 0; H 0 0 1.6", unit="B", basis="6-31g", spin=1, verbose=0)
        mf = london.UHF(mol, (0, 0, .1))
        self.assertRaises(ValueError, mf.counterpoise)
        self.assertRaises(ValueError, mf.counterpoise, [[0]], (0,))
        self.assertRaises(ValueError, mf.counterpoise, None, (0, 1), (1, 0))
        self.assertRaises(RuntimeError, mf.counterpoise, None, (1, 1))
        self.assertRaises(TypeError, counterpoise.Counterpoise, scf.UHF(mol))
        self.assertRaises(NotImplementedError, mf.counterpoise(spins=(0, 1)).optimizer, "berny")


if __name__ == "__main__":
    print("Full Tests for the counterpoise correction in a magnetic field")
    unittest.main()
