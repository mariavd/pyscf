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
from pyscf import gto, scf, df, london
from pyscf.london import symm
from pyscf.london.current import eval_rho_j, eval_spin_j

CH = "C 0 0 0; H 0 1.2 1.7"


def diatomic(a, b, r, axis=(0, 0, 1), spin=0, cart=True):
    basis = {x: gto.uncontract(gto.basis.load("aug-cc-pvtz", x)) for x in {a, b}}
    return gto.M(atom=[(a, (0, 0, 0)), (b, r * np.array(axis))], unit="B", basis=basis,
                 cart=cart, spin=spin, verbose=0)


def solve(mf, dm0=None):
    mf.conv_tol = 1e-10
    mf.max_cycle = 150
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


class KnownValues(unittest.TestCase):
    def test_uhf_zero_field(self):
        mol = gto.M(atom=CH, unit="B", basis="def2-svp", spin=3, verbose=0)
        ref = solve(scf.UHF(mol).density_fit(auxbasis="def2-universal-jkfit"))
        mf = solve(london.UHF(mol, (0, 0, 0)).density_fit("def2-universal-jkfit"))
        self.assertAlmostEqual(mf.e_tot, ref.e_tot, 8)
        self.assertAlmostEqual(mf.spin_square()[0], ref.spin_square()[0], 5)

    def test_uhf_ghf_tilted(self):
        mol = gto.M(atom=CH, unit="B", basis="def2-svp", spin=3, verbose=0)
        B = np.array([.06, -.04, .1])
        for cls, two in ((london.UHF, "to_ghf"), (london.UKS, "to_gks")):
            args = ("pbe0",) if cls is london.UKS else ()
            mf = solve(cls(mol, B, *args))
            g = getattr(mf, two)()
            dm = g.make_rdm1()
            self.assertAlmostEqual(g.energy_tot(dm), mf.e_tot, 9)
            self.assertAlmostEqual(solve(g, dm).e_tot, mf.e_tot, 8)
            pts = np.random.default_rng(3).normal(size=(20, 3))
            for fn in (eval_rho_j, eval_spin_j):
                for x, y in zip(fn(mol, mf.make_rdm1(), pts, B), fn(mol, dm, pts, B)):
                    self.assertLess(abs(x - y).max(), 1e-12)
            # the majority spin is against the field
            s = eval_spin_j(mol, mf.make_rdm1(), pts, B)[0].sum(axis=1)
            self.assertLess(s.dot(B), 0)
            self.assertLess(np.linalg.norm(np.cross(s, B)), 1e-12)

    def test_nelec(self):
        mol = gto.M(atom=CH, unit="B", basis="def2-svp", spin=1, verbose=0)
        a = london.UHF(mol, (0, 0, .1))
        b = london.UHF(mol, (0, 0, .1))
        a.nelec, b.nelec = (5, 2), (2, 5)
        self.assertAlmostEqual(solve(b).e_tot - solve(a).e_tot, .3, 8)

    def test_paper_states(self):
        # States of Mol. Phys. 117, 3576 (2019), field along the bond. Reference:
        # ordinary PySCF with exact integrals and the gauge origin on the axis
        for a, r, B, spin, nocc, e in (
                ("H", 1.4, 1, 0, {0: (1, 1)}, -0.8375165),
                ("H", 1.4, 1, 2, {0: (2, 0)}, -1.4356681),
                ("H", 1.4, 1, 2, {0: (1, 0), -1: (1, 0)}, -1.4510861),
                ("Li", 3.0, 1, 0, {0: (2, 2)}, -7.4493093),
                ("B", 2.3, .5, 2, {0: (3, 2), -1: (1, 0)}, -25.5676622)):
            mol = diatomic(a, "H", r, spin=spin)
            mf = london.UHF(mol, (0, 0, B)).density_fit(auxbasis=df.aug_etb(mol, 1.8))
            mf = solve(mf.occupy_blocks(nocc))
            self.assertAlmostEqual(mf.e_tot, e, delta=1e-5)
            basis = symm.block_basis(mol, mf.B)
            s = mf.get_ovlp()
            for spin in (0, 1):
                c = mf.mo_coeff[spin][:, mf.mo_occ[spin] > 0]
                for k, u in basis.items():
                    n = np.linalg.norm(u.conj().T.dot(s).dot(c)) ** 2
                    self.assertAlmostEqual(n, nocc.get(k, (0, 0))[spin], 8)

    def test_blocks_direction(self):
        # turned molecule and field, moved origin, spherical and Cartesian functions
        n = np.array([1, 2, -2]) / 3
        v = np.array([2, 1, 2]) / 3
        for cart in (False, True):
            es = []
            for axis, field in (((0, 0, 1), (0, 0, 1)), (n, n)):
                mol = gto.M(atom=[("B", (.3, 0, 1)), ("H", np.array([.3, 0, 1]) + 2.3 * np.array(axis))],
                            unit="B", basis="def2-svp", cart=cart, verbose=0)
                mf = london.RHF(mol, .1 * np.array(field), origin=(1, 2, 0))
                es.append(solve(mf.occupy_blocks({0: 2, -1: 1})).e_tot)
            self.assertAlmostEqual(*es, 8)
            es = []
            for axis, field in (((1, 0, 0), (0, 0, 1)), (v, n)):
                mol = gto.M(atom=[("B", (.3, 0, 1)), ("H", np.array([.3, 0, 1]) + 2.3 * np.array(axis))],
                            unit="B", basis="def2-svp", cart=cart, spin=2, verbose=0)
                mf = london.UHF(mol, .1 * np.array(field), origin=(1, 2, 0))
                es.append(solve(mf.occupy_blocks({1: (3, 2), -1: (1, 0)})).e_tot)
            self.assertAlmostEqual(*es, 8)

    def test_follow(self):
        # the singlet with a pi orbital is not reached from the usual guess at a weak field
        mol = gto.M(atom="B 0 0 0; H 0 0 2.3", unit="B", basis="def2-svp", verbose=0)
        block = solve(london.RHF(mol, (0, 0, .1)).occupy_blocks({0: 2, -1: 1}))
        low = solve(london.RHF(mol, (0, 0, .1)))
        self.assertGreater(block.e_tot, low.e_tot + .05)
        for update in (False, True):
            mf = london.RHF(mol, (0, 0, .12)).follow_orbitals(block.mo_coeff, block.mo_occ, update)
            ref = solve(london.RHF(mol, (0, 0, .12)).occupy_blocks({0: 2, -1: 1}))
            solve(mf, block.make_rdm1())
            self.assertAlmostEqual(mf.e_tot, ref.e_tot, 8)
        self.assertLess(solve(mf.copy().aufbau(), low.make_rdm1()).e_tot, mf.e_tot - .05)
        self.assertIsNotNone(mf._follow)
        # two-component and unrestricted
        mol = gto.M(atom="B 0 0 0; H 0 0 2.3", unit="B", basis="def2-svp", spin=2, verbose=0)
        u = solve(london.UHF(mol, (0, 0, .1)).occupy_blocks({0: (4, 2)}))
        g = u.to_ghf()
        solve(g.follow_orbitals(), g.make_rdm1())
        self.assertAlmostEqual(g.e_tot, u.e_tot, 8)
        self.assertAlmostEqual(solve(u.copy().follow_orbitals(), u.make_rdm1()).e_tot, u.e_tot, 8)

    def test_convergence_aids(self):
        mol = gto.M(atom="N 0 0 0; H .3 1.5 1.2; H .1 -1.5 1.2", unit="B", basis="def2-svp", spin=1,
                    verbose=0)
        B = (.03, -.02, .05)
        e = solve(london.UHF(mol, B).density_fit("def2-universal-jkfit")).e_tot
        # Turbomole 8.0.1, GHF
        self.assertAlmostEqual(e, -55.545705257304, 6)
        for key, val in (("damp", .3), ("level_shift", .3), ("DIIS", scf.ADIIS), ("DIIS", scf.EDIIS),
                         ("diis_space", 12)):
            for cls in (london.UHF, london.GHF):
                mf = cls(mol, B).density_fit("def2-universal-jkfit")
                setattr(mf, key, val)
                self.assertAlmostEqual(solve(mf).e_tot, e, 7)

    def test_smearing(self):
        mol = gto.M(atom="B 0 0 0; H 0 0 2.3", unit="B", basis="def2-svp", verbose=0)
        B = (0, 0, .28)
        pts = np.random.default_rng(3).normal(size=(9, 3))
        for cls in (london.RHF, london.UHF, london.GHF):
            mf = scf.addons.smearing(cls(mol, B), sigma=.1, method="fermi")
            solve(mf)
            occ = np.hstack(mf.mo_occ) if cls is london.UHF else mf.mo_occ
            self.assertAlmostEqual(occ.sum(), 6, 7)
            self.assertTrue(np.any((occ > .002) & (occ < .998)))
            dm = mf.make_rdm1()
            rho = eval_rho_j(mol, dm, pts, B)[0]
            c, n = mf.mo_coeff, mf.mo_occ
            if cls is london.UHF:
                c, n = np.hstack(c), np.hstack(n)
            psi = c.reshape(-1, mol.nao, c.shape[-1])
            ao = london.dft.eval_ao(mol, pts, B)
            self.assertLess(abs(rho - sum((abs(ao.dot(x))**2).dot(n) for x in psi)).max(), 1e-10)

    def test_smearing_spin(self):
        # the Zeeman energy is part of the orbital energies: without fix_spin the
        # electrons go to the more stable high-spin state
        mol = gto.M(atom="B 0 0 0; H 0 0 2.3", unit="B", basis="def2-svp", verbose=0)
        for fix in (True, False):
            mf = scf.addons.smearing(london.UHF(mol, (0, 0, .28)), sigma=.03, method="fermi",
                                     fix_spin=fix)
            solve(mf)
            na, nb = (np.sum(x) for x in mf.mo_occ)
            if fix:
                self.assertAlmostEqual(na, nb, 6)
            else:
                self.assertGreater(na - nb, 1.9)

    def test_errors(self):
        mol = gto.M(atom=CH, unit="B", basis="sto-3g", spin=1, verbose=0)
        self.assertRaises(ValueError, london.UHF(mol, (0, 0, .1)).occupy_blocks, {0: (4, 3)})
        self.assertRaises(ValueError, london.UHF(mol, (.1, 0, 0)).occupy_blocks, {1: (4, 2)})
        self.assertRaises(ValueError, london.UHF(mol, (.1, 0, 0)).occupy_blocks, {5: (4, 3)})
        self.assertRaises(NotImplementedError, london.GHF(mol, (.1, 0, 0)).occupy_blocks, {1: 7})
        self.assertRaises(ValueError, london.UHF(mol, (.1, 0, 0)).follow_orbitals)
        # the state to follow must have the electrons of the calculation
        h2 = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='B', basis='sto-3g', verbose=0)
        r = london.RHF(h2, (.03, -.02, .05)).run()
        self.assertRaises(ValueError, r.follow_orbitals, r.mo_coeff, [2, 2])
        self.assertRaises(ValueError, r.follow_orbitals, r.mo_coeff, [0, 0])
        ion = gto.M(atom='H 0 0 0; H 0 0 1.4', unit='B', basis='sto-3g', charge=1, spin=1, verbose=0)
        u = london.UHF(ion, (.03, -.02, .05)).run()
        self.assertRaises(ValueError, u.follow_orbitals, u.mo_coeff, u.mo_occ[::-1])
        u.follow_orbitals(u.mo_coeff, u.mo_occ)


if __name__ == "__main__":
    print("Full Tests for occupations in a magnetic field")
    unittest.main()
