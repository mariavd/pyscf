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
from pyscf import gto, scf, london
from pyscf.london import grad, hessian

FIT = "def2-universal-jkfit"


def solve(mf, dm0=None):
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def numerical(mf):
    """Two steps, to remove the leading error"""
    return (4 * hessian.gradient(mf, 2e-3) - hessian.gradient(mf, 4e-3)) / 3


class KnownValues(unittest.TestCase):
    def check(self, mf, tol=5e-8):
        g = mf.nuc_grad_method().kernel()
        self.assertLess(abs(g - numerical(mf)).max(), tol)
        self.assertLess(abs(g.sum(axis=0)).max(), 1e-8)
        # no torque about the field, also for a moved gauge origin
        torque = np.cross(mf.mol.atom_coords(), g).sum(axis=0)
        self.assertLess(abs(torque.dot(mf.B)), 1e-8)
        return g

    def test_zero_field(self):
        """Density-fitted RHF and UHF of PySCF"""
        for atom, spin in (("H 0 0 0; F .1 .2 1.75", 0), ("H 0 0 0; O .1 .2 1.85", 1)):
            mol = gto.M(atom=atom, unit="B", basis="def2-svp", spin=spin, verbose=0)
            ref = solve((scf.RHF if spin == 0 else scf.UHF)(mol).density_fit(auxbasis=FIT))
            mf = solve((london.RHF if spin == 0 else london.UHF)(mol, (0, 0, 0)).density_fit(FIT),
                       ref.make_rdm1())
            g0 = ref.nuc_grad_method().kernel()
            self.assertLess(abs(mf.nuc_grad_method().kernel() - g0).max(), 1e-7)

    def test_rhf(self):
        mol = gto.M(atom="O 0 0 .1; H .3 1.4 1.1; H .2 -1.5 1", unit="B", basis="6-31g*", verbose=0)
        g = self.check(solve(london.RHF(mol, (.1, .05, .2)).density_fit(FIT)))
        # the gauge origin
        mf = solve(london.RHF(mol, (.1, .05, .2), (1, -2, 3)).density_fit(FIT))
        self.assertLess(abs(mf.nuc_grad_method().kernel() - g).max(), 1e-7)

    def test_uhf_ghf(self):
        mol = gto.M(atom="He 0 0 0; H 1.5 .2 .9", unit="B", basis="6-31g**", spin=1, verbose=0)
        mf = solve(london.UHF(mol, (.05, .1, .3)))
        g = self.check(mf)
        two = mf.to_ghf()
        self.assertLess(abs(self.check(solve(two, two.make_rdm1())) - g).max(), 1e-7)

    def test_mixed_spins(self):
        """A GHF state that is not an eigenstate of the spin along the field"""
        mol = gto.M(atom="H 0 0 0; H 0 2 .4; H 1.74 1 .1", unit="B", basis="6-31g", spin=1, verbose=0)
        n = mol.nao
        # the spins point to the corners of a triangle
        dm0 = np.zeros((2*n, 2*n), dtype=complex)
        for i, phi in enumerate((0, 2*np.pi/3, 4*np.pi/3)):
            dm0 += np.kron([[1, np.exp(-1j*phi)], [np.exp(1j*phi), 1]], np.diag((np.arange(n) // 2 == i) / 4.))
        for B in ((0, 0, .1), (.1, 0, .1)):
            mf = solve(london.GHF(mol, B), dm0)
            dm = mf.make_rdm1()
            self.assertGreater(abs(dm[:n, n:]).max(), .1)
            self.check(mf)

    def test_high_spin(self):
        """A strong field; an empty spin; stretched uncontracted functions"""
        mol = gto.M(atom="H 0 0 0; H 0 2.7 .1; H 2.3 1.4 0", unit="B", basis="unc-aug-cc-pvdz",
                    spin=3, verbose=0)
        self.check(solve(london.UHF(mol, (0, .1, 1))))

    def test_basis_functions(self):
        """High angular momentum, general contraction, Cartesian functions"""
        basis = [[0, (3., .2, .5), (.5, .8, -.4)], [1, (.8, 1.)], [2, (.9, 1.)], [4, (.7, 1.)]]
        mol = gto.M(atom="He 0 0 0; He .3 1.5 .9", unit="B", basis=basis, verbose=0)
        self.check(solve(london.RHF(mol, (.2, -.1, .3)).density_fit(FIT)))
        mol = gto.M(atom="He 0 0 0; He .3 1.5 .9", unit="B", basis=basis[:2] + [[3, (.7, 1.)]], cart=True,
                    nucmod="G", verbose=0)
        self.check(solve(london.RHF(mol, (.2, -.1, .3)).density_fit(FIT)))

    def test_ghost(self):
        """Basis functions without a nucleus, for counterpoise corrections"""
        mol = gto.M(atom="ghost-H 0 0 0; He 1.1 .3 .9", unit="B", basis="6-31g**", verbose=0)
        g = self.check(solve(london.RHF(mol, (0, .1, .3)).density_fit(FIT)))
        self.assertGreater(abs(g[0]).max(), 1e-5)

    def test_metric(self):
        """Functions of the auxiliary basis left out, Cholesky route"""
        mol = gto.M(atom="H 0 0 0; H .4 0 1.3", unit="B", basis="6-31g", verbose=0)
        aux = [[0, (x, 1.)] for x in (6., 2., .8, .76, .3, .29)] + [[1, (x, 1.)] for x in (1., .95, .4)]
        mf = london.RHF(mol, (.1, .2, .1)).density_fit(aux)
        mf.with_df.linear_dep_threshold = .02
        solve(mf)
        self.assertGreater(len(mf.with_df.metric()[3]), 2)
        g = self.check(mf)
        mf.with_df.metric_decomposition = "cholesky"
        solve(mf)
        self.assertGreater(abs(self.check(mf) - g).max(), 1e-6)

    def test_scanner(self):
        B = np.array((0, 0, .2))
        mol = gto.M(atom="H 0 0 0; H 1.3 0 .5", unit="B", basis="6-31g**", verbose=0)
        mf = solve(london.RHF(mol, B))
        scanner = mf.nuc_grad_method().as_scanner()
        self.assertIs(scanner.as_scanner(), scanner)
        x = mol.atom_coords()
        x[1] += (.1, .05, 0)
        new = mol.set_geom_(x, unit="Bohr", inplace=False)
        e, g = scanner(new)
        ref = solve(london.RHF(new, B))
        self.assertAlmostEqual(e, ref.e_tot, 9)
        self.assertLess(abs(g - ref.nuc_grad_method().kernel()).max(), 1e-6)
        # the object of the caller is unchanged
        self.assertIs(mf.mol, mol)
        mf.check_solution()

    def test_symmetry(self):
        """The point group of the molecule without the field does not apply"""
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="B", basis="6-31g**", symmetry=True, verbose=0)
        mf = solve(london.RHF(mol, (.2, 0, .2)))
        g = mf.nuc_grad_method().kernel()
        self.assertGreater(abs(g[0, 0]), 1e-4)
        self.assertLess(abs(g - numerical(mf)).max(), 5e-8)

    def test_optimizer(self):
        """H2 turns into the direction of the field"""
        mol = gto.M(atom="H 0 0 0; H .9 0 1.2", unit="B", basis="6-31g**", verbose=0)
        g = solve(london.RHF(mol, (0, 0, .2))).nuc_grad_method()
        self.assertRaises(NotImplementedError, g.optimizer, "berny")
        try:
            opt = g.optimizer()
        except ImportError:
            self.skipTest("geomeTRIC is not installed")
        d = opt.kernel().atom_coords()
        d = d[1] - d[0]
        self.assertAlmostEqual(np.linalg.norm(d), 1.3708, 3)
        self.assertAlmostEqual(abs(d[2]) / np.linalg.norm(d), 1, 6)

    def test_refused(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="B", basis="sto-3g", verbose=0)
        self.assertRaises(TypeError, grad.Gradients, scf.RHF(mol))
        self.assertRaises(NotImplementedError, london.RKS(mol, (0, 0, .1), "pbe").nuc_grad_method)
        mf = london.RHF(mol, (0, 0, .1)).run()
        g = mf.Gradients()
        self.assertRaises(NotImplementedError, g.get_veff)
        mf.B = (0, 0, .2)
        self.assertRaises(RuntimeError, g.kernel)


if __name__ == "__main__":
    print("Full Tests for nuclear gradients in a magnetic field")
    unittest.main()
