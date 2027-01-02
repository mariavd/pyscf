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
from pyscf.london import df as ldf

B = np.array([0.03, -0.05, 0.1])


def setUpModule():
    global mol, dm, dm2
    mol = gto.M(atom="C 0 0 0; O 0 0 2.2; H 1.7 0 -1.1; H -1.7 0 -1.1", unit="B",
                basis="def2-svp", verbose=0)
    np.random.seed(2)
    n = mol.nao
    c = np.random.rand(2*n, 9) - .5 + 1j * (np.random.rand(2*n, 9) - .5)
    dm2 = c.dot(c.conj().T)
    dm = dm2[:n, :n]


def tearDownModule():
    global mol, dm, dm2
    del mol, dm, dm2


def reference_jk(b, d):
    """Straightforward contraction; b[P,i,j] = (ij|P)"""
    vj = np.einsum("pij,pkl,lk->ij", b, b, d, optimize=True)
    vk = np.einsum("pil,pkj,lk->ij", b, b, d, optimize=True)
    return vj, vk


class KnownValues(unittest.TestCase):
    def test_zero_field(self):
        ref = df.DF(mol, auxbasis="def2-universal-jkfit").build()
        vj0, vk0 = ref.get_jk(dm, hermi=0)
        vj, vk = ldf.LondonDF(mol, B*0, auxbasis="def2-universal-jkfit").get_jk(dm)
        self.assertLess(abs(vj - vj0).max(), 1e-10)
        self.assertLess(abs(vk - vk0).max(), 1e-10)

    def test_field(self):
        mydf = ldf.LondonDF(mol, B)
        n = mol.nao
        b = np.concatenate([x for x in mydf.loop(100)])
        self.assertLess(abs(b - b.conj().transpose(0, 2, 1)).max(), 1e-14)
        for d in (dm, dm + 1j * dm.dot(dm.T)):   # Hermitian and general
            vj0, vk0 = reference_jk(b, d)
            vj, vk = mydf.get_jk(d)
            self.assertLess(abs(vj - vj0).max(), 1e-9)
            self.assertLess(abs(vk - vk0).max(), 1e-9)
        vj, vk = mydf.get_jk(np.array([dm, dm * .5]))
        self.assertEqual(vj.shape, (2, n, n))
        self.assertAlmostEqual(abs(vk[0] - 2*vk[1]).max(), 0, 9)

    def test_two_component(self):
        mydf = ldf.LondonDF(mol, B)
        n = mol.nao
        vj, vk = mydf.get_jk(dm2)
        vj0 = mydf.get_jk(dm2[:n, :n] + dm2[n:, n:])[0]
        self.assertLess(abs(vj[:n, :n] - vj0).max(), 1e-9)
        self.assertLess(abs(vj[n:, n:] - vj0).max(), 1e-9)
        self.assertLess(abs(vj[:n, n:]).max(), 1e-14)
        for s in (0, n):
            for t in (0, n):
                vk0 = mydf.get_jk(dm2[s:s+n, t:t+n])[1]
                self.assertLess(abs(vk[s:s+n, t:t+n] - vk0).max(), 1e-9)

    def test_metric_routes(self):
        a = ldf.LondonDF(mol, B, auxbasis="def2-universal-jkfit")
        self.assertEqual(a.metric_decomposition, "eig")
        vj0, vk0 = a.get_jk(dm)
        n = a._cderi.shape[0]
        a.metric_decomposition = "cholesky"    # evaluates the integrals again
        vj, vk = a.get_jk(dm)
        self.assertEqual(a._cderi.shape[0], a.auxmol.nao)
        self.assertLess(abs(vj - vj0).max(), 1e-7)
        self.assertLess(abs(vk - vk0).max(), 1e-7)
        a.metric_decomposition = "eig"
        a.linear_dep_threshold = 1e-2
        a.get_jk(dm)
        self.assertLess(a._cderi.shape[0], n)
        a.metric_decomposition = "svd"
        self.assertRaises(ValueError, a.get_jk, dm)

    def test_names(self):
        """The large set is the default, "small" is that of pyscf.df"""
        mf = london.RHF(mol, B)
        large = ldf.large_auxbasis(mol)
        for name, aux in (("large", large), ("small", df.make_auxbasis(mol)), ("LARGE", large)):
            a, b = ldf.LondonDF(mol, B, auxbasis=name), ldf.LondonDF(mol, B, auxbasis=aux)
            self.assertEqual(ldf.mol_settings(a.make_auxmol()), ldf.mol_settings(b.make_auxmol()))
            self.assertEqual(a._settings(), ldf.LondonDF(mol, B, auxbasis=name.lower())._settings())
        default = ldf.LondonDF(mol, B)._settings()
        self.assertEqual(default, ldf.LondonDF(mol, B, auxbasis="large")._settings())
        self.assertNotEqual(default, ldf.LondonDF(mol, B, auxbasis="small")._settings())
        self.assertEqual(mf._sync_df()._settings(), default)
        self.assertNotEqual(mf.density_fit("small")._sync_df()._settings(), default)
        # None does not change anything
        self.assertEqual(mf.density_fit().with_df.auxbasis, "small")
        self.assertEqual(mf.density_fit("large")._sync_df()._settings(), default)

    def test_large_auxbasis_exact(self):
        """Against exact integrals, without a field. Orbital basis sets without
        polarization functions need more than the products of functions of one atom."""
        h2o = "O 0 0 0; H 1.43 0 1.1; H -1.43 .1 1.1"
        h3 = "H 0 0 0; H 1.65 0 0; H .8 1.43 0"
        for atom, charge, basis, error in ((h2o, 0, "sto-3g", 1e-5), (h2o, 0, "6-31g", 1e-5),
                                           (h2o, 0, "6-31g**", 4e-5), (h2o, 0, "cc-pvtz", 2e-6),
                                           (h3, 1, "6-31g", 1e-5), (h3, 1, "cc-pvdz", 1e-5)):
            m = gto.M(atom=atom, unit="B", charge=charge, basis=basis, verbose=0)
            ref = scf.RHF(m).run(conv_tol=1e-11)
            mf = london.RHF(m, (0, 0, 0))
            mf.conv_tol = 1e-11
            self.assertLess(abs(mf.kernel(ref.make_rdm1()) - ref.e_tot), error)

    def test_large_auxbasis_limits(self):
        """High angular momenta, a point without basis functions, exponents that do not
        overlap"""
        m = gto.M(atom="H 0 0 0; H 0 .5 1.5; X 1 1 1", unit="B", verbose=0,
                  basis={"H": [[0, [1., 1.]], [5, [.8, 1.]]]})
        aux = ldf.large_auxbasis(m)
        self.assertEqual(max(x[0] for x in aux["H"]), 8)
        self.assertNotIn("X", aux)
        self.assertEqual(ldf.LondonDF(m, B).get_naoaux(), ldf.LondonDF(m, B, auxbasis=aux).get_naoaux())

    def test_memory(self):
        a = ldf.LondonDF(mol, B, auxbasis="small")
        ref = a.metric()[4], np.array(a._cderi)
        # the size of the blocks does not matter
        block, free = ldf.BLOCK_MEMORY, ldf._free_memory
        self.assertGreater(free(), 0)
        try:
            ldf.BLOCK_MEMORY = .5
            a.reset()
            self.assertLess(abs(a.metric()[4] - ref[0]).max(initial=0), 1e-12)
            self.assertLess(abs(a._cderi - ref[1]).max(), 1e-11)
            ldf._free_memory = lambda: 1.
            a.reset()
            self.assertRaises(MemoryError, a.build)
            self.assertRaisesRegex(MemoryError, "small", ldf.LondonDF(mol, B).build)
        finally:
            ldf.BLOCK_MEMORY, ldf._free_memory = block, free

    def test_redundant_auxiliary_basis(self):
        # The metric of this auxiliary basis is singular to machine precision:
        # whether its Cholesky decomposition succeeds changes along the path.
        # The energy must not depend on that.
        def et(l, a, b):
            n = int(np.ceil(np.log(b / a) / np.log(1.312))) + 1
            return [[l, [a * 1.312**i, 1.]] for i in range(n)]
        aux = {"H": et(0, .1, 60) + et(1, .15, 20) + et(2, .2, 10)}
        dm0 = None
        e = []
        for x in np.arange(-4, 5) * .005:
            h2 = gto.M(atom=[["H", (.95 + x, 0, 0)], ["H", (-.95, 0, 0)]], unit="B",
                       basis="6-31g", spin=2, verbose=0)
            mf = london.UHF(h2, (0, 0, 1.))
            mf.with_df = ldf.LondonDF(h2, (0, 0, 1.), auxbasis=aux)
            mf.conv_tol = 1e-13
            mf.conv_tol_grad = 1e-7
            mf.kernel(dm0)
            dm0 = mf.make_rdm1()
            e.append(mf.e_tot)
            naux = mf.with_df._cderi.shape[0]
        # a smooth curve has a fourth difference of 5e-10 here
        self.assertLess(abs(np.diff(e, 4)).max(), 3e-9)
        self.assertLess(naux, mf.with_df.auxmol.nao)

        # an exactly redundant basis is an error with Cholesky, not a change of route
        twice = {"H": aux["H"] + aux["H"]}
        a = ldf.LondonDF(h2, (0, 0, 1.), auxbasis=twice)
        a.metric_decomposition = "cholesky"
        self.assertRaises(RuntimeError, a.build)



if __name__ == "__main__":
    print("Full Tests for London density fitting")
    unittest.main()
