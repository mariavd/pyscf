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
from pyscf import gto, scf, df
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


if __name__ == "__main__":
    print("Full Tests for London density fitting")
    unittest.main()
