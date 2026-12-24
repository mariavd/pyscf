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
from pyscf import gto, dft
from pyscf.london import int1e

B = np.array([0.03, -0.05, 0.1])
ORIG = np.array([5., 3., -2.])


def setUpModule():
    global mol, grids, wf, dwf
    mol = gto.M(atom="O 0 0 0.2; H 0 1.4 -0.9; H 0.3 -1.4 -0.8", unit="B",
                basis="def2-svp", verbose=0)
    grids = dft.gen_grid.Grids(mol)
    grids.level = 6
    grids.prune = None
    grids.build()
    # London orbitals and their gradients, written out independently
    ao = mol.eval_gto("GTOval_sph_deriv1", grids.coords)
    R = np.array([mol.atom_coord(l[0]) for l in mol.ao_labels(fmt=None)])
    k = -.5 * np.cross(B, R)
    ph = np.exp(1j * grids.coords.dot(k.T))
    wf = ao[0] * ph
    dwf = ao[1:] * ph + 1j * k.T[:, None] * wf


def tearDownModule():
    global mol, grids, wf, dwf
    del mol, grids, wf, dwf


class KnownValues(unittest.TestCase):
    def test_ovlp(self):
        s = int1e.get_ovlp(mol, B)
        self.assertLess(abs(s - s.conj().T).max(), 1e-13)
        ref = (wf.conj() * grids.weights[:, None]).T.dot(wf)
        self.assertLess(abs(s - ref).max(), 1e-6)
        self.assertLess(abs(s - int1e.get_ovlp(mol, B, ORIG)).max(), 1e-13)
        s0 = int1e.get_ovlp(mol, B * 0)
        self.assertLess(abs(s0 - mol.intor("int1e_ovlp")).max(), 1e-14)

    def test_kin_zero_field(self):
        for cart in (False, True):
            m = mol.copy()
            m.cart = cart
            t = int1e.get_kin(m, B * 0)
            self.assertLess(abs(t - m.intor("int1e_kin")).max(), 1e-12)

    def test_kin_atom(self):
        # one atom at the origin: London orbitals have no phase
        he = gto.M(atom="He", basis="def2-tzvp", verbose=0)
        b = .5
        t = int1e.get_kin(he, [0, 0, b])
        r2 = he.intor("int1e_rr").reshape(3, 3, he.nao, he.nao)
        lz = -1j * he.intor("int1e_cg_irxp")[2]
        ref = he.intor("int1e_kin") + .5*b*lz + b**2/8*(r2[0, 0] + r2[1, 1])
        self.assertLess(abs(t - ref).max(), 1e-12)

    def test_kin(self):
        t = int1e.get_kin(mol, B)
        self.assertLess(abs(t - t.conj().T).max(), 1e-12)
        self.assertLess(abs(t - int1e.get_kin(mol, B, ORIG)).max(), 1e-11)
        A = .5 * np.cross(B, grids.coords)
        pi = -1j * dwf + A.T[:, :, None] * wf
        ref = .5 * np.einsum("xgi,g,xgj->ij", pi.conj(), grids.weights, pi)
        self.assertLess(abs(t - ref).max(), 1e-6)

    def test_angmom(self):
        c = np.array([.5, -.3, .2])
        l = int1e.get_angmom(mol, B, center=c)
        r = (grids.coords - c).T[:, :, None]
        p = -1j * dwf
        rp = np.array([r[1]*p[2] - r[2]*p[1], r[2]*p[0] - r[0]*p[2],
                       r[0]*p[1] - r[1]*p[0]])
        ref = np.einsum("gi,g,xgj->xij", wf.conj(), grids.weights, rp)
        self.assertLess(abs(l - ref).max(), 2e-6)


if __name__ == "__main__":
    print("Full Tests for London one-electron integrals")
    unittest.main()
