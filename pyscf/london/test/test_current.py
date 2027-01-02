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


import os
import tempfile
import unittest
import numpy as np
from pyscf import dft, gto, london
from pyscf.london.current import eval_rho_j, eval_spin_j, read_turbomole
from pyscf.london.test.test_dft import water
from pyscf.london.test.test_scf import benzene, run

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "turbomole_hf")

# x, y, z (bohr), jx, jy, jz per unit field along z
GIMIC_REF = [
    [2.4, -1.4, 0.2, -0.22552, -0.334181, 0.00290021],
    [-1.1, -2.4, 0.7, -0.102367, 0.0436843, 0.00706074],
    [2.4, -0.4, -1.3, -0.00692825, -0.0635682, 0.00239529],
    [-3.1, -1.9, -0.8, -0.0249464, 0.0209343, -0.000522616],
    [1.4, 3.1, -1.8, 0.0256917, -0.0148423, -0.000867122],
    [-3.6, -0.4, -1.8, 0.000413934, 0.0237582, -0.000814547],
    [-0.6, -0.9, 1.2, 0.0116812, -0.00761628, -4.31211e-05],
]


class KnownValues(unittest.TestCase):
    def test_density(self):
        # number of electrons, and the sum over both spins
        mol = water()
        B = (.02, .03, -.05)
        grids = dft.Grids(mol).set(level=5).build()
        dm = run(london.RHF, mol, B).make_rdm1()
        rho, j = eval_rho_j(mol, dm, grids.coords, B)
        self.assertAlmostEqual(rho.dot(grids.weights), 10, 5)
        rho2, j2 = eval_rho_j(mol, np.kron(np.eye(2)*.5, dm), grids.coords, B)
        self.assertLess(abs(rho2 - rho).max() + abs(j2 - j).max(), 1e-11)
        self.assertRaises(ValueError, eval_rho_j, mol, dm[:5, :5], grids.coords, B)

    def test_integral(self):
        # HF/6-31G for water; reference: BAGEL (London orbitals, current)
        mol = water(basis="6-31g")
        B = (.02, .03, -.05)
        mf = london.RHF(mol, B).density_fit(auxbasis="cc-pvtz-jkfit")
        mf.conv_tol = 1e-12
        mf.kernel()
        grids = dft.Grids(mol).set(level=5).build()
        _, j = eval_rho_j(mol, mf.make_rdm1(), grids.coords, B)
        ref = [0.0027968886, -0.0039827236, -0.0000031803]
        self.assertLess(abs(j.dot(grids.weights) - ref).max(), 1e-6)

    def test_integral_benzene(self):
        mol = benzene()
        mf = run(london.RHF, mol, (0, 0, .01))
        grids = dft.Grids(mol).set(level=3).build()
        _, j = eval_rho_j(mol, mf.make_rdm1(), grids.coords, mf.B)
        self.assertLess(abs(j.dot(grids.weights)).max(), 1e-5)

    def test_origin(self):
        mol = water()
        B = (.02, .03, -.05)
        coords = np.random.default_rng(1).normal(size=(50, 3)) * 2
        j = []
        for origin in ((0, 0, 0), (5, -3, 9)):
            mf = london.RHF(mol, B, origin=origin)
            mf.conv_tol = 1e-13
            mf.conv_tol_grad = 1e-9
            mf.kernel()
            j.append(eval_rho_j(mol, mf.make_rdm1(), coords, B, origin)[1])
        self.assertGreater(abs(j[0]).max(), 1e-3)
        self.assertLess(abs(j[0] - j[1]).max(), 1e-8)

    def test_linear_response(self):
        # Reference: j/B from GIMIC 2.2.1 with the first-order densities of
        # PySCF (HF/def2-SVP, no density fitting)
        ref = np.array(GIMIC_REF)
        mol = benzene()
        mf = london.RHF(mol, (0, 0, .001))
        mf.conv_tol = 1e-12
        mf.kernel()
        _, j = eval_rho_j(mol, mf.make_rdm1(), ref[:, :3], mf.B)
        self.assertLess(abs(j.T/.001 - ref[:, 3:]).max(), .01*abs(ref[:, 3:]).max())

    def test_read_turbomole(self):
        # HF molecule, HF/def2-TZVP with RI-J and RI-K, $soghf,
        # $magnetic field 0.2 0.3 -0.5 0.05 (direction, strength)
        mol = gto.M(atom=[("F", (1, -2, .5)), ("H", (1.5, -1, 1.8))], unit="B",
                    basis="def2-tzvp", verbose=0)
        axis = np.array([.2, .3, -.5])
        mf = london.GHF(mol, .05 * axis / np.linalg.norm(axis)).density_fit("def2-universal-jkfit")
        c = read_turbomole(DATA, mol)
        self.assertEqual(c.shape, (2*mol.nao, 10))
        s = c.conj().T.dot(mf.get_ovlp()).dot(c)
        self.assertLess(abs(s - np.eye(10)).max(), 1e-11)
        self.assertAlmostEqual(mf.energy_tot(c.dot(c.conj().T)), -100.06087327099, 7)
        self.assertRaises(ValueError, read_turbomole, DATA, water())
        with tempfile.TemporaryDirectory() as tmp:
            self.assertRaises(OSError, read_turbomole, tmp, mol)

    def test_spin(self):
        # OH radical in a tilted field, gauge origin off the molecule
        mol = gto.M(atom="O 0 0 0; H 0 1.2 1.4", unit="B", spin=1, basis="def2-svp",
                    verbose=0)
        B, origin = np.array((.03, -.02, .05)), (1, 2, -1)
        mf = run(london.GHF, mol, B, origin=origin)
        dm = mf.make_rdm1()
        coords = np.random.default_rng(2).normal(size=(20, 3)) * 1.5
        s, j = eval_spin_j(mol, dm, coords, B, origin)
        self.assertGreater(abs(j).max(), 1e-2)
        # j = -1/2 curl s by finite differences
        ds = np.empty((3, 3, 20))
        dj = np.empty((3, 3, 20))
        for m in range(3):
            h = np.eye(3)[m] * 1e-3
            sp, jp = eval_spin_j(mol, dm, coords + h, B, origin)
            sm, jm = eval_spin_j(mol, dm, coords - h, B, origin)
            ds[m], dj[m] = (sp - sm) / 2e-3, (jp - jm) / 2e-3
        curl = np.array([ds[1, 2] - ds[2, 1], ds[2, 0] - ds[0, 2], ds[0, 1] - ds[1, 0]])
        self.assertLess(abs(j + .5*curl).max(), 2e-5)
        self.assertLess(abs(dj[0, 0] + dj[1, 1] + dj[2, 2]).max(), 1e-4)
        # integrals: 2<S>, no net current, magnetic moment -<S>
        grids = dft.Grids(mol).set(level=5).build()
        s, j = eval_spin_j(mol, dm, grids.coords, B, origin)
        nao = mol.nao
        ovlp = london.int1e.get_ovlp(mol, B, origin)
        d = np.einsum("apbq,qp->ab", dm.reshape(2, nao, 2, nao), ovlp)
        ref = np.array([d[0, 1] + d[1, 0], 1j*(d[0, 1] - d[1, 0]), d[0, 0] - d[1, 1]]).real
        self.assertAlmostEqual(np.linalg.norm(ref), 1, 2)
        self.assertLess(ref.dot(B), 0)
        self.assertLess(abs(s.dot(grids.weights) - ref).max(), 1e-5)
        self.assertLess(abs(j.dot(grids.weights)).max(), 1e-4)
        moment = .5 * np.cross(grids.coords, j.T).T.dot(grids.weights)
        self.assertLess(abs(moment + .5*ref).max(), 1e-4)
        self.assertRaises(ValueError, eval_spin_j, mol, dm[:nao, :nao], coords, B)

    def test_spin_closed_shell(self):
        mol = water()
        B = (.02, .03, -.05)
        dm = run(london.GHF, mol, B).make_rdm1()
        s, j = eval_spin_j(mol, dm, mol.atom_coords() + .3, B)
        self.assertLess(abs(s).max() + abs(j).max(), 1e-6)


if __name__ == "__main__":
    print("Full Tests for current densities with London orbitals")
    unittest.main()
