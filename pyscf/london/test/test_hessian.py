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
from pyscf.london import hessian

FIT = "def2-universal-jkfit"


def solve(mf, dm0=None):
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 150
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


class KnownValues(unittest.TestCase):
    def test_zero_field(self):
        """Analytic derivatives of density-fitted RHF and UHF without a field"""
        for atom, spin in (("H 0 0 0; F .1 .2 1.75", 0), ("H 0 0 0; O .1 .2 1.85", 1)):
            mol = gto.M(atom=atom, unit="B", basis="6-31g", spin=spin, verbose=0)
            ref = solve((scf.RHF if spin == 0 else scf.UHF)(mol).density_fit(auxbasis=FIT))
            mf = solve((london.RHF if spin == 0 else london.UHF)(mol, (0, 0, 0)).density_fit(FIT),
                       ref.make_rdm1())
            g0 = ref.nuc_grad_method().kernel()
            self.assertLess(abs(hessian.gradient(mf) - g0).max(), 5e-6)
            h, asym = hessian.hessian(mf, return_asymmetry=True)
            hess = ref.Hessian()
            hess.auxbasis_response = 2
            self.assertLess(abs(h - hess.kernel()).max(), 5e-4)
            self.assertLess(asym, 5e-4)

    def test_field(self):
        """Forces against SCF energies; rotation about the field; orientation"""
        B = np.array([0, 0, .2])
        mol = gto.M(atom="H 0 0 0; H 1.3 0 .5", unit="B", basis="6-31g**", verbose=0)
        mf = solve(london.RHF(mol, B))
        g = hessian.gradient(mf)
        x = mol.atom_coords()
        e = []
        for s in (1, -1):
            y = x.copy()
            y[0] += np.array([.002, 0, .004]) * s
            e.append(solve(london.RHF(mol.set_geom_(y, unit="Bohr", inplace=False), B)).e_tot)
        self.assertAlmostEqual((e[0] - e[1]) / 2, g[0].dot([.002, 0, .004]), 8)
        # no torque about the field
        self.assertAlmostEqual(np.cross(x, g).sum(axis=0)[2], 0, 6)

    def test_classes(self):
        """UHF and GHF agree; UKS against SCF energies"""
        B = (.05, 0, .3)
        mol = gto.M(atom="He 0 0 0; H 1.5 .2 .9", unit="B", basis="6-31g**", spin=1, verbose=0)
        mf = solve(london.UHF(mol, B))
        g = hessian.gradient(mf)
        self.assertLess(abs(hessian.gradient(solve(mf.to_ghf(), mf.to_ghf().make_rdm1())) - g).max(), 1e-6)
        mf = solve(london.UKS(mol, B, "pbe0"))
        e = []
        for s in (1, -1):
            y = mol.atom_coords()
            y[1, 0] += .002 * s
            e.append(solve(london.UKS(mol.set_geom_(y, unit="Bohr", inplace=False), B, "pbe0"),
                           mf.make_rdm1()).e_tot)
        self.assertAlmostEqual((e[0] - e[1]) / .004, hessian.gradient(mf)[1, 0], 5)

    def test_saddle(self):
        """Closed-shell H2: minimum along the field, saddle point across it"""
        for axis, negative in (((0, 0, 1.), 0), ((1., 0, 0), 1)):
            r = 1.35
            for _ in range(6):
                mol = gto.M(atom=[("H", (0, 0, 0)), ("H", r * np.array(axis))],
                            unit="B", basis="6-31g**", verbose=0)
                mf = solve(london.RHF(mol, (0, 0, .2)))
                g = hessian.gradient(mf)
                if abs(g).max() < 1e-5:
                    break
                r -= g[1].dot(axis) / .4
            res = hessian.analyse(mol, hessian.hessian(mf), mf.B, g)
            self.assertLess(res["max_gradient"], 1e-5)
            self.assertEqual(res["negative"], negative)
            self.assertEqual(len(res["curvature"]), 3 if axis[2] else 2)
            self.assertLess(abs(res["zero_rotation"]), 5e-5)
            self.assertGreater(res["turning"][0], .99)
            self.assertLess(res["turning"][-1], 1e-6)

    def test_ghost_atoms(self):
        """A point without basis functions, as for NICS, does not change the modes;
        ghost atoms with basis functions are refused"""
        atom = [("H", (0, 0, 0)), ("H", (0, 0, 1.4))]
        ref = gto.M(atom=atom, unit="B", basis="sto-3g", verbose=0)
        mf = solve(london.RHF(ref, (0, .1, .2)))
        res0 = hessian.analyse(ref, hessian.hessian(mf), mf.B, hessian.gradient(mf))
        for position in (0, 2):  # also where the last atom is a real one
            atoms = list(atom)
            atoms.insert(position, ("X", (.3, 1., .7)))
            mol = gto.M(atom=atoms, unit="B", basis={"H": "sto-3g"}, verbose=0)
            mf = solve(london.RHF(mol, (0, .1, .2)))
            h = hessian.hessian(mf)
            res = hessian.analyse(mol, h, mf.B, hessian.gradient(mf))
            self.assertLess(abs(h[position]).max(), 1e-7)
            self.assertLess(abs(res["wavenumber"] - res0["wavenumber"]).max(), 1e-2)
            self.assertLess(abs(res["curvature"] - res0["curvature"]).max(), 1e-7)
            self.assertEqual(res["modes"].shape, (len(res0["curvature"]), 3, 3))
            self.assertEqual(abs(res["modes"][:, position]).max(), 0)
        mol = gto.M(atom=atom + [("X-H", (0, 0, 3.))], unit="B", basis="sto-3g", verbose=0)
        self.assertRaises(ValueError, hessian.analyse, mol, np.zeros((3, 3, 3, 3)), (0, 0, .1))

    def test_refused(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="B", basis="sto-3g", verbose=0)
        self.assertRaises(TypeError, hessian.gradient, scf.RHF(mol).run())
        self.assertRaises(RuntimeError, hessian.gradient, london.RHF(mol, (0, 0, .1)))

    def test_fitting_route(self):
        # every displaced geometry must use the route and the threshold of mf
        for route, thr in (("eig", 1e-9), ("cholesky", 1e-10)):
            h2 = gto.M(atom="H 0 0 0; H 0 0 1.4", unit="B", basis="6-31g", verbose=0)
            mf = london.RHF(h2, (0, .1, 0))
            mf.with_df.metric_decomposition = route
            mf.with_df.linear_dep_threshold = thr
            mf.run()
            m = hessian._displaced(mf, h2.atom_coords() + [[0, 0, .01], [0, 0, 0]])[0]
            self.assertEqual(m.with_df.metric_decomposition, route)
            self.assertEqual(m.with_df.linear_dep_threshold, thr)


if __name__ == "__main__":
    print("Full Tests for the Hessian in a magnetic field")
    unittest.main()
