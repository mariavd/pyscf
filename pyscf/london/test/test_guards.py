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

"""Calculations that must be refused, or repeated after a change of the settings"""

import os
import tempfile
import unittest
from unittest import mock
import numpy as np
from pyscf import gto, london
from pyscf.london.current import read_turbomole

B = np.array([.15, -.11, .23])
Z = np.array([0., 0., 1.])


def h2(basis="sto-3g", atom="H"):
    return gto.M(atom="%s 0 0 0; %s 0 0 1.4" % (atom, atom), unit="B", basis=basis, verbose=0)


def solve(mf):
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf


class KnownValues(unittest.TestCase):
    def test_occupations(self):
        for cls, args in ((london.UHF, ()), (london.UKS, ("pbe",))):
            for nelec in ((3, -1), (1, 0), (1.5, .5), (2, 1), (2,)):
                mf = cls(h2("6-31g"), .12 * Z, *args)
                mf.nelec = nelec
                with self.assertRaises(ValueError):
                    mf.kernel()
            # more electrons of one spin than orbitals
            mf = cls(h2(atom="He"), .12 * Z, *args)
            mf.nelec = (4, 0)
            with self.assertRaises(ValueError):
                mf.kernel()

            for select in ("follow", "blocks"):
                mf = solve(cls(h2(), .12 * Z, *args))
                if select == "follow":
                    mf.follow_orbitals()
                else:
                    mf.occupy_blocks({0: (1, 1)})
                self.assertEqual(solve(mf).mo_occ.sum(axis=1).tolist(), [1, 1])
                mf.nelec = (2, 0)
                with self.assertRaises(ValueError):
                    mf.kernel()
                # a new selection for the new occupation
                if select == "blocks":
                    mf.occupy_blocks({0: (2, 0)})
                    self.assertEqual(solve(mf).mo_occ.sum(axis=1).tolist(), [2, 0])
            mf = solve(cls(h2(), .12 * Z, *args))
            mf.follow_orbitals()
            mf.reset(h2(atom="He"))
            with self.assertRaises(ValueError):
                mf.kernel()

        for label in (.5, float("nan")):
            with self.assertRaises(ValueError):
                london.UHF(h2(), .12 * Z).occupy_blocks({label: (1, 1)})

    def test_basis_changed_in_place(self):
        for cls, args in ((london.RHF, ()), (london.UHF, ()), (london.RKS, ("pbe",))):
            mol = h2()
            mf = solve(cls(mol, B, *args))
            mol.build(basis="minao")
            self.assertAlmostEqual(solve(mf).e_tot, solve(cls(mol, B, *args)).e_tot, 9)

    def test_auxbasis_changed_in_place(self):
        mol = h2()
        aux = {"H": "weigend"}
        mf = solve(london.RHF(mol, B).density_fit(auxbasis=aux))
        old = mf.e_tot
        aux["H"] = "cc-pvtz-jkfit"
        ref = solve(london.RHF(mol, B).density_fit(auxbasis=aux))
        self.assertGreater(abs(ref.e_tot - old), 1e-7)
        self.assertAlmostEqual(solve(mf).e_tot, ref.e_tot, 10)

    def test_grid_after_translation(self):
        for cls in (london.RKS, london.UKS):
            mol = h2("6-31g")
            mf = cls(mol, B, "pbe")
            mf.grids.level = 1
            e = solve(mf).e_tot
            mol.set_geom_(mol.atom_coords() + [3, 2, 1], unit="B", inplace=True)
            self.assertAlmostEqual(solve(mf).e_tot, e, 8)
            mol.set_geom_(mol.atom_coords() + [3, 2, 1], unit="B", inplace=True)
            dm = mf.make_rdm1()
            ref = cls(mol, B, "pbe")
            ref.grids.level = 1
            self.assertAlmostEqual(mf.energy_tot(dm), ref.energy_tot(dm), 9)

    def test_grid_not_reset_without_change(self):
        mf = london.RKS(h2("6-31g"), B, "pbe")
        mf.grids.level = 0
        mf.grids.build()
        with mock.patch.object(mf.grids, "reset") as reset:
            solve(mf)
            solve(mf)
            reset.assert_not_called()

    def test_check_solution(self):
        def new(cls=london.RHF, *args):
            return cls(h2("6-31g"), .01 * Z, *args)
        mf = new()
        with self.assertRaises(RuntimeError):
            mf.check_solution()
        solve(mf)
        self.assertIs(mf.check_solution(), mf)
        for change in (lambda f: setattr(f, "B", .9 * Z),
                       lambda f: setattr(f, "origin", (0, 1, 0)),
                       lambda f: setattr(f, "mo_coeff", f.mo_coeff * 1j),
                       lambda f: setattr(f, "mo_occ", f.mo_occ[::-1]),
                       lambda f: setattr(f, "converged", False),
                       lambda f: f.density_fit(auxbasis="weigend"),
                       lambda f: setattr(f.with_df, "linear_dep_threshold", 1e-5),
                       lambda f: f.mol.set_geom_(f.mol.atom_coords() * 1.1, unit="B"),
                       lambda f: f.mol.build(basis="sto-3g")):
            mf = solve(new())
            res = change(mf)
            with self.assertRaises(RuntimeError):
                (res if isinstance(res, london.scf._LondonSCF) else mf).check_solution()
        mf = solve(new())
        mf.B = .9 * Z
        solve(mf).check_solution()

        mf = solve(new(london.UHF))
        self.assertTrue(mf.to_ghf().converged)
        mf.to_ghf().check_solution()
        mf.nelec = (2, 0)
        with self.assertRaises(RuntimeError):
            mf.check_solution()
        self.assertFalse(mf.to_ghf().converged)

        for change in (lambda f: setattr(f, "xc", "pbe0"), lambda f: setattr(f.grids, "level", 1)):
            mf = solve(new(london.UKS, "pbe"))
            mf.check_solution()
            mf.to_gks().check_solution()
            change(mf)
            with self.assertRaises(RuntimeError):
                mf.check_solution()

    def test_field_free_methods(self):
        for cls, args in ((london.RHF, ()), (london.UHF, ()), (london.GHF, ()),
                          (london.RKS, ("pbe",)), (london.UKS, ("pbe",)), (london.GKS, ("pbe",))):
            mf = cls(h2(), B, *args)
            self.assertTrue(mf.london_orbitals)
            for name in ("NMR", "NSR", "SSC", "HFC", "EFG", "GTensor", "ZFS", "Polarizability",
                         "Magnetizability", "RotationalGTensor"):
                with self.assertRaises(NotImplementedError):
                    getattr(mf, name)()

    def test_range_separation(self):
        mol = h2("6-31g")
        warm = solve(london.RHF(mol, B))
        for omega in (-1, 1):
            with mol.with_range_coulomb(omega):
                for mf in (warm, london.RHF(mol, B), london.UKS(mol, B, "pbe")):
                    with self.assertRaises(NotImplementedError):
                        mf.kernel()
                with self.assertRaises(NotImplementedError):
                    warm.get_jk(mol, warm.make_rdm1())
        self.assertAlmostEqual(solve(warm).e_tot, solve(london.RHF(mol, B)).e_tot, 11)

    def test_vectors(self):
        mol = h2()
        for bad in (B + 1j * Z, B[:2], [B, B], (0, 0, np.nan), (0, 0, np.inf), "abc"):
            with self.assertRaises(ValueError):
                london.RHF(mol, bad)
            with self.assertRaises(ValueError):
                london.RHF(mol, B, origin=bad)
            mf = london.RHF(mol, B)
            for name in ("B", "origin"):
                with self.assertRaises(ValueError):
                    setattr(mf, name, bad)
            with self.assertRaises(ValueError):
                london.int1e.atom_phases(mol, B, bad)

    def test_follow_translated(self):
        # the coefficients of the reference need the phases of the new positions
        B, r = .5, 1.4
        d = 2 * np.pi / (B * r)

        def mf(y):
            mol = gto.M(atom=[("H", (-r / 2, y, 0)), ("H", (r / 2, y, 0))], unit="B",
                        basis="sto-3g", verbose=0)
            return london.RHF(mol, B * Z)
        ref = solve(mf(0))
        A = london.int1e.atom_phases(ref.mol, ref.B)
        atom = [x[0] for x in ref.mol.ao_labels(fmt=None)]
        c = ref.mo_coeff * np.exp(1j * d * A[atom, 1])[:, None]
        new = solve(mf(d).follow_orbitals(c, ref.mo_occ))
        self.assertAlmostEqual(new.e_tot, ref.e_tot, 9)
        self.assertEqual(new.mo_occ.tolist(), [2, 0])

    def test_read_turbomole(self):
        mol = gto.M(atom="H", spin=1, basis="sto-3g", verbose=0)
        good = [(1, "nsaos=   2", (1., 0.)), (2, "nsaos=   2", (0., 1.))]

        def read(re, im):
            with tempfile.TemporaryDirectory() as tmp:
                for ext, cols in (("r", re), ("i", im)):
                    with open(os.path.join(tmp, "spinor." + ext), "w") as f:
                        f.write("$spinor_%s   scfconv=8   format(4d20.14)\n" % ext)
                        for i, n, c in cols:
                            f.write("%6d  a      eigenvalue=-.5000D+00   %s\n" % (i, n))
                            f.write("".join("%20.12E" % v for v in c).replace("E", "D") + "\n")
                        f.write("$end\n")
                return read_turbomole(tmp, mol)
        self.assertEqual(np.shape(read(good, good))[-1], 2)
        for bad in (good[:1], good[::-1], [good[0], good[0]], [],
                    [good[0], (2, "nsaos=   2", (0.,))],
                    [good[0], (2, "nsaos=   4", (0., 1.))],
                    [good[0], (2, "", (0., 1.))],
                    [good[0], (2, "nsaos=   2", (0., np.nan))]):
            for re, im in ((good, bad), (bad, good)):
                with self.assertRaises(ValueError):
                    read(re, im)


if __name__ == "__main__":
    unittest.main()
