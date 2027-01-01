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
from scipy.spatial.transform import Rotation
from pyscf import gto, scf, london, qmmm, solvent

BOHR = 0.529177210903
H2O = "O 0 0 0.2; H 0 1.4 -0.9; H 0.3 -1.4 -0.8"


def benzene(shift=(0, 0, 0), rot=np.eye(3), **kwargs):
    phi = np.radians(30 + 60*np.arange(6))
    ring = np.array([np.cos(phi), np.sin(phi), 0*phi]).T / BOHR
    atoms = [("C", x) for x in ring*1.39] + [("H", x) for x in ring*(1.39+1.09)]
    atoms = [(s, rot.dot(x) + np.array(shift)) for s, x in atoms]
    kwargs = {"basis": "def2-svp", "verbose": 0, **kwargs}
    return gto.M(atom=atoms, unit="B", **kwargs)


# the auxiliary basis of the calculations with Turbomole
FIT = "def2-universal-jkfit"


def run(method, mol, B, tol=1e-10, fit=None, **kwargs):
    mf = method(mol, B, **kwargs).density_fit(fit)
    mf.conv_tol = tol
    mf.kernel()
    assert mf.converged
    return mf


class KnownValues(unittest.TestCase):
    def test_zero_field(self):
        mol = benzene()
        ref = scf.RHF(mol).density_fit(auxbasis=FIT)
        ref.conv_tol = 1e-10
        e0 = ref.kernel()
        # Turbomole 8.0.1, RI-J + RI-K
        self.assertAlmostEqual(e0, -230.53567850333, 7)
        self.assertAlmostEqual(run(london.RHF, mol, [0, 0, 0], fit=FIT).e_tot, e0, 9)
        self.assertAlmostEqual(run(london.GHF, mol, [0, 0, 0], fit=FIT).e_tot, e0, 9)

    def test_turbomole_bz(self):
        mol = benzene()
        mf = run(london.RHF, mol, [0, 0, .01], fit=FIT)
        self.assertAlmostEqual(mf.e_tot, -230.53455595248, 7)
        lz = np.einsum("xij,ji->x", mf.angular_momentum_matrix(), mf.make_rdm1())
        self.assertLess(abs(lz - [0, 0, -1.69049747617]).max(), 2e-5)
        self.assertAlmostEqual(run(london.GHF, mol, [0, 0, .01], fit=FIT).e_tot, mf.e_tot, 8)

    def test_turbomole_by(self):
        mf = run(london.GHF, benzene(), [0, .01, 0], fit=FIT)
        self.assertAlmostEqual(mf.e_tot, -230.53527068435, 7)
        # spin-down spinors are lower in energy
        n = mf.mol.nao
        c = mf.mo_coeff[:, 41]
        s = mf.get_ovlp()[:n, :n]
        sy = 2 * (c[:n].conj().dot(s).dot(-.5j * c[n:])).real
        self.assertAlmostEqual(sy, .5, 3)

    def test_invariance(self):
        b = np.array([0, .02, .05])
        e0 = run(london.RHF, benzene(basis="sto-3g"), b).e_tot
        e1 = run(london.RHF, benzene((50, 30, -20), basis="sto-3g"), b).e_tot
        self.assertAlmostEqual(e0, e1, 8)
        e1 = run(london.RHF, benzene(basis="sto-3g"), b, origin=(5, 3, -2)).e_tot
        self.assertAlmostEqual(e0, e1, 8)
        rot = Rotation.from_rotvec([.3, -.9, .5]).as_matrix()
        e1 = run(london.GHF, benzene(rot=rot, basis="sto-3g"), rot.dot(b)).e_tot
        self.assertAlmostEqual(e0, e1, 8)

    def test_open_shell(self):
        # H atom at its own origin equals the common-origin treatment;
        # in a common shift the energy does not change
        h = gto.M(atom="H", basis="aug-cc-pvtz", spin=1, verbose=0)
        b = .1
        r2 = h.intor("int1e_rr").reshape(3, 3, h.nao, h.nao)
        hc = scf.hf.get_hcore(h) + b**2/8 * (r2[0, 0] + r2[1, 1])
        lz = -1j * h.intor("int1e_cg_irxp")[2]
        e_ref = scf.hf.eig(hc + .5*b*lz, h.intor("int1e_ovlp"))[0][0] - b/2
        e0 = run(london.GHF, h, [0, 0, b]).e_tot
        self.assertAlmostEqual(e0, e_ref, 5)   # self-interaction error of the fit
        h1 = gto.M(atom="H 3 4 5", basis="aug-cc-pvtz", spin=1, verbose=0)
        self.assertAlmostEqual(run(london.GHF, h1, [0, 0, b]).e_tot, e0, 8)
        e1 = run(london.GHF, h, [b/np.sqrt(3)]*3).e_tot
        self.assertAlmostEqual(e1, e0, 8)

    def test_not_implemented(self):
        mf = london.RHF(gto.M(atom="He", verbose=0), [0, 0, .1])
        for f in (mf.dip_moment, mf.stability):
            self.assertRaises(NotImplementedError, f)
        h = gto.M(atom="H", spin=1, verbose=0)
        self.assertRaises(ValueError, london.RHF, h, [0, 0, .1])

    def test_open_shell_ground_state(self):
        # The lower Zeeman level is found also in a weak field of any direction
        mol = gto.M(atom="H", spin=1, basis="def2-svp", verbose=0)
        e0 = scf.UHF(mol).density_fit(auxbasis=FIT).kernel()
        for axis in ((0, 0, 1), (0, 1, 0), (-1, 0, 0), (1, 1, 1), (1, 1, -1)):
            B = 1e-3 * np.array(axis) / np.linalg.norm(axis)
            self.assertAlmostEqual(run(london.GHF, mol, B).e_tot, e0 - 5e-4, 6)

    def test_changed_settings(self):
        # Every change after a calculation must reach the integrals
        mol = gto.M(atom=H2O, unit="B", basis="6-31g", verbose=0)
        B1, B2 = np.array((.05, 0, .1)), np.array((.05, 0, .2))
        for method in (london.RHF, london.GHF, london.RKS, london.GKS):
            e1 = run(method, mol, B1).e_tot
            e2 = run(method, mol, B2).e_tot
            mf = run(method, mol, B1)
            mf.B[2] = .2
            self.assertAlmostEqual(mf.kernel(), e2, 7)
            mf.B = [.05, 0, .1]
            self.assertAlmostEqual(mf.kernel(), e1, 7)
            # a copy is independent of the original
            dm1 = mf.make_rdm1()
            mf2 = mf.copy()
            mf2.B[2] = .2
            self.assertAlmostEqual(mf2.kernel(), e2, 7)
            self.assertAlmostEqual(mf.B[2], .1, 14)
            self.assertAlmostEqual(mf.energy_tot(dm1), e1, 7)
            # without kernel
            dm2 = mf2.make_rdm1()
            mf.B = B2
            self.assertAlmostEqual(mf.energy_tot(dm2), e2, 7)

    def test_changed_mol(self):
        mol = gto.M(atom=H2O, unit="B", basis="6-31g", verbose=0)
        mol2 = gto.M(atom=H2O.replace("1.4", "1.6"), unit="B", basis="6-31g", verbose=0)
        B = (.05, 0, .1)
        for method in (london.RHF, london.RKS):
            ref = run(method, mol2, B).e_tot
            mf = run(method, mol, B)
            self.assertAlmostEqual(mf.as_scanner()(mol2), ref, 7)
            mf = run(method, mol, B)
            mf.mol = mol2
            self.assertAlmostEqual(mf.kernel(), ref, 7)
        radical = gto.M(atom="H", spin=1, basis="6-31g", verbose=0)
        self.assertRaises(ValueError, mf.reset(radical).kernel)

    def test_changed_auxbasis(self):
        mol = gto.M(atom=H2O, unit="B", basis="6-31g", verbose=0)
        B = (.05, 0, .1)
        mf = run(london.RHF, mol, B)
        e1 = mf.e_tot
        ref = london.RHF(mol, B).density_fit(auxbasis="weigend").run(conv_tol=1e-10)
        mf.with_df.auxbasis = "weigend"
        self.assertAlmostEqual(mf.kernel(), ref.e_tot, 8)
        self.assertGreater(abs(e1 - ref.e_tot), 1e-5)

    def test_finite_nuclei(self):
        mol = gto.M(atom="Ar", basis="cc-pvdz", nucmod="G", verbose=0)
        ref = scf.RHF(mol).density_fit()
        ref.conv_tol = 1e-10
        ref.kernel()
        self.assertAlmostEqual(run(london.RHF, mol, (0, 0, 0), fit="small").e_tot, ref.e_tot, 7)

    def test_open_shell_zero_field(self):
        mol = gto.M(atom="O 0 0 0; O 0 0 1.2", spin=2, basis="6-31g", verbose=0)
        for xc in (None, "pbe"):
            ref = (scf.UHF(mol) if xc is None else mol.UKS(xc=xc))
            ref = ref.density_fit().run(conv_tol=1e-10)
            mf = london.GHF(mol, (0, 0, 0)) if xc is None else london.GKS(mol, (0, 0, 0), xc)
            mf.density_fit("small")
            mf.conv_tol = 1e-10
            self.assertAlmostEqual(mf.kernel(), ref.e_tot, 6)

    def test_unsupported(self):
        mol = gto.M(atom=H2O, unit="B", basis="6-31g", verbose=0)
        for method in (london.RHF, london.GHF, london.RKS, london.GKS):
            mf = method(mol, (0, 0, .1))
            for name in ("PCM", "ddCOSMO", "SMD", "QMMM", "x2c", "newton",
                         "Hessian", "CISD", "CASSCF", "stability"):
                self.assertRaises(NotImplementedError, getattr(mf, name))
            if isinstance(mf, (london.RKS, london.GKS)):
                self.assertRaises(NotImplementedError, mf.MP2)
                self.assertRaises(NotImplementedError, mf.CCSD)
                self.assertRaises(NotImplementedError, mf.Gradients)
            mf = qmmm.mm_charge(mf, [(0, 0, 5.)], [1.])
            self.assertRaises(NotImplementedError, mf.kernel)
            mf = solvent.PCM(method(mol, (0, 0, .1)))
            self.assertRaises(NotImplementedError, mf.kernel)
            self.assertRaises(ValueError, setattr, method(mol, (0, 0, .1)), "B", .1)


if __name__ == "__main__":
    print("Full Tests for London SCF")
    unittest.main()
