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

"""Spin blocks against the spin-orbital equations of ccsd.py"""

import unittest
import numpy as np
from pyscf import gto, london
from pyscf.london import ccsd, uccsd

TILTED = (.1, .17, .2)


def reference(atom, spin=0, B=TILTED, basis="6-31g", method=london.UHF):
    mf = method(gto.M(atom=atom, unit="B", basis=basis, spin=spin, verbose=0), B)
    mf.conv_tol = 1e-11
    mf.conv_tol_grad = 1e-6
    mf.kernel()
    assert mf.converged
    return mf


def amplitudes(eris, seed=1):
    """Random amplitudes with the symmetry of t1 and t2"""
    rng = np.random.default_rng(seed)

    def rand(*shape):
        return .1 * (rng.normal(size=shape) + 1j * rng.normal(size=shape))
    (oa, ob), (va, vb) = eris.nocc, eris.nvir
    t2 = []
    for o, v in ((oa, va), (ob, vb)):
        x = rand(o, o, v, v)
        x = x - x.transpose(1, 0, 2, 3)
        t2.append(x - x.transpose(0, 1, 3, 2))
    return (rand(oa, va), rand(ob, vb)), (t2[0], rand(oa, ob, va, vb), t2[1])


SYSTEMS = (
    ("C 0 0 0", 2, (0, 0, .3)),
    ("C 0 0 0", 4, TILTED),
    ("H 0 0 0; H 0 .8 1.3", 2, TILTED),  # no beta electrons
    ("Li 0 0 0; H .5 1 2.5", 0, TILTED),
    ("O 0 0 0; H 1.1 .5 1.4", 1, TILTED),
    ("O 0 0 0; H .3 1.8 .1; H 2.1 -.5 .4", 0, TILTED),
)


class KnownValues(unittest.TestCase):
    def check(self, a, b, tol=1e-9):
        self.assertLess(abs(np.asarray(a) - np.asarray(b)).max(initial=0), tol)

    def test_every_term(self):
        """One iteration, the energy and (T) with random amplitudes"""
        for atom, spin, B in SYSTEMS:
            mf = reference(atom, spin, B)
            for frozen in (None, 1):
                if frozen and min(mf.nelec) == 0:
                    continue
                eris = uccsd._UERIs(mf, frozen)
                full = ccsd._ERIs(mf, frozen)
                other = ccsd._ERIs.from_blocks(eris)
                for name in ("nocc", "nvir", "eocc", "evir", "label", "oooo", "ooov", "oovv", "ovvo", "ovvv", "ovoo"):
                    self.check(getattr(full, name), getattr(other, name), 1e-11)
                self.assertEqual(full.virtual, other.virtual)
                for x, y in zip(full.bvv, other.bvv):
                    self.check(x, y, 1e-11)
                t1, t2 = amplitudes(eris)
                x1, x2 = uccsd.to_spin_orbital(t1, t2)
                self.check(uccsd.energy(eris, t1, t2), ccsd.energy(full, x1, x2))
                self.check(uccsd.triples_energy(eris, t1, t2), ccsd.triples_energy(full, x1, x2))
                new = uccsd.to_spin_orbital(*uccsd.update_amps(eris, t1, t2))
                for x, y in zip(new, ccsd.update_amps(full, x1, x2)):
                    self.check(x, y)

    def test_energies(self):
        """Converged energies of the two codes: GHF uses the spin-orbital one"""
        for atom, spin, B in (SYSTEMS[1], SYSTEMS[4]):
            mf = reference(atom, spin, B)
            out = []
            for m in (mf, mf.to_ghf()):
                mycc = m.CCSD()
                mycc.conv_tol, mycc.conv_tol_normt = 1e-11, 1e-9
                mycc.kernel()
                self.assertTrue(mycc.converged)
                et = mycc.ccsd_t()
                out.append([mycc.e_corr, mycc.e_corr_imag, et, mycc.e_t_imag, mycc.t1_diagnostic()])
            self.check(*out)

    def test_ladder(self):
        """Stored integrals against the factors, other leading indices"""
        mf = reference("O 0 0 0; H 1.1 .5 1.4", 1)
        eris = uccsd._UERIs(mf)
        self.assertEqual(sorted(eris.vvvv), ["aa", "ab", "bb"])
        t1, t2 = amplitudes(eris)
        stored = [eris.ladder(x, key) for x, key in zip(t2, ("aa", "ab", "bb"))]
        nocc, nvir = eris.nocc, eris.nvir
        x = np.einsum("xy,zab->xyzab", np.ones((3, 2)), t2[1][0])
        y = eris.ladder(x, "ab")
        eris.vvvv = {}
        self.check(eris.ladder(x, "ab"), y)
        for x, y, key in zip(t2, stored, ("aa", "ab", "bb")):
            self.check(eris.ladder(x, key), y)
            (k, m) = ("ab".index(s) for s in key)
            exact = np.einsum("aPe,bPf,ijef->ijab", eris.bvv[k], eris.bvv[m], x, optimize=True)
            self.check(y, exact)
        self.assertEqual(t2[1].shape, (nocc[0], nocc[1], nvir[0], nvir[1]))

    def test_ovov(self):
        eris = uccsd._UERIs(reference("O 0 0 0; H 1.1 .5 1.4", 1))
        for key, other in (("ab", "abba"), ("ba", "baab"), ("aa", "aaaa"), ("bb", "bbbb")):
            self.check(eris.ovov[key], -uccsd.block(eris.ovvo, other).transpose(0, 1, 3, 2), 1e-12)

    def test_conversion(self):
        eris = uccsd._UERIs(reference("O 0 0 0; H 1.1 .5 1.4", 1))
        t1, t2 = amplitudes(eris)
        x1, x2 = uccsd.to_spin_orbital(t1, t2)
        b1, b2 = uccsd.to_spin_blocks(x1, x2, eris.nocc, eris.nvir)
        for x, y in zip(t1 + t2, b1 + b2):
            self.check(x, y, 1e-15)
        vector = uccsd.pack(t1, t2)
        b1, b2 = uccsd.unpack(vector, eris.nocc, eris.nvir)
        for x, y in zip(t1 + t2, b1 + b2):
            self.check(x, y, 1e-15)
        self.assertAlmostEqual(np.linalg.norm(vector)**2, np.linalg.norm(x1)**2 + np.linalg.norm(x2)**2, 10)
        x1[0, -1] = 1  # alpha to beta
        with self.assertRaises(ValueError):
            uccsd.to_spin_blocks(x1, x2, eris.nocc, eris.nvir)

    def test_interface(self):
        """The spin-orbital arrays are made once for every run of kernel()"""
        mf = reference("Li 0 0 0; H .5 1 2.5", method=london.RHF)
        mycc = mf.CCSD()
        self.assertIsNone(mycc.t1)
        self.assertIsNone(mycc.t2)
        self.assertIsNone(mycc._eris)
        with self.assertRaises(RuntimeError):
            mycc.spin_blocks()
        mycc.kernel()
        et = mycc.ccsd_t()
        self.assertIsNone(mycc._full)
        self.assertIsNone(mycc._full_eris)
        old = mycc.t1, mycc.t2, mycc._eris
        for x, name in zip(old, ("t1", "t2", "_eris")):
            self.assertIs(getattr(mycc, name), x)
        mycc.make_rdm1()
        for x, name in zip(old, ("t1", "t2", "_eris")):
            self.assertIs(getattr(mycc, name), x)
        mycc.kernel()
        for x, name in zip(old, ("t1", "t2", "_eris")):
            self.assertIsNot(getattr(mycc, name), x)
        # assigned amplitudes are used
        mycc.t1, mycc.t2 = old[:2]
        self.assertIs(mycc.t1, old[0])
        self.assertAlmostEqual(mycc.ccsd_t(), et, 10)
        mycc.t2 = 0 * old[1]
        self.assertGreater(abs(mycc.ccsd_t() - et), 1e-6)


if __name__ == "__main__":
    print("Full Tests for CCSD with separate spins")
    unittest.main()
