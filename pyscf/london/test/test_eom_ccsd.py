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

import copy
import unittest
import numpy as np
from pyscf import scf, cc, fci, lib, london
from pyscf.cc import eom_gccsd, eom_uccsd
from pyscf.london import ccsd, eom_ccsd
from pyscf.london.test.test_ccsd import molecule, solve, spin_orbitals, general_ccsd, FIT, OH

LIH = "Li 0 0 0; H 0 2.8 1"
H2 = "H 0 0 0; H 0 .8 1.3"


def coupled_cluster(mf, frozen=None):
    # the references use the integrals of the SCF calculation
    mycc = ccsd.CCSD(mf, frozen, auxbasis="scf")
    mycc.conv_tol, mycc.conv_tol_normt = 1e-11, 1e-9
    mycc.kernel()
    assert mycc.converged
    return mycc


def excited(mycc, nroots, **kw):
    """Excitation energies, complex"""
    eom = mycc.EOMEE(nroots=nroots, **kw)
    eom.conv_tol, eom.conv_tol_residual = 1e-9, 1e-7
    eom.kernel()
    assert all(eom.converged)
    return eom


def dense(matvec, n):
    """All eigenvalues of a matrix given by its products with vectors"""
    a = np.array([matvec(x) for x in np.eye(n, dtype=np.complex128)]).T
    e = np.linalg.eigvals(a)
    return e[np.argsort(e.real)]


def residual(eris, t1, t2):
    d1 = eris.eocc[:, None] - eris.evir
    d2 = d1[:, None, :, None] + d1[:, None]
    new1, new2 = ccsd.update_amps(eris, t1, t2)
    return d1 * (new1 - t1), d2 * (new2 - t2)


class KnownValues(unittest.TestCase):
    def check(self, a, b, tol=1e-7):
        a, b = np.asarray(a), np.asarray(b)
        self.assertEqual(a.shape, b.shape)
        self.assertLess(abs(a - b).max(), tol, "%s %s" % (a, b))

    def test_matrix_is_derivative_of_ccsd_equations(self):
        """The EOM matrix is the Jacobian of the CCSD equations, a polynomial of
        degree 4 in the amplitudes: exact derivative from 5 points on a circle"""
        uhf = solve(london.UHF(molecule(OH, spin=1), (.1, -.05, .2)).density_fit(FIT))
        # with two-component orbitals the vector changes the spin in all ways
        for mf in (uhf, solve(uhf.to_ghf(), uhf.to_ghf().make_rdm1())):
            mycc = coupled_cluster(mf)
            eris, t1, t2 = mycc._eris, mycc.t1, mycc.t2
            eom = mycc.EOMEE()
            rng = np.random.RandomState(3)
            x = rng.rand(eom.vector_size()) + 1j * rng.rand(eom.vector_size())
            r1, r2 = eom.vector_to_amplitudes(x)
            self.check(eom.amplitudes_to_vector(r1, r2), x, 1e-14)
            d1 = d2 = 0
            for k in range(5):
                w = .1 * np.exp(2j * np.pi * k / 5)
                y1, y2 = residual(eris, t1 + w * r1, t2 + w * r2)
                d1, d2 = d1 + y1 / w / 5, d2 + y2 / w / 5
            y1, y2 = eom.vector_to_amplitudes(eom.matvec(x))
            self.check(y1, d1, 1e-9)
            self.check(y2, d2, 1e-9)

    def test_spin_blocks(self):
        """The matrix in spin blocks is the same as that in spin orbitals without
        separate spins, for all changes of the spin, and RHF and UHF references do
        not need arrays over all spin orbitals"""
        uhf = solve(london.UHF(molecule(OH, spin=1), (.1, -.05, .2)))
        rhf = solve(london.RHF(molecule(LIH), (.1, -.05, .2)))
        # no beta electrons
        quartet = solve(london.UHF(molecule("Li 0 0 0", "6-31g", 3), (0, .1, .3)))
        rng = np.random.RandomState(5)
        for mf in (uhf, rhf, quartet):
            mycc = coupled_cluster(mf)
            for ms in (0, -1, 1):
                mycc.EOMEE(delta_ms=ms).kernel()
            self.assertIsNone(mycc._full_eris)
            self.assertIsNone(mycc._full)

            other = ccsd.CCSD(london.GHF(mf.mol, mf.B))
            other._full = mycc.t1, mycc.t2
            other._full_eris = eris = copy.copy(mycc._eris)
            b = np.zeros((eris.nvir, eris.bvv[0].shape[1], eris.nvir), dtype=np.complex128)
            for sl, x in zip(eris.virtual, eris.bvv):
                b[sl, :, sl] = x
            eris.virtual, eris.bvv, eris.label = [slice(0, eris.nvir)], [b], 0 * eris.label
            ref = other.EOMEE()
            for ms in (0, -1, 1):
                eom = mycc.EOMEE(delta_ms=ms)
                n = eom.vector_size()
                if n == 0:
                    continue
                x = rng.rand(n) + 1j * rng.rand(n)
                r1, r2 = eom.vector_to_amplitudes(x)
                self.check(eom.amplitudes_to_vector(r1, r2), x, 1e-14)
                y1, y2 = eom.vector_to_amplitudes(eom.matvec(x))
                z1, z2 = ref.vector_to_amplitudes(ref.matvec(ref.amplitudes_to_vector(r1, r2)))
                if mf is rhf:  # its orbital energies do not contain the spin Zeeman energy
                    z1 = z1 - ms * np.linalg.norm(mf.B) * r1
                    z2 = z2 - ms * np.linalg.norm(mf.B) * r2
                self.check(y1, z1, 1e-11)
                self.check(y2, z2, 1e-11)
                # without stored integrals <ab||ef>
                y = eom.matvec(x)
                stored, mycc._ueris.vvvv = mycc._ueris.vvvv, {}
                self.assertEqual(set(stored), {"aa", "ab", "bb"} if mf is not quartet else {"aa", "ab"})
                self.check(eom.matvec(x), y, 1e-11)
                mycc._ueris.vvvv = stored

    def test_zero_field(self):
        """EOM-UCCSD of PySCF, without and with spin flip, all electrons and
        frozen core"""
        for atom, spin, frozen in ((OH, 1, 1), ("B 0 0 0", 1, None)):
            mol = molecule(atom, spin=spin)
            mf = solve(london.UHF(mol, (0, 0, 0)).density_fit(FIT))
            mf.with_df.get_naoaux()
            ref = scf.UHF(mol)
            ref._eri = lib.dot(mf.with_df._cderi.real.T, mf.with_df._cderi.real)
            solve(ref, mf.make_rdm1().real)
            self.assertAlmostEqual(ref.e_tot, mf.e_tot, 9)
            ref = cc.UCCSD(ref, frozen=frozen)
            ref.conv_tol, ref.conv_tol_normt = 1e-11, 1e-9
            ref.kernel()
            mycc = coupled_cluster(mf, frozen)
            keep = eom_uccsd.EOMEESpinKeep(ref)
            n = keep.vector_size()
            imds = keep.make_imds()
            e = dense(lambda x: keep.matvec(x.real, imds), n)
            self.check(excited(mycc, 4).e, e[:4].real)
            flip = eom_uccsd.EOMEESpinFlip(ref)
            e = dense(lambda x: flip.matvec(x.real, imds), flip.vector_size())
            # both directions of the spin flip in one matrix
            both = np.append(excited(mycc, 4, delta_ms=-1).e, excited(mycc, 4, delta_ms=1).e)
            self.check(np.sort(both)[:4], e[:4].real)

    def test_molecule_in_field(self):
        """All eigenvalues of EOM-GCCSD of PySCF with the complex integrals of
        this package"""
        mf = solve(london.UHF(molecule(LIH), (.02, .05, .1)).density_fit(FIT))
        ref, eris = general_ccsd(mf, True)
        ref = eom_gccsd.EOMEE(ref)
        imds = ref.make_imds(eris)
        e = dense(lambda x: ref.matvec(x, imds), ref.vector_size())
        mycc = coupled_cluster(mf)
        mine = np.hstack([excited(mycc, 4, delta_ms=s).e for s in (0, 1, -1)])
        self.check(np.sort(mine)[:6], e[:6].real, 1e-6)

    def test_full_ci(self):
        """Two electrons in a tilted field: exact excitation energies"""
        mf = solve(london.UHF(molecule(H2, "6-31g**"), (.1, .05, .2)))
        h, eri = spin_orbitals(mf)[2:]
        e = fci.fci_dhf_slow.kernel(h, eri, len(h), 2, nroots=9, verbose=0)[0]
        e = np.asarray(e) - e[0]
        mycc = coupled_cluster(mf)
        mine = np.hstack([excited(mycc, 4, delta_ms=s).e for s in (0, 1, -1)])
        self.check(np.sort(mine)[:6], e[1:7])
        # the same in one calculation with two-component orbitals
        ghf = solve(mf.to_ghf(), mf.to_ghf().make_rdm1())
        self.check(excited(coupled_cluster(ghf), 6).e, e[1:7])

    def test_double_excitations(self):
        """No state is skipped, not even one without single excitations"""
        mol = molecule("H 0 0 0; H .57 .94 2.27", "6-31g**")
        for cls in (london.RHF, london.GHF):
            mycc = coupled_cluster(solve(cls(mol, (.05, -.08, .12))))
            eom = mycc.EOMEE()
            e = dense(eom.matvec, eom.vector_size()).real
            for n in (3, 8, 12):
                x = excited(mycc, n)
                self.check(x.e, e[:n])
            self.assertLess(x.singles.min(), .05)

    def test_strong_field_below_reference(self):
        """The reference need not be the ground state: negative excitation energy"""
        mol = molecule("H 0 0 0; H 2 0 .5", "6-31g**")
        mf = solve(london.RHF(mol, (0, .1, .8)))
        uhf = solve(london.UHF(mol, (0, .1, .8)), np.array([mf.make_rdm1() / 2] * 2))
        self.assertAlmostEqual(uhf.e_tot, mf.e_tot, 9)
        h, eri = spin_orbitals(uhf)[2:]
        exact = fci.fci_dhf_slow.kernel(h, eri, len(h), 2, nroots=1, verbose=0)[0]
        for ref in (mf, uhf):
            eom = excited(coupled_cluster(ref), 1, delta_ms=1)
            self.assertLess(eom.e[0], -.1)
            self.assertAlmostEqual(eom.e_tot[0], exact + mf.energy_nuc(), 7)

    def test_zeeman_splitting(self):
        """Closed-shell reference: the three components of a triplet are
        separated by |B|; alpha spins point against the field. Quintet carbon: the
        next component of the quintet itself is a spin-flip state."""
        B = np.array([.03, .06, .08])
        mycc = coupled_cluster(solve(london.RHF(molecule(LIH), B)))
        up, zero, down = [excited(mycc, 1, delta_ms=s).e[0] for s in (1, 0, -1)]
        self.assertAlmostEqual(zero - up, np.linalg.norm(B), 7)
        self.assertAlmostEqual(down - zero, np.linalg.norm(B), 7)
        mycc = coupled_cluster(solve(london.UHF(molecule("C 0 0 0", "6-31g", 4), (0, 0, .3))))
        self.assertLess(abs(excited(mycc, 5, delta_ms=-1).e - .3).min(), 1e-7)

    def test_one_electron(self):
        """Hydrogen atom: differences of the eigenvalues of h"""
        mf = solve(london.UHF(molecule("H 0 0 0", "6-31g**", 1), (0, .1, .3)))
        h = spin_orbitals(mf)[2]
        e = np.linalg.eigvalsh(h)
        mycc = coupled_cluster(mf)
        mine = np.append(excited(mycc, 4).e, excited(mycc, 5, delta_ms=-1).e)
        self.assertEqual(excited(mycc, 1, delta_ms=1).e.size, 0)
        self.check(np.sort(mine), np.sort(e - mf.e_tot)[1:])

    def test_size_intensive(self):
        """A molecule far away does not change the excitation energies"""
        B = (.1, .05, .2)
        one = excited(coupled_cluster(solve(london.RHF(molecule(H2), B))), 2, delta_ms=1)
        mol = molecule(H2 + "; He 300 0 0")
        two = excited(coupled_cluster(solve(london.RHF(mol, B))), 2, delta_ms=1)
        self.check(one.e, two.e)

    def test_invariance(self):
        """Gauge origin; common rotation of molecule and field; GHF reference"""
        mol, B = molecule(OH, spin=1), np.array([.1, -.05, .2])
        mf = solve(london.UHF(mol, B))
        ref = [excited(coupled_cluster(mf), 3, delta_ms=s).e for s in (0, -1, 1)]
        moved = coupled_cluster(solve(london.UHF(mol, B, origin=(3., -2., 5.))))
        self.check([excited(moved, 3, delta_ms=s).e for s in (0, -1, 1)], ref)
        c, s = np.cos(.7), np.sin(.7)
        r = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).dot([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        turned = mol.set_geom_(mol.atom_coords().dot(r.T), unit="Bohr", inplace=False)
        turned = coupled_cluster(solve(london.UHF(turned, r.dot(B))))
        self.check(excited(turned, 3).e, ref[0])
        ghf = solve(mf.to_ghf(), mf.to_ghf().make_rdm1())
        self.check(excited(coupled_cluster(ghf), 4).e, np.sort(np.hstack(ref))[:4])

    def test_follow(self):
        """A state chosen by its main excitation instead of its energy"""
        mycc = coupled_cluster(solve(london.UHF(molecule("C 0 0 0", "6-31g", 4), (0, 0, .3))))
        low = excited(mycc, 5, delta_ms=-1)
        i, a = low.excitations(4)[0][:2]
        one = excited(mycc, 1, delta_ms=-1, follow=[(i, a)])
        self.assertEqual(one.excitations(0)[0][:2], (i, a))
        self.assertLess(abs(low.e - one.e[0])[4], 1e-7)
        self.assertGreater(one.e[0], low.e[0] + 1e-3)

    def test_restart(self):
        """A small subspace gives the same energies"""
        mycc = coupled_cluster(solve(london.RHF(molecule(LIH), (0, 0, .1))))
        ref = excited(mycc, 3)
        eom = mycc.EOMEE(nroots=3)
        eom.conv_tol, eom.conv_tol_residual, eom.max_space = 1e-9, 1e-7, 8
        eom.kernel()
        self.assertTrue(all(eom.converged))
        self.check(eom.e, ref.e)

    def test_interface(self):
        mol = molecule(LIH)
        mf = solve(london.UHF(mol, (0, 0, .1)))
        mycc = mf.CCSD()
        self.assertRaises(RuntimeError, mycc.EOMEE().kernel)
        mycc.kernel()
        eom = mycc.EOMEE(nroots=2).run()
        self.check(eom.e_tot, mycc.e_tot + eom.e, 1e-12)
        self.assertTrue(np.all((eom.singles > .5) & (eom.singles <= 1)))
        self.assertRaises(ValueError, mycc.EOMEE(delta_ms=2).kernel)
        self.assertRaises(ValueError, mycc.EOMEE(nroots=0).kernel)
        self.assertRaises(ValueError, mycc.EOMEE(follow=[(0, 99)]).kernel)
        # an excitation that changes the spin
        nalpha = mycc._eris.virtual[0].stop
        self.assertRaises(ValueError, mycc.EOMEE(follow=[(0, nalpha)]).kernel)
        eom = mycc.EOMEE()
        eom.max_cycle = 1
        eom.kernel()
        self.assertFalse(any(eom.converged))
        ghf = mf.to_ghf()
        ghf = solve(ghf, ghf.make_rdm1()).CCSD().run()
        self.assertRaises(ValueError, ghf.EOMEE(delta_ms=1).kernel)
        # another field: the amplitudes are out of date
        mf.B = (0, 0, .2)
        self.assertRaises(RuntimeError, mycc.EOMEE().kernel)


if __name__ == "__main__":
    print("Full Tests for EOM-CCSD with London orbitals")
    unittest.main()
