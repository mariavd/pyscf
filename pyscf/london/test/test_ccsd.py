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
from pyscf import gto, scf, mp, cc, df, fci, lib, london
from pyscf.cc import gccsd, gccsd_t
from pyscf.scf.addons import smearing
from pyscf.london import mp2, ccsd

FIT = "def2-universal-jkfit"
REF2 = (-38.0406203721, -.056287727, -.0783885497, -.0012597739)
REF4 = (-38.0916386239, -.0210407995, -.0266939102, -.0001552141)
OH = "O 0 0 0; H 1.1 .5 1.4"


def molecule(atom, basis="6-31g", spin=0, **kw):
    return gto.M(atom=atom, unit="B", basis=basis, spin=spin, verbose=0, **kw)


def solve(mf, dm0=None):
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 200
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def correlate(mf, frozen=None, auxbasis=None):
    """MP2, CCSD and (T) correlation energies"""
    mycc = ccsd.CCSD(mf, frozen, auxbasis)
    mycc.conv_tol = 1e-10
    mycc.conv_tol_normt = 1e-8
    mycc.kernel()
    assert mycc.converged
    emp2 = mp2.MP2(mf, frozen, auxbasis).kernel()
    assert abs(emp2 - mycc.emp2) < 1e-10
    return np.array([emp2, mycc.e_corr, mycc.ccsd_t()])


def reference(mycc, eris=None):
    """The same energies with the programs of PySCF"""
    mycc.conv_tol = 1e-10
    mycc.conv_tol_normt = 1e-8
    mycc.max_cycle = 100
    mycc.kernel(eris=eris)
    assert mycc.converged
    et = mycc.ccsd_t() if eris is None else gccsd_t.kernel(mycc, eris, verbose=0)
    energies = np.array([mycc.emp2, mycc.e_corr, et])
    return energies.real


def spin_orbitals(mf):
    """All orbitals as two-component functions, occupied ones first; the matrix
    h + B.s and (pq|rs) in these orbitals, from the integrals of mf"""
    g = mf if isinstance(mf, scf.ghf.GHF) else mf.to_ghf()
    c = g.mo_coeff[:, np.argsort(-g.mo_occ, kind="stable")]
    nao = mf.mol.nao
    bmo = np.concatenate([np.einsum("ip,Pij,jq->Ppq", c[:nao].conj(), b, c[:nao], optimize=True) +
                          np.einsum("ip,Pij,jq->Ppq", c[nao:].conj(), b, c[nao:], optimize=True)
                          for b in g.with_df.loop()])
    return g, c, c.conj().T.dot(g.get_hcore()).dot(c), np.einsum("Ppq,Prs->pqrs", bmo, bmo, optimize=True)


def general_eris(mf):
    """GCCSD object of PySCF and the four-index integrals of a calculation with
    London orbitals"""
    g, c, h, eri = spin_orbitals(mf)
    o = mf.mol.nelectron
    eri = eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)
    eris = gccsd._PhysicistsERIs(mf.mol)
    eris.mo_coeff, eris.nocc = c, o
    eris.fock = h + np.einsum("piqi->pq", eri[:, :o, :, :o])
    eris.mo_energy = eris.fock.diagonal().real
    for name in ("oooo", "ooov", "oovv", "ovov", "ovvo", "ovvv", "vvvv"):
        sl = tuple(slice(0, o) if x == "o" else slice(o, None) for x in name)
        setattr(eris, name, eri[sl].copy())
    ref = scf.GHF(mf.mol)
    ref.converged, ref.e_tot = True, mf.e_tot
    return cc.GCCSD(ref, mo_coeff=c, mo_occ=(np.arange(c.shape[1]) < o) * 1.), eris


def general_ccsd(mf, amplitudes=False):
    """GCCSD and (T) of PySCF. Only the coupled-cluster programs are independent."""
    ref, eris = general_eris(mf)
    energies = reference(ref, eris)
    return (ref, eris) if amplitudes else energies


def full_ci(mf):
    """Lowest eigenvalue for any spin direction, correlation energy"""
    h, eri = spin_orbitals(mf)[2:]
    n = mf.mol.nelectron
    e = fci.fci_dhf_slow.kernel(h, eri, len(h), n, nroots=1, verbose=0)[0]
    return e + mf.energy_nuc() - mf.e_tot


class KnownValues(unittest.TestCase):
    def check(self, a, b, tol=5e-8):
        self.assertLess(abs(np.asarray(a) - b).max(), tol, "%s %s" % (a, b))

    def test_zero_field(self):
        """UCCSD(T) of PySCF with the same density-fitted integrals"""
        for atom, spin in (("Li 0 0 0; H 0 .3 3", 0), (OH, 1), ("N 0 0 0; H 1.1 .5 1.4", 2)):
            mol = molecule(atom, spin=spin)
            mf = solve(london.UHF(mol, (0, 0, 0)).density_fit(FIT))
            mf.with_df.get_naoaux()
            ref = scf.UHF(mol)
            ref._eri = lib.dot(mf.with_df._cderi.real.T, mf.with_df._cderi.real)
            solve(ref, mf.make_rdm1().real)
            self.assertAlmostEqual(ref.e_tot, mf.e_tot, 9)
            e = correlate(mf, auxbasis="scf")
            self.check(e, reference(cc.UCCSD(ref)))
            self.assertAlmostEqual(e[0], mp.UMP2(ref).kernel()[0], 8)
            self.check(correlate(mf, 1, "scf"), reference(cc.UCCSD(ref, frozen=1)))

    def test_fitting_error(self):
        """Exact four-index integrals, without a field: 0.1 mEh with the auxiliary
        basis of the SCF calculation, less with sets for correlation energies"""
        mol = molecule("O 0 0 0; H 0 1.4 1.1; H 0 -1.4 1.1", "cc-pvdz")
        ref = reference(cc.CCSD(solve(scf.RHF(mol))))
        mf = solve(london.RHF(mol, (0, 0, 0)))
        self.check(correlate(mf, auxbasis="scf"), ref, 1e-4)
        self.check(correlate(mf), ref, 3e-5)
        self.check(correlate(mf, auxbasis="cc-pvqz-ri"), ref, 3e-5)

    def test_default_auxbasis(self):
        """The large auxiliary basis, unless that of the SCF calculation is asked for. Its
        integrals are those of the SCF calculation, if that uses the same functions."""
        for atom in ("O 0 0 0; H 1.1 .5 1.4", "O 0 0 0; H 1.1 .5 1.4; ghost-H 0 -2 0"):
            mol = molecule(atom, spin=1)
            large = mp2.large_auxbasis(mol)
            mf = solve(london.UHF(mol, (.1, -.05, .2)))
            for aux in (None, "large", "scf", large):
                self.assertIs(mp2.fitting(mf, aux), mf.with_df)
            self.assertIsNot(mp2.fitting(mf, "small"), mf.with_df)
            mf = solve(london.UHF(mol, (.1, -.05, .2)).density_fit("small"))
            for aux in ("small", "scf", df.make_auxbasis(mol)):
                self.assertIs(mp2.fitting(mf, aux), mf.with_df)
            new, old = correlate(mf), correlate(mf, auxbasis="scf")
            self.check(new, correlate(mf, auxbasis=large), 1e-10)
            self.assertGreater(abs(new - old).max(), 1e-6)

    def test_core_correlation(self):
        """Tight s functions and g functions, all electrons correlated: exact
        four-index integrals, without a field"""
        bas = gto.uncontract(gto.basis.load("cc-pvdz", "C")) + [[3, [.8, 1.]], [4, [.6, 1.]]]
        mol = molecule("C 0 0 0", bas, 4)
        uhf = solve(scf.UHF(mol))
        ref = reference(cc.UCCSD(uhf))[:2]
        aux = mp2.large_auxbasis(mol)
        mf = solve(london.UHF(mol, (0, 0, 0)).density_fit(aux), uhf.make_rdm1())

        def energies(auxbasis):
            mycc = ccsd.CCSD(mf, auxbasis=auxbasis)
            mycc.kernel()
            return np.array((mycc.emp2, mycc.e_corr))
        self.check(energies(aux), ref, 5e-6)
        # the sets that should not be used here
        self.assertGreater(abs(energies("aug-cc-pv5z-ri") - ref).max(), 2e-5)
        self.assertGreater(abs(energies(df.make_auxbasis(mol)) - ref).max(), 1e-4)

    def test_atom_in_field(self):
        """Atom at the gauge origin: no London phases, GCCSD(T) of PySCF with
        its own transformation of real integrals"""
        mol = molecule("C 0 0 0", spin=2)
        mf = solve(london.UHF(mol, (0, 0, .3)).density_fit(FIT))
        g = mf.to_ghf()
        ref = scf.GHF(mol)
        mf.with_df.get_naoaux()
        self.assertLess(abs(mf.with_df._cderi.imag).max(), 1e-12)
        ref._eri = lib.dot(mf.with_df._cderi.real.T, mf.with_df._cderi.real)
        ref.get_hcore = lambda *args: g.get_hcore()
        idx = np.argsort(-g.mo_occ, kind="stable")
        ref.mo_coeff, ref.mo_occ, ref.mo_energy = g.mo_coeff[:, idx], g.mo_occ[idx], g.mo_energy[idx]
        ref.converged = True
        ref.e_tot = ref.energy_tot(ref.make_rdm1())
        self.assertAlmostEqual(ref.e_tot, mf.e_tot, 9)
        self.check(correlate(mf, auxbasis="scf"), reference(cc.GCCSD(ref)))

    def test_stored(self):
        """Carbon at 0.3 au, two and four unpaired electrons"""
        for spin, ref in ((2, REF2), (4, REF4)):
            mf = solve(london.UHF(molecule("C 0 0 0", "aug-cc-pvdz", spin), (0, 0, .3)).density_fit(FIT))
            self.check(np.append(mf.e_tot, correlate(mf, auxbasis="scf")), ref, 1e-7)

    def test_molecule_in_field(self):
        """GCCSD(T) of PySCF with the complex integrals of this package"""
        for atom, spin, B in (("Li 0 0 0; H 0 2.8 1", 0, (.02, .05, .1)), (OH, 1, (.1, -.05, .2)),
                              ("C 0 0 0; H 2.3 0 .4", 5, (0, 0, .5))):
            mol = molecule(atom, spin=spin)
            mf = solve(london.UHF(mol, B).density_fit(FIT))
            e = correlate(mf, auxbasis="scf")
            self.assertLess(e[2], -1e-6)
            self.check(e, general_ccsd(mf))

    def test_complex_energy(self):
        """A molecule without symmetry: the energy has an imaginary part"""
        mf = solve(london.UHF(molecule("O 0 0 0; H .3 1.8 .1; H 2.1 -.5 .4"), (.1, .17, .2)))
        mycc = mf.CCSD(auxbasis="scf")
        mycc.conv_tol, mycc.conv_tol_normt = 1e-10, 1e-8
        mycc.kernel()
        et = mycc.ccsd_t()
        ref, eris = general_ccsd(mf, True)
        e = .25 * np.einsum("ijab,ijab", eris.oovv, ref.t2) + .5 * np.einsum("ijab,ia,jb", eris.oovv, ref.t1, ref.t1)
        self.assertGreater(abs(e.imag), 1e-7)
        self.check([mycc.e_corr + 1j * mycc.e_corr_imag, et + 1j * mycc.e_t_imag],
                   [e, gccsd_t.kernel(ref, eris, verbose=0)], 1e-9)
        self.assertGreater(abs(mycc.e_t_imag), 1e-7)
        # the same with the spin-orbital equations
        self.assertLess(abs(ccsd.triples_energy(mycc._eris, mycc.t1, mycc.t2) - et - 1j * mycc.e_t_imag), 1e-12)

    def test_tilted_water(self):
        """Water in a tilted field, as in Mol. Phys. 119, e1968056 (2021), Fig. 8, in a
        small basis: the energy is real if a component of the field vanishes"""
        h = np.radians(102.21 / 2)
        y, z = .9644 * np.sin(h), -.9644 * np.cos(h)
        mol = gto.M(atom=[("O", (0, 0, 0)), ("H", (0, y, z)), ("H", (0, -y, z))], basis="6-31g", verbose=0)

        def energy(alpha, beta):
            a, b = np.radians((alpha, beta))
            field = .5 * np.array((np.sin(b), -np.sin(a) * np.cos(b), np.cos(a) * np.cos(b)))
            mf = solve(london.RHF(mol, field).density_fit("small"))
            mycc = mf.CCSD(auxbasis="scf")
            mycc.conv_tol, mycc.conv_tol_normt = 1e-10, 1e-8
            mycc.kernel()
            self.assertTrue(mycc.converged)
            return mf, mycc

        for angles in ((33, 0), (0, 30), (90, 30)):
            self.assertLess(abs(energy(*angles)[1].e_corr_imag), 1e-10)
        mf, mycc = energy(33, 30)
        # the same with PySCF GCCSD and the same integrals
        self.check([mf.e_tot, mycc.e_corr], [-75.665376900, -.138010682])
        self.check(mycc.e_corr_imag, 4.1120e-6, 2e-9)

    def test_full_ci(self):
        """Two electrons in a field: CCSD is exact. Size consistency."""
        B = (.1, .05, .2)
        h2 = "H 0 0 0; H 0 .8 1.3"
        mf = solve(london.UHF(molecule(h2, "6-31g**"), B))
        e1 = correlate(mf, auxbasis="scf")
        # the open-shell states are higher in this field
        self.assertAlmostEqual(e1[1], full_ci(mf), 8)
        self.assertAlmostEqual(e1[2], 0, 12)
        pair = solve(london.RHF(molecule(h2 + "; H 300 0 0; H 300 .8 1.3", "6-31g**"), B))
        self.assertAlmostEqual(pair.e_tot, 2 * mf.e_tot, 7)
        self.check(correlate(pair, auxbasis="scf"), 2 * e1, 1e-7)
        # triplet, lower than the singlet in a strong field
        mf = solve(london.UHF(molecule("H 0 0 0; H 2 0 .5", "6-31g**", 2), (0, .1, .8)))
        self.assertAlmostEqual(correlate(mf, auxbasis="scf")[1], full_ci(mf), 8)

    def test_triples(self):
        """Three electrons: (T) brings the energy closer to full CI"""
        mf = solve(london.UHF(molecule("H 0 0 0; H 2.2 0 0; H .8 1.9 .3", "6-31g", 3), (0, 0, 1.)))
        e, exact = correlate(mf, auxbasis="scf"), full_ci(mf)
        self.assertLess(abs(e[1] + e[2] - exact), .3 * abs(e[1] - exact))

    def test_invariance(self):
        """Gauge origin; common rotation of the molecule and the field"""
        mol = molecule(OH, spin=1)
        B = np.array([.1, -.05, .2])
        mf = solve(london.UHF(mol, B))
        e = correlate(mf)
        moved = solve(london.UHF(mol, B, origin=(3., -2., 5.)))
        self.assertAlmostEqual(moved.e_tot, mf.e_tot, 8)
        self.check(correlate(moved), e)
        r = lib.einsum("ij,jk->ik", *[np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0],
                                                [0, 0, 1]])[np.ix_(p, p)]
                                      for t, p in ((.7, (0, 1, 2)), (1.1, (1, 2, 0)))])
        turned = mol.set_geom_(mol.atom_coords().dot(r.T), unit="Bohr", inplace=False)
        turned = solve(london.UHF(turned, r.dot(B)))
        self.assertAlmostEqual(turned.e_tot, mf.e_tot, 8)
        self.check(correlate(turned), e)

    def test_references(self):
        """RHF, UHF and GHF"""
        B = (.03, .06, .08)
        mol = molecule("Li 0 0 0; H 0 2.8 1")
        mf = solve(london.RHF(mol, B))
        e = correlate(mf)
        uhf = solve(london.UHF(mol, B), np.array([mf.make_rdm1() / 2] * 2))
        self.check(correlate(uhf), e)
        self.check(correlate(solve(uhf.to_ghf(), uhf.to_ghf().make_rdm1())), e)
        self.check(correlate(uhf, (1, 1)), correlate(mf, 1))
        self.check(correlate(uhf.to_ghf(), 2), correlate(mf, 1))
        # open shell, spin axis not along z
        uhf = solve(london.UHF(molecule(OH, spin=1), (.1, -.05, .2)))
        ghf = solve(uhf.to_ghf(), uhf.to_ghf().make_rdm1())
        self.assertAlmostEqual(ghf.e_tot, uhf.e_tot, 8)
        self.check(correlate(ghf), correlate(uhf))

    def test_collinear(self):
        """Closed-shell water as a GHF state. A triplet state is 0.3 hartree lower, and
        amplitudes that change the spin would grow from numerical noise"""
        mol = molecule("O 0 0 0; H .3 1.8 .1; H 2.1 -.5 .4")
        mf = solve(london.RHF(mol, (.13, -.21, .32)))
        uhf = solve(london.UHF(mol, mf.B), np.array([mf.make_rdm1() / 2] * 2))
        self.assertAlmostEqual(uhf.e_tot, mf.e_tot, 9)
        g = uhf.to_ghf()
        for x in (mf, g):
            x.cc = x.CCSD()
            x.cc.conv_tol, x.cc.conv_tol_normt = 1e-11, 1e-9
            x.cc.kernel()
            self.assertTrue(x.cc.converged)
        self.check(g.cc.e_corr, mf.cc.e_corr, 1e-9)
        self.check(g.cc.ccsd_t(), mf.cc.ccsd_t(), 1e-9)
        eris, t1, t2 = g.cc._eris, g.cc.t1, g.cc.t2
        for cycle in range(40):  # without DIIS, as in the solver
            t1, t2 = eris.conserve_spin(*ccsd.update_amps(eris, t1, t2))
        self.assertLess(max(abs(t1 - g.cc.t1).max(), abs(t2 - g.cc.t2).max()), 1e-7)
        n = mol.nao
        dm = g.cc.make_rdm1()
        self.check(dm[:n, :n] + dm[n:, n:], mf.cc.make_rdm1(), 1e-7)

    def test_spin_axis(self):
        """Spins of the orbitals: along the field or, without a field, any direction, also
        for orbitals of the same energy that are mixtures of both spins"""
        rng = np.random.default_rng(1)
        u = np.linalg.qr(rng.random((2, 2)) + 1j * rng.random((2, 2)))[0]
        for atom, spin, B in ((OH, 1, (.1, -.05, .2)), (OH, 1, (0, 0, 0)), ("Li 0 0 0; H 0 2.8 1", 0, (0, 0, 0))):
            mol = molecule(atom, spin=spin)
            mf = solve(london.UHF(mol, B))
            g = mf.to_ghf()
            if not np.any(B):
                g.mo_coeff = np.kron(u, np.eye(mol.nao)).dot(g.mo_coeff)
                e = g.mo_energy
                for idx in (np.where(abs(e - x) < 1e-7)[0] for x in e):
                    if len(idx) == 2 and len(set(g.mo_occ[idx])) == 1:
                        g.mo_coeff[:, idx] = g.mo_coeff[:, idx].dot(u)
                g = solve(mf.to_ghf(), g.make_rdm1())
            s, = mp2.reference_spaces(g)
            self.assertEqual(sorted([sum(s.spin[:s.nocc] == x) for x in (1, -1)]),
                             sorted(mf.nelec))
            self.assertEqual(s.spin.sum(), 0)
            self.check(correlate(g, 2), correlate(mf, 1))

    def test_noncollinear(self):
        """The spins point to the corners of a triangle: all amplitudes are needed. They turn
        freely about the field, therefore CCSD converges slowly, also in PySCF, and the
        energies of the first iterations are compared"""
        mol = molecule("H 0 0 0; H 0 2 .4; H 1.74 1 .1", spin=1)
        n = mol.nao
        dm0 = np.zeros((2*n, 2*n), dtype=complex)
        for i, phi in enumerate((0, 2*np.pi/3, 4*np.pi/3)):
            dm0 += np.kron([[1, np.exp(-1j*phi)], [np.exp(1j*phi), 1]], np.diag((np.arange(n) // 2 == i) / 4.))
        mf = solve(london.GHF(mol, (0, 0, .1)), dm0)
        self.assertIsNone(mp2.reference_spaces(mf)[0].spin)
        eris = ccsd._ERIs(mf, auxbasis="scf")
        amps = ccsd._SpinOrbitals.initial_amps(eris)
        ref, eris0 = general_eris(mf)
        amps0 = ref.init_amps(eris0)[1:]
        for cycle in range(8):
            self.assertAlmostEqual(ccsd.energy(eris, *amps).real, ref.energy(*amps0, eris0), 7)
            amps, amps0 = ccsd.update_amps(eris, *amps), ref.update_amps(*amps0, eris0)
        self.assertGreater(np.linalg.norm(amps[0]), .05)

    def test_auxbasis_atoms(self):
        """Labels of atoms, ghost atoms, a basis set for every atom, heavy elements"""
        h = [[0, (1.2, 1.)], [1, (.7, 1.)]]
        plain = molecule("O 0 0 0; H 1.1 .5 1.4; H -1 1 1", {"O": "6-31g", "H": "sto-3g"})
        cases = [(molecule("O1 0 0 0; H1 1.1 .5 1.4; H2 -1 1 1", {"O": "6-31g", "H": "sto-3g"}),
                  {"O1": "O", "H1": "H", "H2": "H"}),
                 (molecule("O1 0 0 0; ghost-H1 1.1 .5 1.4; H -1 1 1", {"O": "6-31g", "H": "sto-3g", "ghost-H1": "sto-3g"}, 1),
                  {"O1": "O", "GHOST-H1": "H", "H": "H"}),
                 (molecule("O 0 0 0; ghost-H 1.1 .5 1.4; H -1 1 1", {"O": "6-31g", "H": "sto-3g", "ghost-H": "sto-3g"}, 1),
                  {"O": "O", "GHOST-H": "H", "H": "H"}),
                 (molecule("O 0 0 0; X-H 1.1 .5 1.4; H -1 1 1", {"O": "6-31g", "H": "sto-3g", "X-H": "sto-3g"}, 1),
                  {"O": "O", "X-H": "H", "H": "H"})]
        ref = mp2.large_auxbasis(plain)
        naux = df.make_auxmol(plain, ref).nao
        for mol, names in cases:
            aux = mp2.large_auxbasis(mol)
            self.assertEqual({k.upper(): v for k, v in aux.items()}, {k: ref[v] for k, v in names.items()})
            self.assertEqual(df.make_auxmol(mol, aux).nao, naux)
        mol = molecule("H1 0 0 0; H2 0 0 1.4; H 0 3 0; H 0 3 1.4", {"H1": h, "H": "sto-3g"})
        aux = mp2.large_auxbasis(mol)
        self.assertEqual([max(b[0] for b in aux[x]) for x in ("H1", "H2", "H")], [2, 2, 2])
        self.assertEqual(aux["H2"], aux["H"])
        mf = solve(london.RHF(mol, (.02, .05, .1)))
        self.assertLess(mf.MP2(auxbasis=aux).kernel(), -1e-3)
        for atom, basis in (("I 0 0 0; H 0 0 3", {"I": "sto-3g", "H": "sto-3g"}),
                            ("I 0 0 0; H 0 0 3", {"I": "3-21g", "H": "sto-3g"})):
            mol = molecule(atom, basis)
            aux = mp2.large_auxbasis(mol)
            self.assertEqual(max(b[0] for b in aux["I"]), 4)
            self.assertGreater(df.make_auxmol(mol, aux).nao, 100)

    def test_one_electron(self):
        """No correlation energy for one electron and for distant parallel spins"""
        for atom, spin in (("H 0 0 0", 1), ("H 0 0 0; H 300 0 0", 2)):
            mf = solve(london.UHF(molecule(atom, "6-31g**", spin), (0, .1, .3)))
            self.check(correlate(mf), 0, 1e-9)

    def test_level_shift(self):
        """The orbital energies are those of the Fock matrix"""
        mol = molecule("Li 0 0 0; H 0 2.8 1")
        mf = solve(london.RHF(mol, (0, 0, .1)))
        e = correlate(mf)
        mf = london.RHF(mol, (0, 0, .1))
        mf.level_shift, mf.conv_check = .5, False
        self.check(correlate(solve(mf)), e, 1e-7)

    def test_interface(self):
        mol = molecule("Li 0 0 0; H 0 2.8 1")
        mf = solve(london.UHF(mol, (0, 0, .1)))
        pt = mf.MP2().run()
        self.assertAlmostEqual(pt.e_corr_ss + pt.e_corr_os, pt.e_corr, 12)
        self.assertAlmostEqual(pt.e_tot, mf.e_tot + pt.e_corr, 12)
        mycc = mf.CCSD()
        mycc.max_cycle = 2
        mycc.kernel()
        self.assertFalse(mycc.converged)
        self.assertRaises(RuntimeError, mycc.ccsd_t)
        mycc.max_cycle = 80
        mycc.kernel()
        mycc.ccsd_t()
        for frozen in (-1, 3, (1, 1, 1), 1.5):
            self.assertRaises(ValueError, mf.MP2(frozen=frozen).kernel)
        # another field without a new SCF calculation, then with one
        mf.B = (0, 0, .2)
        self.assertRaises(RuntimeError, mycc.ccsd_t)
        self.assertRaises(RuntimeError, mf.MP2().kernel)
        solve(mf)
        self.assertRaises(RuntimeError, mycc.ccsd_t)
        self.assertRaises(RuntimeError, london.UHF(mol, (0, 0, .1)).CCSD().kernel)
        self.assertRaises(NotImplementedError, london.UKS(mol, (0, 0, .1), "pbe").CCSD)
        self.assertRaises(TypeError, mp2.MP2, scf.RHF(mol))
        hot = smearing(london.RHF(mol, (0, 0, .1)), sigma=.2, method="fermi")
        hot.kernel()
        self.assertRaises((NotImplementedError, RuntimeError), mp2.MP2(hot).kernel)


if __name__ == "__main__":
    print("Full Tests for MP2 and CCSD(T) with London orbitals")
    unittest.main()
