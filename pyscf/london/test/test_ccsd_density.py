import unittest
import numpy as np
from pyscf import scf, cc, lib, london
from pyscf.cc import gccsd_rdm, gccsd_lambda
from pyscf.london import ccsd, ccsd_density
from pyscf.london.test.test_density import FIT, molecule, solve, perturbed, perturbation, trace
from pyscf.london.test.test_ccsd import general_ccsd, spin_orbitals

OH = "O 0 0 0; H 1.1 .5 1.4"


def correlated(mf, frozen=None, auxbasis=None):
    mycc = ccsd.CCSD(mf, frozen, auxbasis)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-11, 1e-9
    mycc.kernel()
    assert mycc.converged
    return mycc


class KnownValues(unittest.TestCase):
    def check(self, a, b, tol=1e-7):
        self.assertLess(abs(np.asarray(a) - b).max(), tol)

    def derivative(self, mf, tol=5e-7, step=1e-3, **kw):
        """Relaxed density matrix against energies in a one-electron perturbation"""
        v = perturbation(mf)
        e = [correlated(perturbed(mf, v, s * step), **kw).e_tot for s in (2, 1, -1, -2)]
        num = (8 * (e[1] - e[2]) - (e[0] - e[3])) / (12 * step)
        mycc = correlated(mf, **kw)
        dm = mycc.make_rdm1()
        self.check(dm, dm.conj().swapaxes(-1, -2), 1e-10)
        s = mf.get_ovlp()
        self.assertAlmostEqual(trace(s if dm.ndim == 2 else np.array([s, s]), dm), mf.mol.nelectron, 8)
        self.assertAlmostEqual(trace(v, dm), num, delta=tol)

    def test_derivative_uhf(self):
        mf = solve(london.UHF(molecule("C 0 0 0; H 1.1 .5 1.8", spin=3), (.1, -.05, .2)))
        self.derivative(mf)

    def test_derivative_frozen(self):
        mf = solve(london.UHF(molecule(OH, spin=1), (.1, -.05, .2)))
        self.derivative(mf, frozen=1, auxbasis="cc-pvdz-ri")

    def test_derivative_ghf(self):
        mf = solve(london.UHF(molecule("He 0 0 0; H 1.1 .5 1.4", "6-31g**", 1), (.1, -.05, .2)))
        self.derivative(solve(mf.to_ghf(), mf.to_ghf().make_rdm1()))

    def test_derivative_complex(self):
        """Without symmetry: derivative of the real part of the energy"""
        mf = solve(london.RHF(molecule("O 0 0 0; H .3 1.8 .1; H 2.1 -.5 .4"), (.1, .17, .2)))
        self.derivative(mf, frozen=1)

    def test_lambda(self):
        """Lambda amplitudes and the unrelaxed density matrix of PySCF in a field"""
        mf = solve(london.UHF(molecule(OH, spin=1), (.1, -.05, .2)))
        ref, eris = general_ccsd(mf, True)
        ref.conv_tol_normt = 1e-8
        conv, l1, l2 = gccsd_lambda.kernel(ref, eris, tol=1e-9, max_cycle=100, verbose=0)
        self.assertTrue(conv)
        dm = gccsd_rdm.make_rdm1(ref, ref.t1, ref.t2, l1, l2)
        c = spin_orbitals(mf)[1]
        dm = c.dot(dm).dot(c.conj().T)
        mycc = correlated(mf, auxbasis="scf")
        two = mycc.make_rdm1(relaxed=False)
        self.assertAlmostEqual(np.linalg.norm(mycc.l1), np.linalg.norm(l1), 7)
        self.assertAlmostEqual(np.linalg.norm(mycc.l2), np.linalg.norm(l2), 7)
        n = mf.mol.nao
        self.check(dm[:n, :n] + dm[n:, n:], two[0] + two[1], 2e-7)

    def test_two_electrons(self):
        """CCSD is exact: the unrelaxed density matrix is that of full CI, and the
        response of the orbitals does not change it, if the integrals are those of the
        SCF calculation"""
        mf = solve(london.RHF(molecule("H 0 0 0; H 0 .8 1.3", "6-31g**"), (.1, .05, .2)))
        mycc = correlated(mf, auxbasis="scf")
        self.check(mycc.make_rdm1(), mycc.make_rdm1(relaxed=False), 1e-6)

    def test_magnetic_moment(self):
        """Derivative of the CCSD energy of an atom with respect to the field"""
        mol, d = molecule("C 0 0 0", "6-31g", 2), 2e-3
        mf = solve(london.UHF(mol, (0, 0, .3)))
        new = [solve(london.UHF(mol, (0, 0, .3 + s * d)), mf.make_rdm1()) for s in (2, 1, -1, -2)]
        e = [correlated(x).e_tot for x in new]
        v = (new[1].get_hcore() - new[2].get_hcore()) / (2 * d)
        self.assertAlmostEqual(trace(v, correlated(mf).make_rdm1()).real,
                               (8 * (e[1] - e[2]) - (e[0] - e[3])) / (12 * d), 6)

    def test_references(self):
        """RHF, UHF and GHF; gauge origin"""
        mol, B = molecule("Li 0 0 0; H 0 2.8 1"), (.02, .05, .1)
        mf = solve(london.RHF(mol, B))
        dm = correlated(mf).make_rdm1()
        uhf = solve(london.UHF(mol, B), np.array([mf.make_rdm1()] * 2) / 2)
        self.check(correlated(uhf).make_rdm1().sum(axis=0), dm, 1e-6)
        ghf = correlated(solve(uhf.to_ghf(), uhf.to_ghf().make_rdm1())).make_rdm1()
        n = mol.nao
        self.check(ghf[:n, :n] + ghf[n:, n:], dm, 1e-6)
        moved = solve(london.RHF(mol, B, origin=(3., -2., 5.)), mf.make_rdm1())
        self.check(correlated(moved).make_rdm1(), dm, 1e-5)

    def test_rounding_errors(self):
        """The orbitals of the amplitudes are used: those of a collinear GHF state get
        other phases if the Fock matrix is evaluated again with other rounding errors"""
        mol, B = molecule("Li 0 0 0; H 0 2.8 1"), (.02, .05, .1)
        mf = solve(london.UHF(mol, B))
        mf = solve(mf.to_ghf(), mf.to_ghf().make_rdm1())
        mycc = correlated(mf)
        dm = mycc.make_rdm1()
        with_df = mf._sync_df()
        get_jk = with_df.get_jk
        rng = np.random.default_rng(7)

        def noisy(*args, **kwargs):
            vj, vk = get_jk(*args, **kwargs)
            if vk is not None:
                x = rng.standard_normal(vk.shape) * 1e-14
                vk = vk + x + x.swapaxes(-1, -2)
            return vj, vk
        with_df.get_jk = noisy
        try:
            for _ in range(40):
                self.check(mycc.make_rdm1(relaxed=False), mycc.make_rdm1(relaxed=False), 1e-9)
            self.check(mycc.make_rdm1(), dm, 1e-7)
        finally:
            del with_df.get_jk

    def test_interface(self):
        mf = solve(london.RHF(molecule("Li 0 0 0; H 0 2.8 1"), (0, 0, .1)))
        mycc = mf.CCSD()
        self.assertRaises(RuntimeError, mycc.make_rdm1)
        mycc.kernel()
        mycc.make_rdm1()
        mf.B = (0, 0, .2)
        self.assertRaises(RuntimeError, mycc.make_rdm1)


if __name__ == "__main__":
    print("Full Tests for CCSD density matrices with London orbitals")
    unittest.main()
