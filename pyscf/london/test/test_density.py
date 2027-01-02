import unittest
import numpy as np
from pyscf import gto, scf, mp, lib, london
from pyscf.london import mp2, density, current

FIT = "def2-universal-jkfit"


def molecule(atom, basis="6-31g", spin=0):
    return gto.M(atom=atom, unit="B", basis=basis, spin=spin, verbose=0)


def solve(mf, dm0=None):
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 2e-8
    mf.max_cycle = 200
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def perturbed(mf, v, scale):
    """The same SCF calculation with scale * v added to hcore"""
    new = mf.copy()
    h = mf.get_hcore() + scale * v
    new.get_hcore = lambda *args: h
    return solve(new, mf.make_rdm1())


def perturbation(mf):
    """A Hermitian one-electron operator without symmetry"""
    nao = mf.mol.nao
    rng = np.random.default_rng(1)
    v = rng.random((nao, nao)) - .5 + 1j * (rng.random((nao, nao)) - .5)
    v = v + v.conj().T
    if isinstance(mf, scf.uhf.UHF):
        return np.array([v, .3 * v.conj()])
    if isinstance(mf, scf.ghf.GHF):
        return np.block([[v, .5 * v.T.dot(v)], [.5 * v.T.dot(v).conj().T, .3 * v.conj()]])
    return v


def trace(v, dm):
    return np.sum(np.asarray(v) * np.swapaxes(dm, -1, -2))


class KnownValues(unittest.TestCase):
    def check(self, a, b, tol=1e-7):
        self.assertLess(abs(np.asarray(a) - b).max(), tol)

    def derivative(self, mf, tol=2e-7, step=1e-3, **kw):
        """Relaxed density matrix against energies in a one-electron perturbation"""
        v = perturbation(mf)
        e = []
        for s in (2, 1, -1, -2):
            new = perturbed(mf, v, s * step)
            pt = mp2.MP2(new, **kw)
            pt.kernel()
            e.append(pt.e_tot)
        num = (8 * (e[1] - e[2]) - (e[0] - e[3])) / (12 * step)
        pt = mp2.MP2(mf, **kw)
        dm = pt.make_rdm1()
        self.check(dm, dm.conj().swapaxes(-1, -2), 1e-10)
        s = mf.get_ovlp()
        n = trace(s if dm.ndim == 2 else np.array([s, s]), dm)
        self.assertAlmostEqual(n, mf.mol.nelectron, 8)
        self.assertAlmostEqual(trace(v, dm), num, delta=tol)
        # the response of the orbitals is needed
        self.assertGreater(abs(trace(v, pt.make_rdm1(relaxed=False)) - num), 100 * tol)

    def test_derivative_rhf(self):
        mol = molecule("Li 0 0 0; H 0 2.8 1")
        self.derivative(solve(london.RHF(mol, (.1, -.05, .2))), tol=1e-6)

    def test_derivative_uhf(self):
        mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
        self.derivative(solve(london.UHF(mol, (.1, -.05, .2))))

    def test_derivative_frozen(self):
        mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
        self.derivative(solve(london.UHF(mol, (.1, -.05, .2))), frozen=1, auxbasis="cc-pvdz-ri")

    def test_derivative_ghf(self):
        mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
        mf = solve(london.UHF(mol, (.02, .05, .1)))
        self.derivative(solve(mf.to_ghf(), mf.to_ghf().make_rdm1()))

    def test_zero_field(self):
        """Unrelaxed density matrix of PySCF with the same integrals"""
        for frozen in (None, 1):
            mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
            mf = solve(london.UHF(mol, (0, 0, 0)).density_fit(FIT))
            mf.with_df.get_naoaux()
            ref = scf.UHF(mol)
            ref._eri = lib.dot(mf.with_df._cderi.real.T, mf.with_df._cderi.real)
            solve(ref, mf.make_rdm1().real)
            pt = mp.UMP2(ref, frozen=frozen).run()
            self.check(mp2.MP2(mf, frozen, "scf").make_rdm1(relaxed=False), pt.make_rdm1(ao_repr=True), 1e-6)

    def test_magnetic_moment(self):
        """Derivative of the MP2 energy of an atom with respect to the field"""
        mol = molecule("C 0 0 0", "6-31g**", 2)

        def run(b, dm0=None):
            return solve(london.UHF(mol, (0, 0, b)), dm0)
        mf = run(.3)
        dm0, d = mf.make_rdm1(), 2e-3
        new = [run(.3 + s * d, dm0) for s in (2, 1, -1, -2)]
        e = [x.MP2().run().e_tot for x in new]
        # the basis functions of an atom at the gauge origin do not depend on the field
        v = (new[1].get_hcore() - new[2].get_hcore()) / (2 * d)
        self.assertAlmostEqual(trace(v, mf.MP2().make_rdm1()).real,
                               (8 * (e[1] - e[2]) - (e[0] - e[3])) / (12 * d), 6)

    def test_gauge_origin(self):
        """The matrix in London orbitals does not change with the gauge origin"""
        mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
        mf = solve(london.UHF(mol, (.1, -.05, .2)))
        moved = solve(london.UHF(mol, (.1, -.05, .2), origin=(3., -2., 5.)), mf.make_rdm1())
        self.check(moved.MP2().make_rdm1(), mf.MP2().make_rdm1(), 1e-5)

    def test_references(self):
        """RHF, UHF and GHF"""
        mol = molecule("Li 0 0 0; H 0 2.8 1")
        mf = solve(london.RHF(mol, (.02, .05, .1)))
        dm = mf.MP2().make_rdm1()
        uhf = solve(london.UHF(mol, (.02, .05, .1)), np.array([mf.make_rdm1()] * 2) / 2)
        self.check(uhf.MP2().make_rdm1().sum(axis=0), dm, 1e-6)
        ghf = solve(uhf.to_ghf(), uhf.to_ghf().make_rdm1()).MP2().make_rdm1()
        n = mol.nao
        self.check(ghf[:n, :n] + ghf[n:, n:], dm, 1e-6)
        self.check(mf.MP2(frozen=1).make_rdm1(), uhf.MP2(frozen=1).make_rdm1().sum(axis=0), 1e-6)

    def test_current(self):
        """Natural orbitals; the current density does not depend on the gauge origin"""
        mol = molecule("O 0 0 0; H 1.1 .5 1.4", spin=1)
        B, x = np.array([.1, -.05, .2]), np.random.default_rng(3).normal(size=(50, 3))
        out = []
        for origin in ((0, 0, 0), (3., -2., 5.)):
            mf = solve(london.UHF(mol, B, origin=origin))
            dm = mf.MP2().make_rdm1()
            out.append(np.vstack([current.eval_rho_j(mol, dm, x, B, origin)[1],
                                  current.eval_spin_j(mol, dm, x, B, origin)[1]]))
            occ, c = density.natural_orbitals(mf, dm)
            self.assertAlmostEqual(occ.sum(), 9, 8)
            self.assertLess(occ[0], 1.01)
            two = np.dot(c * occ, c.conj().T)
            self.check(current.eval_rho_j(mol, two, x, B, origin)[1], out[-1][:3], 1e-9)
            self.check(current.eval_spin_j(mol, two, x, B, origin)[1], out[-1][3:], 1e-9)
        self.check(out[0], out[1], 1e-6)
        self.assertGreater(abs(out[0]).max(), .01)


if __name__ == "__main__":
    print("Full Tests for density matrices with London orbitals")
    unittest.main()
