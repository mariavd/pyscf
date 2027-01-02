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

"""
Analytic nuclear gradients of Hartree-Fock in a finite magnetic field::

    mf = london.UHF(mol, (0, 0, .1)).run(conv_tol_grad=1e-6)
    g = mf.nuc_grad_method().kernel()             # (natm,3)

They are the exact derivatives of the density-fitted energy, including the
response of the auxiliary basis. The functional derivatives with respect to
the orbitals vanish in a converged calculation, whatever state it has found.

The position of an atom enters a London orbital through its center and its phase,

    dw/dR = -[grad chi + i/2 ((r - R) x B) chi + i/2 (R x B) chi] exp(-i A.r)

The last term multiplies the orbital with a number. That is a change of phase
of a basis function, which leaves the energy unchanged when the coefficients
follow. It is left out in all integrals, so derivatives of single integrals
differ from numerical ones, and only their sum with the energy-weighted density
matrix has a meaning.
"""

import numpy as np
import scipy.sparse
from pyscf import gto, lib
from pyscf.grad import rhf as rhf_grad
from pyscf.lib import logger
from pyscf.scf import hf, uhf, ghf
from pyscf.dft import KohnShamDFT
from pyscf.london import int1e, int3c
from pyscf.london.scf import _LondonSCF


class _Monomials:
    """
    The space of x^i y^j z^k exp(-a r^2), coordinates relative to the atom,
    which contains the AOs of mol and two derivatives of them.

    mol : uncontracted Cartesian molecule with these functions as its AOs
    chi : the AOs, sparse (n,nao)
    d   : gradient, 3 sparse matrices (n,n)
    r   : multiplication with r - R, 3 sparse matrices (n,n)

    d and r lose the terms of too high degree. They are correct for chi and, a
    second time, for the result.
    """
    def __init__(self, mol):
        lrange = {}
        for ib in range(mol.nbas):
            ia, l = mol.bas_atom(ib), mol.bas_angular(ib)
            for e in mol.bas_exp(ib):
                lo, hi = lrange.get((ia, e), (l, l))
                lrange[ia, e] = min(lo, l), max(hi, l)
        env = list(mol._env)
        c_ptr = []
        for l in range(mol._bas[:, gto.ANG_OF].max() + 3):
            fac = {0: 0.282094791773878143, 1: 0.488602511902919921}.get(l, 1.)
            c_ptr.append(len(env))
            env.append(1. / fac)
        bas, loc, n = [], {}, 0
        for ia, e in sorted(lrange, key=lambda x: x[0]):
            lo, hi = lrange[ia, e]
            for l in range(max(lo - 2, 0), hi + 3):
                bas.append([ia, l, 1, 1, 0, len(env), c_ptr[l], 0])
                loc[ia, e, l] = n
                n += (l + 1) * (l + 2) // 2
            env.append(e)
        aux = mol.copy(deep=False)
        aux.cart = True
        aux._bas = np.array(bas, dtype=np.int32)
        aux._env = np.array(env)
        aux._built = True
        self.mol = aux

        powers = [int1e._cart_powers(l) for l in range(len(c_ptr))]
        index = [{p: i for i, p in enumerate(x)} for x in powers]
        d, r = ([([], [], []) for _ in range(3)] for _ in range(2))
        for (ia, e, l), p0 in loc.items():
            up, down = loc.get((ia, e, l + 1)), loc.get((ia, e, l - 1))
            for m, pw in enumerate(powers[l]):
                for x in range(3):
                    if up is not None:
                        row = up + index[l+1][tuple(k + (i == x) for i, k in enumerate(pw))]
                        for lst, val in ((d[x], -2 * e), (r[x], 1.)):
                            for part, v in zip(lst, (val, row, p0 + m)):
                                part.append(v)
                    if down is not None and pw[x] > 0:
                        row = down + index[l-1][tuple(k - (i == x) for i, k in enumerate(pw))]
                        for part, v in zip(d[x], (float(pw[x]), row, p0 + m)):
                            part.append(v)
        self.d, self.r = ([scipy.sparse.csr_matrix((v, (i, j)), shape=(n, n)) for v, i, j in op]
                          for op in (d, r))

        chi = scipy.sparse.lil_matrix((n, mol.nao))
        ao_loc = mol.ao_loc
        for ib in range(mol.nbas):
            ia, l = mol.bas_atom(ib), mol.bas_angular(ib)
            c2s = int1e._monomial_c2s(mol, l)
            coeff = mol._libcint_ctr_coeff(ib)
            for ip, e in enumerate(mol.bas_exp(ib)):
                p0 = loc[ia, e, l]
                chi[p0:p0+len(c2s), ao_loc[ib]:ao_loc[ib+1]] += np.kron(coeff[ip], c2s)
        self.chi = chi.tocsr()


def _sum_atoms(mol, g):
    """(3,nao) to (natm,3)"""
    return np.array([g[:, p0:p1].sum(axis=1) for _, _, p0, p1 in mol.aoslice_by_atom()])


def monomial_overlap(mol, B, origin):
    """What grad_one_electron needs for the geometry and the field: _Monomials and the
    overlap matrix of its functions with the phases of the London orbitals"""
    f = _Monomials(mol)
    return f, int1e._pair_ovlp(f.mol, int1e.atom_phases(mol, B, origin))


def grad_one_electron(mol, B, origin, c, m, overlap=None):
    """
    Derivatives of Tr(dm h) + Tr(dm_ovlp s), dm = c c^H, dm_ovlp = c m c^H, for the
    kinetic energy and the nuclear attraction h and the overlap matrix s, shape
    (natm,3). m has to be Hermitian. overlap is the result of monomial_overlap, for
    several densities at the same geometry.
    """
    B = np.asarray(B, dtype=float)
    f, s = monomial_overlap(mol, B, origin) if overlap is None else overlap

    def momentum(c):
        # (p + A) c exp(-i A_mu.r) = exp(-i A_mu.r) (p + 1/2 B x (r - R_mu)) c
        return [-1j * f.d[x].dot(c) + .5 * (B[(x+1) % 3] * f.r[(x+2) % 3].dot(c) -
                                            B[(x+2) % 3] * f.r[(x+1) % 3].dot(c)) for x in range(3)]

    # derivatives of the orbitals, on the left side
    dchi = []
    for x in range(3):
        y, z = (x+1) % 3, (x+2) % 3
        dchi.append(-f.d[x].dot(f.chi) - .5j * (B[z] * f.r[y].dot(f.chi) - B[y] * f.r[z].dot(f.chi)))

    def add(left, right, cm):
        # the trace of left^H s right (c cm^H), for each orbital on the left
        x = s.dot(right.dot(c))
        for i in range(3):
            g[i] += 2 * np.einsum("ja,ja->j", left[i].conj().T.dot(x), cm.conj()).real

    g = np.zeros((3, mol.nao))
    add(dchi, f.chi, c.dot(m))
    pd = [momentum(x) for x in dchi]
    for y, p in enumerate(momentum(f.chi)):
        add([x[y] for x in pd], p, c * .5)
    g = _sum_atoms(mol, g)

    # each nucleus is an s function with a fixed charge
    atoms, charges, fakemol = int3c.nuclear_charges(mol)
    weight = -2 * c.conj().dot(c.T)
    weight[np.diag_indices_from(weight)] *= .5

    def gamma(i0, i1):
        return weight[i0:i1, :i1, None] * charges
    ao, nuc = int3c.grad_int3c2e(mol, fakemol, B, origin, gamma)
    g += ao
    g[atoms] += nuc
    return g


def grad_two_electron(with_df, dm, orbitals, exchange, max_memory=500):
    """
    Derivatives of the density-fitted energy

        1/2 sum (ij|kl) dm_ji dm_lk - exchange/2 sum_s sum (il|kj) D^s_ji D^s_lk

    dm is the density summed over the spins. orbitals is a list over the
    density matrices D^s = sum_t c_t c_t^H. Each of them is given by the
    components t of its orbitals in spin space, multiplied with the square
    root of the occupation number: one component for a fixed spin, two for
    general orbitals.
    """
    mol = with_df.mol
    nao = mol.nao
    orbitals = [c for c in orbitals if c[0].shape[1] > 0]
    naux_kept = with_df.get_naoaux()
    x, w, v_out, w_out, ints_out, rot = with_df.metric()

    def project(blocks, n):
        """Trace with dm, and the matrices between the occupied orbitals"""
        rho = np.zeros(n)
        b = [np.zeros((n, c[0].shape[1]**2), dtype=complex) for c in orbitals]
        p0 = 0
        for l in blocks:
            p1 = p0 + len(l)
            rho[p0:p1] = l.reshape(len(l), -1).dot(dm.T.ravel()).real
            for bs, comp in zip(b, orbitals):
                for c in comp:
                    half = l.reshape(-1, nao).dot(c).reshape(len(l), nao, -1)
                    bs[p0:p1] += np.matmul(c.conj().T, half).reshape(len(l), -1)
            p0 = p1
        return rho, b

    def energy_matrix(rho1, b1, rho2, b2):
        """1/2 rho rho - exchange/2 Tr(b b)"""
        m = np.outer(rho1, rho2)
        for p, q in zip(b1, b2):
            # Tr(p q) = sum p_ab conj(q_ab) for Hermitian q, real
            m -= exchange * lib.dot(p.real, q.real.T)
            m -= exchange * lib.dot(p.imag, q.imag.T)
        return m * .5

    rho, b = project(with_df.loop(), naux_kept)

    # the metric. In the eigenvectors the derivative of f(V) with f = 1/w for the
    # eigenvalues kept and 0 for the others is dV_kl (f_k - f_l)/(w_k - w_l)
    m = -x.T.dot(energy_matrix(rho, b, rho, b)).dot(x)
    if v_out is not None and len(w_out) > 0:
        rho_out, b_out = project([lib.unpack_tril(ints_out, lib.HERMITIAN)], len(w_out))
        mix = rot.dot(energy_matrix(rho, b, rho_out, b_out)) / (w[:, None] - w_out)
        mix = rot.T.dot(mix)
        mix = x.T.dot(mix).dot(v_out.T)
        m += mix + mix.T
    auxmol = with_df.auxmol
    d2c = -2 * np.einsum("pq,xpq->xp", m, auxmol.intor("int2c2e_ip1"))
    g = _sum_atoms(auxmol, d2c)

    # the three-index integrals
    naux = x.shape[1]
    rho = rho.dot(x)
    b = [lib.dot(p.real.T, x) - 1j * lib.dot(p.imag.T, x) for p in b]

    nvec = 1 + sum(len(comp) * comp[0].shape[1] for comp in orbitals)
    buf = [np.zeros(0, dtype=complex)]

    def gamma(i0, i1):
        # one matrix product for each i: dm_ji rho_p and the orbitals j times the rest
        ni = i1 - i0
        left = np.empty((ni, i1, nvec), dtype=complex)
        right = np.empty((ni, nvec, naux), dtype=complex)
        left[:, :, 0] = 2 * dm[:i1, i0:i1].T
        right[:, 0] = rho
        n0 = 1
        for p, comp in zip(b, orbitals):
            nocc = comp[0].shape[1]
            for c in comp:
                left[:, :, n0:n0+nocc] = c[:i1]
                right[:, n0:n0+nocc] = ((-2 * exchange * c[i0:i1].conj()).dot(p.reshape(nocc, -1))
                                        .reshape(ni, nocc, naux))
                n0 += nocc
        if buf[0].size < ni * i1 * naux:
            buf[0] = np.empty(ni * i1 * naux, dtype=complex)
        out = np.matmul(left, right, out=buf[0][:ni*i1*naux].reshape(ni, i1, naux))
        idx = np.arange(i0, i1)
        out[idx-i0, idx] *= .5
        return out
    ao, aux = int3c.grad_int3c2e(mol, auxmol, with_df.B, with_df.origin, gamma, max_memory)
    return g + ao + aux


class Gradients(rhf_grad.GradientsBase):
    """
    Nuclear gradients of RHF, UHF and GHF with London orbitals

    An atom without nuclear charge (ghost atom) has a gradient too, that of its
    basis functions.

    as_scanner() gives the function that geometry optimizers call. At a new
    geometry it starts from the occupied orbitals of the last one, after
    a new orthonormalisation. To stay in the same electronic state where states
    cross, use mf.follow_orbitals() or mf.occupy_blocks() before.
    """
    # monomial_overlap for this geometry and field, if it is known already
    _overlap = None

    def __init__(self, mf):
        if not isinstance(mf, _LondonSCF):
            raise TypeError("An SCF object of pyscf.london is required")
        if isinstance(mf, KohnShamDFT):
            raise NotImplementedError("Analytic gradients of DFT with London orbitals; "
                                      "see pyscf.london.hessian.gradient")
        super().__init__(mf)

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf = self.base
        log = logger.new_logger(self)
        t0 = (logger.process_clock(), logger.perf_counter())
        if mo_energy is None: mo_energy = mf.mo_energy
        if mo_coeff is None: mo_coeff = mf.mo_coeff
        if mo_occ is None: mo_occ = mf.mo_occ
        mol = mf.mol
        nao = mol.nao
        full = 2 if isinstance(mf, hf.RHF) else 1
        occ = np.asarray(mo_occ)
        if not np.all((occ == 0) | (occ == full)):
            raise NotImplementedError("Fractional occupation numbers")
        c = np.asarray(mo_coeff)
        e = np.asarray(mo_energy).reshape(-1, occ.shape[-1])
        occ = occ.reshape(e.shape)
        c = [x[:, n > 0] * full**.5 for x, n in zip(c.reshape((-1,) + c.shape[-2:]), occ)]
        e = [x[n > 0] for x, n in zip(e, occ)]

        # orbs orbs^H is the electron density, orbs m orbs^H minus the energy-weighted
        # density plus the density of the spin Zeeman energy
        m = np.diag(-np.hstack(e))
        if isinstance(mf, ghf.GHF):
            orbitals = [(c[0][:nao], c[0][nao:])]
            orbs = np.hstack(orbitals[0])
            bx, by, bz = mf.B * .5
            # M_st goes with c_s c_t^H, which is the block (s,t) of the density matrix
            m = np.kron(np.eye(2), m) + np.kron([[bz, bx + 1j*by], [bx - 1j*by, -bz]],
                                                np.eye(len(m)))
        else:
            orbitals = [(x,) for x in c]
            orbs = np.hstack(c)
            if isinstance(mf, uhf.UHF):
                z = .5 * np.linalg.norm(mf.B)
                m = m + np.diag(np.repeat([-z, z], [x.shape[1] for x in c]))
        de = grad_one_electron(mol, mf.B, mf.origin, orbs, m, self._overlap)
        t1 = log.timer("one-electron gradient", *t0)
        if mol.nelectron <= 1:
            # Coulomb and exchange terms of a single electron cancel
            return de if atmlst is None else de[list(atmlst)]
        max_memory = min(500, max(100, (self.max_memory - lib.current_memory()[0]) * .4))
        dm = orbs.dot(orbs.conj().T)
        de += grad_two_electron(mf._sync_df(), dm, orbitals, 1. / full, max_memory)
        log.timer("two-electron gradient", *t1)
        return de if atmlst is None else de[list(atmlst)]

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        """Derivatives of the energy with respect to the nuclear coordinates in
        hartree/bohr, for the atoms atmlst or all of them"""
        if mo_coeff is None:
            if self.base.mo_coeff is None:
                self.base.run()
            # the gradient of a state that is not stationary is wrong
            self.base.check_solution()
        self.mol = self.base.mol
        return super().kernel(mo_energy, mo_coeff, mo_occ, atmlst)

    grad = lib.alias(kernel, alias_name="grad")

    def as_scanner(self):
        if isinstance(self, lib.GradScanner):
            return self
        name = self.__class__.__name__ + _Scanner.__name_mixin__
        return lib.set_class(_Scanner(self), (_Scanner, self.__class__), name)

    def symmetrize(self, de, atmlst=None):
        """The field is not invariant under the point group of the molecule"""
        return de

    def optimizer(self, solver="geometric"):
        """Geometry optimizer. geomeTRIC also turns the molecule in the field. Berny
        works with distances and angles in the molecule only. It keeps the
        orientation and reports convergence although a torque is left, so it is
        refused in a field."""
        if solver.lower() == "berny" and np.linalg.norm(self.base.B) > 0:
            raise NotImplementedError("Berny does not optimise the orientation in the field; "
                                      "use geomeTRIC")
        return super().optimizer(solver)

    def _not_available(self, *args, **kwargs):
        raise NotImplementedError("Not available with London orbitals")

    # field-free integrals
    get_hcore = get_ovlp = get_jk = get_j = get_k = get_veff = _not_available
    hcore_generator = make_rdm1e = _not_available


class _Scanner(lib.GradScanner):
    def __init__(self, g):
        lib.GradScanner.__init__(self, g)
        # not the object of the caller
        self.base = g.base.copy()

    def __call__(self, mol_or_geom, **kwargs):
        from pyscf.london.hessian import move_orbitals
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        mf = self.base
        dm = None
        if (mf.mo_coeff is not None and mf.converged and
                np.array_equal(mf.mol.ao_loc, mol.ao_loc)):
            dm = move_orbitals(mf, mol)
        self.reset(mol)
        mf.kernel(dm0=dm)
        if not mf.converged:
            raise RuntimeError("SCF not converged in the field")
        self.e_tot = mf.e_tot
        return mf.e_tot, self.kernel(**kwargs)

    @property
    def converged(self):
        return self.base.converged
