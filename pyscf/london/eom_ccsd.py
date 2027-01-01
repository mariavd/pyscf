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
Equation-of-motion CCSD with London orbitals: excitation energies

EOM-EE-CCSD, and its spin-flip variant, diagonalize the similarity-transformed
Hamiltonian exp(-T) H exp(T) in the space of the singly and doubly excited
determinants: Stanton and Bartlett, J. Chem. Phys. 98, 7029 (1993), in a magnetic
field Hampe and Stopkowicz, J. Chem. Phys. 146, 154105 (2017). Spin-orbital
equations for canonical orbitals, complex integrals and amplitudes. The matrix is
not Hermitian. Its lowest eigenvalues are found with a complex Davidson method.

H conserves Ms of RHF and UHF references. delta_ms selects the block: 0, or -1 to
turn an alpha electron into a beta electron, or 1 for the opposite. Alpha spins
point against the field and have the lower spin Zeeman energy, -|B|/2. It is
contained in the excitation energies, also for RHF.

<ab||ef> is never stored, as in ccsd.py. Index letters: i,j,m,n occupied, a,b,e,f
virtual.
"""

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf
from pyscf.london.ccsd import _perm_ij, _perm_ab

einsum = lib.einsum


class _Intermediates:
    """Matrix elements of exp(-T) H exp(T). The part of <ab||ei> that needs
    <ab||ef> is left to the function sigma. zeeman: spin Zeeman energies of the
    occupied and of the virtual orbitals that eris does not contain"""

    def __init__(self, eris, t1, t2, zeeman=(0, 0)):
        ooov, oovv, ovvv, ovvo = eris.ooov, eris.oovv, eris.ovvv, eris.ovvo
        self.eris, self.t1, self.t2 = eris, t1, t2
        self.tau = tau = t2 + _perm_ab(einsum("ia,jb->ijab", t1, t1))
        self.fov = fov = einsum("nf,mnef->me", t1, oovv)
        self.fvv = (np.diag(eris.evir + zeeman[1]) + einsum("mf,mafe->ae", t1, ovvv) -
                    .5 * einsum("mnaf,mnef->ae", tau, oovv))
        self.foo = (np.diag(eris.eocc + zeeman[0]) + einsum("ne,mnie->mi", t1, ooov) +
                    .5 * einsum("inef,mnef->mi", tau, oovv))
        self.oooo = (eris.oooo + _perm_ab(einsum("je,mnie->mnij", t1, ooov)) +
                     .5 * einsum("ijef,mnef->mnij", tau, oovv))
        self.ooov = ooov + einsum("if,mnfe->mnie", t1, oovv)
        self.ovvv = ovvv - einsum("na,mnef->maef", t1, oovv)  # <ma||ef>
        linear = ovvo - einsum("njbf,mnef->mbej", t2, oovv)
        self.ovvo = (linear + einsum("jf,mbef->mbej", t1, self.ovvv) +
                     einsum("nb,mnje->mbej", t1, ooov))
        self.ovoo = (eris.ovoo - einsum("me,ijbe->mbij", fov, t2) -
                     einsum("nb,mnij->mbij", t1, self.oooo) +
                     .5 * einsum("mbef,ijef->mbij", ovvv, tau) +
                     _perm_ab(einsum("jnbe,mnie->mbij", t2, ooov) +
                              einsum("ie,mbej->mbij", t1, linear)))
        x = einsum("mbef,miaf->abei", ovvv, t2) + einsum("ma,mbei->abei", t1, linear)
        self.vvvo = (-ovvv.conj().transpose(2, 3, 1, 0) - einsum("me,miab->abei", fov, t2) -
                     .5 * einsum("mnie,mnab->abei", ooov, tau) - x + x.transpose(1, 0, 2, 3))


def _ladder(eris, x):
    """1/2 sum_ef <ab||ef> x_ij^ef, for any change of the spin"""
    out = np.zeros_like(x)
    for i in range(eris.nocc):
        for j in range(i):
            for k, vk in enumerate(eris.virtual):
                for l, vl in enumerate(eris.virtual[:k+1]):
                    xij = x[i, j, vk, vl]
                    if not np.any(xij):
                        continue
                    bk, bl = eris.bvv[k], eris.bvv[l]  # [a,P,e]
                    ne, nf = xij.shape
                    y = np.empty_like(xij)
                    for p0, p1 in lib.prange(0, ne, max(1, 2**22 // (bk.shape[1] * nf))):
                        z = bk[p0:p1].reshape(-1, ne).dot(xij)
                        y[p0:p1] = z.reshape(p1 - p0, -1).dot(bl.reshape(nf, -1).T)
                    out[i, j, vk, vl] = y
                    if k != l:
                        out[i, j, vl, vk] = -y.T
            out[j, i] = -out[i, j]
    return out


def sigma(h, r1, r2):
    """Product of the matrix with a vector: the derivative of the CCSD
    equations with respect to the amplitudes"""
    eris, t1, t2 = h.eris, h.t1, h.t2
    oovv = eris.oovv
    s1 = einsum("ae,ie->ia", h.fvv, r1) - einsum("mi,ma->ia", h.foo, r1)
    s1 += einsum("me,imae->ia", h.fov, r2) + einsum("maei,me->ia", h.ovvo, r1)
    s1 -= .5 * (einsum("mnie,mnae->ia", h.ooov, r2) + einsum("maef,imef->ia", h.ovvv, r2))

    # <ab||ef> with t1 and t2 dressing; the products r1 t1 belong to <ab||ej>
    x = r2 + _perm_ij(_perm_ab(einsum("ia,jb->ijab", r1, t1)))
    s2 = _ladder(eris, x)
    s2 += .25 * einsum("mnab,mnij->ijab", h.tau, einsum("mnef,ijef->mnij", oovv, x))
    s2 -= _perm_ab(einsum("ma,mbij->ijab", t1, .5 * einsum("mbef,ijef->mbij", eris.ovvv, x)))

    fvv = (-einsum("mbef,mf->be", h.ovvv, r1) - .5 * einsum("mnbf,mnef->be", r2, oovv))
    foo = einsum("mnje,ne->mj", h.ooov, r1) + .5 * einsum("jnef,mnef->mj", r2, oovv)
    s2 += _perm_ab(einsum("be,ijae->ijab", h.fvv, r2) + einsum("be,ijae->ijab", fvv, t2) -
                   einsum("mbij,ma->ijab", h.ovoo, r1))
    s2 += _perm_ij(einsum("abej,ie->ijab", h.vvvo, r1) - einsum("mj,imab->ijab", h.foo, r2) -
                   einsum("mj,imab->ijab", foo, t2))
    s2 += .5 * einsum("mnij,mnab->ijab", h.oooo, r2)
    s2 += _perm_ij(_perm_ab(einsum("imae,mbej->ijab", r2, h.ovvo)))
    return s1, s2


def _orthonormal(vectors, basis=()):
    """Gram-Schmidt, twice; vectors that depend on the others are left out"""
    out = []
    for x in vectors:
        norm = np.linalg.norm(x)
        if norm == 0:
            continue
        x = x / norm
        for _ in range(2):
            for b in (*basis, *out):
                x = x - b * np.vdot(b, x)
        norm = np.linalg.norm(x)
        if norm > 1e-7:
            out.append(x / norm)
    return out


def davidson(matvec, guess, diag, nroots, target=None, tol=1e-7, tol_residual=1e-5,
             max_cycle=100, max_space=None, callback=None):
    """Eigenvalues with the lowest real part, and right eigenvectors, of a
    complex matrix that need not be Hermitian

    Args:
        matvec : product of the matrix with one vector
        guess : start vectors, at least nroots
        diag : approximate diagonal, for the preconditioner
        target : vectors; the eigenvectors with the largest overlap with them are
            looked for instead of the lowest eigenvalues

    Returns:
        converged, eigenvalues, normalized eigenvectors, norms of the residuals
    """
    if max_space is None:
        max_space = max(20 + 6 * nroots, 2 * len(guess))
    basis = _orthonormal(guess)
    nroots = min(nroots, len(basis))
    max_space = max(max_space, 2 * nroots + 2)
    products, last = [], None
    small = np.zeros((0, 0), dtype=np.complex128)
    for cycle in range(1, max_cycle + 1):
        n0 = len(products)
        products += [matvec(x) for x in basis[n0:]]
        n = len(basis)
        new = np.empty((n, n), dtype=np.complex128)
        new[:n0, :n0] = small
        for p in range(n):
            for q in range(n0 if p < n0 else 0, n):
                new[p, q] = np.vdot(basis[p], products[q])
        small = new
        e, c = scipy.linalg.eig(small)
        if target is None:
            order = np.argsort(e.real, kind="stable")
        else:
            order, overlap = [], abs(np.array([[np.vdot(t, b) for b in basis] for t in target]).dot(c))
            for s in overlap:  # every target takes one state
                s[order] = -1
                order.append(int(np.argmax(s)))
            order = np.append(order, [k for k in np.argsort(e.real) if k not in order]).astype(int)
        e, c = e[order], c[:, order]
        x = [sum(b * y for b, y in zip(basis, c[:, k])) for k in range(nroots)]
        r = [sum(b * y for b, y in zip(products, c[:, k])) - e[k] * x[k] for k in range(nroots)]
        norms = np.array([np.linalg.norm(y) for y in r])
        change = abs(e[:nroots] - last) if last is not None else np.full(nroots, np.inf)
        converged = (norms < tol_residual) & ((change < tol) | (norms < 1e-3 * tol_residual))
        last = e[:nroots].copy()
        if callback is not None:
            callback(cycle, n, last, norms)
        if np.all(converged) or cycle == max_cycle:
            break
        trial = []
        for k in np.where(~converged)[0]:
            d = e[k] - diag
            d[abs(d) < 1e-2] = 1e-2
            trial.append(r[k] / d)
        if n + len(trial) > max_space:
            # start again from the best vectors of this space
            keep = min(n, max(nroots, max_space // 2))
            q = np.linalg.qr(c[:, :keep])[0]
            basis = [sum(b * y for b, y in zip(basis, q[:, k])) for k in range(keep)]
            products = [sum(b * y for b, y in zip(products, q[:, k])) for k in range(keep)]
            small = q.conj().T.dot(small).dot(q)
        trial = _orthonormal(trial, basis)
        if not trial:  # the space is complete
            converged = norms < tol_residual
            break
        basis += trial
    return converged, last, x, norms


class EOMEE(lib.StreamObject):
    """Excitation energies of EOM-CCSD

    Args:
        mycc : converged london CCSD object
        nroots : number of states
        delta_ms : change of Ms: 0, -1 (alpha to beta) or 1 (beta to alpha). For
            GHF references only 0, which means all states.
        follow : list of excitations (i,a) or (i,j,a,b). The states with the
            largest overlap with these are calculated, one for each, instead of
            the lowest ones. The numbers are those of excitations().

    Attributes:
        e : excitation energies, real part, negative for states below the
            reference; nroots values, fewer if there are not as many states
        e_imag : imaginary parts, an error of the truncated method as in CCSD
        e_tot : total energies
        singles : weight of the single excitations in the normalized vector. States
            with a small weight are doubly excited and their energies not reliable.
        v : normalized right eigenvectors, see vector_to_amplitudes
        converged : for every state

    The start vectors are eigenvectors of the block of single excitations. States
    that are almost pure double excitations can be missed. Use follow for them, or
    a reference that turns them into single excitations.
    """
    conv_tol = 1e-7
    conv_tol_residual = 1e-5
    max_cycle = 100
    max_space = None
    _keys = {"mol", "nroots", "delta_ms", "follow", "conv_tol", "conv_tol_residual", "max_cycle",
             "max_space", "converged", "e", "e_imag", "singles", "v"}

    def __init__(self, mycc, nroots=1, delta_ms=0, follow=None):
        self._cc = mycc
        self.mol = mycc.mol
        self.verbose = mycc.verbose
        self.stdout = mycc.stdout
        self.max_memory = mycc.max_memory
        self.nroots = nroots
        self.delta_ms = delta_ms
        self.follow = follow
        self._h = self._packing = None
        self._clear()

    def _clear(self):
        self.converged = self.e = self.e_imag = self.singles = self.v = None

    @property
    def e_tot(self):
        return None if self.e is None else self._cc.e_tot + self.e

    def _spins(self):
        """0 for alpha and 1 for beta, of the occupied and the virtual orbitals"""
        eris = self._cc._eris
        sv = np.zeros(eris.nvir, dtype=int)
        for k, sl in enumerate(eris.virtual):
            sv[sl] = k
        return eris.label, sv

    def _index(self):
        """Elements of the amplitudes that belong to the block: (i,a), and (i,j,a,b)
        with i<j, a<b, as positions in the flattened arrays"""
        if self._packing is not None and self._packing[0] == self.delta_ms:
            return self._packing[1:]
        eris = self._cc._eris
        if self.delta_ms not in ((0,) if len(eris.virtual) == 1 else (0, 1, -1)):
            raise ValueError("delta_ms = %s for a reference with %d kinds of orbitals"
                             % (self.delta_ms, len(eris.virtual)))
        o, v = eris.nocc, eris.nvir
        so, sv = self._spins()
        singles = np.where((sv - so[:, None]).ravel() == -self.delta_ms)[0]
        i, j = np.triu_indices(o, 1)
        a, b = np.triu_indices(v, 1)
        doubles = [((i[p] * o + j[p]) * v + a) * v + b for p in range(len(i))]
        doubles = [x[sv[a] + sv[b] - so[i[p]] - so[j[p]] == -self.delta_ms] for p, x in enumerate(doubles)]
        doubles = np.hstack(doubles) if doubles else np.zeros(0, dtype=int)
        self._packing = self.delta_ms, singles, doubles
        return singles, doubles

    def vector_size(self):
        return sum(x.size for x in self._index())

    def amplitudes_to_vector(self, r1, r2):
        singles, doubles = self._index()
        return np.append(r1.ravel()[singles], r2.ravel()[doubles])

    def vector_to_amplitudes(self, x):
        singles, doubles = self._index()
        o, v = self._cc.t1.shape
        r1 = np.zeros(o * v, dtype=np.complex128)
        r2 = np.zeros((o * v)**2, dtype=np.complex128)
        r1[singles] = x[:singles.size]
        r2[doubles] = x[singles.size:]
        return r1.reshape(o, v), _perm_ij(_perm_ab(r2.reshape(o, o, v, v)))

    def _check(self):
        """The amplitudes are converged and belong to the SCF calculation"""
        mycc = self._cc
        if not mycc.converged:
            raise RuntimeError("The CCSD calculation has not converged")
        mycc._scf.check_solution()
        if mycc._scf._solution() != mycc._solved:
            raise RuntimeError("The SCF calculation is not that of the amplitudes. Run CCSD again.")

    def _hbar(self):
        mycc = self._cc
        if self._h is None or self._h.t2 is not mycc.t2:
            zeeman = 0, 0
            if isinstance(mycc._scf, hf.RHF):
                b = .5 * np.linalg.norm(mycc._scf.B)
                zeeman = [b * (2 * s - 1) for s in self._spins()]
            self._h = _Intermediates(mycc._eris, mycc.t1, mycc.t2, zeeman)
        return self._h

    def matvec(self, x):
        return self.amplitudes_to_vector(*sigma(self._hbar(), *self.vector_to_amplitudes(x)))

    def get_diag(self):
        """Approximate diagonal"""
        h = self._hbar()
        d1 = h.fvv.diagonal() - h.foo.diagonal()[:, None]
        d2 = d1[:, None, :, None] + d1[:, None]
        return self.amplitudes_to_vector(d1 + np.einsum("iaai->ia", h.ovvo), d2)

    def _guess(self, n, maxsize=3000):
        """Eigenvectors of the block of single excitations"""
        h, (singles, doubles) = self._hbar(), self._index()
        size = singles.size + doubles.size
        i, a = np.divmod(singles, h.t1.shape[1])
        if i.size > maxsize:
            d = (h.fvv.diagonal()[a] - h.foo.diagonal()[i]).real
            select = np.sort(np.argsort(d)[:maxsize])
        else:
            select = np.arange(i.size)
        i, a = i[select], a[select]
        m = h.ovvo[i, a[:, None], a, i[:, None]]  # [ia,me] = W_maei
        m = m + h.fvv[a[:, None], a] * (i[:, None] == i) - h.foo[i, i[:, None]] * (a[:, None] == a)
        e, c = np.linalg.eig(m)
        out = np.zeros((min(n, len(e)), size), dtype=np.complex128)
        out[:, select] = c[:, np.argsort(e.real, kind="stable")[:len(out)]].T
        return out, c, select

    def _targets(self):
        """Unit vectors for the excitations to follow"""
        singles, doubles = self._index()
        o, v = self._cc.t1.shape
        out = []
        for x in self.follow:
            k = len(x) // 2
            if len(x) not in (2, 4) or not (all(0 <= p < o for p in x[:k]) and
                                            all(0 <= p < v for p in x[k:])):
                raise ValueError("Excitation %s with %d occupied and %d virtual orbitals" % (x, o, v))
            if k == 1:
                where = np.where(singles == x[0] * v + x[1])[0]
            else:
                (i, j), (a, b) = sorted(x[:2]), sorted(x[2:])
                where = singles.size + np.where(doubles == ((i * o + j) * v + a) * v + b)[0]
            if len(where) == 0:
                raise ValueError("The excitation %s does not change Ms by %d" % (x, self.delta_ms))
            out.append(np.zeros(singles.size + doubles.size, dtype=np.complex128))
            out[-1][where[0]] = 1
        return out

    def kernel(self):
        log = logger.new_logger(self)
        t0 = (logger.process_clock(), logger.perf_counter())
        self._clear()
        self._check()
        if self.nroots < 1:
            raise ValueError("nroots = %s" % self.nroots)
        size, ns = self.vector_size(), self._index()[0].size
        nroots, target = self.nroots, None
        if self.follow is not None:
            target = self._targets()
            nroots = len(target)
        if size == 0:
            self.converged, self.v = [], []
            self.e = self.e_imag = self.singles = np.zeros(0)
            return self.e
        o, v = self._cc.t1.shape
        log.info("London EOM-CCSD: delta Ms = %s, %d determinants, about %.0f MB", self.delta_ms, size,
                 (3 * o * v**3 + 12 * (o * v)**2 + 60 * size) * 16e-6)
        guess, c, select = self._guess(max(2 * nroots, nroots + 6))
        if target is not None:
            # the singles vectors that contain the excitation, and the excitation itself
            guess = list(target)
            for x in target:
                for k in np.argsort(-abs(np.linalg.pinv(c).dot(x[select])))[:3]:
                    guess.append(np.zeros(size, dtype=np.complex128))
                    guess[-1][select] = c[:, k]
        elif len(guess) < nroots:
            # more states than single excitations
            d = self.get_diag().real
            extra = np.argsort(d[ns:], kind="stable")[:2 * nroots] + ns
            guess = np.vstack([guess] + [np.eye(1, size, k, dtype=np.complex128) for k in extra])
        log.timer("London EOM-CCSD intermediates", *t0)

        def report(cycle, n, e, norms):
            log.info("cycle = %d  space = %d  max residual = %.3g  E = %s", cycle, n, max(norms), e.real)
        conv, e, self.v, _ = davidson(self.matvec, guess, self.get_diag(), nroots, target, self.conv_tol,
                                      self.conv_tol_residual, self.max_cycle, self.max_space, report)
        self.converged = [bool(x) for x in conv]
        self.e, self.e_imag = e.real, e.imag
        self.singles = np.array([np.linalg.norm(x[:ns])**2 / np.linalg.norm(x)**2 for x in self.v])
        log.timer("London EOM-CCSD", *t0)
        if not all(self.converged):
            log.warn("EOM-CCSD: %d of %d states have not converged in %d cycles",
                     self.converged.count(False), len(self.converged), self.max_cycle)
        if abs(self.e_imag).max() > 1e-5:
            log.warn("Imaginary part of the excitation energies: up to %.1e hartree",
                     abs(self.e_imag).max())
        for k, x in enumerate(self.e):
            log.note("state %d  E(ex) = %.10g  E(EOM-CCSD) = %.12g  singles %.3f  %s", k, x,
                     self.e_tot[k], self.singles[k],
                     "  ".join("%d->%d: %.2f" % (i, a, abs(y)) for i, a, y in self.excitations(k)[:2]))
        return self.e

    def excitations(self, state, threshold=.1):
        """Single excitations (i, a, amplitude) of a state, the largest first. i counts
        the correlated occupied and a the virtual orbitals, from 0, by energy; for RHF
        and UHF all alpha orbitals come before the beta orbitals."""
        singles = self._index()[0]
        x = self.v[state][:singles.size]
        i, a = np.divmod(singles, self._cc.t1.shape[1])
        return [(int(i[k]), int(a[k]), complex(x[k])) for k in np.argsort(-abs(x), kind="stable")
                if abs(x[k]) > threshold]
