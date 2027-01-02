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
contained in the excitation energies, also for RHF. The module mp2 explains how to choose
the auxiliary bases for consistent results.

RHF and UHF references: all quantities are divided into spin blocks as in uccsd.py.
The keys of a block are the spins of its indices, and contract() sums over the
blocks that exist. An excitation vector has the blocks that change Ms by delta_ms, for
example r_ij^ab "aaab" and "abbb" for delta_ms = -1. The two-component orbitals of a
GHF reference are treated as one kind of spin, with the only blocks "aa" and "aaaa".

<ab||ef> is stored only if the memory is sufficient. Index letters: i,j,m,n
occupied, a,b,e,f virtual.
"""

import itertools
import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf
from pyscf.london import uccsd
from pyscf.london.uccsd import SPIN, Blocks, block

ONE = tuple("".join(x) for x in itertools.product(SPIN, repeat=2))
TWO = tuple("".join(x) for x in itertools.product(SPIN, repeat=4))
# one of the equivalent blocks of x_pqrs = -x_qprs = -x_pqsr
SORTED = tuple(x for x in TWO if x[0] <= x[1] and x[2] <= x[3])


def _contract(subscripts, x, y, keys=None, pair=None):
    """uccsd.contract without the blocks that vanish by spin; all blocks by default"""
    if keys is None:
        keys = ONE if len(subscripts.split("->")[1]) == 2 else TWO
    out = uccsd.contract(subscripts, x, y, keys, pair)
    return Blocks((key, z) for key, z in out.items() if isinstance(z, np.ndarray))


def _add(*terms):
    """Linear combination of Blocks: factor, blocks, factor, blocks, ..."""
    out = Blocks()
    for factor, x in zip(terms[::2], terms[1::2]):
        for key in x:
            y = block(x, key)
            if key in out:
                out[key] += factor * y
            else:
                out[key] = factor * y
    return out


def _exchange(key, axes):
    """The key and the order of the indices after an exchange of two of them"""
    order = [0, 1, 2, 3]
    order[axes[0]], order[axes[1]] = axes[1], axes[0]
    return "".join(key[p] for p in order), order


def _with_exchange(keys, *pairs):
    """keys, and those needed to antisymmetrize the blocks keys in pairs of indices"""
    for axes in pairs:
        keys = [*keys, *(_exchange(key, axes)[0] for key in keys)]
    return tuple(dict.fromkeys(keys))


def _antisymmetrize(x, keys, *pairs):
    """x minus x with two indices exchanged, one after the other for all pairs"""
    for n, axes in enumerate(pairs):
        out = Blocks()
        for key in _with_exchange(keys, *pairs[n+1:]):
            other, order = _exchange(key, axes)
            if key in x and other in x:
                out[key] = x[key] - x[other].transpose(order)
            elif key in x:
                out[key] = x[key]
            elif other in x:
                out[key] = -x[other].transpose(order)
        x = out
    return x


def _complete(x):
    """All blocks of an antisymmetric quantity from those of SORTED, without copies"""
    out = Blocks(x)
    for key, y in x.items():
        ij, order = _exchange(key, (0, 1))
        ab = _exchange(key, (2, 3))[0]
        if ij != key:
            out[ij] = uccsd._Negative(y.transpose(order))
        if ab != key:
            out[ab] = uccsd._Negative(y.transpose(0, 1, 3, 2))
        if ij != key and ab != key:
            out[ij[:2] + ab[2:]] = y.transpose(1, 0, 3, 2)
    return out


class _OneKind(uccsd._UERIs):
    """The integrals of a GHF reference, a ccsd._ERIs object, as blocks with the
    spin "a" only"""
    def __init__(self, eris):
        self.nocc, self.nvir = (eris.nocc,), (eris.nvir,)
        self.eocc, self.evir = (eris.eocc,), (eris.evir,)
        for name in ("oooo", "ooov", "oovv", "ovvo", "ovvv", "ovoo"):
            setattr(self, name, Blocks(aaaa=getattr(eris, name)))
        self.bvv, self.vvvv = eris.bvv, {}


class _Intermediates:
    """Matrix elements of exp(-T) H exp(T). Terms with <ab||ef>, and the part of
    <ma||ef> with the amplitudes t1, are left to the function sigma. t1 and t2: lists of
    the blocks "aa", "bb", and "aaaa", "abab", "bbbb". zeeman: spin Zeeman energies of the
    alpha and beta orbitals that eris does not contain"""

    def __init__(self, eris, t1, t2, zeeman=(0, 0)):
        ooov, oovv, ovvv, ovvo = eris.ooov, eris.oovv, eris.ovvv, eris.ovvo
        self.eris = eris
        self.t1 = t1 = Blocks((s + s, x) for s, x in zip(SPIN, t1))
        self.t2 = t2 = _complete(dict(zip(uccsd.PAIRS, t2)))
        ab = 2, 3
        keys = [key for key in SORTED if key in t2]
        tt = _contract("ia,jb->ijab", t1, t1, _with_exchange(keys, ab))
        self.tau = tau = _complete(_add(1, {key: t2[key] for key in keys}, 1, _antisymmetrize(tt, keys, ab)))

        def diagonal(energies):
            return {s + s: np.diag(e + z + 0j) for s, e, z in zip(SPIN, energies, zeeman)}
        self.fov = fov = _contract("nf,mnef->me", t1, oovv)
        self.fvv = _add(1, diagonal(eris.evir), 1, _contract("mf,mafe->ae", t1, ovvv),
                        -.5, _contract("mnaf,mnef->ae", tau, oovv, pair="mn"))
        self.foo = _add(1, diagonal(eris.eocc), 1, _contract("ne,mnie->mi", t1, ooov),
                        .5, _contract("inef,mnef->mi", tau, oovv, pair="ef"))
        x = _contract("je,mnie->mnij", t1, ooov, _with_exchange(SORTED, ab))
        self.oooo = _complete(_add(1, {key: eris.oooo[key] for key in SORTED if key in eris.oooo},
                                   1, _antisymmetrize(x, SORTED, ab),
                                   .5, _contract("ijef,mnef->mnij", tau, oovv, SORTED, "ef")))
        self.ooov = _add(1, ooov, 1, _contract("if,mnfe->mnie", t1, oovv))
        linear = _add(1, ovvo, -1, _contract("njbf,mnef->mbej", t2, oovv))
        self.ovvo = _add(1, linear, 1, _contract("jf,mbef->mbej", t1, ovvv),
                         1, _contract("nb,mnje->mbej", t1, self.ooov))

        half = [key for key in TWO if key[2] <= key[3]]  # blocks of <mb||ij>
        x = _add(1, _contract("jnbe,mnie->mbij", t2, ooov), 1, _contract("ie,mbej->mbij", t1, linear))
        self.ovoo = _add(1, {key: eris.ovoo[key] for key in half if key in eris.ovoo},
                         -1, _contract("me,ijbe->mbij", fov, t2, half),
                         -1, _contract("nb,mnij->mbij", t1, self.oooo, half),
                         .5, _contract("mbef,ijef->mbij", ovvv, tau, half, "ef"),
                         1, _antisymmetrize(x, half, ab))
        half = [key for key in TWO if key[0] <= key[1]]  # blocks of <ab||ei>
        x = _add(1, _contract("mbef,miaf->abei", ovvv, t2), 1, _contract("ma,mbei->abei", t1, linear))
        bare = Blocks()  # <ab||ei> = -<ie||ab>^*
        for key in half:
            other = key[3] + key[2] + key[:2]
            if other in ovvv:
                bare[key] = -block(ovvv, other).conj().transpose(2, 3, 1, 0)
        self.vvvo = _add(1, bare, -1, _contract("me,miab->abei", fov, t2, half),
                         -.5, _contract("mnie,mnab->abei", ooov, tau, half, "mn"),
                         -1, _antisymmetrize(x, half, (0, 1)))


def _ladder(eris, x):
    """1/2 sum_ef <ab||ef> x_ij^ef"""
    out = Blocks()
    for key, y in x.items():
        if key[0] == key[1]:
            i, j = np.tril_indices(len(y), -1)
            out[key] = np.zeros_like(y)
            out[key][i, j] = z = eris.ladder(y[i, j], key[2:])
            out[key][j, i] = -z
        else:
            out[key] = eris.ladder(y, key[2:])
    return out


def sigma(h, r1, r2):
    """Product of the matrix with a vector: the derivative of the CCSD
    equations with respect to the amplitudes. r1 and r2: blocks of the vector,
    r2 those of SORTED"""
    eris, t1, t2 = h.eris, h.t1, h.t2
    oovv, ovvv = eris.oovv, eris.ovvv
    ij, ab, one, two = (0, 1), (2, 3), tuple(r1), tuple(r2)

    # <ab||ef> with t1 and t2 dressing; the products r1 t1 belong to <ab||ej>
    x = _contract("ia,jb->ijab", r1, t1, _with_exchange(two, ij, ab))
    x = _add(1, r2, 1, _antisymmetrize(x, two, ij, ab))
    ladder = _ladder(eris, x)
    x, r2 = _complete(x), _complete(r2)
    mnij = _contract("mnef,ijef->mnij", oovv, x, SORTED, "ef")
    mbij = _contract("mbef,ijef->mbij", ovvv, x, [key for key in TWO if key[2] <= key[3]], "ef")

    # change of the one-electron matrix elements
    fov = _contract("mf,nmef->ne", r1, oovv)
    foo = _contract("jnef,mnef->mj", r2, oovv, pair="ef")
    fvv = _add(-1, _contract("mbef,mf->be", ovvv, r1), -1, _contract("nb,ne->be", t1, fov),
               -.5, _contract("mnbf,mnef->be", r2, oovv, pair="mn"))

    s1 = _add(1, _contract("ae,ie->ia", h.fvv, r1, one), -1, _contract("mi,ma->ia", h.foo, r1, one),
              1, _contract("me,imae->ia", h.fov, r2, one), 1, _contract("maei,me->ia", h.ovvo, r1, one),
              -.5, _contract("mnie,mnae->ia", h.ooov, r2, one, "mn"),
              -.5, _contract("maef,imef->ia", ovvv, r2, one, "ef"),
              -.5, _contract("na,ni->ia", t1, foo, one))

    foo = _add(.5, foo, 1, _contract("mnje,ne->mj", h.ooov, r1))
    keys = _with_exchange(two, ab)
    pab = _add(1, _contract("be,ijae->ijab", h.fvv, r2, keys), 1, _contract("be,ijae->ijab", fvv, t2, keys),
               -1, _contract("mbij,ma->ijab", h.ovoo, r1, keys),
               -.5, _contract("ma,mbij->ijab", t1, mbij, keys))
    keys = _with_exchange(two, ij)
    pij = _add(1, _contract("abej,ie->ijab", h.vvvo, r1, keys), -1, _contract("mj,imab->ijab", h.foo, r2, keys),
               -1, _contract("mj,imab->ijab", foo, t2, keys))
    ring = _contract("imae,mbej->ijab", r2, h.ovvo, _with_exchange(two, ij, ab))
    s2 = _add(1, ladder, .25, _contract("mnab,mnij->ijab", h.tau, mnij, two, "mn"),
              .5, _contract("mnij,mnab->ijab", h.oooo, r2, two, "mn"),
              1, _antisymmetrize(pab, two, ab), 1, _antisymmetrize(pij, two, ij),
              1, _antisymmetrize(ring, two, ij, ab))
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
             max_cycle=100, max_space=None, callback=None, extra=2):
    """Eigenvalues with the lowest real part, and right eigenvectors, of a
    complex matrix that need not be Hermitian

    Args:
        matvec : product of the matrix with one vector
        guess : start vectors, at least nroots
        diag : approximate diagonal, for the preconditioner
        target : vectors; the eigenvectors with the largest overlap with them are
            looked for instead of the lowest eigenvalues
        extra : number of further states that are improved roughly (residual
            below 0.03), because their order can still change

    Returns:
        converged, eigenvalues, normalized eigenvectors, norms of the residuals
    """
    if max_space is None:
        max_space = max(20 + 6 * nroots, 2 * len(guess))
    basis = _orthonormal(guess)
    nroots = min(nroots, len(basis))
    extra = 0 if target is not None else min(extra, len(basis) - nroots)
    nstates = nroots + extra
    max_space = max(max_space, 2 * nstates + 2)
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
        x = [sum(b * y for b, y in zip(basis, c[:, k])) for k in range(nstates)]
        r = [sum(b * y for b, y in zip(products, c[:, k])) - e[k] * x[k] for k in range(nstates)]
        norms = np.array([np.linalg.norm(y) for y in r])
        change = abs(e[:nstates] - last) if last is not None else np.full(nstates, np.inf)
        converged = (norms < tol_residual) & ((change < tol) | (norms < 1e-3 * tol_residual))
        converged[nroots:] = norms[nroots:] < .03
        last = e[:nstates].copy()
        if callback is not None:
            callback(cycle, n, last[:nroots], norms[:nroots])
        if np.all(converged) or cycle == max_cycle:
            break
        trial = []
        for k in np.where(~converged)[0]:
            d = e[k] - diag
            d[abs(d) < 1e-2] = 1e-2
            trial.append(r[k] / d)
        if n + len(trial) > max_space:
            # start again from the best vectors of this space
            keep = min(n, max(nstates, max_space // 2))
            q = np.linalg.qr(c[:, :keep])[0]
            basis = [sum(b * y for b, y in zip(basis, q[:, k])) for k in range(keep)]
            products = [sum(b * y for b, y in zip(products, q[:, k])) for k in range(keep)]
            small = q.conj().T.dot(small).dot(q)
        trial = _orthonormal(trial, basis)
        if not trial:  # the space is complete
            converged = norms < tol_residual
            break
        basis += trial
    return converged[:nroots], last[:nroots], x[:nroots], norms[:nroots]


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

    The start vectors are eigenvectors of the block of single excitations and the
    doubly excited determinants with the lowest orbital energies.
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
        self._h = self._one_kind = None
        self._clear()

    def _clear(self):
        self.converged = self.e = self.e_imag = self.singles = self.v = None

    @property
    def e_tot(self):
        return None if self.e is None else self._cc.e_tot + self.e

    def _integrals(self):
        """Integrals in spin blocks"""
        mycc = self._cc
        if mycc._ueris is not None:
            return mycc._ueris
        if self._one_kind is None or self._one_kind[0] is not mycc._eris:
            self._one_kind = mycc._eris, _OneKind(mycc._eris)
        return self._one_kind[1]

    def _layout(self):
        """Blocks of the vector: keys and shapes of r1, and for r2 those of SORTED,
        with the positions of the pairs i<j and a<b if they have the same spin"""
        eris = self._integrals()
        kinds = len(eris.nocc)
        if self.delta_ms not in ((0,) if kinds == 1 else (0, 1, -1)):
            raise ValueError("delta_ms = %s for a reference with %d kinds of orbitals"
                             % (self.delta_ms, kinds))
        o, v = dict(zip(SPIN, eris.nocc)), dict(zip(SPIN, eris.nvir))

        def belongs(key):
            n = len(key) // 2
            return set(key) <= set(o) and key[n:].count("b") - key[:n].count("b") == -self.delta_ms

        def pairs(size, s, t):
            if s == t:
                return np.ravel_multi_index(np.triu_indices(size[s], 1), (size[s],) * 2)
            return np.arange(size[s] * size[t])
        one = {key: (o[key[0]], v[key[1]]) for key in ONE if belongs(key)}
        two = {key: ((o[key[0]], o[key[1]], v[key[2]], v[key[3]]), pairs(o, *key[:2]), pairs(v, *key[2:]))
               for key in SORTED if belongs(key)}
        return one, two

    def vector_size(self):
        one, two = self._layout()
        return sum(x * y for x, y in one.values()) + sum(x.size * y.size for _, x, y in two.values())

    def _pack(self, r1, r2):
        one, two = self._layout()
        out = [r1[key].ravel() for key in one]
        for key, (shape, ij, ab) in two.items():
            out.append(r2[key].reshape(shape[0] * shape[1], shape[2] * shape[3])[ij[:, None], ab].ravel())
        return np.hstack(out)

    def _unpack(self, x):
        one, two = self._layout()
        r1, r2, p = Blocks(), Blocks(), 0
        for key, shape in one.items():
            r1[key] = x[p:p+shape[0]*shape[1]].reshape(shape)
            p += r1[key].size
        for key, (shape, ij, ab) in two.items():
            y = np.zeros((shape[0] * shape[1], shape[2] * shape[3]), dtype=np.complex128)
            y[ij[:, None], ab] = x[p:p+ij.size*ab.size].reshape(ij.size, ab.size)
            p += ij.size * ab.size
            y = y.reshape(shape)
            if key[0] == key[1]:
                y = y - y.transpose(1, 0, 2, 3)
            if key[2] == key[3]:
                y = y - y.transpose(0, 1, 3, 2)
            r2[key] = y
        return r1, r2

    def _sizes(self):
        """Numbers of (alpha, beta) orbitals, occupied and virtual; (n, 0) for GHF"""
        eris = self._integrals()
        return [(*n, 0)[:2] for n in (eris.nocc, eris.nvir)]

    def amplitudes_to_vector(self, r1, r2):
        """The vector of spin-orbital amplitudes [i,a] and [i,j,a,b], alpha before beta"""
        o, v = ({"a": slice(0, n[0]), "b": slice(n[0], None)} for n in self._sizes())
        one, two = self._layout()
        return self._pack({key: r1[o[key[0]], v[key[1]]] for key in one},
                          {key: r2[o[key[0]], o[key[1]], v[key[2]], v[key[3]]] for key in two})

    def vector_to_amplitudes(self, x):
        """The inverse of amplitudes_to_vector"""
        r1, r2 = self._unpack(x)
        return uccsd._join(r1, "ov", *self._sizes()), uccsd._join(_complete(r2), "oovv", *self._sizes())

    def _hbar(self):
        mycc = self._cc
        amplitudes = mycc._amplitudes() if mycc._ueris is None else mycc.spin_blocks()
        if self._h is None or self._h[0] is not amplitudes:
            t1, t2 = amplitudes if mycc._ueris is not None else [(x,) for x in amplitudes]
            b = .5 * np.linalg.norm(mycc._scf.B) if isinstance(mycc._scf, hf.RHF) else 0
            self._h = amplitudes, _Intermediates(self._integrals(), t1, t2, (-b, b))
        return self._h[1]

    def matvec(self, x):
        return self._pack(*sigma(self._hbar(), *self._unpack(x)))

    def get_diag(self):
        """Approximate diagonal"""
        h = self._hbar()
        one, two = self._layout()
        fvv, foo = ({key[0]: x[key].diagonal() for key in x} for x in (h.fvv, h.foo))
        r1 = {key: fvv[key[1]] - foo[key[0]][:, None] + np.einsum("iaai->ia", h.ovvo[key + key[::-1]])
              for key in one}
        r2 = {(i + j + a + b): (fvv[a][:, None] + fvv[b] - foo[i][:, None, None, None] -
                                foo[j][:, None, None]) for i, j, a, b in two}
        return self._pack(r1, r2)

    def _singles(self):
        """Blocks and the numbers of the orbitals i and a in them for the single
        excitations, in the order of the vector"""
        out = [(np.full(x * y, n), *(z.ravel() for z in np.indices((x, y))))
               for n, (x, y) in enumerate(self._layout()[0].values())]
        return [np.hstack(x) for x in zip(*out)]

    def _guess(self, n, maxsize=3000):
        """Eigenvectors of the block of single excitations"""
        h, (label, i, a) = self._hbar(), self._singles()
        size, diag = self.vector_size(), self.get_diag()[:i.size].real
        select = np.sort(np.argsort(diag, kind="stable")[:maxsize])
        m = np.zeros((select.size, select.size), dtype=np.complex128)  # [ia,me] = W_maei
        keys = list(self._layout()[0])
        where = [np.where(label[select] == k)[0] for k in range(len(keys))]
        for (s, t), p in zip(keys, where):
            ip, ap = i[select[p], None], a[select[p], None]
            m[np.ix_(p, p)] += h.fvv[t + t][ap, ap.T] * (ip == ip.T) - h.foo[s + s][ip.T, ip] * (ap == ap.T)
            for (u, w), q in zip(keys, where):
                if u + t + w + s in h.ovvo:
                    m[np.ix_(p, q)] += h.ovvo[u + t + w + s][i[select[q]], ap, a[select[q]], ip]
        e, c = np.linalg.eig(m)
        out = np.zeros((min(n, len(e)), size), dtype=np.complex128)
        out[:, select] = c[:, np.argsort(e.real, kind="stable")[:len(out)]].T
        return out, c, select

    def _targets(self):
        """Unit vectors for the excitations to follow"""
        nocc, nvir = self._sizes()
        o, v = sum(nocc), sum(nvir)
        out = []
        for x in self.follow:
            k = len(x) // 2
            if len(x) not in (2, 4) or not (all(0 <= p < o for p in x[:k]) and
                                            all(0 <= p < v for p in x[k:])):
                raise ValueError("Excitation %s with %d occupied and %d virtual orbitals" % (x, o, v))
            place = [(p, nocc[0]) for p in sorted(x[:k])] + [(p, nvir[0]) for p in sorted(x[k:])]
            key = "".join(SPIN[int(p >= n)] for p, n in place)
            r1, r2 = self._unpack(np.zeros(self.vector_size(), dtype=np.complex128))
            r = r1 if k == 1 else r2
            if key in r:
                r[key][tuple(p - n if p >= n else p for p, n in place)] = 1
            out.append(self._pack(r1, r2))
            if not np.any(out[-1]):
                raise ValueError("The excitation %s does not change Ms by %d" % (x, self.delta_ms))
        return out

    def kernel(self):
        log = logger.new_logger(self)
        t0 = (logger.process_clock(), logger.perf_counter())
        self._clear()
        self._cc._check()
        if self.nroots < 1:
            raise ValueError("nroots = %s" % self.nroots)
        size, ns = self.vector_size(), self._singles()[0].size
        nroots, target = self.nroots, None
        if self.follow is not None:
            target = self._targets()
            nroots = len(target)
        if size == 0:
            self.converged, self.v = [], []
            self.e = self.e_imag = self.singles = np.zeros(0)
            return self.e
        o, v = (sum(x) for x in self._sizes())
        mem = (o * v**3 + 2 * (o * v)**2 + 60 * size) * 16e-6
        log.info("London EOM-CCSD: delta Ms = %s, %d determinants, about %.0f MB", self.delta_ms, size, mem)
        pairs = {}
        for key, (_, ij, _) in self._layout()[1].items():
            pairs[key[2:]] = pairs.get(key[2:], 0) + ij.size * nroots
        self._integrals().store_vvvv(pairs, self.max_memory - lib.current_memory()[0] - mem)
        guess, c, select = self._guess(max(2 * nroots, nroots + 6))
        if target is not None:
            # the singles vectors that contain the excitation, and the excitation itself
            guess = list(target)
            for x in target:
                for k in np.argsort(-abs(np.linalg.pinv(c).dot(x[select])))[:3]:
                    guess.append(np.zeros(size, dtype=np.complex128))
                    guess[-1][select] = c[:, k]
        else:
            # and the doubly excited determinants with the lowest orbital energies
            lowest = ns + np.argsort(self.get_diag()[ns:].real, kind="stable")[:nroots]
            guess = np.vstack([guess] + [np.eye(1, size, k, dtype=np.complex128) for k in lowest])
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
        label, i, a = self._singles()
        x = self.v[state][:i.size]
        spins, (nocc, nvir) = list(self._layout()[0]), self._sizes()
        i = i + [nocc[0] * SPIN.index(spins[k][0]) for k in label]
        a = a + [nvir[0] * SPIN.index(spins[k][1]) for k in label]
        return [(int(i[k]), int(a[k]), complex(x[k])) for k in np.argsort(-abs(x), kind="stable")
                if abs(x[k]) > threshold]
