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
CCSD and CCSD(T) with London orbitals for RHF and UHF references: the equations
of ccsd.py for separate alpha and beta spin

An antisymmetrized quantity x_pqrs is a Blocks object, a dictionary whose keys are
the spins of the four indices. Only the blocks that conserve the spin exist:

    aaaa  bbbb  abab  baba  abba  baab

For amplitudes the last three are views of "abab" (t_ij^ab = -t_ji^ab = -t_ij^ba),
and for most of the integrals "abba" and "baab" are views as well. The keys "aa",
"bb", "ab" and "ba" are short for "aaaa", "bbbb", "abab" and "baba": the spins of
the first two indices, where the third index has the spin of the first one. For
them <pq||rs> of different spins is the Coulomb integral <pq|rs>.

contract() evaluates a spin-orbital expression for the requested blocks. In this
way the equations are those of ccsd.py, letter by letter.
"""

import itertools
import numpy as np
from pyscf import lib
from pyscf.london.mp2 import fitting, reference_spaces, mo_factors

SPIN = "ab"
PAIRS = ("aaaa", "abab", "bbbb")
MIXED = ("abab", "baba", "abba", "baab")
ALL = ("aaaa", "bbbb") + MIXED


class Blocks(dict):
    """Spin blocks of a tensor with four indices"""
    def __missing__(self, key):
        if len(key) == 2:
            return self[key * 2]
        raise KeyError(key)

    def add_exchange(self):
        """"abba" and "baab" as views of "abab" and "baba", if x_pqrs = -x_pqsr"""
        for key, other in (("abba", "abab"), ("baab", "baba")):
            self[key] = _Negative(self[other].transpose(0, 1, 3, 2))
        return self


def antisymmetric(aa, ab, bb):
    """All blocks of x_pqrs = -x_qprs = -x_pqsr from three of them, without copies"""
    return Blocks(aaaa=aa, bbbb=bb, abab=ab, baba=ab.transpose(1, 0, 3, 2)).add_exchange()


class _Negative:
    """-x without a copy of x"""
    def __init__(self, array):
        self.array = array


def _split(x):
    return (x.array, -1) if isinstance(x, _Negative) else (x, 1)


def block(x, key):
    """The block as an array"""
    array, sign = _split(x[key])
    return array if sign == 1 else -array


def contract(subscripts, x, y, keys, pair=None):
    """einsum(subscripts, x, y) for the blocks keys of the result. x and y are
    dictionaries of blocks. pair names two summed indices, in which both x and y are
    antisymmetric: then the spins "ba" give the same as "ab" and are not calculated."""
    args, out = subscripts.split("->")
    sub_x, sub_y = args.split(",")
    summed = sorted(set(sub_x + sub_y) - set(out))
    result = Blocks()
    for key in keys:
        total = 0
        for spins in itertools.product(SPIN, repeat=len(summed)):
            label = dict(zip(out, key))
            label.update(zip(summed, spins))
            factor = 1
            if pair:
                if label[pair[0]] > label[pair[1]]:
                    continue
                factor = 1 if label[pair[0]] == label[pair[1]] else 2
            kx = "".join(label[c] for c in sub_x)
            ky = "".join(label[c] for c in sub_y)
            if kx in x and ky in y:
                (ax, sx), (ay, sy) = _split(x[kx]), _split(y[ky])
                if ax.size == 0 or ay.size == 0:
                    z = np.einsum(subscripts, ax, ay)
                else:
                    z = lib.einsum(subscripts, ax, ay)
                if factor * sx * sy != 1:
                    z *= factor * sx * sy
                total = total + z
        result[key] = total
    return result


def _perm(x, axes):
    """x minus x with two indices exchanged, for the blocks of PAIRS. x needs the
    mixed blocks "abab" and that with the exchanged spins."""
    order = list(range(4))
    order[axes[0]], order[axes[1]] = axes[1], axes[0]
    other = "".join("abab"[i] for i in order)
    return Blocks((key, x[key] - block(x, other if key == "abab" else key).transpose(order)) for key in PAIRS)


def _perm_ij(x):
    return _perm(x, (0, 1))


def _perm_ab(x):
    return _perm(x, (2, 3))


def _perm_ij_ab(x):
    out = Blocks()
    for key in PAIRS:
        kij, kab, kboth = ("baab", "abba", "baba") if key == "abab" else (key,) * 3
        out[key] = (x[key] - x[kij].transpose(1, 0, 2, 3) - x[kab].transpose(0, 1, 3, 2) +
                    x[kboth].transpose(1, 0, 3, 2))
    return out


def _add(x, y, factor=1):
    return Blocks((key, x[key] + factor * y[key]) for key in x if key in y)


class _UERIs:
    """Integrals <pq||rs> in spin blocks, and the factors of the virtual orbitals

    Attributes:
        nocc, nvir, eocc, evir : pairs (alpha, beta)
        oooo, ooov, oovv, ovvo, ovvv, ovoo : <pq||rs>, Blocks with all six keys;
            in "abba" and "baab" the array can be wrapped, use block(x, key)
        ovov : the Coulomb integrals <mb|je> for the keys "ab" and "ba", and the
            antisymmetrized ones for "aa" and "bb"
        bvv : factors [a,P,b] of both spins
        vvvv : stored integrals of the ladder term for "aa" (packed pairs a>b,
            antisymmetrized), "bb" and "ab", if they fit into the memory
    """

    def __init__(self, mf, frozen=None, auxbasis=None, log=None):
        self.spaces = spaces = reference_spaces(mf, frozen)  # see ccsd._ERIs
        assert len(spaces) == 2
        self.nocc = o = tuple(s.nocc for s in spaces)
        self.nvir = v = tuple(s.mo_energy.size - s.nocc for s in spaces)
        self.eocc = tuple(s.mo_energy[:s.nocc] for s in spaces)
        self.evir = tuple(s.mo_energy[s.nocc:] for s in spaces)
        with_df = fitting(mf, auxbasis)
        naux = with_df.get_naoaux()
        mem = sum(o[s] * v[s] * v[t]**2 for s in (0, 1) for t in (0, 1))
        mem += 8 * (sum(o) * sum(v))**2 // 4 + naux * sum((x + y)**2 for x, y in zip(o, v)) * 2
        mem *= 16e-6
        available = mf.max_memory - lib.current_memory()[0]
        if log is not None:
            log.info("London UCCSD: %s electrons, %s virtual orbitals, %d auxiliary functions, "
                     "about %.0f MB", o, v, naux, mem)
            if mem > available:
                log.warn("London CCSD needs about %.0f MB, max_memory is %.0f MB", mem, mf.max_memory)

        bmo = mo_factors(with_df, spaces, "a", "a")
        sl = [{"o": slice(0, n), "v": slice(n, None)} for n in o]
        factor = {x + y: [b[:, s[x], s[y]] for b, s in zip(bmo, sl)] for x in "ov" for y in "ov"}
        self.bvv = [np.ascontiguousarray(b.transpose(1, 0, 2)) for b in factor["vv"]]

        def coulomb(name, s, t):  # <pq|rs> = (pr|qs), p and r of spin s, q and s of spin t
            p, q, r, z = name
            return np.tensordot(factor[p + r][s], factor[q + z][t], (0, 0)).transpose(0, 2, 1, 3)

        def same(name, s):
            x = coulomb(name, s, s)
            if name[2] == name[3]:
                return x - x.transpose(0, 1, 3, 2)
            return x - coulomb(name[:2] + name[3] + name[2], s, s).transpose(0, 1, 3, 2)

        def blocks(name):
            x = Blocks(aaaa=same(name, 0), bbbb=same(name, 1), abab=coulomb(name, 0, 1))
            if name[0] == name[1] and name[2] == name[3]:
                x["baba"] = x["abab"].transpose(1, 0, 3, 2)
            else:
                x["baba"] = coulomb(name, 1, 0)
            return x
        self.oooo = blocks("oooo").add_exchange()
        self.oovv = blocks("oovv").add_exchange()
        self.ovvv = blocks("ovvv").add_exchange()
        self.ovoo = blocks("ovoo").add_exchange()
        self.ooov = x = blocks("ooov")  # <mn||ie> = -<nm||ie>
        x["abba"] = _Negative(x["baba"].transpose(1, 0, 2, 3))
        x["baab"] = _Negative(x["abab"].transpose(1, 0, 2, 3))
        self.ovov = blocks("ovov")
        self.ovvo = x = blocks("ovvo")  # <mb||ej> = -<mb||je>
        x["abba"] = _Negative(self.ovov["abab"].transpose(0, 1, 3, 2))
        x["baab"] = _Negative(self.ovov["baba"].transpose(0, 1, 3, 2))

        self.vvvv = {}
        self.store_vvvv({"aa": o[0] * (o[0] - 1) // 2, "bb": o[1] * (o[1] - 1) // 2, "ab": o[0] * o[1]},
                        mf.max_memory - lib.current_memory()[0] - 8 * (sum(o) * sum(v))**2 * 16e-6)

    def store_vvvv(self, pairs, free):
        """Make the integrals vvvv if they fit into free MB and save time. pairs: for
        "aa", "bb" and "ab" the number of products in one iteration; 20 iterations are assumed"""
        v = self.nvir
        size = {"aa": (v[0] * (v[0] - 1) // 2)**2, "bb": (v[-1] * (v[-1] - 1) // 2)**2, "ab": (v[0] * v[-1])**2}
        for key in sorted(pairs, key=size.get):
            # the integrals cost as much as some contractions with the factors
            if key not in self.vvvv and 0 < 3 * size[key] * 16e-6 < free and pairs[key] * 20 > max(v):
                self.vvvv[key] = self._vvvv(key)
                free -= size[key] * 16e-6

    def _vvvv(self, key):
        bk, bl = (self.bvv[SPIN.index(s)] for s in key)
        nk, nl = bk.shape[0], bl.shape[0]
        if key == "ab":
            out = np.empty((nk, nl, nk, nl), dtype=np.complex128)
            for a in range(nk):
                out[a] = np.tensordot(bk[a], bl, (0, 1)).transpose(1, 0, 2)
            return out.reshape(nk * nl, -1)
        row, col = np.tril_indices(nk, -1)
        out = np.empty((row.size, row.size), dtype=np.complex128)
        for a in range(1, nk):  # <ab|ef> - <ab|fe> for b < a, e > f
            x = np.tensordot(bk[a], bk[:a], (0, 1)).transpose(1, 0, 2)  # [b,e,f]
            out[a * (a - 1) // 2:a * (a + 1) // 2] = x[:, row, col] - x[:, col, row]
        return out

    def ladder(self, x, key, maxsize=2**22):
        """sum_ef <ab|ef> x[...,e,f] for virtual orbitals of the spins key = "aa",
        "ab" or "bb" and any leading indices. For equal spins x has to be
        antisymmetric in e and f, and the result is 1/2 sum_ef <ab||ef> x[...,e,f]."""
        bk, bl = (self.bvv[SPIN.index(s)] for s in key)
        nk, nl = bk.shape[0], bl.shape[0]
        y = np.zeros((int(np.prod(x.shape[:-2])), nk, nl), dtype=np.complex128)
        if y.size == 0:
            return y.reshape(x.shape)
        z = x.reshape(y.shape)
        if key in self.vvvv and key == "ab":
            y = np.dot(z.reshape(len(z), -1), self.vvvv[key].T)
        elif key in self.vvvv:
            row, col = np.tril_indices(nk, -1)
            y[:, row, col] = np.dot(z[:, row, col], self.vvvv[key].T)
            y[:, col, row] = -y[:, row, col]
        else:
            blksize = max(1, maxsize // (bk.shape[1] * nl))
            for n, xn in enumerate(z):
                for p0, p1 in lib.prange(0, nk, blksize):
                    w = bk[p0:p1].reshape(-1, nk).dot(xn)
                    y[n, p0:p1] = w.reshape(p1 - p0, -1).dot(bl.reshape(nl, -1).T)
        return y.reshape(x.shape)

    def spin_orbital(self, eris):
        """Fill the attributes of eris, a ccsd._ERIs object, with the spin-orbital arrays"""
        o, v = self.nocc, self.nvir
        eris.nocc, eris.nvir = sum(o), sum(v)
        eris.eocc, eris.evir = np.hstack(self.eocc), np.hstack(self.evir)
        eris.label = np.repeat(np.arange(2), o)
        eris.virtual = [slice(0, v[0]), slice(v[0], sum(v))]
        eris.bvv = self.bvv
        eris.spaces = self.spaces
        for name in ("oooo", "ooov", "oovv", "ovvo", "ovvv", "ovoo"):
            setattr(eris, name, _join(getattr(self, name), name, o, v))
        return eris


def _join(x, name, nocc, nvir):
    ranges = {"o": (slice(0, nocc[0]), slice(nocc[0], None)), "v": (slice(0, nvir[0]), slice(nvir[0], None))}
    size = {"o": sum(nocc), "v": sum(nvir)}
    out = np.zeros([size[c] for c in name], dtype=np.complex128)
    for key in x:
        array, sign = _split(x[key])
        idx = tuple(ranges[c][SPIN.index(s)] for c, s in zip(name, key))
        out[idx] = array if sign == 1 else -array
    return out


def to_spin_orbital(t1, t2):
    """Spin-orbital amplitudes [i,a] and [i,j,a,b], alpha before beta, from the
    blocks t1 = (t1a, t1b) and t2 = (t2aa, t2ab, t2bb)"""
    nocc, nvir = zip(*(x.shape for x in t1))
    out = np.zeros((sum(nocc), sum(nvir)), dtype=np.complex128)
    out[:nocc[0], :nvir[0]] = t1[0]
    out[nocc[0]:, nvir[0]:] = t1[1]
    return out, _join(antisymmetric(*t2), "oovv", nocc, nvir)


def to_spin_blocks(t1, t2, nocc, nvir, tol=1e-9):
    """The inverse of to_spin_orbital; nocc and nvir are pairs (alpha, beta)"""
    o = slice(0, nocc[0]), slice(nocc[0], None)
    v = slice(0, nvir[0]), slice(nvir[0], None)
    b1 = tuple(t1[o[s], v[s]].copy() for s in (0, 1))
    b2 = tuple(t2[o[s], o[t], v[s], v[t]].copy() for s, t in ((0, 0), (0, 1), (1, 1)))
    r1, r2 = to_spin_orbital(b1, b2)
    if r1.shape != t1.shape or r2.shape != t2.shape:
        raise ValueError("The amplitudes do not have these numbers of orbitals")
    if max(abs(r1 - t1).max(initial=0), abs(r2 - t2).max(initial=0)) > tol:
        raise ValueError("The amplitudes are not antisymmetric or do not conserve the spin")
    return b1, b2


def initial_amps(eris):
    """MP2 amplitudes"""
    t1 = tuple(np.zeros((o, v), dtype=np.complex128) for o, v in zip(eris.nocc, eris.nvir))
    return t1, _divide(eris, [eris.oovv[key].conj() for key in PAIRS])


def _divide(eris, r2):
    d1 = [eo[:, None] - ev for eo, ev in zip(eris.eocc, eris.evir)]
    return tuple(x / (d1[s][:, None, :, None] + d1[t][:, None]) for x, (s, t) in zip(r2, ((0, 0), (0, 1), (1, 1))))


def pack(t1, t2):
    """One vector with the scalar product of the spin-orbital amplitudes"""
    return np.hstack([t1[0].ravel(), t1[1].ravel(), t2[0].ravel(), 2 * t2[1].ravel(), t2[2].ravel()])


def unpack(vector, nocc, nvir):
    (oa, ob), (va, vb) = nocc, nvir
    shapes = (oa, va), (ob, vb), (oa, oa, va, va), (oa, ob, va, vb), (ob, ob, vb, vb)
    parts = np.split(vector, np.cumsum([int(np.prod(s)) for s in shapes])[:-1])
    t1a, t1b, t2aa, t2ab, t2bb = (x.reshape(s) for x, s in zip(parts, shapes))
    return (t1a, t1b), (t2aa, .5 * t2ab, t2bb)


def energy(eris, t1, t2):
    oovv = eris.oovv
    e = .25 * (lib.einsum("ijab,ijab->", oovv["aa"], t2[0]) + lib.einsum("ijab,ijab->", oovv["bb"], t2[2]))
    e += lib.einsum("ijab,ijab->", oovv["ab"], t2[1])
    for s, x in zip("ab", t1):
        e += .5 * lib.einsum("jb,jb->", lib.einsum("ijab,ia->jb", oovv[s + s], x), x)
    return e + lib.einsum("jb,jb->", lib.einsum("ijab,ia->jb", oovv["ab"], t1[0]), t1[1])


def update_amps(eris, t1, t2):
    """One iteration, the same terms in the same order as in ccsd.update_amps"""
    ooov, oovv, ovvv, ovvo = eris.ooov, eris.oovv, eris.ovvv, eris.ovvo
    one = ("aa", "bb")
    t1 = dict(zip(one, t1))
    t2 = antisymmetric(*t2)
    # <mn||ej> = -<mn||je>
    ooeo = Blocks()
    for key in ALL:
        array, sign = _split(ooov[key[:2] + key[3] + key[2]])
        array = array.transpose(0, 1, 3, 2)
        ooeo[key] = array if sign == -1 else _Negative(array)

    def pairs(factor):  # t2 + factor * (t1 t1 - t1 t1)
        out = []
        for key in PAIRS:
            tt = lib.einsum("ia,jb->ijab", t1[key[0] * 2], t1[key[1] * 2])
            if key != "abab":
                tt = tt - tt.transpose(0, 1, 3, 2)
            out.append(t2[key] + factor * tt)
        return antisymmetric(*out)
    taus, tau = pairs(.5), pairs(1)

    fme = contract("nf,mnef->me", t1, oovv, one)
    fae = _add(contract("mf,mafe->ae", t1, ovvv, one), contract("mnaf,mnef->ae", taus, oovv, one, "mn"), -.5)
    fmi = _add(contract("ne,mnie->mi", t1, ooov, one), contract("inef,mnef->mi", taus, oovv, one, "ef"), .5)
    wmnij = _add(Blocks((key, eris.oooo[key]) for key in PAIRS),
                 _perm_ab(contract("je,mnie->mnij", t1, ooov, PAIRS + ("abba",))))
    wmnij = _add(wmnij, contract("ijef,mnef->mnij", tau, oovv, PAIRS, "ef"), .5)
    wmnij = antisymmetric(*(wmnij[key] for key in PAIRS))
    half = Blocks()  # t_jn^fb / 2 + t_j^f t_n^b
    for key in ALL:
        half[key] = .5 * block(t2, key)
        if key[0] == key[2]:
            half[key] = half[key] + lib.einsum("jf,nb->jnfb", t1[key[0] * 2], t1[key[1] * 2])
    wmbej = Blocks((key, block(ovvo, key)) for key in ALL)
    wmbej = _add(wmbej, contract("jf,mbef->mbej", t1, ovvv, ALL))
    wmbej = _add(wmbej, contract("nb,mnej->mbej", t1, ooeo, ALL), -1)
    wmbej = _add(wmbej, contract("jnfb,mnef->mbej", half, oovv, ALL), -1)

    r1 = _add(contract("ie,ae->ia", t1, fae, one), contract("ma,mi->ia", t1, fmi, one), -1)
    r1 = _add(r1, contract("imae,me->ia", t2, fme, one))
    r1 = _add(r1, contract("nf,nafi->ia", t1, ovvo, one))
    r1 = _add(r1, contract("imef,maef->ia", t2, ovvv, one, "ef"), -.5)
    r1 = _add(r1, contract("mnae,nmei->ia", t2, ooeo, one, "mn"), -.5)

    r2 = Blocks((key, oovv[key].conj()) for key in PAIRS)
    for key in PAIRS:
        if key == "abab":
            r2[key] += eris.ladder(tau[key], "ab")
        else:
            i, j = np.tril_indices(tau[key].shape[0], -1)
            x = eris.ladder(tau[key][i, j], key[:2])
            r2[key][i, j] += x
            r2[key][j, i] -= x
    r2 = _add(r2, contract("mnab,mnij->ijab", tau, wmnij, PAIRS, "mn"), .5)
    f = _add(fae, contract("mb,me->be", t1, fme, one), -.5)
    r2 = _add(r2, _perm_ab(contract("ijae,be->ijab", t2, f, PAIRS + ("abba",))))
    f = _add(fmi, contract("je,me->mj", t1, fme, one), .5)
    r2 = _add(r2, _perm_ij(contract("imab,mj->ijab", t2, f, PAIRS + ("baab",))), -1)
    z = contract("mafe,ijef->maij", ovvv, tau, ALL, "ef")
    r2 = _add(r2, _perm_ab(contract("mb,maij->ijab", t1, z, PAIRS + ("abba",))), -.5)
    ring = contract("imae,mbej->ijab", t2, wmbej, ALL)
    x = contract("ie,mbej->mbij", t1, ovvo, ALL)
    ring = _add(ring, contract("mbij,ma->ijab", x, t1, ALL), -1)
    r2 = _add(r2, _perm_ij_ab(ring))
    vvvo = Blocks()  # sum_e t_i^e <ab||ej> = sum_e t_i^e <je||ba>^*
    for key in ("aaaa", "bbbb", "abab", "baab"):
        array, sign = _split(ovvv[key[1] + key[0] + key[3] + key[2]])  # [j,e,b,a]
        vvvo[key] = sign * lib.einsum("ie,jeba->ijab", t1[key[0] * 2], array.conj())
    r2 = _add(r2, _perm_ij(vvvo))
    r2 = _add(r2, _perm_ab(contract("ma,mbij->ijab", t1, eris.ovoo, PAIRS + ("abba",))), -1)

    new1 = tuple(r1[s + s] / (eo[:, None] - ev) for s, eo, ev in zip(SPIN, eris.eocc, eris.evir))
    return new1, _divide(eris, [r2[key] for key in PAIRS])


def triples_energy(eris, t1, t2):
    """The (T) correction, for one triple of electrons at a time. Only the triples
    that conserve the spin contribute."""
    oovv = eris.oovv
    # the complex conjugate of the connected triples is calculated. Then the
    # small arrays are conjugated and not the integrals <mb||ef>
    t2c = antisymmetric(*(x.conj() for x in t2))
    ovooc = Blocks()
    for key in ALL:
        x, sign = _split(eris.ovoo[key])
        ovooc[key] = x.conj() if sign == 1 else _Negative(x.conj())
    label = np.repeat(np.arange(2), eris.nocc)
    index = np.hstack([np.arange(n) for n in eris.nocc])

    def add_product(out, sign, x, y):  # out[a,b,c] += sign * sum_e x[e,a] y[e,b,c]
        if y.strides[1] < y.strides[2]:
            y, out = y.transpose(0, 2, 1), out.transpose(0, 2, 1)
        z = np.tensordot(x, y, (0, 0))
        if sign == 1:
            out += z
        else:
            out -= z

    def connected(out, sign, p, q, r, key):  # [a,b,c] before P(a/bc)
        (kp, kq, kr), (ka, kb, kc) = (SPIN[label[x]] for x in (p, q, r)), key
        p, q, r = index[[p, q, r]]
        for e in SPIN:  # sum_e t_qr^ae <bc||ei> - sum_m t_pm^bc <ma||qr>
            if kq + kr + e + ka in t2c and kp + e + kb + kc in eris.ovvv:
                x, sx = _split(t2c[kq + kr + e + ka])
                y, sy = _split(eris.ovvv[kp + e + kb + kc])
                # t_qr^ae <pe||cb>^* = t_qr^ea <pe||bc>^*
                add_product(out, sign * sx * sy, x[q, r], y[p])
            if e + ka + kq + kr in ovooc and kp + e + kb + kc in t2c:
                x, sx = _split(ovooc[e + ka + kq + kr])
                y, sy = _split(t2c[kp + e + kb + kc])
                add_product(out, -sign * sx * sy, x[:, :, q, r], y[p])

    def disconnected(out, sign, p, q, r, key):
        (kp, kq, kr), (ka, kb, kc) = (SPIN[label[x]] for x in (p, q, r)), key
        if kp == ka and kq + kr + kb + kc in oovv:
            x, sx = _split(oovv[kq + kr + kb + kc])
            out += sign * sx * np.multiply.outer(t1[label[p]][index[p]], x[index[q], index[r]].conj())

    et = 0.
    for i, j, k in itertools.combinations(range(label.size), 3):
        key = "".join(SPIN[label[x]] for x in (i, j, k))
        ea, eb, ec = (eris.evir[SPIN.index(s)] for s in key)
        x = np.zeros((ea.size, eb.size, ec.size), dtype=np.complex128)
        y = np.zeros_like(x)
        for triple, sign in (((i, j, k), 1), ((j, i, k), -1), ((k, j, i), -1)):
            for order in ((0, 1, 2), (1, 0, 2), (2, 1, 0)):  # P(a/bc)
                s = sign if order == (0, 1, 2) else -sign
                spins = "".join(key[n] for n in order)
                connected(x.transpose(order), s, *triple, spins)
                disconnected(y.transpose(order), s, *triple, spins)
        e = sum(eris.eocc[label[z]][index[z]] for z in (i, j, k))
        z = x / (e - ea[:, None, None] - eb[:, None] - ec)
        term = np.vdot(x, z) + np.dot(z.ravel(), y.ravel()).conj()
        et += term / (6 if key in ("aaa", "bbb") else 2)
    return et
