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

"""One-electron integrals over London orbitals"""

import numpy as np
from pyscf import gto
from pyscf.gto.ft_ao import ft_aopair


def real_vector(val, name):
    """val as a new array of 3 real, finite numbers"""
    val = np.array(val)
    if val.shape != (3,):
        raise ValueError("%s must be a vector with 3 components" % name)
    if val.dtype.kind not in "iuf" or not np.isfinite(val).all():
        raise ValueError("The components of %s must be real and finite" % name)
    return val.astype(float)


def atom_phases(mol, B, origin=(0, 0, 0)):
    """A_mu = 1/2 B x (R_mu - O) for each atom, shape (natm,3)"""
    return .5 * np.cross(real_vector(B, "B"), mol.atom_coords() - real_vector(origin, "origin"))


def _pair_ovlp(mol, phases):
    """int chi_i chi_j exp(i (A_i - A_j).r)"""
    aoslices = mol.aoslice_by_atom()
    nao = mol.nao
    s = np.zeros((nao, nao), dtype=np.complex128)
    for i in range(mol.natm):
        ish0, ish1, i0, i1 = aoslices[i]
        for j in range(i+1):
            jsh0, jsh1, j0, j1 = aoslices[j]
            if i0 == i1 or j0 == j1:
                continue
            # ft_aopair has the kernel exp(-i G.r)
            sij = ft_aopair(mol, (phases[j] - phases[i])[None],
                            shls_slice=(ish0, ish1, jsh0, jsh1))
            sij = sij.reshape(i1-i0, j1-j0)
            s[i0:i1, j0:j1] = sij
            if i != j:
                s[j0:j1, i0:i1] = sij.conj().T
    return s


def get_ovlp(mol, B, origin=(0, 0, 0)):
    """<w|w>"""
    return _pair_ovlp(mol, atom_phases(mol, B, origin))


def _cart_powers(l):
    return [(lx, l-lx-lz, lz) for lx in range(l, -1, -1)
            for lz in range(l-lx+1)]


def _monomial_c2s(mol, l):
    """Transformation from x^i y^j z^k to the AO components of a shell"""
    if mol.cart:
        fac = {0: 0.282094791773878143, 1: 0.488602511902919921}.get(l, 1.)
        return np.eye((l+1)*(l+2)//2) * fac
    return gto.mole.cart2sph(l)


class _Expansion:
    """
    AOs and simple operators acting on them, expanded in the monomials
    x^i y^j z^k exp(-a r^2) of an uncontracted Cartesian auxiliary molecule.
    All coordinates are relative to the center of the AO.

    chi : (naux,nao)     the AOs
    d   : (3,naux,nao)   gradient of the AOs
    r   : (3,naux,nao)   (r - R) times the AOs
    rxd : (3,naux,nao)   (r - R) x gradient of the AOs
    """
    def __init__(self, mol):
        shells = {}
        bas = [[] for _ in range(mol.natm)]
        env = list(mol._env)
        c_ptr = []
        for l in range(mol._bas[:, gto.ANG_OF].max() + 2):
            fac = {0: 0.282094791773878143, 1: 0.488602511902919921}.get(l, 1.)
            c_ptr.append(len(env))
            env.append(1. / fac)
        for ib in range(mol.nbas):
            ia, l = mol.bas_atom(ib), mol.bas_angular(ib)
            for e in mol.bas_exp(ib):
                for l1 in (l-1, l, l+1):
                    if l1 >= 0 and (ia, l1, e) not in shells:
                        shells[ia, l1, e] = None
                        bas[ia].append([ia, l1, 1, 1, 0, len(env), c_ptr[l1], 0])
                        env.append(e)
        aux = mol.copy(deep=False)
        aux.cart = True
        aux._bas = np.array([b for x in bas for b in x], dtype=np.int32)
        aux._env = np.array(env)
        aux._built = True
        self.mol = aux
        loc = aux.ao_loc_nr(cart=True)
        for ib in range(aux.nbas):
            key = aux.bas_atom(ib), aux.bas_angular(ib), aux.bas_exp(ib)[0]
            shells[key] = loc[ib]
        index = [{p: n for n, p in enumerate(_cart_powers(l))}
                 for l in range(len(c_ptr))]

        shape = (loc[-1], mol.nao)
        self.chi = np.zeros(shape)
        self.d = np.zeros((3,) + shape)
        self.r = np.zeros((3,) + shape)
        self.rxd = np.zeros((3,) + shape)
        ao_loc = mol.ao_loc
        for ib in range(mol.nbas):
            ia, l = mol.bas_atom(ib), mol.bas_angular(ib)
            c2s = _monomial_c2s(mol, l)
            coeff = mol._libcint_ctr_coeff(ib)
            for ip, e in enumerate(mol.bas_exp(ib)):
                c = np.einsum("c,mk->mck", coeff[ip], c2s)
                c = c.reshape(c2s.shape[0], -1)
                ao = slice(ao_loc[ib], ao_loc[ib+1])

                def add(out, powers, fac, row):
                    if fac != 0:
                        l1 = sum(powers)
                        out[shells[ia, l1, e] + index[l1][powers], ao] += fac*row

                for m, pw in enumerate(_cart_powers(l)):
                    add(self.chi, pw, 1, c[m])
                    for x in range(3):
                        up = tuple(n + (i == x) for i, n in enumerate(pw))
                        dn = tuple(n - (i == x) for i, n in enumerate(pw))
                        add(self.r[x], up, 1, c[m])
                        add(self.d[x], up, -2*e, c[m])
                        add(self.d[x], dn, pw[x], c[m])
                        # r_y d_z - r_z d_y; the exponential does not contribute
                        y, z = (x+1) % 3, (x+2) % 3
                        yz = list(pw)
                        yz[y] += 1
                        yz[z] -= 1
                        add(self.rxd[x], tuple(yz), pw[z], c[m])
                        zy = list(pw)
                        zy[z] += 1
                        zy[y] -= 1
                        add(self.rxd[x], tuple(zy), -pw[y], c[m])


def get_kin(mol, B, origin=(0, 0, 0)):
    """<w| 1/2 (p + A)^2 |w>

    (p + A) w = exp(-i A_mu.r) (p + 1/2 B x (r - R_mu)) chi
    """
    B = np.asarray(B, dtype=float)
    ex = _Expansion(mol)
    s = _pair_ovlp(ex.mol, atom_phases(mol, B, origin))
    t = 0
    for x in range(3):
        y, z = (x+1) % 3, (x+2) % 3
        pi = -1j * ex.d[x] + .5 * (B[y] * ex.r[z] - B[z] * ex.r[y])
        t = t + pi.conj().T.dot(s).dot(pi)
    t *= .5
    return (t + t.conj().T) * .5


def get_angmom(mol, B, origin=(0, 0, 0), center=(0, 0, 0)):
    """<w| (r - center) x p |w>, canonical momentum p, shape (3,nao,nao)"""
    ex = _Expansion(mol)
    phases = atom_phases(mol, B, origin)
    s = _pair_ovlp(ex.mol, phases)
    bra = ex.chi.T.dot(s)
    ao_atm = np.empty(mol.nao, dtype=int)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        ao_atm[p0:p1] = ia
    a = phases[ao_atm]
    rc = (mol.atom_coords() - np.asarray(center, dtype=float))[ao_atm]
    # p w = exp(-i A_mu.r) (p - A_mu) chi
    p = [-1j * ex.d[x] - ex.chi * a[:, x] for x in range(3)]
    out = []
    for x in range(3):
        y, z = (x+1) % 3, (x+2) % 3
        ket = -1j * ex.rxd[x] - (ex.r[y] * a[:, z] - ex.r[z] * a[:, y])
        ket = ket + p[z] * rc[:, y] - p[y] * rc[:, z]
        out.append(bra.dot(ket))
    return np.array(out)
