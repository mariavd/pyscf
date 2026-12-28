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


"""Electron density and current density in a finite magnetic field"""

import os
import re
import numpy as np
from pyscf import lib
from pyscf.london.dft import eval_ao
from pyscf.london.scf import spin_frame

BLKSIZE = 8000


def eval_rho_j(mol, dm, coords, B, origin=(0, 0, 0)):
    """Electron density and orbital current density at given points

    j = -(Re psi* p psi + A rho), the current of electrons (charge -1), summed
    over the occupied orbitals. The current of the spin magnetization, the curl
    of the spin density, is not included; see eval_spin_j.

    Args:
        dm : density matrix of a calculation with London orbitals and the same
            B and origin, (nao,nao), (2,nao,nao) or (2*nao,2*nao). Fractional
            occupation numbers are allowed.

    Returns:
        rho (ngrids), j (3,ngrids) in atomic units
    """
    nao = mol.nao
    dm = np.asarray(dm)
    if dm.shape == (2, nao, nao):
        dm = dm[0] + dm[1]
    if dm.shape == (nao*2, nao*2):
        dm = dm[:nao, :nao] + dm[nao:, nao:]
    if dm.shape != (nao, nao):
        raise ValueError("Density matrix of shape %s for %d orbitals" % (dm.shape, nao))
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    B = np.asarray(B, dtype=float)
    a = .5 * np.cross(B, coords - np.asarray(origin, dtype=float))
    rho = np.empty(len(coords))
    j = np.empty((3, len(coords)))
    for p0, p1 in lib.prange(0, len(coords), BLKSIZE):
        ao = eval_ao(mol, coords[p0:p1], B, origin, deriv=1)
        # sum_mu D_mu,nu w_mu
        c = ao[0].dot(dm).conj()
        rho[p0:p1] = np.einsum("gi,gi->g", c, ao[0]).real
        for x in range(3):
            # Re(-i psi* grad psi) = Im(psi* grad psi)
            j[x, p0:p1] = -np.einsum("gi,gi->g", c, ao[x+1]).imag
            j[x, p0:p1] -= a[p0:p1, x] * rho[p0:p1]
    return rho, j


def eval_spin_j(mol, dm, coords, B, origin=(0, 0, 0)):
    """Spin density and the current of the spin magnetization at given points

    s = psi^+ sigma psi, twice the density of the spin angular momentum, and
    j = -1/2 curl s for electrons (charge -1, g = 2). The total current is the
    sum of this current and the orbital current of eval_rho_j.

    Args:
        dm : density matrix of a two-component calculation with London orbitals
            and the same B and origin, (2*nao,2*nao), or of an unrestricted
            one, (2,nao,nao)

    Returns:
        s (3,ngrids), j (3,ngrids) in atomic units
    """
    nao = mol.nao
    dm = np.asarray(dm)
    if dm.shape == (2, nao, nao):
        u = spin_frame(B)
        dm = sum(np.kron(np.outer(u[:, i], u[:, i].conj()), dm[i]) for i in (0, 1))
    if dm.shape != (nao*2, nao*2):
        raise ValueError("Two-component density matrix required")
    aa, ab, ba, bb = dm[:nao, :nao], dm[:nao, nao:], dm[nao:, :nao], dm[nao:, nao:]
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    s = np.empty((3, len(coords)))
    j = np.zeros((3, len(coords)))
    for p0, p1 in lib.prange(0, len(coords), BLKSIZE):
        ao = eval_ao(mol, coords[p0:p1], B, origin, deriv=1)
        for k, p in enumerate((ab + ba, 1j*(ab - ba), aa - bb)):
            c = ao[0].conj().dot(p.T)
            s[k, p0:p1] = np.einsum("gi,gi->g", c, ao[0]).real
            ds = [2 * np.einsum("gi,gi->g", c, ao[m+1]).real for m in range(3)]
            # (curl s)_x = d_y s_z - d_z s_y
            j[(k+1) % 3, p0:p1] -= .5 * ds[(k+2) % 3]
            j[(k+2) % 3, p0:p1] += .5 * ds[(k+1) % 3]
    return s, j


# Turbomole orders real spherical functions as m = 0, 1, -1, 2, -2, ...
# (d: 0, 1, -1, -2, 2). Position of each of them in a PySCF shell, and sign.
_TM_ORDER = {
    0: ([0], [1]),
    1: ([0, 1, 2], [1, 1, 1]),
    2: ([2, 3, 1, 0, 4], [1, 1, 1, 1, 1]),
    3: ([3, 4, 2, 1, 5, 6, 0], [1, 1, 1, 1, 1, 1, -1]),
}


def _read_spinor(filename, nao):
    """Numbers of the spinors in the file, and their coefficients (2*nao,n)"""
    index, vectors = [], []
    with open(filename) as f:
        for line in f:
            if line[0] in "#$":
                continue
            if "eigenvalue" in line:
                m = re.match(r"\s*(\d+)\s+(\S+)\s+eigenvalue.*nsaos\s*=\s*(\d+)", line)
                if m is None:
                    raise ValueError("%s: cannot read the line %r" % (filename, line))
                if int(m.group(3)) != nao * 2:
                    raise ValueError("%s: nsaos = %s for 2 x %d basis functions"
                                     % (filename, m.group(3), nao))
                index.append((int(m.group(1)), m.group(2)))
                vectors.append([])
                continue
            line = line.rstrip()
            vectors[-1].extend(float(line[i:i+20].replace("D", "E"))
                               for i in range(0, len(line), 20))
    if not vectors:
        raise ValueError("%s: no spinors" % filename)
    if len(set(index)) != len(index):
        raise ValueError("%s: a spinor appears twice" % filename)
    for i, v in zip(index, vectors):
        if len(v) != nao * 2 or not np.isfinite(v).all():
            raise ValueError("%s: spinor %d has %d coefficients for %d basis functions, or some "
                             "are not finite" % (filename, i[0], len(v), nao))
    return index, np.array(vectors).T


def read_turbomole(rundir, mol):
    """Spinors of a Turbomole calculation in a finite field ($soghf and
    $magnetic field), from the files spinor.r and spinor.i

    Turbomole places the gauge origin at (0,0,0). mol must have the atoms, the
    orientation and the basis set of the Turbomole calculation. Both files must
    contain the same spinors in the same order. The files do not tell which
    spinors are occupied; see $spinor shells in the control file.

    Returns:
        mo_coeff (2*nao,nmo) as in london.GHF with origin=(0,0,0)
    """
    if mol.cart:
        raise ValueError("Turbomole uses spherical basis functions")
    nao = mol.nao
    ir, cr = _read_spinor(os.path.join(rundir, "spinor.r"), nao)
    ii, ci = _read_spinor(os.path.join(rundir, "spinor.i"), nao)
    if ir != ii:
        raise ValueError("spinor.r and spinor.i contain different spinors")
    c = cr - 1j * ci
    index, sign = [], []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l not in _TM_ORDER:
            raise NotImplementedError("Order of functions with l = %d" % l)
        order, sgn = _TM_ORDER[l]
        for _ in range(mol.bas_nctr(ib)):
            index.extend(len(index) + np.array(order))
            sign.extend(sgn)
    out = np.empty_like(c)
    for s in (0, nao):
        out[s + np.array(index)] = c[s:s+nao] * np.array(sign)[:, None]
    return out
