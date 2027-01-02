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

"""Density fitting with London orbitals: complex 3-index integrals, real auxiliary basis"""

import ctypes
import pickle
import numpy as np
import scipy.linalg
from scipy.linalg.lapack import zpstrf
from pyscf import __config__, gto, lib
from pyscf.df import addons
from pyscf.lib import logger
from pyscf.london import int1e, int3c

libri = lib.load_library("libri")

BLOCK_MEMORY = 300  # MB, integrals that are evaluated at a time


def mol_settings(mol):
    """The atoms and basis functions of mol by value. mol.set_geom_ and mol.build
    modify the object in place, its identity does not tell."""
    return (mol._atm.tobytes(), mol._bas.tobytes(), mol._env[gto.PTR_ENV_START:].tobytes(),
            bool(mol.cart))


def _free_memory():
    """Memory in MB that new arrays can use without swapping, infinity if unknown"""
    try:
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) * 1.024e-3 for x in f if x.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError):
        return float("inf")


def large_auxbasis(mol, beta=1.8):
    """Even-tempered auxiliary basis, the default with London orbitals

    It holds the products of two basis functions of the same atom, up to the sum of their
    angular momenta. Products of functions of two atoms are only approximated.
    Atoms whose orbital basis has no polarization functions get higher angular momenta in
    addition, as if it had them.

    Largest errors of Hartree-Fock total energies of OH, CH2, H2O and H3 in millihartree,
    in a field of 0.2 and 1 au that is not along a symmetry axis, against sets with
    further functions between the atoms (H3 not for the triple-zeta sets at 0.2 au):

        orbital basis      "small"          large_auxbasis(mol)
                           0.2     1        0.2     1 au
        sto-3g, 6-31g      7.4              0.003
        cc-pvdz            0.05    0.1      0.02    0.1
        cc-pvtz            0.004   0.04     0.003   0.005
        aug-cc-pvtz        0.005   0.05     0.000   0.001

    The errors of cc-pvdz come from products of functions of two atoms. More functions at
    the atoms do not reduce them much; they are far below the error of this orbital basis.

    Args:
        beta : ratio of successive exponents. A smaller value gives a larger set.

    Returns:
        basis functions for every kind of atom of mol, to be used as auxbasis
    """
    out = {}
    for i in range(mol.natm):
        symbol = mol.atom_symbol(i)  # with the label, if there is one
        if symbol in out:
            continue
        shells = {}  # angular momentum: smallest and largest exponent
        for b in mol.atom_shell_ids(i):
            e = np.append(mol.bas_exp(b), shells.get(mol.bas_angular(b), ()))
            shells[mol.bas_angular(b)] = (e.min(), e.max())
        if not shells:
            continue
        lmax = max(shells)
        aux = out[symbol] = []
        for l in range(min(2 * lmax, int3c.LMAX_AUX) + 1):
            pairs = [(a, b) for la, a in shells.items() for lb, b in shells.items()
                     if abs(la - lb) <= l <= la + lb]
            low = min(a[0] + b[0] for a, b in pairs)
            high = max(2 * (a[1] * b[1])**.5 for a, b in pairs)
            n = int(np.ceil(np.log(high / low) / np.log(beta))) + 1
            aux += [[l, [low * beta**k, 1.]] for k in range(max(n, 1))]
        # products of functions of two atoms need more, if there are no polarization functions
        polarized = 1 if gto.charge(gto.mole._std_symbol_without_ghost(symbol)) <= 2 else 2
        low = min(low, .2)
        n = int(np.ceil(np.log(4 / low) / np.log(beta))) + 1
        aux += [[l, [low * beta**k, 1.]] for l in range(2 * lmax + 1, 2 * polarized + 1)
                for k in range(n)]
    return out


class LondonDF(lib.StreamObject):
    """
    _cderi[P,ij] = sum_Q (w_i^* w_j | Q) L^{-1}_{PQ} for i >= j, complex, in memory

    The integrals are always kept in memory: a warning if they need more than
    max_memory, MemoryError if they need more than the computer has free. They are
    evaluated again when the molecule, the field, the gauge origin or the auxiliary
    basis has changed.

    Attributes:
        auxbasis : auxiliary basis
            None or "large" (default): large_auxbasis(mol)
            "small": the default of pyscf.df, df.make_auxbasis(mol), with half to a third of
                the functions and larger errors, see large_auxbasis
            another name or a dictionary: as in pyscf.df
        metric_decomposition : how the metric (P|Q) of the auxiliary basis is
            inverted. "eig" (default): eigenvalues below linear_dep_threshold
            are left out. "cholesky": Cholesky factor, an error if the metric
            is not numerically positive definite. The route never depends on
            whether the other one fails: that would change from geometry to
            geometry for a nearly redundant auxiliary basis, and the energy
            would jump.
        linear_dep_threshold : smallest eigenvalue that is kept by "eig"
    """
    _keys = {"mol", "B", "origin", "auxbasis", "auxmol", "blockdim",
             "metric_decomposition", "linear_dep_threshold"}
    metric_decomposition = getattr(__config__, "london_df_metric_decomposition", "eig")
    linear_dep_threshold = getattr(__config__, "london_df_linear_dep_threshold", 1e-10)

    def __init__(self, mol, B, origin=(0, 0, 0), auxbasis=None):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory
        self.B = int1e.real_vector(B, "B")
        self.origin = int1e.real_vector(origin, "origin")
        self.auxbasis = auxbasis
        self.auxmol = None
        self.blockdim = 240
        self._cderi = None
        self._metric = None
        self._built_for = None

    def _kind(self):
        """"large", "small" or None, if another auxiliary basis is given"""
        if self.auxbasis is None:
            return "large"
        if isinstance(self.auxbasis, str) and self.auxbasis.lower() in ("large", "small"):
            return self.auxbasis.lower()
        return None

    def make_auxmol(self):
        """Mole object with the auxiliary functions"""
        mol, kind = self.mol, self._kind()
        aux = large_auxbasis(mol) if kind == "large" else None if kind == "small" else self.auxbasis
        auxmol = addons.make_auxmol(mol, aux)
        if auxmol.cart:
            auxmol = auxmol.copy(deep=False)
            auxmol.cart = False
        return auxmol

    def _settings(self):
        """Everything the integrals depend on, by value"""
        mol = self.mol
        # the large set follows from the basis functions, the small one from the name of
        # the orbital basis as well
        kind = self._kind()
        aux = {"large": None, "small": mol.basis}.get(kind, self.auxbasis)
        return (mol_settings(mol), np.asarray(self.B).tolist(),
                np.asarray(self.origin).tolist(), kind, pickle.dumps(aux),
                self.metric_decomposition, self.linear_dep_threshold)

    def _check_operator(self):
        if self.mol.omega != 0:
            raise NotImplementedError("Range-separated Coulomb operator (mol.omega) with "
                                      "London orbitals")

    def _check_memory(self, need):
        """need: memory in MB for the integrals, during build()"""
        small = ("" if self._kind() != "large" else " density_fit(\"small\") needs less memory, "
                 "with larger errors.")
        free = _free_memory()
        if need > free:
            raise MemoryError("London DF needs about %.0f MB, this computer has %.0f MB free.%s"
                              % (need, free, small))
        if need + lib.current_memory()[0] > self.max_memory:
            logger.warn(self, "London DF needs about %.0f MB, max_memory is %.0f MB.%s",
                        need, self.max_memory, small)

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.auxmol = None
        self._cderi = None
        self._metric = None
        return self

    def build(self):
        self._check_operator()
        if self.metric_decomposition not in ("eig", "cholesky"):
            raise ValueError("metric_decomposition must be 'eig' or 'cholesky', not %r"
                             % (self.metric_decomposition,))
        t0 = (logger.process_clock(), logger.perf_counter())
        log = logger.new_logger(self)
        mol = self.mol
        self._cderi = self._metric = None
        auxmol = self.auxmol = self.make_auxmol()
        npair = mol.nao * (mol.nao + 1) // 2
        mem = npair * auxmol.nao * 16e-6
        log.info("London DF: naux = %d, integrals take %.0f MB", auxmol.nao, mem)
        block = max(BLOCK_MEMORY, mem / 8)
        self._check_memory(mem + 2 * min(block, mem))
        j2c = auxmol.intor("int2c2e", hermi=1)
        if self.metric_decomposition == "eig":
            w, v = scipy.linalg.eigh(j2c)
            keep = w > self.linear_dep_threshold
            log.debug("London DF: metric eigenvalues %.3g to %.3g, %d of %d left out",
                      w[0], w[-1], w.size - np.count_nonzero(keep), w.size)
            # x^T x is the inverse of the metric. Any rotation of the rows gives the same
            # energies; the one that makes x upper triangular saves half of the products
            rot, x = scipy.linalg.qr((v[:, keep] / np.sqrt(w[keep])).T, mode="economic")
            left_out = np.zeros((np.count_nonzero(~keep), npair), dtype=np.complex128)
            self._metric = (x, w[keep], v[:, ~keep], w[~keep], left_out, rot)
        else:
            try:
                low = scipy.linalg.cholesky(j2c, lower=True)
            except scipy.linalg.LinAlgError as err:
                raise RuntimeError("The auxiliary basis is numerically redundant, use "
                                   "metric_decomposition = 'eig'") from err
            x = scipy.linalg.solve_triangular(low, np.eye(len(low)), lower=True)
            self._metric = (x, None, None, None, None, None)
        # cderi = x.dot(integrals), for a part of the auxiliary functions at a time
        cderi = np.zeros((len(x), npair), dtype=np.complex128)
        out = [(x, cderi)]
        upper = self.metric_decomposition == "eig"
        if upper and len(left_out):
            out.append((v[:, ~keep].T, left_out))
        loc = auxmol.ao_loc_nr()
        part = auxmol.copy(deep=False)
        s0 = 0
        while s0 < auxmol.nbas:
            s1 = max(s0 + 1, np.searchsorted(loc, loc[s0] + block / (npair * 16e-6), "right") - 1)
            part._bas = auxmol._bas[s0:s1]
            ints = int3c.int3c2e(mol, part, self.B, self.origin)
            # real operations act on the real and imaginary parts independently
            ints = np.asarray(ints.T, order="C").view(np.float64)
            for y, z in out:
                y = y[:, loc[s0]:loc[s1]]
                if z is cderi:  # only the rows that are not zero
                    rows = slice(0, loc[s1]) if upper else slice(loc[s0], None)
                    y, z = y[rows], z[rows]
                lib.ddot(np.asarray(y, order="C"), ints, 1, z.view(np.float64), 1)
            s0 = s1
        self._cderi = cderi
        self._built_for = self._settings()
        log.timer("London DF integrals", *t0)
        return self

    def get_naoaux(self):
        self._check_operator()
        if self._cderi is None or self._built_for != self._settings():
            self.build()
        return self._cderi.shape[0]

    def metric(self):
        """What the derivatives of the energy need in addition to the integrals:
        the matrix x in _cderi = x.dot(integrals), and for metric_decomposition
        = "eig" the eigenvalues kept, the eigenvectors and eigenvalues left
        out, the integrals in the eigenvectors left out, and the rotation rot in
        rot.dot(x) = (eigenvectors kept / sqrt(eigenvalues)).T"""
        self.get_naoaux()
        return self._metric

    def loop(self, blksize=None):
        """Iterate over blocks (P|ij) of shape (nblk,nao,nao)"""
        if blksize is None:
            blksize = self.blockdim
        for p0, p1 in lib.prange(0, self.get_naoaux(), blksize):
            yield lib.unpack_tril(self._cderi[p0:p1], lib.HERMITIAN)

    def get_jk(self, dm, hermi=0, with_j=True, with_k=True):
        """
        J and K for one or several density matrices of dimension nao, or
        2*nao (two-component: J contains the spin-traced density).

        J_ij = sum (ij|kl) D_lk,  K_ij = sum (il|kj) D_lk

        hermi=1 states that the matrices are Hermitian; an anti-Hermitian part
        is then ignored.
        """
        dm = np.asarray(dm)
        nao = self.mol.nao
        n = dm.shape[-1]
        assert n in (nao, nao*2)
        dms = dm.reshape(-1, n, n)
        # K is evaluated with orbitals of Hermitian matrices
        parts = []
        for i, d in enumerate(dms):
            dh = d.conj().T
            if hermi == 1 or abs(d - dh).max() < 1e-13 * max(1, abs(d).max()):
                parts.append((i, 1, (d + dh) * .5))
            else:
                parts.append((i, 1, (d + dh) * .5))
                parts.append((i, 1j, (d - dh) * -.5j))
        self.get_naoaux()
        vj = np.zeros((len(dms), nao, nao), dtype=np.complex128)
        vk = np.zeros((len(dms), n, n), dtype=np.complex128) if with_k else None
        if with_j:
            js = self._coulomb([d if n == nao else d[:nao, :nao] + d[nao:, nao:]
                                for _, _, d in parts])
            for (i, fac, _), v in zip(parts, js):
                vj[i] += fac * v
        if with_k:
            for i, fac, d in parts:
                vk[i] += fac * self._exchange(d)
        if with_j:
            if n != nao:
                vj2 = np.zeros((len(dms), n, n), dtype=np.complex128)
                vj2[:, :nao, :nao] = vj2[:, nao:, nao:] = vj
                vj = vj2
            vj = vj.reshape(dm.shape)
        else:
            vj = None
        if with_k:
            vk = vk.reshape(dm.shape)
        return vj, vk

    def _coulomb(self, dms):
        """J of Hermitian density matrices, from real operations with the packed integrals"""
        cderi = self._cderi.view(np.float64)
        nao = self.mol.nao
        vj = np.zeros((len(dms), nao, nao), dtype=np.complex128)
        idx = [i for i, d in enumerate(dms) if d.any()]
        if idx:
            d = lib.pack_tril(np.array([dms[i] for i in idx], dtype=np.complex128)) * 2
            d[:, np.arange(nao) * np.arange(3, nao + 3) // 2] *= .5
            rho = lib.ddot(cderi, d.view(np.float64).T)
            v = lib.ddot(rho.T, cderi).view(np.complex128)
            vj[idx] = lib.unpack_tril(v, lib.HERMITIAN)
        return vj

    def _exchange(self, dm):
        """K of a Hermitian density matrix"""
        nao = self.mol.nao
        n = len(dm)
        vk = np.zeros((n, n), dtype=np.complex128)
        for sign, orb in _density_orbitals(dm):
            orb = np.array([orb[s:s+nao].conj().T for s in range(0, n, nao)],
                           dtype=np.complex128, order="C")
            libri.RIlondon_k(vk.ctypes.data_as(ctypes.c_void_p),
                             self._cderi.ctypes.data_as(ctypes.c_void_p),
                             orb.ctypes.data_as(ctypes.c_void_p), ctypes.c_double(sign),
                             *map(ctypes.c_int, (len(self._cderi), nao, orb.shape[1], len(orb))))
        return np.triu(vk) + np.triu(vk, 1).conj().T


def _density_orbitals(dm):
    """Pairs of a sign and orbitals c with dm = sum_pairs sign * c.dot(c.conj().T)"""
    # The density of occupied orbitals has a low rank: a few columns of a Cholesky
    # decomposition are enough, which takes much less time than the eigenvectors
    low, piv, rank = zpstrf(dm, lower=1)[:3]
    c = np.zeros((len(dm), rank), dtype=np.complex128)
    c[piv - 1] = np.tril(low[:, :rank])
    if abs(c.dot(c.conj().T) - dm).max() <= 1e-13 * abs(dm).max():
        return [(1, c)] if rank > 0 else []
    e, c = scipy.linalg.eigh(dm)
    out = []
    for sign in (1, -1):
        idx = sign * e > 1e-14 * abs(e).max()
        if idx.any():
            out.append((sign, c[:, idx] * np.sqrt(abs(e[idx]))))
    return out
