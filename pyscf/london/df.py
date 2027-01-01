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

import pickle
import numpy as np
import scipy.linalg
from pyscf import __config__, gto, lib
from pyscf.df import addons
from pyscf.lib import logger
from pyscf.london import int1e, int3c


def mol_settings(mol):
    """The atoms and basis functions of mol by value. mol.set_geom_ and mol.build
    modify the object in place, its identity does not tell."""
    return (mol._atm.tobytes(), mol._bas.tobytes(), mol._env[gto.PTR_ENV_START:].tobytes(),
            bool(mol.cart))


class LondonDF(lib.StreamObject):
    """
    _cderi[P,ij] = sum_Q (w_i^* w_j | Q) L^{-1}_{PQ} for i >= j, complex, in memory

    The integrals are always kept in memory, also if they need more than
    max_memory. They are evaluated again when the molecule, the field, the
    gauge origin or the auxiliary basis has changed.

    Attributes:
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

    def _settings(self):
        """Everything the integrals depend on, by value"""
        mol = self.mol
        # without auxbasis the name of the orbital basis selects the auxiliary basis
        aux = mol.basis if self.auxbasis is None else self.auxbasis
        return (mol_settings(mol), np.asarray(self.B).tolist(),
                np.asarray(self.origin).tolist(), self.auxbasis is None, pickle.dumps(aux),
                self.metric_decomposition, self.linear_dep_threshold)

    def _check_operator(self):
        if self.mol.omega != 0:
            raise NotImplementedError("Range-separated Coulomb operator (mol.omega) with "
                                      "London orbitals")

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
        auxmol = self.auxmol = addons.make_auxmol(mol, self.auxbasis)
        if auxmol.cart:
            auxmol = self.auxmol = auxmol.copy(deep=False)
            auxmol.cart = False
        nao_pair = mol.nao * (mol.nao + 1) // 2
        mem = nao_pair * auxmol.nao * 16e-6
        log.info("London DF: naux = %d, integrals take %.0f MB", auxmol.nao, mem)
        if mem * 3 + lib.current_memory()[0] > self.max_memory:
            log.warn("London DF needs about %.0f MB, max_memory is %.0f MB",
                     mem * 3, self.max_memory)
        ints = int3c.int3c2e(mol, auxmol, self.B, self.origin)
        t1 = log.timer("London int3c2e", *t0)
        ints = np.asarray(ints.T, order="C")
        # real operations act on the real and imaginary parts independently
        buf = ints.view(np.float64)
        j2c = auxmol.intor("int2c2e", hermi=1)
        if self.metric_decomposition == "eig":
            w, v = scipy.linalg.eigh(j2c)
            keep = w > self.linear_dep_threshold
            log.debug("London DF: metric eigenvalues %.3g to %.3g, %d of %d left out",
                      w[0], w[-1], w.size - np.count_nonzero(keep), w.size)
            left_out = v[:, ~keep].T.dot(buf).view(np.complex128)
            x = (v[:, keep] / np.sqrt(w[keep])).T
            buf = x.dot(buf)
            self._metric = (x, w[keep], v[:, ~keep], w[~keep], left_out)
        else:
            try:
                low = scipy.linalg.cholesky(j2c, lower=True)
            except scipy.linalg.LinAlgError as err:
                raise RuntimeError("The auxiliary basis is numerically redundant, use "
                                   "metric_decomposition = 'eig'") from err
            buf = scipy.linalg.solve_triangular(low, buf, lower=True,
                                                overwrite_b=True, check_finite=False)
            x = scipy.linalg.solve_triangular(low, np.eye(len(low)), lower=True)
            self._metric = (x, None, None, None, None)
        self._cderi = np.asarray(buf, order="C").view(np.complex128)
        self._built_for = self._settings()
        log.timer("London cderi", *t1)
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
        out, and the integrals in the eigenvectors left out"""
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
        # K is evaluated with the natural orbitals of Hermitian matrices
        parts = []
        for i, d in enumerate(dms):
            dh = d.conj().T
            if hermi == 1 or abs(d - dh).max() < 1e-13 * max(1, abs(d).max()):
                parts.append((i, 1, (d + dh) * .5))
            else:
                parts.append((i, 1, (d + dh) * .5))
                parts.append((i, 1j, (d - dh) * -.5j))
        orbs = []
        rho_dm = []
        for _, _, d in parts:
            rho_dm.append(d if n == nao else d[:nao, :nao] + d[nao:, nao:])
            if with_k:
                e, c = scipy.linalg.eigh(d)
                idx = abs(e) > 1e-14 * max(abs(e).max(), 1e-300)
                orbs.append((e[idx], c[:, idx]))

        vj = np.zeros((len(dms), nao, nao), dtype=np.complex128)
        vk = np.zeros((len(dms), n, n), dtype=np.complex128) if with_k else None
        for b in self.loop():
            nblk = b.shape[0]
            bflat = b.reshape(nblk, nao*nao)
            for ip, (i, fac, _) in enumerate(parts):
                if with_j:
                    rho = bflat.dot(rho_dm[ip].T.ravel())
                    vj[i] += fac * rho.dot(bflat).reshape(nao, nao)
                if with_k:
                    e, c = orbs[ip]
                    x = [b.reshape(-1, nao).dot(c[s:s+nao]).reshape(nblk, nao, -1)
                         .transpose(1, 0, 2).reshape(nao, -1) for s in range(0, n, nao)]
                    w = np.tile(e, nblk)
                    for s, xs in enumerate(x):
                        xw = xs * w
                        for t, xt in enumerate(x):
                            vk[i, s*nao:(s+1)*nao, t*nao:(t+1)*nao] += \
                                    fac * xw.dot(xt.conj().T)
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
