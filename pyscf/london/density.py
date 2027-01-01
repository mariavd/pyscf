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
One-particle density matrices of correlated methods with London orbitals

Conventions: dm[p,q] = <a_q^+ a_p>, so that an expectation value is Tr(h dm), as
for the density matrices of the SCF methods. The matrices are Hermitian.

The relaxed density matrix makes the Lagrangian

    L = E_corr(C, t) + sum_pq P_pq f_qp

stationary with respect to the orbitals C. With a rotation C_q -> C_q + sum_p
C_p K_pq and the derivative X_pq of the two-electron part of E_corr with respect
to K*_pq, the occupied-virtual block follows from the coupled-perturbed equations

    (e_a - e_i) P_ai + G(P)_ai = -X_ai,    G(P) = J(P) - K(P)

and the block between frozen and correlated occupied orbitals from
(e_c - e_i) P_ci = -X_ci. In a field P_ai is complex, and its real and imaginary
parts are the unknowns, because G(P) contains P and P^*.
"""

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, uhf
from pyscf.london import int1e
from pyscf.london.scf import spin_frame
from pyscf.london.mp2 import reference_spaces, fitting, mo_factors

einsum = lib.einsum


def _jk_matrices(mf, dms):
    """G(P) for density matrices of the spaces"""
    vj, vk = mf._sync_df().get_jk(np.asarray(dms), hermi=1)
    return sum(vj) - vk


def relax(mf, spaces, dm1, x_occ, x_vir, tol=1e-9, max_cycle=60):
    """Add the response of the orbitals to density matrices of the spaces

    Args:
        dm1 : for every space the unrelaxed correlation part in the correlated
            orbitals, without occupied-virtual blocks
        x_occ : X[c,i], frozen and correlated occupied orbitals
        x_vir : X[a,i], i over all occupied orbitals, frozen ones first
    Returns:
        correlation part of the relaxed density matrices, atomic orbitals
    """
    coeff, gaps, p0 = [], [], []
    for s, p, xo in zip(spaces, dm1, x_occ):
        nf, n = s.frozen_energy.size, s.mo_energy.size
        full = np.zeros((nf + n, nf + n), dtype=np.complex128)
        full[nf:, nf:] = p
        if nf and s.nocc:
            d = s.frozen_energy[:, None] - s.mo_energy[:s.nocc]
            if abs(d).min() < 1e-6:
                raise RuntimeError("Frozen and correlated orbitals have the same energy")
            full[:nf, nf:nf+s.nocc] = -xo / d
            full[nf:nf+s.nocc, :nf] = full[:nf, nf:nf+s.nocc].conj().T
        c = np.hstack([s.frozen_coeff, s.mo_coeff])
        e = np.append(s.frozen_energy, s.mo_energy)
        o = nf + s.nocc
        coeff.append((c[:, o:], c[:, :o]))
        gaps.append(e[o:, None] - e[:o])
        p0.append(c.dot(full).dot(c.conj().T))

    def project(g):
        return [cv.conj().T.dot(x).dot(co) for (cv, co), x in zip(coeff, g)]

    def density(z):
        return [x + x.conj().T for x in (cv.dot(y).dot(co.conj().T) for (cv, co), y in zip(coeff, z))]

    def pack(z):
        z = np.hstack([x.ravel() for x in z])
        return np.append(z.real, z.imag)

    def unpack(v):
        v = v[:v.size//2] + 1j * v[v.size//2:]
        out, k = [], 0
        for d in gaps:
            out.append(v[k:k+d.size].reshape(d.shape))
            k += d.size
        return out

    def aop(v):
        return np.array([pack([y / d for y, d in zip(project(_jk_matrices(mf, density(unpack(x)))), gaps)])
                         for x in np.atleast_2d(v)]).reshape(np.shape(v))
    rhs = pack([-(x + y) / d for x, y, d in zip(x_vir, project(_jk_matrices(mf, p0)), gaps)])
    if rhs.size == 0 or abs(rhs).max() < 1e-14:
        return p0
    z = np.zeros_like(rhs)
    for refinement in range(5):
        r = rhs - z - aop(z)
        res = abs(r).max()
        logger.debug(mf, "Response of the orbitals: residual %.1e", res)
        if res < tol:
            break
        z += res * lib.krylov(aop, r / res, tol=1e-4, max_cycle=max_cycle, verbose=logger.ERROR)
    else:
        raise RuntimeError("The equations for the response of the orbitals have not converged: %.1e. "
                           "Is the SCF solution a minimum?" % res)
    return [x + y for x, y in zip(p0, density(unpack(z)))]


def collect(mf, dms):
    """SCF density matrix plus the correlation parts of the spaces"""
    dm = np.asarray(mf.make_rdm1())
    if isinstance(mf, uhf.UHF):
        return dm + np.array(dms)
    return dm + (dms[0] + dms[1] if isinstance(mf, hf.RHF) else dms[0])


def mp2_rdm1(pt, relaxed=True):
    """See MP2.make_rdm1"""
    mf = pt._scf
    spaces = reference_spaces(mf, pt.frozen)
    with_df = fitting(mf, pt.auxbasis)
    bov = mo_factors(with_df, spaces, "o", "v")
    nvir = [s.mo_energy.size - s.nocc for s in spaces]
    doo = [np.zeros((s.nocc, s.nocc), dtype=np.complex128) for s in spaces]
    dvv = [np.zeros((v, v), dtype=np.complex128) for v in nvir]
    # Gamma[P,i,a] = sum_jb t_ij^ab (P|jb)
    gamma = [np.zeros_like(b) for b in bov]
    for k, sk in enumerate(spaces):
        ek = sk.mo_energy
        for l, sl in enumerate(spaces):
            el = sl.mo_energy
            if sk.nocc * nvir[k] * nvir[l] == 0:
                continue
            fac = .5 if k == l else 1.
            dab = ek[sk.nocc:, None] + el[sl.nocc:]
            for j in range(sl.nocc):
                v = einsum("Pia,Pb->iab", bov[k], bov[l][:, j])  # (ia|jb)
                if k == l:
                    v = v - v.transpose(0, 2, 1)
                t = v.conj() / (ek[:sk.nocc, None, None] + el[j] - dab)
                doo[k] -= fac * einsum("jab,iab->ij", t, t.conj())
                dvv[k] += fac * einsum("iac,ibc->ab", t, t.conj())
                if relaxed:
                    gamma[k] += einsum("iab,Pb->Pia", t, bov[l][:, j])
    dm1 = []
    for s, x, y in zip(spaces, doo, dvv):
        p = np.zeros((s.mo_energy.size,) * 2, dtype=np.complex128)
        p[:s.nocc, :s.nocc] = x
        p[s.nocc:, s.nocc:] = y
        dm1.append(p)
    if not relaxed:
        return collect(mf, [s.mo_coeff.dot(p).dot(s.mo_coeff.conj().T) for s, p in zip(spaces, dm1)])

    x_occ = [np.zeros((s.frozen_energy.size, s.nocc), dtype=np.complex128) for s in spaces]
    x_vir = [np.zeros((v, s.frozen_energy.size + s.nocc), dtype=np.complex128) for s, v in zip(spaces, nvir)]
    p0 = 0
    for eri in with_df.loop():
        p1 = p0 + eri.shape[0]
        for k, s in enumerate(spaces):
            nf, o = s.frozen_energy.size, s.nocc
            g = gamma[k][p0:p1]
            b = s.transform(eri, slice(None), slice(None))
            bfa = s.transform(eri, slice(None), slice(None), s.frozen_coeff)  # (P|frozen,all)
            x_occ[k] += einsum("Pca,Pia->ci", bfa[:, :, o:], g)
            x_vir[k][:, nf:] += einsum("Pac,Pic->ai", b[:, o:, o:], g)
            x_vir[k][:, nf:] -= einsum("Pki,Pka->ai", b[:, :o, :o], g)
            x_vir[k][:, :nf] -= einsum("Pck,Pka->ac", bfa[:, :, :o].conj(), g)
        p0 = p1
    return collect(mf, relax(mf, spaces, dm1, x_occ, x_vir))


def natural_orbitals(mf, dm, thresh=1e-12):
    """Natural occupation numbers and orbitals of a density matrix with the shape
    of mf.make_rdm1()

    Returns:
        occ : in descending order, without values below thresh. Those of a
            relaxed density matrix can be slightly negative or above the maximum.
        c : (nao,n) for RHF, with occupation numbers up to 2, otherwise
            two-component orbitals (2*nao,n) in the basis (up, down) x AO.

    The pair is what the GIMIC tool xdensff.py takes: export_orbitals(mol, c, B,
    outdir, origin, london=True, occ=occ, ovlp=s), s being the overlap matrix of
    the atomic orbitals.
    """
    dm = np.asarray(dm)
    if isinstance(mf, uhf.UHF):
        u = spin_frame(mf.B)
        dm = sum(np.kron(np.outer(u[:, i], u[:, i].conj()), dm[i]) for i in (0, 1))
    s = int1e.get_ovlp(mf.mol, mf.B, mf.origin)
    if dm.shape[0] == 2 * s.shape[0]:
        s = scipy.linalg.block_diag(s, s)
    w, v = scipy.linalg.eigh(s)
    keep = w > 1e-10 * w[-1]
    # orthonormal basis x with the inverse x^+ s, and dm = x (x^+ s dm s x) x^+
    x = v[:, keep] / np.sqrt(w[keep])
    y = s.dot(x)
    occ, c = scipy.linalg.eigh(y.conj().T.dot(dm).dot(y))
    idx = [i for i in range(len(occ) - 1, -1, -1) if abs(occ[i]) > thresh]
    return occ[idx], x.dot(c[:, idx])
