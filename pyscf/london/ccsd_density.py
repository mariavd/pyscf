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
Lambda equations and one-particle density matrix of CCSD with London orbitals

The equations are those of pyscf.cc.gccsd_lambda and gccsd_rdm for canonical
orbitals, with the integrals of ccsd.py. They hold for complex amplitudes: the
energy functional is E(t) + sum lambda R(t), without complex conjugates of t and
lambda. The energy of CCSD is its real part, and the density matrix is the
Hermitian part of <(1 + Lambda) exp(-T) a_q^+ a_p exp(T)>.

The integrals <ab||ef> enter in two places, both of them written with the
density-fitting factors: _ERIs.ladder for the lambda equations and _fitted_vvvv
for the response of the orbitals.
"""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.london.mp2 import reference_spaces, fitting
from pyscf.london.density import relax, collect

einsum = lib.einsum


def _intermediates(eris, t1, t2):
    ooov, oovv, ovvv = eris.ooov, eris.oovv, eris.ovvv
    tau = t2 + 2 * einsum("ia,jb->ijab", t1, t1)

    class imds:
        pass
    v1 = -einsum("jbac,jc->ba", ovvv, t1) + .5 * einsum("jkca,jkbc->ba", oovv, tau)
    v2 = -einsum("kijb,kb->ij", ooov, t1) + .5 * einsum("ikbc,jkbc->ij", oovv, tau)
    v4 = eris.ovvo + einsum("ljdb,klcd->jcbk", oovv, t2)
    tmp = -einsum("kldc,ld->kc", oovv, t1)
    v5 = einsum("kb,kc,jc->bj", t1, tmp, t1)
    v5 -= .5 * einsum("kljc,klbc->bj", ooov, t2)
    v5 += .5 * einsum("kbdc,jkcd->bj", ovvv, t2)
    # v1 and v2 without the orbital energies, which are added here
    w3 = v5 + einsum("jcbk,jb->ck", v4, t1)
    w3 += einsum("cb,jb->cj", v1 + np.diag(eris.evir), t1)
    w3 -= einsum("jk,jb->bk", v2 + np.diag(eris.eocc), t1)

    imds.woooo = .5 * eris.oooo + .25 * einsum("ijcd,klcd->ijkl", oovv, tau)
    imds.woooo += einsum("jilc,kc->jilk", ooov, t1)
    imds.wovvo = v4 - einsum("ljdb,lc,kd->jcbk", oovv, t1, t1)
    imds.wovvo -= einsum("ljkb,lc->jcbk", ooov, t1)
    imds.wovvo += einsum("jcbd,kd->jcbk", ovvv, t1)
    imds.wovoo = .25 * einsum("icdb,jkdb->icjk", ovvv, tau)
    imds.wovoo += .5 * einsum("jkic->icjk", ooov.conj())
    imds.wovoo += einsum("icbk,jb->icjk", v4, t1)
    imds.wovoo -= einsum("lijb,klcb->icjk", ooov, t2)
    imds.wvvvo = einsum("jcak,jb->bcak", v4, t1)
    imds.wvvvo += .25 * einsum("jlka,jlbc->bcak", ooov, tau)
    imds.wvvvo -= .5 * einsum("jacb->bcaj", ovvv.conj())
    imds.wvvvo += einsum("kbad,jkcd->bcaj", ovvv, t2)
    imds.v1, imds.v2, imds.w3, imds.tau = v1, v2, w3, tau
    return imds


def update_lambda(eris, t1, t2, l1, l2, imds):
    """One iteration of the lambda equations; l1[i,a] and l2[i,j,a,b]"""
    ooov, oovv, ovvv, tau = eris.ooov, eris.oovv, eris.ovvv, imds.tau
    mba = .5 * einsum("klca,klcb->ba", l2, t2)
    mij = .5 * einsum("kicd,kjcd->ij", l2, t2)
    m3 = einsum("klab,ijkl->ijab", l2, imds.woooo)
    m3 += .25 * einsum("klab,ijkl->ijab", oovv, einsum("ijcd,klcd->ijkl", l2, tau))
    m3 -= einsum("kcba,ijck->ijab", ovvv, einsum("ijcd,kd->ijck", l2, t1))
    # 1/2 sum_cd l_ij^cd <cd||ab>, with <cd||ab> = <ab||cd>^*
    m3 += eris.ladder(l2.conj()).conj()

    new2 = oovv + m3
    fov = einsum("kjcb,kc->jb", oovv, t1)
    tmp = einsum("ia,jb->ijab", l1, fov) + einsum("kica,jcbk->ijab", l2, imds.wovvo)
    tmp = tmp - tmp.transpose(1, 0, 2, 3)
    new2 += tmp - tmp.transpose(0, 1, 3, 2)
    tmp1vv = mba + einsum("ka,kb->ba", l1, t1)
    tmp = einsum("ka,ijkb->ijab", l1, ooov) + einsum("ijca,cb->ijab", l2, imds.v1)
    tmp += einsum("ca,ijcb->ijab", tmp1vv, oovv)
    new2 -= tmp - tmp.transpose(0, 1, 3, 2)
    tmp1oo = mij + einsum("ic,kc->ik", l1, t1)
    tmp = einsum("ic,jcba->jiba", l1, ovvv) + einsum("kiab,jk->ijab", l2, imds.v2)
    tmp -= einsum("ik,kjab->ijab", tmp1oo, oovv)
    new2 += tmp - tmp.transpose(1, 0, 2, 3)

    new1 = einsum("jb,ibaj->ia", l1, eris.ovvo)
    new1 += einsum("ib,ba->ia", l1, imds.v1) - einsum("ja,ij->ia", l1, imds.v2)
    new1 -= einsum("kjca,icjk->ia", l2, imds.wovoo) + einsum("ikbc,bcak->ia", l2, imds.wvvvo)
    new1 += einsum("ijab,jb->ia", m3, t1) + einsum("jiba,bj->ia", l2, imds.w3)
    tmp = t1 + einsum("kc,kjcb->jb", l1, t2)
    tmp -= einsum("bd,jd->jb", tmp1vv, t1) + einsum("lj,lb->jb", mij, t1)
    new1 += einsum("jiba,jb->ia", oovv, tmp) + einsum("icab,bc->ia", ovvv, tmp1vv)
    new1 -= einsum("jika,kj->ia", ooov, tmp1oo)
    tmp = -einsum("kjba,jb->ka", oovv, t1)
    new1 -= einsum("ik,ka->ia", mij, tmp) + einsum("ca,ic->ia", mba, tmp)

    d1 = eris.eocc[:, None] - eris.evir
    return new1 / d1, new2 / (d1[:, None, :, None] + d1[:, None])


def solve_lambda(mycc):
    """Amplitudes l1, l2 of a converged CCSD calculation"""
    log = logger.new_logger(mycc)
    t0 = (logger.process_clock(), logger.perf_counter())
    eris, t1, t2 = mycc._eris, mycc.t1, mycc.t2
    imds = _intermediates(eris, t1, t2)
    l1, l2 = t1.conj(), t2.conj()
    if l2.size == 0:
        return l1, l2
    adiis = lib.diis.DIIS(mycc)
    adiis.space = mycc.diis_space
    for cycle in range(1, mycc.max_cycle + 1):
        new1, new2 = eris.conserve_spin(*update_lambda(eris, t1, t2, l1, l2, imds))
        norm = np.sqrt(np.linalg.norm(new1 - l1)**2 + np.linalg.norm(new2 - l2)**2)
        amp = adiis.update(np.append(new1.ravel(), new2.ravel()))
        l1, l2 = amp[:t1.size].reshape(t1.shape), amp[t1.size:].reshape(t2.shape)
        log.info("cycle = %d  norm(d lambda) = %.3g", cycle, norm)
        if norm < mycc.conv_tol_normt:
            log.timer("London CCSD lambda", *t0)
            return l1, l2
    raise RuntimeError("The lambda equations have not converged in %d cycles" % mycc.max_cycle)


def _gamma1(t1, t2, l1, l2):
    """<a_q^+ a_p> without Hartree-Fock, Hermitian part, [p,q]; occupied first"""
    o, v = t1.shape
    doo = -einsum("ie,je->ij", l1, t1) - .5 * einsum("imef,jmef->ij", l2, t2)
    dvv = einsum("ma,mb->ab", t1, l1) + .5 * einsum("mnea,mneb->ab", t2, l2)
    xt1 = .5 * einsum("mnef,inef->mi", l2, t2)
    xt2 = .5 * einsum("mnfa,mnfe->ae", t2, l2) + einsum("ma,me->ae", t1, l1)
    dvo = t1.T + einsum("imae,me->ai", t2, l1)
    dvo -= einsum("mi,ma->ai", xt1, t1) + einsum("ie,ae->ai", t1, xt2)
    dm = np.zeros((o + v, o + v), dtype=np.complex128)
    dm[:o, :o], dm[o:, o:] = doo, dvv
    dm[:o, o:], dm[o:, :o] = l1, dvo
    return .5 * (dm + dm.conj().T)


def _blocks(eris, dm):
    """Diagonal blocks of a matrix in the orbitals of all spaces"""
    out = []
    for k, vir in enumerate(eris.virtual):
        occ = np.where(eris.label == k)[0]
        idx = np.append(occ, eris.nocc + np.arange(vir.start, vir.stop))
        out.append(dm[np.ix_(idx, idx)])
    return out


def _gamma2(t1, t2, l1, l2):
    """Two-particle density matrix without the products with that of Hartree-Fock

    The blocks D[p,q,r,s] = <q^+ s^+ r p> for pqrs = oooo, ooov, ovov, ovvo and
    ovvv in the notation of gccsd_rdm; vvvv is left to _fitted_vvvv. D is the
    complex conjugate of the matrix to be contracted with (pq|rs).
    """
    tau = t2 + 2 * einsum("ia,jb->ijab", t1, t1)
    miajb = einsum("ikac,kjcb->iajb", l2, t2)
    moo = np.einsum("icjc->ij", miajb)
    mvv = np.einsum("kakb->ab", miajb)

    goovv = .25 * (l2.conj() + tau)
    goovv += einsum("ia,jb->ijab", einsum("kc,kica->ia", l1, t2), t1)
    goovv += .5 * einsum("cb,ijca->ijab", einsum("kc,kb->cb", l1, t1), t2)
    goovv += .5 * einsum("kiab,kj->ijab", tau, einsum("kc,jc->kj", l1, t1))
    goovv -= .25 * einsum("lj,liba->ijab", moo, tau)
    goovv -= .25 * einsum("db,jida->ijab", mvv, tau)
    goovv -= .5 * einsum("ldia,ljbd->ijab", miajb, tau)
    goovv += einsum("ijkl,klab->ijab", .0625 * einsum("klcd,ijcd->ijkl", l2, tau), tau)
    goovv = goovv.conj()

    goooo = .125 * einsum("klab,ijab->klij", l2, tau)

    gooov = -.25 * einsum("jkba,ib->jkia", tau, l1) + einsum("iljk,la->jkia", goooo, t1)
    gooov -= .25 * einsum("ij,ka->jkia", moo, t1)
    gooov += .5 * einsum("icja,kc->jkia", miajb, t1)
    gooov = gooov.conj()
    gooov += .25 * einsum("jkab,ib->jkia", l2, t1)

    govvo = einsum("ia,jb->ibaj", l1, t1) + miajb.transpose(0, 3, 1, 2)
    govvo -= einsum("ikac,jc,kb->ibaj", l2, t1, t1)

    govvv = .25 * einsum("ja,ijcb->iacb", l1, tau)
    govvv += .125 * einsum("jkbc,jkai->iabc", tau, einsum("jkad,id->jkai", l2, t1))
    govvv += .25 * einsum("ab,ic->iacb", mvv, t1)
    govvv += .5 * einsum("kaib,kc->iabc", miajb, t1)
    govvv = govvv.conj()
    govvv += .25 * einsum("ijbc,ja->iabc", l2, t1)

    ovov = goovv.transpose(0, 2, 1, 3) - goovv.transpose(0, 3, 1, 2)
    oooo = goooo.transpose(0, 2, 1, 3) - goooo.transpose(0, 3, 1, 2)
    ovvv = govvv.transpose(0, 2, 1, 3) - govvv.transpose(0, 3, 1, 2)
    ooov = gooov.transpose(0, 2, 1, 3) - gooov.transpose(1, 2, 0, 3)
    ovvo = govvo.transpose(0, 2, 1, 3)
    ovov = .5 * (ovov + ovov.transpose(2, 3, 0, 1))
    oooo = oooo + oooo.transpose(1, 0, 3, 2).conj()
    ovvo = .5 * (ovvo + ovvo.transpose(3, 2, 1, 0).conj())
    return oooo, ooov, ovov, ovvo, ovvv


def _fitted_vvvv(eris, tau, l2, b):
    """1/4 sum_ij,rs tau_ij^pr l_ij^qs b[P,r,s], the blocks of Y with p and q in
    the same space. b[P,r,s] is a list with the matrices of the spaces."""
    out = [np.zeros_like(x) for x in b]
    for i in range(eris.nocc):
        for j in range(i):
            for k, vk in enumerate(eris.virtual):
                for m, vm in enumerate(eris.virtual):
                    x, y = tau[i, j, vk, vm], l2[i, j, vk, vm]
                    if x.size == 0 or abs(x).max() < 1e-14 or abs(y).max() < 1e-14:
                        continue
                    z = np.dot(b[m], y.T)               # [P,r,q]
                    out[k] += .5 * np.matmul(x, z)      # [P,p,q]
    return out


def orbital_gradient(mycc, spaces, l1, l2):
    """Derivatives X of the two-electron energy for density.relax, and the
    two-electron energy itself"""
    eris, t1, t2 = mycc._eris, mycc.t1, mycc.t2
    o, n = eris.nocc, eris.nocc + eris.nvir
    oooo, ooov, ovov, ovvo, ovvv = _gamma2(t1, t2, l1, l2)
    tau = t2 + einsum("ia,jb->ijab", t1, t1) - einsum("ja,ib->ijab", t1, t1)
    idx = []
    for k, vir in enumerate(eris.virtual):
        idx.append(np.append(np.where(eris.label == k)[0], o + np.arange(vir.start, vir.stop)))
    x_occ = [np.zeros((s.frozen_energy.size, s.nocc), dtype=np.complex128) for s in spaces]
    x_vir = [np.zeros((s.mo_energy.size - s.nocc, s.frozen_energy.size + s.nocc), dtype=np.complex128)
             for s in spaces]
    e2 = 0.
    with_df = fitting(mycc._scf, mycc.auxbasis)
    for eri in with_df.loop(120):
        bmo = [s.transform(eri, slice(None), slice(None)) for s in spaces]
        b = np.zeros((len(eri), n, n), dtype=np.complex128)
        for i, x in zip(idx, bmo):
            b[:, i[:, None], i] = x.conj()
        boo, bov, bvo, bvv = b[:, :o, :o], b[:, :o, o:], b[:, o:, :o], b[:, o:, o:]
        # Y[P,p,q] = sum_rs D[p,q,r,s] b[P,r,s] with b = B^*
        y = np.zeros_like(b)
        half = einsum("ijka,Pka->Pij", ooov, bov)
        y[:, :o, :o] = einsum("ijkl,Pkl->Pij", oooo, boo) - einsum("ibaj,Pab->Pij", ovvo, bvv)
        y[:, :o, :o] += half + half.conj().transpose(0, 2, 1)
        half = einsum("icab,Pic->Pab", ovvv, bov)
        for k, z in enumerate(_fitted_vvvv(eris, tau, l2, [bvv[:, v, v] for v in eris.virtual])):
            half[:, eris.virtual[k], eris.virtual[k]] += z
        y[:, o:, o:] = half + half.conj().transpose(0, 2, 1) - einsum("ibaj,Pij->Pab", ovvo, boo)
        yov = einsum("iajb,Pjb->Pia", ovov, bov) + einsum("iabj,Pbj->Pia", ovvo, bvo)
        yov += einsum("iabc,Pbc->Pia", ovvv, bvv) + einsum("jkia,Pjk->Pia", ooov, boo)
        y[:, :o, o:] = yov
        y[:, o:, :o] = yov.conj().transpose(0, 2, 1)
        e2 += .5 * np.sum(y.conj() * b.conj()).real
        for k, s in enumerate(spaces):
            nf, m = s.frozen_energy.size, s.nocc
            g = y[:, idx[k][:, None], idx[k]].conj()
            bk = bmo[k]
            bf = s.transform(eri, slice(None), slice(None), s.frozen_coeff)  # (P|frozen,all)
            x_occ[k] += einsum("Pcq,Piq->ci", bf, g[:, :m])
            x_vir[k][:, nf:] += einsum("Paq,Piq->ai", bk[:, m:], g[:, :m])
            x_vir[k][:, nf:] -= einsum("Ppi,Ppa->ai", bk[:, :, :m], g[:, :, m:])
            x_vir[k][:, :nf] -= einsum("Pcp,Ppa->ac", bf.conj(), g[:, :, m:])
    return x_occ, x_vir, e2


def make_rdm1(mycc, relaxed=True):
    """See CCSD.make_rdm1"""
    mf = mycc._scf
    spaces = reference_spaces(mf, mycc.frozen)
    eris = mycc._eris
    if mycc.l1 is None:
        mycc.l1, mycc.l2 = solve_lambda(mycc)
    dm = _gamma1(mycc.t1, mycc.t2, mycc.l1, mycc.l2)
    dm1 = _blocks(eris, dm)
    if not relaxed:
        return collect(mf, [s.mo_coeff.dot(p).dot(s.mo_coeff.conj().T) for s, p in zip(spaces, dm1)])
    x_occ, x_vir, e2 = orbital_gradient(mycc, spaces, mycc.l1, mycc.l2)
    e1 = np.dot(np.append(eris.eocc, eris.evir), dm.diagonal()).real
    if abs(e1 + e2 - mycc.e_corr) > max(1e-5, 100 * mycc.conv_tol_normt):
        raise RuntimeError("The density matrices do not reproduce the CCSD energy: %.1e"
                           % (e1 + e2 - mycc.e_corr))
    # the occupied-virtual block is determined together with the response
    for s, p in zip(spaces, dm1):
        p[:s.nocc, s.nocc:] = p[s.nocc:, :s.nocc] = 0
    return collect(mf, relax(mf, spaces, dm1, x_occ, x_vir))
