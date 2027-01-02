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
CCSD and CCSD(T) with London orbitals, energies only

Spin-orbital equations of Stanton, Gauss, Watts and Bartlett, J. Chem. Phys.
94, 4334 (1991), for canonical orbitals and complex integrals and amplitudes.
(T) is the fourth-order triples energy plus the fifth-order term with the
singles, as in Raghavachari, Trucks, Pople and Head-Gordon, Chem. Phys. Lett.
157, 479 (1989).

All two-electron integrals are made of the density-fitting factors B[P,p,q] of
mp2.py. Those with up to three virtual orbitals are kept in memory. The ladder
term with <ab||ef> is evaluated from the factors, for one pair of electrons at a
time. Index letters: i,j,m,n occupied, a,b,e,f virtual.

For RHF and UHF references the class CCSD uses the same equations for separate
spins, uccsd.py. The functions of this module are for GHF, for the density matrices
and for tests.
"""

import itertools
import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import ghf
from pyscf.london import uccsd
from pyscf.london.mp2 import check_method, fitting, reference_spaces, mo_factors

einsum = lib.einsum


class _ERIs:
    """Antisymmetrized integrals <pq||rs> over the orbitals of all spaces, one
    after the other, and the factors of the virtual orbitals in every space,
    bvv[a,P,b]

    spin : for a collinear GHF state the spins of the occupied and virtual orbitals"""
    spin = None

    def __init__(self, mf, frozen=None, auxbasis=None, log=None):
        # kept for the density matrices: orbitals that are evaluated again can differ
        # in their phases, and the amplitudes belong to these ones
        self.spaces = spaces = reference_spaces(mf, frozen)
        nocc = [s.nocc for s in spaces]
        nvir = [s.mo_energy.size - s.nocc for s in spaces]
        self.nocc, self.nvir = o, v = sum(nocc), sum(nvir)
        self.eocc = np.hstack([s.mo_energy[:s.nocc] for s in spaces])
        self.evir = np.hstack([s.mo_energy[s.nocc:] for s in spaces])
        if len(spaces) == 1 and spaces[0].spin is not None:
            self.spin = spaces[0].spin[:o], spaces[0].spin[o:]
        # space of every occupied orbital, range of the virtual orbitals
        self.label = np.repeat(np.arange(len(spaces)), nocc)
        p = np.append(0, np.cumsum(nocc))
        q = np.append(0, np.cumsum(nvir))
        self.virtual = [slice(q[k], q[k+1]) for k in range(len(spaces))]
        ranges = {"o": [slice(p[k], p[k+1]) for k in range(len(spaces))], "v": self.virtual}

        with_df = fitting(mf, auxbasis)
        naux = with_df.get_naoaux()
        mem = (3 * o*v**3 + 8 * (o*v)**2 + naux * (o + v)**2 * 2) * 16e-6
        if log is not None:
            log.info("London CCSD: %d electrons, %d virtual orbitals, %d auxiliary functions, "
                     "about %.0f MB", o, v, naux, mem)
            if mem + lib.current_memory()[0] > mf.max_memory:
                log.warn("London CCSD needs about %.0f MB, max_memory is %.0f MB", mem, mf.max_memory)

        bmo = mo_factors(with_df, spaces, "a", "a")

        def block(x, y):
            out = np.zeros((naux, {"o": o, "v": v}[x], {"o": o, "v": v}[y]), dtype=np.complex128)
            for k, b in enumerate(bmo):
                sl = {"o": slice(0, nocc[k]), "v": slice(nocc[k], None)}
                out[:, ranges[x][k], ranges[y][k]] = b[:, sl[x], sl[y]]
            return out
        boo, bov, bvo, bvv = block("o", "o"), block("o", "v"), block("v", "o"), block("v", "v")
        self.bvv = [np.ascontiguousarray(b[:, n:, n:].transpose(1, 0, 2)) for b, n in zip(bmo, nocc)]

        def coulomb(x, y):
            return np.tensordot(x, y, (0, 0))  # (pq|rs)
        oooo = coulomb(boo, boo).transpose(0, 2, 1, 3)
        self.oooo = oooo - oooo.transpose(0, 1, 3, 2)
        ooov = coulomb(boo, bov).transpose(0, 2, 1, 3)
        self.ooov = ooov - ooov.transpose(1, 0, 2, 3)
        oovv = coulomb(bov, bov).transpose(0, 2, 1, 3)
        self.oovv = oovv - oovv.transpose(0, 1, 3, 2)
        self.ovvo = coulomb(bov, bvo).transpose(0, 2, 1, 3) - coulomb(boo, bvv).transpose(0, 2, 3, 1)
        ovvv = coulomb(bov, bvv).transpose(0, 2, 1, 3)
        self.ovvv = ovvv - ovvv.transpose(0, 1, 3, 2)
        ovoo = coulomb(boo, bvo).transpose(0, 2, 1, 3)
        self.ovoo = ovoo - ovoo.transpose(0, 1, 3, 2)

    @classmethod
    def from_blocks(cls, ueris):
        """The same object from uccsd._UERIs"""
        return ueris.spin_orbital(cls.__new__(cls))

    def conserve_spin(self, t1, t2):
        """Remove amplitudes that change the spin, in place. They vanish for a collinear
        state, but if a state with another spin is lower in energy, the iterations
        increase their numerical noise. The solvers call this after every iteration;
        update_amps itself is the plain equations, whose derivative is the EOM matrix."""
        if self.spin is not None:
            so, sv = self.spin
            t1[so[:, None] != sv] = 0
            sab = sv[:, None] + sv
            for i, j in np.ndindex(len(so), len(so)):
                t2[i, j][sab != so[i] + so[j]] = 0
        return t1, t2

    def ladder(self, tau, maxsize=2**22):
        """1/2 sum_ef <ab||ef> tau_ij^ef = sum_ef <ab|ef> tau_ij^ef"""
        out = np.zeros_like(tau)
        for i in range(self.nocc):
            for j in range(i):
                k, l = self.label[i], self.label[j]
                vk, vl = self.virtual[k], self.virtual[l]
                x = tau[i, j, vk, vl]
                if x.size == 0:
                    continue
                bk, bl = self.bvv[k], self.bvv[l]  # [a,P,e]
                blksize = max(1, maxsize // (bk.shape[1] * x.shape[1]))
                y = []
                for p0, p1 in lib.prange(0, x.shape[0], blksize):
                    z = bk[p0:p1].reshape(-1, x.shape[0]).dot(x)
                    y.append(z.reshape(p1 - p0, -1).dot(bl.reshape(x.shape[1], -1).T))
                y = np.vstack(y)
                out[i, j, vk, vl] = y
                if k != l:
                    out[i, j, vl, vk] = -y.T
                out[j, i] = -out[i, j]
        return out


def _perm_ij(x):
    return x - x.transpose(1, 0, 2, 3)


def _perm_ab(x):
    return x - x.transpose(0, 1, 3, 2)


def energy(eris, t1, t2):
    return (.25 * einsum("ijab,ijab->", eris.oovv, t2) +
            .5 * einsum("ijab,ia,jb->", eris.oovv, t1, t1))


def update_amps(eris, t1, t2):
    """One iteration, eqs. (1)-(13) of Stanton et al. without the off-diagonal
    Fock matrix, which vanishes for canonical orbitals"""
    ooov, oovv, ovvv, ovvo = eris.ooov, eris.oovv, eris.ovvv, eris.ovvo
    ooeo = -ooov.transpose(0, 1, 3, 2)
    tt = _perm_ab(einsum("ia,jb->ijab", t1, t1))
    taus = t2 + .5 * tt
    tau = t2 + tt

    fme = einsum("nf,mnef->me", t1, oovv)
    fae = einsum("mf,mafe->ae", t1, ovvv) - .5 * einsum("mnaf,mnef->ae", taus, oovv)
    fmi = einsum("ne,mnie->mi", t1, ooov) + .5 * einsum("inef,mnef->mi", taus, oovv)
    wmnij = (eris.oooo + _perm_ab(einsum("je,mnie->mnij", t1, ooov)) +
             .5 * einsum("ijef,mnef->mnij", tau, oovv))
    wmbej = (ovvo + einsum("jf,mbef->mbej", t1, ovvv) - einsum("nb,mnej->mbej", t1, ooeo) -
             einsum("jnfb,mnef->mbej", .5 * t2 + einsum("jf,nb->jnfb", t1, t1), oovv))

    r1 = einsum("ie,ae->ia", t1, fae) - einsum("ma,mi->ia", t1, fmi)
    r1 += einsum("imae,me->ia", t2, fme) + einsum("nf,nafi->ia", t1, ovvo)
    r1 -= .5 * (einsum("imef,maef->ia", t2, ovvv) + einsum("mnae,nmei->ia", t2, ooeo))

    r2 = oovv.conj() + eris.ladder(tau) + .5 * einsum("mnab,mnij->ijab", tau, wmnij)
    r2 += _perm_ab(einsum("ijae,be->ijab", t2, fae - .5 * einsum("mb,me->be", t1, fme)))
    r2 -= _perm_ij(einsum("imab,mj->ijab", t2, fmi + .5 * einsum("je,me->mj", t1, fme)))
    # the part of <ab||ef> tau_ij^ef with t1 dressing
    r2 -= _perm_ab(einsum("mb,maij->ijab", t1, .5 * einsum("mafe,ijef->maij", ovvv, tau)))
    ring = einsum("imae,mbej->ijab", t2, wmbej)
    ring -= einsum("ie,mbej,ma->ijab", t1, ovvo, t1)
    r2 += _perm_ij(_perm_ab(ring))
    r2 += _perm_ij(einsum("ie,jeba->ijab", t1, ovvv.conj()))
    r2 -= _perm_ab(einsum("ma,mbij->ijab", t1, eris.ovoo))

    d1 = eris.eocc[:, None] - eris.evir
    return r1 / d1, r2 / (d1[:, None, :, None] + d1[:, None])


def triples_energy(eris, t1, t2):
    """The (T) correction, for one triple of electrons at a time"""
    def antisym(x):  # P(a/bc) of an array that is antisymmetric in b and c
        return x - x.transpose(1, 0, 2) - x.transpose(2, 1, 0)
    ev, eo = eris.evir, eris.eocc
    dabc = ev[:, None, None] + ev[:, None] + ev
    vvoo = eris.oovv.conj()
    et = 0.
    for i, j, k in itertools.combinations(range(eris.nocc), 3):
        connected = disconnected = 0
        for (p, q, r), sign in (((i, j, k), 1), ((j, i, k), -1), ((k, j, i), -1)):
            x = np.tensordot(t2[q, r], eris.ovvv[p].conj().transpose(0, 2, 1), (1, 0))
            x = x - np.tensordot(eris.ovoo[:, :, q, r], t2[p], (0, 0))
            connected = connected + sign * x
            disconnected = disconnected + sign * np.multiply.outer(t1[p], vvoo[q, r])
        connected, disconnected = antisym(connected), antisym(disconnected)
        et += (connected * (connected + disconnected).conj() / (eo[i] + eo[j] + eo[k] - dabc)).sum()
    return et / 6


class _SpinOrbitals:
    """The functions of uccsd.py that kernel() needs, for spin orbitals"""
    energy = staticmethod(energy)

    @staticmethod
    def update_amps(eris, t1, t2):
        return eris.conserve_spin(*update_amps(eris, t1, t2))

    @staticmethod
    def initial_amps(eris):
        t1 = np.zeros((eris.nocc, eris.nvir), dtype=np.complex128)
        d1 = eris.eocc[:, None] - eris.evir
        return eris.conserve_spin(t1, eris.oovv.conj() / (d1[:, None, :, None] + d1[:, None]))

    @staticmethod
    def pack(t1, t2):
        return np.append(t1.ravel(), t2.ravel())

    @staticmethod
    def unpack(vector, o, v):
        return vector[:o*v].reshape(o, v), vector[o*v:].reshape(o, o, v, v)


class CCSD(lib.StreamObject):
    """Coupled cluster with single and double excitations; ccsd_t() adds the
    perturbative triples

    Args:
        mf : converged london.RHF, UHF or GHF object
        frozen : number of uncorrelated occupied orbitals, the lowest ones, per
            spin for RHF and UHF (or a pair), two-component orbitals for GHF.
            Default: all electrons are correlated.
        auxbasis : auxiliary basis for the correlation energy, see the module mp2.
            Default: large_auxbasis(mol); "scf" for that of the SCF calculation.

    Attributes:
        e_corr, e_tot : correlation and total energy of CCSD, real part
        e_corr_imag, e_t_imag : imaginary parts of the CCSD energy and of (T)
        emp2 : correlation energy of MP2, from the starting amplitudes
        t1, t2 : spin-orbital amplitudes [i,a] and [i,j,a,b]; for RHF and UHF
            alpha orbitals come before beta orbitals, and the arrays are made
            on first access from those of spin_blocks()
        l1, l2 : lambda amplitudes, available after make_rdm1()
        converged : the energy and the amplitudes have converged

    Coupled cluster is not variational and its energy is complex in a field if the
    molecule has no symmetry that makes it real. The imaginary part is an error of
    the truncated method. For atoms and linear molecules it vanishes.

    The state is that of the SCF calculation: near a crossing of states both of
    them need a calculation. There are no forces. EOMEE() gives excited states.
    """
    conv_tol = 1e-8
    conv_tol_normt = 1e-6
    max_cycle = 80
    diis_space = 7
    _keys = {"mol", "frozen", "auxbasis", "conv_tol", "conv_tol_normt", "max_cycle", "diis_space",
             "converged", "cycles", "emp2", "e_corr", "e_corr_imag", "e_t_imag", "l1", "l2"}

    def __init__(self, mf, frozen=None, auxbasis=None):
        check_method(mf)
        self._scf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.max_memory = mf.max_memory
        self.frozen = frozen
        self.auxbasis = auxbasis
        self._clear()

    def _clear(self):
        self.converged = False
        self.cycles = 0
        self.e_corr_imag = self.e_t_imag = None
        self.emp2 = self.e_corr = self.l1 = self.l2 = self._solved = None
        # spin-orbital arrays and spin blocks; what is missing is made on demand
        self._full = self._blocks = self._full_eris = self._ueris = None

    def _amplitudes(self):
        if self._full is None and self._blocks is not None:
            self._full = uccsd.to_spin_orbital(*self._blocks)
        return self._full or (None, None)

    def _set_amplitudes(self, t1, t2):
        self._full, self._blocks = (t1, t2), None

    @property
    def t1(self):
        return self._amplitudes()[0]

    @t1.setter
    def t1(self, t1):
        self._set_amplitudes(t1, self.t2)

    @property
    def t2(self):
        return self._amplitudes()[1]

    @t2.setter
    def t2(self, t2):
        self._set_amplitudes(self.t1, t2)

    @property
    def _eris(self):
        if self._full_eris is None and self._ueris is not None:
            self._full_eris = _ERIs.from_blocks(self._ueris)
        return self._full_eris

    def spin_blocks(self):
        """(t1a, t1b), (t2aa, t2ab, t2bb): amplitudes of an RHF or UHF reference"""
        if self._ueris is None:
            raise RuntimeError("No amplitudes in spin blocks: run kernel() for an RHF or UHF reference")
        if self._blocks is None:
            self._blocks = uccsd.to_spin_blocks(*self._full, self._ueris.nocc, self._ueris.nvir)
        return self._blocks

    @property
    def e_tot(self):
        return None if self.e_corr is None else self._scf.e_tot + self.e_corr

    def _real(self, e, what):
        if abs(e.imag) > 1e-5:
            logger.warn(self, "Imaginary part of the %s energy: %.1e hartree", what, e.imag)
        return float(e.real)

    def kernel(self):
        log = logger.new_logger(self)
        t0 = (logger.process_clock(), logger.perf_counter())
        self._clear()
        if isinstance(self._scf, ghf.GHF):
            code = _SpinOrbitals
            eris = self._full_eris = _ERIs(self._scf, self.frozen, self.auxbasis, log)
        else:
            code = uccsd
            eris = self._ueris = uccsd._UERIs(self._scf, self.frozen, self.auxbasis, log)
        t1, t2 = code.initial_amps(eris)
        amp = code.pack(t1, t2)
        e = code.energy(eris, t1, t2)
        self.emp2 = self._real(e, "MP2")
        log.info("E_corr(MP2) = %.15g", self.emp2)
        log.timer("London CCSD integrals", *t0)
        adiis = lib.diis.DIIS(self)
        adiis.space = self.diis_space
        for self.cycles in range(1, self.max_cycle + 1):
            new = code.pack(*code.update_amps(eris, t1, t2))
            norm = np.linalg.norm(new - amp)
            amp = adiis.update(new) if new.size else new
            t1, t2 = code.unpack(amp, eris.nocc, eris.nvir)
            last, e = e, code.energy(eris, t1, t2)
            log.info("cycle = %d  E_corr(CCSD) = %.15g  dE = %.3g  norm(d t1,t2) = %.3g",
                     self.cycles, e.real, (e - last).real, norm)
            if abs(e - last) < self.conv_tol and norm < self.conv_tol_normt:
                self.converged = True
                break
        self.e_corr = self._real(e, "CCSD")
        self.e_corr_imag = float(e.imag)
        if code is uccsd:
            self._blocks = t1, t2
        else:
            self._full = t1, t2
        self._solved = self._scf._solution()
        log.timer("London CCSD", *t0)
        if not self.converged:
            log.warn("CCSD has not converged in %d cycles", self.max_cycle)
        log.note("E(CCSD) = %.15g  E_corr = %.15g  T1 diagnostic = %.4f",
                 self.e_tot, self.e_corr, self.t1_diagnostic())
        return self.e_corr

    def t1_diagnostic(self):
        """|t1| / sqrt(2 N) with spin-orbital amplitudes of N electrons. For a
        closed shell this is the value of Lee and Taylor."""
        t1 = self.spin_blocks()[0] if self._full is None else (self.t1,)
        return float(sum(np.linalg.norm(x)**2 for x in t1)**.5 / max(2 * sum(len(x) for x in t1), 1)**.5)

    def _check(self):
        if not self.converged:
            raise RuntimeError("The CCSD calculation has not converged")
        self._scf.check_solution()
        if self._scf._solution() != self._solved:
            raise RuntimeError("The SCF calculation is not that of the amplitudes. Run kernel() again.")

    def make_rdm1(self, relaxed=True):
        """One-particle density matrix of CCSD in the atomic orbitals, Hartree-Fock
        included, with the shape and the conventions of mf.make_rdm1(). See
        MP2.make_rdm1 for relaxed. (T) is not included."""
        from pyscf.london import ccsd_density
        self._check()
        return ccsd_density.make_rdm1(self, relaxed)

    def ccsd_t(self):
        """The energy correction (T), to be added to e_tot"""
        self._check()
        t0 = (logger.process_clock(), logger.perf_counter())
        et = complex(triples_energy(self._eris, self.t1, self.t2) if self._ueris is None else
                     uccsd.triples_energy(self._ueris, *self.spin_blocks()))
        self.e_t_imag = et.imag
        et = self._real(et, "(T)")
        logger.timer(self, "London CCSD(T)", *t0)
        logger.note(self, "E(CCSD(T)) = %.15g  E(T) = %.15g", self.e_tot + et, et)
        return et

    def EOMEE(self, nroots=1, delta_ms=0, follow=None):
        """Excitation energies with EOM-CCSD, see pyscf.london.eom_ccsd"""
        from pyscf.london import eom_ccsd
        return eom_ccsd.EOMEE(self, nroots, delta_ms, follow)
