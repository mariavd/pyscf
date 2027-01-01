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
Density-fitted MP2 with London orbitals: energies and one-particle density matrices

The references are london.RHF, UHF and GHF. Their orbitals are split into
spaces that the Coulomb operator does not mix: alpha and beta spin for RHF and
UHF, one space of two-component orbitals for GHF. In every space

    B[P,p,q] = sum_ij C*_ip (P|ij) C_jq,    (pq|rs) = sum_P B[P,p,q] B[P,r,s]

The auxiliary functions are real, therefore B[P,q,p] = B[P,p,q]^* and there is
no complex conjugation in (pq|rs). The Zeeman energy is contained in the
orbital energies of UHF and GHF.

The auxiliary basis of the correlation energy is large_auxbasis(mol), a larger one than
that of the SCF calculation. With the keyword auxbasis

    auxbasis="scf"     the auxiliary basis and integrals of the SCF calculation: faster
                       and with less memory
    auxbasis=...       any other auxiliary basis, a name or a dictionary

Largest errors of the MP2 and CCSD correlation energies of two states of the carbon
atom at 0.3 au, all electrons correlated, in millihartree, in uncontracted
aug-cc-pVTZ without and with additional d and g functions:

                                  aug-cc-pVTZ     with d and g
    "scf", default of the SCF     0.00   0.08     0.54   0.37
    "aug-cc-pv5z-ri"              0.11   0.05     0.11   0.05
    large_auxbasis(mol)           0.00   0.00     0.00   0.00

The default of the SCF calculation stops at too low angular momenta, for every ratio
of the exponents. Sets for valence correlation such as "aug-cc-pv5z-ri" have no tight
functions for the 1s electrons, which costs millihartrees in core-valence basis sets.
They are good for a frozen core. Energy differences are less sensitive.

The orbital energies are those of the SCF calculation. With two different auxiliary
bases the excitation energies of EOM-CCSD have errors of up to 0.1 millihartree, and
relations between states, such as the Zeeman splitting, hold only approximately. Use the
large set in the SCF calculation as well for consistent results:

    mf = london.UHF(mol, B).density_fit(large_auxbasis(mol))
"""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, uhf, ghf
from pyscf.dft import rks
from pyscf.london import int1e
from pyscf.london.df import LondonDF


class Space:
    """Canonical orbitals of one space, occupied ones first

    Attributes:
        mo_coeff : (nao,nmo), or (2*nao,nmo) for two-component orbitals
        mo_energy : diagonal of the Fock matrix
        nocc : number of correlated occupied orbitals
        frozen_coeff, frozen_energy : occupied orbitals that are not correlated
        spin : for two-component orbitals of a collinear state the spin of every
            orbital, 1 or -1, otherwise None
    """
    spin = None

    def __init__(self, mo_coeff, mo_energy, nocc, frozen_coeff, frozen_energy):
        self.mo_coeff = mo_coeff
        self.mo_energy = mo_energy
        self.nocc = nocc
        self.frozen_coeff = frozen_coeff
        self.frozen_energy = frozen_energy

    def transform(self, eri, bra, ket, bra_coeff=None):
        """(P|ij) of the atomic orbitals to B[P,bra,ket]; bra_coeff replaces mo_coeff
        for the bra"""
        nao = eri.shape[1]
        left = self.mo_coeff if bra_coeff is None else bra_coeff
        out = 0
        for s in range(0, self.mo_coeff.shape[0], nao):
            out = out + lib.einsum("ip,Pij,jq->Ppq", left[s:s+nao, bra].conj(), eri,
                                   self.mo_coeff[s:s+nao, ket])
        return out


def _nfrozen(mf, frozen, nocc):
    frozen = 0 if frozen is None else frozen
    frozen = tuple(frozen) if np.ndim(frozen) else (frozen,) * len(nocc)
    if len(frozen) != len(nocc) or any(x != int(x) or x < 0 or x > n for x, n in zip(frozen, nocc)):
        raise ValueError("frozen = %s for %s occupied orbitals" % (frozen, nocc))
    return [int(x) for x in frozen]


def _spin_matrix(mf):
    """Matrix (+1 and -1) of the spin along the field. Without a field the direction is
    the one in which the spin density of a GHF state is largest."""
    from pyscf.london.scf import spin_frame
    s = int1e.get_ovlp(mf.mol, mf.B, mf.origin)
    u = spin_frame(mf.B)
    axis = (np.outer(u[:, 0], u[:, 0].conj()) - np.outer(u[:, 1], u[:, 1].conj()))
    if not np.any(mf.B):
        n = len(s)
        p = np.asarray(mf.make_rdm1()).reshape(2, n, 2, n).transpose(0, 2, 1, 3)
        pauli = np.array((((0, 1), (1, 0)), ((0, -1j), (1j, 0)), ((1, 0), (0, -1))))
        m = lib.einsum("xts,stpq->xpq", pauli, p).dot(s)
        w, v = np.linalg.eigh(np.einsum("xpq,yqp->xy", m, m).real)
        if w[-1] > 1e-8:
            axis = np.einsum("x,xst->st", v[:, -1], pauli)
    return np.kron(axis, s)


def _separate_spins(sz, c, e, tol):
    """Rotate orbitals of one set, all occupied or all virtual ones, to spin
    eigenstates. Orbitals of the same energy can be mixtures of both spins.

    Returns:
        orbitals, energies and spins, or None if the set is not invariant under the
        rotation of the spin. The deviation is quadratic in the errors of the orbitals.
    """
    w, x = np.linalg.eigh(c.conj().T.dot(sz).dot(c))
    if abs(abs(w) - 1).max(initial=0) > tol**2:
        return None
    f = (x.conj().T * e).dot(x)
    if abs(f[np.ix_(w > 0, w < 0)]).max(initial=0) > tol:
        return None
    energy, out = np.zeros(len(e)), np.zeros_like(x)
    for idx in (np.where(w > 0)[0], np.where(w < 0)[0]):
        energy[idx], y = np.linalg.eigh(f[np.ix_(idx, idx)])
        out[:, idx] = x[:, idx].dot(y)
    order = np.argsort(energy, kind="stable")
    return c.dot(out[:, order]), energy[order], np.sign(w[order]).astype(int)


def reference_spaces(mf, frozen=None, tol=1e-4):
    """The spaces of a converged SCF calculation. The Fock matrix is evaluated
    again: mo_energy may contain a level shift, and the working equations hold
    only if the matrix is diagonal.

    The orbitals of a collinear GHF state are made eigenfunctions of the spin along
    the field, and Space.spin contains their spins."""
    check_method(mf)
    mf.check_solution()
    full = 2 if isinstance(mf, hf.RHF) else 1
    c, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    if not np.all((occ == 0) | (occ == full)):
        raise NotImplementedError("Correlation methods with fractional occupation numbers")
    dm = mf.make_rdm1()
    fock = np.asarray(mf.get_hcore()) + np.asarray(mf.get_veff(dm=dm))
    if isinstance(mf, uhf.UHF):
        parts = list(zip(c, occ, fock))
    elif isinstance(mf, hf.RHF):
        parts = [(c, occ, fock)] * 2
    else:
        parts = [(c, occ, fock)]
    nfrozen = _nfrozen(mf, frozen, [np.count_nonzero(x[1]) for x in parts])
    spaces = []
    for (ci, ni, fi), nf in zip(parts, nfrozen):
        f = ci.conj().T.dot(fi).dot(ci)
        e = f.diagonal().real
        off = abs(f - np.diag(f.diagonal())).max(initial=0)
        if off > tol:
            raise RuntimeError("The orbitals are not canonical: the largest off-diagonal element "
                               "of the Fock matrix is %.1e. Converge the SCF calculation more "
                               "tightly." % off)
        i, a = np.where(ni > 0)[0], np.where(ni == 0)[0]
        i, a = i[np.argsort(e[i], kind="stable")], a[np.argsort(e[a], kind="stable")]
        co, eo, cv, ev, spin = ci[:, i], e[i], ci[:, a], e[a], None
        if isinstance(mf, ghf.GHF):
            sz = _spin_matrix(mf)
            sets = [_separate_spins(sz, co, eo, tol), _separate_spins(sz, cv, ev, tol)]
            if None not in sets:
                (co, eo, so), (cv, ev, sv) = sets
                spin = np.append(so[nf:], sv)
        spaces.append(Space(np.hstack([co[:, nf:], cv]), np.append(eo[nf:], ev), len(i) - nf,
                            co[:, :nf], eo[:nf]))
        spaces[-1].spin = spin
    occupied = np.hstack([s.mo_energy[:s.nocc] for s in spaces])
    virtual = np.hstack([s.mo_energy[s.nocc:] for s in spaces])
    if occupied.size and virtual.size:
        # the spins are conserved for RHF and UHF: gaps within each space
        gap = min([s.mo_energy[s.nocc:].min() - s.mo_energy[:s.nocc].max() for s in spaces
                   if 0 < s.nocc < s.mo_energy.size], default=1)
        if gap < 1e-2:
            logger.warn(mf, "Gap between occupied and virtual orbitals: %.4f hartree. The "
                        "perturbation series may not converge for this state.", gap)
    return spaces


def fitting(mf, auxbasis=None):
    """Density fitting for the correlation energy. auxbasis: None for large_auxbasis(mol),
    "scf" for that of the SCF calculation, or another auxiliary basis"""
    if isinstance(auxbasis, str) and auxbasis.lower() == "scf":
        return mf._sync_df()
    if auxbasis is None:
        auxbasis = large_auxbasis(mf.mol)
    return LondonDF(mf.mol, mf.B, mf.origin, auxbasis)


def large_auxbasis(mol, beta=1.8):
    """Even-tempered auxiliary basis for correlation energies with all electrons

    Args:
        beta : ratio of successive exponents. A smaller value gives a larger set.

    Returns:
        basis functions for every kind of atom of mol, to be used as auxbasis. They hold
        the products of all basis functions, up to the sum of the angular momenta.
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
        out[symbol] = []
        for l in range(2 * max(shells, default=-1) + 1):
            pairs = [(a, b) for la, a in shells.items() for lb, b in shells.items()
                     if abs(la - lb) <= l <= la + lb]
            low = min(a[0] + b[0] for a, b in pairs)
            high = max(2 * (a[1] * b[1])**.5 for a, b in pairs)
            n = int(np.ceil(np.log(high / low) / np.log(beta))) + 1
            out[symbol] += [[l, [low * beta**k, 1.]] for k in range(max(n, 1))]
    return out


def mo_factors(with_df, spaces, bra, ket):
    """B[P,bra,ket] for every space; bra and ket are "o", "v" or "a" (all)"""
    sl = [{"o": slice(0, s.nocc), "v": slice(s.nocc, None), "a": slice(None)} for s in spaces]
    out = [[] for s in spaces]
    for eri in with_df.loop():
        for k, s in enumerate(spaces):
            if k and s.mo_coeff is spaces[0].mo_coeff:  # RHF
                continue
            out[k].append(s.transform(eri, sl[k][bra], sl[k][ket]))
    out = [np.concatenate(x) if x else None for x in out]
    return [out[0] if x is None else x for x in out]


def check_method(mf):
    if isinstance(mf, rks.KohnShamDFT):
        raise NotImplementedError("Correlation methods with Kohn-Sham orbitals")
    if not getattr(mf, "london_orbitals", False):
        raise TypeError("The reference must be a london.RHF, UHF or GHF object")


class MP2(lib.StreamObject):
    """Second-order Moller-Plesset perturbation theory

    Args:
        mf : converged london.RHF, UHF or GHF object
        frozen : number of uncorrelated occupied orbitals, the lowest ones, per
            spin for RHF and UHF (or a pair), two-component orbitals for GHF.
            Default: all electrons are correlated.
        auxbasis : auxiliary basis for the correlation energy, see the module mp2.
            Default: large_auxbasis(mol); "scf" for that of the SCF calculation.

    Attributes:
        e_corr, e_tot : correlation and total energy
        e_corr_ss, e_corr_os : same-spin and opposite-spin parts (RHF, UHF)
    """
    _keys = {"mol", "frozen", "auxbasis", "e_corr", "e_corr_ss", "e_corr_os"}

    def __init__(self, mf, frozen=None, auxbasis=None):
        check_method(mf)
        self._scf = mf
        self.mol = mf.mol
        self.verbose = mf.verbose
        self.stdout = mf.stdout
        self.max_memory = mf.max_memory
        self.frozen = frozen
        self.auxbasis = auxbasis
        self.e_corr = self.e_corr_ss = self.e_corr_os = None

    @property
    def e_tot(self):
        return None if self.e_corr is None else self._scf.e_tot + self.e_corr

    def kernel(self):
        t0 = (logger.process_clock(), logger.perf_counter())
        self.e_corr = self.e_corr_ss = self.e_corr_os = None
        mf = self._scf
        spaces = reference_spaces(mf, self.frozen)
        bov = mo_factors(fitting(mf, self.auxbasis), spaces, "o", "v")
        # E = 1/4 sum |<ij||ab>|^2 / (e_i + e_j - e_a - e_b) in spin orbitals
        same = opposite = 0.
        for k, sk in enumerate(spaces):
            for l, sl in enumerate(spaces[:k+1]):
                ek, el = sk.mo_energy, sl.mo_energy
                eab = ek[sk.nocc:, None] + el[sl.nocc:]
                if eab.size == 0:
                    continue
                for i in range(sk.nocc):
                    for j in range(i if k == l else sl.nocc):
                        v = bov[k][:, i].T.dot(bov[l][:, j])  # (ia|jb)
                        d = ek[i] + el[j] - eab
                        if k == l:
                            same += .5 * (abs(v - v.T)**2 / d).sum()
                        else:
                            opposite += (abs(v)**2 / d).sum()
        self.e_corr = float(same + opposite)
        if len(spaces) == 2:
            self.e_corr_ss, self.e_corr_os = float(same), float(opposite)
        logger.timer(self, "London MP2", *t0)
        logger.note(self, "E(MP2) = %.15g  E_corr = %.15g", self.e_tot, self.e_corr)
        return self.e_corr
    def make_rdm1(self, relaxed=True):
        """One-particle density matrix of the atomic orbitals, Hartree-Fock included,
        with the shape and the conventions of mf.make_rdm1()

        relaxed=True: with the response of the orbitals. Tr(h dm) is then the
        derivative of e_tot for any one-electron perturbation h in this basis.
        relaxed=False: from the first-order wave function alone.
        """
        from pyscf.london import density
        if self.e_corr is None:
            self.kernel()
        return density.mp2_rdm1(self, relaxed)

