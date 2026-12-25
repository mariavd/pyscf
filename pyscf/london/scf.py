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

"""Hartree-Fock in a uniform finite magnetic field with London orbitals"""

import numpy as np
import scipy.linalg
from pyscf.lib import logger
from pyscf.scf import hf, uhf, ghf
from pyscf.london import int1e, int3c, symm
from pyscf.london.df import LondonDF


class _LondonSCF:
    """
    Attributes:
        B : magnetic field vector in atomic units (1 au = 235052 T)
        origin : gauge origin; energies do not depend on it
        with_df : density fitting object. J and K are always density fitted;
            with_df.auxbasis selects the auxiliary basis.

    Without further settings the orbitals of lowest energy are occupied in
    every iteration. In a strong field, where states cross, a particular state
    is obtained with follow_orbitals or occupy_blocks. pyscf.scf.addons.smearing
    chooses the occupation numbers itself and overrides both of them. For UHF
    and UKS it needs fix_spin=True to keep the numbers of alpha and beta
    electrons, because the orbital energies contain the Zeeman energy.
    """
    _keys = {"B", "origin", "with_df"}
    _follow = None
    _blocks = None

    @property
    def B(self):
        return self._B

    @B.setter
    def B(self, val):
        val = np.array(val, dtype=float)
        if val.shape != (3,):
            raise ValueError("B must be a vector with 3 components")
        self._B = val

    def __init__(self, mol, B, origin=(0, 0, 0)):
        self.B = B
        self.origin = np.array(origin, dtype=float)
        self.with_df = LondonDF(mol, self.B, self.origin)
        self._init_scf(mol)
        # get_jk is not incremental
        self.direct_scf = False

    def build(self, mol=None):
        self._sync_df()
        return super().build(mol)

    def _sync_df(self):
        """mol, B or origin may have been modified after initialization. The
        density fitting object evaluates its integrals again if necessary."""
        mydf = self.with_df
        mydf.mol = self.mol
        mydf.B = self.B.copy()
        mydf.origin = np.array(self.origin, dtype=float)
        return mydf

    def copy(self):
        new = super().copy()
        new.B = self.B
        new.origin = np.array(self.origin, dtype=float)
        new.with_df = self.with_df.copy()
        return new

    def reset(self, mol=None):
        self.with_df.reset(mol)
        return super().reset(mol)

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, "London orbitals, B = %s au, gauge origin = %s bohr",
                    self.B, self.origin)
        logger.info(self, "auxiliary basis = %s", self.with_df.auxbasis)
        return self

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        if only_dfj:
            raise NotImplementedError("Exact exchange with London orbitals")
        if with_df is not None:
            if not isinstance(with_df, LondonDF):
                raise TypeError("with_df must be a LondonDF object")
            self.with_df = with_df
        elif auxbasis is not None:
            self.with_df.auxbasis = auxbasis
            self.with_df.reset()
        return self

    def _hcore_1c(self, mol):
        if hasattr(self, "mm_mol") or hasattr(self, "with_solvent"):
            raise NotImplementedError("Solvent or MM charges with London orbitals")
        return (int1e.get_kin(mol, self.B, self.origin) +
                int3c.get_nuc(mol, self.B, self.origin))

    def get_hcore(self, mol=None):
        return self._hcore_1c(self.mol if mol is None else mol)

    def get_ovlp(self, mol=None):
        return int1e.get_ovlp(self.mol if mol is None else mol, self.B, self.origin)

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None):
        if omega:
            raise NotImplementedError("Range-separated Coulomb operator with London orbitals")
        if mol is not None and mol is not self.mol:
            raise NotImplementedError("get_jk for a different molecule")
        if dm is None:
            dm = self.make_rdm1()
        return self._sync_df().get_jk(dm, hermi, with_j, with_k)

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        return self.get_jk(mol, dm, hermi, with_k=False, omega=omega)[0]

    def get_k(self, mol=None, dm=None, hermi=1, omega=None):
        return self.get_jk(mol, dm, hermi, with_j=False, omega=omega)[1]

    def follow_orbitals(self, mo_coeff=None, mo_occ=None, update=False):
        """Maximum overlap method: occupy the orbitals with the largest overlap
        with the given occupied orbitals (default: the present ones) instead of
        those of lowest energy.

        The reference can come from another field strength, geometry or
        occupation pattern in the same basis set. With update=True the
        reference is replaced by the occupied orbitals of each iteration; the
        state can then drift away from it. mf.aufbau() returns to the orbitals
        of lowest energy.
        """
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if mo_occ is None:
            mo_occ = self.mo_occ
        if mo_coeff is None or mo_occ is None:
            raise ValueError("No orbitals to follow")
        mo_coeff, mo_occ = np.asarray(mo_coeff), np.asarray(mo_occ)
        if mo_coeff.shape[-1:] != mo_occ.shape[-1:] or mo_coeff.ndim != mo_occ.ndim + 1:
            raise ValueError("mo_coeff and mo_occ do not match")
        full = 2 if isinstance(self, hf.RHF) else 1
        if not np.all((mo_occ == 0) | (mo_occ == full)):
            raise ValueError("Fractional occupation numbers cannot be followed")
        # as in occupy_blocks: the state followed has the electrons of this
        # calculation, per spin for UHF and UKS
        if isinstance(self, uhf.UHF):
            nelec = tuple(int(x) for x in self.nelec)
        elif isinstance(self, ghf.GHF):
            nelec = (self.mol.nelectron,)
        else:
            nelec = (self.mol.nelectron // 2,)
        nocc = tuple(int(x) for x in np.atleast_2d(mo_occ > 0).sum(axis=1))
        if nocc != nelec:
            raise ValueError("%s occupied orbitals to follow, expected %s" % (nocc, nelec))
        self._follow = (mo_coeff.copy(), mo_occ.copy(), bool(update))
        self._blocks = None
        return self

    def occupy_blocks(self, nocc):
        """Fix the number of occupied orbitals of each symmetry.

        Linear molecule with the field along its axis (or no field): the keys of
        nocc are the quantum numbers m of the angular momentum along the field;
        negative m is lowered by the field. All atoms in a plane perpendicular
        to the field: the keys are 1 for orbitals that are symmetric in this
        plane and -1 for antisymmetric ones (pi). The values are the numbers of
        orbitals, for UHF and UKS pairs (alpha, beta). Orbitals of different
        symmetry do not mix.
        """
        if isinstance(self, ghf.GHF):
            raise NotImplementedError("occupy_blocks for GHF; use UHF")
        unrestricted = isinstance(self, uhf.UHF)
        blocks = {}
        for key, n in dict(nocc).items():
            n = tuple(n) if unrestricted else (n,)
            if len(n) != (2 if unrestricted else 1) or any(x != int(x) or x < 0 for x in n):
                raise ValueError("Occupation %s of the block %s" % (nocc[key], key))
            blocks[int(key)] = tuple(int(x) for x in n)
        total = tuple(sum(x) for x in zip(*blocks.values()))
        nelec = tuple(self.nelec) if unrestricted else (self.mol.nelectron // 2,)
        if total != nelec:
            raise ValueError("%s occupied orbitals in the blocks, expected %s" % (total, nelec))
        unknown = set(blocks) - set(symm.block_basis(self.mol, self.B, self.origin))
        if unknown:
            raise ValueError("No orbitals of symmetry %s" % sorted(unknown))
        self._blocks = blocks
        self._follow = None
        return self

    def aufbau(self):
        """Occupy the lowest orbitals again"""
        self._blocks = self._follow = None
        return self

    def get_occ(self, mo_energy=None, mo_coeff=None):
        if self._follow is None and self._blocks is None:
            return super().get_occ(mo_energy, mo_coeff)
        if mo_energy is None:
            mo_energy = self.mo_energy
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        e, c = np.asarray(mo_energy), np.asarray(mo_coeff)
        mo_occ = np.zeros(e.shape)
        s = self.get_ovlp()
        # restricted and general orbitals like a single spin
        es, cs, occs = e.reshape(-1, e.shape[-1]), c.reshape((-1,) + c.shape[-2:]), mo_occ.reshape(-1, e.shape[-1])
        full = 2 if isinstance(self, hf.RHF) else 1
        if self._follow is not None:
            c0, occ0, update = self._follow
            if c0.shape[:-1] != c.shape[:-1]:
                raise ValueError("The orbitals to follow are of a different basis set or method")
            for cr, nr, ci, oi in zip(c0.reshape((-1,) + c0.shape[-2:]), occ0.reshape(-1, occ0.shape[-1]), cs, occs):
                ref = cr[:, nr > 0]
                weight = np.linalg.norm(ref.conj().T.dot(s).dot(ci), axis=0)
                oi[np.argsort(-weight, kind="stable")[:ref.shape[1]]] = full
            if update:
                self._follow = (c.copy(), mo_occ.copy(), True)
        else:
            basis = symm.block_basis(self.mol, self.B, self.origin)
            keys = list(basis)
            for spin, (ei, ci, oi) in enumerate(zip(es, cs, occs)):
                weight = [np.linalg.norm(basis[k].conj().T.dot(s).dot(ci), axis=0) for k in keys]
                label = np.argmax(weight, axis=0)
                for k, n in self._blocks.items():
                    idx = np.where(label == keys.index(k))[0]
                    if len(idx) < n[spin]:
                        raise RuntimeError("Fewer than %d orbitals of symmetry %d" % (n[spin], k))
                    oi[idx[np.argsort(ei[idx], kind="stable")[:n[spin]]]] = full
        logger.debug(self, "occupied orbitals: %s", [np.where(x > 0)[0] for x in occs])
        return mo_occ

    def _eigh(self, h, s, overwrite=False, x=None):
        if self._blocks is None:
            return super()._eigh(h, s, overwrite, x)
        e, c = [], []
        for u in symm.block_basis(self.mol, self.B, self.origin).values():
            ei, ci = scipy.linalg.eigh(u.conj().T.dot(h).dot(u))
            e.append(ei)
            c.append(u.dot(ci))
        e = np.hstack(e)
        idx = np.argsort(e, kind="stable")
        return e[idx], np.hstack(c)[:, idx]

    def angular_momentum_matrix(self, center=(0, 0, 0)):
        """Canonical angular momentum (r - center) x p, shape (3,nao,nao)"""
        return int1e.get_angmom(self.mol, self.B, self.origin, center)

    def _not_available(self, *args, **kwargs):
        raise NotImplementedError("Not available with London orbitals")

    # These methods would use integrals over field-free orbitals
    nuc_grad_method = Gradients = _not_available
    analyze = dip_moment = quad_moment = _not_available
    stability = newton = soscf = _not_available
    x2c = x2c1e = sfx2c1e = _not_available
    to_rhf = to_uhf = to_ghf = to_rks = to_uks = to_gks = to_ks = _not_available
    convert_from_ = to_gpu = _not_available
    init_guess_by_chkfile = init_guess_by_sap = init_guess_by_vsap = _not_available
    PCM = COSMO = ddCOSMO = DDCOSMO = ddPCM = DDPCM = SMD = QMMM = _not_available
    Hessian = MP2 = DFMP2 = CISD = CCSD = CASCI = CASSCF = _not_available


class RHF(_LondonSCF, hf.RHF):
    __doc__ = "Closed-shell Hartree-Fock\n" + _LondonSCF.__doc__

    def _init_scf(self, mol):
        if mol.spin != 0:
            raise ValueError("RHF needs a closed-shell molecule; use GHF")
        hf.RHF.__init__(self, mol)

    def build(self, mol=None):
        if (self.mol if mol is None else mol).spin != 0:
            raise ValueError("Closed-shell method for a molecule with unpaired electrons")
        return super().build(mol)


def spin_frame(B):
    """Spin functions (columns) quantized along the field: first alpha, against
    the field and lower in energy, then beta. Without a field, up and down."""
    b = np.linalg.norm(B)
    if b == 0:
        return np.eye(2, dtype=complex)
    bx, by, bz = np.asarray(B) / b
    return np.linalg.eigh([[bz, bx - 1j*by], [bx + 1j*by, -bz]])[1]


class UHF(_LondonSCF, uhf.UHF):
    __doc__ = ("Unrestricted Hartree-Fock with the spin Zeeman term.\n\n"
               "The spin is quantized along the field. Alpha electrons have their spin\n"
               "against the field, the lower Zeeman level: E = E(orbital) - |B| (N_alpha -\n"
               "N_beta) / 2. The numbers of electrons are those of mol.spin, or are set with\n"
               "mf.nelec = (N_alpha, N_beta); each of them is a calculation of its own.\n" +
               _LondonSCF.__doc__)

    def _init_scf(self, mol):
        uhf.UHF.__init__(self, mol)

    def get_hcore(self, mol=None):
        """hcore -/+ |B|/2 for alpha and beta spin, (2,nao,nao)"""
        mol = self.mol if mol is None else mol
        h = self._hcore_1c(mol)
        z = .5 * np.linalg.norm(self.B) * int1e.get_ovlp(mol, self.B, self.origin)
        return np.array([h - z, h + z])

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None:
            dm = self.make_rdm1()
        if h1e is None:
            h1e = self.get_hcore()
        dm = np.asarray(dm)
        if dm.ndim == 2:
            dm = np.array([dm, dm]) * .5
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        e, e2 = super().energy_elec(dm, (h1e[0] + h1e[1]) * .5, vhf)
        zeeman = np.einsum("ij,ji->", (h1e[0] - h1e[1]) * .5, dm[0] - dm[1]).real
        self.scf_summary["e1"] += zeeman
        return e + zeeman, e2

    def _to_two_component(self, new):
        u = spin_frame(self.B)
        new.with_df = self.with_df.copy()
        new.converged, new.e_tot = self.converged, self.e_tot
        if self.mo_coeff is not None:
            e = np.hstack(self.mo_energy)
            idx = np.argsort(e, kind="stable")
            new.mo_energy = e[idx]
            new.mo_occ = np.hstack(self.mo_occ)[idx]
            new.mo_coeff = np.hstack([np.kron(u[:, i:i+1], self.mo_coeff[i]) for i in (0, 1)])[:, idx]
        return new

    def to_ghf(self):
        """The same state as a GHF object, for example as the starting point of
        a calculation in which the spin is free to turn"""
        return self._to_two_component(GHF(self.mol, self.B, self.origin))


class GHF(_LondonSCF, ghf.GHF):
    __doc__ = "Two-component Hartree-Fock with the spin Zeeman term\n" + _LondonSCF.__doc__

    def _init_scf(self, mol):
        ghf.GHF.__init__(self, mol)

    def get_init_guess(self, mol=None, key="minao", **kwargs):
        """Unpaired spins (mol.spin) start antiparallel to the field, in the
        lower Zeeman level (along z without a field). In a weak field the
        iterations would otherwise converge to either level. In a strong field
        the ground state may have more unpaired spins than mol.spin."""
        dm = super().get_init_guess(mol, key, **kwargs)
        b = np.linalg.norm(self.B)
        if key.lower() in ("1e", "hcore"):
            return dm
        axis = self.B / b if b > 0 else np.array([0., 0., -1.])
        mol = self.mol if mol is None else mol
        nao = mol.nao
        bx, by, bz = axis * mol.spin / max(mol.nelectron, 1)
        spin = np.array([[1 - bz, -bx + 1j*by], [-bx - 1j*by, 1 + bz]])
        return np.kron(spin * .5, dm[:nao, :nao] + dm[nao:, nao:])

    def get_hcore(self, mol=None):
        """hcore + B.s"""
        if mol is None:
            mol = self.mol
        h = self._hcore_1c(mol)
        s = int1e.get_ovlp(mol, self.B, self.origin)
        bx, by, bz = self.B * .5
        return np.block([[h + bz*s, (bx - 1j*by)*s],
                         [(bx + 1j*by)*s, h - bz*s]])

    def get_ovlp(self, mol=None):
        s = _LondonSCF.get_ovlp(self, mol)
        return scipy.linalg.block_diag(s, s)
