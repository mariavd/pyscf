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
from pyscf.scf import hf, ghf
from pyscf.london import int1e, int3c
from pyscf.london.df import LondonDF


class _LondonSCF:
    """
    Attributes:
        B : magnetic field vector in atomic units (1 au = 235052 T)
        origin : gauge origin; energies do not depend on it
        with_df : density fitting object. J and K are always density fitted;
            with_df.auxbasis selects the auxiliary basis.
    """
    _keys = {"B", "origin", "with_df"}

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
