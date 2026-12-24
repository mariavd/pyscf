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


"""Kohn-Sham DFT in a uniform finite magnetic field with London orbitals

The functionals are the ordinary ones: they do not depend on the current
density. LDA, GGA and global hybrids are available.
"""

import numpy as np
from pyscf import lib
from pyscf.dft import rks, uks, gks
from pyscf.pbc.dft import numint as pnumint
from pyscf.pbc.dft import numint2c as pnumint2c
from pyscf.london import scf
from pyscf.london.int1e import atom_phases


def eval_ao(mol, coords, B, origin=(0, 0, 0), deriv=0, non0tab=None, cutoff=None):
    """London orbitals chi exp(-i A_mu.r) on a grid

    Returns:
        Complex array of shape (ngrids,nao) for deriv=0, or (4,ngrids,nao) with
        the orbitals and their x, y, z derivatives for deriv=1
    """
    if deriv not in (0, 1):
        raise NotImplementedError("deriv = %s" % deriv)
    kind = "cart" if mol.cart else "sph"
    ao = mol.eval_gto("GTOval_%s_deriv%d" % (kind, deriv), coords,
                      non0tab=non0tab, cutoff=cutoff)
    ao = ao.reshape(-1, len(coords), mol.nao).transpose(0, 2, 1)
    a = atom_phases(mol, B, origin)
    phase = np.exp(-1j * a.dot(np.asarray(coords).T))
    out = np.empty(ao.shape, dtype=np.complex128)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        for x in range(len(ao)):
            np.multiply(ao[x, p0:p1], phase[ia], out=out[x, p0:p1])
        for x in range(1, len(ao)):
            out[x, p0:p1] -= 1j * a[ia, x-1] * out[0, p0:p1]
    out = out.transpose(0, 2, 1)
    return out[0] if deriv == 0 else out


class _LondonNumInt:
    B = np.zeros(3)
    origin = np.zeros(3)

    def eval_ao(self, mol, coords, kpt=None, deriv=0, relativity=0, shls_slice=None,
                non0tab=None, cutoff=None, out=None, verbose=None):
        assert shls_slice is None
        return eval_ao(mol, coords, self.B, self.origin, deriv, non0tab, cutoff)

    def get_rho(self, mol, dm, grids, max_memory=2000):
        """Electron density on the grid"""
        nao = mol.nao
        dm = np.asarray(dm)
        if dm.ndim == 3:
            dm = dm.sum(axis=0)
        if dm.shape[-1] == nao * 2:
            dm = dm[:nao, :nao] + dm[nao:, nao:]
        rho = [pnumint.eval_rho(mol, ao, dm, mask, "LDA", hermi=1)
               for ao, _, mask, _, _ in self.block_loop(mol, grids, nao, 0,
                                                        max_memory=max_memory)]
        return np.hstack(rho)


class NumInt(_LondonNumInt, pnumint.NumInt):
    """Numerical integration for London orbitals"""


class NumInt2C(_LondonNumInt, pnumint2c.NumInt2C):
    """
    Numerical integration for two-component London orbitals. The functional
    depends on the density and on the spin density along the magnetic field
    (along z without a field).
    """
    def _spin_axes(self):
        """Eigenvectors of sigma.B in columns, spin parallel to B first"""
        b = np.linalg.norm(self.B)
        if b == 0:
            return np.eye(2)
        bx, by, bz = np.asarray(self.B) / b
        return np.linalg.eigh([[-bz, -bx + 1j*by], [-bx - 1j*by, bz]])[1]

    def get_vxc(self, mol, grids, xc_code, dms, spin=0, relativity=0, hermi=1,
                kpt=None, kpts_band=None, max_memory=2000, verbose=None):
        if self.collinear[0] != "c":
            raise NotImplementedError("collinear = %s" % self.collinear)
        dms = np.asarray(dms)
        assert dms.ndim == 2
        nao = mol.nao
        u = self._spin_axes()
        dm = dms.reshape(2, nao, 2, nao)
        dm = lib.einsum("sa,sptq,tb->apbq", u.conj(), dm, u).reshape(dms.shape)
        ni = self._to_numint1c()
        n, exc, v = ni.nr_uks(mol, grids, xc_code, (dm[:nao, :nao], dm[nao:, nao:]),
                              relativity, hermi, None, None, max_memory, verbose)
        vmat = np.einsum("sa,apq,ta->sptq", u, v, u.conj())
        return n.sum(), exc, vmat.reshape(dms.shape)
    nr_vxc = nr_gks_vxc = get_vxc

    def _to_numint1c(self):
        ni = NumInt()
        ni.B, ni.origin, ni.omega = self.B, self.origin, self.omega
        return ni


class _LondonKS:
    def __init__(self, mol, B, xc="LDA,VWN", origin=(0, 0, 0)):
        self.xc = xc
        super().__init__(mol, B, origin)
        self._set_numint()

    def _set_numint(self):
        """Check the functional and copy the field to the integrator"""
        ni = self._numint
        if ni._xc_type(self.xc) not in ("HF", "LDA", "GGA"):
            raise NotImplementedError("Functional %s with London orbitals" % self.xc)
        if ni.rsh_coeff(self.xc)[0] != 0:
            raise NotImplementedError("Range-separated functional %s with London orbitals"
                                      % self.xc)
        if self.do_nlc():
            raise NotImplementedError("Nonlocal correlation with London orbitals")
        ni.B = np.array(self.B, dtype=float)
        ni.origin = np.array(self.origin, dtype=float)

    def build(self, mol=None):
        self._set_numint()
        if self.grids.mol is not self.mol:
            self.grids.reset(self.mol)
        return super().build(mol)

    def get_veff(self, *args, **kwargs):
        self._set_numint()
        return super().get_veff(*args, **kwargs)

    def copy(self):
        new = super().copy()
        new._numint = self._numint.copy()
        new.grids = self.grids.copy()
        return new

    to_hf = scf._LondonSCF._not_available


class RKS(_LondonKS, scf.RHF, rks.RKS):
    __doc__ = "Closed-shell Kohn-Sham DFT\n" + scf._LondonSCF.__doc__

    def _init_scf(self, mol):
        if mol.spin != 0:
            raise ValueError("RKS needs a closed-shell molecule; use GKS")
        rks.RKS.__init__(self, mol, self.xc)
        self._numint = NumInt()


class UKS(_LondonKS, scf.UHF, uks.UKS):
    __doc__ = "Unrestricted Kohn-Sham DFT\n\n" + scf.UHF.__doc__

    def _init_scf(self, mol):
        uks.UKS.__init__(self, mol, self.xc)
        self._numint = NumInt()

    to_ghf = scf._LondonSCF._not_available

    def to_gks(self):
        """The same state as a GKS object"""
        new = GKS(self.mol, self.B, self.xc, self.origin)
        new.grids = self.grids.copy()
        return self._to_two_component(new)


class GKS(_LondonKS, scf.GHF, gks.GKS):
    __doc__ = ("Two-component Kohn-Sham DFT with the spin Zeeman term. The spin is\n"
               "quantized along the magnetic field in the functional.\n" +
               scf._LondonSCF.__doc__)

    def _init_scf(self, mol):
        gks.GKS.__init__(self, mol, self.xc)
        self._numint = NumInt2C()
