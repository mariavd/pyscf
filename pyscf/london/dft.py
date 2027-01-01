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

LDA, GGA, meta-GGA and their global hybrids are available. LDA and GGA are the
ordinary functionals: they do not depend on the current density. In a meta-GGA
the kinetic energy density of each spin is replaced by

    tau - |j_p|^2 / (2 rho),    j_p = Im sum_i psi_i^* grad psi_i

(Dobson; the form used in cTPSS, Tao and Perdew, Phys. Rev. Lett. 95, 196403
(2005), Bates and Furche, J. Chem. Phys. 137, 164105 (2012)), which does not
depend on the gauge origin. The functional then depends on the paramagnetic
current density j_p, and the Kohn-Sham matrix has the corresponding term.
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


def _mgga_variables(ao, dm):
    """rho, grad rho, tau - |j_p|^2/(2 rho) of one spin (5,ngrids), and j_p/rho
    and |j_p|^2/(2 rho^2) for the potential, for a hermitian density matrix"""
    x = ao[0].conj().dot(dm.T)                  # sum_nu chi_nu^* D_mu,nu
    rho = np.empty((5, ao.shape[1]))
    rho[0] = np.einsum("gi,gi->g", ao[0], x).real
    jp = np.empty((3, ao.shape[1]))
    tau = 0
    for a in range(3):
        y = np.einsum("gi,gi->g", ao[a+1], x)
        rho[a+1] = 2 * y.real
        jp[a] = y.imag
        tau += np.einsum("gi,gi->g", ao[a+1].conj().dot(dm.T), ao[a+1]).real
    # the correction vanishes with the density: |j_p|^2/rho <= 2 tau
    ok = rho[0] > RHO_CUTOFF
    u = np.zeros_like(jp)
    u[:, ok] = jp[:, ok] / rho[0, ok]
    u2 = .5 * np.einsum("ag,ag->g", u, u)
    rho[4] = .5 * tau - u2 * rho[0]
    return rho, u, u2


def _mgga_vmat(ao, wv, u, u2):
    """Matrix of the potential of one spin. wv: weights times the derivatives
    of the functional with respect to rho, grad rho and the kinetic energy
    density (5,ngrids)"""
    aow = ao[0] * (.5 * (wv[0] + wv[4] * u2))[:, None]
    for a in range(3):
        # derivative with respect to j_p: -v_tau j_p/rho
        aow += ao[a+1] * (wv[a+1] + .5j * wv[4] * u[a])[:, None]
    v = ao[0].conj().T.dot(aow)
    v = v + v.conj().T
    for a in range(3):
        v += ao[a+1].conj().T.dot(ao[a+1] * (.5 * wv[4])[:, None])
    return v


RHO_CUTOFF = 1e-14


class NumInt(_LondonNumInt, pnumint.NumInt):
    """Numerical integration for London orbitals"""

    def _check_mgga(self, xc_code):
        if any(x in xc_code.upper() for x in ("CC06", "CS", "BR89", "MK00")):
            raise NotImplementedError("Laplacian in the meta-GGA %s" % xc_code)

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               kpt=None, kpts_band=None, max_memory=2000, verbose=None):
        if self._xc_type(xc_code) != "MGGA":
            return super().nr_rks(mol, grids, xc_code, dms, relativity, hermi,
                                  np.zeros(3), kpts_band, max_memory, verbose)
        n, exc, v = self.nr_uks(mol, grids, xc_code, (np.asarray(dms) * .5,) * 2,
                                relativity, hermi, None, None, max_memory, verbose)
        return n.sum(), exc, (v[0] + v[1]) * .5

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1,
               kpt=None, kpts_band=None, max_memory=2000, verbose=None):
        if self._xc_type(xc_code) != "MGGA":
            return super().nr_uks(mol, grids, xc_code, dms, relativity, hermi,
                                  np.zeros(3), kpts_band, max_memory, verbose)
        self._check_mgga(xc_code)
        dma, dmb = dms
        dma, dmb = np.asarray(dma), np.asarray(dmb)
        if dma.ndim != 2:
            raise NotImplementedError("several density matrices with a meta-GGA")
        same = dma is dmb
        nao = mol.nao
        nelec = np.zeros(2)
        excsum = 0
        vmat = np.zeros((2, nao, nao), dtype=np.complex128)
        for ao, _, mask, weight, coords in self.block_loop(mol, grids, nao, 1,
                                                           max_memory=max_memory):
            var = [_mgga_variables(ao, dma)]
            var.append(var[0] if same else _mgga_variables(ao, dmb))
            rho = np.array([var[0][0], var[1][0]])
            exc, vxc = self.eval_xc_eff(xc_code, rho, 1, xctype="MGGA", spin=1)[:2]
            den = rho[:, 0] * weight
            nelec += den.sum(axis=1)
            excsum += den.sum(axis=0).dot(exc)
            wv = weight * vxc
            vmat[0] += _mgga_vmat(ao, wv[0], *var[0][1:])
            vmat[1] = vmat[0] if same else vmat[1] + _mgga_vmat(ao, wv[1], *var[1][1:])
        return nelec, excsum, vmat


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
    _grids_for = None

    def __init__(self, mol, B, xc="LDA,VWN", origin=(0, 0, 0)):
        self.xc = xc
        super().__init__(mol, B, origin)
        self._set_numint()

    def _set_numint(self):
        """Check the functional and copy the field to the integrator"""
        ni = self._numint
        xctype = ni._xc_type(self.xc)
        if xctype not in ("HF", "LDA", "GGA", "MGGA"):
            raise NotImplementedError("Functional %s with London orbitals" % self.xc)
        if xctype == "MGGA":
            ni._to_numint1c()._check_mgga(self.xc) if hasattr(ni, "_to_numint1c") \
                else ni._check_mgga(self.xc)
        if ni.rsh_coeff(self.xc)[0] != 0:
            raise NotImplementedError("Range-separated functional %s with London orbitals"
                                      % self.xc)
        if self.do_nlc():
            raise NotImplementedError("Nonlocal correlation with London orbitals")
        ni.B = np.array(self.B, dtype=float)
        ni.origin = np.array(self.origin, dtype=float)

    def build(self, mol=None):
        self._set_numint()
        self._sync_grids()
        return super().build(mol)

    def _sync_grids(self):
        """New grid points if the atoms have moved, also when mol was modified in
        place"""
        atoms = (self.mol.atom_coords().tobytes(), self.mol.atom_charges().tobytes())
        grids, before = self._grids_for or (None, None)
        if self.grids.mol is not self.mol or (grids is self.grids and before != atoms):
            self.grids.reset(self.mol)
        self._grids_for = (self.grids, atoms)

    def _model(self):
        grids = self.grids
        return dict(super()._model(), functional=(self.xc, self.nlc),
                    grid=(grids.level, repr(grids.atom_grid), str(grids.prune)))

    def get_veff(self, *args, **kwargs):
        self._set_numint()
        self._sync_grids()
        return super().get_veff(*args, **kwargs)

    def copy(self):
        new = super().copy()
        new._numint = self._numint.copy()
        new.grids = self.grids.copy()
        if self._grids_for is not None and self._grids_for[0] is self.grids:
            new._grids_for = (new.grids, self._grids_for[1])
        return new

    to_hf = scf._LondonSCF._not_available
    # only numerical ones, pyscf.london.hessian.gradient
    nuc_grad_method = Gradients = scf._LondonSCF._not_available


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
