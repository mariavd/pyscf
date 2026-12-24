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

"""Three-center Coulomb integrals over London orbitals"""

import ctypes
import numpy as np
from pyscf import gto
from pyscf.gto.moleintor import libcgto
from pyscf.london.int1e import atom_phases, _monomial_c2s

LMAX_AO = 6     # as in lib/gto/fill_3c_london.c
LMAX_AUX = 8


def _segmented_bas(mol):
    """Split general contractions. The order of the AOs does not change."""
    bas = []
    for b in mol._bas:
        for ic in range(b[gto.NCTR_OF]):
            b1 = b.copy()
            b1[gto.NCTR_OF] = 1
            b1[gto.PTR_COEFF] += ic * b[gto.NPRIM_OF]
            bas.append(b1)
    return np.array(bas, dtype=np.int32).reshape(-1, gto.mole.BAS_SLOTS)


def _c2s_tables(mats):
    loc = np.cumsum([0] + [m.size for m in mats]).astype(np.int32)
    return np.hstack([m.ravel() for m in mats]), loc


def int3c2e(mol, auxmol, B, origin=(0, 0, 0)):
    """(w_i^* w_j | P) for i >= j, complex array of shape (nao*(nao+1)/2, naux)"""
    if auxmol.cart and auxmol._bas[:, gto.ANG_OF].max() > 1:
        raise NotImplementedError("Cartesian auxiliary basis")
    bas = _segmented_bas(mol)
    auxbas = _segmented_bas(auxmol)
    l_ao = bas[:, gto.ANG_OF]
    l_aux = auxbas[:, gto.ANG_OF]
    if l_ao.max() > LMAX_AO or l_aux.max() > LMAX_AUX:
        raise NotImplementedError("Angular momentum too high")

    ncomp = (l_ao+1)*(l_ao+2)//2 if mol.cart else l_ao*2+1
    ao_loc = np.append(0, np.cumsum(ncomp)).astype(np.int32)
    aux_loc = np.append(0, np.cumsum(l_aux*2+1)).astype(np.int32)
    c2s, c2s_loc = _c2s_tables([_monomial_c2s(mol, l) for l in range(l_ao.max()+1)])
    c2s_aux, c2s_aux_loc = _c2s_tables([gto.mole.cart2sph(l)
                                        for l in range(l_aux.max()+1)])
    atm, bas, env = gto.conc_env(mol._atm, bas, mol._env,
                                 auxmol._atm, auxbas, auxmol._env)
    nbas = len(l_ao)
    phase = np.asarray(atom_phases(mol, B, origin)[bas[:nbas, gto.ATOM_OF]], order="C")
    nao, naux = ao_loc[-1], aux_loc[-1]
    out = np.zeros((nao*(nao+1)//2, naux), dtype=np.complex128)

    def ptr(a):
        return a.ctypes.data_as(ctypes.c_void_p)
    libcgto.GTOint3c2e_london(
        ptr(out), ctypes.c_int(nbas), ctypes.c_int(len(l_aux)), ptr(ao_loc),
        ptr(aux_loc), ptr(phase), ptr(c2s), ptr(c2s_loc), ptr(c2s_aux),
        ptr(c2s_aux_loc), ptr(atm), ptr(bas), ptr(env))
    return out


def get_nuc(mol, B, origin=(0, 0, 0)):
    """Nuclear attraction <w| -sum_A Z_A/|r - R_A| |w> for point nuclei or, with mol.nucmod,
    nuclei with a Gaussian charge distribution"""
    if mol.has_ecp() or mol._pseudo:
        raise NotImplementedError("ECP with London orbitals")
    charges = mol.atom_charges()
    idx = charges != 0
    zeta = np.full(mol.natm, 1e16)
    gauss = mol._atm[:, gto.NUC_MOD_OF] == gto.NUC_GAUSS
    zeta[gauss] = mol._env[mol._atm[gauss, gto.PTR_ZETA]]
    fakemol = gto.fakemol_for_charges(mol.atom_coords()[idx], zeta[idx])
    v = -int3c2e(mol, fakemol, B, origin).dot(charges[idx])
    nao = mol.nao
    i, j = np.tril_indices(nao)
    out = np.empty((nao, nao), dtype=np.complex128)
    out[j, i] = v.conj()
    out[i, j] = v
    return out
