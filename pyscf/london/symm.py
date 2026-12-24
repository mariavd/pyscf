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


"""Symmetry of the orbitals in a uniform magnetic field"""

import numpy as np
import scipy.linalg
from pyscf import gto
from pyscf.london import int1e

TOL = 1e-6


def _direction(mol, B):
    """Unit vector of the field and whether all atoms are on a line along it
    or in a plane perpendicular to it. Without a field: the molecular axis or
    the normal of the molecular plane."""
    r = mol.atom_coords()
    r = r - r[0]
    b = np.linalg.norm(B)
    if b > 0:
        n = np.asarray(B) / b
    else:
        _, w, v = np.linalg.svd(np.vstack([r, np.zeros((3, 3))]))
        n = v[0] if w[1] < TOL and w[0] > 0 else v[2]
    along = r.dot(n)
    if abs(r - np.outer(along, n)).max() < TOL:
        return n, "linear"
    if abs(along).max() < TOL:
        return n, "planar"
    raise ValueError("The orbitals have no symmetry: the molecule is neither linear along "
                     "the field nor planar perpendicular to it")


def block_basis(mol, B, origin=(0, 0, 0)):
    """Orthonormal combinations of the London orbitals for each symmetry

    Returns:
        {label: (nao,n)}; labels m = 0, -1, 1, ... for a linear molecule along
        the field, and 1 and -1 (symmetric and antisymmetric in the molecular
        plane) for a planar molecule perpendicular to it
    """
    n, kind = _direction(mol, B)
    if kind == "linear":
        # the same phase factor for all orbitals: field-free integrals
        s = mol.intor_symmetric("int1e_ovlp")
        with mol.with_common_orig(mol.atom_coord(0)):
            op = -1j * np.einsum("x,xij->ij", n, mol.intor("int1e_cg_irxp", comp=3))
    else:
        # reflection = inversion x rotation by pi around the normal
        s = int1e.get_ovlp(mol, B, origin)
        rot = gto.mole.ao_rotation_matrix(mol, 2 * np.outer(n, n) - np.eye(3))
        loc = mol.ao_loc_nr()
        for ib in range(mol.nbas):
            rot[loc[ib]:loc[ib+1]] *= (-1)**mol.bas_angular(ib)
        op = s.dot(rot)
        if abs(op - op.conj().T).max() > TOL:
            op = s.dot(rot.T)
    assert abs(op - op.conj().T).max() < TOL
    e, u = scipy.linalg.eigh(op, s)
    label = np.rint(e).astype(int)
    if abs(e - label).max() > 1e-4:
        raise RuntimeError("Symmetry labels %s" % e)
    return {int(k): u[:, label == k] for k in sorted(set(label), key=lambda k: (abs(k), k))}
