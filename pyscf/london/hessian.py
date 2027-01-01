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
Forces and Hessian in a finite magnetic field. The Hessian is a numerical derivative
of the forces, which are analytic for Hartree-Fock and numerical for DFT.

For every SCF class of pyscf.london::

    mf = london.UHF(mol, (0, 0, .1)).run(conv_tol=1e-10, conv_tol_grad=1e-6)
    g = hessian.gradient(mf)                      # (natm,3)
    h = hessian.hessian(mf)                       # (natm,natm,3,3)
    res = hessian.analyse(mol, h, mf.B, g)
    print(res["negative"], res["curvature"])

The displaced geometries use the settings of mf, also those of the density
fitting. Keep mf.with_df.metric_decomposition = "eig" for an auxiliary basis
that is nearly redundant.

The SCF energy is stationary with respect to the orbitals. Numerical forces
therefore need no SCF calculation at the displaced geometries, only the energy
of the occupied orbitals after a new orthonormalisation there. The Hessian is
the numerical derivative of these forces, with an SCF calculation for each
displacement.

A uniform field leaves fewer zero modes than a free molecule has: the
translations and the rotation about the field. The other rotations change the
energy, and a structure can be a saddle point only because of its orientation.
"""

import numpy as np
import scipy.linalg
from pyscf.data import elements, nist
from pyscf.scf import hf, ghf
from pyscf.dft import KohnShamDFT
from pyscf.london import int1e
from pyscf.london.scf import _LondonSCF


def _occupied(mf):
    """Occupied orbitals (list over spins) and their occupation number"""
    if not isinstance(mf, _LondonSCF):
        raise TypeError("An SCF object of pyscf.london is required")
    if not mf.converged:
        raise RuntimeError("The SCF calculation is not converged")
    full = 2 if isinstance(mf, hf.RHF) else 1
    occ = np.asarray(mf.mo_occ)
    if not np.all((occ == 0) | (occ == full)):
        raise NotImplementedError("Fractional occupation numbers")
    c = np.asarray(mf.mo_coeff)
    return [x[:, n > 0] for x, n in zip(c.reshape((-1,) + c.shape[-2:]),
                                        occ.reshape(-1, occ.shape[-1]))], full


def move_orbitals(mf, mol):
    """Density matrix of the occupied orbitals of mf at the geometry of mol,
    after a new orthonormalisation there"""
    s = int1e.get_ovlp(mol, mf.B, mf.origin)
    orbs, full = _occupied(mf)
    if isinstance(mf, ghf.GHF):
        s = scipy.linalg.block_diag(s, s)
    dm = []
    for c in orbs:
        # an empty spin has no orbitals to orthonormalise
        q = c.dot(scipy.linalg.inv(scipy.linalg.sqrtm(c.conj().T.dot(s).dot(c)))) if c.shape[1] else c
        dm.append(full * q.dot(q.conj().T))
    return np.array(dm) if np.ndim(mf.mo_occ) == 2 else dm[0]


def _displaced(mf, coords):
    """Object at another geometry and the density matrix of the orbitals of mf there"""
    m = mf.copy()
    m.reset(mf.mol.set_geom_(coords, unit="Bohr", inplace=False))
    return m, move_orbitals(mf, m.mol)


def _energy(mf, coords):
    m, dm = _displaced(mf, coords)
    return m.energy_tot(dm)


def gradient(mf, step=None):
    """Derivatives of the SCF energy with respect to the nuclear coordinates,
    shape (natm,3).

    Analytic for Hartree-Fock (pyscf.london.grad), for DFT from central
    differences with a step of 0.002 bohr. With the argument step (bohr) always
    from central differences; the last atom then follows from translational
    invariance.
    """
    _occupied(mf)
    if step is None:
        if not isinstance(mf, KohnShamDFT):
            return mf.nuc_grad_method().kernel()
        step = 2e-3
    x = mf.mol.atom_coords()
    g = np.zeros_like(x)
    for i in range(len(x) - 1):
        for k in range(3):
            d = np.zeros_like(x)
            d[i, k] = step
            g[i, k] = (_energy(mf, x + d) - _energy(mf, x - d)) / (2 * step)
    g[-1] = -g[:-1].sum(axis=0)
    return g


def hessian(mf, step=.01, gradient_step=None, return_asymmetry=False):
    """Second derivatives of the SCF energy, shape (natm,natm,3,3), as in the
    analytic Hessians of PySCF.

    At each displaced geometry the SCF calculation starts from the occupied
    orbitals of mf and follows them, so that it stays in the same electronic
    state also where states cross. mf needs a tight convergence
    (conv_tol_grad about 1e-6). With return_asymmetry=True also the largest
    difference between H and its transpose before the symmetrisation is
    returned, a measure of the numerical error. gradient_step is the argument
    step of gradient().

    mf can also be an object of pyscf.london.counterpoise, for the Hessian of the
    corrected energy.
    """
    from pyscf.london.counterpoise import Counterpoise
    corrected = isinstance(mf, Counterpoise)
    if corrected:
        if not mf.converged:
            mf.kernel()
    else:
        _occupied(mf)
    # the integrals of the reference geometry are not needed here, and are evaluated
    # again if they are afterwards
    (mf.mf if corrected else mf).with_df.reset()

    def forces(coords):
        if corrected:
            g = mf.moved(mf.mol.set_geom_(coords, unit="Bohr", inplace=False)).nuc_grad_method()
            g.verbose, g.step = 0, gradient_step
            return g.kernel()
        m, dm = _displaced(mf, coords)
        m.follow_orbitals(mf.mo_coeff, mf.mo_occ)
        m.kernel(dm0=dm)
        if not m.converged:
            raise RuntimeError("SCF not converged at a displaced geometry")
        return gradient(m, gradient_step)

    x = mf.mol.atom_coords()
    n = len(x)
    h = np.zeros((n, 3, n, 3))
    for i in range(n - 1):
        for k in range(3):
            for sign in (1, -1):
                d = np.zeros_like(x)
                d[i, k] = sign * step
                h[i, k] += sign * forces(x + d) / (2 * step)
    h[-1] = -h[:-1].sum(axis=0)
    h = h.reshape(3*n, 3*n)
    asymmetry = abs(h - h.T).max()
    h = ((h + h.T) * .5).reshape(n, 3, n, 3).transpose(0, 2, 1, 3)
    return (h, asymmetry) if return_asymmetry else h


def analyse(mol, hess, B, grad=None, threshold=1e-4):
    """Normal modes of the energy surface without the zero modes.

    Returns a dict with
        curvature : curvatures along the modes, hartree/bohr^2, ascending in
            the mass-weighted eigenvalues. Negative: the energy decreases.
        negative : number of curvatures below -threshold
        modes : normalised Cartesian displacements, shape (nmode,natm,3)
        turning : part of each mode that turns the molecule against the field (0 to 1)
        wavenumber : cm^-1, negative for imaginary ones
        zero_rotation : largest curvature along the rotations that do not
            change the energy; its deviation from zero shows the numerical error
        max_gradient : largest component of grad, None without grad

    Ghost atoms without basis functions, such as the points of a NICS calculation,
    are left out: their displacements in modes are zero. Ghost atoms with basis
    functions are refused.

    The curvatures decide whether a structure is a minimum, provided that the
    forces vanish. The wavenumbers contain only this energy surface: the
    Lorentz force on the nuclei and its screening by the electrons (Berry
    curvature) are left out, so in a strong field they are not the
    vibrational frequencies.
    """
    B = np.asarray(B, dtype=float)
    charge = np.array([elements.charge(mol.atom_symbol(i)) for i in range(mol.natm)])
    # ghost atoms have no mass. Without basis functions (points for NICS) the energy
    # does not depend on them and they are left out; with basis functions it does,
    # and it is not defined how they should move with the nuclei.
    real = np.where(charge > 0)[0]
    if any(mol.atom_nshells(i) for i in np.where(charge == 0)[0]):
        raise ValueError("Ghost atoms with basis functions have no mass: no normal modes. For a "
                         "counterpoise-corrected Hessian use pyscf.london.counterpoise; "
                         "otherwise remove the ghost atoms.")
    if len(real) == 0:
        raise ValueError("The molecule has no atoms with a nucleus")
    n = len(real)
    x = mol.atom_coords()[real]
    mass = np.array([elements.COMMON_ISOTOPE_MASSES[z] for z in charge[real]])
    root = np.repeat(mass, 3)**.5
    f = np.asarray(hess)[np.ix_(real, real)].transpose(0, 2, 1, 3).reshape(3*n, 3*n)
    y = x - mass.dot(x) / mass.sum()
    rot = np.array([np.cross(e, y).ravel() for e in np.eye(3)])

    def basis(vectors):
        """Orthonormal mass-weighted basis; vanishing rotations are left out"""
        if len(vectors) == 0:
            return np.zeros((3*n, 0))
        u, s, _ = np.linalg.svd((np.asarray(vectors) * root).T, full_matrices=False)
        return u[:, s > 1e-4 * root.max()]

    strength = np.linalg.norm(B)
    if strength > 0:
        free = (B / strength).dot(rot)[None]
        bound = np.linalg.svd(B[None])[2][1:].dot(rot)
    else:
        free, bound = rot, rot[:0]
    zero = 0.
    for r in free:
        if np.linalg.norm(r) > 1e-4:
            zero = max(zero, f.dot(r).dot(r) / r.dot(r), key=abs)
    trans = [np.tile(e, n) for e in np.eye(3)]
    z = basis(np.vstack([trans, free]))
    # basis of the space orthogonal to the zero modes
    rest = scipy.linalg.null_space(z.T)
    w, u = np.linalg.eigh(rest.T.dot(f / np.outer(root, root)).dot(rest))
    u = rest.dot(u)
    t = basis(bound)
    t = scipy.linalg.orth(t - z.dot(z.T.dot(t))) if t.size else t
    modes = (u / root[:, None]).T
    modes /= np.linalg.norm(modes, axis=1)[:, None]
    curv = np.einsum("ij,jk,ik->i", modes, f, modes)
    au2cm = nist.HARTREE2WAVENUMBER / np.sqrt(nist.ATOMIC_MASS / nist.E_MASS)
    displacements = np.zeros((len(modes), mol.natm, 3))
    displacements[:, real] = modes.reshape(-1, n, 3)
    return {"curvature": curv, "negative": int((curv < -threshold).sum()),
            "modes": displacements,
            "turning": np.linalg.norm(t.T.dot(u), axis=0)**2,
            "wavenumber": np.sign(w) * abs(w)**.5 * au2cm, "zero_rotation": float(zero),
            "max_gradient": None if grad is None else float(abs(np.asarray(grad)).max())}
