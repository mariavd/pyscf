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
Counterpoise correction of energies and forces in a magnetic field::

    mf = london.UHF(mol, (0, 0, 1.)).run()
    cp = mf.counterpoise()                 # each atom is a fragment
    cp.kernel()
    cp.e_tot                               # corrected total energy
    cp.e_bind                              # corrected interaction energy
    cp.nuc_grad_method().kernel()          # forces of cp.e_tot
    cp.optimizer().kernel()                # geometry optimisation with geomeTRIC
    hessian.hessian(cp)

With the energy E_F of a fragment in its own basis set and E_F* in the basis
set of the whole molecule

    e_tot  = E - sum_F (E_F* - E_F)
    e_bind = E - sum_F E_F*

at the same positions of the atoms, without relaxation of the fragments.

The correction does not remove the error of the auxiliary basis. The default set
makes weak bonds in strong fields too weak. Use a large set for production runs::

    from pyscf.london.mp2 import large_auxbasis
    mf = london.UHF(mol, (0, 0, 1.)).density_fit(auxbasis=large_auxbasis(mol)).run()

Errors of e_bind in kJ/mol against large_auxbasis(mol, beta=1.5), with HF, uncontracted
aug-cc-pVTZ and all spins parallel, for the field B0 = 1 au across the molecules::

    auxbasis               H3, 1 B0   H7, 1 B0   H3, 3 B0   CH, 1 B0
    default                  0.86       1.75       3.36       0.44
    df.autoaux(mol)          0.08       0.10       0.39       0.18
    large_auxbasis(mol)      0.00       0.00       0.01       0.00

Distances: 144.5 pm in H3 and 142.9 pm in H7 at 1 B0, 92.6 pm in H3 at 3 B0, 193.1 pm in CH.
"""

import numpy as np
from pyscf import gto, lib
from pyscf.grad import rhf as rhf_grad
from pyscf.lib import logger
from pyscf.scf import hf
from pyscf.dft import KohnShamDFT
from pyscf.london import dft, int1e, int3c, scf
from pyscf.london.df import mol_settings
from pyscf.london.grad import monomial_overlap
from pyscf.london.hessian import gradient, move_orbitals


class _OneElectron(scf.UHF):
    """One electron: Coulomb and exchange terms cancel. No two-electron integrals."""
    def get_veff(self, mol=None, dm=None, *args, **kwargs):
        return np.zeros((2,) + np.shape(dm)[-2:], dtype=complex)

    # kinetic energy and overlap matrix, which are the same for all fragments in the
    # basis of the molecule, and the molecule, field and gauge origin they belong to
    _known = None

    def _matrices(self, mol):
        key = (mol_settings(mol), self.B.tolist(), self.origin.tolist())
        if self._known is None or self._known[0] != key:
            self._known = (key, int1e.get_kin(mol, self.B, self.origin),
                           int1e.get_ovlp(mol, self.B, self.origin))
        return self._known[1:]

    def _hcore_1c(self, mol):
        return self._matrices(mol)[0] + int3c.get_nuc(mol, self.B, self.origin)

    def get_ovlp(self, mol=None):
        return self._matrices(self.mol if mol is None else mol)[1].copy()


def _own_mol(mol, atoms, charge, spin):
    """The atoms of a fragment with their own basis functions only"""
    m = mol.copy(deep=False)
    atoms = list(atoms)
    m._atm = mol._atm[atoms].copy()
    m._bas = mol._bas[np.isin(mol._bas[:, gto.ATOM_OF], atoms)].copy()
    m._bas[:, gto.ATOM_OF] = [atoms.index(ia) for ia in m._bas[:, gto.ATOM_OF]]
    m._env = mol._env.copy()
    m.atom = m._atom = [mol._atom[ia] for ia in atoms]
    m.unit = "Bohr"
    return _set_electrons(m, charge, spin)


def _full_mol(mol, atoms, charge, spin):
    """The same atoms with the basis functions of all atoms"""
    m = mol.copy(deep=False)
    m._atm = mol._atm.copy()
    other = np.setdiff1d(np.arange(mol.natm), atoms)
    m._atm[other, gto.CHARGE_OF] = 0
    return _set_electrons(m, charge, spin)


def _set_electrons(m, charge, spin):
    m.symmetry = False
    m.nelectron = None
    m._enuc = None
    m.charge, m.spin = charge, spin
    m.nelec     # raises an error if charge and spin do not match
    return m


def _functions(mol, atoms):
    slices = mol.aoslice_by_atom()
    return np.hstack([np.arange(*slices[ia, 2:]) for ia in atoms])


class Counterpoise(lib.StreamObject):
    """
    Args:
        mf : RHF, UHF, GHF, RKS, UKS or GKS object of pyscf.london for the molecule

    Kwargs:
        fragments : list of lists of atom indices. Default: every atom. Atoms
            without nuclear charge (ghost atoms) belong to no fragment.
        spins : number of unpaired electrons of each fragment. It has to be given
            unless every fragment has one electron or none: in a strong field the
            ground state of an atom is not that without a field.
        charges : charge of each fragment, default 0

    Attributes:
        mf : the molecule
        own : SCF objects of the fragments in their own basis sets. The state of a
            fragment can be selected here before kernel(), for example
            cp.own[0].occupy_blocks({...}).
            Without a selection the SCF of an atom can end in an excited state, mostly
            in a field along none of the axes. Check own[i].e_tot: the energy of an
            atom does not depend on the direction of the field.
        full : the fragments in the basis of the molecule. They are made by kernel()
            and follow the occupied orbitals of own, so that both energies belong
            to the same state.
        e_tot, e_bind : corrected total energy and interaction energy
        e_bsse : sum of E_F* - E_F, negative
        min_overlap : kernel() raises an error if a fragment changes its state in the
            basis of the molecule. This is assumed if the smallest singular value of
            the overlap between the occupied orbitals in the two basis sets is below
            min_overlap (default 0.9), or if the energy rises by more than max_rise.
        max_rise : default 1e-4 hartree. Different auxiliary functions in the two
            calculations can cause a small rise without a change of state.

    The fragments are RHF or RKS if the method of the molecule is and the
    fragment has no unpaired electrons, otherwise UHF or UKS. The
    spins are quantized along the field. All fragments share the integrals of
    the molecule.
    """
    _keys = {"mf", "fragments", "spins", "charges", "own", "full", "converged", "e_tot", "e_bind",
             "e_bsse", "min_overlap", "max_rise"}
    min_overlap = .9
    max_rise = 1e-4

    def __init__(self, mf, fragments=None, spins=None, charges=None):
        if not isinstance(mf, scf._LondonSCF):
            raise TypeError("An SCF object of pyscf.london is required")
        mol = mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.mf = mf
        real = [int(ia) for ia in np.where(mol.atom_charges() != 0)[0]]
        if fragments is None:
            fragments = [[ia] for ia in real]
        self.fragments = [[int(ia) for ia in f] for f in fragments]
        if sorted(ia for f in self.fragments for ia in f) != real:
            raise ValueError("Each atom with a nuclear charge has to be in one fragment")
        n = len(self.fragments)
        self.charges = [0] * n if charges is None else [int(x) for x in charges]
        if len(self.charges) != n:
            raise ValueError("%d charges for %d fragments" % (len(self.charges), n))
        if sum(self.charges) != mol.charge:
            raise ValueError("The charges of the fragments do not add up to that of the molecule")
        nelec = [sum(mol.atom_charge(ia) for ia in f) - q for f, q in zip(self.fragments, self.charges)]
        if spins is None:
            if max(nelec) > 1:
                raise ValueError("spins: the number of unpaired electrons of each fragment is needed")
            spins = nelec
        self.spins = [int(x) for x in spins]
        if len(self.spins) != n:
            raise ValueError("%d spins for %d fragments" % (len(self.spins), n))
        self.own = [self._new(_own_mol(mol, *x)) for x in self._electrons()]
        self._clear()

    def _electrons(self):
        return list(zip(self.fragments, self.charges, self.spins))

    # matrices for the one-electron fragments, only during kernel()
    _shared = None

    def _clear(self):
        self._shared = None
        self.full = None
        self.converged = False
        self.e_tot = self.e_bind = self.e_bsse = None

    @property
    def mol(self):
        return self.mf.mol

    @property
    def B(self):
        return self.mf.B

    def _new(self, mol):
        """SCF object with the settings of the molecule"""
        mf = self.mf
        closed = isinstance(mf, hf.RHF) and mol.spin == 0
        if isinstance(mf, KohnShamDFT):
            new = (dft.RKS if closed else dft.UKS)(mol, mf.B, mf.xc, mf.origin)
            new.nlc = mf.nlc
            # its points are made for the atoms of the fragment, here also the ghost atoms
            new.grids = mf.grids.copy().reset(mol)
            new.small_rho_cutoff = mf.small_rho_cutoff
        elif mol.nelectron == 1:
            new = _OneElectron(mol, mf.B, mf.origin)
        else:
            new = (scf.RHF if closed else scf.UHF)(mol, mf.B, mf.origin)
        new.with_df = mf._sync_df().copy().reset(mol)
        new.verbose, new.stdout, new.max_memory = mf.verbose, mf.stdout, mf.max_memory
        self._thresholds(new)
        return new

    def _thresholds(self, new):
        mf = self.mf
        new.conv_tol, new.conv_tol_grad, new.max_cycle = mf.conv_tol, mf.conv_tol_grad, mf.max_cycle

    def kernel(self):
        """Evaluate the fragments, and the molecule if its orbitals are not up to
        date. Returns the corrected total energy."""
        self._clear()
        mf = self.mf
        try:
            mf.check_solution()
        except RuntimeError:
            mf.kernel()
        if not mf.converged:
            raise RuntimeError("The SCF calculation of the molecule is not converged")
        mol = mf.mol
        full = []
        for own, electrons in zip(self.own, self._electrons()):
            m = _own_mol(mol, *electrons)
            old = own.mol
            same = (own.mo_coeff is not None and own.converged and own.mol.nao == m.nao and
                    np.array_equal(old._bas, m._bas))
            dm = move_orbitals(own, m) if same else None
            own.B, own.origin = mf.B, mf.origin
            self._thresholds(own)
            if not np.array_equal(old.atom_coords(), m.atom_coords()) or not same:
                own.reset(m)
            if own.mol.nelectron == 0:
                full.append(None)
                continue
            own.kernel(dm0=dm)
            if not own.converged:
                raise RuntimeError("SCF not converged for the fragment of the atoms %s"
                                   % (electrons[0],))
            full.append(self._in_full_basis(own, electrons))
        self.full = full
        self._shared = None
        self.e_bsse = sum(x.e_tot - y.e_tot for x, y in zip(full, self.own) if x is not None)
        self.e_tot = mf.e_tot - self.e_bsse
        # a bare nucleus has the energy zero
        self.e_bind = mf.e_tot - sum(x.e_tot for x in full if x is not None)
        self.converged = True
        logger.note(self, "Counterpoise correction %.12g, corrected energy = %.15g, "
                    "interaction energy = %.12g", -self.e_bsse, self.e_tot, self.e_bind)
        return self.e_tot

    def _in_full_basis(self, own, electrons):
        mol = self.mf.mol
        m = self._new(_full_mol(mol, *electrons))
        if isinstance(m, _OneElectron):
            if self._shared is None:
                self._shared = m._matrices(mol)
            m._known = ((mol_settings(m.mol), m.B.tolist(), m.origin.tolist()),) + self._shared
        else:
            # the integrals do not depend on the nuclear charges
            df, mdf = self.mf._sync_df(), m._sync_df()
            df.get_naoaux()
            mdf._cderi, mdf._metric, mdf.auxmol = df._cderi, df._metric, df.auxmol
            mdf._built_for = mdf._settings()
        c = np.asarray(own.mo_coeff)
        big = np.zeros(c.shape[:-2] + (mol.nao, c.shape[-1]), dtype=complex)
        big[..., _functions(mol, electrons[0]), :] = c
        m.follow_orbitals(big, own.mo_occ)
        m.kernel(dm0=m.make_rdm1(big, own.mo_occ))
        if not m.converged:
            raise RuntimeError("SCF not converged for the fragment of the atoms %s in the basis set "
                               "of the molecule" % (electrons[0],))
        self._check_state(own, m, big, electrons[0])
        return m

    def _check_state(self, own, full, reference, atoms):
        """Is full still the state of own? reference: orbitals of own in the basis of full"""
        s = full.get_ovlp()
        n = s.shape[0]
        overlap = 1.
        for a, occ_a, b, occ_b in zip(
                reference.reshape(-1, n, reference.shape[-1]), np.atleast_2d(own.mo_occ),
                np.asarray(full.mo_coeff).reshape(-1, n, np.shape(full.mo_coeff)[-1]),
                np.atleast_2d(full.mo_occ)):
            if np.any(occ_a > 0):
                x = lib.dot(a[:, occ_a > 0].conj().T, s).dot(b[:, occ_b > 0])
                overlap = min(overlap, np.linalg.svd(x, compute_uv=False)[-1])
        rise = full.e_tot - own.e_tot
        logger.info(self, "Fragment %s: energy change %.3g in the basis set of the molecule, "
                    "smallest overlap of the occupied orbitals %.4f", atoms, rise, overlap)
        if overlap < self.min_overlap or rise > self.max_rise:
            raise RuntimeError(
                "The fragment of the atoms %s is in another state in the basis set of the molecule: "
                "energy change %.3g hartree, smallest overlap of the occupied orbitals %.3f. Select "
                "another state with own[i].occupy_blocks or use a larger basis set. The limits are "
                "max_rise and min_overlap." % (atoms, rise, overlap))

    def copy(self):
        new = super().copy()
        new.mf = self.mf.copy()
        new.own = [x.copy() for x in self.own]
        return new

    def moved(self, mol):
        """Converged object at the geometry of mol, in the same electronic state:
        all occupied orbitals are followed"""
        new = self.copy()
        new._clear()
        for m, target in [(new.mf, mol)] + [(x, _own_mol(mol, *e))
                                            for x, e in zip(new.own, self._electrons())]:
            if target.nelectron == 0:
                continue
            dm = move_orbitals(m, target)
            c, occ = m.mo_coeff, m.mo_occ
            m.reset(target)
            m.follow_orbitals(c, occ)
            m.kernel(dm0=dm)
        new.kernel()
        return new

    def nuc_grad_method(self):
        return Gradients(self)

    Gradients = lib.alias(nuc_grad_method, alias_name="Gradients")

    def optimizer(self, solver="geometric"):
        """Geometry optimizer for the corrected energy"""
        return self.nuc_grad_method().optimizer(solver)


class Gradients(rhf_grad.GradientsBase):
    """Gradients of the corrected total energy, shape (natm,3). They are analytic for
    Hartree-Fock and numerical for DFT."""
    step = None
    _keys = {"step"}

    def kernel(self, atmlst=None):
        cp = self.base
        if not cp.converged:
            cp.kernel()
        self.mol = cp.mol
        if atmlst is None:
            atmlst = self.atmlst
        overlap = None
        if self.step is None and not isinstance(cp.mf, KohnShamDFT):
            overlap = monomial_overlap(cp.mol, cp.mf.B, cp.mf.origin)

        def forces(mf):
            if overlap is None:
                return gradient(mf, self.step)
            g = mf.nuc_grad_method()
            g.verbose, g._overlap = 0, overlap
            return g.kernel()
        de = np.array(forces(cp.mf))
        for atoms, own, full in zip(cp.fragments, cp.own, cp.full):
            if full is None:
                # bare nuclei: their repulsion is in both energies
                continue
            de -= forces(full)
            if len(atoms) > 1:
                # the energy of an atom does not depend on its position
                de[atoms] += gradient(own, self.step)
        self.de = de if atmlst is None else de[list(atmlst)]
        if self.verbose >= logger.NOTE:
            logger.note(self, "Gradients of the counterpoise-corrected energy")
            rhf_grad._write(self, self.mol, self.de, atmlst)
        return self.de

    grad = lib.alias(kernel, alias_name="grad")

    def optimizer(self, solver="geometric"):
        if solver.lower() == "berny" and np.linalg.norm(self.base.B) > 0:
            raise NotImplementedError("Berny does not optimise the orientation in the field; "
                                      "use geomeTRIC")
        return super().optimizer(solver)

    def as_scanner(self):
        if isinstance(self, lib.GradScanner):
            return self
        name = self.__class__.__name__ + _Scanner.__name_mixin__
        return lib.set_class(_Scanner(self), (_Scanner, self.__class__), name)


class _Scanner(lib.GradScanner):
    def __init__(self, g):
        self.__dict__.update(g.__dict__)
        # not the object of the caller
        self.base = g.base.copy()

    def __call__(self, mol_or_geom, **kwargs):
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        cp, mf = self.base, self.base.mf
        dm = None
        if mf.mo_coeff is not None and mf.converged and np.array_equal(mf.mol.ao_loc, mol.ao_loc):
            dm = move_orbitals(mf, mol)
        mf.reset(mol)
        mf.kernel(dm0=dm)
        self.mol = mol
        self.e_tot = cp.kernel()
        return self.e_tot, self.kernel(**kwargs)

    @property
    def converged(self):
        return self.base.converged
