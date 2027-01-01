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

import hashlib
import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import hf, uhf, ghf
from pyscf.london import int1e, int3c, symm
from pyscf.london.df import LondonDF, mol_settings


class _LondonSCF:
    """
    Attributes:
        B : magnetic field vector in atomic units (1 au = 235052 T)
        origin : gauge origin; energies do not depend on it
        with_df : density fitting object. J and K are always density fitted;
            with_df.auxbasis selects the auxiliary basis, see density_fit.

    Without further settings the orbitals of lowest energy are occupied in
    every iteration. In a strong field, where states cross, a particular state
    is obtained with follow_orbitals or occupy_blocks. pyscf.scf.addons.smearing
    chooses the occupation numbers itself and overrides both of them. For UHF
    and UKS it needs fix_spin=True to keep the numbers of alpha and beta
    electrons, because the orbital energies contain the Zeeman energy.

    The orbitals and the energy belong to the settings of the last kernel().
    After a change of the field, the molecule or another setting, converged and
    e_tot are still those of the old calculation until kernel() runs again;
    check_solution() tells the two cases apart.
    """
    _keys = {"B", "origin", "with_df"}
    _follow = None
    _blocks = None
    _solved = None
    # for code that expects field-free orbitals and has to refuse these
    london_orbitals = True

    @property
    def B(self):
        return self._B

    @B.setter
    def B(self, val):
        self._B = int1e.real_vector(val, "B")

    @property
    def origin(self):
        return self._origin

    @origin.setter
    def origin(self, val):
        self._origin = int1e.real_vector(val, "origin")

    def __init__(self, mol, B, origin=(0, 0, 0)):
        self.B = B
        self.origin = origin
        self.with_df = LondonDF(mol, self.B, self.origin)
        self._init_scf(mol)
        # get_jk is not incremental
        self.direct_scf = False

    def build(self, mol=None):
        self._sync_df()
        self._nocc()
        return super().build(mol)

    def scf(self, dm0=None, **kwargs):
        self._solved = None
        return super().scf(dm0, **kwargs)

    kernel = lib.alias(scf, alias_name="kernel")

    def _finalize(self):
        super()._finalize()
        self._solved = self._solution()
        return self

    def _model(self):
        """The settings that define the calculation, by value"""
        return {"molecule": (mol_settings(self.mol), self.mol.nelectron),
                "field": self.B.tolist(),
                "gauge origin": self.origin.tolist(),
                "density fitting": self._sync_df()._settings()[3:],
                "number of electrons": self._nocc(),
                "Coulomb operator": self.mol.omega}

    def _solution(self):
        orbitals = hashlib.sha256()
        for x in (self.mo_coeff, self.mo_occ):
            orbitals.update(np.ascontiguousarray(x).tobytes())
        return dict(self._model(), orbitals=orbitals.digest())

    def check_solution(self):
        """Raise RuntimeError unless the orbitals are the converged result of
        kernel() for the present settings.

        A new gauge origin counts as a change, although the coefficients of
        London orbitals would remain valid. Orbitals set by hand or read from a
        checkpoint file are refused too: they do not carry their settings.
        """
        if not self.converged or self.mo_coeff is None or self.mo_occ is None:
            raise RuntimeError("The SCF calculation has not converged")
        if self._solved is None:
            raise RuntimeError("The orbitals are not the result of kernel()")
        now = self._solution()
        changed = [k for k in now if now[k] != self._solved.get(k)]
        if changed:
            raise RuntimeError("Changed after the SCF calculation: %s. Run kernel() again."
                               % ", ".join(changed))
        return self

    def _nocc(self):
        """Numbers of occupied orbitals: (alpha, beta) for UHF and UKS, otherwise
        one number. They have to add up to the electrons of the molecule."""
        n = self.mol.nelectron
        if isinstance(self, uhf.UHF):
            nelec = tuple(self.nelec)
            if len(nelec) != 2 or any(x != int(x) or x < 0 for x in nelec) or sum(nelec) != n:
                raise ValueError("nelec = %s for a molecule with %d electrons; ions are made "
                                 "with mol.charge" % (nelec, n))
            return tuple(int(x) for x in nelec)
        return (n,) if isinstance(self, ghf.GHF) else (n // 2,)

    def _sync_df(self):
        """mol, B or origin may have been modified after initialization. The
        density fitting object evaluates its integrals again if necessary."""
        mydf = self.with_df
        mydf.mol = self.mol
        mydf.B = self.B.copy()
        mydf.origin = self.origin.copy()
        return mydf

    def copy(self):
        new = super().copy()
        new.B = self.B
        new.origin = self.origin
        new.with_df = self.with_df.copy()
        return new

    def reset(self, mol=None):
        self.with_df.reset(mol)
        return super().reset(mol)

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        logger.info(self, "London orbitals, B = %s au, gauge origin = %s bohr",
                    self.B, self.origin)
        logger.info(self, "auxiliary basis = %s", self.with_df._kind() or self.with_df.auxbasis)
        return self

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        """Choose the auxiliary basis. Integrals are fitted also without this method.

        Args:
            auxbasis : "large" (used if nothing is chosen): an even-tempered set made
                for the orbital basis, pyscf.london.df.large_auxbasis(mol).
                "small": the default of pyscf.df, for quick calculations. It takes
                about half the time and memory.
                Any other auxiliary basis is given by its name or a dictionary.
                None: no change.
            with_df : LondonDF object to be used instead
        """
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

        The coefficients are compared as they are, in the overlap matrix of this
        calculation: the reference must be expressed in the London orbitals of
        this field and geometry. A reference from another occupation pattern
        always is. One from another field strength or geometry is only an
        approximation, good for small steps, because the phases of the London
        orbitals differ; for an atom or a linear molecule on a line along the
        field through the gauge origin there are no phases. When all atoms move
        by a vector d, multiply the coefficients of the functions of each atom
        by exp(i d.A_mu) first, with A_mu = int1e.atom_phases(mol, B, origin) of
        the old geometry. Compare the energy and the occupied orbitals with
        those of the previous step in any case. With update=True the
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
        self._check_followed(mo_occ)
        self._follow = (mo_coeff.copy(), mo_occ.copy(), bool(update))
        self._blocks = None
        return self

    def _check_followed(self, mo_occ):
        # as in occupy_blocks: the state followed has the electrons of this
        # calculation, per spin for UHF and UKS
        nocc = tuple(int(x) for x in np.atleast_2d(mo_occ > 0).sum(axis=1))
        if nocc != self._nocc():
            raise ValueError("%s occupied orbitals to follow, expected %s" % (nocc, self._nocc()))

    def _check_blocks(self, blocks):
        total = tuple(sum(x) for x in zip(*blocks.values()))
        if total != self._nocc():
            raise ValueError("%s occupied orbitals in the blocks, expected %s"
                             % (total, self._nocc()))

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
            if key != int(key):
                raise ValueError("The label of a block is an integer, not %s" % key)
            blocks[int(key)] = tuple(int(x) for x in n)
        self._check_blocks(blocks)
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
        if mo_energy is None:
            mo_energy = self.mo_energy
        # nelec or the molecule may have changed since the state was chosen
        if max(self._nocc()) > np.shape(mo_energy)[-1]:
            raise ValueError("%s occupied orbitals in a basis of %d functions"
                             % (self._nocc(), np.shape(mo_energy)[-1]))
        if self._follow is None and self._blocks is None:
            return super().get_occ(mo_energy, mo_coeff)
        if self._follow is not None:
            self._check_followed(self._follow[1])
        else:
            self._check_blocks(self._blocks)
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

    def MP2(self, frozen=None, auxbasis=None):
        """Density-fitted MP2, see pyscf.london.mp2"""
        from pyscf.london import mp2
        return mp2.MP2(self, frozen, auxbasis)

    DFMP2 = MP2

    def CCSD(self, frozen=None, auxbasis=None):
        """CCSD and CCSD(T), see pyscf.london.ccsd"""
        from pyscf.london import ccsd
        return ccsd.CCSD(self, frozen, auxbasis)

    def nuc_grad_method(self):
        """Analytic nuclear gradients, see pyscf.london.grad"""
        from pyscf.london import grad
        return grad.Gradients(self)

    Gradients = lib.alias(nuc_grad_method, alias_name="Gradients")

    def counterpoise(self, fragments=None, spins=None, charges=None):
        """Energy and forces with the counterpoise correction, see
        pyscf.london.counterpoise"""
        from pyscf.london import counterpoise
        return counterpoise.Counterpoise(self, fragments, spins, charges)

    def _not_available(self, *args, **kwargs):
        raise NotImplementedError("Not available with London orbitals")

    # These methods would use integrals over field-free orbitals
    analyze = dip_moment = quad_moment = _not_available
    stability = newton = soscf = _not_available
    x2c = x2c1e = sfx2c1e = _not_available
    to_rhf = to_uhf = to_ghf = to_rks = to_uks = to_gks = to_ks = _not_available
    convert_from_ = to_gpu = _not_available
    init_guess_by_chkfile = init_guess_by_sap = init_guess_by_vsap = _not_available
    # added to the parent classes by the extension pyscf-properties
    NMR = NSR = SSC = HFC = EFG = ESR = GTensor = ZFS = _not_available
    Magnetizability = Polarizability = RotationalGTensor = _not_available
    PCM = COSMO = ddCOSMO = DDCOSMO = ddPCM = DDPCM = SMD = QMMM = _not_available
    Hessian = CISD = CASCI = CASSCF = _not_available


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
        z = .5 * np.linalg.norm(self.B) * self.get_ovlp(mol)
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
        try:
            self.check_solution()
            valid = True
        except RuntimeError:
            valid = False
        new.converged, new.e_tot = valid, self.e_tot
        if self.mo_coeff is not None:
            e = np.hstack(self.mo_energy)
            idx = np.argsort(e, kind="stable")
            new.mo_energy = e[idx]
            new.mo_occ = np.hstack(self.mo_occ)[idx]
            new.mo_coeff = np.hstack([np.kron(u[:, i:i+1], self.mo_coeff[i]) for i in (0, 1)])[:, idx]
            if valid:
                new._solved = new._solution()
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
