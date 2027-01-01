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
SCF in a uniform finite magnetic field with London orbitals.

Conventions (atomic units)::

    H = 1/2 (p + A)^2 + B.s,  A(r) = 1/2 B x (r - O)
    w_mu(r) = chi_mu(r) exp(-i A_mu.r),  A_mu = 1/2 B x (R_mu - O)

LDA, GGA, meta-GGA (with tau - |j_p|^2/(2 rho), as in cTPSS) and global hybrid
functionals. RHF and RKS have closed shells, UHF and UKS a fixed number of alpha electrons
(spin against the field) and beta electrons, GHF and GKS a free spin direction.
follow_orbitals and occupy_blocks select a state other than the lowest one.
mf.nuc_grad_method() gives analytic nuclear gradients for RHF, UHF and GHF. The module hessian has
numerical Hessians for all methods and numerical forces for DFT, to tell minima from saddle points.
mf.counterpoise() gives energies, forces and Hessians without the basis set superposition error.
Two-electron integrals are density fitted. The auxiliary basis is df.large_auxbasis(mol), made for the
orbital basis; mf.density_fit("small") is faster, with errors of up to 3 kJ/mol in the binding
energies of small hydrogen clusters in strong fields, see the module counterpoise.
mf.MP2() and mf.CCSD() give correlation energies for RHF, UHF and GHF; ccsd_t() of the latter adds
the perturbative triples, EOMEE() excited states with EOM-CCSD, with or without spin flip.
"""

from pyscf.london.scf import RHF, UHF, GHF
from pyscf.london.dft import RKS, UKS, GKS
