#!/usr/bin/env python

"""
Density matrix and current density of MP2 in a magnetic field

OH radical in a tilted field of 0.25 au. The relaxed density matrix gives the
derivatives of the energy, its natural orbitals can be written for GIMIC.
"""

import numpy as np
from pyscf import gto, london
from pyscf.london import density, current

B = np.array([.15, 0, .2])
mol = gto.M(atom="O 0 0 0; H 0 0 1.83", unit="B", basis="6-31g**", spin=1, verbose=0)
mf = london.UHF(mol, B).run(conv_tol=1e-11)
dm = {"HF": mf.make_rdm1(), "MP2": mf.MP2().run().make_rdm1()}

x = np.array([[1., 0, 1], [0, 1., 1], [-1., 0, 1]])
for name, d in dm.items():
    occ, c = density.natural_orbitals(mf, d)
    print(name, "largest and smallest occupation number: %.4f %.1e" % (occ[0], occ[-1]))
    print("  orbital current density at three points\n", current.eval_rho_j(mol, d, x, B)[1].T)

# GIMIC: with the module xdensff of tools/pyscf2gimic,
# xdensff.export_orbitals(mol, c, B, "directory", mf.origin, london=True, occ=occ, ovlp=mf.get_ovlp())
