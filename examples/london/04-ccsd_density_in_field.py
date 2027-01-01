#!/usr/bin/env python

"""
Density matrix of CCSD in a magnetic field

Magnetic moment of a carbon atom with two unpaired electrons at 0.3 au, as an
expectation value of the relaxed density matrix. The basis functions of an atom at
the gauge origin do not depend on the field, so this is -dE/dB.
"""

import numpy as np
from pyscf import gto, london

mol = gto.M(atom="C 0 0 0", basis="6-31g**", spin=2, verbose=0)
b, d = .3, 1e-3


def scf(b, dm0=None):
    return london.UHF(mol, (0, 0, b)).run(conv_tol=1e-12, conv_tol_grad=1e-7, dm0=dm0)


mf = scf(b)
h = (london.UHF(mol, (0, 0, b + d)).get_hcore() - london.UHF(mol, (0, 0, b - d)).get_hcore()) / (2 * d)
for name, dm in (("HF", mf.make_rdm1()), ("MP2", mf.MP2().run().make_rdm1()),
                 ("CCSD", mf.CCSD().run().make_rdm1())):
    print("%-5s magnetic moment %.6f au" % (name, -np.einsum("sij,sji->", h, dm).real))
e = [scf(b + x).CCSD().run(conv_tol=1e-10, conv_tol_normt=1e-8).e_tot for x in (d, -d)]
print("CCSD, numerical derivative %.6f au" % ((e[1] - e[0]) / (2 * d)))
