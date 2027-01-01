#!/usr/bin/env python

"""
MP2, CCSD and CCSD(T) in a strong magnetic field

Carbon atom at 0.2 and 0.35 au: does it have two or four unpaired electrons?
Hartree-Fock changes to four at 0.19 au, CCSD(T) only at 0.31 au (larger basis
sets). Each state is an SCF calculation of its own.
"""

from pyscf import gto, london

for b in (.2, .35):
    e = {}
    for spin in (2, 4):
        mol = gto.M(atom="C 0 0 0", basis="aug-cc-pvdz", spin=spin, verbose=0)
        mf = london.UHF(mol, (0, 0, b)).run(conv_tol=1e-10)
        mycc = mf.CCSD().run()
        e[spin] = [mf.e_tot, mf.MP2().run().e_tot, mycc.e_tot, mycc.e_tot + mycc.ccsd_t()]
        print("B = %.2f  2|Ms| = %d  T1 diagnostic %.4f" % (b, spin, mycc.t1_diagnostic()))
    for name, x, y in zip(("HF", "MP2", "CCSD", "CCSD(T)"), e[2], e[4]):
        print("   %-8s E(4) - E(2) = %+8.1f kJ/mol" % (name, (y - x) * 2625.5))
