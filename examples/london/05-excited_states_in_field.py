#!/usr/bin/env python

"""
Excited states in a strong magnetic field with EOM-CCSD

Carbon atom at 0.2 and 0.5 au. The reference has four unpaired electrons, which
one determinant describes well. delta_ms=-1 turns an alpha into a beta electron
and gives the triplet states, among them the ground state at 0.2 au, which has a
negative excitation energy. This is the spin-flip variant of Hampe and
Stopkowicz, J. Chem. Phys. 146, 154105 (2017).
"""

from pyscf import gto, london

mol = gto.M(atom="C 0 0 0", basis="aug-cc-pvdz", spin=4, verbose=0)
for b in (.2, .5):
    mf = london.UHF(mol, (0, 0, b))
    # 1s 2s 2p(-1) 2p(0) 2p(+1), numbers of (alpha, beta) electrons for each m
    mf.occupy_blocks({0: (3, 1), -1: (1, 0), 1: (1, 0)}).run(conv_tol=1e-10)
    mycc = mf.CCSD().run()
    print("B = %.1f   E(CCSD) = %.6f" % (b, mycc.e_tot))
    for delta_ms in (0, -1):
        eom = mycc.EOMEE(nroots=3, delta_ms=delta_ms).run()
        for k in range(3):
            i, a, x = eom.excitations(k)[0]
            print("   delta Ms %2d  excitation energy %9.6f  singles %.2f  largest amplitude %d -> %d"
                  % (delta_ms, eom.e[k], eom.singles[k], i, a))
