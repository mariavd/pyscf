#!/usr/bin/env python

'''
Time per iteration of GHF for linear acenes in a magnetic field of 0.01 au
perpendicular to the plane.

    bench_acenes.py [number of rings] [basis]
'''

import sys
import time
import numpy as np
from pyscf import gto, london


def acene(n, r=1.40, rh=1.09):
    '''n regular hexagons in the xy plane, coordinates in Angstrom'''
    carbon = []
    phi = np.radians(30 + 60*np.arange(6))
    for k in range(n):
        for x, y in zip(r*np.cos(phi) + (k-(n-1)/2)*r*3**.5, r*np.sin(phi)):
            if all(np.hypot(x-c[0], y-c[1]) > .1 for c in carbon):
                carbon.append((x, y, 0.))
    carbon = np.array(carbon)
    atoms = [('C', c) for c in carbon]
    for c in carbon:
        d = np.linalg.norm(carbon - c, axis=1)
        near = carbon[(d > .1) & (d < 1.2*r)]
        if len(near) == 2:
            v = 2*c - near.sum(axis=0)
            atoms.append(('H', c + rh*v/np.linalg.norm(v)))
    return atoms


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    basis = sys.argv[2] if len(sys.argv) > 2 else 'def2-tzvp'
    mol = gto.M(atom=acene(n), basis=basis, verbose=0, max_memory=60000)
    mf = london.GHF(mol, (0, 0, .01))
    mf.conv_tol = 1e-7
    stamps = []
    mf.callback = lambda envs: stamps.append(time.perf_counter())
    t0 = time.perf_counter()
    mf.with_df.build()
    t1 = time.perf_counter()
    mf.kernel()
    t2 = time.perf_counter()
    print('%d rings, %s, nao = %d, E = %.8f, converged: %s' %
          (n, basis, mol.nao, mf.e_tot, mf.converged))
    print('density fitting %.1f s, other preparation %.1f s, %d iterations, '
          '%.2f s per iteration, total %.1f s' %
          (t1-t0, stamps[0]-t1-np.median(np.diff(stamps)), len(stamps),
           np.median(np.diff(stamps)), t2-t0))
