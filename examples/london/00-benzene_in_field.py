#!/usr/bin/env python

'''
Benzene in a strong uniform magnetic field, with London orbitals.

The field is given in atomic units: 1 au = 235052 T.
'''

import numpy as np
from pyscf import gto, london
from pyscf.london.current import eval_rho_j

phi = np.radians(30 + 60*np.arange(6))
ring = np.array([np.cos(phi), np.sin(phi), 0*phi]).T
mol = gto.M(
    atom=[('C', r) for r in 1.39*ring] + [('H', r) for r in 2.48*ring],
    basis='def2-svp',
    verbose=4)

# Closed shell, field perpendicular to the ring
B = (0, 0, .01)
mf = london.RKS(mol, B, xc='pbe0')
mf.kernel()

# Two components, with the spin Zeeman term. For open shells set mol.spin.
# The energy does not depend on the gauge origin.
mf2c = london.GHF(mol, B, origin=(1, 2, 3))
mf2c.kernel()

# <L> with respect to (0,0,0)
lz = np.einsum('xij,ji->x', mf.angular_momentum_matrix(), mf.make_rdm1()).real
print('<L> =', lz)

# Electron density and current density (atomic units, electrons have charge -1)
# on a line through the ring, 1 bohr above the plane
coords = np.zeros((9, 3))
coords[:, 0] = np.arange(9)
coords[:, 2] = 1
rho, j = eval_rho_j(mol, mf.make_rdm1(), coords, B)
for r, n, v in zip(coords, rho, j.T):
    print('x = %.0f  rho = %.6f  j = %11.3e %11.3e %11.3e' % (r[0], n, *v))

# A finite-field calculation of Turbomole ($soghf, $magnetic field) can be read
# from its files spinor.r and spinor.i:
#   from pyscf.london.current import read_turbomole
#   mo = read_turbomole('directory', mol)[:, :mol.nelectron]
#   rho, j = eval_rho_j(mol, mo.dot(mo.conj().T), coords, B)
