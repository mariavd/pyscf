#!/usr/bin/env python

'''
Analytic forces and geometry optimisation in a strong magnetic field

RHF, UHF and GHF with London orbitals have analytic nuclear gradients. The
orientation of the molecule in the field is a degree of freedom: geomeTRIC
optimises it together with the bond lengths and angles.
'''

from pyscf import gto, london

# H2 with parallel spins is bound across a field of 1 B0 = 1 au
mol = gto.M(atom="H 0 0 0; H 2.9 0 0.6", unit="Bohr", basis="unc-aug-cc-pvtz", spin=2)
mf = london.UHF(mol, (0, 0, 1.))
mf.conv_tol = 1e-11
mf.conv_tol_grad = 1e-7
mf.kernel()

g = mf.nuc_grad_method().kernel()
print("Derivatives of the energy (hartree/bohr)")
print(g)

# needs geomeTRIC, https://github.com/leeping/geomeTRIC
mol_eq = mf.nuc_grad_method().optimizer().kernel()
print("Optimised geometry (bohr)")
print(mol_eq.atom_coords())
