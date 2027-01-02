#!/usr/bin/env python

'''
Counterpoise-corrected energy, forces and geometry in a strong magnetic field

The correction removes the energy that the atoms gain only because they use the
basis functions of their neighbours. This error can be large in a strong field
and can change bond lengths and orientations.
'''

from pyscf import gto, london
from pyscf.london import hessian
from pyscf.london.mp2 import large_auxbasis

# H3 with parallel spins in a field of 1 B0 = 1 au
mol = gto.M(atom="H 0 0 0; H 2.8 0 0; H 1.4 2.4 0.3", unit="Bohr", basis="unc-aug-cc-pvtz", spin=3,
            verbose=3)
# The default auxiliary basis makes this molecule 0.9 kJ/mol too weakly bound.
aux = large_auxbasis(mol)
mf = london.UHF(mol, (0, 0, 1.)).density_fit(auxbasis=aux).run(conv_tol=1e-11, conv_tol_grad=1e-7)

# Each atom is a fragment. Atoms with more electrons need their number of unpaired
# electrons in the field, e.g. mf.counterpoise(spins=(4, 1, 1)) for CH2. The state
# of a fragment can be selected with cp.own[0].occupy_blocks({...}).
# Without a selection kernel() looks for a lower state of each atom and warns if the
# SCF calculation had ended in an excited one.
cp = mf.counterpoise()
cp.kernel()
print("Interaction energy %.3f kJ/mol, artificial part removed %.3f kJ/mol"
      % (cp.e_bind * 2625.5, cp.e_bsse * 2625.5))
print(cp.nuc_grad_method().kernel())

# needs geomeTRIC, https://github.com/leeping/geomeTRIC
mol_eq = cp.optimizer().kernel()
mf = london.UHF(mol_eq, (0, 0, 1.)).density_fit(auxbasis=aux)
mf.run(conv_tol=1e-11, conv_tol_grad=1e-7)
cp = mf.counterpoise()
cp.kernel()
print("Optimised: interaction energy %.3f kJ/mol" % (cp.e_bind * 2625.5))
res = hessian.analyse(mol_eq, hessian.hessian(cp), cp.B)
print("Negative curvatures: %d" % res["negative"])
