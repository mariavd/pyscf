#!/usr/bin/env python

"""
Is a structure in a strong magnetic field a minimum or a saddle point?

Closed-shell H2 in a field of 0.2 au: with the molecule along the field the
energy has a minimum, across the field it is a saddle point, because the
molecule turns towards the field.
"""

from pyscf import gto, london
from pyscf.london import hessian

for name, axis in (("along", (0, 0, 1)), ("across", (1, 0, 0))):
    r = 1.35
    for it in range(8):  # simple optimisation of the bond length
        mol = gto.M(atom=[("H", (0, 0, 0)), ("H", [r * k for k in axis])], unit="B",
                    basis="cc-pvdz", verbose=0)
        mf = london.RHF(mol, (0, 0, .2)).run(conv_tol=1e-11, conv_tol_grad=1e-7)
        g = hessian.gradient(mf)
        if abs(g).max() < 1e-5:
            break
        r -= g[1].dot(axis) / .4
    res = hessian.analyse(mol, hessian.hessian(mf), mf.B, g)
    print("%-6s R = %.3f bohr, negative curvatures: %d" % (name, r, res["negative"]))
    for c, t in zip(res["curvature"], res["turning"]):
        print("   curvature %+.4f hartree/bohr^2, turning %.2f" % (c, t))
