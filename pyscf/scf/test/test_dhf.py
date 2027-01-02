#!/usr/bin/env python
# Copyright 2014-2020 The PySCF Developers. All Rights Reserved.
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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#

import numpy
import unittest
from pyscf import gto
from pyscf import scf
from pyscf import lib

def setUpModule():
    global mol, mf, h4
    mol = gto.M(
        verbose = 7,
        output = '/dev/null',
        atom = '''
            O     0    0        0
            H     0    -0.757   0.587
            H     0    0.757    0.587''',
        basis = '631g',
    )

    mf = scf.dhf.UHF(mol)
    mf.conv_tol_grad = 1e-5
    mf.kernel()

    h4 = gto.M(
        verbose = 7,
        output = '/dev/null',
        atom = '''
            H     0    0        1
            H     1    1        0
            H     0    -0.757   0.587
            H     0    0.757    0.587''',
        basis = ('sto3g', [[1,[0.3,1]]]),
    )

def tearDownModule():
    global mol, mf, h4
    mol.stdout.close()
    h4.stdout.close()
    del mol, mf, h4


class KnownValues(unittest.TestCase):
    def test_init_guess_minao(self):
        dm = scf.dhf.get_init_guess(mol, key='minao')
        self.assertAlmostEqual(abs(dm).sum(), 14.859714177083553, 8)

    def test_init_guess_huckel(self):
        dm = scf.dhf.DHF(mol).get_init_guess(mol, key='huckel')
        self.assertAlmostEqual(lib.fp(dm), (-0.6090467376579871-0.08968155321478456j), 8)

    def test_init_guess_mod_huckel(self):
        dm = scf.dhf.DHF(mol).get_init_guess(mol, key='mod_huckel')
        self.assertAlmostEqual(lib.fp(dm), (-0.5563045659111319-0.0897593233637678j), 8)

    def test_init_guess_sap(self):
        dm = scf.dhf.DHF(mol).get_init_guess(mol, key='sap')
        self.assertAlmostEqual(lib.fp(dm), (-0.3165252968705663-0.21867900769448959j), 8)

    def test_get_hcore(self):
        h = mf.get_hcore()
        self.assertAlmostEqual(numpy.linalg.norm(h), 129.81389477933607, 7)

    def test_get_ovlp(self):
        s = mf.get_ovlp()
        self.assertAlmostEqual(numpy.linalg.norm(s), 6.9961451281502809, 9)

    def test_1e(self):
        mf = scf.dhf.HF1e(mol)
        self.assertAlmostEqual(mf.scf(), -23.888778707255078, 7)

    def test_analyze(self):
        (pop, chg), dip = mf.analyze()
        self.assertAlmostEqual(numpy.linalg.norm(pop), 2.2858506185320837, 6)

    def test_scf(self):
        self.assertAlmostEqual(mf.e_tot, -76.038520455193833, 6)

    def test_energy_tot(self):
        e = mf.energy_tot(mf.make_rdm1())
        self.assertAlmostEqual(e, mf.e_tot, 9)

    def test_get_grad(self):
        g = mf.get_grad(mf.mo_coeff, mf.mo_occ)
        self.assertAlmostEqual(abs(g).max(), 0, 5)

    def test_rhf(self):
        mol = gto.M(
            verbose = 5,
            output = '/dev/null',
            atom = '''
                O     0    0        0
                H     0    -0.757   0.587
                H     0    0.757    0.587''',
            basis = '631g',
        )
        mf = scf.dhf.RHF(mol)
        mf.with_ssss = False
        mf.conv_tol_grad = 1e-5
        self.assertAlmostEqual(mf.kernel(), -76.03852477545016, 8)

        mf.ssss_approx = None
        mf.conv_tol_grad = 1e-5
        self.assertAlmostEqual(mf.kernel(), -76.03852480744785, 8)

    def test_get_veff(self):
        n4c = mol.nao_2c() * 2
        numpy.random.seed(1)
        dm = numpy.random.random((n4c,n4c))+numpy.random.random((n4c,n4c))*1j
        dm = dm + dm.T.conj()
        v = mf.get_veff(mol, dm)
        self.assertAlmostEqual(lib.fp(v), (-21.613084684028077-28.50754366262467j), 8)

        mf1 = mf.copy()
        mf1.direct_scf = False
        v1 = mf1.get_veff(mol, dm)
        self.assertAlmostEqual(abs(v-v1).max(), 0, 9)

    def test_get_jk(self):
        n2c = h4.nao_2c()
        n4c = n2c * 2
        c1 = .5 / lib.param.LIGHT_SPEED
        eri0 = numpy.zeros((n4c,n4c,n4c,n4c), dtype=numpy.complex128)
        eri0[:n2c,:n2c,:n2c,:n2c] = h4.intor('int2e_spinor')
        eri0[n2c:,n2c:,:n2c,:n2c] = h4.intor('int2e_spsp1_spinor') * c1**2
        eri0[:n2c,:n2c,n2c:,n2c:] = eri0[n2c:,n2c:,:n2c,:n2c].transpose(2,3,0,1)
        ssss = h4.intor('int2e_spsp1spsp2_spinor') * c1**4
        eri0[n2c:,n2c:,n2c:,n2c:] = ssss
        eri0bak = eri0.copy()

        # to setup mf.opt
        mf = h4.DHF().build()
        mf._coulomb_level = 'SSSS'

        numpy.random.seed(1)
        dm = numpy.random.random((2,n4c,n4c))+numpy.random.random((2,n4c,n4c))*1j
        dm = dm + dm.transpose(0,2,1).conj()
        vj0 = numpy.einsum('ijkl,lk->ij', eri0, dm[0])
        vk0 = numpy.einsum('ijkl,jk->il', eri0, dm[0])
        vj, vk = mf.get_jk(h4, dm[0], hermi=1)
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        vj0 = numpy.einsum('ijkl,xlk->xij', ssss, dm[:,n2c:,n2c:])
        vk0 = numpy.einsum('ijkl,xjk->xil', ssss, dm[:,n2c:,n2c:])
        vj, vk = scf.dhf._call_veff_ssss(h4, dm, hermi=1)
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        eri0[n2c:,n2c:,n2c:,n2c:] = 0
        vj0 = numpy.einsum('ijkl,xlk->xij', eri0, dm)
        vk0 = numpy.einsum('ijkl,xjk->xil', eri0, dm)
        vj, vk = scf.dhf.get_jk(h4, dm, hermi=1, coulomb_allow='SSLL')
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        eri0[n2c:,n2c:,:n2c,:n2c] = 0
        eri0[:n2c,:n2c,n2c:,n2c:] = 0
        vj0 = numpy.einsum('ijkl,lk->ij', eri0, dm[0])
        vk0 = numpy.einsum('ijkl,jk->il', eri0, dm[0])
        vj, vk = scf.dhf.get_jk(h4, dm[0], hermi=1, coulomb_allow='LLLL')
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        eri0 = eri0bak
        numpy.random.seed(1)
        dm = numpy.random.random((2,n4c,n4c))+numpy.random.random((2,n4c,n4c))*1j
        vj0 = numpy.einsum('ijkl,lk->ij', eri0, dm[0])
        vk0 = numpy.einsum('ijkl,jk->il', eri0, dm[0])
        vj, vk = mf.get_jk(h4, dm[0], hermi=0)
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        vj0 = numpy.einsum('ijkl,xlk->xij', ssss, dm[:,n2c:,n2c:])
        vk0 = numpy.einsum('ijkl,xjk->xil', ssss, dm[:,n2c:,n2c:])
        vj, vk = scf.dhf._call_veff_ssss(h4, dm, hermi=0)
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        eri0[n2c:,n2c:,n2c:,n2c:] = 0
        vj0 = numpy.einsum('ijkl,xlk->xij', eri0, dm)
        vk0 = numpy.einsum('ijkl,xjk->xil', eri0, dm)
        vj, vk = scf.dhf.get_jk(h4, dm, hermi=0, coulomb_allow='SSLL')
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

        eri0[n2c:,n2c:,:n2c,:n2c] = 0
        eri0[:n2c,:n2c,n2c:,n2c:] = 0
        vj0 = numpy.einsum('ijkl,lk->ij', eri0, dm[0])
        vk0 = numpy.einsum('ijkl,jk->il', eri0, dm[0])
        vj, vk = scf.dhf.get_jk(h4, dm[0], hermi=0, coulomb_allow='LLLL')
        self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 12)

    def test_ssll_screening(self):
        # The screening of (SS|LL) has to look at every block of every density
        # matrix. Most matrices here have one block only.
        n2c = h4.nao_2c()
        n4c = n2c * 2
        c1 = .5 / lib.param.LIGHT_SPEED
        eri0 = numpy.zeros((n4c,n4c,n4c,n4c), dtype=numpy.complex128)
        eri0[:n2c,:n2c,:n2c,:n2c] = h4.intor('int2e_spinor')
        eri0[n2c:,n2c:,:n2c,:n2c] = h4.intor('int2e_spsp1_spinor') * c1**2
        eri0[:n2c,:n2c,n2c:,n2c:] = eri0[n2c:,n2c:,:n2c,:n2c].transpose(2,3,0,1)
        opt = h4.DHF().init_direct_scf()[:3]

        numpy.random.seed(2)
        full = numpy.random.random((4,n4c,n4c))+numpy.random.random((4,n4c,n4c))*1j
        ll, ss, sl, ls = numpy.zeros_like(full)
        ll[:n2c,:n2c] = full[0,:n2c,:n2c]
        ss[n2c:,n2c:] = full[1,n2c:,n2c:]
        sl[n2c:,:n2c] = full[2,n2c:,:n2c]
        ls[:n2c,n2c:] = full[3,:n2c,n2c:]
        zero = numpy.zeros_like(ll)
        for hermi, dms in ((0, [sl]), (0, [ls]), (0, [ss]), (0, [ll]),
                           (0, [zero, sl]), (0, [zero, ls]), (0, [ll, ss, sl, ls]),
                           (1, [sl]), (1, [ss]), (1, [ll]), (1, [zero, zero, sl]),
                           (1, [ll, zero, sl, ss])):
            dm = numpy.array(dms)
            if hermi:
                dm = dm + dm.transpose(0,2,1).conj()
            vj0 = numpy.einsum('ijkl,xlk->xij', eri0, dm)
            vk0 = numpy.einsum('ijkl,xjk->xil', eri0, dm)
            vj, vk = scf.dhf.get_jk_coulomb(h4, dm, hermi, 'SSLL', *opt)
            self.assertAlmostEqual(abs(vj0 - vj).max(), 0, 10)
            self.assertAlmostEqual(abs(vk0 - vk).max(), 0, 10)

    def test_get_jk_with_gaunt_breit_high_cost(self):
        n2c = h4.nao_2c()
        n4c = n2c * 2
        c1 = .5 / lib.param.LIGHT_SPEED
        eri0 = numpy.zeros((n4c,n4c,n4c,n4c), dtype=numpy.complex128)
        eri0[:n2c,:n2c,:n2c,:n2c] = h4.intor('int2e_spinor')
        eri0[n2c:,n2c:,:n2c,:n2c] = h4.intor('int2e_spsp1_spinor') * c1**2
        eri0[:n2c,:n2c,n2c:,n2c:] = eri0[n2c:,n2c:,:n2c,:n2c].transpose(2,3,0,1)
        eri0[n2c:,n2c:,n2c:,n2c:] = h4.intor('int2e_spsp1spsp2_spinor') * c1**4

        numpy.random.seed(1)
        dm = numpy.random.random((2,n4c,n4c))+numpy.random.random((2,n4c,n4c))*1j
        dm = dm + dm.transpose(0,2,1).conj()

        eri1 = eri0.copy()
        eri0 -= _fill_gaunt(h4, h4.intor('int2e_ssp1ssp2_spinor') * c1**2)
        vj0 = numpy.einsum('ijkl,xlk->xij', eri0, dm)
        vk0 = numpy.einsum('ijkl,xjk->xil', eri0, dm)

        mf = scf.dhf.DHF(h4)
        mf.with_gaunt = True
        vj1, vk1 = mf.get_jk(h4, dm, hermi=1)
        self.assertTrue(numpy.allclose(vj0, vj1))
        self.assertTrue(numpy.allclose(vk0, vk1))

        eri1 += _fill_gaunt(h4, h4.intor('int2e_breit_ssp1ssp2_spinor', comp=1) * c1**2)
        vj0 = numpy.einsum('ijkl,xlk->xij', eri1, dm)
        vk0 = numpy.einsum('ijkl,xjk->xil', eri1, dm)

        mf = scf.dhf.DHF(h4)
        mf.with_breit = True
        vj1, vk1 = mf.get_jk(h4, dm, hermi=1)
        self.assertTrue(numpy.allclose(vj0, vj1))
        self.assertTrue(numpy.allclose(vk0, vk1))

    def test_gaunt_breit_screening(self):
        # Density matrices with a single element. The screening has to look at
        # the block of the density matrix that each contraction needs.
        mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; O 0 0 6.; H 0 .757 6.587',
                    basis='uncsto3g', verbose=0)
        n2c = mol.nao_2c()
        i, j = 1, mol.ao_loc_2c()[mol.aoslice_by_atom()[1,0]]
        elements = {'LL': (i, j), 'SS': (n2c+i, n2c+j),
                    'LS': (i, n2c+j), 'SL': (n2c+i, j)}
        for with_breit in (False, True):
            mf = mol.DHF().set(with_gaunt=True, with_breit=with_breit)
            opt = mf.init_direct_scf()[3:]
            for hermi in (0, 1):
                dms = numpy.zeros((5, n2c*2, n2c*2), dtype=numpy.complex128)
                for dm, ij in zip(dms[1:], elements.values()):
                    dm[ij] = 1
                if hermi:
                    dms = dms + dms.conj().transpose(0,2,1)
                ref = scf.dhf._call_veff_gaunt_breit(mol, dms, hermi, None, with_breit)
                for n, dm in enumerate(dms):
                    vj, vk = scf.dhf._call_veff_gaunt_breit(mol, dm, hermi, opt, with_breit)
                    self.assertAlmostEqual(abs(vj - ref[0][n]).max(), 0, 11)
                    self.assertAlmostEqual(abs(vk - ref[1][n]).max(), 0, 11)
                vj, vk = scf.dhf._call_veff_gaunt_breit(mol, dms, hermi, opt, with_breit)
                self.assertAlmostEqual(abs(vj - ref[0]).max(), 0, 11)
                self.assertAlmostEqual(abs(vk - ref[1]).max(), 0, 11)

    def test_gaunt(self):
        erig = _fill_gaunt(h4, h4.intor('int2e_ssp1ssp2_spinor'))

        n4c = erig.shape[0]
        numpy.random.seed(1)
        dm = numpy.random.random((2,n4c,n4c))+numpy.random.random((2,n4c,n4c))*1j
        c1 = .5 / lib.param.LIGHT_SPEED
        vj0 = -numpy.einsum('ijkl,xlk->xij', erig, dm) * c1**2
        vk0 = -numpy.einsum('ijkl,xjk->xil', erig, dm) * c1**2
        vj1, vk1 = scf.dhf._call_veff_gaunt_breit(h4, dm, hermi=0)
        self.assertAlmostEqual(abs(vj0 - vj1).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk1).max(), 0, 12)

        dm = dm + dm.transpose(0,2,1).conj()
        c1 = .5 / lib.param.LIGHT_SPEED
        vj0 = -numpy.einsum('ijkl,xlk->xij', erig, dm) * c1**2
        vk0 = -numpy.einsum('ijkl,xjk->xil', erig, dm) * c1**2
        vj1, vk1 = scf.dhf._call_veff_gaunt_breit(h4, dm)
        self.assertTrue(numpy.allclose(vj0, vj1))
        self.assertTrue(numpy.allclose(vk0, vk1))

#    def test_breit(self):
#        mol = gto.M(atom='Cl',
#                    basis={'Cl': gto.parse('''
#                                           Cl  S 5.5    1.0
#                                           Cl  P 9.053563477       1.0''')},
#                    charge=9)
#        mf = mol.DHF().set(with_breit=True)
#        mf.run()
#        self.assertTrue(mf.e_tot, -234.888983310961, 8)
#
#        mf.with_ssss = False
#        mf.run()
#        self.assertTrue(mf.e_tot, -234.888999687936, 8)

    def test_breit_high_cost(self):
        erig = _fill_gaunt(h4, h4.intor('int2e_breit_ssp1ssp2_spinor', comp=1))

        n4c = erig.shape[0]
        numpy.random.seed(1)
        dm = numpy.random.random((n4c,n4c))+numpy.random.random((n4c,n4c))*1j
        c1 = .5 / lib.param.LIGHT_SPEED
        vj0 = numpy.einsum('ijkl,lk->ij', erig, dm) * c1**2
        vk0 = numpy.einsum('ijkl,jk->il', erig, dm) * c1**2
        vj1, vk1 = scf.dhf._call_veff_gaunt_breit(h4, dm, hermi=0, with_breit=True)
        self.assertAlmostEqual(abs(vj0 - vj1).max(), 0, 12)
        self.assertAlmostEqual(abs(vk0 - vk1).max(), 0, 12)

        dm = dm + dm.T.conj()
        c1 = .5 / lib.param.LIGHT_SPEED
        vj0 = numpy.einsum('ijkl,lk->ij', erig, dm) * c1**2
        vk0 = numpy.einsum('ijkl,jk->il', erig, dm) * c1**2
        vj1, vk1 = scf.dhf._call_veff_gaunt_breit(h4, dm, with_breit=True)
        self.assertTrue(numpy.allclose(vj0, vj1))
        self.assertTrue(numpy.allclose(vk0, vk1))

    def test_time_rev_matrix(self):
        s = mol.intor_symmetric('int1e_ovlp_spinor')
        ts = scf.dhf.time_reversal_matrix(mol, s)
        self.assertTrue(numpy.allclose(s, ts))

    def test_get_occ(self):
        mo_energy = mf.mo_energy.copy()
        n2c = mo_energy.size // 2
        mo_energy[n2c] -= lib.param.LIGHT_SPEED**2*2
        mo_energy[n2c+6] -= lib.param.LIGHT_SPEED**2*2
        occ = mf.get_occ(mo_energy)
        self.assertEqual(list(occ[n2c:]),
                [0.,1.,1.,1.,1.,1.,0.,1.,1.,1.,1.,1.,
                 0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.])

    def test_rkb_diffuse_h2(self):
        # Four SS directions are below 1e-6, although LL is full rank.
        # Independent truncation skipped the lowest two electronic spinors.
        h2 = gto.M(atom='H 0 0 0; H 0 0 .7414', basis='aug-cc-pvdz', verbose=0)
        n = h2.nao_2c()
        for cls in (scf.dhf.DHF, scf.dhf.RDHF):
            with self.subTest(method=cls.__name__), lib.temporary_env(
                    scf.hf, remove_overlap_zero_eigenvalue=True,
                    overlap_zero_eigenvalue_threshold=1e-6):
                method = cls(h2).run()
                self.assertTrue(method.converged)
                self.assertEqual(method.mo_coeff.shape, (2*n, 2*n))
                numpy.testing.assert_array_equal(numpy.flatnonzero(method.mo_occ), [n,n+1])
                self.assertAlmostEqual(method.e_tot, -1.12880468014, 8)
                # Filling the correct pair alone can recover the energy
                # while leaving an incorrect virtual spectrum.
                self.assertAlmostEqual(method.mo_energy[n+2], .06147612, 6)

    def test_rkb_projected_overlap(self):
        h2 = gto.M(atom='H 0 0 0; H 0 0 .7414', basis='aug-cc-pvdz', verbose=0)
        n = h2.nao_2c()
        for cls in (scf.dhf.DHF, scf.dhf.RDHF):
            with self.subTest(method=cls.__name__), lib.temporary_env(
                    scf.hf, remove_overlap_zero_eigenvalue=True,
                    overlap_zero_eigenvalue_threshold=1e-3):
                method = cls(h2)
                s = method.get_ovlp()
                x = method.check_linear_dependency(s)
                # This cutoff removes a large-component pair. Its kinetic
                # image must be removed from SS even if the metrics differ.
                m = n - 2
                self.assertEqual(x.shape, (2*n, 2*m))
                numpy.testing.assert_allclose(x.conj().T @ s @ x, numpy.eye(2*m), atol=1e-10)
                _, v = numpy.linalg.eigh(s[:n,:n])
                for block in (x[:n], x[n:]):
                    numpy.testing.assert_allclose(v[:,:2].conj().T @ block, 0, atol=1e-9)
                e, c = method.eig(method.get_hcore(), s, x=x)
                self.assertEqual(numpy.count_nonzero(e < -lib.param.LIGHT_SPEED**2), m)
                numpy.testing.assert_allclose(c.conj().T @ s @ c, numpy.eye(2*m), atol=1e-10)

    def test_rkb_speed_of_light(self):
        # Scaling c changes the SS norm but cannot change the RKB rank.
        hf = gto.M(atom='H 0 0 .917; F 0 0 0', basis='cc-pvdz', verbose=0)
        n = hf.nao_2c()
        with lib.temporary_env(lib.param, LIGHT_SPEED=10*lib.param.LIGHT_SPEED):
            for cls in (scf.dhf.DHF, scf.dhf.RDHF):
                method = cls(hf)
                s = method.get_ovlp()
                x = method.check_linear_dependency(s)
                self.assertEqual(x.shape, (2*n, 2*n))
                e, c = method.eig(method.get_hcore(), s, x=x)
                self.assertEqual(numpy.count_nonzero(e < -lib.param.LIGHT_SPEED**2), n)
                occ = method.get_occ(e, c)
                numpy.testing.assert_array_equal(numpy.flatnonzero(occ),
                                                 numpy.arange(n, n+hf.nelectron))

    def test_rkb_singular_small_component(self):
        he = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
        n = he.nao_2c()
        for cls in (scf.dhf.DHF, scf.dhf.RDHF):
            method = cls(he)
            s = method.get_ovlp()
            s[n:,n:] = numpy.kron(numpy.ones((n//2, n//2)), numpy.eye(2))
            with self.assertRaisesRegex(numpy.linalg.LinAlgError, 'small-component'):
                method.check_linear_dependency(s)

    def test_unbalanced_occupations(self):
        # Simulate the old independent SS truncation on an ordered spectrum.
        with self.assertRaisesRegex(ValueError, 'Unbalanced Dirac spectrum'):
            mf.get_occ(mf.mo_energy[2:])
        with self.assertRaisesRegex(ValueError, 'Unbalanced Dirac spectrum'):
            mf.get_occ(mf.mo_energy[1:])

    def test_no_virtual_spinors(self):
        he = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
        method = scf.dhf.DHF(he).run()
        self.assertTrue(method.converged)
        numpy.testing.assert_array_equal(method.mo_occ, [0,0,1,1])
        self.assertNotIn('gap', method.scf_summary)

    def test_x2c(self):
        mfx2c = mf.x2c().run()
        self.assertAlmostEqual(mfx2c.e_tot, -76.032703699443999, 9)

    def test_h2_sto3g(self):
        # There was a bug of cache size in lib/vhf/r_direct.c for minimal
        # system
        mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto3g', verbose=0)
        e = mol.DHF().kernel()
        self.assertAlmostEqual(e, -1.066122658859047, 12)

    def test_he_with_gaunt(self):
        mol = gto.M(
            atom=[['He', (0.,0.,0.)]],
            basis = {
                'He': [(0, 0, (1, 1)),
                       (0, 0, (3, 1)),
                       (1, 0, (1, 1)), ]})
        method = mol.DHF()
        energy = method.scf()
        self.assertAlmostEqual(energy, -2.38146942868, 8)
        method.with_gaunt = True
        energy = method.scf()
        self.assertAlmostEqual(energy, -2.38138339005, 8)
        method.with_breit = True
        energy = method.scf()
        self.assertAlmostEqual(energy, -2.38138339005, 8)

def _fill_gaunt(mol, erig):
    n2c = erig.shape[0]
    n4c = n2c * 2

    tao = numpy.asarray(mol.time_reversal_map())
    idx = abs(tao)-1 # -1 for C indexing convention
    sign_mask = tao<0

    eri0 = numpy.zeros((n4c,n4c,n4c,n4c), dtype=numpy.complex128)
    eri0[:n2c,n2c:,:n2c,n2c:] = erig # ssp1ssp2

    eri2 = erig[idx[:,None],idx] # sps1ssp2
    eri2[sign_mask,:] *= -1
    eri2[:,sign_mask] *= -1
    eri2 = -eri2.transpose(1,0,2,3)
    eri0[n2c:,:n2c,:n2c,n2c:] = eri2

    eri2 = erig[:,:,idx[:,None],idx] # ssp1sps2
    eri2[:,:,sign_mask,:] *= -1
    eri2[:,:,:,sign_mask] *= -1
    eri2 = -eri2.transpose(0,1,3,2)
    #self.assertTrue(numpy.allclose(eri0, eri2))
    eri0[:n2c,n2c:,n2c:,:n2c] = eri2

    eri2 = erig[idx[:,None],idx]
    eri2 = eri2[:,:,idx[:,None],idx] # sps1sps2
    eri2 = eri2.transpose(1,0,3,2)
    eri2[sign_mask,:] *= -1
    eri2[:,sign_mask] *= -1
    eri2[:,:,sign_mask,:] *= -1
    eri2[:,:,:,sign_mask] *= -1
    eri0[n2c:,:n2c,n2c:,:n2c] = eri2
    return eri0


if __name__ == "__main__":
    print("Full Tests for dhf")
    unittest.main()
