#!/usr/bin/env python

import unittest
import ctypes
import itertools
import numpy
from pyscf.dft.numint import libdft

class KnownValues(unittest.TestCase):
    def test_empty_blocks(self):
        ao_loc = numpy.array([0,51,60,100,112,165,172], dtype=numpy.int32)

        def get_empty_mask(non0tab_mask):
            non0tab_mask = numpy.asarray(non0tab_mask, dtype=numpy.uint8)
            shls_slice = (0, non0tab_mask.size)
            empty_mask = numpy.empty(4, dtype=numpy.int8)
            empty_mask[:] = -9
            libdft.VXCao_empty_blocks(
                empty_mask.ctypes.data_as(ctypes.c_void_p),
                non0tab_mask.ctypes.data_as(ctypes.c_void_p),
                (ctypes.c_int*2)(*shls_slice),
                ao_loc.ctypes.data_as(ctypes.c_void_p))
            return empty_mask.tolist()

        def naive_emtpy_mask(non0tab_mask):
            blksize = 56
            ao_mask = numpy.zeros(ao_loc[-1], dtype=bool)
            for k, (i0, i1) in enumerate(zip(ao_loc[:-1], ao_loc[1:])):
                ao_mask[i0:i1] = non0tab_mask[k] == 1
            valued = [m.any() for m in numpy.split(ao_mask, [56, 112, 168])]
            empty_mask = ~numpy.array(valued)
            return empty_mask.astype(int).tolist()

        def check(non0tab_mask):
            if get_empty_mask(non0tab_mask) != naive_emtpy_mask(non0tab_mask):
                raise ValueError(non0tab_mask)

        for mask in list(itertools.product([0, 1], repeat=6)):
            check(mask)

    def test_empty_blocks_large_shells(self):
        # Shells with more than 56 functions can cover three or more blocks
        blksize = 56
        for ao_loc in ([0, 30, 130, 140, 300, 310],
                       [0, 168, 170, 171, 350],
                       [0, 5, 61, 117, 400, 401, 456],
                       [0, 56, 112, 224, 230]):
            ao_loc = numpy.array(ao_loc, dtype=numpy.int32)
            nbas = ao_loc.size - 1
            nao = ao_loc[-1]
            nbox = (nao + blksize - 1) // blksize
            for mask in itertools.product([0, 1], repeat=nbas):
                non0tab_mask = numpy.asarray(mask, dtype=numpy.uint8)
                empty_mask = numpy.empty(nbox+1, dtype=numpy.int8)
                empty_mask[:] = -9
                has0 = libdft.VXCao_empty_blocks(
                    empty_mask.ctypes.data_as(ctypes.c_void_p),
                    non0tab_mask.ctypes.data_as(ctypes.c_void_p),
                    (ctypes.c_int*2)(0, nbas),
                    ao_loc.ctypes.data_as(ctypes.c_void_p))
                ao_mask = numpy.zeros(nao, dtype=bool)
                for k in range(nbas):
                    ao_mask[ao_loc[k]:ao_loc[k+1]] = mask[k] == 1
                ref = [int(not ao_mask[i:i+blksize].any())
                       for i in range(0, nao, blksize)]
                self.assertEqual(empty_mask[:nbox].tolist(), ref)
                # nothing is written behind the last block
                self.assertEqual(empty_mask[nbox], -9)
                self.assertEqual(has0, int(any(ref)))

if __name__ == "__main__":
    print("Test libdft")
    unittest.main()
