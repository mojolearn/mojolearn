# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The chem family's device column against its host column, word for word (lane nf-chem, 2026-12-01): Morgan bits
and counts (with and without redundant environments), path counts and the descriptors of one ragged batch (rings,
aromatic and charged atoms, an H atom, a disconnected molecule, 66 molecules so the launch spans two blocks).

    pixi run mojo run -I . chem/checks/chem_device_check.mojo
"""
from std.testing import TestSuite, assert_equal
from chem.checks.chem_suite import read
from chem.chem_host import host_morgan, host_paths, host_descriptors
from chem.chem_dev import dev_morgan, dev_paths, dev_descriptors
from chem.descriptors import DESC_COUNT


def _batch() raises -> List[String]:
    var base: List[String] = [
        "CCO", "c1ccccc1", "c1ccncc1", "CC(=O)O", "CC(N)=O", "CCCC", "C1CCCCC1", "CC(=O)Oc1ccccc1C(=O)O",
        "[NH4+].[Cl-]", "[H]C([H])([H])O", "C1CC1C", "c1ccc2ccccc2c1", "O=[N+]([O-])c1ccccc1", "FC(F)(F)C#N",
        "CCN(CC)CC", "c1cc[nH]c1", "S1C=CC=C1", "CC(C)(C)c1ccc(O)cc1", "OC1CCOC1", "N#Cc1ccccc1Br", "C=CC=O",
        "CSC", "P(=O)(O)(O)O",
    ]
    var res = List[String]()
    for k in range(3):
        for s in base:
            res.append(String(s))
    return res^


def check_morgan_columns() raises:
    var b = read(_batch())
    var l = b.layout()
    for count in range(2):
        for redundant in range(2):
            var words = l.m * (1024 if count != 0 else 128)
            var h = List[UInt32](length=words, fill=UInt32(0))
            var d = List[UInt32](length=words, fill=UInt32(1))
            host_morgan(b.address(), l, 3, 1024, count, redundant, Int(h.unsafe_ptr()))
            dev_morgan(b.address(), l, 3, 1024, count, redundant, Int(d.unsafe_ptr()))
            var n = l.m * 1024 if count != 0 else l.m * 128 // 4
            for i in range(n):
                assert_equal(Int(h[i]), Int(d[i]))
    _ = len(b.words)  # the batch outlives every call that reads it through b.address()


def check_paths_columns() raises:
    var b = read(_batch())
    var l = b.layout()
    var h = List[UInt32](length=l.m * 512, fill=UInt32(0))
    var d = List[UInt32](length=l.m * 512, fill=UInt32(1))
    host_paths(b.address(), l, 1, 7, 512, 1, Int(h.unsafe_ptr()))
    dev_paths(b.address(), l, 1, 7, 512, 1, Int(d.unsafe_ptr()))
    for i in range(l.m * 512):
        assert_equal(Int(h[i]), Int(d[i]))
    _ = len(b.words)  # the batch outlives the calls that read it through b.address()


def check_descriptor_columns() raises:
    var b = read(_batch())
    var l = b.layout()
    var h = List[Float32](length=l.m * DESC_COUNT, fill=Float32(0))
    var d = List[Float32](length=l.m * DESC_COUNT, fill=Float32(-1))
    host_descriptors(b.address(), l, Int(h.unsafe_ptr()))
    dev_descriptors(b.address(), l, Int(d.unsafe_ptr()))
    var hw = h.unsafe_ptr().bitcast[UInt32]()
    var dw = d.unsafe_ptr().bitcast[UInt32]()
    for i in range(l.m * DESC_COUNT):
        assert_equal(Int(hw[i]), Int(dw[i]))
    _ = h^
    _ = d^
    _ = len(b.words)  # the batch outlives the calls that read it through b.address()


def test_chem_device_morgan_columns() raises:
    check_morgan_columns()


def test_chem_device_paths_columns() raises:
    check_paths_columns()


def test_chem_device_descriptor_columns() raises:
    check_descriptor_columns()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
