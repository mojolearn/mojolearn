# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The rows a bag's members draw on a GPU library's device (xtrees/ops_device_elem.mojo `weighted_units_device`,
`sample_units_device`; lane w1400) are the ones a CPU library draws over its cores (ensemble/bag_draws.mojo
`bag_draw_units`), number for number: with and without weights, with and without replacement, from 600 rows (three chunks of
the cumulative sum) for members 4, 5 and 6.

Fail-proof edits: in either device function draw member u on the stream `first` instead of `first` + 2 u; give a row of no
weight the clock 0 instead of CLOCK_NEVER in `clock_key_kernel`.
"""
from std.testing import TestSuite, assert_equal, assert_true
from ensemble.bag_draws import BagWeights, bag_draw_units, bag_weights
from xtrees.ops_device_elem import sample_units_device, weighted_units_device

comptime _ROWS = 600
comptime _DRAWN = 300
comptime _MEMBERS = 3
comptime _FIRST = 4
comptime _SEED = 11


def _addresses(words: List[Int32]) -> List[Int]:
    """Member u's _DRAWN words of the block."""
    var at = List[Int](capacity=_MEMBERS)
    for u in range(_MEMBERS):
        at.append(Int(words.unsafe_ptr()) + 4 * u * _DRAWN)
    return at^


def _same(weighted: Bool, replace: Bool) raises:
    var w = List[Float32](length=_ROWS, fill=Float32(0))
    for i in range(_ROWS):
        if i % 7 != 0:
            w[i] = Float32(0.37) * Float32(i % 5 + 1)
    var weights = bag_weights(Int(w.unsafe_ptr()), _ROWS)
    var host = List[Int32](length=_MEMBERS * _DRAWN, fill=Int32(-1))
    var device = List[Int32](length=_MEMBERS * _DRAWN, fill=Int32(-2))
    var host_at = _addresses(host)
    var device_at = _addresses(device)
    bag_draw_units(host_at, List[Int](length=_MEMBERS, fill=0), _FIRST, weights, weighted, _ROWS, _DRAWN, replace, 0, 0,
                   False, _SEED)
    if weighted:
        weighted_units_device(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(weights.w64.unsafe_ptr())),
                              _ROWS, device_at, _DRAWN, _SEED, 2 * _FIRST, replace)
        _ = len(weights.w64)
    else:
        sample_units_device(device_at, _ROWS, _DRAWN, replace, _SEED, 2 * _FIRST)
    var apart = 0
    for k in range(_MEMBERS * _DRAWN):
        assert_equal(device[k], host[k])
        if weighted:
            assert_true(Int(device[k]) % 7 != 0)
        if k >= _DRAWN and device[k] != device[k - _DRAWN]:
            apart += 1
    assert_true(apart > 0)  # (the members draw apart)
    _ = len(w)


def test_weighted_with_replacement() raises:
    _same(True, True)


def test_weighted_without_replacement() raises:
    _same(True, False)


def test_even_with_replacement() raises:
    _same(False, True)


def test_even_without_replacement() raises:
    _same(False, False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
