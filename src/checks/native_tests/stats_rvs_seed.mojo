# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""scipy.stats.<distribution>.rvs reads the random_state it is given (lane w742, 2026-12-23): the draws of beta(1, 1),
the uniform, are the uniforms themselves, (2 k + 1) / 2^53 with k the first 52 bits of Philox4x32-10 at counter i and
the seed's two words as the key, worked here from Philox itself. A given seed 5, a given seed 2^32 + 5 (its high word is
read) and no seed, which is seed 0. The conformance cases judge seed 0 alone (core/stats_dist_entry.mojo read the flag of
a given seed the other way round, so every seed drew seed 0's values)."""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.law_further import FurtherLaws
from core.law_moments_further import FurtherMoments
from core.law_ranges import LAW_RANGE_FIRST
from core.law_six import SixLaws
from core.member_dtypes import MEMBER_F64
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from core.philox import philox4x32_10
from core.result_store import result_at, result_release
from core.law_codes import ST_BETA
from core.stats_dist_entry import (
    DM_RVS, DM_STRIDE, STATS_DIST_ADDRESSES, STATS_DIST_INTS, stats_dist_fn_entry_v1,
)
from core.stats_dist_host import stats_dist_host_v1

comptime _DRAWS = 5


def _uniform(seed: UInt64, i: Int) -> Float64:
    var w = philox4x32_10(SIMD[DType.uint32, 4](UInt32(i), 0, 0, 0),
                          SIMD[DType.uint32, 2](UInt32(seed & 0xFFFFFFFF), UInt32(seed >> 32)))
    var k = (UInt64(w[0]) << 20) | (UInt64(w[1]) >> 12)
    return Float64(Int(2 * k + 1)) / 9007199254740992.0


def _draws(seed: Int, given: Bool) raises -> List[Float64]:
    """beta.rvs(1, 1, size=_DRAWS, random_state=seed or None) through the functions' entry on the host's formulas."""
    var one: List[Float64] = [1.0]
    var size: List[Float64] = [Float64(_DRAWS)]
    var host: NativeDescriptorCall = stats_dist_host_v1[LAW_RANGE_FIRST, SixLaws, FurtherLaws, FurtherMoments]
    var compute: List[NativeDescriptorCall] = [host]
    var addresses = List[Int](length=STATS_DIST_ADDRESSES, fill=0)
    addresses[1] = Int(one.unsafe_ptr())
    addresses[2] = Int(one.unsafe_ptr())
    addresses[6] = Int(size.unsafe_ptr())
    addresses[7] = Int(compute.unsafe_ptr())
    var ints = List[Int](length=STATS_DIST_INTS, fill=0)
    ints[54 + 1] = MEMBER_F64
    ints[54 + 2] = MEMBER_F64
    ints[60] = 1
    ints[62] = seed
    ints[63] = 1 if given else 0
    var entry: NativeDescriptorCall = stats_dist_fn_entry_v1[SixLaws, FurtherLaws, ""]
    var handle = native_descriptor_call(entry, DM_STRIDE * ST_BETA + DM_RVS, addresses, ints, List[Float64]())
    _ = len(one)  # read, with the size and the compute entry, through their addresses above
    _ = len(size)
    _ = len(compute)
    var kept = result_at(handle)
    var words = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(kept[].arrays[0].data.unsafe_ptr()))
    var values = List[Float64]()
    for i in range(_DRAWS):
        values.append(words[i])
    result_release(handle)
    return values^


def _judge(values: List[Float64], seed: UInt64, what: String) raises:
    for i in range(_DRAWS):
        var want = _uniform(seed, i)
        require(abs(values[i] - want) <= 1e-12, what + ": draw " + String(i) + " is " + String(values[i]) + ", want "
                + String(want))


def test_a_given_seed_is_read() raises:
    _judge(_draws(5, True), UInt64(5), "random_state=5")
    _judge(_draws(4294967301, True), UInt64(4294967301), "random_state=2^32 + 5")


def test_no_seed_is_seed_zero() raises:
    _judge(_draws(0, False), UInt64(0), "random_state=None")
    _judge(_draws(0, True), UInt64(0), "random_state=0")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
