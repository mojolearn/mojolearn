# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""rankdata (lane flowsom-1, 2026-11-29; bindings/prep_rankdata_run.mojo over x_prep/sc_prep.mojo THE RANKDATA) on
the host program runner, against scipy.stats.rankdata's documented values:

    [0, 2, 3, 2]: average [1, 2.5, 4, 2.5], min [1, 2, 4, 2], max [1, 3, 4, 3], dense [1, 2, 3, 2],
        ordinal [1, 2, 4, 3] (scipy's docstring)
    [[0, 2, 2], [3, 2, 5]] by row (scipy's docstring: [[1, 2.5, 2.5], [2, 1, 3]]) and by column
        ([[1, 1.5, 1], [2, 1.5, 2]])
    [0, 2, 3, nan, -2, nan]: propagate all NaN; omit [2, 3, 4, nan, 1, nan] (scipy's docstring); -0.0 ties 0.0
    3000 values i % 7 (THE RANK's chunks above one: ties across chunks): dense i % 7 + 1, min and max by the counts
    nan_policy raise: the ranked count word
    lane w656: the ranks are float64 word pairs; `_put_rank` writes twice / 2 exactly where float32 cannot
        (2^25 + 1 halves to 16777216.5, which rounds to 16777216 in float32), 0.5, 1.5, and NaN for 0
"""
from std.memory import bitcast
from std.testing import TestSuite
from x_prep.common import FP
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from x_prep.sc_prep import SP_RD_AVERAGE, SP_RD_MIN, SP_RD_MAX, SP_RD_DENSE, SP_RD_ORDINAL, _put_rank
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.testsuite_cases import require


def _rank64(arena: List[Float32], at: Int) -> Float64:
    """The float64 rank at word `at` (two words, low then high: x_prep/sc_prep.mojo `_put_rank`)."""
    var lo = UInt64(bitcast[DType.uint32](arena[at]))
    var hi = UInt64(bitcast[DType.uint32](arena[at + 1]))
    return bitcast[DType.float64]((hi << UInt64(32)) | lo)


def _ranks(x: List[Float32], rows: Int, cols: Int, by_column: Bool, method: Int, policy: Int) raises -> List[Float32]:
    """The ranks (every fixture rank is a small integer or half, exact in float32: compared as float32 here; the
    float64 word itself is test_put_rank_exact's)."""
    var owners = List[List[Float32]]()
    owners.append(x.copy())
    var prog = EncProgram(True)
    var xo = enc_input(prog, rows * cols, 0)
    var plan = rankdata_stages(prog, xo, rows, cols, by_column, method, policy, True)
    var arena = enc_host_run(prog, owners)
    var out = List[Float32]()
    for i in range(rows * cols):  # small-loop(fixture: the ranks)
        out.append(Float32(_rank64(arena, plan.out + 2 * i)))
    if plan.total >= 0:
        out.append(Float32(Int(bitcast[DType.int32](arena[plan.total]))))
    return out^


def _expect(got: List[Float32], want: List[Float32], label: String) raises:
    for i in range(len(want)):  # small-loop(fixture: the expected ranks)
        var w = want[i]
        if w != w:
            require(got[i] != got[i], label + " rank " + String(i) + " should be NaN, got " + String(got[i]))
        else:
            require(got[i] == w, label + " rank " + String(i) + " = " + String(got[i]) + ", want " + String(w))


def test_methods() raises:
    var x: List[Float32] = [0.0, 2.0, 3.0, 2.0]
    _expect(_ranks(x, 1, 4, False, SP_RD_AVERAGE, RD_PROPAGATE), [1.0, 2.5, 4.0, 2.5], "average")
    _expect(_ranks(x, 1, 4, False, SP_RD_MIN, RD_PROPAGATE), [1.0, 2.0, 4.0, 2.0], "min")
    _expect(_ranks(x, 1, 4, False, SP_RD_MAX, RD_PROPAGATE), [1.0, 3.0, 4.0, 3.0], "max")
    _expect(_ranks(x, 1, 4, False, SP_RD_DENSE, RD_PROPAGATE), [1.0, 2.0, 3.0, 2.0], "dense")
    _expect(_ranks(x, 1, 4, False, SP_RD_ORDINAL, RD_PROPAGATE), [1.0, 2.0, 4.0, 3.0], "ordinal")


def test_axes() raises:
    var x: List[Float32] = [0.0, 2.0, 2.0, 3.0, 2.0, 5.0]
    _expect(_ranks(x, 2, 3, False, SP_RD_AVERAGE, RD_PROPAGATE), [1.0, 2.5, 2.5, 2.0, 1.0, 3.0], "by row")
    _expect(_ranks(x, 2, 3, True, SP_RD_AVERAGE, RD_PROPAGATE), [1.0, 1.5, 1.0, 2.0, 1.5, 2.0], "by column")
    _expect(_ranks(x, 2, 3, True, SP_RD_DENSE, RD_PROPAGATE), [1.0, 1.0, 1.0, 2.0, 1.0, 2.0], "dense by column")


def test_nan_policies() raises:
    var nan = bitcast[DType.float32](UInt32(0x7FC00000))
    var x: List[Float32] = [0.0, 2.0, 3.0, nan, -2.0, nan]
    _expect(_ranks(x, 1, 6, False, SP_RD_AVERAGE, RD_PROPAGATE), [nan, nan, nan, nan, nan, nan], "propagate")
    _expect(_ranks(x, 1, 6, False, SP_RD_AVERAGE, RD_OMIT), [2.0, 3.0, 4.0, nan, 1.0, nan], "omit")
    _expect(_ranks(x, 1, 6, False, SP_RD_DENSE, RD_OMIT), [2.0, 3.0, 4.0, nan, 1.0, nan], "dense omit")
    var r = _ranks(x, 1, 6, False, SP_RD_MIN, RD_RAISE)
    require(r[6] == Float32(4), "raise: four ranked values, got " + String(r[6]))
    var z: List[Float32] = [-0.0, 0.0, 1.0]
    _expect(_ranks(z, 1, 3, False, SP_RD_AVERAGE, RD_PROPAGATE), [1.5, 1.5, 3.0], "-0.0 ties 0.0")


def test_ties_across_chunks() raises:
    var n = 3000
    var x = List[Float32]()
    var count = List[Int](length=7, fill=0)
    for i in range(n):  # small-loop(fixture: 3000 values in seven levels)
        x.append(Float32(i % 7))
        count[i % 7] += 1
    var dense = _ranks(x, 1, n, False, SP_RD_DENSE, RD_PROPAGATE)
    var lo = _ranks(x, 1, n, False, SP_RD_MIN, RD_PROPAGATE)
    var hi = _ranks(x, 1, n, False, SP_RD_MAX, RD_PROPAGATE)
    var ordn = _ranks(x, 1, n, False, SP_RD_ORDINAL, RD_PROPAGATE)
    var below = List[Int](length=8, fill=0)
    for v in range(7):  # small-loop(fixture: the levels' cumulative counts)
        below[v + 1] = below[v] + count[v]
    var seen = List[Int](length=7, fill=0)
    for i in range(n):  # small-loop(fixture: every value's ranks)
        var v = i % 7
        require(dense[i] == Float32(v + 1), "dense " + String(i))
        require(lo[i] == Float32(below[v] + 1), "min " + String(i))
        require(hi[i] == Float32(below[v + 1]), "max " + String(i))
        seen[v] += 1
        require(ordn[i] == Float32(below[v] + seen[v]), "ordinal " + String(i))


def test_put_rank_exact() raises:
    """lane w656: the float64 rank word (hand-worked: twice 33554433 = 2^25 + 1 is the rank 16777216.5, which float32
    rounds to 16777216; 1 -> 0.5; 3 -> 1.5; 0 -> NaN)."""
    var arena = List[Float32](length=12, fill=Float32(0))
    var f = FP(unsafe_from_address=Int(arena.unsafe_ptr()))
    _put_rank(f, 0, 33554433, 1)
    _put_rank(f, 2, 1, 1)
    _put_rank(f, 4, 3, 1)
    _put_rank(f, 6, 0, 1)
    require(_rank64(arena, 0) == 16777216.5, "2^25 + 1 halves to 16777216.5, got " + String(_rank64(arena, 0)))
    require(_rank64(arena, 2) == 0.5, "1 halves to 0.5, got " + String(_rank64(arena, 2)))
    require(_rank64(arena, 4) == 1.5, "3 halves to 1.5, got " + String(_rank64(arena, 4)))
    var nan = _rank64(arena, 6)
    require(nan != nan, "0 is the NaN rank, got " + String(nan))
    # audit w656a: the float32 word (a float32 `a`): 16777216.5 lies halfway between the float32 neighbours
    # 16777216 and 16777218, so nearest-even gives 16777216 (mantissa even); 2^25 + 3 halves to 16777217.5, nearest
    # 16777218; 3 halves to 1.5 exactly; 0 the float32 NaN word 0x7FC00000
    _put_rank(f, 8, 33554433, 0)
    _put_rank(f, 9, 33554435, 0)
    _put_rank(f, 10, 3, 0)
    _put_rank(f, 11, 0, 0)
    require(arena[8] == Float32(16777216.0), "float32: 2^25 + 1 halves to 16777216, got " + String(arena[8]))
    require(arena[9] == Float32(16777218.0), "float32: 2^25 + 3 halves to 16777218, got " + String(arena[9]))
    require(arena[10] == Float32(1.5), "float32: 3 halves to 1.5, got " + String(arena[10]))
    require(bitcast[DType.uint32](arena[11]) == UInt32(0x7FC00000), "float32: 0 is the NaN word 0x7FC00000")


def test_float32_ranks() raises:
    """audit w656a: rankdata_stages with wide False writes one float32 word a rank in the input's layout (SciPy keeps
    a float32 array's dtype): [0, 2, 3, 2] average -> [1, 2.5, 4, 2.5] (scipy's docstring); by column, [[0, 3], [2, 2]]
    -> [[1, 2], [2, 1]] (worked: column 0 (0, 2) ranks (1, 2), column 1 (3, 2) ranks (2, 1)), in the input's layout."""
    var owners = List[List[Float32]]()
    var x: List[Float32] = [0.0, 2.0, 3.0, 2.0]
    owners.append(x.copy())
    var prog = EncProgram(True)
    var xo = enc_input(prog, 4, 0)
    var plan = rankdata_stages(prog, xo, 1, 4, False, SP_RD_AVERAGE, RD_PROPAGATE, False)
    var arena = enc_host_run(prog, owners)
    var want: List[Float32] = [1.0, 2.5, 4.0, 2.5]
    for i in range(4):  # small-loop(fixture: the ranks)
        require(arena[plan.out + i] == want[i], "float32 average rank " + String(i) + ": "
                + String(arena[plan.out + i]))
    var owners2 = List[List[Float32]]()
    var y: List[Float32] = [0.0, 3.0, 2.0, 2.0]
    owners2.append(y.copy())
    var prog2 = EncProgram(True)
    var yo = enc_input(prog2, 4, 0)
    var plan2 = rankdata_stages(prog2, yo, 2, 2, True, SP_RD_AVERAGE, RD_PROPAGATE, False)
    var arena2 = enc_host_run(prog2, owners2)
    var want2: List[Float32] = [1.0, 2.0, 2.0, 1.0]
    for i in range(4):  # small-loop(fixture: the ranks)
        require(arena2[plan2.out + i] == want2[i], "float32 by-column rank " + String(i) + ": "
                + String(arena2[plan2.out + i]))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
