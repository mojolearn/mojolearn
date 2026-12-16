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
"""
from std.memory import bitcast
from std.testing import TestSuite
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_rankdata_run import rankdata_stages, RD_PROPAGATE, RD_OMIT, RD_RAISE
from x_prep.sc_prep import SP_RD_AVERAGE, SP_RD_MIN, SP_RD_MAX, SP_RD_DENSE, SP_RD_ORDINAL
from checks.native_tests.prep_enc_host import enc_host_run
from checks.native_tests.testsuite_cases import require


def _ranks(x: List[Float32], rows: Int, cols: Int, by_column: Bool, method: Int, policy: Int) raises -> List[Float32]:
    var owners = List[List[Float32]]()
    owners.append(x.copy())
    var prog = EncProgram(True)
    var xo = enc_input(prog, rows * cols, 0)
    var plan = rankdata_stages(prog, xo, rows, cols, by_column, method, policy)
    var arena = enc_host_run(prog, owners)
    var out = List[Float32]()
    for i in range(rows * cols):  # small-loop(fixture: the ranks)
        out.append(arena[plan.out + i])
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
