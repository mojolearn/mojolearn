# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What one batch of a call may hold (core/device_room.mojo, lane w1377), and that no answer depends on it.

THE RULE, BY HAND (`room_within`), in MiB, the least batch being 64:
  512 asked, 1024 free   512 and a third of it, 682 and two thirds, fit: the whole 512
  512 asked,  600 free   they do not: half of what is free, 300
  512 asked,   80 free   half is 40, below the least: 64
   48 asked,    1 free   no more than the least: the whole 48, whatever is free
  512 asked,    0 free   the device does not say: the whole 512, as before the rule

THE ANSWERS: Moran's statistic of (0, 1, 3, 7, 2) on the path of five points with eight permutations, on the build's own
column, with room for every permutation at once and with room for none, which is one permutation a batch: every word of
the twelve columns is the same. The permutations' variance (their running mean and squares go on from batch to batch) is
above zero, so a fold that starts again at a batch is seen."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from core.device_room import room_within
from x_neighbors.graph_par import GExec
from x_neighbors.spatial_autocorr import AutocorrRequest, SA_BATCH_WORDS, sa_batch, sa_drive
from x_neighbors.spatial_stats_words import (
    SA_ALT_SQUIDPY, SA_CORR_NONE, SA_INFO_WORDS, SA_MORAN, SA_R_COLS, SA_R_VSIM,
)

comptime _MIB = 1 << 20
comptime _POINTS = 5
comptime _PERMUTATIONS = 8


def room_case(which: Int) raises:
    var asked: List[Int] = [512, 512, 512, 48, 512]
    var free: List[Int] = [1024, 600, 80, 1, 0]
    var want: List[Int] = [512, 300, 64, 48, 512]
    var got = room_within(free[which] * _MIB, asked[which] * _MIB)
    require(got == want[which] * _MIB, String(asked[which]) + " MiB asked with " + String(free[which]) + " free: "
            + String(got) + " bytes, expected " + String(want[which]) + " MiB")


def test_the_rule() raises:
    check_cases("device room", 5, room_case)


def _moran[E: GExec](mut ex: E, words: Int) raises -> List[Float32]:
    """The published columns with `words` of room for a batch of permutations."""
    var indptr: List[Int32] = [0, 1, 3, 5, 7, 8]
    var indices: List[Int32] = [1, 0, 2, 1, 3, 2, 4, 3]
    var x: List[Float32] = [0.0, 1.0, 3.0, 7.0, 2.0]
    var values = List[Float32](length=SA_R_COLS, fill=Float32(0.0))
    var order = List[Int32](length=1, fill=Int32(0))
    var info = List[Int32](length=SA_INFO_WORDS, fill=Int32(0))
    sa_drive(ex, AutocorrRequest(
        indptr=Int(indptr.unsafe_ptr()), indices=Int(indices.unsafe_ptr()), data=0, x=Int(x.unsafe_ptr()), cols=0,
        out_values=Int(values.unsafe_ptr()), out_order=Int(order.unsafe_ptr()), info=Int(info.unsafe_ptr()), n=_POINTS,
        nnz=8, mf=1, m=1, mode=SA_MORAN, transform=False, n_perms=_PERMUTATIONS, seed=11, two_tailed=False,
        alternative=SA_ALT_SQUIDPY, corr=SA_CORR_NONE, has_data=False, has_cols=False), words)
    # read or written through their addresses above
    _ = len(indptr)
    _ = len(indices)
    _ = len(x)
    _ = len(order)
    _ = len(info)
    return values^


def _same_answers[E: GExec](mut ex: E) raises:
    require(sa_batch(_POINTS, 1, _PERMUTATIONS) == _PERMUTATIONS, "every permutation in one batch")
    require(sa_batch(_POINTS, 1, _PERMUTATIONS, 0) == 1, "one permutation a batch where there is no room")
    var whole = _moran(ex, SA_BATCH_WORDS)
    var split = _moran(ex, 0)
    require(whole[SA_R_VSIM] > Float32(0.0), "the permutations' statistics vary")
    for c in range(SA_R_COLS):  # small-loop(the published columns)
        require(bitcast[DType.uint32](whole[c]) == bitcast[DType.uint32](split[c]), "column " + String(c) + ": "
                + String(whole[c]) + " in one batch, " + String(split[c]) + " in eight")


def test_answers_do_not_depend_on_it() raises:
    comptime if CPU_COLUMN_BUILD:
        from x_neighbors.spatial_host import SpatialCpu
        var ex = SpatialCpu()
        _same_answers(ex)
    else:
        from x_neighbors.spatial_dev import SpatialDev
        var ex = SpatialDev()
        _same_answers(ex)


def main() raises:
    var suite = TestSuite()
    suite.test[test_the_rule]()
    suite.test[test_answers_do_not_depend_on_it]()
    suite^.run()
