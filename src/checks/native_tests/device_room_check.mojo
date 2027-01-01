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
above zero, so a fold that starts again at a batch is seen.
  The neighbourhood z-scores of the labels 0, 0, 1, 1, 1 on that path with sixteen permutations, whose running mean and
squares go on too; the four z-scores are numbers, so the shuffled counts vary.
  Ripley's K of four points with three simulations of eight points at three radii: a simulation is drawn by its own number,
so the three differ, and one that is drawn by its place in the batch is seen. Every simulated value is the same.
(The other operations that ask for their room have their case in checks/native_tests/device_room_batches_suite.mojo.)

THE SORT'S SECOND SLOTS, BY HAND (x_neighbors/spatial_psort.mojo `ps_replicates_across`; 4096 replicates fill the device):
  8 in one batch of 8                 all 8 are sorted across the threads
  4099, 4096 at a time                the last 3 are
  8192, 4096 at a time                none
  5000 in one batch                   none
  10000, 4500 at a time               the last 1000

A BUILDER THAT HOLDS NO CONTEXT (core/session_room.mojo), BY HAND. Its program runs on the session's device or on the
thread's own, so its room is the lesser of the two devices' free bytes (`lesser_free`), a device that does not say left
out: (session 100, own 40) 40; (40, 100) 40; (0, 70) 70; (70, 0) 70. `session_room` under a check's bound of 40 bytes: 25
items of 4 bytes are 100 and 10 of them fit; 10 items are the 40 and all fit, so only the first call is cut."""
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, CPU_COLUMN_BUILD, require
from core.device_room import room_within
from core.device_room_bound import room_bound_cut, room_bound_set
from core.session_room import lesser_free, session_room
from neighbors.impl.distance.detail.distance_cells import PD_EUCLIDEAN
from x_neighbors.graph_par import GExec
from x_neighbors.spatial_autocorr import AutocorrRequest, SA_BATCH_WORDS, sa_batch, sa_drive
from x_neighbors.spatial_nhood import NH_BATCH_WORDS, NhoodRequest, nh_batch, nh_drive
from x_neighbors.spatial_psort import ps_replicates_across
from x_neighbors.spatial_ripley import RP_BATCH_WORDS, RipleyRequest, rp_batch, rp_drive
from x_neighbors.spatial_stats_words import (
    M_WORDS, NH_INFO_WORDS, RP_CORR_NONE, RP_INFO_WORDS, RP_MODE_K, RP_WINDOW_GIVEN, SA_ALT_SQUIDPY, SA_CORR_NONE,
    SA_INFO_WORDS, SA_MORAN, SA_R_COLS, SA_R_VSIM,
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


comptime _SHUFFLES = 16
comptime _SIMULATIONS = 3
comptime _RADII = 3


def second_slots_case(which: Int) raises:
    var batch: List[Int] = [8, 4096, 4096, 5000, 4500]
    var replicates: List[Int] = [8, 4099, 8192, 5000, 10000]
    var want: List[Int] = [8, 3, 0, 0, 1000]
    var got = ps_replicates_across(batch[which], replicates[which])
    require(got == want[which], String(replicates[which]) + " replicates, " + String(batch[which]) + " at a time: "
            + String(got) + " of a batch are sorted across the threads, expected " + String(want[which]))


def test_the_sort_holds_its_last_batch() raises:
    check_cases("second slots", 5, second_slots_case)


def _zscores[E: GExec](mut ex: E, words: Int) raises -> List[Float32]:
    """The four z-scores with `words` of room for a batch of shuffles."""
    var indptr: List[Int32] = [0, 1, 3, 5, 7, 8]
    var indices: List[Int32] = [1, 0, 2, 1, 3, 2, 4, 3]
    var labels: List[Int32] = [0, 0, 1, 1, 1]
    var z = List[Float32](length=4, fill=Float32(0.0))
    var count = List[Int32](length=4, fill=Int32(0))
    var info = List[Int32](length=NH_INFO_WORDS, fill=Int32(0))
    nh_drive(ex, NhoodRequest(
        indptr=Int(indptr.unsafe_ptr()), indices=Int(indices.unsafe_ptr()), labels=Int(labels.unsafe_ptr()),
        libraries=Int(labels.unsafe_ptr()), out_z=Int(z.unsafe_ptr()), out_count=Int(count.unsafe_ptr()),
        info=Int(info.unsafe_ptr()), n=_POINTS, nnz=8, k=2, n_perms=_SHUFFLES, seed=11, has_libraries=False,
        conditional=False, least=0, zero_nan=False, out_ratio=0), words)
    # read or written through their addresses above
    _ = len(indptr)
    _ = len(indices)
    _ = len(labels)
    _ = len(count)
    _ = len(info)
    return z^


def _ripley_request(points: Int, codes: Int, radii: Int, obs: Int, sims: Int, pv: Int, support: Int, meta: Int,
                    info: Int) -> RipleyRequest:
    return RipleyRequest(
        coords=points, codes=codes, support_in=radii, out_obs=obs, out_sims=sims, out_pv=pv, out_support=support,
        out_meta=meta, info=info, n=4, k=1, mode=RP_MODE_K, n_neigh=1, n_sims=_SIMULATIONS, n_obs=8, steps=_RADII,
        has_support=True, seed=11, corr=RP_CORR_NONE, window=RP_WINDOW_GIVEN, metric=PD_EUCLIDEAN, max_dist=-1.0,
        area=-1.0, wx0=0.0, wx1=4.0, wy0=0.0, wy1=4.0)


def _simulated[E: GExec](mut ex: E, words: Int) raises -> List[Float32]:
    """The simulations' K, a row of radii each, then the p-values, with `words` of room for a batch of simulations."""
    var points: List[Float32] = [1.0, 1.0, 1.0, 2.0, 3.0, 1.0, 3.0, 3.0]
    var codes: List[Int32] = [0, 0, 0, 0]
    var radii: List[Float32] = [0.5, 1.5, 3.0]
    var obs = List[Float32](length=_RADII, fill=Float32(0.0))
    var sims = List[Float32](length=_SIMULATIONS * _RADII, fill=Float32(0.0))
    var pv = List[Float32](length=_RADII, fill=Float32(0.0))
    var support = List[Float32](length=_RADII, fill=Float32(0.0))
    var meta = List[Float32](length=M_WORDS, fill=Float32(0.0))
    var info = List[Int32](length=RP_INFO_WORDS, fill=Int32(0))
    var request = _ripley_request(
        Int(points.unsafe_ptr()), Int(codes.unsafe_ptr()), Int(radii.unsafe_ptr()), Int(obs.unsafe_ptr()),
        Int(sims.unsafe_ptr()), Int(pv.unsafe_ptr()), Int(support.unsafe_ptr()), Int(meta.unsafe_ptr()),
        Int(info.unsafe_ptr()))
    require(rp_batch(request, words) == (1 if words == 0 else _SIMULATIONS), "the simulations of a batch")
    rp_drive(ex, request, words)
    require(info[0] == 0, "ripley refused: " + String(info[0]))
    # read or written through their addresses above
    _ = len(points)
    _ = len(codes)
    _ = len(radii)
    _ = len(obs)
    _ = len(support)
    _ = len(meta)
    sims.extend(pv^)
    return sims^


def _same_words(whole: List[Float32], split: List[Float32], what: String) raises:
    for i in range(len(whole)):  # small-loop(a case's few values)
        require(bitcast[DType.uint32](whole[i]) == bitcast[DType.uint32](split[i]), what + ", value " + String(i) + ": "
                + String(whole[i]) + " in one batch, " + String(split[i]) + " one at a time")


def _same_neighbourhoods[E: GExec](mut ex: E) raises:
    require(nh_batch(_POINTS, 2, _SHUFFLES) == _SHUFFLES, "every shuffle in one batch")
    require(nh_batch(_POINTS, 2, _SHUFFLES, 0) == 1, "one shuffle a batch where there is no room")
    var whole = _zscores(ex, NH_BATCH_WORDS)
    for i in range(len(whole)):  # small-loop(the four pairs of clusters)
        require(whole[i] == whole[i], "the shuffled counts of pair " + String(i) + " vary")
    _same_words(whole, _zscores(ex, 0), "the neighbourhood z-scores")


def _same_simulations[E: GExec](mut ex: E) raises:
    var whole = _simulated(ex, RP_BATCH_WORDS)
    var differ = False
    for i in range(_RADII):  # small-loop(the radii)
        differ = differ or whole[i] != whole[_RADII + i] or whole[i] != whole[2 * _RADII + i]
    require(differ, "the simulations differ")
    _same_words(whole, _simulated(ex, 0), "Ripley's simulations")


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
        _same_neighbourhoods(ex)
        _same_simulations(ex)
    else:
        from x_neighbors.spatial_dev import SpatialDev
        var ex = SpatialDev()
        _same_answers(ex)
        _same_neighbourhoods(ex)
        _same_simulations(ex)


def test_a_builder_without_a_context() raises:
    """The last paragraph of the module note."""
    var session: List[Int] = [100, 40, 0, 70]
    var own: List[Int] = [40, 100, 70, 0]
    var want: List[Int] = [40, 40, 70, 70]
    for i in range(len(want)):  # small-loop(the cases by hand)
        var got = lesser_free(session[i], own[i])
        require(got == want[i], "session " + String(session[i]) + ", own " + String(own[i]) + ": " + String(got)
                + " bytes free, expected " + String(want[i]))
    room_bound_set(40)
    try:
        var some = session_room(25, 4)
        require(some == 10, "25 items of 4 bytes in the room of 40: " + String(some) + ", expected 10")
        var every = session_room(10, 4)
        require(every == 10, "10 items of 4 bytes in the room of 40: " + String(every) + ", expected 10")
        require(room_bound_cut() == 1, String(room_bound_cut()) + " calls were cut, expected 1")
    finally:
        room_bound_set(0)


def main() raises:
    var suite = TestSuite()
    suite.test[test_the_rule]()
    suite.test[test_a_builder_without_a_context]()
    suite.test[test_the_sort_holds_its_last_batch]()
    suite.test[test_answers_do_not_depend_on_it]()
    suite^.run()
