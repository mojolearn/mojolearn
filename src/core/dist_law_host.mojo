# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTION OBJECTS' STEPS ON THE CPU COLUMN (lane w805, 2026-12-23): the companion `dist_law_host_v1` the route row
names on a CPU library (metricsfn/function_rows_dist_law.mojo), called by core/dist_law_entry.mojo with one method's list
of steps (core/dist_law_words.mojo: THE REQUEST, DLS_*).

The room is one list; each step runs over it before the next. A step's units are split in fixed chunks across the host's
cores: the cells here, the base laws' methods in core/dist_method_loop.mojo `host_dist_family` (compiled into this library:
a search repeats them) and the summaries in core/stats_dist_host.mojo (through core/seam_dists.mojo: none stands in a search),
the bodies those tables run, so the bits never depend on the core count. The cell and the law are chosen once per step. No
state."""
from core.dist_law_cells import law_cell, law_cell_known
from core.dist_law_cell_words import (
    DLC_BLOCKS, DLC_BREAKS, DLC_COUNT, DLC_FOLD, DLC_HIST_BUILD, DLC_HIST_ENTROPY, DLC_HIST_EXPECT,
    DLC_HIST_MOMENT, DLC_PEAK, DLC_POINTS_ENTROPY, DLC_POINTS_EXPECT, DLC_POINTS_MOMENT, DLC_POINTS_PLACE, DLC_POINTS_SUM,
    DLC_REDUCE,
)
from core.dist_law_words import (
    LawArgs, DLR_ADDRESSES, DLR_ANSWERS, DLR_ARRAYS, DLR_INTS, DLS_CELL, DLS_REPEAT, DLS_SUMMARY, DLS_WORDS,
)
from core.fn_entry_kit import fn_copy_words, fn_lent
from core.host_parallel import host_parallelize
from core.dist_method_loop import host_dist_family
from core.law_all import AllLaws
from core.law_codes import ST_DIST_COUNT, ST_POISSON_BINOM
from core.law_kinds import dist_discrete
from core.law_ranges import law_range_of, LAW_RANGES
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_error, native_descriptor_report
from core.seam_dists import seam_dist_summary_device, seam_dist_summary_host, OBJECT_LOOPS_DRAW
from core.stats_dist_words import DK_STRIDE
from core.tails_ops import method_family, TF_COUNT
from core.words_up import TailsP

#: units per host task: a FIXED split; a unit that sums a parameter's nodes, a table or a block of a long sum is a task of its
#: own few
comptime LAW_HOST_CHUNK = 1024
comptime LAW_HOST_LONG_CHUNK = 4
comptime _WORK_PER_UNIT = 64
comptime _WORK_PER_LONG_UNIT = 4096

comptime HostWords = MutPointer[UInt64, MutUntrackedOrigin]
comptime HostInts = MutPointer[Int, MutUntrackedOrigin]


struct SummaryLoops(Movable):
    """The summaries' entries one run has asked for, one per range of the laws (lane w828): asked at the first summary step of a
    range and kept for the run, so a mixture's components and a method's several moments look an entry up once, and a run
    without a summary never asks."""

    var loops: List[NativeDescriptorCall]
    #: a range's place in `loops`, -1 until it is asked
    var places: Array[Int, LAW_RANGES]

    def __init__(out self):
        self.loops = List[NativeDescriptorCall]()
        self.places = Array[Int, LAW_RANGES](fill=-1)

    def of[DEVICE: Bool](mut self, dist: Int) raises -> NativeDescriptorCall:
        """The summary entry of law `dist` on this column (core/seam_dists.mojo)."""
        var which = law_range_of(dist)
        if self.places[which] < 0:
            comptime if DEVICE:
                self.loops.append(seam_dist_summary_device(which))
            else:
                self.loops.append(seam_dist_summary_host(which))
            self.places[which] = len(self.loops) - 1
        return self.loops[self.places[which]]


def _long(cell: Int) -> Bool:
    """(compile time) A cell whose unit reads thousands of words."""
    return (cell == DLC_REDUCE or cell == DLC_PEAK or cell == DLC_BLOCKS or cell == DLC_BREAKS or cell == DLC_FOLD or cell == DLC_HIST_BUILD
            or cell == DLC_POINTS_PLACE or cell == DLC_POINTS_SUM or cell == DLC_HIST_MOMENT or cell == DLC_POINTS_MOMENT
            or cell == DLC_HIST_ENTROPY or cell == DLC_POINTS_ENTROPY or cell == DLC_HIST_EXPECT
            or cell == DLC_POINTS_EXPECT)


def _host_cell[CELL: Int](units: Int, a: LawArgs, w: TailsP):
    comptime CHUNK = LAW_HOST_LONG_CHUNK if _long(CELL) else LAW_HOST_CHUNK
    comptime WORK = _WORK_PER_LONG_UNIT if _long(CELL) else _WORK_PER_UNIT
    var chunks = (units + CHUNK - 1) // CHUNK

    def one(c: Int) {imm units, imm a, imm w}:
        for i in range(c * CHUNK, min((c + 1) * CHUNK, units)):  # one chunk's units, each independent
            law_cell[CELL](i, a, w)

    host_parallelize(one, chunks, units * WORK)


def _step(at: HostInts, w: TailsP, mut summaries: SummaryLoops) raises:
    """One step that is no repeat (one compare per cell or law, once per step)."""
    var kind = at[unsafe_offset=0]
    if kind == DLS_CELL:
        var a = LawArgs(at[unsafe_offset=3], at[unsafe_offset=4], at[unsafe_offset=5], at[unsafe_offset=6], at[unsafe_offset=7], at[unsafe_offset=8], at[unsafe_offset=9], at[unsafe_offset=10], at[unsafe_offset=11], at[unsafe_offset=12], at[unsafe_offset=13], at[unsafe_offset=14], at[unsafe_offset=15])
        comptime for c in range(DLC_COUNT):
            comptime if law_cell_known(c):
                if at[unsafe_offset=1] == c:
                    _host_cell[c](at[unsafe_offset=2], a, w)
                    return
    else:
        # the request of the two tables' own loops: the plan, the operands of slots 0 .. 5, the answer, slot 6
        var shapes = Int(w.unsafe_offset(at[unsafe_offset=5]))
        var parameters = 8 * at[unsafe_offset=6]
        var discrete = dist_discrete(at[unsafe_offset=1])
        var summary = kind == DLS_SUMMARY
        var third = shapes + 2 * parameters
        var request: List[Int] = [
            Int(w.unsafe_offset(at[unsafe_offset=4])), Int(w.unsafe_offset(at[unsafe_offset=7])), shapes, shapes + parameters, Int(w.unsafe_offset(at[unsafe_offset=8])) if summary else shapes,
            third if discrete else (Int(w.unsafe_offset(at[unsafe_offset=9])) if summary else shapes), third, Int(w.unsafe_offset(at[unsafe_offset=10] if summary else at[unsafe_offset=8])), 0]
        var lent = Int(request.unsafe_ptr())  # (the two tables' loops take their request by address)
        if summary:
            # (lane w822) a summary stands in no search (core/dist_law_run.mojo): the summaries' own compiled loop, by the law's
            # range
            var loop = summaries.of[False](at[unsafe_offset=1])
            var status = loop(DK_STRIDE * at[unsafe_offset=1] + at[unsafe_offset=3], lent, len(request), 0, 0, 0, 0, 0, 0, native_descriptor_error)
            _ = len(request)  # (read through its address: named again past the call)
            if status == 0:
                return
        else:
            # (lane w828) poisson_binom is no base of a law (core/dist_law_words.mojo `law_parse`): no loop of it here
            comptime for d in range(ST_DIST_COUNT):
                comptime if d != ST_POISSON_BINOM:
                    if at[unsafe_offset=1] == d:
                        comptime for f in range(TF_COUNT):
                            if method_family(at[unsafe_offset=3]) == f:
                                host_dist_family[AllLaws, d, f, OBJECT_LOOPS_DRAW](lent, at[unsafe_offset=3])
                                _ = len(request)
                                return
    raise Error("RuntimeError: mojolearn.stats distribution objects (host): unknown step " + String(at[unsafe_offset=1]))


def _steps(steps: HostInts, begin: Int, end: Int, w: TailsP, mut summaries: SummaryLoops) raises:
    """The steps from `begin` up to `end`, a repeat's own as often as it says."""
    var k = begin
    while k < end:  # driver-loop: over one method's steps
        var at = steps.unsafe_offset(k * DLS_WORDS)
        if at[unsafe_offset=0] == DLS_REPEAT:
            for _ in range(at[unsafe_offset=1]):  # driver-loop: over the rounds of a search
                _steps(steps, k + 1, k + 1 + at[unsafe_offset=2], w, summaries)
            k += at[unsafe_offset=2]
        else:
            _step(at, w, summaries)
        k += 1


def _run(a: HostInts, q: HostInts) raises:
    var room = List[UInt64](unsafe_uninit_length=q[unsafe_offset=1])
    var w = room.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()  # (the cells' one pointer; the copies go by views)
    var view = fn_lent[DType.uint64](Int(w), q[unsafe_offset=1])
    fn_copy_words(view[q[unsafe_offset=1] - q[unsafe_offset=0] : q[unsafe_offset=1]], fn_lent[DType.uint64](a[unsafe_offset=0], q[unsafe_offset=0]))
    for k in range(DLR_ARRAYS):  # driver-loop: over the caller's arrays
        var at = q[unsafe_offset=3 + 2 * k]
        if q[unsafe_offset=4 + 2 * k] > 0:
            fn_copy_words(view[at : at + q[unsafe_offset=4 + 2 * k]], fn_lent[DType.uint64](a[unsafe_offset=2 + k], q[unsafe_offset=4 + 2 * k]))
    var summaries = SummaryLoops()
    _steps(HostInts(unsafe_from_address=a[unsafe_offset=1]), 0, q[unsafe_offset=2], w, summaries)
    for k in range(DLR_ANSWERS):  # driver-loop: over the answers
        var at = 3 + 2 * (DLR_ARRAYS + k)
        if q[unsafe_offset=at + 1] > 0:
            fn_copy_words(fn_lent[DType.uint64](a[unsafe_offset=2 + DLR_ARRAYS + k], q[unsafe_offset=at + 1]), view[q[unsafe_offset=at] : q[unsafe_offset=at] + q[unsafe_offset=at + 1]])
    _ = len(room)  # (read through its address: named again past the copies)


def dist_law_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != DLR_ADDRESSES or np != DLR_INTS or not aa or not pp:
            raise Error("RuntimeError: mojolearn.stats distribution objects (host): the request layout differs")
        _run(HostInts(unsafe_from_address=aa), HostInts(unsafe_from_address=pp))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
