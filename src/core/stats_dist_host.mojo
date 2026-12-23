# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES ON THE CPU COLUMN (lane w705b, 2026-12-23): the companion entry `stats_dist_host_v1` the
route row names on a CPU library (metricsfn/function_rows_special_tails.mojo), called by core/stats_dist_entry.mojo once
per answered array with the plan it made.

THE REQUEST (a `NativeDescriptorCall`, borrowed until return): operation the compute code (core/stats_dist_eval.mojo);
addresses 0 the plan (DIST_PLAN_WORDS words), 1 .. 6 the operands' elements as lent (0: absent), 7 the result's words;
ints 0 the element count n; no floats. The result word: n.

PARALLEL. Fixed chunks of DIST_HOST_CHUNK independent elements across the host's cores (`host_parallelize`), each
element through `dist_element[OP]`, the kernel's step, so the bits never depend on the core count. The code is a
compile-time parameter, chosen here once per call, outside every element loop. No state.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_parallelize
from core.special_tails_eval import TailsP, TP_N, ST_DIST_COUNT, ST_CONTINUOUS
from core.stats_dist_eval import dist_element, DK_STRIDE, DK_COUNT, DK_KURT

comptime STATS_DIST_RUN_ADDRESSES = 8
comptime STATS_DIST_RUN_INTS = 1
#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime DIST_HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (the tails' figure: a quantile's or a tail's tens of terms)
comptime _WORK_PER_ELEMENT = 256


def _host_run[OP: Int](aa: Int):
    """Code OP over the plan's n elements, chunked across the host's cores."""
    var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
    var plan = TailsP(unsafe_from_address=a[0])
    var o0 = TailsP(unsafe_from_address=a[1])
    var o1 = TailsP(unsafe_from_address=a[2])
    var o2 = TailsP(unsafe_from_address=a[3])
    var o3 = TailsP(unsafe_from_address=a[4])
    var o4 = TailsP(unsafe_from_address=a[5])
    var o5 = TailsP(unsafe_from_address=a[6])
    var dst = TailsP(unsafe_from_address=a[7])
    var n = Int(plan[TP_N])
    if n <= 0:
        return
    var chunks = (n + DIST_HOST_CHUNK - 1) // DIST_HOST_CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm o5, imm dst, imm n}:
        var lo = c * DIST_HOST_CHUNK
        var hi = min(lo + DIST_HOST_CHUNK, n)
        for i in range(lo, hi):  # one chunk's elements, each independent
            dist_element[OP](plan, i, o0, o1, o2, o3, o4, o5, dst)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT)


def _host_dispatch(operation: Int, aa: Int) raises:
    """The instantiated loop of `operation` (one compare per code, once per call)."""
    comptime for d in range(ST_DIST_COUNT):
        comptime for k in range(DK_COUNT):
            # (lane w731) a discrete distribution has the moments only (core/stats_dist_eval.mojo)
            comptime if d < ST_CONTINUOUS or k <= DK_KURT:
                if operation == DK_STRIDE * d + k:
                    _host_run[DK_STRIDE * d + k](aa)
                    return
    raise Error("RuntimeError: mojolearn.stats distributions (host): unknown operation " + String(operation))


def stats_dist_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != STATS_DIST_RUN_ADDRESSES or np != STATS_DIST_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.stats distributions (host): the request layout differs")
        _host_dispatch(operation, aa)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(TailsP(unsafe_from_address=a[0])[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
