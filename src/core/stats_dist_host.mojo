# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES ON THE CPU COLUMN (lane w705b, 2026-12-23): the companion entry `stats_dist_host_v1` the
route row names on a CPU library (metricsfn/dist_row.mojo), called by core/stats_dist_entry.mojo once
per answered array with the plan it made.

THE REQUEST (a `NativeDescriptorCall`, borrowed until return): operation the compute code (core/stats_dist_eval.mojo);
addresses 0 the plan (TAILS_PLAN_WORDS words), 1 .. 6 the operands' elements as lent (0: absent), 7 the result's words, 8
the elements of expect's upper bound; ints 0 the element count n, 1 and 2 as core/special_tails_host.mojo's (the result's
dtype word when it lies on the device, the lent word: 0 on this column); no floats. The result word: n.

PARALLEL. Fixed chunks of independent elements across the host's cores (`host_parallelize`), each element through
`dist_element[DIST, KIND]`, the kernel's step, so the bits never depend on the core count. A distribution's kernel family is
one instantiated body, chosen here once per call; the kind is chosen once per task, outside its element loop. A quantile and
a draw are the tail table's (core/special_tails_host.mojo `dist_method_host_v1`, through core/seam_tails.mojo). An entry holds
the laws of one range (core/law_ranges.mojo), which the function's table names, and reads them through the range's tables A and B
(core/law_table.mojo) and M (core/law_moments.mojo), which its caller names (lane w1434): this file compiles no law. No state.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_error, native_descriptor_report
from core.host_parallel import host_parallelize
from core.contin_d64 import CONT_COUNT
from core.law_moments import LawMoments
from core.law_range_tables import check_range_tables
from core.law_table import LawTable
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.seam_tails import seam_dist_method_host
from core.law_codes import ST_DIST_ROOM, ST_LAWS_LAST, ST_MORE
from core.law_kinds import dist_discrete
from core.tails_ops import ST_AFFINE, ST_RVS
from core.tails_plan import TP_N
from core.stats_dist_eval import dist_element, family_kind, kind_family, DF_COUNT, DF_EXPECT, DF_SUMMARY
from core.stats_dist_words import DK_COUNT, DK_QUANTILE, DK_RVS, DK_STRIDE
from core.tails_request import request_words

comptime STATS_DIST_RUN_ADDRESSES = 9
comptime STATS_DIST_RUN_INTS = 3
#: elements per host task: a FIXED split (the answer never depends on the core count); an expect is three hundred quantiles,
#: so a task holds a few
comptime DIST_HOST_CHUNK = 1024
comptime DIST_EXPECT_CHUNK = 4
#: the grain rule's scalar operations per element (the tails' figure: a quantile's or a tail's tens of terms)
comptime _WORK_PER_ELEMENT = 256


def _host_run[T: LawTable, M: LawMoments, DIST: Int, FAMILY: Int](aa: Int, kind: Int):
    """Kind `kind` of family FAMILY of distribution DIST over the plan's n elements, chunked across the host's cores."""
    var plan = request_words(aa, 0)
    var o0 = request_words(aa, 1)
    var o1 = request_words(aa, 2)
    var o2 = request_words(aa, 3)
    var o3 = request_words(aa, 4)
    var o4 = request_words(aa, 5)
    var o5 = request_words(aa, 6)
    var o6 = request_words(aa, 8)
    var dst = request_words(aa, 7)
    var n = Int(plan[unsafe_offset=TP_N])
    if n <= 0:
        return
    # (lane w803) a summary of a row of core/contin_laws.mojo may be three hundred quantiles too
    comptime CHUNK = (DIST_EXPECT_CHUNK if FAMILY == DF_EXPECT or (DIST >= ST_MORE + CONT_COUNT and not dist_discrete(DIST))
                      or DIST >= ST_LAWS_LAST else DIST_HOST_CHUNK)
    var chunks = (n + CHUNK - 1) // CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm o5, imm o6, imm dst, imm n, imm kind}:
        var lo = c * CHUNK
        var hi = min(lo + CHUNK, n)
        comptime for k in range(DK_COUNT):
            comptime if family_kind(DIST, FAMILY, k):
                if kind == k:
                    for i in range(lo, hi):  # one chunk's elements, each independent
                        dist_element[T, M, DIST, k](plan, i, o0, o1, o2, o3, o4, o5, o6, dst)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT * (DIST_HOST_CHUNK // CHUNK))


def dist_kind_known(dist: Int, kind: Int) -> Bool:
    """The compute code's distribution has this kind (once per call); the loops that hold the laws refuse a code in the room past the
    last one (lane w1434)."""
    if dist < 0 or dist >= ST_DIST_ROOM or kind < 0 or kind >= DK_COUNT:
        return False
    if kind == DK_QUANTILE or kind == DK_RVS:
        return not dist_discrete(dist)
    return family_kind(dist, kind_family(kind), kind)


def _host_family[T: LawTable, M: LawMoments](dist: Int, kind: Int, aa: Int) -> Bool:
    """Kind `kind` of distribution `dist`, a law of the table T (one compare a law of it, once per call); False: no such one here."""
    var family = kind_family(kind)
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            comptime for w in range(DF_COUNT):
                comptime if w != DF_EXPECT or not dist_discrete(d):
                    if family == w:
                        _host_run[T, M, d, w](aa, kind)
                        return True
    return False


def _host_dispatch[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int) raises:
    """The instantiated body of `operation` (one compare per distribution of the range and family, once per call)."""
    var dist = operation // DK_STRIDE
    var kind = operation % DK_STRIDE
    var known = dist_kind_known(dist, kind)
    if known and (kind == DK_QUANTILE or kind == DK_RVS):
        # (lane w822) the tail table's compiled loop, one call per answered array: it reads the request's first eight addresses
        var loop = seam_dist_method_host[RANGE]()
        var method = ST_RVS if kind == DK_RVS else ST_AFFINE
        if loop(TAILS_METHOD_STRIDE * dist + method, aa, STATS_DIST_RUN_ADDRESSES, 0, 0, 0, 0, 0, 0,
                native_descriptor_error) == 0:
            return
    elif known:
        check_range_tables[RANGE, A, B]()
        if _host_family[A, M](dist, kind, aa):
            return
        comptime if B.FIRST >= A.END:
            if _host_family[B, M](dist, kind, aa):
                return
    raise Error("RuntimeError: mojolearn.stats distributions (host): unknown operation " + String(operation))


def _host_summary[T: LawTable, M: LawMoments](dist: Int, kind: Int, aa: Int) -> Bool:
    """`_host_family` of a summary's kind alone."""
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            _host_run[T, M, d, DF_SUMMARY](aa, kind)
            return True
    return False


def dist_summary_host_v1[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """A summary (mean .. entropy) as a step of a distribution object runs it (core/seam_dists.mojo): operation DK_STRIDE d +
    kind, d a law of the range; addresses this table's nine; every other word is unread. 0, or 1 where the code names no law
    of the range (nothing is reported: the caller says it in its own words)."""
    check_range_tables[RANGE, A, B]()
    if _host_summary[A, M](operation // DK_STRIDE, operation % DK_STRIDE, aa):
        return 0
    comptime if B.FIRST >= A.END:
        if _host_summary[B, M](operation // DK_STRIDE, operation % DK_STRIDE, aa):
            return 0
    return 1


def stats_dist_host_v1[RANGE: Int, A: LawTable, B: LawTable, M: LawMoments](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != STATS_DIST_RUN_ADDRESSES or np != STATS_DIST_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.stats distributions (host): the request layout differs")
        _host_dispatch[RANGE, A, B, M](operation, aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[unsafe_offset=TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
