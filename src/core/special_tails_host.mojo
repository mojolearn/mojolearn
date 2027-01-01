# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS ON THE CPU COLUMN (lane w530-t2, 2026-12-20): the companion entry
`special_tails_host_v1` the route row names on a CPU library (metricsfn/function_rows_special_tails.mojo), called once per
public call by core/special_tails_entry.mojo with the plan it made.

THE REQUEST (a `NativeDescriptorCall`, borrowed until return): operation the table's operation code
(core/special_tails_eval.mojo); addresses 0 the plan (TAILS_PLAN_WORDS words), 1 .. 6 the operands' elements as the
caller lent them (float64 or float32 words; 0 for an absent operand), 7 the result's words (n float64 or float32
elements); ints 0 n, 1 the dtype word of the result's memory where it is the caller's `out` or lies on the device (0: a
host field; with core/device_write.mojo DEVICE_ARRAY_BIT, address 7 is device memory: a GPU column only), 2 the lent word
(core/lent_operand.mojo: which operands lie on the device; always 0 here); no floats. The result word: n.
Operation TAILS_WHERE_OPERATION (lane w844): the landing of a finished result through a ufunc's `where`: address 0 the plan of
core/ufunc_where.mojo, 1 the result (on the device when int 2 is 1), 2 the mask, 7 where it lands.

PARALLEL. The elements are independent: fixed chunks of TAILS_HOST_CHUNK elements, one task each, across the host's
cores (`host_parallelize`), each element through the kernel's element step (`tails_element[OP]`, or
`dist_method_element[DIST, METHOD]`), so the bits never depend on the core count or the chunking. A special function, or a
distribution's method family (core/dist_method_loop.mojo), is one instantiated body, chosen here once per call; the family's
method is chosen once per task, outside its element loop. An entry holds the laws of one range (core/law_ranges.mojo), which
the function's table names; the first range's holds the special functions too. It reads them through the range's tables A and B
(core/law_table.mojo), which its caller names (metricsfn/function_rows_special_tails.mojo and its two siblings): this file
compiles no law.

No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_parallelize
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.dist_method_loop import host_dist_family, TAILS_HOST_CHUNK, TAILS_WORK_PER_ELEMENT
from core.law_ranges import law_range_begin, LAW_RANGE_FIRST
from core.law_table import LawTable
from core.special_tails_eval import tails_element
from core.tails_ops import method_family, ST_SPECIAL_COUNT, ST_DIST_BASE, TF_COUNT, tails_op_known
from core.tails_plan import TP_N
from core.tails_request import request_words, TAILS_WHERE_OPERATION
from core.ufunc_where import where_run

comptime SPECIAL_TAILS_RUN_ADDRESSES = 8
comptime SPECIAL_TAILS_RUN_INTS = 3


def _host_special[OP: Int](aa: Int):
    """The special function OP over the plan's n elements, chunked across the host's cores."""
    var plan = request_words(aa, 0)
    var o0 = request_words(aa, 1)
    var o1 = request_words(aa, 2)
    var o2 = request_words(aa, 3)
    var dst = request_words(aa, 7)
    var n = Int(plan[unsafe_offset=TP_N])
    if n <= 0:
        return
    var chunks = (n + TAILS_HOST_CHUNK - 1) // TAILS_HOST_CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm dst, imm n}:
        var lo = c * TAILS_HOST_CHUNK
        var hi = min(lo + TAILS_HOST_CHUNK, n)
        for i in range(lo, hi):  # one chunk's elements, each independent
            tails_element[OP](plan, i, o0, o1, o2, dst)

    host_parallelize(one, chunks, n * TAILS_WORK_PER_ELEMENT)


@always_inline
def check_range_tables[RANGE: Int, A: LawTable, B: LawTable]():
    """The tables A and B (core/law_table.mojo) hold the laws of a range (core/law_ranges.mojo), B after A, or are one table that
    holds them all (no code at run time)."""
    comptime assert (A.FIRST == law_range_begin(RANGE) and B.END == law_range_begin(RANGE + 1)
                     and (B.FIRST == A.END or (B.FIRST == A.FIRST and B.END == A.END))), (
        "core/special_tails_host.mojo: these tables are not the range's (core/law_ranges.mojo)")


def _host_method_of[T: LawTable](dist: Int, method: Int, aa: Int) -> Bool:
    """Method `method` of distribution `dist` (one compare per distribution of the table and family, once per call); False: no
    such one here."""
    var family = method_family(method)
    comptime for d in range(T.FIRST, T.END):
        if dist == d:
            comptime for w in range(TF_COUNT):
                if family == w:
                    host_dist_family[T, d, w](aa, method)
                    return True
    return False


def _host_method[RANGE: Int, A: LawTable, B: LawTable](dist: Int, method: Int, aa: Int) -> Bool:
    """`_host_method_of` over the range's tables: A, then B where it is another one (`check_range_tables`)."""
    check_range_tables[RANGE, A, B]()
    if _host_method_of[A](dist, method, aa):
        return True
    comptime if B.FIRST >= A.END:
        return _host_method_of[B](dist, method, aa)
    else:
        return False


def _host_dispatch[RANGE: Int, A: LawTable, B: LawTable](operation: Int, aa: Int) raises:
    """The instantiated body of `operation` (one compare per special function or family, once per call)."""
    comptime if RANGE == LAW_RANGE_FIRST:
        if operation == TAILS_WHERE_OPERATION:
            where_run[False](Int(request_words(aa, 0)), Int(request_words(aa, 1)), Int(request_words(aa, 2)),
                             Int(request_words(aa, 7)), 0, False)
            return
        comptime for k in range(ST_SPECIAL_COUNT):
            if operation == k:
                _host_special[k](aa)
                return
    if tails_op_known(operation):
        if _host_method[RANGE, A, B]((operation - ST_DIST_BASE) // 8, (operation - ST_DIST_BASE) % 8, aa):
            return
    raise Error("RuntimeError: mojolearn.special tails (host): unknown operation " + String(operation))


def dist_method_host_v1[RANGE: Int, A: LawTable, B: LawTable](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The method loops as the summaries call them for a quantile and a draw (core/seam_tails.mojo): operation
    TAILS_METHOD_STRIDE d + m, d a law of the range; addresses this table's first eight; every other word is unread. The caller
    admitted the operation and the request; 0, or 1 where the code names no method (nothing is reported: the caller says it in
    its own words)."""
    return 0 if _host_method[RANGE, A, B](operation // TAILS_METHOD_STRIDE, operation % TAILS_METHOD_STRIDE, aa) else 1


def special_tails_host_v1[RANGE: Int, A: LawTable, B: LawTable](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.special tails (host): the request layout differs")
        _host_dispatch[RANGE, A, B](operation, aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[unsafe_offset=TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
