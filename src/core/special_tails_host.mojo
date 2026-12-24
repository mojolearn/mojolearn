# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PUBLIC TAIL FUNCTIONS ON THE CPU COLUMN (lane w530-t2, 2026-12-20): the companion entry
`special_tails_host_v1` the route row names on a CPU library (metricsfn/function_rows_special_tails.mojo), called once per
public call by core/special_tails_entry.mojo with the plan it made.

THE REQUEST (a `NativeDescriptorCall`, borrowed until return): operation the table's operation code
(core/special_tails_eval.mojo); addresses 0 the plan (TAILS_PLAN_WORDS words), 1 .. 6 the operands' elements as the
caller lent them (float64 or float32 words; 0 for an absent operand), 7 the result's words (n float64 or float32
elements); ints 0 n, 1 the dtype word of the caller's `out` (0: none given; with core/device_write.mojo
DEVICE_ARRAY_BIT, address 7 is device memory: a GPU column only); no floats. The result word: n.

PARALLEL. The elements are independent: fixed chunks of TAILS_HOST_CHUNK elements, one task each, across the host's
cores (`host_parallelize`), each element through the kernel's element step (`tails_element[OP]`, or
`dist_method_element[DIST, METHOD]`), so the bits never depend on the core count or the chunking. A special function, or a
distribution's method family (special_tails_eval THE METHOD FAMILIES), is one instantiated body, chosen here once per call;
the family's method is chosen once per task, outside its element loop.

No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_parallelize
from core.seam_ids_tails import TAILS_METHOD_STRIDE
from core.special_tails_eval import (
    tails_element, dist_method_element, family_method, method_family, TP_N, ST_SPECIAL_COUNT, ST_DIST_BASE,
    ST_DIST_COUNT, ST_LAWS_LAST, TF_COUNT, TF_METHODS, tails_op_known,
)
from core.tails_request import request_words

comptime SPECIAL_TAILS_RUN_ADDRESSES = 8
comptime SPECIAL_TAILS_RUN_INTS = 2
#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime TAILS_HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime _WORK_PER_ELEMENT = 256


def _host_special[OP: Int](aa: Int):
    """The special function OP over the plan's n elements, chunked across the host's cores."""
    var plan = request_words(aa, 0)
    var o0 = request_words(aa, 1)
    var o1 = request_words(aa, 2)
    var o2 = request_words(aa, 3)
    var dst = request_words(aa, 7)
    var n = Int(plan[TP_N])
    if n <= 0:
        return
    var chunks = (n + TAILS_HOST_CHUNK - 1) // TAILS_HOST_CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm dst, imm n}:
        var lo = c * TAILS_HOST_CHUNK
        var hi = min(lo + TAILS_HOST_CHUNK, n)
        for i in range(lo, hi):  # one chunk's elements, each independent
            tails_element[OP](plan, i, o0, o1, o2, dst)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT)


def host_dist_family[DIST: Int, FAMILY: Int](aa: Int, method: Int):
    """Method `method` of family FAMILY of distribution DIST over the plan's n elements, chunked across the host's cores (the
    summaries' quantiles and draws and the distribution objects' steps come here too, through `dist_method_host_v1`)."""
    var plan = request_words(aa, 0)
    var o0 = request_words(aa, 1)
    var o1 = request_words(aa, 2)
    var o2 = request_words(aa, 3)
    var o3 = request_words(aa, 4)
    var o4 = request_words(aa, 5)
    var o5 = request_words(aa, 6)
    var dst = request_words(aa, 7)
    var n = Int(plan[TP_N])
    if n <= 0:
        return
    # (lane w808) an element of a law whose tail is an integral is hundreds to thousands of the others' terms
    comptime CHUNK = 4 if DIST >= ST_LAWS_LAST else TAILS_HOST_CHUNK
    var chunks = (n + CHUNK - 1) // CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm o5, imm dst, imm n, imm method}:
        var lo = c * CHUNK
        var hi = min(lo + CHUNK, n)
        comptime for k in range(TF_METHODS):
            comptime M = family_method(DIST, FAMILY, k)
            comptime if M >= 0:
                if method == M:
                    for i in range(lo, hi):  # one chunk's elements, each independent
                        dist_method_element[DIST, M](plan, i, o0, o1, o2, o3, o4, o5, dst)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT * (TAILS_HOST_CHUNK // CHUNK))


def _host_method(dist: Int, method: Int, aa: Int) -> Bool:
    """Method `method` of distribution `dist` (one compare per distribution and family, once per call); False: no such one."""
    var family = method_family(method)
    comptime for d in range(ST_DIST_COUNT):
        if dist == d:
            comptime for w in range(TF_COUNT):
                if family == w:
                    host_dist_family[d, w](aa, method)
                    return True
    return False


def _host_dispatch(operation: Int, aa: Int) raises:
    """The instantiated body of `operation` (one compare per special function or family, once per call)."""
    comptime for k in range(ST_SPECIAL_COUNT):
        if operation == k:
            _host_special[k](aa)
            return
    if tails_op_known(operation):
        if _host_method((operation - ST_DIST_BASE) // 8, (operation - ST_DIST_BASE) % 8, aa):
            return
    raise Error("RuntimeError: mojolearn.special tails (host): unknown operation " + String(operation))


def dist_method_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The method loops as the summaries and the distribution objects call them (core/seam_tails.mojo): operation
    TAILS_METHOD_STRIDE d + m, addresses this table's first eight; every other word is unread. The caller admitted the
    operation and the request; 0, or 1 where the code names no method (nothing is reported: the caller says it in its own words)."""
    return 0 if _host_method(operation // TAILS_METHOD_STRIDE, operation % TAILS_METHOD_STRIDE, aa) else 1


def special_tails_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.special tails (host): the request layout differs")
        _host_dispatch(operation, aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(request_words(aa, 0)[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
