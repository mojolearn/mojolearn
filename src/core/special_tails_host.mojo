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
cores (`host_parallelize`), each element through the one element step `tails_element[OP]` (the kernel's), so the bits
never depend on the core count or the chunking. The operation is a compile-time parameter: one instantiated loop per
code, chosen here once per call (one compare per code, outside every element loop).

No state: a second binary compiling this file holds nothing.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_parallelize
from core.special_tails_eval import (
    TailsP, tails_element, dist_discrete, TP_N, ST_SPECIAL_COUNT, ST_DIST_BASE, ST_DIST_COUNT, ST_METHOD_COUNT,
    ST_ISF, ST_LOGCDF,
)

comptime SPECIAL_TAILS_RUN_ADDRESSES = 8
comptime SPECIAL_TAILS_RUN_INTS = 2
#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime TAILS_HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime _WORK_PER_ELEMENT = 256


def _host_run[OP: Int](aa: Int):
    """Operation OP over the plan's n elements, chunked across the host's cores."""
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
    var chunks = (n + TAILS_HOST_CHUNK - 1) // TAILS_HOST_CHUNK

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm o5, imm dst, imm n}:
        var lo = c * TAILS_HOST_CHUNK
        var hi = min(lo + TAILS_HOST_CHUNK, n)
        for i in range(lo, hi):  # one chunk's elements, each independent
            tails_element[OP](plan, i, o0, o1, o2, o3, o4, o5, dst)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT)


def _host_dispatch(operation: Int, aa: Int) raises:
    """The instantiated loop of `operation` (one compare per code, once per call)."""
    comptime for k in range(ST_SPECIAL_COUNT):
        if operation == k:
            _host_run[k](aa)
            return
    comptime for d in range(ST_DIST_COUNT):
        comptime for m in range(ST_METHOD_COUNT):
            # (lane w731) the discrete distributions have no isf, logcdf or logsf (special_tails_eval `disc_method`)
            comptime if not dist_discrete(d) or (m != ST_ISF and m < ST_LOGCDF):
                if operation == ST_DIST_BASE + 8 * d + m:
                    _host_run[ST_DIST_BASE + 8 * d + m](aa)
                    return
    raise Error("RuntimeError: mojolearn.special tails (host): unknown operation " + String(operation))


def special_tails_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if na != SPECIAL_TAILS_RUN_ADDRESSES or np != SPECIAL_TAILS_RUN_INTS or not aa or not result:
            raise Error("RuntimeError: mojolearn.special tails (host): the request layout differs")
        _host_dispatch(operation, aa)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = Int(TailsP(unsafe_from_address=a[0])[TP_N])
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
