# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize binding's typed operations table ("mojolearn.optimize.v1"), device image (lane nf-lpqp,
2026-12-01). The operations, their addresses, integer words and Float64 scalars are optimize/words.mojo's; the public
door (bindings/optimize_door.mojo) hands two List[Int] and one List[Float64] to the table with the GIL released (the
shared native descriptor transport, core/native_descriptor_abi.mojo). Typed Mojo only, no Python import. The host
image's table is optimize/host/native.mojo: the same operations, words and checks."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from optimize.words import (
    OPTIMIZE_NATIVE_ABI_NAME, OPTIMIZE_NATIVE_MAX_FLOATS, OPT_OP_NUMERIC_MODE, OPT_OP_QP, OPT_OP_PDLP, OPT_OP_MINIMIZE,
    optimize_native_words,
)
from optimize.device import optimize_qp_device, optimize_pdlp_device, optimize_min_device


def optimize_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == OPT_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("optimize native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    optimize_native_words(op, a, p, f)
    if op == OPT_OP_QP:
        optimize_qp_device(a, p, f)
    elif op == OPT_OP_PDLP:
        optimize_pdlp_device(a, p, f)
    elif op == OPT_OP_MINIMIZE:
        optimize_min_device(a, p, f)
    else:
        # OPT_OP_SIMPLEX: a chain of pivots, the host column's alone (the door never routes it here)
        raise Error("optimize native ABI: the simplex method runs on the CPU column only")
    return 0


def optimize_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("optimize native ABI: null result")
        if nf < 0 or nf > OPTIMIZE_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("optimize native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most OPTIMIZE_NATIVE_MAX_FLOATS validated scalar words of one call)
                f.append(fp[i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = optimize_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct OptimizeNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(OPTIMIZE_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(optimize_native_v1)


comptime OPTIMIZE_NATIVE_TABLE = SharedSlot[OptimizeNativeTable, ("MojolearnOptimizeNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnOptimizeNativeTableFastV1")]
