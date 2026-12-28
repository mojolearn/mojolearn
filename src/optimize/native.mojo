# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize binding's typed operations table ("mojolearn.optimize.v1"), device image (lane nf-lpqp,
2026-12-01). The operations, their addresses, integer words and Float64 scalars are optimize/words.mojo's; the public
door (bindings/optimize_door.mojo) hands two List[Int] and one List[Float64] to the table with the GIL released (the
shared native descriptor transport, core/native_descriptor_abi.mojo). Typed Mojo only, no Python import. The host
image's table is optimize/host/native.mojo: the same operations, words and checks."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from optimize.words import (
    OPTIMIZE_NATIVE_ABI_NAME, OPTIMIZE_NATIVE_MAX_FLOATS, OPT_OP_NUMERIC_MODE, OPT_OP_QP, OPT_OP_PDLP, OPT_OP_SIMPLEX, OPT_OP_MINIMIZE,
    optimize_native_words,
)
from optimize.device import optimize_qp_device, optimize_min_device
from optimize.pdlp_device import optimize_pdlp_device
from optimize.lp_spread import optimize_lp64_on_device  # lane w996
from optimize.words import OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM, OPT_OP_MILP  # lane w747
from optimize.device_methods import optimize_min_method_device  # lane w730
from optimize.words import OPT_OP_MIN_METHOD
from optimize.device_ivp import optimize_ivp_device  # lane w741
from optimize.words import OPT_OP_IVP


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
    elif op == OPT_OP_SIMPLEX or op == OPT_OP_DUAL_SIMPLEX or op == OPT_OP_IPM or op == OPT_OP_MILP:
        # the float64 methods of linprog and its integer programs, each its own kernel (lane w747); a problem above
        # the cost rule on every device thread (lane w996: optimize/lp_spread.mojo)
        optimize_lp64_on_device(op, a, p, f)
    elif op == OPT_OP_MIN_METHOD:
        optimize_min_method_device(a, p, f)
    elif op == OPT_OP_IVP:
        optimize_ivp_device(a, p)
    else:
        optimize_min_device(a, p, f)  # OPT_OP_MINIMIZE (optimize_native_words refused every other code)
    return 0


def optimize_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(optimize_native_operation, "optimize", OPTIMIZE_NATIVE_MAX_FLOATS, op, aa, na, pp,
                                   np, ff, nf, result, context, sink)


struct OptimizeNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(OPTIMIZE_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(optimize_native_v1)


comptime OPTIMIZE_NATIVE_TABLE = SharedSlot[OptimizeNativeTable, ("MojolearnOptimizeNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnOptimizeNativeTableFastV1")]
