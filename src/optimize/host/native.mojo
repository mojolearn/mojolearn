# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The optimize binding's typed operations table ("mojolearn.optimize.v1"), host image (lane nf-lpqp, 2026-12-01):
optimize/native.mojo's operations, words and checks (`optimize_native_words`, shared), each run on the host column
(optimize/host/host.mojo). HOST ONLY: no GPU import. Its slot name
differs from the device table's, so a process holding both images (device="cpu" beside a GPU set) keeps one table
per image."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from optimize.words import (
    OPTIMIZE_NATIVE_ABI_NAME, OPTIMIZE_NATIVE_MAX_FLOATS, OPT_OP_NUMERIC_MODE, OPT_OP_QP, OPT_OP_PDLP, OPT_OP_MINIMIZE,
    optimize_native_words,
)
from optimize.host.host import optimize_qp_host, optimize_pdlp_host, optimize_lp64_host, optimize_min_host
from optimize.host.host_methods import optimize_min_method_host  # lane w730
from optimize.words import OPT_OP_MIN_METHOD
from optimize.host.host_ivp import optimize_ivp_host  # lane w741
from optimize.words import OPT_OP_IVP


def optimize_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == OPT_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("optimize native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    optimize_native_words(op, a, p, f)
    if op == OPT_OP_QP:
        optimize_qp_host(a, p, f)
    elif op == OPT_OP_PDLP:
        optimize_pdlp_host(a, p, f)
    elif op == OPT_OP_MINIMIZE:
        optimize_min_host(a, p, f)
    elif op == OPT_OP_MIN_METHOD:
        optimize_min_method_host(a, p, f)
    elif op == OPT_OP_IVP:
        optimize_ivp_host(a, p)
    else:
        # OPT_OP_SIMPLEX, OPT_OP_DUAL_SIMPLEX, OPT_OP_IPM or OPT_OP_MILP (optimize_native_words refused every other
        # code): the float64 methods of linprog and its integer programs, each its own body (lane w747)
        optimize_lp64_host(op, a, p, f)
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


comptime OPTIMIZE_NATIVE_TABLE = SharedSlot[OptimizeNativeTable, ("MojolearnOptimizeHostNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnOptimizeHostNativeTableFastV1")]
