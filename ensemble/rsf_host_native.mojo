# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest binding's typed operations table ("mojolearn.survx_rsf.v1"), host image (lane nf-portfolio-rsf, 2026-12-01):
survx/rsf_native.mojo's operations, words and checks (`rsf_native_words`, shared), each run on the host column
(survx/rsf_host.mojo). HOST ONLY: no GPU import. Its slot name
differs from the device table's, so a process holding both images (device="cpu" beside a GPU set) keeps one table
per image."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from survx.rsf_words import (
    RSF_NATIVE_ABI_NAME, RSF_NATIVE_MAX_FLOATS, RSF_OP_NUMERIC_MODE, RSF_OP_GRID, RSF_OP_FIT, RSF_OP_PREDICT,
    RSF_OP_RESIDENT, RSF_OP_PREDICT_RESIDENT, GI_T, GW_N, rsf_native_words,
)
from ensemble.rsf_grid import rsf_grid
from ensemble.rsf_host import rsf_fit_host, rsf_predict_host


def rsf_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == RSF_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("survx rsf native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    rsf_native_words(op, a, p, f)
    if op == RSF_OP_GRID:
        var t = rsf_grid(a[0], a[1], p[GW_N], a[2], a[3])
        MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[4])[GI_T] = Float32(t)
    elif op == RSF_OP_FIT:
        rsf_fit_host(a, p, f)
    elif op == RSF_OP_PREDICT:
        rsf_predict_host(a, p)
    else:
        # RSF_OP_RESIDENT / RSF_OP_PREDICT_RESIDENT: the device image's store; the host predict reads the host
        # arrays in place, and this image exports no `x_survx_rsf_release`, so the door never asks for them here
        raise Error("survx rsf native ABI: operation " + String(op) + " runs on the device image only")
    return 0


def rsf_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("survx rsf native ABI: null result")
        if nf < 0 or nf > RSF_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("survx rsf native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most RSF_NATIVE_MAX_FLOATS validated scalar words of one call)
                f.append(fp[i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = rsf_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct RsfNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(RSF_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(rsf_native_v1)


comptime RSF_NATIVE_TABLE = SharedSlot[RsfNativeTable, ("MojolearnSurvxRsfHostNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnSurvxRsfHostNativeTableFastV1")]
