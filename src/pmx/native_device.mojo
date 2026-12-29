# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The pharmacometrics binding's typed operations table ("mojolearn.pmx.v1"), device image: the word layout of
pmx/native_words.mojo, the runs of pmx/device.mojo. The public door (bindings/linalg_ops_pmx_door.mojo) calls it
with the GIL released. Typed Mojo only, no Python import; this file reads no experiment define."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from pmx.native_words import (
    PMX_NATIVE_ABI_NAME, PMX_NATIVE_MAX_FLOATS, PMX_OP_STRATA, PMX_OP_VPC, PMX_OP_NPDE,
    PMX_OP_NUMERIC_MODE, pmx_counts, pmx_vpc_request,
)
from pmx.device import pmx_strata_device, pmx_vpc_device, pmx_npde_device


def pmx_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == PMX_OP_STRATA:
        pmx_counts("strata", a, 1, p, 1, f, 0)
        return pmx_strata_device(a[0], p[0])
    if op == PMX_OP_VPC:
        return pmx_vpc_device(pmx_vpc_request(a, p, f))
    if op == PMX_OP_NPDE:
        pmx_counts("npde", a, 9, p, 6, f, 1)
        return pmx_npde_device(a[0], a[1], a[2], p[0], p[1], p[2], Float32(f[0]), a[3], a[4], a[5], a[6], a[7], p[3], a[8],
                               p[4] != 0, p[5])
    if op == PMX_OP_NUMERIC_MODE:
        pmx_counts("numeric mode", a, 0, p, 0, f, 0)
        return GLOBAL_NUMERIC_MODE
    raise Error("pmx native ABI: unknown operation")


from core.device_work_lock import DeviceWorkHold, device_work_entry


def pmx_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (audit-device-lock, core/device_work_lock.mojo): the published GPU entry holds the
    device's lock around its body, for every adapter (0, nothing, in a host binary); the body touches no Python."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _pmx_native_v1_body(op, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _pmx_native_v1_body(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("pmx native ABI: null result")
        if nf < 0 or nf > PMX_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("pmx native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most three validated scalar words of one call)
                f.append(fp[unsafe_offset=i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = pmx_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PmxNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PMX_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(pmx_native_v1)


comptime PMX_NATIVE_TABLE = SharedSlot[PmxNativeTable, ("MojolearnPmxNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPmxNativeTableFastV1")]
