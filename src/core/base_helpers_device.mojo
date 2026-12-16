# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of the base helper table (core/base_entry_table.mojo):
the GPU base binding's (`bindings/_mojolearn.mojo`) helpers as typed runs,
its one `abi("C")` entry, and its publication (lane calltable-base-helpers,
2026-11-11).

Each run is the body the device Python export of the same name ran
(`bindings/hotpath_device.mojo`, which now unpacks its arguments and calls
the run): the device twin of `core/hotpath_device.mojo` when its switch is
on and the call is one the twin covers, otherwise the host run of
`core/base_helpers_host.mojo`, which raises its own words. Same bytes either
way. The operations the GPU binding has always served from the host helpers
(row means, fold assignment, fold hits, split roles) run the host runs.

No Python object crosses; the entry is called with the GIL released by its
caller (the Python exports release it around the same runs).
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.vendor import COMPILED_VENDOR
from core.base_entry_table import (
    BaseEntryKey, base_table_publish, base_check_spans, base_word, base_entry_vendor,
    BASE_HELPERS_ABI, BH_OP_COUNT,
    BH_CHECK_INDICES_I64, BH_BINCOUNT_I64, BH_REDUCE_STAT, BH_EQUAL_ELEMENTS, BH_GATHER_ROWS_BYTES,
    BH_ALL_FINITE_F32, BH_GATHER_I32,
)
from core.labels_native_device import LabelsDeviceKernels
from core.labels_native_api import LabelsGatherRequest
# audit fix-verify: was `from model_selection.msel_helpers_device import msel_gather_device_run`, a floor module
# importing a family module (tools/ops/layering.json rule a); unreached until glm/member_route_rows_fam2a.mojo routed
# this table (lane fix-verify ed5f9a72fc). Its kind 0 body is the core call below, statement for statement.
from core.base_helpers_host import base_helpers_host_dispatch, base_stat_store, gather_rows_bytes_check
from core.rows_bytes_device import device_gather_rows_bytes
from core.hotpath_device import (
    HPD_F32, HPD_I32, HPD_I64, HPD_MAX_N, HPD_U8,
    device_bincount_i64, device_check_indices_i64, device_equal_elements,
)
from core.hotpath_impl import check_indices_i64, equal_elements
from core.hotpath_impl_rows import bincount_i64
from core.label_device_steps import (
    LABELS_DEVICE_BASE, LABELS_DEVICE_ELEM, LABELS_DEVICE_CONTEXT, labels_device_reduce,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.shared_slot import SharedSlot
from core.device_work_lock import DeviceWorkHold, device_work_entry

#: IDN_HPDEV_FOLDS: the fold and index helpers on the device (see
#: `bindings/hotpath_device.mojo`, which imports it from here).
# TOMBSTONE: MOJOLEARN_IDN_HPDEV_FOLDS_OFF (old path: the host fold and index helpers; no A/B recorded) deleted 2026-11-15 by lane/expdel2-03-base; code recoverable at b24fd9c2c3.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_HPDEV_FOLDS_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_HPDEV_FOLDS = LABELS_DEVICE_BASE


def check_indices_i64_device_run(a: Int, count: Int, limit: Int) raises -> Int:
    """`check_indices_i64`: 0, 1 (out of range) or 2 (duplicate)."""
    comptime if IDN_HPDEV_FOLDS:
        if count >= 1 and count <= HPD_MAX_N and limit >= 0 and limit <= HPD_MAX_N and a != 0:
            var ctx = process_ctx[LABELS_DEVICE_CONTEXT]()
            return device_check_indices_i64(ctx, a, count, limit)
    return check_indices_i64(a, count, limit)


def equal_elements_device_run(a: Int, b: Int, c: Int, count: Int, d: Int) raises -> Int:
    """`equal_elements`: dst[i] = 1 where a[i] == b[i] (IEEE), one dtype."""
    comptime if LABELS_DEVICE_ELEM:
        if count >= 1 and count <= HPD_MAX_N and c >= HPD_F32 and c <= HPD_U8 and a != 0 and b != 0 and d != 0:
            var ctx = process_ctx[LABELS_DEVICE_CONTEXT]()
            device_equal_elements(ctx, a, b, c, count, d)
            return 0
    return equal_elements(a, b, c, count, d)


def bincount_i64_device_run(s: Int, c: Int, count: Int, kk: Int, ca: Int, acc: Bool) raises -> Int:
    """`bincount_i64`; a value out of range reruns the host helper, which
    raises."""
    comptime if LABELS_DEVICE_ELEM:
        if (
            count >= 1 and count <= HPD_MAX_N and kk >= 1 and kk <= HPD_MAX_N
            and (c == HPD_I32 or c == HPD_I64) and s != 0 and ca != 0
        ):
            var ctx = process_ctx[LABELS_DEVICE_CONTEXT]()
            if device_bincount_i64(ctx, s, c, count, kk, ca, acc):
                return 0
    return bincount_i64(s, c, count, kk, ca, acc)


def base_helpers_device_dispatch(op: Int, aa: Int, pp: Int) raises -> Int:
    """One base helper by its `BH_*` code over admitted spans."""
    if op == BH_CHECK_INDICES_I64:
        return check_indices_i64_device_run(base_word(aa, 0), base_word(pp, 0), base_word(pp, 1))
    if op == BH_BINCOUNT_I64:
        return bincount_i64_device_run(base_word(aa, 0), base_word(pp, 0), base_word(pp, 1), base_word(pp, 2),
                                       base_word(aa, 1), base_word(pp, 3) != 0)
    if op == BH_REDUCE_STAT:
        return base_stat_store(labels_device_reduce(base_word(aa, 0), base_word(pp, 0), base_word(pp, 1),
                                                    base_word(pp, 2)), base_word(aa, 1))
    if op == BH_EQUAL_ELEMENTS:
        return equal_elements_device_run(base_word(aa, 0), base_word(aa, 1), base_word(pp, 0), base_word(pp, 1),
                                         base_word(aa, 2))
    if op == BH_GATHER_ROWS_BYTES:
        return gather_rows_bytes_device_run(base_word(aa, 0), base_word(aa, 1), base_word(aa, 2), base_word(pp, 0),
                                            base_word(pp, 1), base_word(pp, 2))
    if op == BH_ALL_FINITE_F32:
        # `all_finite_f32` as the GPU binding's export runs it (bindings/_mojolearn.mojo
        # `all_finite_f32_binding`, unpacked; lane L10, wave 6): the device scan where it covers the call, else
        # the host pass, the same refusal (`LabelsDeviceKernels.finite`, one body).
        return LabelsDeviceKernels.finite(base_word(aa, 0), base_word(pp, 0), False)
    if op == BH_GATHER_I32:
        # `gather_i32` as the GPU binding's export runs it (bindings/hotpath_device_door.mojo `gather_i32_binding`,
        # unpacked; audit lane ATB, wave 6): the device gather (model_selection/msel_helpers_device.mojo
        # `msel_gather_device_run` kind 0's one statement, called here so the floor imports no family), its words;
        # a [table, codes, dst], p [n_table, n].
        LabelsDeviceKernels.gather(0, LabelsGatherRequest(base_word(aa, 0), base_word(aa, 1), base_word(aa, 2),
                                                          base_word(pp, 0), base_word(pp, 1)))
        return 0
    # Row means, fold assignment, fold hits and split roles: the host runs,
    # as the GPU binding's Python exports always were.
    return base_helpers_host_dispatch(op, aa, pp)


def gather_rows_bytes_device_run(src: Int, dst: Int, idx: Int, ns: Int, no: Int, width: Int) raises -> Int:
    """`gather_rows_bytes` as the GPU binding's export runs it
    (bindings/_mojolearn.mojo `gather_rows_bytes_binding`, unpacked): the
    device gather (core/rows_bytes_device.mojo; indices checked before any
    write), the same bound and words."""
    if not gather_rows_bytes_check(src, dst, idx, ns, no, width):
        return 0
    if ns > 2147483000 // width or no > 2147483000 // width:
        raise Error("gather_rows_bytes: more bytes than the device gather holds")
    var ctx = process_ctx[LABELS_DEVICE_CONTEXT]()
    if not device_gather_rows_bytes(ctx, src, dst, idx, ns, no, width):
        raise Error("gather_rows_bytes: row index out of bounds")
    return 0


def base_helpers_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The GPU base binding's base helper entry (`BASE_HELPERS_ABI`):
    addresses aa[0:na], Int words pp[0:np], no float words. Writes the run's
    answer to result; a refusal goes to sink.

    THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo; moved
    here from the Python wrappers of bindings/base_helpers_released_unpack.mojo,
    so every adapter's call holds it): the run holds the device's lock, given
    back on the raising path too (the hold's destructor). This entry touches no
    Python, so the holder never changes its GIL state. One named-slot read per
    call (no state carries the address; the TFIX4 wrappers paid the same) plus
    the take; a nested call (a search's fold check under its fit) is one more
    level."""
    try:
        base_check_spans(operation, aa, na, pp, np, nf, result)
        var hold = DeviceWorkHold(device_work_entry())
        var value = base_helpers_device_dispatch(operation, aa, pp)
        hold.give()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct BaseHelpersDeviceOwner(Defaultable, Movable):
    """The image-lifetime publisher word of the device base helper table."""

    var word: Int

    def __init__(out self):
        self.word = 1


comptime _DEVICE_OWNER_NAME = "MojolearnBaseHelpersDeviceOwnerV1"
comptime BASE_HELPERS_DEVICE_OWNER = SharedSlot[BaseHelpersDeviceOwner, _DEVICE_OWNER_NAME]


def publish_base_helpers_device() raises:
    """Publish the GPU base binding's base helper entry at module init. A
    build with no GPU vendor ("none") publishes nothing: its callers refuse
    with the table's "provider is not published"."""
    var word = base_entry_vendor(COMPILED_VENDOR)
    if word < 1:
        return
    var owner = BASE_HELPERS_DEVICE_OWNER.get_or_create_ptr()
    var key = BaseEntryKey(Int(GLOBAL_NUMERIC_MODE), word)
    base_table_publish(key, Int(owner), [String(BASE_HELPERS_ABI)], [BH_OP_COUNT], [base_helpers_device_v1])
