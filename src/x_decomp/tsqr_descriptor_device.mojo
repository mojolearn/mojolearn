# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# LinearRegression's TSQR table on the GPU binding of the linear family (lane untangle-loads-2, 2026-12-02):
# the x_decomp kernel-call ABI (x_decomp/descriptor_schema.mojo, `XD_ABI_NAME`) restricted to what
# core/linear_ols_run.mojo and core/linear_tsqr_run.mojo call: the image words (XD_MODE, XD_VENDOR,
# XD_CAPABILITIES), the address operations (`xd_address_op[DevExec]`: XD_FLAGS, XD_TSQR_R, XD_OLS_TSQR_R, the
# elementwise, GEMM, sums, moves, order, SVD, rank, QR) and the resident operations (`xd_resident_op`). Exported
# by bindings/_mojolearn_x_linear.mojo as `x_linear_tsqr_native_api_v1` and published as LINEAR_TABLE_TSQR.
#
# WHY. The fit read this table from `_mojolearn_x_decomp`, so every LinearRegression process and lane loaded the
# decomposition family's binding (and recorded on every decomposition release). The operations here are the
# same functions the decomposition table calls (no copy, no numeric change: the same kernels, operands and
# order), so the bits are the decomposition table's; the owner, factor and manifold operations are not served
# (an operation outside this set is refused by `xd_resident_op` as an unknown resident operation).
from checks.vendor import COMPILED_VENDOR
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from x_decomp.device import DevExec
from x_decomp.resident import IDN_SVD_RESIDENT
from x_decomp.descriptor_ops import xd_address_op, xd_is_address_op
from x_decomp.descriptor_resident import xd_resident_op
from x_decomp.descriptor_schema import (
    XD_ABI_NAME, XD_MODE, XD_CAPABILITIES, XD_CAP_HOST, XD_CAP_RESIDENT, XD_CAP_DEV_SVD, XD_VENDOR,
    xd_vendor_code, xd_validate_call,
)


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def x_linear_tsqr_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _x_linear_tsqr_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _x_linear_tsqr_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                            ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xd_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var answer = 0
        if operation == XD_MODE:
            answer = GLOBAL_NUMERIC_MODE
        elif operation == XD_VENDOR:
            answer = xd_vendor_code(String(COMPILED_VENDOR))
        elif operation == XD_CAPABILITIES:
            # The bits of the operations served here (x_decomp/descriptor_device.mojo's, without the
            # manifold kit's, whose operations this table does not serve).
            answer = XD_CAP_HOST | XD_CAP_RESIDENT
            comptime if IDN_SVD_RESIDENT:
                answer |= XD_CAP_DEV_SVD
        elif xd_is_address_op(operation):
            answer = xd_address_op[DevExec](operation, a, p, ff)
        else:
            answer = xd_resident_op(operation, p, ff, a)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XLinearTsqrDeviceAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(XD_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(x_linear_tsqr_device_v1)


# A named global is process-wide: the name carries the image's numeric mode, and differs from the
# decomposition table's (x_decomp/descriptor_device.mojo), whose image may be loaded in the same process.
comptime _X_LINEAR_TSQR_DEVICE_API_NAME = "MojolearnXLinearTsqrDeviceAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXLinearTsqrDeviceAPIFastV1"
comptime X_LINEAR_TSQR_DEVICE_API = SharedSlot[XLinearTsqrDeviceAPI, _X_LINEAR_TSQR_DEVICE_API_NAME]
