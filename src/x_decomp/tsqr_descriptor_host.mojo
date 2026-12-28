# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# LinearRegression's TSQR table on the host binding of the linear family (lane untangle-loads-2, 2026-12-02):
# the x_decomp kernel-call ABI (x_decomp/descriptor_schema.mojo, `XD_ABI_NAME`) restricted to what
# core/linear_ols_run.mojo and core/linear_tsqr_run.mojo call on the host: the image words and the address
# operations on HostExec (`xd_address_op[HostExec]`, the executor x_decomp/descriptor_host.mojo uses). Exported
# by bindings/_mojolearn_x_linear_host.mojo as `x_linear_tsqr_native_api_v1` and published as LINEAR_TABLE_TSQR.
# Same functions as the decomposition host table, so the same bits; see x_decomp/tsqr_descriptor_device.mojo (both moved from x_linear/ by split-stack-linalg, 2026-12-08: the linalg stack's tables)
# for why it moved.
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from x_decomp.host import HostExec
from x_decomp.descriptor_ops import xd_address_op, xd_is_address_op
from x_decomp.descriptor_schema import (
    XD_ABI_NAME, XD_MODE, XD_CAPABILITIES, XD_CAP_HOST, XD_VENDOR, XD_S_FLAGS, XD_QFIX_FLAGS, xd_validate_call,
)


def x_linear_tsqr_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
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
            answer = 0
        elif operation == XD_CAPABILITIES:
            answer = XD_CAP_HOST
        elif operation == XD_S_FLAGS or operation == XD_QFIX_FLAGS:
            # As the decomposition host table: neither route word on the host image.
            answer = 0
        elif xd_is_address_op(operation):
            answer = xd_address_op[HostExec](operation, a, p, ff)
        else:
            raise Error("x_linear TSQR native ABI: the host table serves no operation " + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct XLinearTsqrHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(XD_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(x_linear_tsqr_host_v1)


# Process-wide name with the image's numeric mode, distinct from the decomposition host table's.
comptime _X_LINEAR_TSQR_HOST_API_NAME = "MojolearnXLinearTsqrHostAPIIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXLinearTsqrHostAPIFastV1"
comptime X_LINEAR_TSQR_HOST_API = SharedSlot[XLinearTsqrHostAPI, _X_LINEAR_TSQR_HOST_API_NAME]
