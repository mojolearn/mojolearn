# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# The x_decomp entry of the CPU column (x_decomp/descriptor_schema.mojo has its operations).
# The CPU has no device pool: it serves the host-address operations on
# HostExec and refuses the resident ones.
from checks.numerics import GLOBAL_NUMERIC_MODE
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from x_decomp.host import HostExec
from x_decomp.descriptor_ops import xd_address_op, xd_is_address_op
from x_decomp.descriptor_schema import (
    XD_MODE, XD_CAPABILITIES, XD_CAP_HOST, XD_VENDOR, XD_S_FLAGS, XD_QFIX_FLAGS, XD_RBM_PHASE,
    XD_WIDE, xd_validate_call,
)
from x_decomp.wide_ops import xd_wide_host_op
from x_decomp.rbm_host import rbm_phase_host
from x_decomp.descriptor_owner_ops import xd_is_owner_op
from x_decomp.descriptor_owner_host import xd_owner_host_op
from x_decomp.descriptor_factor_ops import xd_is_factor_op, xd_factor_op
from x_decomp.pca_randomized import NoRDev
from x_decomp.decomp_owner_host import HostDecomp
from x_decomp.descriptor_mani_host import xd_mani_host_op
from x_decomp.descriptor_mani_schema import xd_is_mani_op


def x_decomp_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                     ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    try:
        xd_validate_call(operation, na, np, nf, result)
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var answer = 0
        if operation >= XD_WIDE:
            answer = xd_wide_host_op(operation - XD_WIDE, a, p, ff)
        elif operation == XD_MODE:
            answer = GLOBAL_NUMERIC_MODE
        elif operation == XD_VENDOR:
            answer = 0
        elif operation == XD_CAPABILITIES:
            answer = XD_CAP_HOST
        elif operation == XD_S_FLAGS or operation == XD_QFIX_FLAGS:
            # The host binding exports neither route word; the kit read 0.
            answer = 0
        elif xd_is_address_op(operation):
            answer = xd_address_op[HostExec](operation, a, p, ff)
        elif xd_is_owner_op(operation):
            answer = xd_owner_host_op(operation, a, p, ff)
        elif xd_is_factor_op(operation):
            answer = xd_factor_op[HostExec, NoRDev, False, HostDecomp](operation, a, p, ff)
        elif xd_is_mani_op(operation):
            answer = xd_mani_host_op(operation, a, p, ff)
        elif operation == XD_RBM_PHASE:
            answer = rbm_phase_host(p, ff)
        else:
            raise Error("x_decomp native ABI: the host binding has no device-resident operation "
                        + String(operation))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[unsafe_offset=0] = answer
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
