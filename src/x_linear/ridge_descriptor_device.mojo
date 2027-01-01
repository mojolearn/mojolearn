# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The weighted/one-feature Ridge kernel exposed to native linear RUN."""
from glm.linear_fit_types import (
    ridge_fit_check_spans, ridge_fit_targets, ridge_fit_result_words, ridge_fit_work_words,
    ridge_fit_solver_words, ridge_fit_solver_floats,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from x_linear.device import fit_device
from x_linear.dispatch import ALGO_RIDGE
from x_linear.finite_device import XLIN_IDN_DEV_FINITE
from x_decomp.ops import FP
from x_linear.x_linear_input_impl import x_linear_finite_device
# lane w1431: RIDGE_FIT_MEMBERS, the fits of several members in one queue
from glm.ridge_members_types import RIDGE_FIT_MEMBERS, ridge_members_at
from x_linear.ridge_members import ridge_fit_members_device


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def ridge_fit_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _ridge_fit_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _ridge_fit_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if operation == RIDGE_FIT_MEMBERS:
            # lane w1431: several members' fits in one queue (x_linear/ridge_members.mojo). One compare a lone fit's call
            if na != 1 or np != 0 or nf != 0 or not aa or not result:
                raise Error("x_linear Ridge ABI: invalid request spans")
            var members = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[unsafe_offset=0]
            if not members:
                raise Error("x_linear: null request address")
            var served = ridge_fit_members_device(ridge_members_at(members))
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = served
            return 0
        ridge_fit_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var rows = p[unsafe_offset=0]
        var cols = p[unsafe_offset=1]
        # Lane w3f3-k: T targets (y rows x T, one Cholesky factor for every
        # target's right-hand side), the same words for T == 1.
        var targets = ridge_fit_targets(np, pp)
        var n_y = rows * (targets + (1 if p[unsafe_offset=3] else 0))
        var n_out = ridge_fit_result_words(targets, cols)
        var ip = ridge_fit_solver_words(np, pp)
        var fp = ridge_fit_solver_floats(nf, ff)
        var x = FP(unsafe_from_address=a[unsafe_offset=0])
        var y = FP(unsafe_from_address=a[unsafe_offset=1])
        comptime if not XLIN_IDN_DEV_FINITE:
            x_linear_finite_device(x, rows * cols, "X")
            x_linear_finite_device(y, n_y, "y")
        fit_device(ALGO_RIDGE, x, rows * cols, y, n_y, rows, cols,
            ip, fp, n_out, ridge_fit_work_words(targets, cols, rows), 1,
            FP(unsafe_from_address=a[unsafe_offset=2]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = n_out
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
