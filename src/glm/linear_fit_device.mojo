# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Compiled linear fit primitives; the selected solver kernels are unchanged."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.vendor import COMPILED_VENDOR
from gemm.gram_multi_gpu import gram_plan_current
from core.hostptr import f32_ptr, f64_ptr
from glm.linear_fit_types import (
    LF_FLAGS, LF_MODE, LF_VENDOR, LF_GRAM, LF_RIDGE_RESIDENT, LF_PREP,
    LF_RIDGE, LF_OLS, LF_OLS_RESIDENT, LF_HAS_GRAM, LF_HAS_RIDGE_RESIDENT,
    LF_PAIRED_MEANS, LF_HAS_OLS_RESIDENT, LF_HAS_SLOT_X, LF_FACTOR, LF_STEPS, linear_factor_at, linear_fit_check_spans,
)
from glm.linear_fit_types import LF_GRAM_MEMBERS, LF_HAS_GRAM_MEMBERS  # lane w1426
from glm.linear_fit_types import LF_STEPS_MEMBERS, LF_HAS_STEPS_MEMBERS  # lane w1443
from glm.gram_members_types import gram_members_at
from glm.impl.gram_members import linear_gram_fit_members_host
from glm.impl.ridge_steps_device import ridge_steps_device, ridge_steps_members_device
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_route import descriptor_vendor_answer as linear_vendor_code
from core.neural_context import process_ctx
from core.classical_identical_controls.linear_controls import LINEAR_GRAM_SOLVE
from glm.estimator import ridge_fit_host, ridge_fit_resident_host, ols_factor_home, ols_fit_host, ols_fit_resident_host
from glm.impl.gram_solve import linear_gram_fit_host
from glm.impl.ols_prep_device import ols_prep_device
from glm.linear_route_controls import RIDGE_FAST_RESIDENT, OLS_FAST_NORMAL_EQ
from core.classical_identical_controls.fg_linear_controls import IDN_RIDGE_RESIDENT

comptime _CONTEXT = "MojolearnEstimatorsContextIdenticalV3" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnEstimatorsContextFastV3"


from core.device_work_lock import DeviceWorkHold, device_work_entry


def linear_fit_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry())
    var status = _linear_fit_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _linear_fit_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        linear_fit_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var value = 0
        if operation == LF_FLAGS:
            value = Int(LINEAR_GRAM_SOLVE) * LF_HAS_GRAM + Int(RIDGE_FAST_RESIDENT) * LF_HAS_RIDGE_RESIDENT + Int(OLS_FAST_NORMAL_EQ) * LF_HAS_OLS_RESIDENT
            # THE FOLD X WORD (lane vdf-scope-linear): LF_GRAM and this image's prediction
            # entry (glm/linear_predict_device.mojo) read a fold slot; only where LF_GRAM
            # always finishes the Ridge fit a member sends there (core/linear_fit_types.mojo).
            value += Int(LINEAR_GRAM_SOLVE and IDN_RIDGE_RESIDENT) * LF_HAS_SLOT_X
            value += Int(LINEAR_GRAM_SOLVE) * LF_HAS_GRAM_MEMBERS  # (lane w1426: LF_GRAM_MEMBERS, below; a constant)
            value += LF_HAS_STEPS_MEMBERS  # (lane w1443: LF_STEPS_MEMBERS, below; a constant)
            # TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 0e69fe9c69.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-08-base.patch; record in docs/TOMBSTONES.md.
        elif operation == LF_MODE:
            value = GLOBAL_NUMERIC_MODE
        elif operation == LF_VENDOR:
            value = linear_vendor_code(String(COMPILED_VENDOR))
        else:
            var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            var ctx = process_ctx[_CONTEXT]()
            if operation == LF_PREP:
                ols_prep_device(ctx, a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3], a[unsafe_offset=4], a[unsafe_offset=5], a[unsafe_offset=6], a[unsafe_offset=7], a[unsafe_offset=8],
                    p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0, p[unsafe_offset=3])
            elif operation == LF_RIDGE:
                ridge_fit_host(ctx, f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]), p[unsafe_offset=0], p[unsafe_offset=1], Float32(f[unsafe_offset=0]))
                ctx.synchronize()
            elif operation == LF_OLS:
                ols_fit_host(ctx, f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]), p[unsafe_offset=0], p[unsafe_offset=1],
                    linear_factor_at(a[unsafe_offset=3])[])
                ctx.synchronize()
            elif operation == LF_FACTOR:
                ols_factor_home(ctx, linear_factor_at(a[unsafe_offset=0])[])
            elif operation == LF_STEPS:
                ridge_steps_device(ctx, p[unsafe_offset=3], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                    p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=4], p[unsafe_offset=5], Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]))
            elif operation == LF_GRAM:
                comptime if LINEAR_GRAM_SOLVE:
                    if p[unsafe_offset=0] <= 0 or p[unsafe_offset=1] <= 0:
                        raise Error("linear_gram_fit: n_rows and n_features must be positive")
                    if Float32(f[unsafe_offset=0]) > Float32(0.0) and p[unsafe_offset=1] == 1:
                        value = 1
                    else:
                        var plan = gram_plan_current()
                        value = linear_gram_fit_host(plan, ctx, f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]),
                            f32_ptr(a[unsafe_offset=3]), f64_ptr(a[unsafe_offset=4]), p[unsafe_offset=0], p[unsafe_offset=1], Float32(f[unsafe_offset=0]), p[unsafe_offset=2] != 0)
                        ctx.synchronize()
                else:
                    raise Error("linear_gram_fit: this build lacks the route (FAST)")
            elif operation == LF_RIDGE_RESIDENT:
                comptime if RIDGE_FAST_RESIDENT:
                    if p[unsafe_offset=0] <= 0 or p[unsafe_offset=1] <= 0:
                        raise Error("ridge_fit_resident: n_rows and n_features must be positive")
                    ridge_fit_resident_host(ctx, f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]),
                        f32_ptr(a[unsafe_offset=3]), f64_ptr(a[unsafe_offset=4]), p[unsafe_offset=0], p[unsafe_offset=1], Float32(f[unsafe_offset=0]), p[unsafe_offset=2] != 0)
                    ctx.synchronize()
                else:
                    raise Error("ridge_fit_resident: only the FAST Apple build has this route")
            elif operation == LF_OLS_RESIDENT:
                comptime if OLS_FAST_NORMAL_EQ:
                    if p[unsafe_offset=0] <= 0 or p[unsafe_offset=1] <= 0:
                        raise Error("ols_fit_resident: n_rows and n_features must be positive")
                    ols_fit_resident_host(ctx, f32_ptr(a[unsafe_offset=0]), f32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]),
                        f32_ptr(a[unsafe_offset=3]), f64_ptr(a[unsafe_offset=4]), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2] != 0,
                        linear_factor_at(a[unsafe_offset=5])[])
                    ctx.synchronize()
                else:
                    raise Error("ols_fit_resident: only the FAST Apple build (OLS_FAST_NORMAL_EQ) has this route")
            elif operation == LF_GRAM_MEMBERS:
                # lane w1426: several Ridge members' centered-Gram fits in one queue (glm/impl/gram_members.mojo). The last
                # arms: no lone fit's operation tests them
                comptime if LINEAR_GRAM_SOLVE:
                    var members_plan = gram_plan_current()
                    value = linear_gram_fit_members_host(members_plan, ctx, gram_members_at(a[unsafe_offset=0]))
                else:
                    raise Error("linear_gram_fit_members: this build lacks the route (FAST)")
            elif operation == LF_STEPS_MEMBERS:
                ridge_steps_members_device(ctx, p[unsafe_offset=3], a[unsafe_offset=0], a[unsafe_offset=1], a[unsafe_offset=2], a[unsafe_offset=3],
                    a[unsafe_offset=4], a[unsafe_offset=5], p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=4])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
