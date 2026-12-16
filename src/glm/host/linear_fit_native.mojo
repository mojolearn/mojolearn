# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The existing host linear fit kernels behind native primitive requests."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from glm.estimators_host_positive import _positive  # lane binding-split-2: the leaf it moved to
from glm.estimators_host_impl import ridge_fit_host_run, ols_fit_host_run
from core.hostptr import f32_ptr, f64_ptr
from glm.linear_fit_types import (
    LINEAR_FIT_ABI, LF_FLAGS, LF_MODE, LF_VENDOR, LF_GRAM, LF_RIDGE_RESIDENT, LF_PREP,
    LF_RIDGE, LF_OLS, LF_OLS_RESIDENT, LF_HAS_GRAM, LF_PAIRED_MEANS, linear_fit_check_spans,
)
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from core.classical_identical_controls.linear_controls import LINEAR_GRAM_SOLVE
from glm.host.gram_solve_host import host_linear_gram_fit
from glm.host.ols_prep_host import ols_prep_host


def linear_fit_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        linear_fit_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var value = 0
        if operation == LF_FLAGS:
            value = Int(LINEAR_GRAM_SOLVE) * LF_HAS_GRAM
            # TOMBSTONE: MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR (unmeasured opt-in arm) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 0e69fe9c69.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C02_LINEAR_PAIR.expdel2-08-base.patch; record in docs/TOMBSTONES.md.
        elif operation == LF_MODE:
            value = GLOBAL_NUMERIC_MODE
        elif operation == LF_VENDOR:
            value = 0
        else:
            var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
            var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
            var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            if Int(a[0]) < 0:
                # THE FOLD X WORD (core/fold_x_device.mojo) names a device slot; the
                # host column never advertises LF_HAS_SLOT_X (lane vdf-scope-linear4).
                raise Error("RuntimeError: the host linear fit column reads no device fold X")
            if operation == LF_PREP:
                ols_prep_host(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8],
                    p[0], p[1], p[2] != 0, p[3])
            elif operation == LF_RIDGE:
                ridge_fit_host_run(a[0], a[1], f32_ptr(a[2]), p[0], p[1], Float32(f[0]))
            elif operation == LF_OLS:
                ols_fit_host_run(a[0], a[1], f32_ptr(a[2]), p[0], p[1])
            elif operation == LF_GRAM:
                comptime if LINEAR_GRAM_SOLVE:
                    _positive(p[0], "n_rows")
                    _positive(p[1], "n_features")
                    if Float32(f[0]) > Float32(0.0) and p[1] == 1:
                        value = 1
                    else:
                        value = host_linear_gram_fit(a[0], a[1], p[0], p[1], Float32(f[0]), p[2] != 0,
                            f32_ptr(a[2]), f32_ptr(a[3]), f64_ptr(a[4]))
                else:
                    raise Error("linear_gram_fit: this build lacks the route (FAST)")
            elif operation == LF_RIDGE_RESIDENT or operation == LF_OLS_RESIDENT:
                raise Error("linear fit: the host column has no FAST resident route")
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct LinearFitHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(LINEAR_FIT_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(linear_fit_host_v1)


comptime _API_SLOT = "MojolearnLinearFitHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnLinearFitHostFastV1"
comptime LINEAR_FIT_HOST_API = SharedSlot[LinearFitHostAPI, _API_SLOT]
