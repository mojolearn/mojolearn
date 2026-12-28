# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host column of the native weighted/one-feature Ridge fit request."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from glm.linear_fit_types import (
    RIDGE_FIT_ABI, ridge_fit_check_spans, ridge_fit_targets, ridge_fit_result_words, ridge_fit_work_words,
    ridge_fit_solver_words, ridge_fit_solver_floats,
)
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot
from x_linear.dispatch import ALGO_RIDGE
from x_linear.x_linear_host_impl import x_linear_fit_host


def ridge_fit_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        ridge_fit_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        if a[unsafe_offset=0] < 0:
            # THE FOLD X WORD (core/fold_x_device.mojo) names a device slot (lane vdf-scope-linear4).
            raise Error("RuntimeError: the host Ridge solve column reads no device fold X")
        var rows = p[unsafe_offset=0]
        var cols = p[unsafe_offset=1]
        # Lane w3f3-k: T targets (y rows x T, one Cholesky factor for every
        # target's right-hand side), the same words for T == 1.
        var targets = ridge_fit_targets(np, pp)
        var ip = ridge_fit_solver_words(np, pp)
        var fp = ridge_fit_solver_floats(nf, ff)
        var dims: List[Int] = [rows, cols, rows * cols, rows * (targets + (1 if p[unsafe_offset=3] else 0)),
            ridge_fit_result_words(targets, cols), ridge_fit_work_words(targets, cols, rows), 1, len(ip), len(fp)]
        var value = x_linear_fit_host(ALGO_RIDGE, a[unsafe_offset=0], a[unsafe_offset=1], dims, ip, fp, a[unsafe_offset=2])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = value
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct RidgeFitHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(RIDGE_FIT_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(ridge_fit_host_v1)


comptime _API_SLOT = "MojolearnRidgeFitHostIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnRidgeFitHostFastV1"
comptime RIDGE_FIT_HOST_API = SharedSlot[RidgeFitHostAPI, _API_SLOT]
