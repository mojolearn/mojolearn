# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Linear prediction RUN: typed Mojo values and a compiled native endpoint."""
from glm.linear_boundary_types import LinearPredictRequest, linear_predict_flags, LINEAR_PREDICT_TEST_X
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call


def linear_predict_run(entry: NativeDescriptorCall, request: LinearPredictRequest) raises -> Int:
    """The prediction entry's result word: 0, or 1 when `request.test_x`
    and X holds a NaN or an infinity (the caller refuses)."""
    return native_descriptor_call(entry, 0, [request.x, request.coef, request.dst],
        [request.rows, request.cols, linear_predict_flags(request)], [request.intercept])


def linear_predict_targets_run(entry: NativeDescriptorCall, x: Int, coef: Int, intercepts: List[Float64],
                               dst: Int, rows: Int, cols: Int, targets: Int, test_x: Bool = False) raises -> Int:
    """A multi-target Ridge's predictions (lane w3f3-k): rows x `targets`
    float32 at `dst`, row-major (scikit-learn's 2-D predict), in ONE call of
    the prediction entry with the T word: X uploaded once and every
    coefficient row (`coef` holds targets x cols float32 words) folded
    against it with the one-target body, each target's intercept after it.
    The entry's result word as `linear_predict_run`'s."""
    var flags = LINEAR_PREDICT_TEST_X if test_x else 0
    return native_descriptor_call(entry, 0, [x, coef, dst], [rows, cols, flags, targets], intercepts)
