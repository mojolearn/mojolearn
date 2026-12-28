# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed state consumed by the linear estimator's native operations.

The boundary retains owners of exposed coefficient/mean buffers. These native
descriptors borrow their storage and never carry or inspect a Python object.
"""
from glm.linear_boundary_types import LinearPredictRequest


struct LinearModelState(Copyable, Movable, Defaultable):
    var coef: Int
    var coef_count: Int
    var features: Int
    var intercept: Float64
    var mean: Int
    var ymean: Float64
    var has_coef: Bool
    var fitted: Bool
    var fitting: Bool
    var input_copied: Bool
    # Lane w3f3-k: a Ridge fitted on a 2-D y (`targets` > 1): `coef` holds
    # targets x features words and `coef_count` their count; the public
    # predict and score read the per-target intercepts from `intercept_`.
    var targets: Int

    def __init__(out self):
        self.coef = 0
        self.coef_count = 0
        self.features = 0
        self.intercept = 0.0
        self.mean = 0
        self.ymean = 0.0
        self.has_coef = False
        self.fitted = False
        self.fitting = False
        self.input_copied = False
        self.targets = 1


def linear_state_require_coef(state: LinearModelState) raises:
    if not state.has_coef:
        # lane w3-core: Python's class is NotFittedError (a ValueError and an AttributeError; the adapters map the
        # class word), as the neighbors / xneighbors members answer it (test_not_fitted_is_a_value_error_...)
        raise Error("NotFittedError: call fit before predict")


def linear_state_check_width(state: LinearModelState, cols: Int, estimator: String) raises:
    if cols != state.features:
        raise Error("X has " + String(cols) + " features, but " + estimator + " is expecting "
            + String(state.features) + " features as input.")


def linear_state_check_coefficients(state: LinearModelState, cols: Int) raises:
    if state.coef_count != cols:
        raise Error("coef_ length differs from fitted feature count")


def linear_state_predict_request(state: LinearModelState, x: Int, dst: Int,
    rows: Int, cols: Int, estimator: String) raises -> LinearPredictRequest:
    linear_state_require_coef(state)
    linear_state_check_width(state, cols, estimator)
    linear_state_check_coefficients(state, cols)
    if rows <= 0 or cols <= 0:
        raise Error("linear prediction: rows and cols must be positive")
    return LinearPredictRequest(x, state.coef, dst, rows, cols, state.intercept)


def linear_state_is_fitted(state: LinearModelState, public_attribute_present: Bool) -> Bool:
    return state.fitted or state.fitting or public_attribute_present
