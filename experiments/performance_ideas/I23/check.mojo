# SPDX-License-Identifier: Apache-2.0
"""Actual batched ARIMA likelihood/gradient, complete LBFGS fit, batch
composition invariance, refusal handling and public forecasting oracle.
Candidate and rollback preserve model initialization/differencing. Affine
scan/filter profile revisions remain conditional; no Kalman approximation."""
# I23 experiment qualification pending: compile/fixtures do not establish
# four-column identity or NVIDIA+AMD full-operation speed. Existing promoted
# defaults stay unchanged; this campaign attributes explicit experiment arms.
from max.gpu.host import DeviceContext
from core.identity_trace import IdentityTrace
from arima.checks.fit_check import check_grad_matches_float64, check_fit_is_batch_composition_invariant, check_fit_refuses_by_name
from arima.impl.fit_words import arima_fit_params
from core.lbfgs_words import lbfgs_armijo_ok, lbfgs_gradient_small


# `check_lbfgs_rules_match_glm` (arima/checks/fit_check.mojo) compared ARIMA's copy of two L-BFGS rules with the linear
# solver's. Since lane w1029 (2026-12-28) both solvers read ONE body, core/lbfgs_words.mojo, so there are no two copies
# to compare and that check went with the copy. What this experiment's gate still needs of the rules is asserted here on
# the one body, with ARIMA's own settings: a step that lowers the objective enough is accepted, one that does not is
# refused, and a gradient below the tolerance stops the fit (audit w1029a).
def check_lbfgs_rules_one_body() raises:
    var param = arima_fit_params()
    # 1 + 1 * (-0.5) = 0.5: an objective of 0.4 is accepted, one of 1.0 is not
    if not lbfgs_armijo_ok(Float32(0.4), Float32(1.0), Float32(1.0), Float32(-0.5)):
        raise Error("I23: the Armijo test refused a step that lowers the objective enough")
    if lbfgs_armijo_ok(Float32(1.0), Float32(1.0), Float32(1.0), Float32(-0.5)):
        raise Error("I23: the Armijo test accepted a step that does not lower the objective")
    # epsilon * max(fx, epsilon) at fx = 2: a gradient norm of half of it stops, one of twice it does not
    var bound = param.epsilon * Float32(2.0)
    if not lbfgs_gradient_small(Float32(2.0), bound * Float32(0.5), param.epsilon):
        raise Error("I23: a gradient below ARIMA's tolerance did not stop the fit")
    if lbfgs_gradient_small(Float32(2.0), bound * Float32(2.0), param.epsilon):
        raise Error("I23: a gradient above ARIMA's tolerance stopped the fit")

from arima.checks.arima_check import check_grad_device_equals_oracle, check_predict_device_equals_oracle, check_kalman_launch_invariant

# NEVER RUN — PENDING MEASUREMENT
def main() raises:
    var ctx=DeviceContext()
    var trace=IdentityTrace.disabled()
    check_grad_device_equals_oracle(ctx,trace)
    check_predict_device_equals_oracle(ctx,trace)
    check_kalman_launch_invariant(ctx)
    check_grad_matches_float64(ctx)
    check_lbfgs_rules_one_body()
    check_fit_is_batch_composition_invariant(ctx)
    check_fit_refuses_by_name(ctx)
    print("I23 PASS independent_series complete_fit gradient_forecast_refusals")
