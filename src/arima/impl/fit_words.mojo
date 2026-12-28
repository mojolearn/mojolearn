# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SETTINGS OF AN ARIMA FIT, read by both columns: the finite difference's step and the L-BFGS's constants (the device
fit arima/impl/batched_fit.mojo, whose banner derives them, the order search arima/impl/fast_order_search.mojo, and the
CPU column arima/host/arima_oracle.mojo, which held a copy of each). A leaf: no device import, no state."""
from core.lbfgs_words import LBFGS_LS_BT_ARMIJO, LBFGSParam

#: DEVIATION 687. `2^-10`; see batched_fit.mojo's banner. Written as the exact decimal of
#: the binary value, never as `1.0 / 1024.0`, so the literal in the source
#: is the number the machine uses.
comptime ARIMA_FIT_H = Float32(0.0009765625)

#: The L-BFGS settings below as compile-time words (derived in `arima_fit_params`' note). The CPU column reads THESE, not
#: the struct's fields: its history walk and its two-loop recursion take a remainder by `past` and by `m` once a series an
#: iteration, and a remainder by a compile-time 10 is a multiply where one by a field is a division (audit w1029a).
comptime ARIMA_FIT_M = 10
comptime ARIMA_FIT_EPSILON = Float32(1.0e-3)
comptime ARIMA_FIT_PAST = 10
comptime ARIMA_FIT_DELTA = Float32(1.0e-6)
comptime ARIMA_FIT_MAX_LINESEARCH = 20
comptime ARIMA_FIT_MIN_STEP = Float32(1.0e-20)
comptime ARIMA_FIT_MAX_STEP = Float32(1.0e20)
comptime ARIMA_FIT_FTOL = Float32(1.0e-4)
comptime ARIMA_FIT_LS_DEC = Float32(0.5)


def arima_fit_params(max_iterations: Int = 1000) -> LBFGSParam:
    """The L-BFGS settings for an ARIMA fit.

    From cuML's call site (`arima.pyx:927-929`, `batched_lbfgs.py`):
    `m = 10`, `maxls = 20`, `maxiter = 1000`, no bounds. NOT from it:
    `epsilon` and `delta`, because scipy's `pgtol = 1e-5` and
    `factr * eps_mach = 2.2e-13` are both unreachable in Float32; see
    batched_fit.mojo's banner. The remaining fields are `LBFGSParam::defaults`
    (`qn_util.cuh:71-86`) unchanged, `linesearch = ARMIJO` included, which
    is cuML's own shipped line search."""
    return LBFGSParam(
        ARIMA_FIT_M,  # m: their scipy `m`
        ARIMA_FIT_EPSILON,  # epsilon: the Float32 gradient noise floor. DERIVED
        ARIMA_FIT_PAST,  # past: their `factr` test, in a form Float32 can meet
        ARIMA_FIT_DELTA,  # delta: ~16x the Float32 resolution of an O(1) f
        max_iterations,
        LBFGS_LS_BT_ARMIJO,
        ARIMA_FIT_MAX_LINESEARCH,  # max_linesearch: their `maxls`
        ARIMA_FIT_MIN_STEP,
        ARIMA_FIT_MAX_STEP,
        ARIMA_FIT_FTOL,  # ftol
        Float32(0.9),
        ARIMA_FIT_LS_DEC,
        Float32(2.1),
    )
