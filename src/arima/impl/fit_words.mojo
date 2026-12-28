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
        10,  # m: their scipy `m`
        Float32(1.0e-3),  # epsilon: the Float32 gradient noise floor. DERIVED
        10,  # past: their `factr` test, in a form Float32 can meet
        Float32(1.0e-6),  # delta: ~16x the Float32 resolution of an O(1) f
        max_iterations,
        LBFGS_LS_BT_ARMIJO,
        20,  # max_linesearch: their `maxls`
        Float32(1.0e-20),
        Float32(1.0e20),
        Float32(1.0e-4),  # ftol
        Float32(0.9),
        Float32(0.5),
        Float32(2.1),
    )
