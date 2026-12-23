# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LINEAR LANE'S ONE ENTRY POINT per call kind (lane/algos-linear).

`fit_dispatch` (x_linear/dispatch_host.mojo, lane debt-host-call) runs the
fit named by `algo` on the host column; the device binding runs every fit on
its grid driver (x_linear/device.mojo `fit_device`). `decision_one` is the shared scoring of one (row, output)
pair: link(b_c + sum_j x_ij w_cj), j ascending, the intercept added last.
"""
from x_decomp.ops import FP, IP, fa, fmad, fexp, ld, st, row_dot
from checks.numerics import identical_sigmoid, ftz
from x_linear.team import Team, TEAM_ROW_BUFS
from x_linear.sgd import sgd_team_rows
from x_linear.logcv import logcv_team_rows
from std.sys.info import is_gpu

comptime ALGO_SGD = 1
comptime ALGO_GLM = 2
comptime ALGO_HUBER = 3
comptime ALGO_BAYES = 4
comptime ALGO_ARD = 5
comptime ALGO_LARS = 6
comptime ALGO_QUANTILE = 7
comptime ALGO_RIDGE = 8
comptime ALGO_ENETCV = 9
comptime ALGO_LOGCV = 10
comptime ALGO_ISOTONIC = 11
comptime ALGO_ISOTONIC_PREDICT = 12
comptime ALGO_RIDGE_KFOLD = 13
#: lane w747a: QuantileRegressor's fit by its linear program (x_linear/quantile_lp.mojo; the solver words that name
#: methods of scipy's linprog). The host binding calls `quantile_lp_fit_host` and the device binding
#: `quantile_lp_device`: nothing reaches `fit_dispatch` with it
comptime ALGO_QUANTILE_LP = 14


def isotonic_abi_check(algo: Int, n: Int, n_y: Int, n_out: Int, n_fw: Int, n_iw: Int, n_ip: Int) raises:
    """The isotonic fit's buffer contract, checked by both columns' bindings
    before a word is written: ip [increasing, has_y_min, has_y_max,
    has_weights], y n (2 n weighted), res 3 + 2 n, float work 6 n, int work
    3 n (x_linear/isotonic_host.mojo). A caller on an older ABI (non-metric
    MDS passed 3 flags and 3 n / n work words until 2026-10-03) wrote past
    both work buffers: NaN on the device columns, a segfault on the host."""
    if algo != ALGO_ISOTONIC:
        return
    if n_ip < 4 or n_fw < 6 * n or n_iw < 3 * n or n_out < 3 + 2 * n or n_y < n:
        raise Error(
            "x_linear isotonic: need ip >= 4 flags, y >= n, out >= 3 + 2n, float work >= 6n and"
            " int work >= 3n; got ip " + String(n_ip) + ", y " + String(n_y) + ", out " + String(n_out)
            + ", float work " + String(n_fw) + ", int work " + String(n_iw) + " at n = " + String(n)
        )

comptime LINK_IDENTITY = 0
comptime LINK_EXP = 1
comptime LINK_SIGMOID = 2


def team_fit(algo: Int) -> Bool:
    """The fits that run on a whole team (x_linear/team.mojo); the device
    runs every other fit on thread 0 alone."""
    return (algo == ALGO_GLM or algo == ALGO_HUBER or algo == ALGO_LOGCV
            or algo == ALGO_BAYES or algo == ALGO_ARD or algo == ALGO_RIDGE
            or algo == ALGO_ENETCV or algo == ALGO_LARS
            or algo == ALGO_SGD
            or algo == ALGO_ISOTONIC_PREDICT)


def team_rows(algo: Int, ip: IP) -> Int:
    """Row buffers of n words the fit's team scratch holds."""
    if algo == ALGO_LOGCV:
        return logcv_team_rows(ip)
    if algo == ALGO_SGD:
        return sgd_team_rows(ip)
    return TEAM_ROW_BUFS


def team_own(algo: Int, d: Int) -> Int:
    """Private float32 words per thread the fit's team scratch holds."""
    if algo == ALGO_RIDGE or algo == ALGO_SGD:
        return d
    return 0


def decision_code_row(s: FP, i: Int, k: Int, strict: Int, below: Int, above: Int) -> Int32:
    """Row i's class code of the decision block s (n x k): k == 1 `above`
    when s > 0 (`strict`) or s >= 0, else `below` (NaN: below); k > 1 the
    first largest column (a NaN never replaces). The classifiers' predict
    (lane pyglue-numeric: the host threshold / argmax of the downloaded
    scores)."""
    if k == 1:
        var v = s.unsafe_load(i)
        var up = v > Float32(0) if strict != 0 else v >= Float32(0)
        return Int32(above if up else below)
    var base = i * k
    var best = 0
    var bv = s.unsafe_load(base)
    for c in range(1, k):
        var v = s.unsafe_load(base + c)
        if v > bv:
            best = c
            bv = v
    return Int32(best)


def decision_one(x: FP, i: Int, d: Int, wb: FP, c: Int, link: Int) -> Float32:
    var woff = c * (d + 1)
    # DEVIATION 5007 (IDENTITY_PATHS row 107): the fold first, the intercept last
    var z = fa(row_dot(x, i, d, wb, woff), ld(wb, woff + d))
    if link == LINK_EXP:
        return fexp(z)
    if link == LINK_SIGMOID:
        return ftz(identical_sigmoid(z))
    return z
