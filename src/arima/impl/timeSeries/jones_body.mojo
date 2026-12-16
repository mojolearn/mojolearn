# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Jones (1980) transform and its invertibility test, ONE body for the device kernels and the host column
(lane design-choices, decision 4; care-series design choice 2): arima/impl/timeSeries/jones_transform.mojo
`jones_transform_kernel` and arima/impl/estimate_x0.mojo `test_invparams` run these bodies on the device, and
arima/host/arima_oracle.mojo `_jones_transform` / `_test_invparams` run the same bodies per series on the host (they
restated both line by line until this lane). No GPU import: the CPU bindings import this file. The arithmetic and its
DEVIATION 675 are documented in jones_transform.mojo, where they were written; they are not changed here."""
from std.math import tanh, atanh
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_exp,
    identical_log,
    identical_mul_add,
)


comptime JONES_MAX_PARAMS = 8
comptime JONES_CLAMP = Float32(0.9999)


@always_inline
def tanh_half(x: Float32) -> Float32:
    """`raft::tanh(x * 0.5)` (DEVIATION 675)."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if x > Float32(80.0):
            return Float32(1.0)
        if x < Float32(-80.0):
            return Float32(-1.0)
        var e = ftz(identical_exp(x))
        var num = ftz(e - Float32(1.0))
        var den = ftz(e + Float32(1.0))
        return ftz(num / den)
    else:
        return tanh(x * Float32(0.5))


@always_inline
def two_atanh(v: Float32) -> Float32:
    """`2 * raft::atanh(v)` (DEVIATION 675)."""
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        var num = ftz(Float32(1.0) + v)
        var den = ftz(Float32(1.0) - v)
        return ftz(identical_log(ftz(num / den)))
    else:
        return Float32(2.0) * atanh(v)


@always_inline
def jones_clamp(v: Float32) -> Float32:
    """`max(-0.9999, min(v, 0.9999))`, value-first."""
    return max(min(v, JONES_CLAMP), -JONES_CLAMP)


@always_inline
def jones_transform_body(
    model: Int,
    new_params: MutPointer[Float32, MutAnyOrigin],
    params: MutPointer[Float32, MutAnyOrigin],
    parameter: Int,
    is_ar: Bool,
    is_inv: Bool,
    clamp: Bool,
):
    """Series `model`'s `jones_transform.cuh:105-138`: load, transform or invert, store (`parameter` <= 8)."""
    var tmp = Array[Float32, JONES_MAX_PARAMS](fill=Float32(0.0))
    var mine = Array[Float32, JONES_MAX_PARAMS](fill=Float32(0.0))
    for i in range(parameter):  # small-loop(parameter <= 8): one series' coefficients
        var v = ftz(params.unsafe_load(model * parameter + i))
        tmp[i] = v
        mine[i] = v
    if is_inv:
        # invtransform (:72-90)
        var sign = Float32(1.0) if is_ar else Float32(-1.0)
        var j = parameter - 1
        while j > 0:  # small-loop(parameter <= 8): the recursion
            var a = mine[j]
            var den = ftz(identical_mul_add(-a, a, Float32(1.0)))
            for k in range(j):  # small-loop(j < 8)
                var prod = ftz(a * mine[j - k - 1])
                var num = ftz(identical_mul_add(sign, prod, mine[k]))
                tmp[k] = ftz(num / den)
            for it in range(j):  # small-loop(j < 8)
                mine[it] = tmp[it]
            j -= 1
        for i in range(parameter):  # small-loop(parameter <= 8)
            mine[i] = two_atanh(mine[i])
    else:
        # transform (:36-60)
        for i in range(parameter):  # small-loop(parameter <= 8)
            tmp[i] = tanh_half(tmp[i])
            mine[i] = tmp[i]
        var sign = Float32(-1.0) if is_ar else Float32(1.0)
        for j in range(1, parameter):  # small-loop(parameter <= 8): the recursion
            var a = mine[j]
            for k in range(j):  # small-loop(j < 8)
                var prod = ftz(a * mine[j - k - 1])
                tmp[k] = ftz(identical_mul_add(sign, prod, tmp[k]))
            for it in range(j):  # small-loop(j < 8)
                mine[it] = tmp[it]
        if clamp:
            for i in range(parameter):  # small-loop(parameter <= 8)
                mine[i] = jones_clamp(mine[i])
    for i in range(parameter):  # small-loop(parameter <= 8)
        new_params.unsafe_store(model * parameter + i, mine[i])


@always_inline
def test_invparams(
    params: MutPointer[Float32, MutAnyOrigin], base: Int, pq: Int, is_ar: Bool
) -> Bool:
    """`test_invparams<isAr>(params, pq)` (`:634-657`): run the inverse
    recursion and STOP BEFORE the atanh step, then ask whether every value
    is strictly inside `(-1, 1)`.

    READ THE BANNER BEFORE TOUCHING THE INNER LINE. `coef * a * x` is
    `(coef*a) * x`, `coef` is an exact +-1, the surviving product feeds the
    add: ONE rounding. This is NOT `invtransform`'s `sign * (a * x)`."""
    var new_params = Array[Float32, JONES_MAX_PARAMS](fill=Float32(0.0))
    var tmp = Array[Float32, JONES_MAX_PARAMS](fill=Float32(0.0))
    for i in range(pq):  # small-loop(pq: AR or MA order, at most JONES_MAX_PARAMS = 8)
        var v = ftz(params.unsafe_load(base + i))
        tmp[i] = v
        new_params[i] = v
    var j = pq - 1
    while j > 0:  # small-loop(pq <= 8): the recursion
        var a = new_params[j]
        # `coef * a`: coef is a constexpr +-1, so this is exact and it is
        # the operand of the multiply that fuses into the add.
        var coef_a = a if is_ar else ftz(-a)
        var den = ftz(identical_mul_add(-a, a, Float32(1.0)))
        for k in range(j):  # small-loop(j: recursion step below pq <= 8)
            var num = ftz(
                identical_mul_add(coef_a, new_params[j - k - 1], new_params[k])
            )
            tmp[k] = ftz(num / den)
        for it in range(j):  # small-loop(j: recursion step below pq <= 8)
            new_params[it] = tmp[it]
        j -= 1
    var result = True
    for i in range(pq):  # small-loop(pq: AR or MA order, at most JONES_MAX_PARAMS = 8)
        var v = new_params[i]
        result = result and not (v <= Float32(-1.0) or v >= Float32(1.0))
    return result
