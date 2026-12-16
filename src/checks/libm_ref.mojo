# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Reference float64 math for the checks: the C library's functions through FFI.

A check that holds a product value to a reference must not compute that reference with the product's own math
(`checks/numerics.mojo` portable or identical forms, `survival.common` `expd`, `core/tails64.mojo`): a reference
that shares an implementation with the code under test cannot catch a wrong formula. std.math's float64 exp and
tanh are not accurate to the 1e-14 relative bound several checks hold (box run cpc1-0083), so the reference is the
host C library's function, which is within one ulp of the correctly rounded value.

ONE module for both kinds of check (lane w15-audit fold, 2026-12-12): the core-compiled checks under src/checks and the
linked suites in tests/native (whose include root holds checks/, tools/ops/native_testsuite.sh `link_prepare`) take
their reference exp / log / log1p / sqrt / tanh / sin / cos / pow here, under std.math's names, so a suite only changes its import.
Was two copies: this file's libm_exp / libm_tanh and tests/native/libm_ref.mojo's six (deleted). It imports nothing of
the product; tools/identity_math_lint.py flags std.math calls only, and this module makes none (no allow line).
"""
from std.ffi import external_call


@always_inline
def exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


@always_inline
def log(x: Float64) -> Float64:
    return external_call["log", Float64](x)


@always_inline
def log1p(x: Float64) -> Float64:
    return external_call["log1p", Float64](x)


@always_inline
def sqrt(x: Float64) -> Float64:
    return external_call["sqrt", Float64](x)


@always_inline
def tanh(x: Float64) -> Float64:
    return external_call["tanh", Float64](x)


@always_inline
def sin(x: Float64) -> Float64:
    return external_call["sin", Float64](x)


@always_inline
def cos(x: Float64) -> Float64:
    return external_call["cos", Float64](x)


@always_inline
def pow(x: Float64, y: Float64) -> Float64:
    """x ** y (lane w22-core: the parity_c suites' rope frequencies 10000 ** (2 i / hd))."""
    return external_call["pow", Float64](x, y)
