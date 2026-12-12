# SPDX-License-Identifier: Apache-2.0
"""THE LINKED CHECKS' REFERENCE MATH (lane w11-checks-capi, 2026-12-12; helper module, no `main`): the C library's libm
through `external_call`, the one place a suite in tests/native takes exp / log / log1p / sqrt / tanh / sin for its
EXPECTED values. A linked suite imports no product code (it links the built library), so it cannot use the core's
owned host math (checks/numerics.mojo pulls the core in), and a raw std.math call is refused by
tools/identity_math_lint.py. A reference value computed here is the platform libm's (the same functions a Python
reference calls); every comparison that uses one carries its own tolerance, as before. Same names as std.math, so a
suite only changes its import. (src/checks/libm_ref.mojo is the same form for the core-compiled checks under
src/checks, which cannot import this package; it goes when its last user is linked.)

No allow line in tools/identity_math_lint_allow.txt: the lint flags std.math calls only, and this module makes none
(an allow line that matches nothing fails the lint as stale)."""
from std.ffi import external_call


def exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


def log(x: Float64) -> Float64:
    return external_call["log", Float64](x)


def log1p(x: Float64) -> Float64:
    return external_call["log1p", Float64](x)


def sqrt(x: Float64) -> Float64:
    return external_call["sqrt", Float64](x)


def tanh(x: Float64) -> Float64:
    return external_call["tanh", Float64](x)


def sin(x: Float64) -> Float64:
    return external_call["sin", Float64](x)
