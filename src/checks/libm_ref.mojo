"""Reference float64 math for the checks: the C library's functions through FFI.

A check that holds a product value to a reference must not compute that reference with the product's own math
(`checks/numerics.mojo` portable or identical forms, `survival.common` `expd`, `core/tails64.mojo`): a reference
that shares an implementation with the code under test cannot catch a wrong formula. std.math's float64 exp and
tanh are not accurate to the 1e-14 relative bound several checks hold (box run cpc1-0083), so the reference is the
host C library's function, which is within one ulp of the correctly rounded value.
"""
from std.ffi import external_call


@always_inline
def libm_exp(x: Float64) -> Float64:
    return external_call["exp", Float64](x)


@always_inline
def libm_tanh(x: Float64) -> Float64:
    return external_call["tanh", Float64](x)
