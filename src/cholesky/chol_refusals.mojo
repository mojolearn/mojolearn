# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cholesky's ridge check and the bits a refusal names, one body for the device route (cholesky/checks/potrf.mojo) and
the host column (cholesky/host/chol_oracle.mojo), which each held a copy (lane w1103). No arithmetic of the factorization is
here: the host factor stays an independent computation of the device's words. Imports only the standard library."""
from std.memory import bitcast


def chol_hex32_bits(v: Float32) -> String:
    """Eight lowercase hex digits of a float32's bit pattern. Every error
    message here names a float by its BITS, never by `String(Float32)`."""
    comptime DIGITS = "0123456789abcdef"
    var u = bitcast[DType.uint32](v)
    var out = String("")
    for i in range(8):
        var nib = Int((u >> UInt32(28 - 4 * i)) & UInt32(0xF))
        out += String(DIGITS[byte=nib])
    return out


def chol_validate_jitter(jitter: Float32) raises:
    """The ridge: any finite non-negative value, in both modes (NaN,
    negative and +inf are refused by name)."""
    if jitter != jitter:
        raise Error("add_jitter: jitter is NaN; refused by name")
    if jitter < Float32(0.0):
        raise Error(
            "add_jitter: jitter must be non-negative, got a negative value"
            " with bits 0x"
            + chol_hex32_bits(jitter)
            + "; a negative ridge subtracts from the diagonal and turns a"
            " positive-definite matrix indefinite"
        )
    var big = bitcast[DType.float32](UInt32(0x7F800000))
    if jitter == big:
        raise Error("add_jitter: jitter is +inf; refused by name")
    # IDENTICAL accepts any finite non-negative ridge (sk-edges, 2026-10-15;
    # was DEVIATION 1637's two-value pin). The ridge is the caller's own,
    # recorded parameter (scikit-learn's `alpha`), and adding it is one
    # flush-to-zero float32 add per diagonal entry, the same word on every
    # vendor, so any value keeps the cross-vendor identity. The pin made
    # scikit-learn's estimator checks (alpha=0.01) and every user ridge fail.
