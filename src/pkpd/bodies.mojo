# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Pharmacometrics numerics (lane pk-ode-1, 2026-11-29): the arithmetic every body of this package shares.

ONE spelling of each operation: the device kernels (pkpd/kernels.mojo, one thread per matrix or per subject) and the
host column (pkpd/pkpd_run.mojo, one task per matrix or subject over the host cores) call the same bodies, so the CPU
and GPU columns agree bit for bit by construction. Every product, quotient and transcendental goes through the
IDENTICAL seams of checks/numerics.mojo and every word through `ftz`; every fold runs its index ascending.

Matrices are COLUMN-MAJOR (`m[i + j * n]`), the layout of `arima/impl/linalg/batched/matrix.mojo` `lu_inverse`, which
this package reuses for every small solve. Every buffer is addressed as (pointer, base offset): no pointer arithmetic,
no struct holding a pointer.
"""
# The scalar operations are core/pinned_scalar.mojo's (lane w814, 2026-12-24: moved there unchanged) and are
# re-exported here for this package's importers and the stats library's (nlme, pharmadev, optimize). A module another
# library compiles imports core/pinned_scalar.mojo itself, never this file.
from core.pinned_scalar import (
    pk_m, pk_q, pk_a, pk_s, pk_fma, pk_exp, pk_log, pk_sqrt, pk_pow, pk_inf, pk_finite, pk_abs, pk_max, pk_min, pk_cos,
)
from pkpd.scalar_steps import PK_LN2, pk_log2, pk_ceil, pk_ulp_next, pk_one_minus_exp, pk_acos

comptime FPtr = MutPointer[Float32, MutAnyOrigin]
comptime IPtr = MutPointer[Int32, MutAnyOrigin]


# ---------------------------------------------------------------- small dense column-major blocks
@always_inline
def pk_mm(a: FPtr, ab: Int, b: FPtr, bb: Int, c: FPtr, cb: Int, n: Int):
    """c = a @ b, n x n column-major; each word one fused fold over k ascending. c must not alias a or b."""
    for j in range(n):
        for i in range(n):
            var acc = Float32(0)
            for k in range(n):
                acc = pk_fma(a[unsafe_offset=ab + i + k * n], b[unsafe_offset=bb + k + j * n], acc)
            c[unsafe_offset=cb + i + j * n] = acc


@always_inline
def pk_mv(a: FPtr, ab: Int, n: Int, x: FPtr, xb: Int, y: FPtr, yb: Int):
    """y = a @ x (n x n column-major); each word one fused fold over the columns ascending. y must not alias x."""
    for i in range(n):
        var acc = Float32(0)
        for k in range(n):
            acc = pk_fma(a[ab + i + k * n], x[xb + k], acc)
        y[yb + i] = acc


@always_inline
def pk_copy(src: FPtr, sb: Int, dst: FPtr, db: Int, count: Int):
    for i in range(count):
        dst[unsafe_offset=db + i] = src[unsafe_offset=sb + i]


@always_inline
def pk_fill(dst: FPtr, db: Int, count: Int, v: Float32):
    for i in range(count):
        dst[unsafe_offset=db + i] = v


@always_inline
def pk_identity(dst: FPtr, db: Int, n: Int):
    for j in range(n):
        for i in range(n):
            dst[unsafe_offset=db + i + j * n] = Float32(1.0) if i == j else Float32(0.0)


@always_inline
def pk_onenorm(a: FPtr, ab: Int, n: Int) -> Float32:
    """max over columns of the column's absolute sum (rows ascending)."""
    var best = Float32(0)
    for j in range(n):
        var s = Float32(0)
        for i in range(n):
            s = pk_a(s, pk_abs(a[unsafe_offset=ab + i + j * n]))
        if s > best:
            best = s
    return best


@always_inline
def pk_rms(v: FPtr, vb: Int, n: Int) -> Float32:
    """sqrt(sum(v^2) / n), SciPy's `norm` (squares folded ascending)."""
    var s = Float32(0)
    for i in range(n):
        s = pk_fma(v[vb + i], v[vb + i], s)
    return pk_sqrt(pk_q(s, Float32(n)))
