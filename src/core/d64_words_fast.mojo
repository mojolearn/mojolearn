# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`fast` forms of the binary64 word operations inside NVIDIA and AMD kernels (lane fast-4-classical, 2026-12-03).

WHY. `core/d64_words.mojo` is the one software double of the survival, survx, conformal, mixed-model, causal,
bayes-diagnostic, optimize, signal and pharmacometric bodies (the small host-driven solvers of
docs/plans/FAST_PASS_CLASSICAL_2026-12-02.tsv row 33). Its kernel spellings are `identical`'s: every product pinned
(`pinned_mul_f64`, never contracted into an add), exp and log as the pinned Cephes forms (`_dev_exp64` /
`_dev_log64`), and sqrt and pow in INTEGER arithmetic (`sf64_sqrt`, `sf64_pow`: Berkeley SoftFloat's construction,
hundreds of integer instructions each) on NVIDIA and AMD as well as on Apple. Until this lane the NVIDIA and AMD
`fast` kernels ran those same spellings, while the host loop of the very same fast binary already took the vendor
forms (`ROW_CONTRACT_FREE`, `ROW_VENDOR_MATH`: `identical_mul64` / `identical_exp64` relax there).

THE FAST FORMS (what `identical` cannot use: contraction and approximate-but-faithful library math):
  d64f_mul     the plain product: the backend may fuse it into the add it feeds (one FMA instead of a pinned
               `fma.rn(a, b, -0.0)` / `v_mul_f64` plus an add)
  d64f_exp     `portable_exp64` with its products free to contract (FMA-fused Cephes polynomial)
  d64f_log     `portable_log64`, the same
  d64f_sqrt    the hardware square root (`sqrt.rn.f64` on NVIDIA, the AMDGPU f64 sqrt sequence) instead of the
               integer SoftFloat sqrt
  d64f_pow     `portable_pow64` on the double unit (exp(p log|x|) with the exact special cases) instead of
               `sf64_pow`, its statement-for-statement copy over integer operations

QUALITY. Every form stays binary64 with a few ulp of the correctly rounded result at most (contraction removes one
rounding; the Cephes forms are the same polynomials; hardware sqrt is correctly rounded or within one ulp): a relative
error near 1e-16, against solver tolerances of 1e-6 to 1e-10 (Newton steps, partial-likelihood convergence, interval
quantiles) and FP64 outputs that the reference libraries themselves compute with contracted libm. No estimator,
stopping rule or special-case value changes (NaN, infinities, signed zero and the integer-exponent rules of pow are
`portable_pow64`'s own).

GATE. `CF_D64_DEVICE_NATIVE` (core/classical_fast_nvamd.mojo) is True only on the NVIDIA and AMD columns of a fast
build and False in every identical build, on the host column and on Apple (no float64 type in an Apple kernel: it
keeps the integer spellings). `core/d64_words.mojo` and `core/d64_math.mojo` carry only one `elif` / `comptime if`
dispatch term per operation, before the identical branch, so the identical binaries compile what they did.

No module state. Nothing here allocates, launches or reads Python.
"""
from std.math import sqrt
from std.memory import bitcast
from checks.numerics import portable_exp64, portable_log64, portable_pow64

# The gate `CF_D64_DEVICE_NATIVE` is in core/classical_fast_nvamd.mojo (the table every build reads): the two shared
# files read it there and import this module's bodies only inside the branch it gates.


@always_inline
def _v(w: UInt64) -> Float64:
    return bitcast[DType.float64](w)


@always_inline
def _w(x: Float64) -> UInt64:
    return bitcast[DType.uint64](x)


@always_inline
def d64f_mul(a: UInt64, b: UInt64) -> UInt64:
    """The product, free to contract into a neighbouring add."""
    return _w(_v(a) * _v(b))


@always_inline
def d64f_exp(a: UInt64) -> UInt64:
    # `[False]`: the products free to contract (audit w96a-numerics, 2026-12-14: since lane w96-numerics pinned
    # every product of `portable_exp64` / `portable_log64` / `portable_pow64` for the identical tier, the fast forms
    # name the unpinned instance, as they computed before; fast bits are free).
    return _w(portable_exp64[False](_v(a)))


@always_inline
def d64f_log(a: UInt64) -> UInt64:
    return _w(portable_log64[False](_v(a)))


@always_inline
def d64f_sqrt(a: UInt64) -> UInt64:
    return _w(sqrt(_v(a)))


@always_inline
def d64f_pow(a: UInt64, p: UInt64) -> UInt64:
    return _w(portable_pow64[False](_v(a), _v(p)))
