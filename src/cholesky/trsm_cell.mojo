# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRIANGULAR SOLVE'S ONE CELL MATH (lane w530-t6, 2026-12-20; AGENTS.md "One body per operation" and "What we
compute and is useful, we expose"). Every triangular substitution of the tree calls these: the public
`linalg.solve_triangular`, `linalg.cho_solve` and the `Cholesky` estimator's solve (host: cholesky/host/trsm_host.mojo;
device: the kernels of cholesky/checks/trsm.mojo), the blocked factorization's panel solve, the x_decomp QR and LU
substitutions, and the small per-problem Cholesky solves of the GP, NLME, pharmacometrics, optimize, quantile
regression, survival, AFT and GBDT code (each keeps its own loop, tiling and launch and calls these for the
arithmetic of one step).

A substitution row i is, in this order and nothing else:

    t = ftz(b_i)
    for k over the solved rows, ASCENDING:   t = trsm_term(T[i, k], x_k, t)
    x_i = trsm_pivot(t, T[i, i])              (a unit diagonal: x_i = t)

  trsm_term(l, x, t)  = ftz(fma(-ftz(l), ftz(x), t))     ONE rounding (IDENTITY_PATHS row 9's contraction pin)
  trsm_pivot(t, d)    = ftz(identical_div(t, ftz(d)))    ONE correctly rounded division, never t * (1 / d)
                                                         (DEVIATION 1643)
  (`trsm_step` / `trsm_div`: the same, for operands the caller flushed once already: a kernel that reuses one
  loaded entry across many columns pays no second flush.)

so the answer of a row is a pure function of its inputs and of this order: the same bits on the CPU column and on
every GPU vendor, whatever the launch shape, the block width or the number of right-hand sides solved beside it.

THE FLOAT64 FORM. The float64 solves (Cox and AFT Newton steps, the SAEM OMEGA update, GBDT's leaf system, host and
device) run over the core's one software double (core/d64_words.mojo: the binary64 unit on the host, NVIDIA and AMD,
correctly rounded integer arithmetic on Apple, the same word everywhere): `trsm_term_d64` = t - l * x in ONE rounding
(`dfma`, the correctly rounded step, as in float32), `trsm_pivot_d64` = t / d. `trsm_term64` / `trsm_pivot64` are the
same words on Float64 values (a bitcast each way: free). Before this lane the Cox, AFT and SAEM copies rounded the
product first and GBDT's fused it: the one form is the fused, correctly rounded one (bits change for the three).

Nothing here launches, allocates or imports Python: every caller inlines it (host loop and device kernel alike).
"""
# (identical_mul: the pinned product the fault arm cholesky/sabotage/trsm_cell_step_unfused.patch puts in place of the
# fused step; the clean cell does not call it)
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_mul_add_simd
from core.host_simd_identical import ftz_v
from core.d64_words import D64, dfma, dneg, ddiv, dw, dv
from core.soft_f64 import sf64_fma, sf64_neg, sf64_div


@always_inline
def trsm_step[flush: Bool = True](l_f: Float32, x_f: Float32, t: Float32) -> Float32:
    """`trsm_term` for operands the caller has already flushed (a kernel that loads a matrix entry once and applies
    it to many columns flushes it once): the same instructions as `trsm_term` minus the repeated flushes of a
    flushed value (ftz is idempotent). `flush=False` keeps the result unflushed, ONLY where the hardware's fp32 FMA
    is measured never to return a subnormal (cholesky/checks/trsm.mojo CHOL_BACK_FMA_NO_FTZ, Apple), or where the
    caller flushes the result itself in its own spelling of the same word (x_decomp/ops.mojo `fz`, branchless on a
    GPU): the same word."""
    comptime if flush:
        return ftz(identical_mul_add(-l_f, x_f, t))
    else:
        return identical_mul_add(-l_f, x_f, t)


@always_inline
def trsm_term(l: Float32, x: Float32, t: Float32) -> Float32:
    """One step of a substitution: `t - l * x` in ONE rounding, every operand and the result flushed."""
    return trsm_step(ftz(l), ftz(x), t)


@always_inline
def trsm_div[flush: Bool = True](t: Float32, d_f: Float32) -> Float32:
    """`trsm_pivot` for a diagonal the caller has already flushed (`flush=False`: the caller flushes the quotient in
    its own spelling of the same word, as `trsm_step`)."""
    comptime if flush:
        return ftz(identical_div(t, d_f))
    else:
        return identical_div(t, d_f)


@always_inline
def trsm_pivot(t: Float32, d: Float32) -> Float32:
    """A row's diagonal division: `t / d`, correctly rounded under the flush model (never a reciprocal product)."""
    return trsm_div(t, ftz(d))


@always_inline
def trsm_term_lanes[w: Int](l: Float32, x: SIMD[DType.float32, w], t: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """`trsm_term` lane by lane for `w` right-hand sides sharing the matrix entry `l` (the host solve's register
    form): each lane is one column's scalar step, statement for statement (columns never read each other)."""
    return ftz_v[w](identical_mul_add_simd[w](SIMD[DType.float32, w](-ftz(l)), ftz_v[w](x), t))


@always_inline
def trsm_pivot_lanes[w: Int](t: SIMD[DType.float32, w], d: Float32) -> SIMD[DType.float32, w]:
    """`trsm_pivot` lane by lane: `identical_div` is the flush model around one correctly rounded division
    (checks/numerics.mojo `portable_divf`), so each lane is ftz(ftz(t) / ftz(d))."""
    return ftz_v[w](ftz_v[w](t) / SIMD[DType.float32, w](ftz(d)))


@always_inline
def trsm_term_d64(l: D64, x: D64, t: D64) -> D64:
    """The float64 step over the core's double words: t - l * x in ONE rounding (`dfma`, the correctly rounded form,
    as the float32 step), the same word on every column."""
    return dfma(dneg(l), x, t)


@always_inline
def trsm_pivot_d64(t: D64, d: D64) -> D64:
    """The float64 diagonal division over the core's double words (correctly rounded)."""
    return ddiv(t, d)


@always_inline
def trsm_term_sf64(l: D64, x: D64, t: D64) -> D64:
    """`trsm_term_d64` in the integer arithmetic on EVERY column (core/soft_f64.mojo `sf64_fma`): the instructions
    GBDT's device leaf solve (gbdt/methods/leaves_estimation/device_walker.mojo) has always run on NVIDIA, AMD and
    Apple alike, beside its factor in the same arithmetic. IEEE-754 fixes the fused result, so the word equals
    `trsm_term_d64`'s; the instructions differ from the binary64 unit's, and that kernel keeps its own until a
    measurement on NVIDIA decides (AGENTS.md "A measured winner is never deleted on reasoning"; audit w530-t6a)."""
    return sf64_fma(sf64_neg(l), x, t)


@always_inline
def trsm_pivot_sf64(t: D64, d: D64) -> D64:
    """`trsm_pivot_d64` in the integer arithmetic on every column (`sf64_div`, correctly rounded: the same word)."""
    return sf64_div(t, d)


@always_inline
def trsm_term64(l: Float64, x: Float64, t: Float64) -> Float64:
    """`trsm_term_d64` on Float64 values (bitcasts: free)."""
    return dv(trsm_term_d64(dw(l), dw(x), dw(t)))


@always_inline
def trsm_pivot64(t: Float64, d: Float64) -> Float64:
    """`trsm_pivot_d64` on Float64 values (bitcasts: free)."""
    return dv(trsm_pivot_d64(dw(t), dw(d)))
