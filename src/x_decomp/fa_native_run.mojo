# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FactorAnalysis RUN (lane typed-core-L7, 2026-12-04; docs/plans/TYPED_CORE.md section 1): every decision the door
(bindings/fa_native_unpack.mojo `fa_fit` / `fa_query`, deleted wave 4b: the public door is now
providers/python/member_xdecomp_boundary_door.mojo `fa_public_*` over the member) and the native member (core/xdecomp_member.mojo `_fit_fa_rows`
/ `_query_fa_rows`) made in two copies, made once, on typed words. Python-free (x_decomp/).

    fa_fit_plan(d, has_count, count, max_iter)  n_components_ (the given count, or every feature) and the
                                                log-likelihood buffer's words
    fa_check_count(nc)                          a negative n_components_ refused
    fa_psi_word(v)                              a given initial noise variance's float32 (fa_psi_ones, the
                                                door's ones, went with the door, wave 4b: the member fills ones)
    fa_check_noise_init(count, d)               noise_variance_init of another length refused
    fa_fit_refuse(iterations, rotation)         a fit that produced no W refused as the Python shell's attribute read
    fa_check_width(d, n, width)                 X of another width refused (the broadcast words)
    fa_reads_x(op)                              whether the query reads X
    fa_query_plan(op, n, d, nc)                 the query's output: none (score), a matrix or a vector

The words are the old ones, character for character; the arithmetic is the old expressions (no value changes).

Every moved decision, old site -> new site:

    n_components_            door `decomp_int(req) if Bool(py=req) else d`;   fa_fit_plan (UNPACK gives the truth
                             member `Int(w) if w >= 0.5 else d`               and the count, each as before)
    log-likelihood words     door and member `max(max_iter, 1)`               fa_fit_plan.loglike
    negative count           door: NumPy's allocation of components_;         fa_check_count, at the same point of
                             member `nc < 0`                                  each (same class and words)
    ones / given psi0        door `_psi_init` loop, `Float32(decomp_float)`;   fa_psi_ones, fa_psi_word
                             member `Float32(words[6 + j])`
    noise_variance_init      door (after the values) and member (before)      fa_check_noise_init
    no fitted W              door and member, the same words                  fa_fit_refuse
    X width                  door and member, the same words                  fa_check_width
    X read / output shape    door `op == 0 or op == 3 or op == 4`, 3 shapes   fa_reads_x, fa_query_plan
"""

comptime FA_TRANSFORM = 0
comptime FA_COVARIANCE = 1
comptime FA_PRECISION = 2
comptime FA_SCORE_SAMPLES = 3
comptime FA_SCORE = 4


@fieldwise_init
struct FAFitPlan(ImplicitlyCopyable, Movable):
    var nc: Int          # n_components_
    var loglike: Int     # float64 words of the EM log-likelihood buffer


@always_inline
def fa_fit_plan(d: Int, has_count: Bool, count: Int, max_iter: Int) -> FAFitPlan:
    """`n_components` given (truthy) -> its count, else every feature; the buffer holds max(max_iter, 1) words.
    Door: `decomp_int(requested) if Bool(py=requested) else d`; member: `Int(w) if w >= 0.5 else d`."""
    return FAFitPlan(count if has_count else d, max(max_iter, 1))


@always_inline
def fa_check_count(nc: Int) raises:
    if nc < 0:
        raise Error("ValueError: negative dimensions are not allowed")


@always_inline
def fa_psi_word(v: Float64) -> Float32:
    """One given initial noise variance as the float32 the EM reads."""
    return Float32(v)


@always_inline
def fa_check_noise_init(count: Int, d: Int) raises:
    if count != d:
        raise Error("noise_variance_init dimension does not match the number of features : " + String(count)
                    + " != " + String(d))


@always_inline
def fa_fit_refuse(iterations: Int, rotation: Int) raises:
    """`_fit_store` with no fitted W: the shell's attribute read failed (rotation 0: `out`, else `T`)."""
    if iterations == 0:
        raise Error("AttributeError: 'NoneType' object has no attribute '"
                    + (String("T") if rotation != 0 else String("out")) + "'")


@always_inline
def fa_check_width(d: Int, n: Int, width: Int) raises:
    if width != d:
        raise Error("x_decomp: cannot broadcast 1x" + String(d) + " against " + String(n) + "x" + String(width))


@always_inline
def fa_reads_x(op: Int) -> Bool:
    """transform, score_samples and score read X; the covariance and the precision do not."""
    return op == FA_TRANSFORM or op == FA_SCORE_SAMPLES or op == FA_SCORE


comptime FA_OUT_NONE = 0
comptime FA_OUT_MATRIX = 1
comptime FA_OUT_VECTOR = 2


@fieldwise_init
struct FAQueryPlan(ImplicitlyCopyable, Movable):
    var out: Int      # FA_OUT_NONE (score), FA_OUT_MATRIX (rows x cols), FA_OUT_VECTOR (rows)
    var rows: Int
    var cols: Int


@always_inline
def fa_query_plan(op: Int, n: Int, d: Int, nc: Int) -> FAQueryPlan:
    if op == FA_TRANSFORM:
        return FAQueryPlan(FA_OUT_MATRIX, n, nc)
    if op == FA_COVARIANCE or op == FA_PRECISION:
        return FAQueryPlan(FA_OUT_MATRIX, d, d)
    if op == FA_SCORE_SAMPLES:
        return FAQueryPlan(FA_OUT_VECTOR, n, 0)
    return FAQueryPlan(FA_OUT_NONE, 0, 0)
