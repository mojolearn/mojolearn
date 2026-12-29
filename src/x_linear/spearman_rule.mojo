# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scikit-learn's `check_increasing` from the exact rank sums of x_linear/spearman.mojo (`sp_fold_words`): the direction
and whether its warning is given. THE ONE BODY of isotonic.check_increasing (x_linear/linear_fn_entry.mojo) and
IsotonicRegression(increasing='auto') (x_linear/door_run.mojo). Host words only, once per call."""
from checks.numerics import identical_mul64, identical_exp64, identical_log64


@always_inline
def _two_word_zero(w: List[Int64], at: Int) -> Bool:
    return w[at] == 0 and w[at + 1] == 0


@always_inline
def _two_word_f64(w: List[Int64], at: Int) -> Float64:
    """An exact two-word sum hi 2^32 + lo as float64 (one rounding of an integer: the same word on every column)."""
    return identical_mul64(Float64(w[at]), 4294967296.0) + Float64(w[at + 1])


def spearman_direction(words: List[Int64], sign: Int, n: Int) -> Tuple[Bool, Bool]:
    """(increasing, warn) of n pairs from their six words S_xy, S_xx, S_yy (each hi, lo) and the exact sign of S_xy.

    scikit-learn answers `rho >= 0`, and warns when the Fisher-z 95% interval of rho spans zero. The exact sign decides
    the direction (no rounding can move it) and rho = S_xy / sqrt(S_xx S_yy). A constant x or y (S_xx or S_yy 0) has no
    rho: scipy's spearmanr answers NaN, NaN >= 0 is False, and the interval test of NaN warns. rho is +-1 exactly when
    S_xx = S_yy = +-S_xy (compared as the exact words): no interval, no warning. Otherwise, with n > 3, the bounds
    tanh(F -+ 1.96 / sqrt(n - 3)) of F = 0.5 log((1 + rho) / (1 - rho)) differ in sign exactly when
    F^2 (n - 3) <= 1.96^2 (tanh keeps the sign); sqrt(S_xx S_yy) is exp(log(.) / 2) through the float64 seams and every
    product is pinned (checks/numerics.mojo), so every column warns alike."""
    if _two_word_zero(words, 2) or _two_word_zero(words, 4):
        return (False, n > 3)
    var same_scale = words[2] == words[4] and words[3] == words[5]
    var hi_neg = -words[0] - Int64(1 if words[1] != 0 else 0)
    var lo_neg = (4294967296 - words[1]) if words[1] != 0 else Int64(0)
    var unit = same_scale and ((words[0] == words[2] and words[1] == words[3])
                               or (hi_neg == words[2] and lo_neg == words[3]))
    var warn = False
    if not unit and n > 3:
        var sxy = _two_word_f64(words, 0)
        var scale = identical_exp64(identical_mul64(0.5, identical_log64(
            identical_mul64(_two_word_f64(words, 2), _two_word_f64(words, 4)))))
        var rho = sxy / scale
        var fz = identical_mul64(0.5, identical_log64((1.0 + rho) / (1.0 - rho)))
        warn = identical_mul64(identical_mul64(fz, fz), Float64(n - 3)) <= identical_mul64(1.96, 1.96)
    return (sign >= 0, warn)
