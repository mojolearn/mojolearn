# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The shape rule of the IDENTICAL Gram coordinate descent (lane/fam-linear,
2026-10-04), in a file with no device import so the device solver
(`solver/impl/cd.mojo` CD_IDN_GRAM) and the host column
(`solver/host/cd_oracle.mojo`, `bindings/_mojolearn_solver_host.mojo`) read
ONE rule: both take the Gram sweeps for the same fits, or neither does.

The default serves the fits where the Gram's build plus sweeps is no more
work than the row sweeps over CD_IDN_GRAM_PAYBACK sweeps
(`cd_idn_gram_cost_ok`: fewer than 4 CD_IDN_GRAM_PAYBACK columns, whatever the rows).
"""
from checks.numerics import identical_mul64
from core.host_finite_scan import host_all_finite_list

# TOMBSTONE: MOJOLEARN_CD_IDN_GRAM_OFF, MOJOLEARN_CD_IDN_GRAM_COST_RULE_OFF (old paths, no A/B recorded),
# MOJOLEARN_CD_IDN_GRAM_COLS_128, MOJOLEARN_CD_IDN_GRAM_COLS_256, MOJOLEARN_CD_IDN_GRAM_WIDE (opt-in arms, no A/B
# recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at 72da417819.
# The umbrella term MOJOLEARN_IDN_ALL_OFF goes with them here (owner lane names it).
# Restore: git apply experiments/removed/MOJOLEARN_CD_IDN_GRAM_OFF.patch (one patch per define, same hunks).
comptime CD_IDN_GRAM_ON = True


#: lane/no-bench-tuning-2 (2026-10-04): the 64-column default was a guess.
#: The default is now a work rule in (rows, cols): the Gram costs one build of n_rows * n_cols^2 / 2 products (the
#: symmetric half) plus n_cols^2 per sweep; a row sweep costs 2 * n_rows *
#: n_cols (the dot and the residual update per coordinate). The Gram is taken
#: when it is no more work over CD_IDN_GRAM_PAYBACK sweeps:
#:   n_rows n_cols^2 / 2 + T n_cols^2 <= 2 T n_rows n_cols
#:   <=>  n_cols (n_rows + 2T) <= 4 T n_rows,
#: plus the existing n_rows >= 4 n_cols (a tall system).
#: T = 64 sweeps (a fit that converges sooner pays a build it did not need;
#: one that runs longer saves more). The bound approaches 4T = 256 for tall
#: data and shrinks for short data (n_rows 1024: n_cols <= 227; n_rows 400:
#: n_cols <= 100 by tallness, 193 by work). Bits move for
#: the fits whose route flips (n_cols 65..255 on tall data), on the device and
#: the host column together: both read this function.
comptime CD_IDN_GRAM_PAYBACK = 64

#: (lane w643a) scikit-learn's `precompute` as the CD request's word: False never takes the Gram sweeps (scikit-learn's
#: precompute=False runs `enet_coordinate_descent` over the rows), True takes them (scikit-learn's
#: `enet_coordinate_descent_gram`) at every width (lane w742: past a block's threads a thread holds several
#: coefficients, solver/impl/cd.mojo `cd_idn_gram_sweep_kernel`), 'auto' (the default) leaves the choice to the work
#: rule below, the route every fit took before the parameter was served.
comptime CD_PRECOMPUTE_FALSE = 0
comptime CD_PRECOMPUTE_TRUE = 1
comptime CD_PRECOMPUTE_AUTO = 2
#: (lane w732) `precompute` given as the Gram matrix itself, d x d float32: the Gram sweeps read it in place of X'X.
#: scikit-learn 1.9.1 sklearn/linear_model/_base.py `_pre_fit`, over the design the solver sees (centered, its rows
#: scaled by the weights): with fit_intercept and a column mean that is not 0 the given matrix is not X'X of the
#: centered columns, so the fit warns and goes on as 'auto'; otherwise one element is compared with X's own
#: (`cd_gram_refusal`) and the matrix is used. The one rule of the device and the host column.
comptime CD_PRECOMPUTE_GIVEN = 3
#: numpy.allclose(X_offset, 0)'s bound, and numpy.isclose's bounds for a float32 design
#: (`_check_precomputed_gram_matrix`: rtol 1e-4, atol 1e-5)
comptime CD_GRAM_MEAN_ATOL = 1e-8
comptime CD_GRAM_ELEMENT_RTOL = 1e-4
comptime CD_GRAM_ELEMENT_ATOL = 1e-5


def cd_gram_means_are_zero(means: List[Float64]) -> Bool:
    """(lane w732) Every column mean the fit centers at is 0 to numpy.allclose's bound, so a given Gram matrix is that of
    the centered design. A NaN mean is not. One pass over the column means, once per fit given a Gram matrix."""
    for j in range(len(means)):  # the columns: one compare each
        if not abs(means[j]) <= CD_GRAM_MEAN_ATOL:
            return False
    return True


def cd_gram_element_row(n_cols: Int) -> Int:
    """The row of the one element `_check_precomputed_gram_matrix` compares."""
    return n_cols // 2


def cd_gram_element_col(n_cols: Int) -> Int:
    """The column of that element."""
    return min(n_cols // 2 + 1, n_cols - 1)


def cd_gram_refusal(n_cols: Int, computed: Float32, matrix: List[Float32]) -> String:
    """(lane w732) The words that refuse a given n_cols x n_cols Gram matrix, else "": a value that is not finite, or
    those of `cd_gram_element_refusal`. Once per fit that reads the matrix, one pass over it on the host's cores."""
    if not host_all_finite_list(matrix):
        return String("ValueError: precompute contains NaN or infinity.")
    return cd_gram_element_refusal(n_cols, computed,
                                   matrix[cd_gram_element_row(n_cols) * n_cols + cd_gram_element_col(n_cols)])


def cd_gram_element_refusal(n_cols: Int, computed: Float32, given: Float32) -> String:
    """scikit-learn's words when the checked element of a given Gram matrix is not X's own `computed`, else ""
    (numpy.isclose(computed, given): |computed - given| <= atol + rtol |given|, in float64). Read by the fit that takes
    the matrix (`cd_gram_refusal`) and by the CV pair for each fold's rows (lane w742, x_linear/xlinear_member.mojo)."""
    var c = Float64(computed)
    var g = Float64(given)
    if abs(c - g) <= CD_GRAM_ELEMENT_ATOL + identical_mul64(CD_GRAM_ELEMENT_RTOL, abs(g)):
        return String("")
    return (String("ValueError: Gram matrix passed in via 'precompute' parameter did not pass validation when a single ")
        + "element was checked - please check that it was computed properly. For element ("
        + String(cd_gram_element_row(n_cols)) + "," + String(cd_gram_element_col(n_cols)) + ") we computed "
        + String(computed) + " but the user-supplied value was " + String(given) + ".")


def cd_idn_gram_cost_ok(n_rows: Int, n_cols: Int) -> Bool:
    """The work rule above (no define read: the checks call it directly)."""
    if n_cols < 1 or n_rows < 4 * n_cols:
        return False
    var t = CD_IDN_GRAM_PAYBACK
    return n_cols * (n_rows + 2 * t) <= 4 * t * n_rows


def cd_idn_gram_shape(n_rows: Int, n_cols: Int, precompute: Int = CD_PRECOMPUTE_AUTO) -> Bool:
    """True when the fit takes the Gram sweeps. `precompute` (lane w643b, made three-valued by lane w643a):
    CD_PRECOMPUTE_TRUE takes them whatever the design's width (lane w742; it was refused past 256 columns),
    CD_PRECOMPUTE_FALSE never takes them, and CD_PRECOMPUTE_AUTO (the default, and any other word) leaves the choice to
    the work rule, the route of every fit before the parameter was served (the same words). CD_PRECOMPUTE_GIVEN takes
    them as True does (lane w732). One call per fit, on both columns."""
    if precompute == CD_PRECOMPUTE_TRUE or precompute == CD_PRECOMPUTE_GIVEN:
        return n_cols >= 1
    if precompute == CD_PRECOMPUTE_FALSE:
        return False
    return cd_idn_gram_cost_ok(n_rows, n_cols)
