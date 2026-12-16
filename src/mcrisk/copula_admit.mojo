# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COPULAS' UNPACK DECISIONS AS TYPED MOJO (lane N-RAND, pass 3, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
5.1 COPULA): what the Python door bindings/mcrisk_native_door.mojo `_mc_copula` (:595-708) decides after it has read
its arguments, as functions of typed values, so the C library (mcrisk/copula_member.mojo) and the door run ONE body:
statsmodels' `args` override, the raw parameter words (corr / df / theta, each refused in the door's words through
mcrisk/mcrisk_run.mojo's checks), the empty-observations refusal, and the fit's answer shape. The door still holds its
own copy of the override and the corr dispatch today (the Python package is not edited before the Python pass,
C_LIBRARY_PASS3_SPEC.md 7.4); the Python pass switches `_mc_copula` to these functions and deletes its copy.

No Python object, no module state. Cost: once per public call, a few compares and the d x d parameter words (the
door builds the same words); nothing per observation.
"""
from mcrisk.mcrisk_run import (
    mcrisk_copula_elliptical, mcrisk_copula_identity, mcrisk_copula_check_scalar_corr, mcrisk_copula_scalar_corr,
    mcrisk_copula_check_corr_shape, mcrisk_copula_corr_words, mcrisk_copula_df_word, mcrisk_copula_theta_word,
    mcrisk_check_all_finite, mcrisk_copula_fit_result, MCRISK_FIT_THETA, MCRISK_FIT_CORR,
)
from mcrisk.copula import COP_T, COP_FIT

#: How `corr` was given (NEW word 2 of core/schema/copula.json; the door's dispatch on the object's type).
comptime COP_CORR_NONE = 0     # None: the identity
comptime COP_CORR_SCALAR = 1   # a Python int or float: the 2 x 2 matrix of one correlation
comptime COP_CORR_MATRIX = 2   # an array: (k_dim, k_dim) float32 words
comptime COP_CORR_BOOL = 3     # a bool: the door admits it as an array of shape (), refused as not (k_dim, k_dim)
comptime COP_CORR_TEXT = 4     # a str: admitted as an array and refused (c_pending wording: the lane's RESULT)


struct CopulaGiven(Copyable, Movable, Defaultable):
    """A copula's parameters as given (the object's attributes, or statsmodels' `args` over them)."""
    var corr_form: Int
    var corr_scalar: Float64
    var corr: List[Float32]
    var corr_rows: Int
    var corr_cols: Int
    var theta_given: Bool
    var theta: Float64
    var df_given: Bool
    var df: Float64

    def __init__(out self):
        self.corr_form = COP_CORR_NONE
        self.corr_scalar = 0.0
        self.corr = List[Float32]()
        self.corr_rows = 0
        self.corr_cols = 0
        self.theta_given = False
        self.theta = 0.0
        self.df_given = False
        self.df = 0.0


def copula_apply_override(family: Int, d: Int, args: List[Float64], mut g: CopulaGiven, where: String) raises:
    """statsmodels' `args` in place of the copula's own parameters (the door :605-614: an elliptical family takes
    (corr[, df]), an Archimedean one (theta,); () or None: its own). The C form of `args` is FLAT numbers: an
    elliptical family's (corr,) is 1 number (a scalar corr) or k_dim * k_dim (a matrix, row-major), each optionally
    followed by df; an Archimedean family's first number is theta (the door reads override[0] only)."""
    var count = len(args)
    if count == 0:
        return
    if not mcrisk_copula_elliptical(family):
        g.theta_given = True
        g.theta = args[0]
        return
    var square = d * d
    if count == 1 or count == 2:
        g.corr_form = COP_CORR_SCALAR
        g.corr_scalar = args[0]
    elif count == square or count == square + 1:
        g.corr_form = COP_CORR_MATRIX
        g.corr = List[Float32](capacity=square)
        for i in range(square):  # small-loop(the override's d x d correlation words, once per call)
            g.corr.append(Float32(args[i]))
        g.corr_rows = d
        g.corr_cols = d
    else:
        raise Error("ValueError: " + where + ": args is (), (corr,) or (corr, df), given as flat numbers: 1 or "
                    + String(square) + " correlation words, then df; got " + String(count) + " numbers")
    if count == 2 or count == square + 1:
        g.df_given = True
        g.df = args[count - 1]


def copula_raw_words(family: Int, task: Int, d: Int, g: CopulaGiven, where: String) raises -> List[Float32]:
    """The raw parameter words of mcrisk/api.mojo MC_COPULA (the door :621-646), in its order: corr (None -> the
    identity; a scalar -> k_dim 2 and (-1, 1); a matrix -> (k_dim, k_dim) and finite) and, for the t copula, df
    (required, positive and finite); an Archimedean family's theta (required, finite, the family's domain). A fit
    reads no parameter: one word 0."""
    var raw = List[Float32]()
    if task == COP_FIT:
        raw.append(Float32(0))
        return raw^
    if mcrisk_copula_elliptical(family):
        if g.corr_form == COP_CORR_NONE:
            mcrisk_copula_identity(raw, d)
        elif g.corr_form == COP_CORR_SCALAR:
            mcrisk_copula_check_scalar_corr(d, where)
            mcrisk_copula_scalar_corr(raw, g.corr_scalar, where)
        elif g.corr_form == COP_CORR_MATRIX:
            var shape: List[Int] = [g.corr_rows, g.corr_cols]
            mcrisk_copula_check_corr_shape(shape, d, where)
            mcrisk_check_all_finite(Int(g.corr.unsafe_ptr()), d * d, "corr", where)
            mcrisk_copula_corr_words(raw, Int(g.corr.unsafe_ptr()), d)
            _ = len(g.corr)  # read through its address above
        else:
            # a bool (an array of shape ()) or a str: not a (k_dim, k_dim) matrix
            mcrisk_copula_check_corr_shape(List[Int](), d, where)
        if family == COP_T:
            if not g.df_given:
                raise Error("ValueError: " + where + ": df is required")
            mcrisk_copula_df_word(raw, g.df, where)
    else:
        if not g.theta_given:
            raise Error("ValueError: " + where + ": theta is required")
        mcrisk_copula_theta_word(raw, family, task, g.theta, where)
    return raw^


def copula_empty_text(name: String, rows: Int, cols: Int) -> String:
    """The door's admission of an empty `u` / `data` (bindings/admitted_input_unpack.mojo `admit_typed` :1231-1237,
    a 2-D array)."""
    var what = String("feature(s)") if rows != 0 else String("sample(s)")
    var shape = "(" + String(rows) + ", " + String(cols) + ")"
    return ("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape=" + shape
            + ") while a minimum of 1 is required.")


@fieldwise_init
struct CopulaFitShape(ImplicitlyCopyable, Movable):
    """What fit_corr_param answers from the fit's float64 words: `first` the word index of a scalar answer (theta,
    or a bivariate elliptical copula's one correlation; -1: the whole k_dim x k_dim matrix)."""
    var first: Int
    var rows: Int
    var cols: Int


def copula_fit_shape(family: Int, d: Int) -> CopulaFitShape:
    """The door's PACK of a fit (:690-703): theta (word 0), the one correlation of a bivariate elliptical fit (word
    1), else the matrix."""
    var fit = mcrisk_copula_fit_result(mcrisk_copula_elliptical(family), d)
    if fit == MCRISK_FIT_THETA:
        return CopulaFitShape(0, 1, 1)
    if fit == MCRISK_FIT_CORR:
        return CopulaFitShape(1, 1, 1)
    return CopulaFitShape(-1, d, d)
