# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A row's role in one cross-validation split (lane sk-last, 2026-10-15).

LassoCV / ElasticNetCV / LogisticRegressionCV read a fold description word
per row (`fid[i]`, the float32 words after the targets):

  * fid[i] >= 0: a partition (KFold, StratifiedKFold, GroupKFold, LeaveOneOut,
    ...): fid[i] is the row's fold id; split k's test rows are the rows with
    id k and its training rows every other row (the original form, the same
    tests, so the bits of every partition fit are unchanged);
  * fid[i] < 0: per-split roles (scikit-learn's ShuffleSplit, repeated or
    overlapping splits, splits that leave rows out): every word is -(s + 1)
    and split k's role of row i is the float32 word
    fid[(after + k) * s + i]: 0 neither, 1 training, 2 test. `after` is the
    number of n-word blocks the caller's layout keeps between the fold words
    and the roles (its weights). s is `cv_role_stride(n)`: n itself up to
    16,777,215 rows, above them the next number whose successor a float32
    holds, so the marks of a split are followed by s - n unread words.

A split < 0 is the refit: every row trains.
"""
from x_decomp.ops import FP, ld

comptime CV_NEITHER = 0
comptime CV_TRAIN = 1
comptime CV_TEST = 2


def cv_role_stride(n: Int) -> Int:
    """The words from one split's marks to the next's: the least s >= n whose s + 1 is a float32 (module note). Once a fit."""
    var step = 1
    while (n + step) // step > 16777216:  # small-loop(a doubling a bit of n past 24)
        step *= 2
    return (n + step) // step * step - 1


def cv_role_words(n: Int, splits: Int, after: Int) -> Int:
    """The words `splits` splits' marks take behind the caller's `after` n-word blocks: none without a split."""
    var stride = cv_role_stride(n)
    return after * (stride - n) + splits * stride if splits > 0 else 0


@always_inline
def cv_role(fid: FP, i: Int, fold: Int, after: Int) -> Int:
    """Row i's role in split `fold` (CV_TRAIN, CV_TEST or CV_NEITHER);
    every row trains when fold < 0."""
    if fold < 0:
        return CV_TRAIN
    var c = ld(fid, i)
    if c >= Float32(0):
        return CV_TEST if Int(c) == fold else CV_TRAIN
    var stride = Int(-c) - 1
    return Int(ld(fid, (after + fold) * stride + i))


@always_inline
def cv_train(fid: FP, i: Int, fold: Int, after: Int) -> Bool:
    return cv_role(fid, i, fold, after) == CV_TRAIN


@always_inline
def cv_test(fid: FP, i: Int, fold: Int, after: Int) -> Bool:
    return fold >= 0 and cv_role(fid, i, fold, after) == CV_TEST
