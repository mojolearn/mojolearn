# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The prediction kinds of an imported tree model and the one range check
both columns run before any unit (lane gbdt-import-1). A leaf: no device,
no Python."""

comptime IMP_KIND_MARGIN = 0
comptime IMP_KIND_OUTPUT = 1
comptime IMP_KIND_LEAF = 2


def imp_check_range(n_trees: Int, per_iter: Int, n_features: Int, n: Int, d: Int, kind: Int, t0: Int,
                    t1: Int) raises:
    """t0 and t1 are whole iterations inside the model, n rows of d >=
    n_features columns, a known kind."""
    if kind != IMP_KIND_MARGIN and kind != IMP_KIND_OUTPUT and kind != IMP_KIND_LEAF:
        raise Error("x_trees_import_predict: unknown prediction kind")
    if n < 0 or d < n_features:
        raise Error("x_trees_import_predict: X has " + String(d) + " columns; the model reads "
                    + String(n_features))
    if t0 < 0 or t1 > n_trees or t0 >= t1 or t0 % per_iter != 0 or t1 % per_iter != 0:
        raise Error("x_trees_import_predict: the tree range must be whole iterations inside the model")
