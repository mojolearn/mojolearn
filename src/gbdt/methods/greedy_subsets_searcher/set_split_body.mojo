# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CATEGORY-SET SPLIT, written once (lane w1070, 2026-12-28): scikit-learn's HistGradientBoosting
`categorical_features`. A categorical column's split sends a SET of its categories left and every other category
right (its `left_cat_bitset`), where an ordered column's split sends the values at or below a border left.

GPU-free: no `max.gpu`, no `DeviceContext`, no kernel. The device's scan (`kernel/set_scores.mojo`) and the CPU
column's (`gbdt/host/gbdt_oracle_depthwise.mojo::_set_scan_host`) call these statements, so a candidate is tested,
ordered and scored with the same float32 operations on every column.

THE RULE, from scikit-learn 1.9.1's sklearn/ensemble/_hist_gradient_boosting/splitting.pyx
`_find_best_bin_to_split_category`, read for behaviour (the hand-worked cases are
~/mojolearn-evidence/w1056/answers.txt):

- a category ENTERS the search of a node when `H_c * (n_node / H_node) >= 10` (`MIN_CAT_SUPPORT`): H the summed
  Hessian (the summed weight where the Hessian is 1), n the node's rows. A missing value is one more category under
  the same test;
- the categories that enter are sorted ascending by `G_c / (H_c + 10)`, G the summed gradient. The search planes hold
  S = -G, so the order here is DESCENDING in `S_c / (H_c + 10)`. The reference sorts with qsort, whose order of equal
  keys is not defined; equal keys are ordered here by category code, lower first;
- with m categories in the order, the candidates are the prefixes of 1 .. (m + 1) // 2 categories, then the suffixes
  of 1 .. (m + 1) // 2 - 1 categories. The scanned categories go LEFT; every other category, the ones that did not
  enter included, goes right. Fewer than two categories in the order: no candidate;
- a candidate needs `min_samples_leaf` rows and a summed Hessian of 1e-3 on each side, and its gain is the bounded
  search's (`leafwise_score_body.mojo`, "SCIKIT-LEARN'S BOUNDED CALCER": `bounded_child_masses`,
  `bounded_candidate_gain` with no monotone sign; the reference refuses a monotone constraint on a categorical
  feature);
- the best candidate is the first of the largest gain, prefixes before suffixes, fewer categories first;
- across features the reference keeps the first feature of the largest gain, and its preprocessor places the
  categorical columns before the others: a categorical split wins a gain tie against an ordered one, and among
  categorical columns the lower column wins (`set_beats_ordered`);
- at predict a missing value goes where the split sent the missing category when the training rows held one, and to
  the child of more training rows otherwise (left only when it holds strictly more); a category the fit did not see
  is read as missing (`set_route_unseen`).

THE DATA. A set column is held in the one-hot form: its histogram cell `c` holds the sums of category code `c` alone
(no prefix scan), codes 0 .. count - 1 the fitted categories (the member's category map), one cell each; code `count`
is the unseen category's, which no training row holds and which therefore has a bin and no cell
(gbdt/data/quantization.mojo `one_hot_grid_borders`: one border a category). A column so holds `SET_MAX_CATEGORIES`
categories, the cells of a one-byte column. A missing value is one of the map's categories, with a cell, while the
column has a cell to spare; beside `SET_MAX_CATEGORIES` categories it takes the unseen code and its sums are derived
(`set_spare_code`, audit w1070a: scikit-learn's own place for it). A set is `SET_WORDS` 32-bit words, bit
`c & 31` of word `c >> 5` saying that code `c` goes left (gbdt/models/non_symmetric_walk_body.mojo
`ns_set_goes_right` reads it)."""
from checks.numerics import ftz
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    bounded_candidate_gain,
    bounded_child_masses,
)

#: scikit-learn's `MIN_CAT_SUPPORT`: the least support of a category that enters a node's search, and the constant
#: added to the Hessian in the sort key
comptime SET_MIN_SUPPORT = Float32(10.0)
#: the codes one set holds: a one-byte column's values
comptime SET_CODES = 256
#: the words of one set (gbdt/models/oblivious_model.mojo `SET_SPLIT_WORDS`, restated: this module imports no model)
comptime SET_WORDS = 8
#: the most fitted categories of a set column: a cell each, of the 255 a one-byte column holds
#: (gbdt/data/quantization.mojo `ONE_HOT_MAX_CATEGORIES`, restated: this module imports no data module). scikit-learn's
#: bound is max_bins, at most 255, with a missing value beside them. (It was 254: the unseen code, which no training
#: row holds, was given a cell of its own: audit w1070a.)
comptime SET_MAX_CATEGORIES = 255
#: the candidate word of a (leaf, column) scan that found none
comptime SET_NO_CANDIDATE = UInt32(0xFFFFFFFF)


def set_support_bound(quantum: Float32) -> Float32:
    """What a category's support, in the units of `set_support_factor`, must reach: `SET_MIN_SUPPORT` rows' worth of
    the rows plane's quantum (`leafwise_score_body.rows_plane_quantum`, a power of two: the product is exact). Host
    arithmetic, once per tree."""
    return SET_MIN_SUPPORT * quantum


@always_inline
def set_support_factor(part_rows: Float32, rows_scale: Float32, part_weight: Float32) -> Float32:
    """`n_node / H_node` in the rows plane's units: the node's rows cell times the tree's scale is `n_node * Q`
    exactly, so the factor is `Q` exactly where the Hessian is 1 a row, and a category of H rows then has the support
    `H * Q`, an integer test. 0 for a node without Hessian: no category enters. Once per (leaf, column) scan."""
    if not (part_weight > Float32(0.0)):
        return Float32(0.0)
    return ftz(ftz(part_rows * rows_scale) / part_weight)


@always_inline
def set_category_enters(weight_cell: Float32, factor: Float32, support_bound: Float32) -> Bool:
    """Whether a category of summed Hessian `weight_cell` enters its node's search (the module note's first rule)."""
    return ftz(max(weight_cell, Float32(0.0)) * factor) >= support_bound


@always_inline
def set_category_key(sum_cell: Float32, weight_cell: Float32) -> Float32:
    """The sort key of a category that enters: `S_c / (H_c + 10)`; the order is descending in it."""
    return ftz(sum_cell / ftz(max(weight_cell, Float32(0.0)) + SET_MIN_SUPPORT))


@always_inline
def set_sorts_before(key_a: Float32, code_a: Int, key_b: Float32, code_b: Int) -> Bool:
    """Whether category a stands before category b in a node's order: the larger key first, equal keys by code."""
    if key_a > key_b:
        return True
    return key_a == key_b and code_a < code_b


@always_inline
def set_left_count(m: Int) -> Int:
    """The prefixes scanned of an order of `m` categories."""
    return (m + 1) // 2


@always_inline
def set_right_count(m: Int) -> Int:
    """The suffixes scanned of an order of `m` categories."""
    return (m + 1) // 2 - 1


@always_inline
def set_candidate_holds(candidate: Int, m: Int, rank: Int) -> Bool:
    """Whether the category at place `rank` of a node's order of `m` categories is in candidate `candidate`'s left
    set. The candidates are numbered in the order they are compared: `i` in 0 .. set_left_count(m) - 1 is the prefix
    of `i + 1` categories; `set_left_count(m) + j` is the suffix of `j + 1` categories."""
    var prefixes = set_left_count(m)
    if candidate < prefixes:
        return rank <= candidate
    return rank >= m - 1 - (candidate - prefixes)


@always_inline
def set_candidate_gain(
    weight_left: Float32,
    rows_left: Float32,
    sum_left: Float32,
    part_weight: Float32,
    part_stat: Float32,
    part_rows: Float32,
    rows_scale: Float32,
    rows_bound: Float32,
    parent_score: Float32,
    lambda_l2: Float32,
    lower: Float32,
    upper: Float32,
    mut rejected: Bool,
) -> Float32:
    """One candidate from its left set's three running sums (Hessian, rows, S): `rejected` when a side holds too few
    rows or too little Hessian, else the bounded search's gain with no monotone sign. The reference stops a direction
    at the first candidate whose right side is too small; every later candidate of that direction has a right side
    no larger, so testing each candidate alone refuses the same ones."""
    var left = Float32(0.0)
    var right = Float32(0.0)
    if bounded_child_masses(
        weight_left, part_weight, rows_left, part_rows, rows_scale, rows_bound, left, right,
    ):
        rejected = True
        return Float32(0.0)
    return bounded_candidate_gain(
        left, right, sum_left, part_stat, parent_score, lambda_l2, lower, upper, Int32(0), rejected,
    )


@always_inline
def set_beats_ordered(set_gain: Float32, ordered_defined: Bool, ordered_gain: Float32) -> Bool:
    """Whether a leaf's best category-set candidate, of gain `set_gain`, replaces its best ordered candidate, of gain
    `ordered_gain` when `ordered_defined`: the larger gain, the set on a tie (the module note). Both gains are the
    score kernels' own sign (larger is better)."""
    if not ordered_defined:
        return True
    return set_gain >= ordered_gain


@always_inline
def set_missing_code(word: Int32) -> Int:
    """The code of the missing category of a set column, -1 when the fit's map holds none. `word` is the column's
    missing word (`TSplitConstraints.set_missing`): the code itself when a training row is missing, `-(code + 2)`
    when only rows the trees are not grown on are (the validation rows of an early-stopping split), -1 for none."""
    if word >= Int32(0):
        return Int(word)
    if word == Int32(-1):
        return -1
    return -Int(word) - 2


@always_inline
def set_spare_code(word: Int32, unseen_code: Int, cells: Int) -> Int:
    """(audit w1070a) The code of a set column whose sums are DERIVED, or -1 (every column but the one below).

    A column of `SET_MAX_CATEGORIES` categories fills the cells of a one-byte column, and scikit-learn holds a
    missing value BESIDE its max_bins categories (binning.py: `missing_values_bin_idx_ = n_bins - 1`, the bin an
    unknown category is read into as well). Such a column's missing value therefore takes the unseen category's code,
    the one bin past the cells (the member's map holds no missing key for it), and its missing word is that code:
    `word == unseen_code`. Its rows are in the node's sums and in no cell, so the search reads its three sums as the
    node's less the cells' (`set_spare_sum`) and it enters the node's order as any category does. `cells` is the
    column's cells in THIS tree's layout (0 for a column a per-tree feature sample did not draw: no spare code)."""
    if word >= Int32(0) and Int(word) == unseen_code and cells == unseen_code and cells < SET_CODES:
        return cells
    return -1


@always_inline
def set_spare_sum(node_sum: Float32, cells_sum: Float32) -> Float32:
    """One of the three sums of the spare code (`set_spare_code`): the node's sum less the column's cells', which the
    caller folds from zero in ascending code order. One subtraction on every column."""
    return ftz(node_sum - cells_sum)


@always_inline
def set_route_unseen(word: Int32, missing_in_set: Bool, left_has_more_rows: Bool) -> Bool:
    """Whether a category the fit did not see goes LEFT at a set split (the module note's last rule): with the
    missing category among the training rows, where the split sent it (`missing_in_set`); otherwise to the child of
    more training rows. The missing category's own bit takes the same value in the second case."""
    if word >= Int32(0):
        return missing_in_set
    return left_has_more_rows
