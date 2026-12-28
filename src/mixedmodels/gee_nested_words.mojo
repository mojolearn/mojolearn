# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE'S NESTED WORKING CORRELATION, ONE UNIT A THREAD (lane w1005, 2026-12-28): the bodies of the steps that
mixedmodels/gee_nested.mojo's schedule runs, over the host's cores and as kernels. A group of m rows has an m x m
correlation without a closed inverse, so its factor is the one cubic cost of the family; no unit here holds more than a
row or a column of it.

THE FACTOR is cholesky/chol_cell.mojo's (`chol_rest_d64`, then the substitution cell's division): element (i, j) less the
products of the columns before j, u ascending, each in ONE rounding. The order of an element's own steps is the whole
contract, so the words are `chol_factor_d64`'s whatever the panels, the launches and the threads were: columns are taken
NS_PANEL at a time, a panel's elements first losing the columns before it (NS_LEFT, a thread an element), then the panel's
triangle (NS_DIAGONAL, a thread a group), then the rows below (NS_BELOW, a thread a row).

WHY IT IS NOT THE LIBRARY'S BLOCKED FACTOR (cholesky/checks/potrf.mojo; audit w1005a). The arithmetic has one body already:
an element's steps and the division are cholesky/chol_cell.mojo's and trsm_cell.mojo's, called here. What is of this file is
which elements a launch covers, and there the two cannot be one: potrf takes ONE large float32 matrix a call and its
trailing update is the matrix product's kernel, whose sums are grouped by the panel, so its bits depend on the panel's
width; this one takes MANY small matrices side by side, of unlike sizes, their right sides under them, in float64 words
(Apple's GPUs have no float64 for that kernel to be compiled at), and its bits depend on no panel.

THE RIGHT SIDES ARE ROWS OF THE FACTOR. With R = L L' and S = [x~, r~] the group's scaled rows and residuals,
R^-1 = L^-T L^-1, so
    X~' R^-1 W S = (L^-1 X~)' (L^-1 W S):
only L^-1 b is wanted, never R^-1 b. And z = L^-1 b is what the factor makes of b' set as a row under R: the factor of
[[R, b], [b', c]] is [[L, 0], [z', d]] with L z = b, so its row under L is z_j = (b_j - sum_{u<j} L_ju z_u) / L_jj, the
recurrence of every other row below the diagonal. So a group's block is (m + e) x m: R's lower triangle,
the c = p + 1 columns of W S as rows, and, when the rows are weighted, the p columns of X~ as rows. There is no backward
solve, whose ascending order lets no two rows be made at once.

THE TABLE (integers, made once per fit by `NestedPlan`): slot -> group, G words; the rows of the blocks before a slot,
G + 1 words; a group's block's place in the workspace, G words. The groups of a batch are its slots, the largest first, so
the groups that a panel still reaches are the first ones; a thread finds its slot by halving.

A group's words in the workspace: its block, then its B (p x p) and u (p).
"""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_HALF, dadd, dmul, dgt, dsqrt, dfrom_int
from cholesky.chol_cell import chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64
from mixedmodels.gee_words import WP, SP, MMW_LEAF_GROUPS, mmw_dot, gee_scaled_row_w, gee_start_row_w
from mixedmodels.gee_general_words import gee_bias_add_w, ggw_shared, ggw_resid_width, GG_WSS, GG_WSUM, GG_SS, GG_HEAD
from mixedmodels.blocks_words import mmw_find

#: the columns of a panel: a group's triangle of it, about NS_PANEL^3 / 3 steps, is the most one thread factors
comptime NS_PANEL = 32
#: how often a correlation without a factor has its off-diagonal halved before the identity is taken (PINNED)
comptime NS_SHRINKS = 20

#: the steps. Of the rows (up to NS_PAIRS):
comptime NS_START = -1  # a row of a fit's start: gee_words.mojo gee_start_row_w's covariates and residual
comptime NS_ROWS = 0  # a row: its scaled covariates and its residual
comptime NS_PAIRS = 1  # a row: its residual sums and its products with the rows before it in its group
#: of the groups:
comptime NS_CLEAR = 2  # a group: its state to 0; the leaves' partials to 0
comptime NS_FILL = 3  # a row of a block, for the groups without a factor yet
comptime NS_LEFT = 4  # an element of a panel: less the columns before the panel
comptime NS_DIAGONAL = 5  # a group: the panel's triangle
comptime NS_BELOW = 6  # a row of a block under the panel's triangle
comptime NS_SETTLE = 7  # a group: factored, or to be tried again
comptime NS_SUMS = 8  # an element of a group's B or u
comptime NS_FOLD = 9  # a leaf: its groups' B, u and u u', ascending
comptime NS_BIAS = 10  # a leaf: its groups' terms of the bias-reduced covariance, ascending

#: a group's state: no factor yet, a pivot that is not above 0, factored
comptime NS_OPEN = Int64(0)
comptime NS_FAILED = Int64(1)
comptime NS_DONE = Int64(2)


@always_inline
def ns_extra(p: Int, weighted: Bool) -> Int:
    """The right sides under a group's correlation (module note)."""
    return 2 * p + 1 if weighted else p + 1


@always_inline
def ns_group_words(m: Int, p: Int, weighted: Bool) -> Int:
    """The workspace of a group of m rows."""
    return (m + ns_extra(p, weighted)) * m + p * p + p


struct NestedSpot(ImplicitlyCopyable, Movable):
    """A group's block, and a row of it: its slot, its first row among the sorted ones, its rows m, its place in the
    workspace and the row i."""
    var slot: Int
    var first: Int
    var m: Int
    var at: Int
    var i: Int

    @always_inline
    def __init__(out self, slot: Int, i: Int, starts: SP, tab: SP, groups: Int):
        var g = Int(tab[unsafe_offset=slot])
        self.slot = slot
        self.first = Int(starts[unsafe_offset=g])
        self.m = Int(starts[unsafe_offset=g + 1]) - self.first
        self.at = Int(tab[unsafe_offset=2 * groups + 1 + g])
        self.i = i


@always_inline
def ns_row(unit: Int, base: Int, slots: Int, starts: SP, tab: SP, groups: Int) -> NestedSpot:
    """Row `unit` of the blocks of the slots base .. base + slots - 1, taken one after another."""
    var row = Int(tab[unsafe_offset=groups + base]) + unit
    var slot = base + mmw_find(tab, groups + base, slots, row)
    return NestedSpot(slot, row - Int(tab[unsafe_offset=groups + slot]), starts, tab, groups)


# ---------------------------------------------------------------- the rows


@always_inline
def ns_pair_row(j: Int, g_count: Int, p: Int, starts: SP, w: WP, weighted: Bool, nest: WP, levels: Int, scaled: WP,
                parts: WP):
    """NS_PAIRS: row j's partial, in the places of gee_general_words.mojo's residual sums (GG_*): sum w r~^2, sum w, sum
    r~^2, and per count of shared labels the products with the rows before it in its group, ascending, and their
    number. The partials of all rows are then folded by the fixed tree."""
    var width = ggw_resid_width(levels)
    var at = j * width
    for k in range(width):  # small-loop(the partial's words)
        parts[unsafe_offset=at + k] = D64_ZERO
    var c = p + 1
    var r = scaled[unsafe_offset=j * c + p]
    var rr = dmul(r, r)
    var wj = w[unsafe_offset=j] if weighted else D64_ONE
    parts[unsafe_offset=at + GG_WSS] = dmul(wj, rr)
    parts[unsafe_offset=at + GG_WSUM] = wj
    parts[unsafe_offset=at + GG_SS] = rr
    var sums = at + GG_HEAD
    var counts = sums + levels + 1
    for k in range(Int(starts[unsafe_offset=mmw_find(starts, 0, g_count, j)]), j):  # the group's rows before this one
        var shared = ggw_shared(nest, levels, j, k)
        parts[unsafe_offset=sums + shared] = dadd(parts[unsafe_offset=sums + shared],
                                                  dmul(r, scaled[unsafe_offset=k * c + p]))
        parts[unsafe_offset=counts + shared] = parts[unsafe_offset=counts + shared] + 1  # an integer until the row's end
    for l in range(levels + 1):  # small-loop(the counts of shared labels)
        parts[unsafe_offset=counts + l] = dfrom_int(Int(parts[unsafe_offset=counts + l]))


# ---------------------------------------------------------------- the groups


@always_inline
def ns_clear(q: Int, leaves: Int, width: Int, status: SP, parts: WP):
    """NS_CLEAR (as many units as groups, no fewer than leaves)."""
    status[unsafe_offset=q] = NS_OPEN
    if q < leaves:
        for k in range(width):  # small-loop(the partial's words)
            parts[unsafe_offset=q * width + k] = D64_ZERO


@always_inline
def ns_fill(unit: Int, base: Int, slots: Int, groups: Int, p: Int, levels: Int, weighted: Bool, halved: Int, w: WP,
            nest: WP, starts: SP, dep: WP, tab: SP, scaled: WP, ws: WP, status: SP, flag: SP):
    """NS_FILL: a row of the correlation, its off-diagonal halved `halved` times, or of the right sides. The first unit also
    sets the flag of this try to 0."""
    if unit == 0:
        flag[unsafe_offset=0] = 0
    var row = ns_row(unit, base, slots, starts, tab, groups)
    if status[unsafe_offset=row.slot] != NS_OPEN:
        return
    var m = row.m
    var to = row.at + row.i * m
    if row.i < m:
        var shrink = D64_ONE
        for _ in range(halved):  # small-loop(the pinned halvings)
            shrink = dmul(shrink, D64_HALF)
        for k in range(row.i):  # the group's rows before this one
            ws[unsafe_offset=to + k] = dmul(
                shrink, dep[unsafe_offset=ggw_shared(nest, levels, row.first + row.i, row.first + k)])
        ws[unsafe_offset=to + row.i] = D64_ONE
        return
    var c = p + 1
    var k = row.i - m
    if k < c:
        for j in range(m):  # the group's rows: a column of W S
            var v = scaled[unsafe_offset=(row.first + j) * c + k]
            ws[unsafe_offset=to + j] = dmul(w[unsafe_offset=row.first + j], v) if weighted else v
        return
    for j in range(m):  # the group's rows: a column of X~
        ws[unsafe_offset=to + j] = scaled[unsafe_offset=(row.first + j) * c + k - c]


@always_inline
def ns_left(unit: Int, base: Int, slots: Int, groups: Int, k0: Int, starts: SP, tab: SP, ws: WP, status: SP):
    """NS_LEFT: element (i, k0 + unit mod NS_PANEL) of a block less the products of the columns before k0."""
    var row = ns_row(unit // NS_PANEL, base, slots, starts, tab, groups)
    var j = k0 + unit % NS_PANEL
    if j >= row.m or row.i < j or status[unsafe_offset=row.slot] != NS_OPEN:
        return
    var here = row.at + row.i * row.m
    ws[unsafe_offset=here + j] = chol_rest_d64(ws, here, row.at + j * row.m, k0, ws[unsafe_offset=here + j])


@always_inline
def ns_diagonal(unit: Int, base: Int, groups: Int, k0: Int, starts: SP, tab: SP, ws: WP, status: SP):
    """NS_DIAGONAL: the triangle of the panel at k0 of one group; a pivot that is not above 0 fails the group."""
    var spot = NestedSpot(base + unit, 0, starts, tab, groups)
    if status[unsafe_offset=spot.slot] != NS_OPEN:
        return
    var m = spot.m
    var end = min(k0 + NS_PANEL, m)
    for j in range(k0, end):  # small-loop(the panel's columns)
        var top = spot.at + j * m
        var pivot = chol_rest_d64(ws, top + k0, top + k0, j - k0, ws[unsafe_offset=top + j])
        if not dgt(pivot, D64_ZERO):
            status[unsafe_offset=spot.slot] = NS_FAILED
            return
        var root = dsqrt(pivot)
        ws[unsafe_offset=top + j] = root
        for i in range(j + 1, end):  # small-loop(the panel's rows below the pivot)
            var here = spot.at + i * m
            ws[unsafe_offset=here + j] = trsm_pivot_d64(
                chol_rest_d64(ws, here + k0, top + k0, j - k0, ws[unsafe_offset=here + j]), root)


@always_inline
def ns_below(unit: Int, base: Int, slots: Int, groups: Int, k0: Int, starts: SP, tab: SP, ws: WP, status: SP):
    """NS_BELOW: the panel's elements of one row under its triangle, the right sides' rows among them."""
    var row = ns_row(unit, base, slots, starts, tab, groups)
    var end = min(k0 + NS_PANEL, row.m)
    if row.i < end or status[unsafe_offset=row.slot] != NS_OPEN:
        return
    var here = row.at + row.i * row.m
    for j in range(k0, end):  # small-loop(the panel's columns)
        var top = row.at + j * row.m
        ws[unsafe_offset=here + j] = trsm_pivot_d64(
            chol_rest_d64(ws, here + k0, top + k0, j - k0, ws[unsafe_offset=here + j]), ws[unsafe_offset=top + j])


@always_inline
def ns_settle(unit: Int, base: Int, status: SP, flag: SP):
    """NS_SETTLE: an open group has its factor now; a failed one is open again, and the flag says that one is."""
    var q = base + unit
    if status[unsafe_offset=q] == NS_OPEN:
        status[unsafe_offset=q] = NS_DONE
    elif status[unsafe_offset=q] == NS_FAILED:
        status[unsafe_offset=q] = NS_OPEN
        flag[unsafe_offset=0] = 1


@always_inline
def ns_sum(unit: Int, base: Int, groups: Int, p: Int, weighted: Bool, starts: SP, tab: SP, ws: WP):
    """NS_SUMS: element (k, l) of a group's B, or u_k where l is p: the product of two right sides, the rows ascending."""
    var c = p + 1
    var cells = p * c
    var spot = NestedSpot(base + unit // cells, 0, starts, tab, groups)
    var k = (unit % cells) // c
    var l = (unit % cells) % c
    var m = spot.m
    var sides = spot.at + m * m
    var left = c + k if weighted else k  # X~'s own column, or W S's where W is 1
    var to = sides + ns_extra(p, weighted) * m
    ws[unsafe_offset=to + (k * p + l if l < p else p * p + k)] = mmw_dot(ws, sides + left * m, ws, sides + l * m, m)


@always_inline
def ns_fold(unit: Int, base: Int, slots: Int, groups: Int, p: Int, weighted: Bool, meat: Bool, starts: SP, tab: SP,
            ws: WP, parts: WP):
    """NS_FOLD: the leaf base // MMW_LEAF_GROUPS + unit takes its groups of this batch, ascending (a batch is a run of
    groups, and the batches ascend): B, u and, when `meat`, u u'."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var width = p * p + p + (p * p if meat else 0)
    var to = leaf * width
    var first = max(leaf * MMW_LEAF_GROUPS, base)
    for g in range(first, min((leaf + 1) * MMW_LEAF_GROUPS, base + slots)):  # small-loop(the leaf's groups)
        var m = Int(starts[unsafe_offset=g + 1] - starts[unsafe_offset=g])
        var own = Int(tab[unsafe_offset=2 * groups + 1 + g]) + (m + ns_extra(p, weighted)) * m
        for k in range(p * p + p):  # small-loop(coefficients)
            parts[unsafe_offset=to + k] = dadd(parts[unsafe_offset=to + k], ws[unsafe_offset=own + k])
        if meat:
            var u = own + p * p
            var mat = to + p * p + p
            for k in range(p):  # small-loop(coefficients)
                for l in range(p):  # small-loop(coefficients)
                    parts[unsafe_offset=mat + k * p + l] = dadd(
                        parts[unsafe_offset=mat + k * p + l], dmul(ws[unsafe_offset=u + k], ws[unsafe_offset=u + l]))


@always_inline
def ns_bias(unit: Int, base: Int, slots: Int, groups: Int, p: Int, starts: SP, tab: SP, total: WP, ws: WP, parts: WP):
    """NS_BIAS: `ns_fold`'s leaf takes its groups' terms of the bias-reduced covariance (`gee_bias_add_w`) at the place of
    u u'. No case weights."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var lead = p * p + p
    var first = max(leaf * MMW_LEAF_GROUPS, base)
    for g in range(first, min((leaf + 1) * MMW_LEAF_GROUPS, base + slots)):  # small-loop(the leaf's groups)
        var m = Int(starts[unsafe_offset=g + 1] - starts[unsafe_offset=g])
        var own = Int(tab[unsafe_offset=2 * groups + 1 + g]) + (m + ns_extra(p, False)) * m
        gee_bias_add_w(total, p, ws, own, parts, leaf * (lead + p * p) + lead)


# ---------------------------------------------------------------- one unit of a step


@always_inline
def ns_rows_unit[STEP: Int](j: Int, g_count: Int, family: Int, y: WP, x: WP, off: WP, p: Int, starts: SP, beta: WP,
                            w: WP, weighted: Bool, nest: WP, levels: Int, scaled: WP, parts: WP):
    """Row j of NS_START, NS_ROWS or NS_PAIRS."""
    comptime if STEP == NS_START:
        gee_start_row_w(family, y, x, off, p, beta, j, scaled, j * (p + 1))
    elif STEP == NS_ROWS:
        gee_scaled_row_w(family, y, x, off, p, beta, j, scaled, j * (p + 1))
    else:
        ns_pair_row(j, g_count, p, starts, w, weighted, nest, levels, scaled, parts)


@always_inline
def ns_groups_unit[STEP: Int](unit: Int, base: Int, slots: Int, k0: Int, halved: Int, meat: Bool, groups: Int,
                              leaves: Int, p: Int, levels: Int, weighted: Bool, w: WP, nest: WP, starts: SP, dep: WP,
                              tab: SP, scaled: WP, ws: WP, status: SP, flag: SP, parts: WP):
    """Unit `unit` of a step of the groups (NS_CLEAR and after it)."""
    comptime if STEP == NS_CLEAR:
        ns_clear(unit, leaves, p * p + p + (p * p if meat else 0), status, parts)
    elif STEP == NS_FILL:
        ns_fill(unit, base, slots, groups, p, levels, weighted, halved, w, nest, starts, dep, tab, scaled, ws, status, flag)
    elif STEP == NS_LEFT:
        ns_left(unit, base, slots, groups, k0, starts, tab, ws, status)
    elif STEP == NS_DIAGONAL:
        ns_diagonal(unit, base, groups, k0, starts, tab, ws, status)
    elif STEP == NS_BELOW:
        ns_below(unit, base, slots, groups, k0, starts, tab, ws, status)
    elif STEP == NS_SETTLE:
        ns_settle(unit, base, status, flag)
    elif STEP == NS_SUMS:
        ns_sum(unit, base, groups, p, weighted, starts, tab, ws)
    elif STEP == NS_BIAS:
        # (a fit without case weights: `w` holds the fit's B, GeeColumn.hold_total)
        ns_bias(unit, base, slots, groups, p, starts, tab, w, ws, parts)
    else:
        ns_fold(unit, base, slots, groups, p, weighted, meat, starts, tab, ws, parts)
