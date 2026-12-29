# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MIXEDGLM'S LAPLACE TERMS WITH LONG GROUPS (lane w1005a, 2026-12-28): the search for every group's mode, the groups side by
side, each sum over a group's rows made a block a thread (mixedmodels/blocks_words.mojo THE FOLD). The units of a step, over
the host's cores and as kernels; mixedmodels/glmm_blocks.mojo has the schedule both columns run. What a group does with its
sums is mixedmodels/glmm_words.mojo's (THE STEPS OF A GROUP'S SEARCH), which searches a short group in one thread.

A group is trying a point (GC_TRY), has moved and wants a direction (GC_NEWTON), or is at its mode (GC_DONE); a step passes
over the groups that are not where it applies, so each group makes the steps it would make alone.

THE WORDS. state: a group's u, d and trial point (q each), then h at u, the step's length, its code and its tries. slopes: a
row's mu - y and variance at its group's u. sums: the partials of the step's blocks, one after another; a group's sum is in
its first block's place. flags: whether a group is trying, whether one wants a direction.
"""
from core.d64_words import D64_ZERO, D64_ONE, D64_HALF, dadd, dmul
from mixedmodels.gee_words import WP, SP, MMW_LEAF_GROUPS
from mixedmodels.blocks_words import RowBlock, mmw_find, mmw_block_fold_w
from mixedmodels.glmm_words import (
    GLMM_HALVINGS_W, glmm_row_w, glmm_rows_h_w, glmm_penalized_w, glmm_prior_w, glmm_direction_w, glmm_trial_w,
    glmm_accepted_w, glmm_moved_w, glmm_term_w, glmm_slope_w, glmm_info_close_w,
)

#: a group's code
comptime GC_TRY = UInt64(0)
comptime GC_NEWTON = UInt64(1)
comptime GC_DONE = UInt64(2)

#: the steps. Of the rows:
comptime GL_ROW = 0  # a row: X beta and its row of Z L
comptime GL_SLOPE = 1  # a row: mu - y and the variance
#: of the blocks:
comptime GL_H = 2  # a block: its rows' part of h at the trial point
comptime GL_GRAD = 3  # an element of a block's part of g and H
comptime GL_INFO = 4  # an element of a block's L'Z'WZL, L'Z'WX and X'WX
comptime GL_FOLD = 5  # an element of a group's sums: its blocks
#: of the groups:
comptime GL_OPEN = 6  # a group: u = 0, to be tried
comptime GL_START = 7  # a group: h at 0
comptime GL_DIRECTION = 8  # a group: Newton's direction and the first trial point
comptime GL_ACCEPT = 9  # a group: the trial point taken, or half the step
comptime GL_TERM = 10  # a group: its mode and its Laplace term
comptime GL_TERM_LEAF = 11  # a leaf: its groups' terms, ascending
comptime GL_INFO_LEAF = 12  # a leaf: its groups' information, ascending


@always_inline
def glb_state_width(q: Int) -> Int:
    return 3 * q + 4


@always_inline
def glb_grad_width(q: Int) -> Int:
    """g (q), then H (q x q, its lower triangle)."""
    return q + q * q


@always_inline
def glb_info_width(p: Int, q: Int) -> Int:
    """L'Z'WZL (q x q, its lower triangle), L'Z'WX (q x p), X'WX (p x p, its upper triangle)."""
    return q * q + q * p + p * p


@always_inline
def _h_at(q: Int) -> Int:
    return 3 * q


@always_inline
def _step_at(q: Int) -> Int:
    return 3 * q + 1


@always_inline
def _code_at(q: Int) -> Int:
    return 3 * q + 2


@always_inline
def _tries_at(q: Int) -> Int:
    return 3 * q + 3


@always_inline
def _wants(state: WP, g: Int, q: Int, code: UInt64) -> Bool:
    return state[unsafe_offset=g * glb_state_width(q) + _code_at(q)] == code


# ---------------------------------------------------------------- the rows and the blocks


@always_inline
def glb_slope_row(j: Int, g: Int, every: Bool, family: Int, q: Int, y: WP, xb: WP, zl: WP, state: WP, slopes: WP):
    """GL_SLOPE of row j, which is group g's, for the groups that want a direction, or `every` one: a device thread's unit."""
    if every or _wants(state, g, q, GC_NEWTON):
        _slope_put(j, family, q, y, xb, zl, state, g * glb_state_width(q), slopes)


@always_inline
def _slope_put(j: Int, family: Int, q: Int, y: WP, xb: WP, zl: WP, state: WP, at: Int, slopes: WP):
    """Row j's two words of `slopes`, u at state[at]."""
    var v = D64_ZERO
    slopes[unsafe_offset=2 * j] = glmm_slope_w(family, y, xb, zl, q, j, state, at, v)
    slopes[unsafe_offset=2 * j + 1] = v


@always_inline
def glb_slope_rows(j0: Int, j1: Int, every: Bool, family: Int, groups: Int, q: Int, y: WP, starts: SP, xb: WP, zl: WP,
                   state: WP, slopes: WP):
    """`glb_slope_row` of the rows j0 .. j1 - 1, their first group found once and the others in turn: a host task's rows."""
    var g = mmw_find(starts, 0, groups, j0)
    var j = j0
    while j < j1:  # the groups that hold them, ascending
        var end = min(Int(starts[unsafe_offset=g + 1]), j1)
        if every or _wants(state, g, q, GC_NEWTON):
            for i in range(j, end):  # the group's rows
                _slope_put(i, family, q, y, xb, zl, state, g * glb_state_width(q), slopes)
        j = end
        g += 1


@always_inline
def glb_h_block(unit: Int, family: Int, groups: Int, q: Int, y: WP, starts: SP, cut: SP, xb: WP, zl: WP, state: WP,
                sums: WP, flags: SP):
    """GL_H, for the groups that are trying a point. The first unit also clears the flags of this try."""
    if unit == 0:
        flags[unsafe_offset=0] = 0
        flags[unsafe_offset=1] = 0
    var b = RowBlock(unit, 0, groups, starts, cut)
    if _wants(state, b.g, q, GC_TRY):
        sums[unsafe_offset=unit] = glmm_rows_h_w(family, y, xb, zl, q, b.j0, b.j1, state,
                                                 b.g * glb_state_width(q) + 2 * q)


@always_inline
def glb_grad_element(unit: Int, every: Bool, groups: Int, q: Int, starts: SP, cut: SP, zl: WP, slopes: WP, state: WP,
                     sums: WP):
    """GL_GRAD: element unit % width of block unit // width's sum of (mu - y) z~ or of w z~ z~' (z~ a row of Z L)."""
    var width = glb_grad_width(q)
    var e = unit % width
    var a = e if e < q else (e - q) // q
    var c = 0 if e < q else (e - q) % q
    if c > a:
        return
    var b = RowBlock(unit // width, 0, groups, starts, cut)
    if not (every or _wants(state, b.g, q, GC_NEWTON)):
        return
    var s = D64_ZERO
    if e < q:
        for j in range(b.j0, b.j1):  # the block's rows, in order
            s = dadd(s, dmul(slopes[unsafe_offset=2 * j], zl[unsafe_offset=j * q + a]))
    else:
        for j in range(b.j0, b.j1):  # the block's rows, in order
            s = dadd(s, dmul(dmul(slopes[unsafe_offset=2 * j + 1], zl[unsafe_offset=j * q + a]), zl[unsafe_offset=j * q + c]))
    sums[unsafe_offset=unit] = s


@always_inline
def glb_grad_block(unit: Int, every: Bool, groups: Int, q: Int, starts: SP, cut: SP, zl: WP, slopes: WP, state: WP,
                   sums: WP):
    """All of `glb_grad_element`'s elements of block `unit`, each the same chain of the same terms: a host task's unit, whose
    one thread reads a row once."""
    var b = RowBlock(unit, 0, groups, starts, cut)
    if not (every or _wants(state, b.g, q, GC_NEWTON)):
        return
    var at = unit * glb_grad_width(q)
    for k in range(glb_grad_width(q)):  # small-loop(the partial's words)
        sums[unsafe_offset=at + k] = D64_ZERO
    for j in range(b.j0, b.j1):  # the block's rows, in order
        var e = slopes[unsafe_offset=2 * j]
        var v = slopes[unsafe_offset=2 * j + 1]
        for a in range(q):  # small-loop
            var za = zl[unsafe_offset=j * q + a]
            sums[unsafe_offset=at + a] = dadd(sums[unsafe_offset=at + a], dmul(e, za))
            var vza = dmul(v, za)
            var line = at + q + a * q
            for c in range(a + 1):  # small-loop(the lower triangle)
                sums[unsafe_offset=line + c] = dadd(sums[unsafe_offset=line + c], dmul(vza, zl[unsafe_offset=j * q + c]))


@always_inline
def glb_info_element(unit: Int, base: Int, count: Int, p: Int, q: Int, x: WP, starts: SP, cut: SP, zl: WP, slopes: WP,
                     sums: WP):
    """GL_INFO: element unit % width of a block's sums w z~ z~', w z~ x' and w x x' at the modes."""
    var width = glb_info_width(p, q)
    var e = unit % width
    var b = RowBlock(Int(cut[unsafe_offset=base]) + unit // width, base, count, starts, cut)
    var s = D64_ZERO
    if e < q * q:
        var a = e // q
        var c = e % q
        if c > a:
            return
        for j in range(b.j0, b.j1):  # the block's rows, in order
            s = dadd(s, dmul(dmul(slopes[unsafe_offset=2 * j + 1], zl[unsafe_offset=j * q + a]), zl[unsafe_offset=j * q + c]))
    elif e < q * q + q * p:
        var a = (e - q * q) // p
        var c = (e - q * q) % p
        for j in range(b.j0, b.j1):  # the block's rows, in order
            s = dadd(s, dmul(dmul(slopes[unsafe_offset=2 * j + 1], zl[unsafe_offset=j * q + a]), x[unsafe_offset=j * p + c]))
    else:
        var a = (e - q * q - q * p) // p
        var c = (e - q * q - q * p) % p
        if c < a:
            return
        for j in range(b.j0, b.j1):  # the block's rows, in order
            s = dadd(s, dmul(dmul(slopes[unsafe_offset=2 * j + 1], x[unsafe_offset=j * p + a]), x[unsafe_offset=j * p + c]))
    sums[unsafe_offset=unit] = s


# ---------------------------------------------------------------- the groups


@always_inline
def glb_open(g: Int, q: Int, state: WP):
    var at = g * glb_state_width(q)
    for k in range(glb_state_width(q)):  # small-loop(the group's words)
        state[unsafe_offset=at + k] = D64_ZERO
    state[unsafe_offset=at + _code_at(q)] = GC_TRY


@always_inline
def glb_start(g: Int, q: Int, cut: SP, state: WP, sums: WP):
    """The trial point was 0: its h, and the search begins."""
    var at = g * glb_state_width(q)
    state[unsafe_offset=at + _h_at(q)] = glmm_penalized_w(sums[unsafe_offset=Int(cut[unsafe_offset=g])], q, state, at)
    state[unsafe_offset=at + _code_at(q)] = GC_NEWTON


@always_inline
def glb_direction(g: Int, q: Int, cut: SP, state: WP, sums: WP):
    if not _wants(state, g, q, GC_NEWTON):
        return
    var at = g * glb_state_width(q)
    var gat = Int(cut[unsafe_offset=g]) * glb_grad_width(q)
    glmm_prior_w(q, state, at, sums, gat, gat + q)
    if not glmm_direction_w(q, sums, gat, gat + q, state, at + q):
        state[unsafe_offset=at + _code_at(q)] = GC_DONE
        return
    glmm_trial_w(q, state, at, at + q, D64_ONE, at + 2 * q)
    state[unsafe_offset=at + _step_at(q)] = D64_ONE
    state[unsafe_offset=at + _tries_at(q)] = 0
    state[unsafe_offset=at + _code_at(q)] = GC_TRY


@always_inline
def glb_accept(g: Int, q: Int, cut: SP, state: WP, sums: WP, flags: SP):
    """The trial point taken when h is no larger there, else half the step, GLMM_HALVINGS_W times; then the flags of every
    group that goes on."""
    var at = g * glb_state_width(q)
    if _wants(state, g, q, GC_TRY):
        var h = glmm_penalized_w(sums[unsafe_offset=Int(cut[unsafe_offset=g])], q, state, at + 2 * q)
        if glmm_accepted_w(h, state[unsafe_offset=at + _h_at(q)]):
            state[unsafe_offset=at + _h_at(q)] = h
            state[unsafe_offset=at + _code_at(q)] = GC_NEWTON if glmm_moved_w(q, state, at + 2 * q, at) else GC_DONE
        elif state[unsafe_offset=at + _tries_at(q)] == UInt64(GLMM_HALVINGS_W):
            state[unsafe_offset=at + _code_at(q)] = GC_DONE
        else:
            var step = dmul(D64_HALF, state[unsafe_offset=at + _step_at(q)])
            state[unsafe_offset=at + _step_at(q)] = step
            state[unsafe_offset=at + _tries_at(q)] = state[unsafe_offset=at + _tries_at(q)] + 1
            glmm_trial_w(q, state, at, at + q, step, at + 2 * q)
    if _wants(state, g, q, GC_TRY):
        flags[unsafe_offset=0] = 1
    elif _wants(state, g, q, GC_NEWTON):
        flags[unsafe_offset=1] = 1


@always_inline
def glb_term(g: Int, q: Int, cut: SP, state: WP, sums: WP, modes: WP):
    """GL_TERM: the term goes where the step's length was."""
    var at = g * glb_state_width(q)
    var gat = Int(cut[unsafe_offset=g]) * glb_grad_width(q)
    glmm_prior_w(q, state, at, sums, gat, gat + q)
    for a in range(q):  # small-loop
        modes[unsafe_offset=g * q + a] = state[unsafe_offset=at + a]
    state[unsafe_offset=at + _step_at(q)] = glmm_term_w(q, sums, gat + q, state[unsafe_offset=at + _h_at(q)])


@always_inline
def glb_term_leaf(leaf: Int, groups: Int, q: Int, state: WP, parts: WP):
    var s = D64_ZERO
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, groups)):  # small-loop(the leaf's groups)
        s = dadd(s, state[unsafe_offset=g * glb_state_width(q) + _step_at(q)])
    parts[unsafe_offset=leaf] = s


@always_inline
def glb_info_leaf(unit: Int, base: Int, count: Int, p: Int, q: Int, cut: SP, sums: WP, parts: WP):
    """GL_INFO_LEAF: leaf base // MMW_LEAF_GROUPS + unit (a batch begins at a leaf): zeroed, then its groups' X'WX - D'D."""
    var leaf = base // MMW_LEAF_GROUPS + unit
    var to = leaf * p * p
    for k in range(p * p):  # small-loop
        parts[unsafe_offset=to + k] = D64_ZERO
    var before = Int(cut[unsafe_offset=base])
    for g in range(leaf * MMW_LEAF_GROUPS, min((leaf + 1) * MMW_LEAF_GROUPS, base + count)):  # small-loop(the leaf's groups)
        var at = (Int(cut[unsafe_offset=g]) - before) * glb_info_width(p, q)
        var xat = at + q * q + q * p
        for a in range(p):  # small-loop
            for c in range(a, p):  # small-loop
                var v = sums[unsafe_offset=xat + a * p + c]
                parts[unsafe_offset=to + a * p + c] = dadd(parts[unsafe_offset=to + a * p + c], v)
                if c != a:
                    parts[unsafe_offset=to + c * p + a] = dadd(parts[unsafe_offset=to + c * p + a], v)
        glmm_info_close_w(p, q, sums, at, at + q * q, parts, to)


# ---------------------------------------------------------------- one unit of a step


@always_inline
def glb_unit[STEP: Int](unit: Int, base: Int, count: Int, width: Int, every: Bool, family: Int, groups: Int, p: Int, q: Int,
                        y: WP, x: WP, z: WP, starts: SP, cut: SP, point: WP, lw: WP, xb: WP, zl: WP, modes: WP, slopes: WP,
                        state: WP, sums: WP, flags: SP, parts: WP):
    """Unit `unit` of STEP; `base` and `count` the batch's groups (GL_INFO, GL_INFO_LEAF, GL_FOLD), `width` the words of a
    block's partial (GL_FOLD), `every` whether the groups at their modes take part too (GL_GRAD). GL_SLOPE is not one of its
    steps: a row's group is `glb_slope_rows`'s in turn on the host, read from the rows' codes on a device (`glb_slope_row`)."""
    comptime assert STEP != GL_SLOPE, "GL_SLOPE is glb_slope_row's and glb_slope_rows'"
    comptime if STEP == GL_ROW:
        glmm_row_w(unit, x, z, p, q, point, lw, xb, zl)
    elif STEP == GL_H:
        glb_h_block(unit, family, groups, q, y, starts, cut, xb, zl, state, sums, flags)
    elif STEP == GL_GRAD:
        glb_grad_element(unit, every, groups, q, starts, cut, zl, slopes, state, sums)
    elif STEP == GL_INFO:
        glb_info_element(unit, base, count, p, q, x, starts, cut, zl, slopes, sums)
    elif STEP == GL_FOLD:
        mmw_block_fold_w(unit, base, width, cut, sums)
    elif STEP == GL_OPEN:
        glb_open(unit, q, state)
    elif STEP == GL_START:
        glb_start(unit, q, cut, state, sums)
    elif STEP == GL_DIRECTION:
        glb_direction(unit, q, cut, state, sums)
    elif STEP == GL_ACCEPT:
        glb_accept(unit, q, cut, state, sums, flags)
    elif STEP == GL_TERM:
        glb_term(unit, q, cut, state, sums, modes)
    elif STEP == GL_TERM_LEAF:
        glb_term_leaf(unit, groups, q, state, parts)
    else:
        glb_info_leaf(unit, base, count, p, q, cut, sums, parts)
