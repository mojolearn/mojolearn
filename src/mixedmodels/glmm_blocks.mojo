# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedGLM with long groups: the schedule both columns run (lane w1005a, 2026-12-28). The units are
mixedmodels/glmm_blocks_words.mojo's; mixedmodels/glmm.mojo holds the host column, mixedmodels/glmm_device.mojo the device's,
and both ask `glmm_rows_long` whether a fit runs here or a leaf of groups a thread.

ONE EVALUATION. The rows' X beta and Z L; h at u = 0; then Newton steps, every group that has not stopped side by side: the
rows' slopes, g and H, the directions, and trial points until each group has taken one or given up. The driver reads two
words a trial (whether a group still tries, whether one goes on), in one transfer, which is the only read of a trial and of the
step it ends: which launches come next depends on both. The pinned rules are mixedmodels/glmm.mojo THE INNER SEARCH's,
a group at a time, so a group's steps do not depend on the others'.
"""
from mixedmodels.gee_words import MMW_LEAF_GROUPS
from mixedmodels.gee_nested import GeeStep
from mixedmodels.blocks import BlockPlan, mm_rows_long
from mixedmodels.glmm_words import GLMM_INNER_STEPS_W, GLMM_HALVINGS_W
from mixedmodels.glmm_blocks_words import (
    glb_grad_width, glb_info_width, GL_ROW, GL_SLOPE, GL_H, GL_GRAD, GL_INFO, GL_FOLD, GL_OPEN, GL_START, GL_DIRECTION,
    GL_ACCEPT, GL_TERM, GL_TERM_LEAF, GL_INFO_LEAF,
)

#: what `GlmmColumn.going` answers, together
comptime GLMM_TRYING = 1
comptime GLMM_STEPPING = 2


def glmm_rows_long(starts: List[Int], most: Int, q: Int) -> Bool:
    """Whether a fit's rows are summed a block a thread (mixedmodels/blocks.mojo THE RULE). A row costs an evaluation a mean,
    a variance, a likelihood term (some 120 operations) and 2 q q products and sums a Newton step, of which a search takes
    about eight."""
    return mm_rows_long(starts, most, 8 * (120 + 2 * q * q))


struct GlmmShape(ImplicitlyCopyable, Movable):
    """The sizes the schedule reads: rows, coefficients, random effects, groups, blocks, the blocks of the largest group, the
    rows of the longest block."""
    var n: Int
    var p: Int
    var q: Int
    var groups: Int
    var blocks: Int
    var most: Int
    var rows: Int

    def __init__(out self, plan: BlockPlan, n: Int, p: Int, q: Int):
        self.n = n
        self.p = p
        self.q = q
        self.groups = plan.groups
        self.blocks = plan.blocks()
        self.most = plan.most
        self.rows = plan.rows


trait GlmmColumn:
    """A column's launches of one fit's evaluations."""

    def run[STEP: Int](mut self, step: GeeStep) raises:
        """The units of STEP (mixedmodels/glmm_blocks_words.mojo GL_*), each on its own; a step sees the one before it."""
        ...

    def going(mut self) raises -> Int:
        """After GL_ACCEPT: GLMM_TRYING when a group tries another point, GLMM_STEPPING when one wants a direction."""
        ...


def glmm_sums_words(plan: BlockPlan, q: Int) -> Int:
    """The words of `sums`: the information's largest batch, or every block's part of g and H."""
    return max(plan.words, plan.blocks() * glb_grad_width(q))


def _heights[C: GlmmColumn](mut column: C, s: GlmmShape) raises:
    """h's rows at every group's trial point."""
    column.run[GL_H](GeeStep(s.blocks, s.rows * (2 * s.q + 60), 0, s.groups))
    if s.most > 1:
        column.run[GL_FOLD](GeeStep(s.groups, s.most, 0, s.groups, width=1))


def _slopes[C: GlmmColumn](mut column: C, s: GlmmShape, every: Bool) raises:
    """g's and H's rows at u, for the groups that want a direction or for `every` one."""
    var width = glb_grad_width(s.q)
    column.run[GL_SLOPE](GeeStep(s.n, 2 * s.q + 60, 0, s.groups, meat=every))
    column.run[GL_GRAD](GeeStep(s.blocks * width, 3 * s.rows, 0, s.groups, meat=every))
    if s.most > 1:
        column.run[GL_FOLD](GeeStep(s.groups * width, s.most, 0, s.groups, width=width))


def glmm_search[C: GlmmColumn](mut column: C, s: GlmmShape) raises:
    """The leaves' sums of the groups' Laplace terms, and the modes (module note, ONE EVALUATION)."""
    var q = s.q
    column.run[GL_ROW](GeeStep(s.n, 2 * (s.p + q * q)))
    column.run[GL_OPEN](GeeStep(s.groups, 3 * q + 4))
    _heights(column, s)
    column.run[GL_START](GeeStep(s.groups, 2 * q + 2))
    for _ in range(GLMM_INNER_STEPS_W):  # driver-loop: the pinned Newton steps (each reads the last)
        _slopes(column, s, False)
        column.run[GL_DIRECTION](GeeStep(s.groups, q * q * q + 4 * q * q + 8 * q))
        var going = 0
        for _ in range(GLMM_HALVINGS_W + 1):  # driver-loop: step 1, then at most the pinned halvings
            _heights(column, s)
            column.run[GL_ACCEPT](GeeStep(s.groups, 8 * q))
            going = column.going()
            if going & GLMM_TRYING == 0:
                break
        if going & GLMM_STEPPING == 0:
            break
    _slopes(column, s, True)
    column.run[GL_TERM](GeeStep(s.groups, q * q * q + 40 * q))
    column.run[GL_TERM_LEAF](GeeStep((s.groups + MMW_LEAF_GROUPS - 1) // MMW_LEAF_GROUPS, MMW_LEAF_GROUPS))


def glmm_information[C: GlmmColumn](mut column: C, s: GlmmShape, batches: List[Int], cut: List[Int]) raises:
    """The leaves' information of beta at the modes of the last evaluation, whose slopes are there."""
    var width = glb_info_width(s.p, s.q)
    for b in range(len(batches) - 1):  # driver-loop: over the batches of groups (the workspace's budget)
        var base = batches[b]
        var count = batches[b + 1] - base
        var blocks = cut[base + count] - cut[base]
        column.run[GL_INFO](GeeStep(blocks * width, 3 * s.rows, base, count))
        if blocks > count:
            column.run[GL_FOLD](GeeStep(count * width, s.most, base, count, width=width))
        column.run[GL_INFO_LEAF](GeeStep((count + MMW_LEAF_GROUPS - 1) // MMW_LEAF_GROUPS,
                                         MMW_LEAF_GROUPS * (s.q * s.q * (s.q + s.p) + s.p * s.p * (s.q + 1)), base, count))
