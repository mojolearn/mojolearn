# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE's nested working correlation: the batches of its groups and the schedule both columns run (lane w1005, 2026-12-28).
The arithmetic of a unit is mixedmodels/gee_nested_words.mojo's; mixedmodels/gee_general.mojo holds the fit's loop and the
host column, mixedmodels/gee_general_device.mojo the device column.

A BATCH is a run of consecutive groups whose workspaces fit the column's budget together: the groups of a batch are
factored side by side, a panel of NS_PANEL columns at a time, and a group larger than the budget is a batch of its own.
Neither the budget nor the batches move a bit: every element has one order of its own (the words file's THE FACTOR), and
the leaves take their groups in ascending order whatever the batch that brings them.

THE COST of a step's unit is stated with the step (float64 operations, about): the host takes its tasks from it, the
device the length of a launch.

THE PROJECTIONS (statsmodels' `covariance_matrix_solve`). A correlation without a factor (a pivot that is not above 0) is
projected on a correlation matrix whose eigenvalues are at least 0.01, a threshold doubled at each further try, by the
structure's cov_nearest_method (mixedmodels/gee_project_words.mojo), and tried again: NS_TRIES tries, then the identity.
The driver reads one word a try, and the groups that have a factor sit the next try out, so a batch whose groups all have
one reads one word and has no projection's workspace. The fit warns in statsmodels' words
(core/member_notice_code_gee_projection.mojo).
"""
from mixedmodels.gee_words import MMW_LEAF_GROUPS
from mixedmodels.gee_nested_words import (
    ns_extra, ns_group_words, NS_PANEL, NS_TRIES, NS_PAIRS, NS_CLEAR, NS_FILL, NS_LEFT, NS_DIAGONAL, NS_BELOW,
    NS_SETTLE, NS_SUMS, NS_FOLD,
)
from mixedmodels.gee_project_words import (
    NP_SWEEPS, NP_TURNS_A_ROW, NP_LOAD, NP_START, NP_QUIET, NP_TURNS, NP_ACROSS, NP_DOWN, NP_RAISE, NP_JUDGE, NP_ROOTS,
    NP_UNIT, NP_OPEN, NP_BACK, NP_IDENTITY,
)


struct GeeStep(ImplicitlyCopyable, Movable):
    """The units first .. units - 1 of a step, the cost of one, and what the step reads: the batch's first group (Nested:
    slot) and how many it has, the panel's first column, the tries before this one (a projection), whether u u' is wanted (a
    projection: whether it is the 'nearest'), the words of a partial."""
    var units: Int
    var cost: Int
    var base: Int
    var slots: Int
    var first: Int
    var k0: Int
    var tries: Int
    var meat: Bool
    var width: Int

    @always_inline
    def __init__(out self, units: Int, cost: Int, base: Int = 0, slots: Int = 0, first: Int = 0, k0: Int = 0,
                 tries: Int = 0, meat: Bool = False, width: Int = 0):
        self.units = units
        self.cost = cost
        self.base = base
        self.slots = slots
        self.first = first
        self.k0 = k0
        self.tries = tries
        self.meat = meat
        self.width = width


trait GeeColumn:
    """A column's launches of one general GEE fit (mixedmodels/gee_general.mojo `gee_general_fit` calls them); its state
    words are read by the driver after a step."""

    def blocks[STEP: Int](mut self, step: GeeStep) raises:
        """The units of STEP (mixedmodels/gee_general_words.mojo GB_*), each on its own; a step sees the one before it."""
        ...

    def nested[STEP: Int](mut self, step: GeeStep) raises:
        """The units of STEP (mixedmodels/gee_nested_words.mojo NS_*), each on its own; a step sees the one before it."""
        ...

    def project[STEP: Int](mut self, step: GeeStep) raises:
        """The units of STEP (mixedmodels/gee_project_words.mojo NP_*), each on its own; a step sees the one before it."""
        ...

    def unfactored(mut self) raises -> Bool:
        """The flag's word: whether the last NS_SETTLE left a group without a factor (a projection: whether a sweep turned a
        pair, or a group takes another turn)."""
        ...

    def fold_residuals(mut self) raises:
        """The partials of the residual sums (Nested: a row's, else a leaf's) into the first, by the fixed tree."""
        ...

    def fold_leaves(mut self, width: Int) raises:
        """The leaves' partials of B, u and u u' into leaf 0, by the fixed tree."""
        ...

    def parameters(mut self) raises:
        """The working correlation's parameters from the residual sums."""
        ...

    def step(mut self) raises -> List[Float64]:
        """One scoring step; the state words (GEE_ST_*)."""
        ...

    def finish(mut self) raises -> List[Float64]:
        """The covariances, the rows' means and residuals, all outputs into the call's buffers; the state words."""
        ...

    def hold_total(mut self) raises:
        """Leaf 0's B, and a constraint's basis, kept where the case weights are, of which such a fit has none: what the
        bias-reduced terms read (`gee_bias_held`)."""
        ...

    def finish_bias(mut self) raises:
        """The bias-reduced covariance, from leaf 0's sum of its terms, into the call's buffer."""
        ...


struct NestedPlan(Copyable, Movable):
    """The batches and the table of the words file, made once per fit from the group layout (integers only)."""
    var n: Int
    var most: Int  # the rows of the largest group
    var groups: Int
    var leaves: Int
    var p: Int
    var levels: Int
    var weighted: Bool
    var tab: List[Int]
    var sizes: List[Int]  # a slot's rows
    var batches: List[Int]  # the first slot of each batch, and the end
    var words: Int  # the workspace of the largest batch
    var nearest: Bool  # cov_nearest_method='nearest'

    def __init__(out self):
        """No nested correlation: nothing to plan."""
        self.nearest = False
        self.n = 0
        self.most = 0
        self.groups = 0
        self.leaves = 0
        self.p = 0
        self.levels = 0
        self.weighted = False
        self.tab = List[Int]()
        self.sizes = List[Int]()
        self.batches = List[Int]()
        self.words = 0

    def __init__(out self, starts: List[Int], most: Int, leaves: Int, p: Int, levels: Int, weighted: Bool, budget: Int,
                 nearest: Bool):
        var groups = len(starts) - 1
        self.nearest = nearest
        self.n = starts[groups]
        self.most = most
        self.groups = groups
        self.leaves = leaves
        self.p = p
        self.levels = levels
        self.weighted = weighted
        self.tab = List[Int](length=3 * groups + 1, fill=0)
        self.sizes = List[Int](length=groups, fill=0)
        self.batches = List[Int]()
        self.batches.append(0)
        self.words = 0
        var words = 0
        for g in range(groups):  # serial by nature (a prefix that starts again where a batch is full; integers)
            var own = ns_group_words(starts[g + 1] - starts[g], p, weighted)
            if words > 0 and words + own > budget:
                self.batches.append(g)
                words = 0
            self.tab[2 * groups + 1 + g] = words
            words += own
            self.words = max(self.words, words)
        self.batches.append(groups)
        for b in range(len(self.batches) - 1):  # small-loop(the batches)
            var base = self.batches[b]
            var end = self.batches[b + 1]
            self._order(starts, base, end)
        for q in range(groups):  # serial by nature (an inclusive prefix; integers)
            self.tab[groups + q + 1] = self.tab[groups + q] + self.sizes[q] + ns_extra(p, weighted)

    def _order(mut self, starts: List[Int], base: Int, end: Int):
        """The slots of one batch: its groups by their rows, the most first, a tie by the group's number (a stable
        placement; integers)."""
        var most = 0
        for g in range(base, end):  # the batch's groups
            most = max(most, starts[g + 1] - starts[g])
        var places = List[Int](length=most + 2, fill=0)
        for g in range(base, end):  # the batch's groups
            places[most - (starts[g + 1] - starts[g]) + 1] += 1
        for k in range(most + 1):  # small-loop(the sizes)
            places[k + 1] += places[k]
        for g in range(base, end):  # the batch's groups
            var m = starts[g + 1] - starts[g]
            var q = base + places[most - m]
            places[most - m] += 1
            self.tab[q] = g
            self.sizes[q] = m

    def rows(self, base: Int, slots: Int) -> Int:
        """The rows of the blocks of `slots` slots from `base`."""
        return self.tab[self.groups + base + slots] - self.tab[self.groups + base]


def nested_residuals[C: GeeColumn](mut column: C, plan: NestedPlan) raises:
    """The residual sums into row 0, from the scaled rows. A row's cost is that of the largest group's last one."""
    column.nested[NS_PAIRS](GeeStep(plan.n, 2 * plan.most * (plan.levels + 1)))
    column.fold_residuals()


def nested_moments[C: GeeColumn, LAST: Int = NS_FOLD](mut column: C, plan: NestedPlan, meat: Bool,
                                                      free: Int = 0) raises -> Int:
    """sum B, sum u and, when `meat`, sum u u' into leaf 0, from the scaled rows (`LAST` NS_BIAS: the bias-reduced terms
    at the place of u u', `meat` True, `free` the constraint's free directions). Returns what the correlations took, from
    the words the tries read anyway: 0 a factor each, 1 a projection somewhere, 2 the identity somewhere."""
    var taken = 0
    var p = plan.p
    var cells = p * (p + 1)
    var width = p * p + p + (p * p if meat else 0)
    column.nested[NS_CLEAR](GeeStep(plan.groups, width, meat=meat))
    for b in range(len(plan.batches) - 1):  # driver-loop: over the batches of groups (the workspace's budget)
        var base = plan.batches[b]
        var slots = plan.batches[b + 1] - base
        var most = plan.sizes[base]
        var rows = plan.rows(base, slots)
        var fill = most * (plan.levels + 1)
        var left = True
        for tries in range(NS_TRIES):  # driver-loop: over the tries (each reads the last one's verdict)
            column.nested[NS_FILL](GeeStep(rows, fill, base, slots))
            if tries > 0:
                column.project[NP_BACK](GeeStep(rows, most, base, slots))
            _factor(column, plan, base, slots, most)
            column.nested[NS_SETTLE](GeeStep(slots, 1, base, slots))
            left = column.unfactored()
            if not left:
                break
            taken = max(taken, 1)
            if tries + 1 < NS_TRIES:
                _project(column, plan, base, slots, most, tries)
        if left:  # the identity: the right sides as they are
            taken = 2
            column.nested[NS_FILL](GeeStep(rows, fill, base, slots))
            column.project[NP_IDENTITY](GeeStep(rows, most, base, slots))
        column.nested[NS_SUMS](GeeStep(slots * cells, 2 * most, base, slots))
        var leaves = (base + slots - 1) // MMW_LEAF_GROUPS - base // MMW_LEAF_GROUPS + 1
        column.nested[LAST](GeeStep(leaves, MMW_LEAF_GROUPS * width, base, slots, k0=free, meat=meat))
    column.fold_leaves(width)
    return taken


def _project[C: GeeColumn](mut column: C, plan: NestedPlan, base: Int, slots: Int, most: Int, tries: Int) raises:
    """The correlations of the groups of a batch without a factor, projected for the next try
    (mixedmodels/gee_project_words.mojo)."""
    var rows = plan.rows(base, slots)
    var nearest = plan.nearest
    column.project[NP_LOAD](GeeStep(rows, most * (plan.levels + 1), base, slots, tries=tries, meat=nearest))
    for turn in range(NP_TURNS_A_ROW * most if nearest else 1):  # driver-loop: over Higham's turns (each reads the last)
        column.project[NP_START](GeeStep(rows, 2 * most, base, slots, meat=nearest))
        for _ in range(NP_SWEEPS):  # driver-loop: over the sweeps (each reads the last)
            column.project[NP_QUIET](GeeStep(1, 1))
            for round in range(most + most % 2 - 1):  # driver-loop: over a sweep's rounds of disjoint pairs
                column.project[NP_TURNS](GeeStep(rows, 32, base, slots, k0=round))
                column.project[NP_ACROSS](GeeStep(rows, 6 * most, base, slots, k0=round))
                column.project[NP_DOWN](GeeStep(rows, 3 * most, base, slots, k0=round))
            if not column.unfactored():
                break
        column.project[NP_RAISE](GeeStep(rows * most, 4 * most, base, slots, k0=most, tries=tries, meat=nearest))
        if nearest:
            column.project[NP_QUIET](GeeStep(1, 1))
            column.project[NP_JUDGE](GeeStep(slots, 1, base, slots, k0=turn))
            if not column.unfactored():
                break
    if nearest:
        column.project[NP_OPEN](GeeStep(slots, 1, base, slots))
    else:
        column.project[NP_ROOTS](GeeStep(rows, 1, base, slots))
        column.project[NP_UNIT](GeeStep(rows, 2 * most, base, slots))


def _factor[C: GeeColumn](mut column: C, plan: NestedPlan, base: Int, slots: Int, most: Int) raises:
    """One try at the factors of a batch, the panels in order. A panel's launches cover the groups that reach it; where one
    group is left they begin at its first row that the step writes."""
    var active = slots
    for k0 in range(0, most, NS_PANEL):  # driver-loop: over the panels of the largest group's columns
        while plan.sizes[base + active - 1] <= k0:  # driver-loop: over the groups that end before it (the first has `most`)
            active -= 1
        var rows = plan.rows(base, active)
        var alone = active == 1
        if k0 > 0:
            column.nested[NS_LEFT](GeeStep(rows * NS_PANEL, k0, base, active, first=k0 * NS_PANEL if alone else 0, k0=k0))
        column.nested[NS_DIAGONAL](GeeStep(active, NS_PANEL * NS_PANEL * NS_PANEL // 3, base, active, k0=k0))
        column.nested[NS_BELOW](GeeStep(rows, NS_PANEL * NS_PANEL // 2, base, active,
                                           first=min(k0 + NS_PANEL, most) if alone else 0, k0=k0))
