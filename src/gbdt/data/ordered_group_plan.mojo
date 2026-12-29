# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PLAN OF AN ORDERED FIT OVER QUERY GROUPS (lane w1089d, 2026-12-28):
the permutations and the folds of `boosting_type='Ordered'` with a ranking
loss, one body for the device fit (`gbdt/methods/ordered_grouped.mojo`) and
the host column (`gbdt/host/gbdt_oracle_ordered_grouped.mojo`).

GPU-free: nothing here imports `max.gpu`, a `DeviceContext` or a module that
defines a kernel.

THE RULE (CatBoost's GPU Ordered fit over a grouped pool,
`catboost/cuda/methods/dynamic_boosting.h`: `CreateFolds` at `:189-223` takes
every boundary through `NextQueryOffsetForLine`, and each permutation's folds
are built over that permutation's own grouping):

  * A permutation moves WHOLE GROUPS. Permutation `p`'s group order is the
    fit's learn order over the groups (`learn_order_host(n_groups, p, 1,
    random_seed)`, the counter-based order the ungrouped Ordered fit takes
    over its rows); the rows of a group stay together, in their own order.
  * The folds are per permutation, in rows: the geometric boundaries of the
    ungrouped plan (`min_estimation_size`, then `right * fold_len_multiplier`)
    each moved FORWARD to the end of the group it falls in
    (`NextQueryOffsetForLine`: the first row of the group after the one that
    holds the line; the pool's row count past the last group). No fold cuts a
    group, so a group's derivatives never read a row outside the fold.
    Groups of different sizes give the permutations different boundaries.
  * A pool of fewer than four groups is refused in CatBoost's words.

`bounds[p]` holds two row counts a fold, `[estimate right, quality right]`
(every estimate slice starts at row 0 and every quality slice at the
estimate's right), and `group_bounds[p]` the same boundaries as group counts.

The row order is written across the host's cores (a group writes its own
rows); the group sizes' running sums are serial by nature (one add a group,
once per fit).
"""

from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from gbdt.ctrs.ctr_order import learn_order_host

comptime _PlanU32Ptr = MutPointer[UInt32, MutUntrackedOrigin]
comptime _PlanIntPtr = MutPointer[Int, MutUntrackedOrigin]

#: `const ui32 maxFolds = 18` (`dynamic_boosting.h:179`)
comptime ORDERED_GROUP_MAX_FOLDS = 18

def ordered_grouped_ctr_refusal() -> String:
    """The refusal of category statistics under a grouped Ordered fit (both
    columns raise these words)."""
    var words = String("boosting_type='Ordered' with a ranking loss takes numeric and one-hot")
    words += " features: a categorical feature above one_hot_max_size is not carried"
    words += " (its statistics would follow the query permutations); pass"
    words += " boosting_type='Plain' or one_hot_max_size at its number of categories"
    return words^


def ordered_grouped_served_loss(loss: String) -> Bool:
    """Whether the Ordered fit over query groups carries the loss of this
    name (both columns ask this one body)."""
    return loss == String("QueryRMSE")


def ordered_grouped_refusal(loss: String) -> String:
    """The words that refuse a ranking loss the Ordered fit over query groups
    does not carry (both columns raise them)."""
    var words = String("boosting_type='Ordered' with loss_function='")
    words += loss
    words += "' is not implemented here: the Ordered fit over query groups"
    words += " carries 'QueryRMSE'; use boosting_type='Plain'"
    return words^


struct OrderedGroupPlan(Movable):
    """The permutations and folds of one grouped Ordered fit (THE RULE)."""

    #: per permutation: `order[position]` = the original row
    var perms: List[List[UInt32]]
    #: per permutation: the groups' sizes in the permutation's order
    var sizes: List[List[Int]]
    #: the same sizes as the device's words
    var sizes_u32: List[List[UInt32]]
    #: per permutation: two row counts a fold (estimate right, quality right)
    var bounds: List[List[Int]]
    #: per permutation: the same boundaries as counts of groups
    var group_bounds: List[List[Int]]

    def __init__(out self):
        self.perms = List[List[UInt32]]()
        self.sizes = List[List[Int]]()
        self.sizes_u32 = List[List[UInt32]]()
        self.bounds = List[List[Int]]()
        self.group_bounds = List[List[Int]]()

    def fold_count(self, p: Int) -> Int:
        """Permutation `p`'s folds."""
        return len(self.bounds[p]) // 2

    def total(self, p: Int) -> Int:
        """The positions of permutation `p`'s folds laid end to end (each
        fold's `[0, quality right)`)."""
        var total = 0
        for f in range(len(self.bounds[p]) // 2):  # small-loop(the fold plan, a handful)
            total += self.bounds[p][2 * f + 1]
        return total

    def groups_below(self, p: Int, rows: Int) raises -> Int:
        """How many of permutation `p`'s groups lie in its first `rows` rows
        (`rows` one of its fold boundaries, or every row)."""
        ref b = self.bounds[p]
        for k in range(len(b)):  # small-loop(the fold plan's boundaries, a handful)
            if b[k] == rows:
                return self.group_bounds[p][k]
        var all_rows = 0
        if len(b) > 0:
            all_rows = b[len(b) - 1]
        if rows == all_rows:
            return len(self.sizes[p])
        raise Error(
            "ordered group plan: " + String(rows) + " rows is no fold boundary"
            " of permutation " + String(p) + " (an internal bookkeeping fault;"
            " please report it)"
        )


def _int_log2_ceil(v: Int) -> Int:
    """`NCB::IntLog2` (`libs/helpers/math_utils.h:14-16`): the ceiling."""
    var bit = 0
    while (1 << bit) < v:
        bit += 1
    return bit


def _next_group_offset(line: Int, ends: List[Int], n_rows: Int) -> Int:
    """`NextQueryOffsetForLine` over a grouping whose group `g` ends (one past
    its last row) at `ends[g]`: the end of the group holding row `line`, the
    pool's rows when `line` is past the last row. A binary search over the
    groups' ends."""
    if line >= n_rows:
        return n_rows
    var lo = 0
    var hi = len(ends) - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if ends[mid] > line:
            hi = mid
        else:
            lo = mid + 1
    return ends[lo]


def _groups_at(rows: Int, ends: List[Int]) -> Int:
    """The number of groups in the first `rows` rows, `rows` a group's end
    (or 0)."""
    if rows <= 0:
        return 0
    var lo = 0
    var hi = len(ends) - 1
    while lo < hi:
        var mid = (lo + hi) // 2
        if ends[mid] >= rows:
            hi = mid
        else:
            lo = mid + 1
    return lo + 1


def ordered_group_folds(
    ends: List[Int], n_rows: Int, growth_rate: Float64, min_fold_size: Int
) raises -> List[Int]:
    """`CreateFolds` (`dynamic_boosting.h:189-223`) at one device over a
    grouping given by its groups' ends, Ordered: `[est_right_0, qe_right_0,
    est_right_1, ...]` in rows (the ungrouped plan's statements,
    `gbdt_oracle_ordered.mojo::_ordered_folds`, with every boundary taken
    through `NextQueryOffsetForLine`)."""
    var n_groups = len(ends)
    var min_est_raw = 1
    if n_rows >= 500:
        var folds = _int_log2_ceil((n_rows + min_fold_size - 1) // min_fold_size)
        if folds >= ORDERED_GROUP_MAX_FOLDS:
            min_est_raw = (n_rows + (1 << ORDERED_GROUP_MAX_FOLDS) - 1) // (1 << ORDERED_GROUP_MAX_FOLDS)
        else:
            min_est_raw = min(min_fold_size, n_rows // 50)
    var min_estimation = _next_group_offset(min_est_raw, ends, n_rows)
    if n_groups < 4:
        raise Error(
            "Error: pool has just " + String(n_groups) + " groups or docs,"
            " can't use #1 GPUs to learn on such small pool"
        )
    if min_estimation == 0:
        raise Error("Error: min learn size should be positive")
    if not (growth_rate > 1.0):
        raise Error("Error: grow rate should be > 1.0")
    var bounds = List[Int]()
    var test_end = _next_group_offset(
        min(Int(Float64(min_estimation) * growth_rate), n_rows), ends, n_rows
    )
    bounds.append(min_estimation)
    bounds.append(test_end)
    var iterations = 0
    while bounds[len(bounds) - 1] < n_rows:  # small-loop(the fold plan: each pass at least one group further)
        iterations += 1
        if iterations > n_rows + 2:
            raise Error("CreateFolds did not converge")
        var right = bounds[len(bounds) - 1]
        var end = _next_group_offset(
            min(Int(Float64(right) * growth_rate), n_rows), ends, n_rows
        )
        bounds.append(right)
        bounds.append(end)
    return bounds^


def ordered_group_plan(
    group_sizes: List[Int],
    n_rows: Int,
    permutation_count: Int,
    random_seed: UInt64,
    growth_rate: Float64,
    min_fold_size: Int,
) raises -> OrderedGroupPlan:
    """The plan of a grouped Ordered fit (THE RULE) over `group_sizes` (the
    pool's groups in row order, positive, covering `n_rows`)."""
    var n_groups = len(group_sizes)
    if permutation_count < 1:
        raise Error("Permutation count should be positive")
    if n_groups < 4:
        raise Error(
            "Error: pool has just " + String(n_groups) + " groups or docs,"
            " can't use #1 GPUs to learn on such small pool"
        )
    # each group's first row in the pool's order: a running sum, serial by
    # nature (one add a group, once per fit)
    var starts = List[Int](capacity=n_groups)
    var seen = 0
    for g in range(n_groups):  # driver-loop: over the groups, the running sum of their sizes
        if group_sizes[g] <= 0:
            raise Error("Error: empty group")
        starts.append(seen)
        seen += group_sizes[g]
    if seen != n_rows:
        raise Error(
            "ordered group plan: the group sizes cover " + String(seen)
            + " of " + String(n_rows) + " rows"
        )
    var plan = OrderedGroupPlan()
    for p in range(permutation_count):  # driver-loop: over the permutations; each one's rows fill across the workers
        var group_order = learn_order_host(n_groups, p, 1, random_seed)
        var sizes = List[Int](capacity=n_groups)
        var sizes_u32 = List[UInt32](capacity=n_groups)
        var ends = List[Int](capacity=n_groups)
        var first = List[Int](capacity=n_groups)
        var at = 0
        for pos in range(n_groups):  # driver-loop: over the groups in this permutation's order, the running sum
            var size = group_sizes[Int(group_order[pos])]
            first.append(at)
            sizes.append(size)
            sizes_u32.append(UInt32(size))
            at += size
            ends.append(at)
        var order = List[UInt32](length=n_rows, fill=UInt32(0))
        var units = max(1, host_predict_task_count_work(n_groups, n_rows))
        var src = rebind[_PlanIntPtr](starts.unsafe_ptr())
        var dst = rebind[_PlanIntPtr](first.unsafe_ptr())
        var counts = rebind[_PlanIntPtr](sizes.unsafe_ptr())
        var groups = rebind[_PlanU32Ptr](group_order.unsafe_ptr())
        var rows = rebind[_PlanU32Ptr](order.unsafe_ptr())

        def expand(unit: Int) {imm units, imm n_groups, imm src, imm dst, imm counts, imm groups, imm rows}:
            var pos = unit
            while pos < n_groups:
                var from_row = src[unsafe_offset=Int(groups[unsafe_offset=pos])]
                var to_row = dst[unsafe_offset=pos]
                for k in range(counts[unsafe_offset=pos]):
                    rows[unsafe_offset=to_row + k] = UInt32(from_row + k)
                pos += units

        host_parallelize(expand, units)
        _ = len(first)
        _ = len(group_order)
        _ = len(order)
        var bounds = ordered_group_folds(ends, n_rows, growth_rate, min_fold_size)
        var group_bounds = List[Int](capacity=len(bounds))
        for k in range(len(bounds)):  # small-loop(the fold plan's boundaries, a handful)
            group_bounds.append(_groups_at(bounds[k], ends))
        plan.perms.append(order^)
        plan.sizes.append(sizes^)
        plan.sizes_u32.append(sizes_u32^)
        plan.bounds.append(bounds^)
        plan.group_bounds.append(group_bounds^)
    _ = len(starts)
    return plan^
