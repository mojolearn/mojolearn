# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN A FITTED TREE MODEL (lane w1101): the host words the forest member reads when X holds a NaN.

THE STORED FORM. A fitted forest's five arrays (offsets, colid, quesval, left_child, leaves) are unchanged. Every fit
stores one more block beside them, THE MISSING SIDES: one byte a node, 1 when a missing value goes to the node's left
child (ensemble/missing_side.mojo), 0 for the right child and for a leaf: the side the split search scored the node's
missing rows on, and for a node that held none (every node of a fit without a NaN) the child with more training rows,
scikit-learn's rule, counted in ROWS also where the fit weighed them (`missing_sides_from_rows`). A model without the
block (a model file written before it, a forest made from its arrays) gets the same rule from the node moments' rows
or, without them, from the node counts (`missing_sides_from_counts`).

HOW A PREDICTION READS THE BIT (lane w1101b): every prediction walk of the library (the sequential, strict and
resident routes of both images and the grove pool, the host groves, apply, decision_path, staged_predict,
predict_with_leaves, an embedding's transform) has a MISSING compile-time form, chosen once per call, that reads a
MISSING MODEL (`missing_mark_columns`; ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) over the caller's own
rows: nothing is widened or copied for a prediction.

HOW THE FIT'S OWN PASSES STILL READ IT (lane w1101's form, kept for them alone: the out-of-bag pass after a fit whose
X held a NaN and the poisson node costs of such a fit, ensemble/forest_member_run.mojo `_missing_ops`; their three
walks, ensemble/host/oob.mojo, ensemble/oob_device.mojo and ensemble/forest_poisson_units.mojo `poisson_leaf_of`, have
no MISSING form yet: docs/plans/OPEN_WORK_0.9.2.md F1b). Those walks test `x[column] <= threshold`; for rows that hold
a NaN the member hands them a WIDENED X and the model with a twin column array (`missing_twin_columns`,
`missing_widen_rows`), so that the unchanged comparison answers the missing-aware question at every node:

    X' = [ A | B | C ],  rows x 3 n_features, every word finite
      A[c]  x[c], a NaN written as the largest finite float32     (read by a node whose missing values go RIGHT)
      B[c]  x[c], a NaN written as the lowest finite float32      (read by a node whose missing values go LEFT)
      C[c]  1.0 where x[c] is a NaN, else 0.0                     (read by "every non-missing value left" nodes)

    a node whose bit is 1 (missing left)                     reads column n + c at its own threshold
    a node whose bit is 0 and threshold < the largest float  reads column c at its own threshold
    a node whose bit is 0 and threshold = the largest float  reads column 2 n + c at threshold 0.5

For a value that is not missing A[c] = B[c] = x[c], so every node compares what it compared; for a missing one the
comparison is false in A (it goes right), true in B (it goes left), and C sends it right of the one threshold every
finite value is under. Node numbers, thresholds elsewhere, leaves and offsets are the model's own. The cost is paid
by such a fit's pass and by nobody else.

No state, no kernel: host passes over model nodes (driver loops) and over the call's rows (split across the host's
cores)."""
from std.memory import bitcast
from core.host_finite_scan import host_all_finite_f32, host_any_inf_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.member_abi import MemberMatrix
from ensemble.missing_side import (
    MISSING_ALL_LEFT, MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_is, missing_word, missing_word_bound,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


comptime MISSING_X_FINITE = 0
comptime MISSING_X_NAN = 1
comptime MISSING_X_INFINITE = 2


def missing_x_state(view: MemberMatrix) -> Int:
    """What a dense host float32 X holds: MISSING_X_FINITE when every word is finite (one parallel scan, the scan an
    admission makes), MISSING_X_NAN when it holds a NaN and no infinity, MISSING_X_INFINITE when it holds an infinity
    (one more scan, of an X that is not finite alone). The caller refuses in its own words."""
    var n = view.rows * view.cols
    var words = _F32P(unsafe_from_address=view.data)
    if host_all_finite_f32(words, n):
        return MISSING_X_FINITE
    if host_any_inf_f32(words, n):
        return MISSING_X_INFINITE
    return MISSING_X_NAN


def missing_x_state_rows(src: Int, index: Int, n: Int, cols: Int) -> Int:
    """`missing_x_state` of the rows `index` (the address of `n` int64 row numbers, already checked) of the row-major
    float32 matrix at `src`: only the rows a fold's prediction reads, across the host's cores. One pass."""
    var tasks = max(host_predict_task_count_work(n, n * cols), 1)
    var chunk = host_predict_chunk(n, tasks)
    var words = _F32P(unsafe_from_address=src)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)
    var held = List[Int](length=tasks, fill=MISSING_X_FINITE)
    var held_at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(held.unsafe_ptr()))

    def task(unit: Int) {imm words, imm ids, imm held_at, imm chunk, imm n, imm cols}:
        var seen = MISSING_X_FINITE
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            var row = words.unsafe_offset(Int(ids[unsafe_offset=i]) * cols)
            for c in range(cols):  # native data loop (one row's columns)
                var bits = bitcast[DType.uint32](row[unsafe_offset=c]) & UInt32(0x7FFFFFFF)
                if bits > UInt32(0x7F800000):
                    seen = max(seen, MISSING_X_NAN)
                elif bits == UInt32(0x7F800000):
                    seen = MISSING_X_INFINITE
        held_at[unsafe_offset=unit] = seen
    host_parallelize(task, tasks)
    var state = MISSING_X_FINITE
    for t in range(tasks):  # small-loop(the tasks)
        state = max(state, held[t])
    return state


def missing_sides_from_rows(offsets: List[Int32], left: List[Int32], moments: List[Float64], words: Int,
                            mut sides: List[UInt8]) raises:
    """The missing sides of a fit whose X held no NaN, into `sides` (one byte a node, already sized): a split node's
    byte is 1 when its left child holds more training ROWS than its right (scikit-learn's
    `missing_go_to_left = n_left > n_right`; a tie goes right). `moments` are the fit's node moments, `words` a node,
    whose first word is the node's row count for every criterion, weighted or not. One pass over the model's nodes,
    once per fit."""
    var nodes = len(left)
    if words < 1 or len(moments) != nodes * words or len(sides) != nodes:
        raise Error("RuntimeError: mojolearn core: a fitted forest's node moments do not match its nodes")
    for t in range(len(offsets) - 1):  # driver-loop: over the model's trees
        var lo = Int(offsets[t])
        var hi = Int(offsets[t + 1])
        for i in range(lo, hi):  # driver-loop: over one tree's nodes
            var side = UInt8(0)
            var child = Int(left[i])
            if child >= 0:
                var at = lo + child
                if at + 1 >= hi:
                    raise Error("ValueError: mojolearn: a tree's left_child " + String(child) + " points past its nodes")
                if moments[at * words] > moments[(at + 1) * words]:
                    side = UInt8(1)
            sides[i] = side


def missing_sides_from_counts(offsets: List[Int32], left: List[Int32], counts: List[Int32]) raises -> List[UInt8]:
    """`missing_sides_from_rows` for a model that holds neither its sides nor its node moments (a file written before
    them, a forest made from its arrays): from the node counts (of a fit with row weights: the children's summed
    weights, all such a model kept). A driver loop over the model's nodes, once per model."""
    var nodes = len(left)
    if len(counts) != nodes:
        raise Error("ValueError: X contains NaN and this model holds no training node counts to send a missing value "
            + "by (a model made from its arrays without n_node_samples, or a model file written before they were "
            + "kept): fit the model again, or impute the missing values")
    var sides = List[UInt8](length=nodes, fill=UInt8(0))
    var trees = len(offsets) - 1
    for t in range(trees):  # driver-loop: over the model's trees
        var lo = Int(offsets[t])
        var hi = Int(offsets[t + 1])
        for i in range(lo, hi):  # driver-loop: over one tree's nodes
            var child = Int(left[i])
            if child >= 0:
                var at = lo + child
                if at + 1 >= hi:
                    raise Error("ValueError: mojolearn: a tree's left_child " + String(child) + " points past its nodes")
                if counts[at] > counts[at + 1]:
                    sides[i] = UInt8(1)
    return sides^


def missing_mark_columns(colid: List[Int32], left: List[Int32], sides: List[UInt8], features: Int) raises -> List[Int32]:
    """A MISSING MODEL's column array (lane w1101b; ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD): every
    split node's word `missing_word(column, side)`, the side from `sides` (1: left); a leaf's word as stored. The
    thresholds, children, leaves and offsets of a MISSING model are the model's own. A driver loop over the model's
    nodes, once per fitted state (ensemble/forest_member_run.mojo `_twin`)."""
    _ = missing_word_bound(features)  # refused in words where a word would pass Int32
    var marked = List[Int32](length=len(colid), fill=Int32(0))
    for i in range(len(colid)):  # driver-loop: over the model's nodes
        marked[i] = colid[i]
        if left[i] >= 0:
            marked[i] = missing_word(colid[i], Int32(MISSING_SIDE_LEFT) if sides[i] != UInt8(0)
                                     else Int32(MISSING_SIDE_RIGHT))
    return marked^


def missing_twin_wide(left: List[Int32], quesval: List[Float32], sides: List[UInt8]) -> Bool:
    """Whether the model holds an "every non-missing value left" node (a split whose missing values go right at the
    largest finite threshold): its twin reads the third block of the widened X. A driver loop over the nodes, once
    per model."""
    for i in range(len(left)):  # driver-loop: over the model's nodes
        if left[i] >= 0 and sides[i] == UInt8(0) and quesval[i] == MISSING_ALL_LEFT:
            return True
    return False


def missing_twin_columns(colid: List[Int32], left: List[Int32], mut quesval: List[Float32], sides: List[UInt8],
                         features: Int) -> List[Int32]:
    """The twin model's column array (module note) and, in place, its thresholds: `quesval` is the twin's own copy.
    A leaf's column is kept. A driver loop over the model's nodes, once per model."""
    var twin = List[Int32](length=len(colid), fill=Int32(0))
    for i in range(len(colid)):  # driver-loop: over the model's nodes
        twin[i] = colid[i]
        if left[i] < 0:
            continue
        if sides[i] != UInt8(0):
            twin[i] = colid[i] + Int32(features)
        elif quesval[i] == MISSING_ALL_LEFT:
            twin[i] = colid[i] + Int32(2 * features)
            quesval[i] = Float32(0.5)
    return twin^


def missing_widen_rows(src: Int, index: Int, rows: Int, cols: Int, blocks: Int, row_major: Bool, dst: Int):
    """The widened X (module note) of `rows` float32 rows x `cols` at `src` into `dst`, rows x `blocks * cols`
    row-major, `blocks` 2 (A and B) or 3 (C too). `src` is row-major (under `index`, nonzero, the address of the
    rows' int64 numbers in the whole X) or, `row_major` False, the column-major words of exactly these rows (no
    index). Row tasks across the host's cores; one read of every word."""
    var tasks = host_predict_task_count_work(rows, rows * cols * blocks)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)
    var ids = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=index)
    var width = blocks * cols

    def task(unit: Int) {imm source, imm target, imm ids, imm index, imm chunk, imm rows, imm cols, imm blocks,
                         imm width, imm row_major}:
        for i in range(unit * chunk, min((unit + 1) * chunk, rows)):  # native data loop (one host task's rows)
            var r = i
            if index != 0:
                r = Int(ids[unsafe_offset=i])
            for c in range(cols):  # native data loop (one row's columns)
                var value = source[unsafe_offset=(r * cols + c) if row_major else (c * rows + r)]
                var gone = missing_is(value)
                target[unsafe_offset=i * width + c] = MISSING_ALL_LEFT if gone else value
                target[unsafe_offset=i * width + cols + c] = -MISSING_ALL_LEFT if gone else value
                if blocks == 3:
                    target[unsafe_offset=i * width + 2 * cols + c] = Float32(1.0) if gone else Float32(0.0)
    host_parallelize(task, tasks)


def missing_remap(old_offsets: List[Int32], old_left: List[Int32], old_sides: List[UInt8],
                  new_offsets: List[Int32], new_left: List[Int32]) raises -> List[UInt8]:
    """The missing sides of a forest whose trees were pruned (cost-complexity pruning keeps a tree's nodes in their
    order and its kept splits as they were): each new node's side is its old node's, found by walking both trees from
    their roots (a kept split's children are its old children). One forward pass over the new nodes, once per pruned
    fit whose X held a NaN."""
    var trees = len(new_offsets) - 1
    if len(old_offsets) != trees + 1:
        raise Error("RuntimeError: mojolearn core: a pruned forest's trees do not match its unpruned ones")
    var sides = List[UInt8](length=len(new_left), fill=UInt8(0))
    var source = List[Int32](length=len(new_left), fill=Int32(0))
    for t in range(trees):  # driver-loop: over the trees
        var new_lo = Int(new_offsets[t])
        var new_hi = Int(new_offsets[t + 1])
        var old_lo = Int(old_offsets[t])
        if new_hi <= new_lo:
            continue
        source[new_lo] = Int32(0)
        for j in range(new_lo, new_hi):  # driver-loop: over one pruned tree's nodes (a child follows its parent)
            var child = Int(new_left[j])
            if child < 0:
                continue
            var was = old_lo + Int(source[j])
            var old_child = Int(old_left[was])
            if old_child < 0 or new_lo + child + 1 >= new_hi:
                raise Error("RuntimeError: mojolearn core: a pruned tree keeps a split its unpruned tree does not hold")
            sides[j] = old_sides[was]
            source[new_lo + child] = Int32(old_child)
            source[new_lo + child + 1] = Int32(old_child + 1)
    return sides^
