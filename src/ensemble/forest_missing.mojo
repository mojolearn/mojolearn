# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MISSING VALUES IN A FITTED TREE MODEL (lane w1101): the host words the forest member reads when X holds a NaN.

THE STORED FORM. A fitted forest's five arrays (offsets, colid, quesval, left_child, leaves) are unchanged. A fit whose X
held a NaN stores one more block beside them, THE MISSING SIDES: one byte a node, 1 when a missing value goes to the
node's left child (ensemble/missing_side.mojo), 0 for the right child and for a leaf: the side the split search scored
the node's missing rows on, and for a node that held none the child with more training rows. Every other fit stores
nothing and runs nothing for it: the same rule is read from its node moments' rows (scikit-learn counts ROWS, also where
the fit weighed them: `missing_sides_from_rows`), or without them from its node counts (`missing_sides_from_counts`),
when a prediction is found to hold a NaN (`missing_sides_of`).
A BOOTSTRAP: a node's row count here is of DRAWS (the split search's own count), scikit-learn's is of distinct rows (it
fits a drawn row once, with a weight). The two part on a nearly even split alone (1 of 500 trees of 40 rows in the probe
P3); a fit would have to count each tree's distinct rows a node, a pass over the drawn rows, for every caller.

WHO FINDS THE NaN. X is read once a call, whatever the model's fit held, and the missing form runs where that read found
a NaN: a fit's, a predict's, a predict_proba's and a score's admission, the resident route's own test of the words it
uploads (ensemble/forest_member_run.mojo `_x_missing`), and the test the auxiliary walk makes of each row (apply,
staged_predict, predict_with_leaves, decision_path: `_x_refused_missing`). Three calls had no test and make one: an
embedding's transform and apply (XT_APPLY, beside its walk on a device), TreeExplainer over a tree or forest
(xtrees/explain_member.mojo `_by_sides`), and a meta-estimator's prediction, once for the trees it asks
(ensemble/ensemble_member.mojo `_x_told`).

HOW EVERY WALK READS THE BIT (lane w1101b): every walk of the library that reads a fitted forest (the sequential,
strict and resident routes of both images and the grove pool, the host groves, apply, decision_path, staged_predict,
predict_with_leaves, an embedding's transform, the out-of-bag pass after a fit and the poisson node costs) has a
MISSING compile-time form, chosen once per call, that reads a MISSING MODEL (`missing_mark_columns`;
ensemble/missing_side.mojo, THE PREDICTION'S COLUMN WORD) over the caller's own rows: a NaN, told by its bits, takes
its node's side and every other value the unchanged compare. Nothing is widened or copied. (Lane w1101 had handed the
unchanged walks a twin column array over rows copied two or three times as wide: deleted, the tombstone is in
ensemble/forest_member_run.mojo.)

No state, no kernel: host passes over model nodes (driver loops) and one scan of a call's rows (split across the
host's cores)."""
from std.memory import bitcast
from core.host_finite_scan import HOST_HELD_FINITE, HOST_HELD_INFINITY, HOST_HELD_NAN, host_f32_held
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_core import MemberMatrix
from ensemble.missing_side import MISSING_SIDE_LEFT, MISSING_SIDE_RIGHT, missing_word, missing_word_bound

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


comptime MISSING_X_FINITE = HOST_HELD_FINITE
comptime MISSING_X_NAN = HOST_HELD_NAN
comptime MISSING_X_INFINITE = HOST_HELD_INFINITY


def missing_x_state(view: MemberMatrix) -> Int:
    """What a dense host float32 X holds: MISSING_X_FINITE when every word is finite, MISSING_X_NAN when it holds a NaN and
    no infinity, MISSING_X_INFINITE when it holds an infinity: one pass across the host's cores, the scan an admission
    makes (core/host_finite_scan.mojo `host_f32_held`, whose HOST_HELD_* these are). The caller refuses in its own
    words."""
    return host_f32_held(_F32P(unsafe_from_address=view.data), view.rows * view.cols)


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
    whose first word is the node's row count for every criterion, weighted or not. One pass over the model's nodes, asked
    by `missing_sides_of` alone."""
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


def missing_sides_of(held: List[UInt8], offsets: List[Int32], left: List[Int32], moments: List[Float64],
                     counts: List[Int32]) raises -> List[UInt8]:
    """A model's missing sides: the ones it holds, else (its fit saw no NaN) made from its node moments' rows, else from
    its node counts, the child with more training rows; refused in words where it holds none of them. Asked where a NaN
    is known to be, never by a fit or a prediction of rows without one."""
    if len(held) == len(left) and len(left) > 0:
        return held.copy()
    if len(moments) > 0 and len(left) > 0:
        var sides = List[UInt8](length=len(left), fill=UInt8(0))
        missing_sides_from_rows(offsets, left, moments, len(moments) // len(left), sides)
        return sides^
    return missing_sides_from_counts(offsets, left, counts)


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


# TOMBSTONE: `missing_twin_wide`, `missing_twin_columns`, `missing_widen_rows` (lane w1101's twin column array and
# widened rows for the unchanged `x <= threshold` walks) deleted 2026-12-29 by lane w1101b: every walk has a MISSING
# compile-time form (the module note). Not an experiment arm; recoverable at lane/w1101's head 491e06426a.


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
