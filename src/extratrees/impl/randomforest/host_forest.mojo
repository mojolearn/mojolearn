# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ExtraTrees HOST forest fits: the reference loops over sklearn's host
splitter (`fit_classification`, `fit_regression`) and the CPU column's
restatement of the device trainer (`fit_forest_exact`, trees across the host
thread pool).

Moved out of `randomforest.mojo` (cpu-gpu-cleanup t-forest) because that
module is the GPU trainer's and every GPU binding reaches it. Nothing here
changed. The callers are the CPU-only install (`bindings/_mojolearn_trees_host
.mojo`, through `extratrees/host_estimator.mojo`) and the checks.
"""

from extratrees.impl.decisiontree.decisiontree import (
    DecisionTreeParams,
    validity_check,
)
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    DEVICE_MAX_ACC,
    ET_MULTI_MAX_ACC,
    n_sampled_cols_for,
    train_tree_exact,
)
from extratrees.impl.decisiontree.batched_levelalgo.host_builder import (
    train_classification,
    train_regression,
)
from extratrees.impl.decisiontree.batched_levelalgo.dataset import Dataset
from extratrees.impl.randomforest.randomforest import (
    BOOTSTRAP_DEFAULT,
    Forest,
    error_checking,
    resolve_n_sampled_rows,
    row_sample_for_host,
)
from core.host_parallel import host_parallelize
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work


def fit_classification(
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_cols: Int32,
    n_classes: Int32,
    params: DecisionTreeParams,
    n_trees: Int32,
    seed: UInt64,
    bootstrap: Bool = BOOTSTRAP_DEFAULT,
    n_sampled_rows: Int32 = 0,
) raises -> Forest:
    """`randomforest.cuh:155-195`, the tree loop.

    Theirs runs the loop under OpenMP across `n_streams` CUDA streams
    (`:161-167`). Ours is serial, and that is not a deviation to record but a
    consequence of a fact already in the traps register: **Metal has no
    streams**, so their overlap has nothing to implement onto. The trees are
    independent either way — tree `i` reads `x` and writes its own `row_ids`
    and its own tree — so the answer does not depend on the order they run in,
    which is the property that makes the serial form a faithful stand-in
    rather than a different algorithm.
    """
    error_checking(n_rows, n_cols, n_trees)
    validity_check(params)
    if n_classes < 1:
        raise Error("n_classes must be >= 1; got " + String(n_classes))

    var n_sampled = resolve_n_sampled_rows(n_rows, bootstrap, n_sampled_rows)
    var forest = Forest(n_classes)
    for tree_id in range(Int(n_trees)):
        # `:169` -- each tree gets its OWN row list, because `train_*`
        # partitions it in place. `:59-67` -- the bootstrap arm is keyed by
        # `(seed, tree_id)` (DEVIATION 460).
        var row_ids = row_sample_for_host(
            n_rows, bootstrap, n_sampled, seed, Int32(tree_id)
        )
        var dataset = Dataset(
            rebind[MutPointer[Float32, MutUntrackedOrigin]](
                x_col_major.unsafe_ptr()
            ),
            rebind[MutPointer[Float32, MutUntrackedOrigin]](
                labels.unsafe_ptr()
            ),
            n_rows,
            n_cols,
            n_sampled,
            n_cols,
            rebind[MutPointer[Int32, MutUntrackedOrigin]](
                row_ids.unsafe_ptr()
            ),
            n_classes,
        )
        # `:180-191` -- `i` is passed as the tree id, which is what makes the
        # trees differ (`:59-62` hashes it into the seed).
        forest.trees.append(
            train_classification(
                dataset, params, Int32(tree_id), seed, n_classes
            )
        )
        _ = row_ids.unsafe_ptr()
    forest.n_trees = n_trees
    return forest^


def fit_regression(
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_cols: Int32,
    params: DecisionTreeParams,
    n_trees: Int32,
    seed: UInt64,
    bootstrap: Bool = BOOTSTRAP_DEFAULT,
    n_sampled_rows: Int32 = 0,
) raises -> Forest:
    """The regression arm of the same loop."""
    error_checking(n_rows, n_cols, n_trees)
    validity_check(params)

    var n_sampled = resolve_n_sampled_rows(n_rows, bootstrap, n_sampled_rows)
    var forest = Forest(1)
    for tree_id in range(Int(n_trees)):
        var row_ids = row_sample_for_host(
            n_rows, bootstrap, n_sampled, seed, Int32(tree_id)
        )
        var dataset = Dataset(
            rebind[MutPointer[Float32, MutUntrackedOrigin]](
                x_col_major.unsafe_ptr()
            ),
            rebind[MutPointer[Float32, MutUntrackedOrigin]](
                labels.unsafe_ptr()
            ),
            n_rows,
            n_cols,
            n_sampled,
            n_cols,
            rebind[MutPointer[Int32, MutUntrackedOrigin]](
                row_ids.unsafe_ptr()
            ),
            1,
        )
        forest.trees.append(
            train_regression(dataset, params, Int32(tree_id), seed)
        )
        _ = row_ids.unsafe_ptr()
    forest.n_trees = n_trees
    return forest^


def fit_forest_exact(
    x_col_major: List[Float32],
    labels: List[Float32],
    labels_q: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    num_outputs: Int32,
    params: DecisionTreeParams,
    n_trees: Int32,
    seed: UInt64,
    is_classification: Bool,
    inv_scale: Float32,
    bootstrap: Bool = BOOTSTRAP_DEFAULT,
    n_sampled_rows: Int32 = 0,
    tree_start: Int = 0,
    row_w_q: List[Int32] = List[Int32](),
    min_weight_units: Int64 = 0,
    n_out: Int = 1,
    stride: Int = 0,
    tscales_addr: Int = 0,
    weight_scale: Float32 = Float32(0),
    mono_addr: Int = 0,
    missing: Bool = False,
) raises -> Forest:
    """The host forest fit (`_fit_forest_exact_body`), its trees chosen once
    per fit: `mono_addr` (lane w707; 0: none) is the address of the fit's
    `monotonic_cst` words, one Int32 a column. `missing` (lane w1101b): X
    holds a NaN and no infinity (the caller's scan): the trees' missing-value
    form (batched_levelalgo/missing_draw.mojo), their `missing_left` kept."""
    if missing:
        # one test a fit: the MISSING instantiation of the same body
        if mono_addr != 0:
            return _fit_forest_exact_body[True, True](
                x_col_major, labels, labels_q, n_rows, n_cols, num_outputs, params, n_trees, seed, is_classification,
                inv_scale, bootstrap, n_sampled_rows, tree_start, row_w_q, min_weight_units, n_out, stride,
                tscales_addr, weight_scale, mono_addr,
            )
        return _fit_forest_exact_body[False, True](
            x_col_major, labels, labels_q, n_rows, n_cols, num_outputs, params, n_trees, seed, is_classification,
            inv_scale, bootstrap, n_sampled_rows, tree_start, row_w_q, min_weight_units, n_out, stride, tscales_addr,
            weight_scale, 0,
        )
    if mono_addr != 0:
        return _fit_forest_exact_body[True](
            x_col_major, labels, labels_q, n_rows, n_cols, num_outputs, params, n_trees, seed, is_classification,
            inv_scale, bootstrap, n_sampled_rows, tree_start, row_w_q, min_weight_units, n_out, stride, tscales_addr,
            weight_scale, mono_addr,
        )
    return _fit_forest_exact_body[False](
        x_col_major, labels, labels_q, n_rows, n_cols, num_outputs, params, n_trees, seed, is_classification,
        inv_scale, bootstrap, n_sampled_rows, tree_start, row_w_q, min_weight_units, n_out, stride, tscales_addr,
        weight_scale, 0,
    )


def _fit_forest_exact_body[MONO: Bool, MISSING: Bool = False](
    x_col_major: List[Float32],
    labels: List[Float32],
    labels_q: List[Int32],
    n_rows: Int32,
    n_cols: Int32,
    num_outputs: Int32,
    params: DecisionTreeParams,
    n_trees: Int32,
    seed: UInt64,
    is_classification: Bool,
    inv_scale: Float32,
    bootstrap: Bool,
    n_sampled_rows: Int32,
    tree_start: Int,
    row_w_q: List[Int32],
    min_weight_units: Int64,
    n_out: Int,
    stride: Int,
    tscales_addr: Int,
    weight_scale: Float32,
    mono_addr: Int,
) raises -> Forest:
    """The forest loop of `fit_classification` / `fit_regression` over
    `train_tree_exact`, the HOST RESTATEMENT OF THE DEVICE TRAINER (the CPU
    training lane, 2026-09-14; the block comment above `train_tree_exact`
    in `builder.mojo`). `labels_q` is the device's label plane: the class
    ids `class_ids_for_host` derives for a classifier (`num_outputs = n_classes`,
    `inv_scale = 1`), `quantize_labels_host`'s fixed point for a regressor
    (`num_outputs = 1`, `inv_scale = Float32(1 / scale)`). `labels` is the
    float plane the `Dataset` carries beside it (a regressor's raw targets, rows x `n_out`); the exact search reads
    it only to know a node of equal targets of a weighted fit. The device's own refusal on the class count
    (`train_forest_classification_device`, DEVIATION 172) is restated so a
    fit the device refuses is refused here in the same words.

    `tree_start` is the device arms' global tree ID offset
    (`fit_classification_device` / `fit_regression_device`, the
    `tree_ids` list): tree `i` of this call is tree `tree_start + i` of the
    whole forest in both its row sample and its split key, which is what a
    `parallel_ensemble.fit_forest` shard asks for (lane/cpu-training-par-wave2,
    2026-09-15). At 0 the loop is the one it was."""
    if tree_start < 0 or tree_start + Int(n_trees) > 2147483647:
        raise Error("invalid global tree range")
    error_checking(n_rows, n_cols, n_trees)
    validity_check(params)
    if num_outputs < 1:
        raise Error("num_outputs must be >= 1; got " + String(num_outputs))
    # audit trees-multi2 B: a multi-output classifier's cell is bounded by ET_MULTI_MAX_ACC (the device's WIDE passes)
    if is_classification and n_out > 1 and Int(num_outputs) > ET_MULTI_MAX_ACC:
        raise Error(
            "the ExtraTrees builder holds at most " + String(ET_MULTI_MAX_ACC) + " class accumulators a cell; a "
            + "multi-output fit needs n_outputs x the largest class count = " + String(num_outputs)
        )
    if is_classification and n_out <= 1 and Int(num_outputs) > DEVICE_MAX_ACC:
        raise Error(
            "the device score kernel is built for at most "
            + String(DEVICE_MAX_ACC)
            + " classes; got "
            + String(num_outputs)
            + " (its shared memory is sized when it is compiled); use fewer classes"
        )
    # lane trees-multi2: a multi-output classifier's label plane is rows x n_out codes
    if len(labels_q) != Int(n_rows) * n_out or len(labels) != Int(n_rows) * (1 if is_classification else n_out):
        raise Error(
            "fit_forest_exact: labels and labels_q must both hold the rows' labels"
        )
    var n_sampled = resolve_n_sampled_rows(n_rows, bootstrap, n_sampled_rows)
    var forest = Forest(num_outputs)
    var labels_q_p = labels_q.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()
    var x_p = rebind[MutPointer[Float32, MutUntrackedOrigin]](x_col_major.unsafe_ptr())
    var labels_p = rebind[MutPointer[Float32, MutUntrackedOrigin]](labels.unsafe_ptr())
    # lane sk-kernels: the weighted classifier's fixed-point row weights
    # (`host_quantize_row_weights`; empty: unweighted)
    if len(row_w_q) != 0 and len(row_w_q) != Int(n_rows):
        raise Error("fit_forest_exact: row_w_q must be empty or n_rows long")
    var row_w_addr = Int(row_w_q.unsafe_ptr()) if len(row_w_q) > 0 else 0
    # THE TREES, ONE TASK PER CONTIGUOUS TREE RANGE (lane/trees-cpu,
    # 2026-09-28). A tree reads X, the label planes and its own seed and
    # writes only its own `TreeMetaDataNode`, so trees may run on different
    # threads with every statement of a tree in its serial order; each task
    # runs in the calling thread's environment (`core/host_parallel.mojo::
    # host_parallelize`; the pool's FTZ+DAZ is DEVIATION 5900), and the trees are appended in
    # tree order after the join: the forest is the serial walk's bytes at
    # every MOJOLEARN_CPU_THREADS.
    var n = Int(n_trees)
    var slots = List[Optional[TreeMetaDataNode[DType.float32]]](capacity=n)
    for _ in range(n):
        slots.append(None)
    # a tree's work: each level reads each of its rows once per examined column, and it has at least the levels that part
    # its rows by halves (fewer under a depth cap)
    var levels = 1
    while (1 << levels) < Int(n_sampled) and (params.max_depth < 0 or levels < Int(params.max_depth)):
        levels += 1
    var tasks = host_predict_task_count_work(
        n, 16 * n * Int(n_sampled) * Int(n_sampled_cols_for(params, n_cols)) * levels
    )
    var chunk = host_predict_chunk(n, tasks)
    var failed = List[Bool](length=tasks, fill=False)
    var messages = List[String](length=tasks, fill=String(""))

    def _tree_task(task: Int) {mut slots, mut failed, mut messages, imm x_p, imm labels_p, imm labels_q_p, imm n_rows, imm n_cols, imm n_sampled, imm bootstrap, imm seed, imm tree_start, imm num_outputs, imm params, imm is_classification, imm inv_scale, imm chunk, imm n, imm tasks, imm row_w_addr, imm min_weight_units, imm n_out, imm stride, imm tscales_addr, imm mono_addr}:
        var lo = task * chunk
        var hi = min(lo + chunk, n)
        try:
            for tree_id in range(lo, hi):
                var row_ids = row_sample_for_host(
                    n_rows, bootstrap, n_sampled, seed, Int32(tree_start + tree_id)
                )
                var dataset = Dataset(
                    x_p,
                    labels_p,
                    n_rows,
                    n_cols,
                    n_sampled,
                    n_cols,
                    rebind[MutPointer[Int32, MutUntrackedOrigin]](
                        row_ids.unsafe_ptr()
                    ),
                    num_outputs,
                )
                slots[tree_id] = train_tree_exact[MONO, MISSING](
                    dataset, labels_q_p, params, Int32(tree_start + tree_id), seed,
                    is_classification, Int(num_outputs), inv_scale,
                    row_w_addr, min_weight_units, n_out, stride, tscales_addr, mono_addr,
                )
                _ = row_ids.unsafe_ptr()
        except e:
            failed[task] = True
            messages[task] = String(e)

    # The fit loop clock (lane alm-forest, 2026-11-24): read once after the
    # tree slots and task words are allocated, immediately before the first
    # tree, and once after the tasks join (the host column has no device to
    # wait on). Nothing is read inside the loop. Measurement only.
    var loop_start = fit_loop_start()
    if tasks <= 1:
        _tree_task(0)
    else:
        host_parallelize(_tree_task, tasks)
    forest.fit_loop = fit_loop_stop(loop_start, n)
    _ = x_col_major.unsafe_ptr()
    _ = labels.unsafe_ptr()
    _ = labels_q.unsafe_ptr()
    _ = row_w_q.unsafe_ptr()
    # the serial walk raised its first failing tree's error; the lowest
    # failing task holds the lowest trees and stopped at its first
    for k in range(tasks):
        if failed[k]:
            raise Error(messages[k])
    for t in range(n):
        var tr = slots[t].take()
        # (lane w520-s4a) the scales the leaves' units and moments are in: the label scale 1 / inv_scale (times the
        # weight scale for a weighted fit, whose inv_scale is the label-to-weight ratio's reciprocal)
        var unit = weight_scale if len(row_w_q) > 0 else Float32(1)
        tr.label_scale = unit / inv_scale if inv_scale > Float32(0) else Float32(0)
        tr.weight_scale = weight_scale
        forest.trees.append(tr^)
    forest.n_trees = n_trees
    return forest^
