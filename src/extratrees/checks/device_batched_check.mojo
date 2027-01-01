# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DEVIATION 211's gate: the merged-frontier forest IS the per-tree forest.

`train_forest_classification_device` / `train_forest_regression_device` pop
work from EVERY in-flight tree's queue into one batch, so the launches that
ran once per tree per level run once per level for the whole forest. The
claim that makes this admissible is bit-identity BY CONSTRUCTION: every draw
is a pure function of `(seed, tree_id, node_id, feature_id)` and every row
range lives in its own tree's slot of one shared buffer. This file holds the
construction to its claim, node for node and leaf bit for leaf bit. Three fault
arms must turn it red (extratrees/checks/sabotage, rows in
tools/identity_lanes/trees.checks):

* w1084b_forest_scalar_tree stages every item in a merged batch with the
  FIRST item's tree id -- what an implementation that kept the per-launch scalar would
  silently do. The batch-first tree keeps its keys; every other tree draws
  the wrong thresholds and must MOVE.
* w1084b_forest_shared_row_base roots every tree's ranges at slot 0, so
  their partitions overwrite each other -- what losing the slot offsets
  would do. The forest must MOVE.
* w1084b_stage_skip_always keeps the first batch's tree ids and tie salts.

The multi-GROUP path (`row_slot_cap`) is also reached: a cap of two trees'
rows forces a five-tree forest through three sequential groups, and the
result must still be the per-tree forest.

A TRACED fit's stages carry the group's number, so its grouping may not
depend on what the device has free: section 7 (fault arm
w1399_traced_groups_ask_room).

The serial arm is `train_forest_*_device` called with ONE tree at a time --
one-tree batches on a fresh row buffer each -- and the merged arm for the
default configs is the PUBLIC `fit_*_device`, so the wiring from the fit
entry points through the merged trainer is what gets compared, not a private
path beside it.

NO DURATION IS TAKEN ANYWHERE IN THIS FILE.
"""

from std.os import getenv, setenv
from std.testing import assert_equal, assert_true
from max.gpu.host import DeviceContext

from core.device_room_bound import room_bound_cut, room_bound_set
from core.identity_trace import IdentityTrace, TRACE_ENV
from extratrees.host_estimator import quantize_labels_host
from extratrees.checks.fixtures import (
    Dataset as FixtureDataset,
    hashed_classification,
    hashed_regression,
)
from extratrees.impl.decisiontree.decisiontree import DecisionTreeParams
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    train_forest_classification_device,
    train_forest_regression_device,
    upload_dataset,
)
from extratrees.impl.randomforest.randomforest import (
    class_ids_for_host,
    fit_classification_device,
    fit_regression_device,
)


def column_major(fixture: FixtureDataset) -> List[Float32]:
    var out = List[Float32](
        length=fixture.n_rows * fixture.n_cols, fill=Float32(0.0)
    )
    for r in range(fixture.n_rows):
        for c in range(fixture.n_cols):
            out[c * fixture.n_rows + r] = fixture.value(r, c)
    return out^


def forest_diffs(
    got: List[TreeMetaDataNode[DType.float32]],
    want: List[TreeMetaDataNode[DType.float32]],
) raises -> Tuple[Int, Int]:
    """(nodes that differ, leaf values that differ), across the whole forest.

    Both arms are DEVICE builds, so the comparison is TOTAL: every
    `SparseTreeNode` field including `best_metric_val` (`==`), and every
    leaf value to the BIT. A tree-count or node-count mismatch counts every
    node of the larger tree as differing.
    """
    if len(got) != len(want):
        raise Error(
            "forest sizes differ: "
            + String(len(got))
            + " vs "
            + String(len(want))
        )
    var node_diffs = 0
    var leaf_diffs = 0
    for t in range(len(got)):
        if got[t].num_nodes() != want[t].num_nodes():
            node_diffs += got[t].num_nodes() + want[t].num_nodes()
            continue
        for i in range(got[t].num_nodes()):
            if not (got[t].sparsetree[i] == want[t].sparsetree[i]):
                node_diffs += 1
        if len(got[t].vector_leaf) != len(want[t].vector_leaf):
            leaf_diffs += len(got[t].vector_leaf) + len(want[t].vector_leaf)
            continue
        for i in range(len(got[t].vector_leaf)):
            if (
                got[t].vector_leaf[i].to_bits()
                != want[t].vector_leaf[i].to_bits()
            ):
                leaf_diffs += 1
    return (node_diffs, leaf_diffs)


def trees_mutually_differ(
    trees: List[TreeMetaDataNode[DType.float32]],
) -> Int:
    """How many trees differ from tree 0 -- the fixture-strength floor: a
    forest of copies could not detect the scalar-tree fault arm."""
    var moved = 0
    for t in range(1, len(trees)):
        if trees[t].num_nodes() != trees[0].num_nodes():
            moved += 1
            continue
        for i in range(trees[t].num_nodes()):
            if not (trees[t].sparsetree[i] == trees[0].sparsetree[i]):
                moved += 1
                break
    return moved


def serial_classification(
    ctx: DeviceContext,
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    n_trees: Int,
    seed: UInt64,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """The serial arm: one-tree batches, a fresh device row buffer each."""
    var x = column_major(fixture)
    var class_ids = class_ids_for_host(
        fixture.y, Int32(fixture.n_rows), Int32(fixture.n_classes)
    )
    var dev = upload_dataset(
        ctx,
        x,
        class_ids,
        Int32(fixture.n_rows),
        Int32(fixture.n_cols),
        Int32(fixture.n_classes),
    )
    var out = List[TreeMetaDataNode[DType.float32]]()
    for t in range(n_trees):
        var one = List[Int32]()
        one.append(Int32(t))
        var built = train_forest_classification_device(
            ctx, dev, params, one, seed
        )
        out.append(built[0].copy())
    return out^


def merged_classification(
    ctx: DeviceContext,
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    n_trees: Int,
    seed: UInt64,
    row_slot_cap: Int,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    var x = column_major(fixture)
    var class_ids = class_ids_for_host(
        fixture.y, Int32(fixture.n_rows), Int32(fixture.n_classes)
    )
    var dev = upload_dataset(
        ctx,
        x,
        class_ids,
        Int32(fixture.n_rows),
        Int32(fixture.n_cols),
        Int32(fixture.n_classes),
    )
    var ids = List[Int32]()
    for t in range(n_trees):
        ids.append(Int32(t))
    return train_forest_classification_device(
        ctx, dev, params, ids, seed, row_slot_cap
    )


def serial_regression(
    ctx: DeviceContext,
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    n_trees: Int,
    seed: UInt64,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    var x = column_major(fixture)
    var ql = quantize_labels_host(fixture.y, Int32(fixture.n_rows))
    var dev = upload_dataset(
        ctx, x, ql[0], Int32(fixture.n_rows), Int32(fixture.n_cols), 1
    )
    var out = List[TreeMetaDataNode[DType.float32]]()
    for t in range(n_trees):
        var one = List[Int32]()
        one.append(Int32(t))
        var built = train_forest_regression_device(
            ctx, dev, ql[1], params, one, seed
        )
        out.append(built[0].copy())
    return out^


def merged_regression(
    ctx: DeviceContext,
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    n_trees: Int,
    seed: UInt64,
    row_slot_cap: Int,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    var x = column_major(fixture)
    var ql = quantize_labels_host(fixture.y, Int32(fixture.n_rows))
    var dev = upload_dataset(
        ctx, x, ql[0], Int32(fixture.n_rows), Int32(fixture.n_cols), 1
    )
    var ids = List[Int32]()
    for t in range(n_trees):
        ids.append(Int32(t))
    return train_forest_regression_device(
        ctx, dev, ql[1], params, ids, seed, row_slot_cap
    )


def traced_stages(
    ctx: DeviceContext,
    fixture: FixtureDataset,
    params: DecisionTreeParams,
    regress: Bool,
    seed: UInt64,
    room_bytes: Int,
) raises -> List[String]:
    """What a traced fit of five trees records, a stage a line: its number,
    name, type and count (the hash is left out), with at most `room_bytes`
    bytes of room a batch (0: the device's own memory)."""
    var path = String(getenv("TMPDIR", "/tmp")) + "/mojolearn_et_groups.trace"
    _ = IdentityTrace.to_path(path)  # the file, emptied: a fit appends to it
    room_bound_set(room_bytes)
    _ = setenv(TRACE_ENV, path, True)
    try:
        if regress:
            _ = merged_regression(ctx, fixture, params, 5, seed, 1 << 26)
        else:
            _ = merged_classification(ctx, fixture, params, 5, seed, 1 << 26)
    finally:
        _ = setenv(TRACE_ENV, "", True)
        room_bound_set(0)
    var text = String("")
    with open(path, "r") as held:
        text = held.read()
    var stages = List[String]()
    for line in text.split("\n"):  # small-loop(a small fit's stages)
        var record = String(line)
        var words = record.split("\t")
        if len(words) == 5:
            # (the name first, so that a caller reads a group's number there)
            stages.append(String(words[1]) + " " + String(words[0]) + " " + String(words[2]) + " " + String(words[3]))
    return stages^


def run_checks() raises:
    var ctx = DeviceContext()
    print("[device] the batched forest on", ctx.name())
    var cells = 0
    comptime BIG_CAP = 1 << 26
    comptime SEED = UInt64(0x5EED_211)

    # ------------------------------------------------------------------
    # 1. CLASSIFICATION at the defaults, through the PUBLIC fit.
    # ------------------------------------------------------------------
    print("[classification] fit_classification_device vs one-tree builds")
    var clf = hashed_classification(0xA11CE, 240, 7, 3)
    var p = DecisionTreeParams()
    p.max_depth = 7
    var want = serial_classification(ctx, clf, p, 12, SEED)
    var strength = trees_mutually_differ(want)
    assert_true(
        strength >= 2,
        "fixture too weak: the 12 serial trees are near-copies and could"
        " not catch a lost tree id",
    )
    var got_forest = fit_classification_device(
        ctx,
        column_major(clf),
        clf.y,
        Int32(clf.n_rows),
        Int32(clf.n_cols),
        Int32(clf.n_classes),
        p,
        Int32(12),
        SEED,
    )
    var d = forest_diffs(got_forest.trees, want)
    cells += 12
    assert_equal(d[0], 0, "merged classification forest: nodes differ")
    assert_equal(d[1], 0, "merged classification forest: leaf bits differ")
    print(
        "    12 trees,",
        strength,
        "of 11 differ from tree 0; merged vs serial: 0 node diffs,"
        " 0 leaf-bit diffs",
    )

    # ------------------------------------------------------------------
    # 2. The scheduler under stress: a batch width SMALLER than the
    #    frontier, so cycles split trees across batches mid-level.
    # ------------------------------------------------------------------
    print("[batch width] max_batch_size=3 must not move a tree")
    var p3 = DecisionTreeParams()
    p3.max_depth = 6
    p3.max_batch_size = 3
    var want3 = serial_classification(ctx, clf, p3, 8, SEED)
    var got3 = merged_classification(
        ctx, clf, p3, 8, SEED, BIG_CAP
    )
    var d3 = forest_diffs(got3, want3)
    cells += 8
    assert_equal(d3[0], 0, "narrow-batch forest: nodes differ")
    assert_equal(d3[1], 0, "narrow-batch forest: leaf bits differ")
    print("    8 trees at width 3: identical")

    # ------------------------------------------------------------------
    # 3. max_leaves: the leaf budget is spent in each tree's own FIFO
    #    order, which merged scheduling must preserve.
    # ------------------------------------------------------------------
    print("[max_leaves] the budget's break order survives merging")
    var pl = DecisionTreeParams()
    pl.max_depth = 8
    pl.max_leaves = 9
    var wantl = serial_classification(ctx, clf, pl, 6, SEED)
    var gotl = merged_classification(
        ctx, clf, pl, 6, SEED, BIG_CAP
    )
    var dl = forest_diffs(gotl, wantl)
    cells += 6
    assert_equal(dl[0], 0, "max_leaves forest: nodes differ")
    assert_equal(dl[1], 0, "max_leaves forest: leaf bits differ")
    print("    6 trees at max_leaves=9: identical")

    # ------------------------------------------------------------------
    # 4. The multi-GROUP path: a row-slot cap of two trees' rows forces
    #    five trees through three sequential groups.
    # ------------------------------------------------------------------
    print("[groups] row_slot_cap at two trees: three groups, same forest")
    var wantg = serial_classification(ctx, clf, p, 5, SEED)
    var gotg = merged_classification(
        ctx, clf, p, 5, SEED, 2 * clf.n_rows
    )
    var dg = forest_diffs(gotg, wantg)
    cells += 5
    assert_equal(dg[0], 0, "grouped forest: nodes differ")
    assert_equal(dg[1], 0, "grouped forest: leaf bits differ")
    print("    5 trees in groups of 2: identical")

    # ------------------------------------------------------------------
    # 5. REGRESSION at the defaults, through the PUBLIC fit.
    # ------------------------------------------------------------------
    print("[regression] fit_regression_device vs one-tree builds")
    var reg = hashed_regression(0xB0B_BEE, 240, 6)
    var pr = DecisionTreeParams()
    pr.max_depth = 7
    var wantr = serial_regression(ctx, reg, pr, 10, SEED)
    var strengthr = trees_mutually_differ(wantr)
    assert_true(
        strengthr >= 2,
        "fixture too weak: the 10 serial regression trees are near-copies",
    )
    var ql = quantize_labels_host(reg.y, Int32(reg.n_rows))
    var gotr_forest = fit_regression_device(
        ctx,
        column_major(reg),
        ql[0],
        ql[1],
        Int32(reg.n_rows),
        Int32(reg.n_cols),
        pr,
        Int32(10),
        SEED,
    )
    var dr = forest_diffs(gotr_forest.trees, wantr)
    cells += 10
    assert_equal(dr[0], 0, "merged regression forest: nodes differ")
    assert_equal(dr[1], 0, "merged regression forest: leaf bits differ")
    print(
        "    10 trees,",
        strengthr,
        "of 9 differ from tree 0; merged vs serial: 0 node diffs,"
        " 0 leaf-bit diffs",
    )

    # ------------------------------------------------------------------
    # 6. REGRESSION, multi-GROUP: the trainer twin's own group loop.
    # ------------------------------------------------------------------
    print("[groups] regression, row_slot_cap at two trees")
    var wantrg = serial_regression(ctx, reg, pr, 5, SEED)
    var gotrg = merged_regression(ctx, reg, pr, 5, SEED, 2 * reg.n_rows)
    var drg = forest_diffs(gotrg, wantrg)
    cells += 5
    assert_equal(drg[0], 0, "grouped regression forest: nodes differ")
    assert_equal(drg[1], 0, "grouped regression forest: leaf bits differ")
    print("    5 trees in groups of 2: identical")

    # ------------------------------------------------------------------
    # 7. THE STAGES OF A TRACED FIT are the same on two devices of different
    #    memory (lanes w1390 and w1399). The second device is the bound of
    #    core/device_room_bound.mojo: room for two trees of 240 row slots
    #    (8 bytes a slot: 1920 bytes a tree), so an untraced fit of five
    #    trees grows them in three groups there and in one where nothing
    #    bounds it. A traced fit asks neither: one group, g0, on both.
    # ------------------------------------------------------------------
    print("[traced] the stages do not depend on the device's memory")
    for which in range(2):  # small-loop(the two trainers)
        var regress = which == 1
        var data = reg.copy() if regress else clf.copy()
        var asked = pr if regress else p
        var free = traced_stages(ctx, data, asked, regress, SEED, 0)
        var tight = traced_stages(ctx, data, asked, regress, SEED, 2 * 8 * data.n_rows)
        assert_true(len(free) > 2, "the traced fit recorded no stage")
        assert_equal(len(free), len(tight), "the traced stages differ in number")
        for i in range(len(free)):  # small-loop(a small fit's stages)
            assert_equal(free[i], tight[i], "a traced stage's name depends on the device's memory")
        for i in range(len(tight)):  # small-loop(a small fit's stages)
            assert_true(not tight[i].startswith("g1."), "a traced fit was cut into groups by the device's memory")
    # ... and the bound is one: the same fit, untraced, asks under it, is cut, and grows the same trees
    room_bound_set(2 * 8 * clf.n_rows)
    try:
        var cut_forest = merged_classification(ctx, clf, p, 5, SEED, BIG_CAP)
        assert_true(room_bound_cut() > 0, "an untraced fit did not ask for its room")
        var dc = forest_diffs(cut_forest, wantg)
        assert_equal(dc[0], 0, "the forest grown in the room of two trees: nodes differ")
        assert_equal(dc[1], 0, "the forest grown in the room of two trees: leaf bits differ")
    finally:
        room_bound_set(0)
    cells += 5
    print("    both trainers: the same stages")

    print("device_batched: ", cells, "cells")
    print("device_batched_check: PASS")
