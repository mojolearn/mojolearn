# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TreeSHAP on the host, for the CPU-only binding (bindings/_mojolearn_x_trees_host.mojo)
and the CPU verification column: the units of xtrees/shap.mojo in the stage
order of xtrees/shap_device.mojo, so its bits are the GPU columns' bits.
The unit loops are split over host tasks; every unit writes its own cells
(the integer atomics of the cover and the meta words are order free), so the
task count moves no bit. GPU installs never import this file."""
from core.host_lanes import host_row_tasks
from core.host_parallel import host_parallelize
from xtrees.shap import (
    F32P, I32P, SHAP_META_BAD, SHAP_META_WORDS, SHAP_PATH_WIDTHS,
    shap_parent_unit, shap_depth_unit, shap_cover_unit, shap_slot_unit, shap_ev_part_unit, shap_ev_fold_unit,
    shap_tree_unit, shap_fold_unit, shap_inter_tree_unit, shap_inter_fold_unit, shap_inter_diag_unit,
)

comptime _BUF_FLOATS = 32 * 1024 * 1024


struct _HostForest(Movable):
    var parent: List[Int32]
    var slot: List[Int32]
    var meta: List[Int32]

    def __init__(out self, forest: List[Int], d: Int, n_trees: Int, n_nodes: Int):
        self.parent = List[Int32](length=max(n_nodes, 1), fill=-1)
        self.slot = List[Int32](length=max(n_trees * d, 1), fill=0)
        self.meta = List[Int32](length=SHAP_META_WORDS, fill=0)
        var offsets = I32P(unsafe_from_address=forest[0])
        var colid = I32P(unsafe_from_address=forest[1])
        var left = I32P(unsafe_from_address=forest[3])
        var parent = self.parent.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var slot = self.slot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var meta = self.meta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        # lane audit-devices (2026-11-29): the device's units (one per node, then one per tree), split over host
        # tasks as the rest of this file is (were two serial loops); a node's mark store writes 1 whatever the order
        # and the meta words are integer maxima, so the task count moves no bit.
        def _parent(u: Int) {imm offsets, imm n_trees, imm colid, imm left, imm d, imm parent, imm slot, imm meta}:
            shap_parent_unit(u, offsets, n_trees, colid, left, d, parent, slot, meta)
        _tasks_over(_parent, n_nodes, 16)
        def _slot(t: Int) {imm d, imm slot, imm meta}:
            shap_slot_unit(t, d, slot, meta)
        _tasks_over(_slot, n_trees, d)

    def ptr(mut self, which: Int) -> I32P:
        if which == 0:
            return self.parent.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if which == 1:
            return self.slot.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        return self.meta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _tasks_over[FuncType: def(Int) -> None](ref func: FuncType, units: Int, work: Int):
    """func(u) for u in [0, units), split over host tasks."""
    var tasks = host_row_tasks(units, work)
    var chunk = (units + tasks - 1) // max(tasks, 1)
    def _run(task: Int) {imm func, imm chunk, imm units}:
        for u in range(task * chunk, min(units, (task + 1) * chunk)):
            func(u)
    if tasks <= 1:
        _run(0)
    else:
        host_parallelize(_run, tasks)


def _count_covers(forest: List[Int], bg: Int, cover: I32P, meta: I32P, nb: Int, d: Int, n_trees: Int, per: Int):
    """The cover stage of `shap_prepare` (nb >= 1 background rows at bg): +1 on every node a row's walk visits,
    split over host tasks (integer atomics: the task count moves no bit)."""
    var offsets = I32P(unsafe_from_address=forest[0])
    var colid = I32P(unsafe_from_address=forest[1])
    var quesval = F32P(unsafe_from_address=forest[2])
    var left = I32P(unsafe_from_address=forest[3])
    var x = F32P(unsafe_from_address=bg)
    def _cover(u: Int) {imm nb, imm offsets, imm colid, imm quesval, imm left, imm x, imm d, imm cover, imm meta}:
        shap_cover_unit(u, nb, offsets, colid, quesval, left, x, d, cover, meta)
    _tasks_over(_cover, n_trees * nb, per)


def shap_prepare(forest: List[Int], tscale: Int, bg: Int, cover_out: Int, ev: Int, meta_out: Int, nb: Int, d: Int,
                 n_trees: Int, k: Int, n_nodes: Int) raises:
    """xtrees/shap_device.mojo `shap_prepare`, on the host. `nb` 0: the covers are GIVEN in cover_out (each node's
    training row count, shap's path-dependent `node_sample_weight`) and are not counted; the stages after the count
    are the same units in the same order."""
    var fo = _HostForest(forest, d, n_trees, n_nodes)
    var offsets = I32P(unsafe_from_address=forest[0])
    var left = I32P(unsafe_from_address=forest[3])
    var leaves = F32P(unsafe_from_address=forest[4])
    var ts = F32P(unsafe_from_address=tscale)
    var cover = I32P(unsafe_from_address=cover_out)
    var meta = fo.ptr(2)
    var parent = fo.ptr(0)
    # lane audit-devices (2026-11-29): the device's stages in its order, each stage's independent units split over
    # host tasks (were serial loops; the cover counts are integer atomics, every other unit writes its own cells,
    # so the task count moves no bit).
    var per = max(n_nodes // max(n_trees, 1), 1)
    def _zero(u: Int) {imm cover}:
        cover[unsafe_offset=u] = 0
    if nb > 0:
        _tasks_over(_zero, n_nodes, 1)
    def _depth(u: Int) {imm offsets, imm n_trees, imm parent, imm meta}:
        shap_depth_unit(u, offsets, n_trees, parent, meta)
    _tasks_over(_depth, n_nodes, 16 * per)
    if nb > 0:
        # the covers counted from the background (the given-covers form skips this stage: nb 0)
        _count_covers(forest, bg, cover, meta, nb, d, n_trees, per)
    var part = List[Float32](length=max(n_trees * k, 1), fill=0.0)
    var pp = part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    def _part(u: Int) {imm k, imm offsets, imm left, imm leaves, imm cover, imm ts, imm pp}:
        shap_ev_part_unit(u, k, offsets, left, leaves, cover, ts, pp)
    _tasks_over(_part, n_trees * k, per)
    var e = F32P(unsafe_from_address=ev)
    def _fold(j: Int) {imm n_trees, imm k, imm pp, imm e}:
        shap_ev_fold_unit(j, n_trees, k, pp, e)
    _tasks_over(_fold, k, n_trees)
    if fo.meta[SHAP_META_BAD] != 0:
        raise Error("x_trees tree_shap: malformed tree (reason " + String(fo.meta[SHAP_META_BAD]) + ")")
    var mo = I32P(unsafe_from_address=meta_out)
    for i in range(SHAP_META_WORDS):
        mo[unsafe_offset=i] = fo.meta[i]
    _ = part^
    _ = fo^


def tree_shap_values(forest: List[Int], tscale: Int, cover_in: Int, x: Int, phi: Int, n: Int, d: Int, n_trees: Int,
                     k: Int, n_nodes: Int, slots: Int, width: Int) raises:
    var fo = _HostForest(forest, d, n_trees, n_nodes)
    _tree_shap_values_on(fo, forest, tscale, cover_in, x, phi, n, d, n_trees, k, n_nodes, slots, width)
    _ = fo^


def _tree_shap_values_on(mut fo: _HostForest, forest: List[Int], tscale: Int, cover_in: Int, x: Int, phi: Int,
                         n: Int, d: Int, n_trees: Int, k: Int, n_nodes: Int, slots: Int, width: Int) raises:
    var offsets = I32P(unsafe_from_address=forest[0])
    var colid = I32P(unsafe_from_address=forest[1])
    var quesval = F32P(unsafe_from_address=forest[2])
    var left = I32P(unsafe_from_address=forest[3])
    var leaves = F32P(unsafe_from_address=forest[4])
    var ts = F32P(unsafe_from_address=tscale)
    var cover = I32P(unsafe_from_address=cover_in)
    var parent = fo.ptr(0)
    var slot = fo.ptr(1)
    var meta = fo.ptr(2)
    var out = F32P(unsafe_from_address=phi)
    var sl = max(slots, 1)
    var rows = max(1, min(n, _BUF_FLOATS // (n_trees * sl * k)))
    var buf = List[Float32](length=max(rows * n_trees * sl * k, 1), fill=0.0)
    var bp = buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var nodes = Int(offsets[unsafe_offset=n_trees])
    var r0 = 0
    while r0 < n:
        var rc = min(rows, n - r0)
        var xp = F32P(unsafe_from_address=x + r0 * d * 4)
        comptime for wi in range(SHAP_PATH_WIDTHS):
            comptime W = 8 << wi
            if width == W:
                def _tree(u: Int) {imm rc, imm d, imm k, imm sl, imm offsets, imm colid, imm quesval, imm left,
                                   imm leaves, imm parent, imm cover, imm ts, imm slot, imm xp, imm bp, imm meta}:
                    shap_tree_unit[W](u, rc, d, k, sl, offsets, colid, quesval, left, leaves, parent, cover, ts,
                                      slot, xp, bp, meta)
                _tasks_over(_tree, n_trees * rc, 64 * max(nodes // max(n_trees, 1), 1))
        def _fold(u: Int) {imm r0, imm rc, imm n_trees, imm d, imm k, imm sl, imm slot, imm bp, imm out}:
            shap_fold_unit(u, r0, rc, n_trees, d, k, sl, slot, bp, out)
        _tasks_over(_fold, d * k * rc, n_trees)
        r0 += rc
    if fo.meta[SHAP_META_BAD] != 0:
        raise Error("x_trees tree_shap: malformed tree (reason " + String(fo.meta[SHAP_META_BAD]) + ")")
    _ = buf^


def tree_shap_interactions(forest: List[Int], tscale: Int, cover_in: Int, x: Int, dst: Int, n: Int, d: Int,
                           n_trees: Int, k: Int, n_nodes: Int, slots: Int, width: Int) raises:
    """The SHAP interaction values of the n rows of x into dst (Float32 n x
    d x d x k; lane shap-interact-1): xtrees/shap_device.mojo
    `tree_shap_interactions` on the host, the same units in the same stage
    order, so the same bits. Per row chunk: the interaction tree unit (tree x
    row), the values fold and the interaction fold; then the diagonal unit
    over every row. A new entry: `tree_shap_values` is unchanged."""
    var fo = _HostForest(forest, d, n_trees, n_nodes)
    var offsets = I32P(unsafe_from_address=forest[0])
    var colid = I32P(unsafe_from_address=forest[1])
    var quesval = F32P(unsafe_from_address=forest[2])
    var left = I32P(unsafe_from_address=forest[3])
    var leaves = F32P(unsafe_from_address=forest[4])
    var ts = F32P(unsafe_from_address=tscale)
    var cover = I32P(unsafe_from_address=cover_in)
    var parent = fo.ptr(0)
    var slot = fo.ptr(1)
    var meta = fo.ptr(2)
    var dp = F32P(unsafe_from_address=dst)
    var sl = max(slots, 1)
    var per_row = n_trees * sl * k * (1 + sl)
    var rows = max(1, min(n, _BUF_FLOATS // per_row))
    var vbuf = List[Float32](length=max(rows * n_trees * sl * k, 1), fill=0.0)
    var ibuf = List[Float32](length=max(rows * n_trees * sl * sl * k, 1), fill=0.0)
    var phi = List[Float32](length=max(n * d * k, 1), fill=0.0)
    var vp = vbuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ip = ibuf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pp = phi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var nodes = Int(offsets[unsafe_offset=n_trees])
    var r0 = 0
    while r0 < n:
        var rc = min(rows, n - r0)
        var xp = F32P(unsafe_from_address=x + r0 * d * 4)
        comptime for wi in range(SHAP_PATH_WIDTHS):
            comptime W = 8 << wi
            if width == W:
                def _tree(u: Int) {imm rc, imm d, imm k, imm sl, imm offsets, imm colid, imm quesval, imm left,
                                   imm leaves, imm parent, imm cover, imm ts, imm slot, imm xp, imm vp, imm ip,
                                   imm meta}:
                    shap_inter_tree_unit[W](u, rc, d, k, sl, offsets, colid, quesval, left, leaves, parent, cover,
                                            ts, slot, xp, vp, ip, meta)
                _tasks_over(_tree, n_trees * rc, 64 * sl * max(nodes // max(n_trees, 1), 1))
        def _fold(u: Int) {imm r0, imm rc, imm n_trees, imm d, imm k, imm sl, imm slot, imm vp, imm pp}:
            shap_fold_unit(u, r0, rc, n_trees, d, k, sl, slot, vp, pp)
        _tasks_over(_fold, d * k * rc, n_trees)
        def _ifold(u: Int) {imm r0, imm rc, imm n_trees, imm d, imm k, imm sl, imm slot, imm offsets, imm ip,
                            imm dp}:
            shap_inter_fold_unit(u, r0, rc, n_trees, d, k, sl, slot, False, offsets, ip, dp)
        _tasks_over(_ifold, d * d * k * rc, n_trees)
        r0 += rc
    def _diag(u: Int) {imm d, imm k, imm pp, imm dp}:
        shap_inter_diag_unit(u, d, k, pp, dp)
    _tasks_over(_diag, n * d * k, d)
    if fo.meta[SHAP_META_BAD] != 0:
        raise Error("x_trees tree_shap: malformed tree (reason " + String(fo.meta[SHAP_META_BAD]) + ")")
    _ = vbuf^
    _ = ibuf^
    _ = phi^
    _ = fo^
