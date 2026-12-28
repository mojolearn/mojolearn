# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The weighted and the stratified draw of rows on the host's cores: resample/drawn_rows.mojo's steps over the same bodies
(resample/draw_cells.mojo), each step's nodes, places or slots split into tasks. Every one writes its own word, so the split
moves no row. HOST ONLY: nothing here imports `max.gpu`.

CARE: once per call. No state."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.resample_index_map import (
    RESAMPLE_KIND_UTILS_PERMUTE, RESAMPLE_KIND_UTILS_REPLACE, draw_permutation_key, resample_key, utils_validate,
)
from resample.draw_cells import (
    DRAWN_STRATIFIED, DRAW_TREE, I32P, I64P, U64P, class_key, class_start, stratified_firsts, stratified_row, tree_counts,
    tree_node, tree_plan, tree_words, weight_places, weighted_row, weights_refused,
)
from resample.host.resample_host import host_permutation_order


def _i32(values: List[Int32]) -> I32P:
    """A list's words as the shared bodies take them (core/host_predict_threads.mojo `host_list_ptr`'s form): the list is named
    after the last body that reads or writes it."""
    return rebind[I32P](values.unsafe_ptr())


def _u64(values: List[UInt64]) -> U64P:
    """`_i32` of 64-bit words."""
    return rebind[U64P](values.unsafe_ptr())


def _tree[FIXED: Bool](tree: U64P, weights: U64P, counts: List[Int], plan: List[Int64], top: Int, places: Int):
    """Every level above the weights."""
    for k in range(1, len(counts)):  # driver-loop: over the tree's levels (at most six)
        var nodes = counts[k]
        var children = counts[k - 1]
        var src = Int(plan[2 * k])
        var dst = Int(plan[2 + 2 * k])
        var leaf = k == 1
        var tasks = host_predict_task_count_work(nodes, children)
        var chunk = host_predict_chunk(nodes, tasks)

        def _nodes(t: Int) {imm tree, imm weights, imm src, imm dst, imm children, imm nodes, imm chunk, imm leaf, imm top,
                            imm places}:
            for i in range(t * chunk, min((t + 1) * chunk, nodes)):  # native data loop (one task's nodes)
                if leaf:
                    tree_node[FIXED, True](i, tree, weights, src, dst, children, top, places)
                else:
                    tree_node[FIXED, False](i, tree, weights, src, dst, children, top, places)

        host_parallelize(_nodes, tasks)


def _weighted(rows: I32P, n: Int, count: Int, seed: UInt64, rule: Int) raises:
    var counts = tree_counts(n)
    var plan = tree_plan(counts)
    var tree = List[UInt64](length=tree_words(counts), fill=UInt64(0))
    var tp = _u64(tree)
    var wp = U64P(unsafe_from_address=rule)
    _tree[False](tp, wp, counts, plan, 0, 0)
    var code = tree[len(tree) - 1]
    weights_refused(code)
    var top = Int(code)
    var places = weight_places(n)
    _tree[True](tp, wp, counts, plan, top, places)
    var pp = rebind[I64P](plan.unsafe_ptr())
    var key = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE)
    var tasks = host_predict_task_count_work(count, count * DRAW_TREE * (len(counts) - 1))
    var chunk = host_predict_chunk(count, tasks)

    def _draws(t: Int) {imm rows, imm tp, imm wp, imm pp, imm key, imm count, imm chunk, imm top, imm places}:
        for i in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (one task's positions)
            rows.unsafe_store(i, weighted_row(key, i, tp, wp, pp, top, places))

    host_parallelize(_draws, tasks)
    _ = len(tree)  # read through their addresses above
    _ = len(plan)


def _words(key: UInt64, n: Int) -> List[UInt64]:
    """Each place's random word."""
    var keys = List[UInt64](length=n, fill=UInt64(0))
    var kp = _u64(keys)
    var tasks = host_predict_task_count_work(n, 32 * n)
    var chunk = host_predict_chunk(n, tasks)

    def _draw(t: Int) {imm kp, imm key, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (one task's places)
            kp.unsafe_store(i, draw_permutation_key(key, 0, i))

    host_parallelize(_draw, tasks)
    return keys^


def _sorted(keys: List[UInt64]) -> List[Int32]:
    """The places 0 .. n - 1 in the order of their keys."""
    var n = len(keys)
    var a = List[Int32](length=n, fill=Int32(0))
    var b = List[Int32](length=n, fill=Int32(0))
    if host_permutation_order(_u64(keys), n, _i32(a), _i32(b)):
        _ = len(b)  # written through its address above
        return a^
    _ = len(a)
    return b^


def _stratified(rows: I32P, n: Int, count: Int, replace: Bool, seed: UInt64, rule: Int, classes: Int) raises:
    var draw = resample_key(seed, RESAMPLE_KIND_UTILS_REPLACE if replace else RESAMPLE_KIND_UTILS_PERMUTE)
    var codes = I32P(unsafe_from_address=rule)
    var ranks = List[Int32](length=1 if replace else n, fill=Int32(0))
    var rp = _i32(ranks)
    var tasks = host_predict_task_count_work(n, 4 * n)
    var chunk = host_predict_chunk(n, tasks)
    if not replace:
        var words = _words(draw, n)
        var drawn = _sorted(words)
        var dp = _i32(drawn)

        def _rank(t: Int) {imm rp, imm dp, imm n, imm chunk}:
            for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (one task's places)
                rp.unsafe_store(Int(dp.unsafe_load(i)), Int32(i))

        host_parallelize(_rank, tasks)
        _ = len(drawn)  # read through its address above
    var keys = List[UInt64](length=n, fill=UInt64(0))
    var kp = _u64(keys)

    def _key(t: Int) {imm kp, imm codes, imm rp, imm replace, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (one task's rows)
            kp.unsafe_store(i, class_key(codes.unsafe_load(i), i if replace else Int(rp.unsafe_load(i))))

    host_parallelize(_key, tasks)
    var order = _sorted(keys)
    var op = _i32(order)
    var starts = List[Int32](length=classes + 1, fill=Int32(n))
    var sp = _i32(starts)

    def _start(t: Int) {imm sp, imm op, imm codes, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # native data loop (one task's places)
            class_start(i, op, codes, sp)

    host_parallelize(_start, tasks)
    var firsts = stratified_firsts(starts, n, count)
    var fp = _i32(firsts)
    var last = _words(resample_key(draw, RESAMPLE_KIND_UTILS_PERMUTE), count)
    var places = _sorted(last)
    var pp = _i32(places)
    var chosen = List[Int32](length=count, fill=Int32(0))
    var cp = _i32(chosen)
    var slots = host_predict_task_count_work(count, 32 * count)
    var slot_chunk = host_predict_chunk(count, slots)

    def _slot(t: Int) {imm cp, imm op, imm sp, imm fp, imm classes, imm replace, imm draw, imm count, imm slot_chunk}:
        for o in range(t * slot_chunk, min((t + 1) * slot_chunk, count)):  # native data loop (one task's slots)
            cp.unsafe_store(o, stratified_row(draw, o, op, sp, fp, classes, replace))

    host_parallelize(_slot, slots)

    def _shuffled(t: Int) {imm rows, imm cp, imm pp, imm count, imm slot_chunk}:
        for o in range(t * slot_chunk, min((t + 1) * slot_chunk, count)):  # native data loop (one task's slots)
            rows.unsafe_store(o, cp.unsafe_load(Int(pp.unsafe_load(o))))

    host_parallelize(_shuffled, slots)
    _ = len(ranks)  # read through their addresses above
    _ = len(keys)
    _ = len(order)
    _ = len(starts)
    _ = len(firsts)
    _ = len(places)
    _ = len(chosen)


def host_drawn_rows(n: Int, count: Int, mode: Int, seed: UInt64, classes: Int, rule: Int) raises -> List[Int32]:
    """The row numbers of `drawn_rows_device`."""
    var replace = mode != DRAWN_STRATIFIED
    utils_validate(n, count, replace)
    var rows = List[Int32](length=count, fill=Int32(0))
    if (mode & DRAWN_STRATIFIED) != 0:
        _stratified(_i32(rows), n, count, replace, seed, rule, classes)
    else:
        _weighted(_i32(rows), n, count, seed, rule)
    return rows^
