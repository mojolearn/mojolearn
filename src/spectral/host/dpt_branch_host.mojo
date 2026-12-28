# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The host column of the diffusion pseudotime's branchings (lane w1060): the units and the driver of
spectral/dpt_branch_words.mojo, every step split across the host's cores (one task per cell, sorted position or fixed
chunk); a fold over at most DPT_BRANCH_PARTS chunk words runs on the calling thread."""
from core.host_parallel import host_parallelize
from spectral.diffmap_words import DptPtr, dpt_distance_cell, dpt_weights
from spectral.dpt_branch_words import (
    DptBranchOps, DptMap, BranchI32, BranchI64, BranchU64, dpt_branch_chunk, dpt_branchings, dpt_extreme_unit,
    dpt_extreme_fold, dpt_rank_unit, dpt_gather_unit, dpt_pairs_unit, dpt_pairs_chunk, dpt_tau_state,
    dpt_criterion_chunk, dpt_criterion_fold, dpt_mark_unit, dpt_count_chunk, dpt_count_fold, dpt_relabel_unit,
    dpt_order_unit,
)


@always_inline
def _f(values: List[Float32], at: Int = 0) -> DptPtr:
    return DptPtr(unsafe_from_address=Int(values.unsafe_ptr()) + 4 * at)


@always_inline
def _i(values: List[Int32], at: Int = 0) -> BranchI32:
    return BranchI32(unsafe_from_address=Int(values.unsafe_ptr()) + 4 * at)


struct DptBranchHost(DptBranchOps):
    var map: DptMap
    var n: Int
    var dist: List[Float32]     # the rows of the four tips
    var label: List[Int32]
    var code: List[Int32]
    var rank: List[Int32]       # of the three tips
    var a: List[Float32]
    var b: List[Float32]
    var pairs: List[Int64]
    var sums: List[Int64]
    var state: List[UInt64]
    var best: List[Float32]
    var top: List[UInt64]
    var at: List[Int32]
    var counts: List[Int32]
    var result: List[Int32]

    def __init__(out self, map: DptMap, n: Int):
        var parts = (n + dpt_branch_chunk(n) - 1) // dpt_branch_chunk(n)
        self.map = map
        self.n = n
        self.dist = List[Float32](length=4 * n, fill=Float32(0))
        self.label = List[Int32](length=n, fill=Int32(0))
        self.code = List[Int32](length=n, fill=Int32(-1))
        self.rank = List[Int32](length=3 * n, fill=Int32(-1))
        self.a = List[Float32](length=n, fill=Float32(0))
        self.b = List[Float32](length=n, fill=Float32(0))
        self.pairs = List[Int64](length=4 * n, fill=Int64(0))
        self.sums = List[Int64](length=4 * parts, fill=Int64(0))
        self.state = List[UInt64](length=2, fill=UInt64(0))
        self.best = List[Float32](length=parts, fill=Float32(0))
        self.top = List[UInt64](length=parts, fill=UInt64(0))
        self.at = List[Int32](length=parts, fill=Int32(-1))
        self.counts = List[Int32](length=4 * parts, fill=Int32(0))
        self.result = List[Int32](length=4, fill=Int32(-1))

    def row(mut self, slot: Int, cell: Int) raises:
        var n = self.n
        var map = self.map
        var psi = DptPtr(unsafe_from_address=map.psi)
        var lam = DptPtr(unsafe_from_address=map.lam)
        var wts = DptPtr(unsafe_from_address=map.wts)
        var stride = map.stride
        var used = map.used
        var dst = _f(self.dist, slot * n)

        def distance(x: Int) {imm psi, imm lam, imm wts, imm dst, imm stride, imm used, imm cell}:
            dst.unsafe_store(x, dpt_distance_cell(psi, lam, wts, stride, used, cell, x))

        host_parallelize(distance, n, 4 * n * used)

    def extreme(mut self, by_code: Bool, id: Int, form: Int, least: Bool) raises -> Int:
        var n = self.n
        var chunk = dpt_branch_chunk(n)
        var parts = (n + chunk - 1) // chunk
        var ids = _i(self.code) if by_code else _i(self.label)
        var dist = _f(self.dist)
        var best = _f(self.best)
        var at = _i(self.at)

        def part(c: Int) {imm chunk, imm n, imm ids, imm id, imm form, imm least, imm dist, imm best, imm at}:
            dpt_extreme_unit(c, chunk, n, ids, id, form, least, dist, best, at)

        host_parallelize(part, parts, 4 * n)
        dpt_extreme_fold(parts, least, best, at, _i(self.result))
        return Int(self.result[0])

    def split_position(mut self, seg: Int, cells: Int, tip: Int) raises -> Int:
        var n = self.n
        var label = _i(self.label)
        var d = _f(self.dist, tip * n)
        var rank = _i(self.rank, tip * n)

        def ranked(x: Int) {imm n, imm label, imm seg, imm d, imm rank}:
            dpt_rank_unit(x, n, label, seg, d, rank)

        host_parallelize(ranked, n, 2 * cells * n)
        var da = _f(self.dist, ((tip + 1) % 3) * n)
        var db = _f(self.dist, ((tip + 2) % 3) * n)
        var a = _f(self.a)
        var b = _f(self.b)

        def gathered(x: Int) {imm rank, imm da, imm db, imm a, imm b}:
            dpt_gather_unit(x, rank, da, db, a, b)

        host_parallelize(gathered, n, 2 * n)
        var m = cells
        var pairs = BranchI64(unsafe_from_address=Int(self.pairs.unsafe_ptr()))

        def paired(i: Int) {imm m, imm a, imm b, imm pairs}:
            dpt_pairs_unit(i, m, a, b, pairs)

        host_parallelize(paired, m, 4 * m * m)
        var chunk = dpt_branch_chunk(m)
        var parts = (m + chunk - 1) // chunk
        var sums = BranchI64(unsafe_from_address=Int(self.sums.unsafe_ptr()))

        def summed(c: Int) {imm chunk, imm m, imm pairs, imm sums}:
            dpt_pairs_chunk(c, chunk, m, pairs, sums)

        host_parallelize(summed, parts, 4 * m)
        var state = BranchU64(unsafe_from_address=Int(self.state.unsafe_ptr()))
        dpt_tau_state(parts, m, pairs, sums, state)
        var top = BranchU64(unsafe_from_address=Int(self.top.unsafe_ptr()))
        var at = _i(self.at)

        def tried(c: Int) {imm chunk, imm m, imm pairs, imm sums, imm state, imm top, imm at}:
            dpt_criterion_chunk(c, chunk, m, pairs, sums, state, top, at)

        host_parallelize(tried, parts, 64 * m)
        dpt_criterion_fold(parts, state, top, at, _i(self.result))
        return Int(self.result[0])

    def mark(mut self, seg: Int, b0: Int, b1: Int, b2: Int) raises -> List[Int]:
        var n = self.n
        var label = _i(self.label)
        var rank = _i(self.rank)
        var code = _i(self.code)

        def marked(x: Int) {imm n, imm label, imm seg, imm b0, imm b1, imm b2, imm rank, imm code}:
            dpt_mark_unit(x, n, label, seg, b0, b1, b2, rank, code)

        host_parallelize(marked, n, 8 * n)
        var chunk = dpt_branch_chunk(n)
        var parts = (n + chunk - 1) // chunk
        var counts = _i(self.counts)

        def counted(c: Int) {imm chunk, imm n, imm code, imm counts}:
            dpt_count_chunk(c, chunk, n, code, counts)

        host_parallelize(counted, parts, 4 * n)
        dpt_count_fold(parts, counts, _i(self.result))
        var held = List[Int]()
        for p in range(4):  # small-loop(the four codes)
            held.append(Int(self.result[p]))
        return held^

    def relabel(mut self, s0: Int, s1: Int, s2: Int, s3: Int) raises:
        var code = _i(self.code)
        var label = _i(self.label)

        def named(x: Int) {imm code, imm s0, imm s1, imm s2, imm s3, imm label}:
            dpt_relabel_unit(x, code, s0, s1, s2, s3, label)

        host_parallelize(named, self.n, 2 * self.n)


def host_dpt_branches(eigenvalues: Int, eigenvectors: Int, n: Int, stride: Int, used: Int, root: Int,
                      branchings: Int, min_cells: Int, shift: Bool, pseudotime: List[Float32], answer: Int) raises:
    """The groups, the order and the order's cells of a map's branchings, n int32 words each at the host address
    `answer`, from the map's words (host_spectral_dpt's) and its pseudotimes."""
    var weights = dpt_weights(DptPtr(unsafe_from_address=eigenvalues), used)
    var map = DptMap(eigenvectors, eigenvalues, Int(weights.unsafe_ptr()), stride, used)
    var ops = DptBranchHost(map, n)
    _ = dpt_branchings(ops, map, n, root, branchings, min_cells, shift)
    var label = _i(ops.label)
    var pt = _f(pseudotime)
    var groups = BranchI32(unsafe_from_address=answer)
    var order = BranchI32(unsafe_from_address=answer + 4 * n)
    var indices = BranchI32(unsafe_from_address=answer + 8 * n)

    def ordered(x: Int) {imm n, imm label, imm pt, imm groups, imm order, imm indices}:
        dpt_order_unit(x, n, label, pt, groups, order, indices)

    host_parallelize(ordered, n, 4 * n * n)
    _ = len(weights)  # read by the rows and the driver above
    _ = len(ops.label)
