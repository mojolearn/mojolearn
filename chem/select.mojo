# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Butina clustering and MaxMin diversity picking on fingerprint distances (lane nf-chem, 2026-12-01). Host column
only (`device="cpu"`; a GPU call is refused by name): both are greedy, one decision after another, each depending
on the last. The O(n^2) distance work is split across the host's cores; what stays serial is the greedy pass
itself (Butina: O(neighbour pairs); MaxMin: one fold of block winners per pick).

THE DISTANCES are x_neighbors/fp_cells.mojo `fp_value` (dist=1): the Tanimoto distance (|a|b| - |a&b|) / |a|b| of
packed rows (exact integer counts, one correctly rounded float32 division) or the MinMax distance of float32 count
rows, exactly as `fingerprint_distances` returns them. Every decision below is made on those float32 words.

BUTINA (RDKit's rdkit.ML.Cluster.Butina.ClusterData with reordering=False): j is a neighbour of i when i != j and
d(i, j) <= dist_thresh (the threshold rounded once to float32). Points are visited by neighbour count DESCENDING,
THE TIE RULE being the HIGHER index first (RDKit sorts (count, index) pairs in reverse); a point not yet taken
opens a cluster: itself (the centroid) then its neighbours not yet taken, ascending. Clusters are returned in the
order they open.

MAXMIN (RDKit's MaxMinPicker.LazyBitVectorPick): after the first picks, each pick is the point not yet picked whose
smallest distance to the picked points is the largest; THE TIE RULE: the lowest index. The first pick, when the
caller gives none, is drawn from the counter-based stream core/resample_index_map.mojo `draw_row_index` under
`resample_key(seed, CHEM_KIND_MAXMIN)` at position (0, 0): a pure function of the seed and n.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.resample_index_map import draw_row_index, resample_key
from x_neighbors.fp_cells import FP, IP, BP, fp_value, fp_word_bytes, fp_row_bytes
from chem.scan import LP, CHEM_SCAN_BLOCK

#: The kind byte of the MaxMin first pick's stream (beside core/resample_index_map.mojo's kinds 1 .. 7; the
#: integrator records it in that file's list: chem/REGISTRATION.md).
comptime CHEM_KIND_MAXMIN: UInt64 = 0x434D

comptime SELECT_GRAIN = 64
"""Rows per host task: a row's work is n distance cells, so 64 rows outweigh a pool hop at every n worth splitting."""


@always_inline
def _tasks(count: Int, grain: Int) -> Int:
    return (count + grain - 1) // grain if count > 0 else 0


struct ButinaResult(Movable):
    """The clusters, concatenated: cluster c is members[starts[c] .. starts[c + 1]), its centroid first."""
    var members: List[Int32]
    var starts: List[Int32]

    def __init__(out self, var members: List[Int32], var starts: List[Int32]):
        self.members = members^
        self.starts = starts^


def host_butina(x_addr: Int, n: Int, width: Int, metric: Int, thresh: Float32) -> ButinaResult:
    """Butina clusters of the n rows at x_addr (module docstring)."""
    var px = BP(unsafe_from_address=x_addr)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x_addr, x_addr)
    var cnt = List[Int32](length=max(n, 1), fill=Int32(0))
    var pc = IP(unsafe_from_address=Int(cnt.unsafe_ptr()))

    def count_task(k: Int) {imm px, imm pc, imm n, imm width, imm word, imm metric, imm thresh}:
        var lo = k * SELECT_GRAIN
        var hi = min(lo + SELECT_GRAIN, n)
        for i in range(lo, hi):  # the task's rows in ascending order
            var c = 0
            for j in range(n):
                if j != i and fp_value(px, i, px, j, width, word, metric, 1) <= thresh:
                    c += 1
            pc[i] = Int32(c)

    host_parallelize(count_task, _tasks(n, SELECT_GRAIN))
    # neighbour list offsets: a running sum over the rows (serial by nature, O(n))
    var off = List[Int](length=n + 1, fill=0)
    var most = 0
    for i in range(n):
        off[i + 1] = off[i] + Int(cnt[i])
        if Int(cnt[i]) > most:
            most = Int(cnt[i])
    var nbr = List[Int32](length=max(off[n], 1), fill=Int32(0))
    var pn = IP(unsafe_from_address=Int(nbr.unsafe_ptr()))
    var po = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(off.unsafe_ptr()))

    def fill_task(k: Int) {imm px, imm pn, imm po, imm n, imm width, imm word, imm metric, imm thresh}:
        var lo = k * SELECT_GRAIN
        var hi = min(lo + SELECT_GRAIN, n)
        for i in range(lo, hi):  # the task's rows in ascending order
            var at = po[i]
            for j in range(n):  # ascending: each list is in ascending index order
                if j != i and fp_value(px, i, px, j, width, word, metric, 1) <= thresh:
                    pn[at] = Int32(j)
                    at += 1

    host_parallelize(fill_task, _tasks(n, SELECT_GRAIN))
    # the visiting order: counts descending, the higher index first among equal counts (a counting sort)
    var bucket = List[Int](length=most + 2, fill=0)
    for i in range(n):
        bucket[Int(cnt[i])] += 1
    var start = List[Int](length=most + 2, fill=0)
    var run = 0
    var c = most
    while c >= 0:
        start[c] = run
        run += bucket[c]
        c -= 1
    var order = List[Int32](length=max(n, 1), fill=Int32(0))
    var i2 = n - 1
    while i2 >= 0:  # descending index: within a count the higher index comes first
        var cc = Int(cnt[i2])
        order[start[cc]] = Int32(i2)
        start[cc] += 1
        i2 -= 1
    # the greedy pass (serial by nature)
    var seen = List[Bool](length=max(n, 1), fill=False)
    var members = List[Int32]()
    var starts = List[Int32]()
    for k in range(n):
        var idx = Int(order[k])
        if seen[idx]:
            continue
        starts.append(Int32(len(members)))
        members.append(Int32(idx))
        seen[idx] = True
        for e in range(off[idx], off[idx + 1]):
            var j = Int(nbr[e])
            if not seen[j]:
                members.append(Int32(j))
                seen[j] = True
    starts.append(Int32(len(members)))
    _ = cnt^
    _ = nbr^
    _ = off^
    return ButinaResult(members^, starts^)


def host_maxmin(
    x_addr: Int, n: Int, width: Int, metric: Int, pick_size: Int, first: List[Int], seed: UInt64,
) -> List[Int32]:
    """MaxMin picks of the n rows at x_addr (module docstring). `first` holds the caller's first picks (distinct,
    in range: admitted by the door); pick_size <= n."""
    var px = BP(unsafe_from_address=x_addr)
    var word = fp_word_bytes(fp_row_bytes(metric, width), x_addr, x_addr)
    var mind = List[Float32](length=max(n, 1), fill=inf[DType.float32]())
    var taken = List[Int32](length=max(n, 1), fill=Int32(0))
    var nblocks = _tasks(n, CHEM_SCAN_BLOCK)
    var best_v = List[Float32](length=max(nblocks, 1), fill=Float32(-1))
    var best_i = List[Int32](length=max(nblocks, 1), fill=Int32(-1))
    var pm = FP(unsafe_from_address=Int(mind.unsafe_ptr()))
    var pt = IP(unsafe_from_address=Int(taken.unsafe_ptr()))
    var pbv = FP(unsafe_from_address=Int(best_v.unsafe_ptr()))
    var pbi = IP(unsafe_from_address=Int(best_i.unsafe_ptr()))
    var picks = List[Int32]()
    for p in first:
        picks.append(Int32(p))
    if len(picks) == 0 and pick_size > 0:
        var key = resample_key(seed, CHEM_KIND_MAXMIN)
        picks.append(draw_row_index(key, 0, 0, Int32(n)))
    var applied = 0
    while True:
        # fold every pick not yet applied into the smallest distances, and find each block's winner
        var lo_pick = applied
        var hi_pick = len(picks)
        var pp = IP(unsafe_from_address=Int(picks.unsafe_ptr()))
        for q in range(lo_pick, hi_pick):
            pt[Int(picks[q])] = 1

        def block_task(b: Int) {imm px, imm pm, imm pt, imm pbv, imm pbi, imm pp, imm lo_pick, imm hi_pick, imm n,
                                 imm width, imm word, imm metric}:
            var lo = b * CHEM_SCAN_BLOCK
            var hi = min(lo + CHEM_SCAN_BLOCK, n)
            var bv = Float32(-1)
            var bi = Int32(-1)
            for i in range(lo, hi):  # ascending: a strict > keeps the lowest index of a block's maxima
                var v = pm[i]
                for q in range(lo_pick, hi_pick):
                    var d = fp_value(px, i, px, Int(pp[q]), width, word, metric, 1)
                    if d < v:
                        v = d
                pm[i] = v
                if pt[i] == 0 and v > bv:
                    bv = v
                    bi = Int32(i)
            pbv[b] = bv
            pbi[b] = bi

        host_parallelize(block_task, nblocks)
        applied = hi_pick
        if len(picks) >= pick_size:
            break
        # the blocks in ascending order, strict >: the lowest index among the largest smallest distances
        var win_v = Float32(-1)
        var win_i = -1
        for b in range(nblocks):
            if Int(best_i[b]) >= 0 and best_v[b] > win_v:
                win_v = best_v[b]
                win_i = Int(best_i[b])
        if win_i < 0:
            break
        picks.append(Int32(win_i))
    _ = mind^
    _ = taken^
    _ = best_v^
    _ = best_i^
    return picks^
