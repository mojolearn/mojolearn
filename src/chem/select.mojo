# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Butina clustering and MaxMin diversity picking on fingerprint distances (lane nf-chem, 2026-12-01; parallel form
and device column lane cov-nf-d, 2026-12-01). ONE BODY PER STEP: every step below is an `@always_inline` item that
the host loops (`host_butina_into`, `host_maxmin_into`, across the host's cores) and the device kernels
(chem/chem_dev.mojo `dev_butina`, `dev_maxmin`, one thread per item) both call, so both columns write the same
words. Every value is an exact integer or a float32 distance word compared, never summed.

THE DISTANCES are x_neighbors/fp_cells.mojo `fp_value` (dist=1): the Tanimoto distance (|a|b| - |a&b|) / |a|b| of
packed rows (exact integer counts, one correctly rounded float32 division) or the MinMax distance of float32 count
rows, exactly as `fingerprint_distances` returns them. Both are symmetric word for word (d(i, j) == d(j, i): the
counts are symmetric and MinMax takes min / max per feature in the same ascending order), which the parallel Butina
below relies on. The popcount word width does not change a count (fp_word_bytes), so the device's word (from the
row size alone) and the host's (from the addresses) give the same distances.

BUTINA (RDKit's rdkit.ML.Cluster.Butina.ClusterData with reordering=False): j is a neighbour of i when i != j and
d(i, j) <= dist_thresh (the threshold rounded once to float32). RDKit visits the points by neighbour count
DESCENDING, THE TIE RULE being the HIGHER index first (it sorts (count, index) pairs in reverse); a point not yet
taken opens a cluster: itself (the centroid) then its neighbours not yet taken, ascending; clusters in the order
they open.
THE PARALLEL FORM, and why it is RDKit's result word for word (bits unchanged against the sequential pass this file
held before): a member is only ever taken by a centroid it neighbours, so i opens a cluster exactly when no
neighbour of i visited before i opened one. That is the greedy independent set in the visiting order, which these
ROUNDS compute: every point starts OPEN; in a round (reading the last round's states only, so the order of the
threads is immaterial) an OPEN point with a CENTROID neighbour visited before it becomes MEMBER, an OPEN point whose
neighbours visited before it are all MEMBER becomes CENTROID, any other stays OPEN. The first OPEN point in the
visiting order always decides, so the rounds end (at most n), and a decision is final and the same as the
sequential pass's (induction over the visiting order). A member belongs to the cluster of the FIRST-visited centroid
among its neighbours (the first cluster to open that holds it); within a cluster the members follow the centroid in
ascending index (the neighbour list is ascending); clusters are ordered by their centroid's visiting position.
Positions are counts of exact integers (`butina_start_item`, `butina_place_item`), so no sort is needed.

MAXMIN (RDKit's MaxMinPicker.LazyBitVectorPick): after the first picks, each pick is the point not yet picked whose
smallest distance to the picked points is the largest; THE TIE RULE: the lowest index (each block of
CHEM_SCAN_BLOCK points keeps its first maximum by a strict >, then the blocks are folded ascending by a strict >).
The first pick, when the caller gives none, is drawn from the counter-based stream core/resample_index_map.mojo
`draw_row_index` under `resample_key(seed, CHEM_KIND_MAXMIN)` at position (0, 0): a pure function of the seed and
n (`maxmin_first_pick`). The pick loop is a driver loop over picks; each pick's distance update is one item per
point, its arg-max one item per block and one fold.
"""
from std.math import inf
from core.host_parallel import host_parallelize
from core.resample_index_map import draw_row_index, resample_key
from x_neighbors.fp_cells import FP, IP, BP, fp_value, fp_word_bytes, fp_row_bytes
from chem.scan import LP, CHEM_SCAN_BLOCK, scan_blocks, scan_part_item, scan_top_item, scan_fill_item

#: The kind byte of the MaxMin first pick's stream (beside core/resample_index_map.mojo's kinds 1 .. 7; the
#: integrator records it in that file's list: chem/REGISTRATION.md).
comptime CHEM_KIND_MAXMIN: UInt64 = 0x434D

comptime SELECT_GRAIN = 64
"""Rows per host task: a row's work is n distance cells, so 64 rows outweigh a pool hop at every n worth splitting."""

#: The Butina states of a point.
comptime BUTINA_OPEN: Int32 = 0
comptime BUTINA_CENTROID: Int32 = 1
comptime BUTINA_MEMBER: Int32 = 2


@always_inline
def _tasks(count: Int, grain: Int) -> Int:
    return (count + grain - 1) // grain if count > 0 else 0


@always_inline
def select_word(metric: Int, width: Int) -> Int:
    """The popcount word width of both columns: from the row size alone (the device's rule, x_neighbors/fp_dev.mojo);
    counts do not depend on it."""
    return fp_word_bytes(fp_row_bytes(metric, width), 0, 0)


# ------------------------------------------------------------------ Butina items


@always_inline
def butina_near(px: BP, i: Int, j: Int, width: Int, word: Int, metric: Int, thresh: Float32) -> Bool:
    """j is a neighbour of i: j != i and d(i, j) <= thresh."""
    return j != i and fp_value(px, i, px, j, width, word, metric, 1) <= thresh


@always_inline
def butina_count_item(i: Int, px: BP, n: Int, width: Int, word: Int, metric: Int, thresh: Float32, cnt: LP):
    """Row i: its neighbour count."""
    var c = 0
    for j in range(n):
        if butina_near(px, i, j, width, word, metric, thresh):
            c += 1
    cnt[unsafe_offset=i] = Int64(c)


@always_inline
def butina_fill_item(i: Int, px: BP, n: Int, width: Int, word: Int, metric: Int, thresh: Float32, off: LP,
                     nbr: IP):
    """Row i: its neighbours, ascending, from its offset."""
    var at = Int(off[unsafe_offset=i])
    for j in range(n):  # ascending: each list is in ascending index order
        if butina_near(px, i, j, width, word, metric, thresh):
            nbr[unsafe_offset=at] = Int32(j)
            at += 1


@always_inline
def butina_before(cnt: LP, j: Int, i: Int) -> Bool:
    """j is visited before i: more neighbours, or as many and the higher index (RDKit's reverse sort)."""
    return cnt[unsafe_offset=j] > cnt[unsafe_offset=i] or (cnt[unsafe_offset=j] == cnt[unsafe_offset=i] and j > i)


@always_inline
def butina_round_item(i: Int, cnt: LP, off: LP, nbr: IP, s_in: IP, s_out: IP):
    """Point i in one round (module docstring): reads the last round's states `s_in`, writes `s_out`."""
    var s = s_in[unsafe_offset=i]
    if s != BUTINA_OPEN:
        s_out[unsafe_offset=i] = s
        return
    var wait = False
    var lo = Int(off[unsafe_offset=i])
    for e in range(lo, lo + Int(cnt[unsafe_offset=i])):
        var j = Int(nbr[unsafe_offset=e])
        if butina_before(cnt, j, i):
            var sj = s_in[unsafe_offset=j]
            if sj == BUTINA_CENTROID:
                s_out[unsafe_offset=i] = BUTINA_MEMBER
                return
            if sj == BUTINA_OPEN:
                wait = True
    s_out[unsafe_offset=i] = BUTINA_OPEN if wait else BUTINA_CENTROID


@always_inline
def butina_left_part_item(t: Int, s: IP, n: Int, part: LP):
    """Block t (CHEM_SCAN_BLOCK points): part[2 t] its points still OPEN, part[2 t + 1] its centroids. One unit per
    block on both columns (lane audit-e-rest: was one item over all n points, a single GPU thread per round).
    Exact integers, so the block size never moves a word."""
    var lo = t * CHEM_SCAN_BLOCK
    var hi = min(lo + CHEM_SCAN_BLOCK, n)
    var still = Int64(0)
    var cen = Int64(0)
    for i in range(lo, hi):
        if s[unsafe_offset=i] == BUTINA_OPEN:
            still += 1
        elif s[unsafe_offset=i] == BUTINA_CENTROID:
            cen += 1
    part[unsafe_offset=2 * t] = still
    part[unsafe_offset=2 * t + 1] = cen


@always_inline
def butina_left_top_item(part: LP, blocks: Int, left: LP):
    """One item: left[0] the points still OPEN, left[1] the centroids so far (the blocks' counts summed)."""
    var still = Int64(0)
    var cen = Int64(0)
    for b in range(blocks):  # small-loop(one pair of counts per block of CHEM_SCAN_BLOCK points)
        still += part[unsafe_offset=2 * b]
        cen += part[unsafe_offset=2 * b + 1]
    left[unsafe_offset=0] = still
    left[unsafe_offset=1] = cen


@always_inline
def butina_owner_item(i: Int, cnt: LP, off: LP, nbr: IP, s: IP, owner: IP):
    """Point i's centroid: itself, or the first-visited centroid among its neighbours."""
    if s[unsafe_offset=i] == BUTINA_CENTROID:
        owner[unsafe_offset=i] = Int32(i)
        return
    var best = -1
    var lo = Int(off[unsafe_offset=i])
    for e in range(lo, lo + Int(cnt[unsafe_offset=i])):
        var j = Int(nbr[unsafe_offset=e])
        if s[unsafe_offset=j] == BUTINA_CENTROID and (best < 0 or butina_before(cnt, j, best)):
            best = j
    owner[unsafe_offset=i] = Int32(best)


@always_inline
def butina_size_item(i: Int, cnt: LP, off: LP, nbr: IP, s: IP, owner: IP, size: IP):
    """Centroid i: its cluster size (itself and the neighbours it owns); 0 for a member."""
    if s[unsafe_offset=i] != BUTINA_CENTROID:
        size[unsafe_offset=i] = Int32(0)
        return
    var c = 1
    var lo = Int(off[unsafe_offset=i])
    for e in range(lo, lo + Int(cnt[unsafe_offset=i])):
        if Int(owner[unsafe_offset=Int(nbr[unsafe_offset=e])]) == i:
            c += 1
    size[unsafe_offset=i] = Int32(c)


@always_inline
def butina_start_item(i: Int, n: Int, cnt: LP, s: IP, size: IP, cstart: IP, crank: IP):
    """Centroid i: the first member position of its cluster (the sizes of the centroids visited before it) and its
    cluster number (how many centroids are visited before it)."""
    if s[unsafe_offset=i] != BUTINA_CENTROID:
        return
    var at = 0
    var k = 0
    for c in range(n):
        if s[unsafe_offset=c] == BUTINA_CENTROID and butina_before(cnt, c, i):
            at += Int(size[unsafe_offset=c])
            k += 1
    cstart[unsafe_offset=i] = Int32(at)
    crank[unsafe_offset=i] = Int32(k)


@always_inline
def butina_place_item(i: Int, cnt: LP, off: LP, nbr: IP, s: IP, owner: IP, cstart: IP, crank: IP, members: IP,
                      starts: IP):
    """Point i's place: a centroid first in its cluster (and its cluster's start), a member after the centroid
    and the cluster's lower-index members."""
    if s[unsafe_offset=i] == BUTINA_CENTROID:
        members[unsafe_offset=Int(cstart[unsafe_offset=i])] = Int32(i)
        starts[unsafe_offset=Int(crank[unsafe_offset=i])] = cstart[unsafe_offset=i]
        return
    var c = Int(owner[unsafe_offset=i])
    var at = Int(cstart[unsafe_offset=c]) + 1
    var lo = Int(off[unsafe_offset=c])
    for e in range(lo, lo + Int(cnt[unsafe_offset=c])):  # c's neighbours ascending: those below i that c owns
        var j = Int(nbr[unsafe_offset=e])
        if j >= i:
            break
        if Int(owner[unsafe_offset=j]) == c:
            at += 1
    members[unsafe_offset=at] = Int32(i)


@always_inline
def butina_end_item(left: LP, n: Int, starts: IP):
    """One item: the closing start (n) and the cluster count (starts[n + 1])."""
    var k = Int(left[unsafe_offset=1])
    starts[unsafe_offset=k] = Int32(n)
    starts[unsafe_offset=n + 1] = Int32(k)


# ------------------------------------------------------------------ Butina with reordering=True (RDKit's option)
#
# rdkit.ML.Cluster.Butina.ClusterData(reordering=True) recomputes the neighbour counts after every cluster: the next
# centroid is the point not yet taken with the most neighbours NOT YET TAKEN, the higher index first among equals (its
# `tLists` are re-sorted in reverse as it goes), and it takes those neighbours as its members, in rising index order.
# The clusters follow the order they open. The items below are that rule: one live count per point, an arg-max per
# block and one fold choose the centroid, and one item takes its cluster. The rounds are the clusters (a driver loop:
# a cluster's members are known only once the earlier clusters are), and both columns run the same items, so the
# answer is RDKit's word for word. reordering=False keeps the rounds above, byte for byte.

@always_inline
def butina_live_item(i: Int, cnt: LP, off: LP, nbr: IP, taken: IP, live: LP):
    """Point i: how many of its neighbours are not yet taken (-1 when i itself is taken: it opens nothing)."""
    if taken[unsafe_offset=i] != 0:
        live[unsafe_offset=i] = Int64(-1)
        return
    var c = Int64(0)
    var lo = Int(off[unsafe_offset=i])
    for e in range(lo, lo + Int(cnt[unsafe_offset=i])):
        if taken[unsafe_offset=Int(nbr[unsafe_offset=e])] == 0:
            c += 1
    live[unsafe_offset=i] = c


@always_inline
def butina_pick_part_item(b: Int, live: LP, n: Int, pbv: LP, pbi: IP):
    """Block b (CHEM_SCAN_BLOCK points): its largest live count and the HIGHEST index holding it (RDKit's reverse
    sort of (count, index)): the points ascend and an equal count replaces the earlier one."""
    var bv = Int64(-1)
    var bi = Int32(-1)
    for i in range(b * CHEM_SCAN_BLOCK, min(b * CHEM_SCAN_BLOCK + CHEM_SCAN_BLOCK, n)):
        var v = live[unsafe_offset=i]
        if v >= 0 and v >= bv:
            bv = v
            bi = Int32(i)
    pbv[unsafe_offset=b] = bv
    pbi[unsafe_offset=b] = bi


@always_inline
def butina_pick_top_item(pbv: LP, pbi: IP, blocks: Int, pick: IP):
    """One item: the blocks folded ascending, an equal count replacing the earlier block (the higher index again);
    pick[0] the centroid (-1 when every point is taken)."""
    var wv = Int64(-1)
    var wi = Int32(-1)
    for b in range(blocks):  # small-loop(one pair per block of CHEM_SCAN_BLOCK points)
        if Int(pbi[unsafe_offset=b]) >= 0 and pbv[unsafe_offset=b] >= wv:
            wv = pbv[unsafe_offset=b]
            wi = pbi[unsafe_offset=b]
    pick[unsafe_offset=0] = wi


@always_inline
def butina_reorder_take_item(cnt: LP, off: LP, nbr: IP, taken: IP, pick: IP, state: LP, members: IP, starts: IP):
    """One item: the chosen centroid's cluster, itself then its untaken neighbours in rising index order, all taken.
    `state`: [0] the points not yet taken, [1] the next member position, [2] the clusters so far; starts[k] the
    cluster's first position. Serial by nature over the cluster's own members (RDKit's own walk of its list)."""
    var c = Int(pick[unsafe_offset=0])
    if c < 0:
        state[unsafe_offset=0] = Int64(0)
        return
    var at = Int(state[unsafe_offset=1])
    var k = Int(state[unsafe_offset=2])
    starts[unsafe_offset=k] = Int32(at)
    taken[unsafe_offset=c] = Int32(1)
    members[unsafe_offset=at] = Int32(c)
    at += 1
    var size = Int64(1)
    var lo = Int(off[unsafe_offset=c])
    for e in range(lo, lo + Int(cnt[unsafe_offset=c])):  # the centroid's neighbours, ascending (the member order)
        var j = Int(nbr[unsafe_offset=e])
        if taken[unsafe_offset=j] == 0:
            taken[unsafe_offset=j] = Int32(1)
            members[unsafe_offset=at] = Int32(j)
            at += 1
            size += 1
    state[unsafe_offset=0] = state[unsafe_offset=0] - size
    state[unsafe_offset=1] = Int64(at)
    state[unsafe_offset=2] = Int64(k + 1)


@always_inline
def butina_reorder_end_item(state: LP, n: Int, starts: IP):
    """One item: the closing start (n) and the cluster count (starts[n + 1]), as `butina_end_item` writes them."""
    var k = Int(state[unsafe_offset=2])
    starts[unsafe_offset=k] = Int32(n)
    starts[unsafe_offset=n + 1] = Int32(k)


struct ButinaResult(Movable):
    """The clusters, concatenated: cluster c is members[starts[c] .. starts[c + 1]), its centroid first."""
    var members: List[Int32]
    var starts: List[Int32]

    def __init__(out self, var members: List[Int32], var starts: List[Int32]):
        self.members = members^
        self.starts = starts^


def host_butina_into(x_addr: Int, n: Int, width: Int, metric: Int, thresh: Float32, members_addr: Int,
                     starts_addr: Int, reordering: Int = 0):
    """Butina clusters of the n rows at x_addr (module docstring) into `members` (n Int32) and `starts` (n + 2
    Int32: the cluster starts, the closing n, and at [n + 1] the cluster count), the host column. `reordering`:
    RDKit's reordering=True (the section above), which recomputes the counts after every cluster."""
    var px = BP(unsafe_from_address=x_addr)
    var word = select_word(metric, width)
    var pmem = IP(unsafe_from_address=members_addr)
    var pst = IP(unsafe_from_address=starts_addr)
    if n == 0:
        pst[unsafe_offset=0] = Int32(0)
        pst[unsafe_offset=1] = Int32(0)
        return
    var cnt = List[Int64](length=n, fill=Int64(0))
    var off = List[Int64](length=n, fill=Int64(0))
    var nb = scan_blocks(n)
    var part = List[Int64](length=max(nb, 1), fill=Int64(0))
    var total = List[Int64](length=2, fill=Int64(0))
    var pc = LP(unsafe_from_address=Int(cnt.unsafe_ptr()))
    var po = LP(unsafe_from_address=Int(off.unsafe_ptr()))
    var pp = LP(unsafe_from_address=Int(part.unsafe_ptr()))
    var ptot = LP(unsafe_from_address=Int(total.unsafe_ptr()))

    def count_task(k: Int) {imm px, imm pc, imm n, imm width, imm word, imm metric, imm thresh}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_count_item(i, px, n, width, word, metric, thresh, pc)

    host_parallelize(count_task, _tasks(n, SELECT_GRAIN), 4 * n * n * width)
    for b in range(nb):
        scan_part_item(b, pc, pp, n)
    scan_top_item(0, pp, ptot, nb)
    for b in range(nb):
        scan_fill_item(b, pc, pp, po, n)
    var nbr = List[Int32](length=max(Int(total[0]), 1), fill=Int32(0))
    var pn = IP(unsafe_from_address=Int(nbr.unsafe_ptr()))

    def fill_task(k: Int) {imm px, imm pn, imm po, imm n, imm width, imm word, imm metric, imm thresh}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_fill_item(i, px, n, width, word, metric, thresh, po, pn)

    host_parallelize(fill_task, _tasks(n, SELECT_GRAIN), 4 * n * n * width)
    if reordering != 0:
        # RDKit's reordering=True: the clusters one at a time over the live counts (the section above)
        var taken = List[Int32](length=n, fill=Int32(0))
        var live = List[Int64](length=n, fill=Int64(0))
        var rbv = List[Int64](length=max(nb, 1), fill=Int64(-1))
        var rbi = List[Int32](length=max(nb, 1), fill=Int32(-1))
        var pick = List[Int32](length=1, fill=Int32(-1))
        var state = List[Int64](length=3, fill=Int64(0))
        state[0] = Int64(n)
        var pk = IP(unsafe_from_address=Int(taken.unsafe_ptr()))
        var pv = LP(unsafe_from_address=Int(live.unsafe_ptr()))
        var prv = LP(unsafe_from_address=Int(rbv.unsafe_ptr()))
        var pri = IP(unsafe_from_address=Int(rbi.unsafe_ptr()))
        var ppk = IP(unsafe_from_address=Int(pick.unsafe_ptr()))
        var pstate = LP(unsafe_from_address=Int(state.unsafe_ptr()))
        while state[0] > 0:  # driver-loop: over the clusters (each opens from the live counts of the rest)
            def live_task(k: Int) {imm pc, imm po, imm pn, imm pk, imm pv, imm n}:
                for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
                    butina_live_item(i, pc, po, pn, pk, pv)

            host_parallelize(live_task, _tasks(n, SELECT_GRAIN), 8 * n * n)

            def part_task(b: Int) {imm pv, imm prv, imm pri, imm n}:
                butina_pick_part_item(b, pv, n, prv, pri)

            host_parallelize(part_task, nb, 2 * n)
            butina_pick_top_item(prv, pri, nb, ppk)
            butina_reorder_take_item(pc, po, pn, pk, ppk, pstate, pmem, pst)
        butina_reorder_end_item(pstate, n, pst)
        _ = cnt^
        _ = off^
        _ = part^
        _ = total^
        _ = nbr^
        _ = taken^
        _ = live^
        _ = rbv^
        _ = rbi^
        _ = pick^
        _ = state^
        return
    var sa = List[Int32](length=n, fill=BUTINA_OPEN)
    var sb = List[Int32](length=n, fill=BUTINA_OPEN)
    var p_a = IP(unsafe_from_address=Int(sa.unsafe_ptr()))
    var p_b = IP(unsafe_from_address=Int(sb.unsafe_ptr()))
    var left = List[Int64](length=2, fill=Int64(n))
    var pl = LP(unsafe_from_address=Int(left.unsafe_ptr()))
    var lparts = List[Int64](length=max(2 * nb, 2), fill=Int64(0))
    var plp = LP(unsafe_from_address=Int(lparts.unsafe_ptr()))
    var flip = False
    while left[0] > 0:  # driver-loop: over the rounds of the independent set (at most n)
        var s_in = p_b if flip else p_a
        var s_out = p_a if flip else p_b

        def round_task(k: Int) {imm pc, imm po, imm pn, imm s_in, imm s_out, imm n}:
            for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
                butina_round_item(i, pc, po, pn, s_in, s_out)

        host_parallelize(round_task, _tasks(n, SELECT_GRAIN), 8 * n * n)

        def left_task(b: Int) {imm s_out, imm n, imm plp}:
            butina_left_part_item(b, s_out, n, plp)

        host_parallelize(left_task, nb, 2 * n)
        butina_left_top_item(plp, nb, pl)
        flip = not flip
    _ = lparts
    var ps = p_b if flip else p_a
    var owner = List[Int32](length=n, fill=Int32(0))
    var size = List[Int32](length=n, fill=Int32(0))
    var cstart = List[Int32](length=n, fill=Int32(0))
    var crank = List[Int32](length=n, fill=Int32(0))
    var pw = IP(unsafe_from_address=Int(owner.unsafe_ptr()))
    var pz = IP(unsafe_from_address=Int(size.unsafe_ptr()))
    var pcs = IP(unsafe_from_address=Int(cstart.unsafe_ptr()))
    var pcr = IP(unsafe_from_address=Int(crank.unsafe_ptr()))

    def owner_task(k: Int) {imm pc, imm po, imm pn, imm ps, imm pw, imm n}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_owner_item(i, pc, po, pn, ps, pw)

    host_parallelize(owner_task, _tasks(n, SELECT_GRAIN), 8 * n * n)

    def size_task(k: Int) {imm pc, imm po, imm pn, imm ps, imm pw, imm pz, imm n}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_size_item(i, pc, po, pn, ps, pw, pz)

    host_parallelize(size_task, _tasks(n, SELECT_GRAIN), 8 * n * n)

    def start_task(k: Int) {imm pc, imm ps, imm pz, imm pcs, imm pcr, imm n}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_start_item(i, n, pc, ps, pz, pcs, pcr)

    host_parallelize(start_task, _tasks(n, SELECT_GRAIN), 8 * n * n)

    def place_task(k: Int) {imm pc, imm po, imm pn, imm ps, imm pw, imm pcs, imm pcr, imm pmem, imm pst, imm n}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            butina_place_item(i, pc, po, pn, ps, pw, pcs, pcr, pmem, pst)

    host_parallelize(place_task, _tasks(n, SELECT_GRAIN), 8 * n * n)
    butina_end_item(pl, n, pst)
    _ = cnt^
    _ = off^
    _ = part^
    _ = total^
    _ = nbr^
    _ = sa^
    _ = sb^
    _ = left^
    _ = owner^
    _ = size^
    _ = cstart^
    _ = crank^


def host_butina(x_addr: Int, n: Int, width: Int, metric: Int, thresh: Float32,
                reordering: Int = 0) -> ButinaResult:
    """`host_butina_into` as lists (the native checks' form)."""
    var members = List[Int32](length=max(n, 1), fill=Int32(0))
    var starts = List[Int32](length=n + 2, fill=Int32(0))
    host_butina_into(x_addr, n, width, metric, thresh, Int(members.unsafe_ptr()), Int(starts.unsafe_ptr()),
                     reordering)
    var k = Int(starts[n + 1])
    var got = List[Int32]()
    for i in range(n):
        got.append(members[i])
    var st = List[Int32]()
    for c in range(k + 1):
        st.append(starts[c])
    _ = members^
    _ = starts^
    return ButinaResult(got^, st^)


# ------------------------------------------------------------------ MaxMin items


@always_inline
def maxmin_first_pick(seed: UInt64, n: Int) -> Int32:
    """The first pick when the caller gives none: draw (0, 0) of the MaxMin stream of `seed`."""
    var key = resample_key(seed, CHEM_KIND_MAXMIN)
    return draw_row_index(key, 0, 0, Int32(n))


@always_inline
def maxmin_init_item(i: Int, pm: FP, pt: IP):
    """Point i: no distance yet (+inf), not taken."""
    pm[unsafe_offset=i] = inf[DType.float32]()
    pt[unsafe_offset=i] = Int32(0)


@always_inline
def maxmin_mark_item(pt: IP, pp: IP, lo: Int, hi: Int):
    """One item: the picks lo .. hi - 1 are taken."""
    for q in range(lo, hi):
        pt[unsafe_offset=Int(pp[unsafe_offset=q])] = Int32(1)


@always_inline
def maxmin_update_item(i: Int, px: BP, pm: FP, pp: IP, lo: Int, hi: Int, width: Int, word: Int, metric: Int):
    """Point i: its smallest distance to the picked points, the picks lo .. hi - 1 folded in ascending."""
    var v = pm[unsafe_offset=i]
    for q in range(lo, hi):
        var d = fp_value(px, i, px, Int(pp[unsafe_offset=q]), width, word, metric, 1)
        if d < v:
            v = d
    pm[unsafe_offset=i] = v


@always_inline
def maxmin_block_item(b: Int, pm: FP, pt: IP, pbv: FP, pbi: IP, n: Int):
    """Block b: its largest smallest distance among the points not taken; a strict > keeps the lowest index."""
    var bv = Float32(-1)
    var bi = Int32(-1)
    for i in range(b * CHEM_SCAN_BLOCK, min(b * CHEM_SCAN_BLOCK + CHEM_SCAN_BLOCK, n)):
        var v = pm[unsafe_offset=i]
        if pt[unsafe_offset=i] == 0 and v > bv:
            bv = v
            bi = Int32(i)
    pbv[unsafe_offset=b] = bv
    pbi[unsafe_offset=b] = bi


@always_inline
def maxmin_top_item(pbv: FP, pbi: IP, nblocks: Int, pp: IP, at: Int):
    """One item: the blocks folded ascending by a strict > (the lowest index among the largest); the winner is
    pick `at` (-1 when no point is left, which the door refuses)."""
    var win_v = Float32(-1)
    var win_i = Int32(-1)
    for b in range(nblocks):
        if Int(pbi[unsafe_offset=b]) >= 0 and pbv[unsafe_offset=b] > win_v:
            win_v = pbv[unsafe_offset=b]
            win_i = pbi[unsafe_offset=b]
    pp[unsafe_offset=at] = win_i


def host_maxmin_into(x_addr: Int, n: Int, width: Int, metric: Int, pick_size: Int, n_first: Int, picks_addr: Int):
    """MaxMin picks of the n rows at x_addr (module docstring), the host column: `picks` (pick_size Int32) holds
    the n_first first picks (the caller's, or the drawn one); the rest are written here. pick_size <= n."""
    var px = BP(unsafe_from_address=x_addr)
    var word = select_word(metric, width)
    var pp = IP(unsafe_from_address=picks_addr)
    var mind = List[Float32](length=max(n, 1), fill=Float32(0))
    var taken = List[Int32](length=max(n, 1), fill=Int32(0))
    var nblocks = scan_blocks(n)
    var best_v = List[Float32](length=max(nblocks, 1), fill=Float32(-1))
    var best_i = List[Int32](length=max(nblocks, 1), fill=Int32(-1))
    var pm = FP(unsafe_from_address=Int(mind.unsafe_ptr()))
    var pt = IP(unsafe_from_address=Int(taken.unsafe_ptr()))
    var pbv = FP(unsafe_from_address=Int(best_v.unsafe_ptr()))
    var pbi = IP(unsafe_from_address=Int(best_i.unsafe_ptr()))

    def init_task(k: Int) {imm pm, imm pt, imm n}:
        for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
            maxmin_init_item(i, pm, pt)

    host_parallelize(init_task, _tasks(n, SELECT_GRAIN), 2 * n)
    var lo = 0
    var hi = n_first
    while hi < pick_size:  # driver-loop: over the picks
        maxmin_mark_item(pt, pp, lo, hi)
        var lo_pick = lo
        var hi_pick = hi

        def update_task(k: Int) {imm px, imm pm, imm pp, imm lo_pick, imm hi_pick, imm n, imm width, imm word,
                                  imm metric}:
            for i in range(k * SELECT_GRAIN, min(k * SELECT_GRAIN + SELECT_GRAIN, n)):
                maxmin_update_item(i, px, pm, pp, lo_pick, hi_pick, width, word, metric)

        host_parallelize(update_task, _tasks(n, SELECT_GRAIN), 8 * n * width)

        def block_task(b: Int) {imm pm, imm pt, imm pbv, imm pbi, imm n}:
            maxmin_block_item(b, pm, pt, pbv, pbi, n)

        host_parallelize(block_task, nblocks, 4 * n)
        maxmin_top_item(pbv, pbi, nblocks, pp, hi)
        lo = hi
        hi += 1
    _ = mind^
    _ = taken^
    _ = best_v^
    _ = best_i^


def maxmin_seed_picks(mut picks: List[Int32], first: List[Int], pick_size: Int, seed: UInt64, n: Int) -> Int:
    """The run's starting picks: the caller's first picks, or (none given, at least one asked) the seed's first draw.
    Returns how many picks are fixed before the run. The one copy: the door (bindings/chem_door.mojo `chem_maxmin`)
    and `host_maxmin` (the native checks) call it (lane typed-core-L5)."""
    var n_first = len(first)
    for q in range(n_first):  # small-loop(the caller's first picks)
        picks[q] = Int32(first[q])
    if n_first == 0 and pick_size > 0:
        picks[0] = maxmin_first_pick(seed, n)
        n_first = 1
    return n_first


def host_maxmin(
    x_addr: Int, n: Int, width: Int, metric: Int, pick_size: Int, first: List[Int], seed: UInt64,
) -> List[Int32]:
    """`host_maxmin_into` as a list (the native checks' form): `first` the caller's first picks (distinct, in range),
    else one drawn pick; pick_size <= n."""
    var picks = List[Int32](length=max(pick_size, 1), fill=Int32(-1))
    var k = maxmin_seed_picks(picks, first, pick_size, seed, n)  # the door's starting picks (one copy)
    host_maxmin_into(x_addr, n, width, metric, pick_size, k, Int(picks.unsafe_ptr()))
    var got = List[Int32]()
    for q in range(pick_size):
        got.append(picks[q])
    _ = picks^
    return got^
