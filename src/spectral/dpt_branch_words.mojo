# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The branchings of a diffusion pseudotime (lane w1060; Haghverdi et al. 2016, Nature Methods 13, 845, as Scanpy's
`tl.dpt(n_branchings > 0)` detects them, scanpy/tools/_dpt.py): the units both columns run, and the one driver.

THE ALGORITHM (`dpt_branchings`). A segment is a set of cells with two tips. The first is every cell, its tips the cell
farthest from the root and the cell farthest from that one. Each branching picks the segment whose third tip, the cell
of the largest summed distance to its two tips, stands out most over the distance between them, and splits it: moving
away from each of the three tips in turn, the distances to the other two fall together until the branching point and
separate behind it, so the cells before the split of the sequence that maximizes the difference of Kendall's tau of its
two parts belong to that tip's branch. A cell in two branches is undecided and stays in the segment's place with the
undecided others; the branches become new segments. With no undecided cell the branch nearest to the other two takes the
place.

THE UNITS. Every step over cells is a unit of one cell, one sorted position, or one fixed chunk of them, so the device
kernels (spectral/impl/preprocessing/detail/dpt_branch.mojo) and the host tasks (spectral/host/dpt_branch_host.mojo)
write the same words: the distances are spectral/diffmap_words.mojo `dpt_distance_cell`'s float32 words; the ranks, the
concordance counts and their prefix sums are integers; tau is binary64 on integer words (core/soft_f64.mojo); a largest or
smallest value goes to the lowest cell, whatever the chunks.

TAU WITHOUT ITS RECURRENCE. Scanpy starts from SciPy's tau-b of the first 5 and of the other positions and moves one
position at a time by (tau n (n - 1) / 2 +- concordances) / (the new pairs), so after position i the first part's tau
is (20 tau_5 + 2 C(i)) / ((i + 1) i), C(i) the concordance less the discordance of positions 5 .. i with every earlier
one, and the second part's likewise from its end. The sums here are those closed forms, each formed once.

THE START IS A FLOAT32, and it decides. SciPy answers tau in its input's type, and a map's distances are float32, so
Scanpy's recurrence (float64 from there on) starts from the two taus rounded to float32. The criterion often has the same
value at two positions: a branch's last cell, and the next one, the cell of the other branches nearest to the branching
point, which agrees with the branch too. The second part's rounding error grows by (its pairs before) / (its pairs after)
with every position, so a tau rounded away from 0 puts that cell in the branch and one rounded towards 0 leaves it out. A
cell that two branches take this way is undecided, and a segment of its own. The same float32 words start the closed
forms here, so the same cells are taken. (Where a start is exact, equal criteria are equal here and the first is taken;
in Scanpy the float64 rounding of its steps decides.)

WHAT DIFFERS FROM SCANPY, where it leaves the order open or stops with an error: equal distances sort by the lower cell
(NumPy's argsort leaves them in any order); a segment of fewer than 12 cells is not split (Kendall's criterion has no
position to try there; Scanpy raises NumPy's error for an empty argmax), nor is one whose tips are at distance 0; a
cell that is before no branching point is in no branch, reads as group 0 as in Scanpy, and is ordered with group 0."""
from std.memory import bitcast
from core.d64_math import dtau_b
from core.soft_f64 import (
    SF64_ZERO, SF64_SIGN, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_gt, sf64_from_int, sf64_from_f32, sf64_to_f32,
)
from checks.numerics import ftz, identical_div
from spectral.diffmap_words import DptPtr, dpt_distance_cell, dpt_finite, _dpt_add as _plus, _dpt_sub as _minus

comptime BranchI32 = MutPointer[Int32, MutAnyOrigin]
comptime BranchI64 = MutPointer[Int64, MutAnyOrigin]
comptime BranchU64 = MutPointer[UInt64, MutAnyOrigin]

#: Kendall's criterion: the shortest part (Scanpy's min_length), and the fewest cells that leave a position to try
comptime DPT_TAU_PART = 5
comptime DPT_SPLIT_CELLS = 12
#: the fixed number of chunks of the sums and of the extremes (a count of any size gives the same words)
comptime DPT_BRANCH_PARTS = 1024

#: what an extreme is taken of: the distances to tip 0 .. 3 alone, or sums of them, or nothing (the lowest cell)
comptime DPT_OF_TWO = 4
comptime DPT_OF_THREE = 5
comptime DPT_OF_NONE = 6

#: a cell's code after a split (`dpt_mark_unit`): 0 .. 2 its branch, then
comptime DPT_UNDECIDED = 3
comptime DPT_NOWHERE = 4
comptime DPT_OUTSIDE = -1
comptime DPT_LAST = bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def dpt_branch_chunk(n: Int) -> Int:
    return max(1, (n + DPT_BRANCH_PARTS - 1) // DPT_BRANCH_PARTS)


@always_inline
def _key(v: Float32) -> Float32:
    """A distance as the orders compare it: one that is not finite is after every other (NumPy's sort), as +inf."""
    return v if dpt_finite(v) else DPT_LAST


# ------------------------------------------------------------------------------------ the extremes


@always_inline
def dpt_extreme_unit(c: Int, chunk: Int, n: Int, ids: BranchI32, id: Int, form: Int, least: Bool, dist: DptPtr,
                     best: DptPtr, at: BranchI32):
    """Chunk c: the first cell with ids[x] == id whose value (`form`, of the rows of dist: 4 tips x n cells) is the
    largest, or the smallest; at[c] = -1 when the chunk has none with a finite value. The form is asked once a chunk."""
    if form <= 3:
        _extreme_of[1](c, chunk, n, ids, id, least, dist.unsafe_offset(form * n), best, at)
    elif form == DPT_OF_NONE:
        _extreme_of[0](c, chunk, n, ids, id, least, dist, best, at)
    elif form == DPT_OF_THREE:
        _extreme_of[3](c, chunk, n, ids, id, least, dist, best, at)
    else:
        _extreme_of[2](c, chunk, n, ids, id, least, dist, best, at)


@always_inline
def _extreme_of[ROWS: Int](c: Int, chunk: Int, n: Int, ids: BranchI32, id: Int, least: Bool, dist: DptPtr, best: DptPtr,
                           at: BranchI32):
    """`dpt_extreme_unit` of the sum of the first ROWS rows of dist (0: every value is 0)."""
    var found = Int32(-1)
    var top = Float32(0)
    for x in range(c * chunk, min(n, (c + 1) * chunk)):
        if Int(ids[unsafe_offset=x]) != id:
            continue
        var v = Float32(0)
        comptime if ROWS >= 1:
            v = dist[unsafe_offset=x]
        comptime if ROWS >= 2:
            v = _plus(v, dist[unsafe_offset=n + x])
        comptime if ROWS >= 3:
            v = _plus(v, dist[unsafe_offset=2 * n + x])
        if not dpt_finite(v):
            continue
        if found < 0 or ((v < top) if least else (v > top)):
            found = Int32(x)
            top = v
    best[unsafe_offset=c] = top
    at[unsafe_offset=c] = found


@always_inline
def dpt_extreme_fold(parts: Int, least: Bool, best: DptPtr, at: BranchI32, result: BranchI32):
    """The chunks' winner, the lowest cell on a tie."""
    var found = Int32(-1)
    var top = Float32(0)
    for c in range(parts):
        if at[unsafe_offset=c] < 0:
            continue
        var v = best[unsafe_offset=c]
        if found < 0 or ((v < top) if least else (v > top)):
            found = at[unsafe_offset=c]
            top = v
    result[unsafe_offset=0] = found


# ------------------------------------------------------------------------------------ the split from one tip


@always_inline
def dpt_rank_unit(x: Int, n: Int, label: BranchI32, seg: Int, d: DptPtr, rank: BranchI32):
    """rank[x] = the place of cell x among the segment's cells in the order of the distances d, equal ones by the lower
    cell; -1 outside the segment."""
    if Int(label[unsafe_offset=x]) != seg:
        rank[unsafe_offset=x] = -1
        return
    var v = _key(d[unsafe_offset=x])
    var place = 0
    for y in range(n):
        if Int(label[unsafe_offset=y]) != seg:
            continue
        var u = _key(d[unsafe_offset=y])
        if u < v or (y < x and not (v < u)):
            place += 1
    rank[unsafe_offset=x] = Int32(place)


@always_inline
def dpt_gather_unit(x: Int, rank: BranchI32, da: DptPtr, db: DptPtr, a: DptPtr, b: DptPtr):
    """The distances to the other two tips in that order."""
    var place = Int(rank[unsafe_offset=x])
    if place >= 0:
        a[unsafe_offset=place] = da[unsafe_offset=x]
        b[unsafe_offset=place] = db[unsafe_offset=x]


@always_inline
def _pairs_over(first: Int, last: Int, a: DptPtr, b: DptPtr, va: Float32, vb: Float32, mut ta: Int, mut tb: Int) -> Int:
    """The value pair (va, vb) against the positions first .. last - 1: concordant less discordant, and how many share
    va, vb."""
    var held = 0
    for j in range(first, last):
        var ua = a[unsafe_offset=j]
        var ub = b[unsafe_offset=j]
        held += ((1 if ua > va else 0) - (1 if ua < va else 0)) * ((1 if ub > vb else 0) - (1 if ub < vb else 0))
        ta += 0 if ua > va or ua < va else 1
        tb += 0 if ub > vb or ub < vb else 1
    return held


@always_inline
def dpt_pairs_unit(i: Int, m: Int, a: DptPtr, b: DptPtr, pairs: BranchI64):
    """Position i of the m sorted ones, against the others: pairs[4 i] = concordant less discordant with the earlier
    ones, [4 i + 1] with the later ones, [4 i + 2] and [4 i + 3] how many share its a, its b: among the later ones, or
    for the first DPT_TAU_PART positions among the earlier ones."""
    var va = a[unsafe_offset=i]
    var vb = b[unsafe_offset=i]
    var early_a = 0
    var early_b = 0
    var late_a = 0
    var late_b = 0
    var before = _pairs_over(0, i, a, b, va, vb, early_a, early_b)
    var after = _pairs_over(i + 1, m, a, b, va, vb, late_a, late_b)
    var head = i < DPT_TAU_PART
    pairs[unsafe_offset=4 * i] = Int64(before)
    pairs[unsafe_offset=4 * i + 1] = Int64(after)
    pairs[unsafe_offset=4 * i + 2] = Int64(early_a if head else late_a)
    pairs[unsafe_offset=4 * i + 3] = Int64(early_b if head else late_b)


@always_inline
def dpt_pairs_chunk(c: Int, chunk: Int, m: Int, pairs: BranchI64, sums: BranchI64):
    """The four counts summed over the chunk's positions from DPT_TAU_PART on."""
    for w in range(4):
        var acc = Int64(0)
        for i in range(max(c * chunk, DPT_TAU_PART), min(m, (c + 1) * chunk)):
            acc += pairs[unsafe_offset=4 * i + w]
        sums[unsafe_offset=4 * c + w] = acc


@always_inline
def _part_tau(more: Int, length: Int, ta: Int, tb: Int) -> UInt64:
    """SciPy's tau-b of a part (a float32 one: the module note) times twice its pairs, exactly; the sign word alone where a
    side is all one value (tau is undefined)."""
    var pairs = length * (length - 1) // 2
    if pairs == ta or pairs == tb:
        return SF64_SIGN
    var tau = sf64_to_f32(dtau_b(more, pairs - ta, pairs - tb))
    return sf64_mul(sf64_from_f32(tau), sf64_from_int(2 * pairs))


@always_inline
def dpt_tau_state(parts: Int, m: Int, pairs: BranchI64, sums: BranchI64, state: BranchU64):
    """The chunks' sums into the sums before each chunk (the first two of the four), and the two parts' start:
    state[0], state[1] = twice the concordances less discordances the first DPT_TAU_PART positions and the others stand
    for."""
    var head = InlineSums()
    for i in range(DPT_TAU_PART):
        head.a += Int(pairs[unsafe_offset=4 * i])
        head.b += Int(pairs[unsafe_offset=4 * i + 2])
        head.c += Int(pairs[unsafe_offset=4 * i + 3])
    var before = Int64(0)
    var after = Int64(0)
    var ta = 0
    var tb = 0
    for c in range(parts):
        var p = sums[unsafe_offset=4 * c]
        var q = sums[unsafe_offset=4 * c + 1]
        ta += Int(sums[unsafe_offset=4 * c + 2])
        tb += Int(sums[unsafe_offset=4 * c + 3])
        sums[unsafe_offset=4 * c] = before
        sums[unsafe_offset=4 * c + 1] = after
        before += p
        after += q
    for side in range(2):
        state[unsafe_offset=side] = _part_tau(head.a if side == 0 else Int(after),
                                              DPT_TAU_PART if side == 0 else m - DPT_TAU_PART,
                                              head.b if side == 0 else ta, head.c if side == 0 else tb)


struct InlineSums(ImplicitlyCopyable, Movable):
    """Three running counts."""
    var a: Int
    var b: Int
    var c: Int

    @always_inline
    def __init__(out self):
        self.a = 0
        self.b = 0
        self.c = 0


@always_inline
def dpt_criterion_chunk(c: Int, chunk: Int, m: Int, pairs: BranchI64, sums: BranchI64, state: BranchU64,
                        best: BranchU64, at: BranchI32):
    """The chunk's first position of the largest difference of the two parts' tau, the first part ending with it."""
    var before = Int(sums[unsafe_offset=4 * c])
    var after = Int(sums[unsafe_offset=4 * c + 1])
    var found = Int32(-1)
    var top = SF64_ZERO
    for i in range(max(c * chunk, DPT_TAU_PART), min(m - DPT_TAU_PART - 1, (c + 1) * chunk)):
        before += Int(pairs[unsafe_offset=4 * i])
        after += Int(pairs[unsafe_offset=4 * i + 1])
        var v = SF64_ZERO
        for side in range(2):
            var moved = sf64_from_int(2 * before if side == 0 else -2 * after)
            var cells = (i + 1) * i if side == 0 else (m - i - 1) * (m - i - 2)
            var tau = sf64_div(sf64_add(state[unsafe_offset=side], moved), sf64_from_int(cells))
            v = tau if side == 0 else sf64_sub(v, tau)
        if found < 0 or sf64_gt(v, top):
            found = Int32(i)
            top = v
    best[unsafe_offset=c] = top
    at[unsafe_offset=c] = found


@always_inline
def dpt_criterion_fold(parts: Int, state: BranchU64, best: BranchU64, at: BranchI32, result: BranchI32):
    """The split position; the first one where a tau is undefined (NumPy's argmax of NaN)."""
    if state[unsafe_offset=0] == SF64_SIGN or state[unsafe_offset=1] == SF64_SIGN:
        result[unsafe_offset=0] = DPT_TAU_PART
        return
    var found = Int32(-1)
    var top = SF64_ZERO
    for c in range(parts):
        if at[unsafe_offset=c] >= 0 and (found < 0 or sf64_gt(best[unsafe_offset=c], top)):
            found = at[unsafe_offset=c]
            top = best[unsafe_offset=c]
    result[unsafe_offset=0] = found


# ------------------------------------------------------------------------------------ the segments


@always_inline
def dpt_mark_unit(x: Int, n: Int, label: BranchI32, seg: Int, b0: Int, b1: Int, b2: Int, rank: BranchI32,
                  code: BranchI32):
    """A cell of the segment by the branches it is before the branching point of (its three ranks against the bounds)."""
    if Int(label[unsafe_offset=x]) != seg:
        code[unsafe_offset=x] = DPT_OUTSIDE
        return
    var hits = 0
    var branch = DPT_NOWHERE
    for p in range(3):
        if Int(rank[unsafe_offset=p * n + x]) < (b0 if p == 0 else (b1 if p == 1 else b2)):
            hits += 1
            branch = p
    code[unsafe_offset=x] = Int32(DPT_UNDECIDED if hits > 1 else branch)


@always_inline
def dpt_count_chunk(c: Int, chunk: Int, n: Int, code: BranchI32, counts: BranchI32):
    """How many of the chunk's cells have each code 0 .. 3."""
    for p in range(4):
        var held = 0
        for x in range(c * chunk, min(n, (c + 1) * chunk)):
            if Int(code[unsafe_offset=x]) == p:
                held += 1
        counts[unsafe_offset=4 * c + p] = Int32(held)


@always_inline
def dpt_count_fold(parts: Int, counts: BranchI32, result: BranchI32):
    for p in range(4):
        var held = Int32(0)
        for c in range(parts):
            held += counts[unsafe_offset=4 * c + p]
        result[unsafe_offset=p] = held


@always_inline
def dpt_relabel_unit(x: Int, code: BranchI32, s0: Int, s1: Int, s2: Int, s3: Int, label: BranchI32):
    """The split segment's cells into the segments of their codes; -1, no segment, for a cell of no branch."""
    var c = Int(code[unsafe_offset=x])
    if c == DPT_OUTSIDE:
        return
    label[unsafe_offset=x] = Int32(s0 if c == 0 else (s1 if c == 1 else (s2 if c == 2 else (s3 if c == 3 else -1))))


@always_inline
def dpt_order_unit(x: Int, n: Int, label: BranchI32, pt: DptPtr, groups: BranchI32, order: BranchI32,
                   indices: BranchI32):
    """Cell x's group and its place in the order by group, pseudotime and cell; indices is that order."""
    var g = max(Int(label[unsafe_offset=x]), 0)
    var v = _key(pt[unsafe_offset=x])
    var place = 0
    for y in range(n):
        var h = max(Int(label[unsafe_offset=y]), 0)
        if h > g:
            continue
        var u = _key(pt[unsafe_offset=y])
        if h < g or u < v or (y < x and not (v < u)):
            place += 1
    groups[unsafe_offset=x] = Int32(g)
    order[unsafe_offset=x] = Int32(place)
    indices[unsafe_offset=place] = Int32(x)


# ------------------------------------------------------------------------------------ the driver


trait DptBranchOps:
    """The steps over the cells, one column's launches or tasks."""

    def row(mut self, slot: Int, cell: Int) raises:
        """The distances of every cell to `cell`, kept as the row of tip `slot` (0 .. 3)."""
        ...

    def extreme(mut self, by_code: Bool, id: Int, form: Int, least: Bool) raises -> Int:
        """`dpt_extreme_fold` over the cells of a segment, or of a code of the last split."""
        ...

    def split_position(mut self, seg: Int, cells: Int, tip: Int) raises -> Int:
        """The segment's cells ranked away from tip `tip` (kept), and the split position of the other two's rows."""
        ...

    def mark(mut self, seg: Int, b0: Int, b1: Int, b2: Int) raises -> List[Int]:
        """The codes of the split, and how many cells have each of 0 .. 3."""
        ...

    def relabel(mut self, s0: Int, s1: Int, s2: Int, s3: Int) raises:
        ...


struct _Segment(Copyable, Movable):
    var first: Int      # its tips
    var second: Int
    var cells: Int
    var undecided: Bool
    var third: Int      # its third tip, found once in its life; -1: it has none, -2: not looked for yet

    def __init__(out self, first: Int, second: Int, cells: Int, undecided: Bool):
        self.third = -2
        self.first = first
        self.second = second
        self.cells = cells
        self.undecided = undecided


struct DptMap(ImplicitlyCopyable, Movable):
    """The fitted map as the driver reads single distances of it: host addresses that outlive the call."""
    var psi: Int
    var lam: Int
    var wts: Int
    var stride: Int
    var used: Int

    def __init__(out self, psi: Int, lam: Int, wts: Int, stride: Int, used: Int):
        self.psi = psi
        self.lam = lam
        self.wts = wts
        self.stride = stride
        self.used = used

    def distance(self, a: Int, b: Int) -> Float32:
        return dpt_distance_cell(DptPtr(unsafe_from_address=self.psi), DptPtr(unsafe_from_address=self.lam),
                                 DptPtr(unsafe_from_address=self.wts), self.stride, self.used, a, b)


def _meets_another(map: DptMap, segs: List[_Segment], i: Int) -> Bool:
    """Whether a tip of segment i is where another segment's second tip is: nearer to it than half way along i."""
    var a = segs[i].first
    var b = segs[i].second
    var half = ftz(Float32(0.5) * map.distance(a, b))
    for j in range(len(segs)):  # driver-loop: over the segments
        if j != i and (map.distance(segs[j].second, a) < half or map.distance(segs[j].second, b) < half):
            return True
    return False


def dpt_branchings[O: DptBranchOps](mut ops: O, map: DptMap, n: Int, root: Int, branchings: Int, min_cells: Int,
                                    shift: Bool) raises -> Int:
    """Detect up to `branchings` branchings (the module note); the cells' segments are left in the ops' labels. A
    segment of at most min_cells cells is not split. shift: Scanpy's allow_kendall_tau_shift. Returns the number of
    segments."""
    var segs = List[_Segment]()
    ops.row(0, root)
    var far = ops.extreme(False, 0, 0, False)
    if far < 0:
        raise Error("ValueError: diffusion_pseudotime: no cell has a finite distance to the root")
    ops.row(0, far)
    segs.append(_Segment(far, max(ops.extreme(False, 0, 0, False), 0), n, True))
    for _ in range(branchings):  # driver-loop: over the branchings asked for
        # the segment to split, and its three tips
        var pick = -1
        var top = Float32(0)
        var tips = List[Int](length=3, fill=0)
        for i in range(len(segs)):  # driver-loop: over the segments
            if segs[i].cells < DPT_SPLIT_CELLS or segs[i].cells <= min_cells:
                continue
            var a = segs[i].first
            var b = segs[i].second
            var fresh = segs[i].third == -2
            if fresh:
                ops.row(0, a)
                ops.row(1, b)
                segs[i].third = ops.extreme(False, i, DPT_OF_TWO, False)
            var third = segs[i].third
            if third < 0:
                continue
            var value = _plus(map.distance(a, third), map.distance(b, third))
            if segs[i].undecided and _meets_another(map, segs, i):
                # the second tip is another segment's place: the cell farthest from all three takes it
                if not fresh:
                    ops.row(0, a)
                    ops.row(1, b)
                ops.row(2, third)
                var fourth = ops.extreme(False, i, DPT_OF_THREE, False)
                if fourth >= 0 and fourth != a and fourth != third:
                    b = fourth
                    value = _minus(value, map.distance(fourth, third))
            var along = map.distance(a, b)
            if not along > Float32(0):
                continue
            var score = ftz(identical_div(value, along))
            if score > top:
                top = score
                pick = i
                tips[0] = a
                tips[1] = b
                tips[2] = third
        if pick < 0:
            break  # no segment is left to split
        var cells = segs[pick].cells
        for p in range(3):  # small-loop(the three tips)
            ops.row(p, tips[p])
        var bounds = List[Int](length=3, fill=0)
        for p in range(3):  # small-loop(the three tips, each the start once)
            var position = ops.split_position(pick, cells, p)
            var late = shift and Float64(position) > 0.95 * Float64(cells)
            bounds[p] = Int(0.95 * Float64(position)) if late else position + 1
        var counts = ops.mark(pick, bounds[0], bounds[1], bounds[2])
        var made = List[_Segment]()
        for p in range(3):  # small-loop(the three branches)
            var end = ops.extreme(True, p, p, False)
            made.append(_Segment(tips[p], end if end >= 0 else tips[p], counts[p], False))
        var place = List[Int](length=4, fill=-1)
        var trunk = DPT_UNDECIDED
        if counts[DPT_UNDECIDED] > 0:
            ops.row(3, ops.extreme(True, DPT_UNDECIDED, DPT_OF_NONE, True))
            var one = ops.extreme(True, DPT_UNDECIDED, 3, False)
            ops.row(3, one)
            made.append(_Segment(one, ops.extreme(True, DPT_UNDECIDED, 3, False), counts[DPT_UNDECIDED], True))
        else:
            # no undecided cell: the branch whose nearest cells to the other two are nearest to theirs
            var near = List[Int](length=9, fill=-1)
            for p in range(3):  # small-loop(the three tips)
                for r in range(3):  # small-loop(the other two branches)
                    if r != p:
                        near[3 * p + r] = ops.extreme(True, r, p, True)
            var least = Float32(0)
            trunk = 0
            for p in range(3):  # small-loop(the three branches)
                var gap = Float32(0)
                for r in range(3):  # small-loop(the other two)
                    if r != p and near[3 * r + p] >= 0 and near[3 * p + r] >= 0:
                        gap = _plus(gap, map.distance(near[3 * r + p], near[3 * p + r]))
                if p == 0 or gap < least:
                    least = gap
                    trunk = p
            made[trunk].undecided = segs[pick].undecided
        for p in range(len(made)):  # small-loop(three or four)
            if p == trunk:
                place[p] = pick
                segs[pick] = made[p].copy()
            else:
                place[p] = len(segs)
                segs.append(made[p].copy())
        ops.relabel(place[0], place[1], place[2], place[3])
    return len(segs)
