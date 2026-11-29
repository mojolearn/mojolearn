# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The spatial graphs of `spatial_neighbors` as parallel items in a fixed order (lane spatial-1, 2026-11-29).

Squidpy's `gr.spatial_neighbors` for generic coordinates: a Delaunay, k-nearest-neighbour or radius graph of
the 2-D points, the radius-interval and percentile pruning of its distances, the diagonal, the spectral
transform, returned as the connectivities and the distances CSR (columns ascending in each row). The stages
are items of launches in the form of x_neighbors/graph_par.mojo (its `GA` arguments, `Lay` layout and `GExec`
executors; its unique-key merge sort `gp_sort` and integer scan `gp_scan` are reused as they are): the device
runs an item per thread (x_neighbors/spatial_dev.mojo), the host column runs the SAME items across its cores
(x_neighbors/spatial_host.mojo), and ONE driver (`sp_drive`) issues the stages in the same order with the same
control decisions on both. No item reads what another item of the same launch writes; the counters are
integer atomics. So the two columns agree bit for bit by construction.

THE GRID. The points go into a uniform grid of cells of side h (a cost rule over the input's extent and point
count: about two points per cell, never more than about 3 n cells) by one sort of unique (cell, point) keys.
Every search below visits cells ring by ring around its point and stops when no unvisited point can matter;
the cell of a point only decides the visiting order and that stop, never an answer, and every stop bound is
widened by three rings and a relative margin, so a last-bit difference in a cell index cannot drop a point.

DELAUNAY (exact, x_neighbors/spatial_exact.mojo). Each point is an independent item: its nearest point (an
exact squared-distance minimum, ties to the lower index) is a Delaunay neighbour; from it the item wraps
counterclockwise, each step taking the candidate strictly left of the current edge whose circle through the
point, the edge's end and itself holds no other left candidate (the exact in-circle sign), and, among
cocircular candidates, the most counterclockwise one; when no point is strictly left, the nearest point exactly
behind on the edge's line continues the wrap (collinear input), else the wrap ends on the hull and runs
clockwise from the nearest point the same way. The result is the edge set of the DELAUNAY SUBDIVISION: an edge
joins two points exactly when some circle through both has every other point strictly outside. For points in
general position this is the Delaunay triangulation (scipy.spatial.Delaunay's `vertex_neighbor_vertices`);
for cocircular points (a square grid) the chords of a cocircular polygon are NOT edges, where Qhull keeps an
arbitrary triangulation of them, so the graph is unique and deterministic. Collinear input gives the path
through the points. Repeated coordinates are refused.

kNN: `x_neighbors/items.mojo knn_sq_item` (the image's own exact k-NN body: squared distances ascending, ties
to the lower index, the point itself excluded) over the 2-D rows. RADIUS: every other point whose distance is
at most the radius (the boundary inclusive, as `radius_neighbors`), from the grid's rings. Every distance of
every source is `core/row_cells.mojo sqdist_diff_cell` (the one by-difference body) and `identical_sqrt`.
"""
from std.atomic import Atomic
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.row_cells import sqdist_diff_cell
from x_neighbors.items import FP, IP, knn_sq_item
from x_neighbors.graph_par import (
    GA, GExec, Lay, LP, FPU, IPU, LPU, GP_SCAN_PART, GP_SCAN_MID, GP_SCAN_FIN, GP_SORT_RUN_ST, GP_SORT_MERGE,
    gp_item, gp_scan, gp_sort, gp_scan_blocks,
)
from x_neighbors.spatial_exact import (
    W8, SP_EXACT_BITS, w_sign, w_sub, w_add, w_is_neg, w_mul_i64, w_abs_f32, sp_orient, sp_cross, sp_sq,
    sp_incircle, sp_low_bit, sp_top_bit, sp_exact_int,
)
from std.math import sqrt

# ------------------------------------------------------------------ sources, info words, refusal codes
comptime SP_SOURCE_DELAUNAY = 0
comptime SP_SOURCE_KNN = 1
comptime SP_SOURCE_RADIUS = 2

comptime SP_TRANSFORM_NONE = 0
comptime SP_TRANSFORM_SPECTRAL = 1

#: info words the driver writes: [0] conn nnz, [1] dist nnz, [2] the room a second run needs (0: it fit),
#: [3] the refusal code, [4] its point.
comptime SP_INFO_WORDS = 5
comptime SP_REFUSE_NONE = 0
comptime SP_REFUSE_DUPLICATE = 1
comptime SP_REFUSE_RANGE = 2

comptime SP_BOX_BLOCK = 1024
"""Points per item of the extent fold."""
comptime SP_CAP0 = 32
"""Delaunay neighbours a point holds before the driver reruns with the counted maximum (a degree above 32
needs a point ringed by 33 others: rare, and handled exactly)."""
comptime SP_RING_MARGIN = 3
"""Rings a stop bound is widened by (module note)."""
comptime SP_REL_MARGIN = Float32(1.001953125)
"""1 + 2^-9: the relative margin of a stop bound."""

# ------------------------------------------------------------------ slots (one numbering over the arenas)
comptime S_XY = 0          # f: the 2 n coordinates as given (row-major x, y)
comptime S_BOXP = 1        # f: 4 per extent block (min x, max x, min y, max y)
comptime S_FPAR = 2        # f: h, xmin, ymin, radius32, lo32, hi32, thr32, pick a, pick b
comptime S_D = 3           # f: the distance of every sorted entry
comptime S_SPEC = 4        # f: the spectral column factors (n)
comptime S_KD = 5          # f: kNN squared distances (n k)
comptime S_CDA = 6         # f: conn data out (room)
comptime S_DDA = 7         # f: dist data out (room)
comptime S_EXPP = 8        # i: 2 per extent block (low bit, top bit; sentinels when all zero)
comptime S_IPAR = 9        # i: n, gx, gy, E, cap, k, set_diag, entries, transform, interval, zero offset
comptime S_CSTART = 10     # i: cell starts (cells + 1)
comptime S_PERM = 11       # i: the points in (cell, point) order
comptime S_NBR = 12        # i: n cap Delaunay neighbours
comptime S_DEG = 13        # i: per-point counts, scanned in place (n + 1)
comptime S_DEGP = 14       # i: the scan's parts
comptime S_ALIVE = 15      # i: per entry 0 dead, 1 edge, 2 diagonal
comptime S_FC = 16         # i: conn keep flags, scanned (room + 1)
comptime S_FCP = 17        # i: parts
comptime S_FD = 18         # i: dist keep flags, scanned (room + 1)
comptime S_FDP = 19        # i: parts
comptime S_ROWS = 20       # i: the first entry of each row (n + 1)
comptime S_COL = 21        # i: conn entries per column (n)
comptime S_INFO = 22       # i: [0] max degree, [1] the lowest point with a repeated coordinate pair (n: none)
comptime S_KI = 23         # i: kNN neighbours (n k)
comptime S_CIX = 24        # i: conn indices out (room)
comptime S_DIX = 25        # i: dist indices out (room)
comptime S_CIP = 26        # i: conn indptr out (n + 1)
comptime S_DIP = 27        # i: dist indptr out (n + 1)
comptime S_IXY = 28        # l: the exact integer coordinates (2 n)
comptime S_CKEY = 29       # l: cell keys (n)
comptime S_CKEY2 = 30      # l: their sort's second slot
comptime S_EKEY = 31       # l: entry keys row * n + col (room)
comptime S_EKEY2 = 32      # l: their sort's second slot
comptime S_PKEY = 33       # l: percentile keys (room when a percentile is asked, else 1)
comptime S_PKEY2 = 34      # l: their sort's second slot
comptime S_NSLOT = 35

# I_PAR words
comptime P_N = 0
comptime P_GX = 1
comptime P_GY = 2
comptime P_E = 3
comptime P_CAP = 4
comptime P_K = 5
comptime P_DIAG = 6
comptime P_ENTRIES = 7
comptime P_TRANSFORM = 8
comptime P_INTERVAL = 9
comptime P_ZERO = 10
comptime P_EXACT = 11
comptime P_WORDS = 12

# F_PAR words
comptime Q_H = 0
comptime Q_XMIN = 1
comptime Q_YMIN = 2
comptime Q_RADIUS = 3
comptime Q_LO = 4
comptime Q_HI = 5
comptime Q_THR = 6
comptime Q_PICK = 7
comptime Q_WORDS = 10

# ------------------------------------------------------------------ stage ids (after graph_par's five)
comptime SP_ZERO_I = 5
comptime SP_BOX_PART = 6
comptime SP_BOX_FIN = 7
comptime SP_CELL_KEYS = 8
comptime SP_CELL_PERM = 9
comptime SP_CELL_START = 10
comptime SP_WRAP = 11
comptime SP_DT_KEYS = 12
comptime SP_KNN_KEYS = 13
comptime SP_RADIUS = 14
comptime SP_DIAG_KEYS = 15
comptime SP_EVAL = 16
comptime SP_PICK = 17
comptime SP_PRUNE = 18
comptime SP_FLAGS = 19
comptime SP_ROW_START = 20
comptime SP_COL_COUNT = 21
comptime SP_SPEC_D = 22
comptime SP_OUT = 23
comptime SP_INDPTR = 24
comptime SP_NST = 25


@always_inline
def _off(g: GA, slot: Int) -> Int:
    return Int(g.lay.unsafe_load(slot))


@always_inline
def _f(g: GA, slot: Int) -> FP:
    return g.f.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _i(g: GA, slot: Int) -> IP:
    return g.i.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _l(g: GA, slot: Int) -> LP:
    return g.l.unsafe_offset(_off(g, slot)).unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _ip(g: GA, word: Int) -> Int:
    return Int(_i(g, S_IPAR).unsafe_load(word))


@always_inline
def _fp(g: GA, word: Int) -> Float32:
    return _f(g, S_FPAR).unsafe_load(word)


@always_inline
def _xi(g: GA, t: Int) -> Int64:
    return _l(g, S_IXY).unsafe_load(2 * t)


@always_inline
def _yi(g: GA, t: Int) -> Int64:
    return _l(g, S_IXY).unsafe_load(2 * t + 1)


@always_inline
def _dist(g: GA, a: Int, b: Int) -> Float32:
    """The euclidean distance of points a and b: the one by-difference body, then the square root."""
    var xy = _f(g, S_XY)
    return identical_sqrt(sqdist_diff_cell(xy, xy, a, b, 2))


@always_inline
def _cell_axis(v: Float32, lo: Float32, h: Float32, cells: Int) -> Int:
    var c = Int(identical_div(ftz(ftz(v) - ftz(lo)), h))
    if c < 0:
        return 0
    if c >= cells:
        return cells - 1
    return c


@always_inline
def _cell_xy(g: GA, t: Int) -> Tuple[Int, Int]:
    var xy = _f(g, S_XY)
    var h = _fp(g, Q_H)
    return (_cell_axis(xy.unsafe_load(2 * t), _fp(g, Q_XMIN), h, _ip(g, P_GX)),
            _cell_axis(xy.unsafe_load(2 * t + 1), _fp(g, Q_YMIN), h, _ip(g, P_GY)))


@always_inline
def _ring_cell(g: GA, cx: Int, cy: Int, k: Int, idx: Int) -> Int:
    """Cell idx of the ring at Chebyshev distance k around (cx, cy), or -1 outside the grid. Ring k > 0 holds
    8 k cells, its four sides of 2 k cells each in turn; ring 0 is the cell itself."""
    var x = cx
    var y = cy
    if k > 0:
        var side = 2 * k
        var edge = idx // side
        var o = idx - edge * side
        if edge == 0:
            x = cx - k + o
            y = cy - k
        elif edge == 1:
            x = cx + k
            y = cy - k + o
        elif edge == 2:
            x = cx + k - o
            y = cy + k
        else:
            x = cx - k
            y = cy + k - o
    var gx = _ip(g, P_GX)
    var gy = _ip(g, P_GY)
    if x < 0 or y < 0 or x >= gx or y >= gy:
        return -1
    return y * gx + x


@always_inline
def _ring_cells(k: Int) -> Int:
    return 8 * k if k > 0 else 1


@always_inline
def _ring_last(g: GA, cx: Int, cy: Int) -> Int:
    """The ring that reaches the farthest cell of the grid."""
    return max(max(cx, _ip(g, P_GX) - 1 - cx), max(cy, _ip(g, P_GY) - 1 - cy))


@always_inline
def _stop(g: GA, k: Int, bound: Float32) -> Bool:
    """No point outside rings 0 .. k - 1 can lie within `bound` of the centre (module note: the bound and the
    rings are widened). A NaN or infinite bound never stops."""
    var reach = Float32(k - SP_RING_MARGIN) * _fp(g, Q_H)
    return reach > bound * SP_REL_MARGIN


# ------------------------------------------------------------------ items
@always_inline
def _sp_zero_i(t: Int, g: GA):
    """n4 the int32 slot, n5 the value: slot[t] = value (the device arenas are not zeroed by their alloc)."""
    _i(g, g.n4).unsafe_store(t, Int32(g.n5))


@always_inline
def _sp_box_part(t: Int, g: GA):
    """Extent block t (SP_BOX_BLOCK points): min / max of x and y, and the lowest-bit and top-bit exponents of
    its nonzero coordinates (sentinels 100000 / -100000 when all are zero). Exact (comparisons only)."""
    var n = _ip(g, P_N)
    var xy = _f(g, S_XY)
    var lo = t * SP_BOX_BLOCK
    var hi = min(lo + SP_BOX_BLOCK, n)
    var x0 = xy.unsafe_load(2 * lo)
    var y0 = xy.unsafe_load(2 * lo + 1)
    var x1 = x0
    var y1 = y0
    var low = 100000
    var top = -100000
    for p in range(lo, hi):
        var x = xy.unsafe_load(2 * p)
        var y = xy.unsafe_load(2 * p + 1)
        if x < x0:
            x0 = x
        if x > x1:
            x1 = x
        if y < y0:
            y0 = y
        if y > y1:
            y1 = y
        if x != Float32(0):
            low = min(low, sp_low_bit(x))
            top = max(top, sp_top_bit(x))
        if y != Float32(0):
            low = min(low, sp_low_bit(y))
            top = max(top, sp_top_bit(y))
    var bp = _f(g, S_BOXP)
    bp.unsafe_store(4 * t, x0)
    bp.unsafe_store(4 * t + 1, x1)
    bp.unsafe_store(4 * t + 2, y0)
    bp.unsafe_store(4 * t + 3, y1)
    _i(g, S_EXPP).unsafe_store(2 * t, Int32(low))
    _i(g, S_EXPP).unsafe_store(2 * t + 1, Int32(top))


@always_inline
def _sp_box_fin(t: Int, g: GA):
    """ONE item: the blocks' extents and exponents folded into block 0's words (n4 the block count)."""
    var bp = _f(g, S_BOXP)
    var ep = _i(g, S_EXPP)
    for b in range(1, g.n4):
        if bp.unsafe_load(4 * b) < bp.unsafe_load(0):
            bp.unsafe_store(0, bp.unsafe_load(4 * b))
        if bp.unsafe_load(4 * b + 1) > bp.unsafe_load(1):
            bp.unsafe_store(1, bp.unsafe_load(4 * b + 1))
        if bp.unsafe_load(4 * b + 2) < bp.unsafe_load(2):
            bp.unsafe_store(2, bp.unsafe_load(4 * b + 2))
        if bp.unsafe_load(4 * b + 3) > bp.unsafe_load(3):
            bp.unsafe_store(3, bp.unsafe_load(4 * b + 3))
        if ep.unsafe_load(2 * b) < ep.unsafe_load(0):
            ep.unsafe_store(0, ep.unsafe_load(2 * b))
        if ep.unsafe_load(2 * b + 1) > ep.unsafe_load(1):
            ep.unsafe_store(1, ep.unsafe_load(2 * b + 1))


@always_inline
def _sp_cell_keys(t: Int, g: GA):
    """Point t: its exact integer coordinates and its unique (cell, point) key."""
    var n = _ip(g, P_N)
    var e = _ip(g, P_E)
    var xy = _f(g, S_XY)
    if _ip(g, P_EXACT) != 0:
        _l(g, S_IXY).unsafe_store(2 * t, sp_exact_int(xy.unsafe_load(2 * t), e))
        _l(g, S_IXY).unsafe_store(2 * t + 1, sp_exact_int(xy.unsafe_load(2 * t + 1), e))
    var c = _cell_xy(g, t)
    _l(g, S_CKEY).unsafe_store(t, Int64(c[1] * _ip(g, P_GX) + c[0]) * Int64(n) + Int64(t))


@always_inline
def _sp_cell_perm(t: Int, g: GA):
    """Sorted position t: its point (n4 the slot holding the sorted cell keys)."""
    var n = Int64(_ip(g, P_N))
    _i(g, S_PERM).unsafe_store(t, Int32(Int(_l(g, g.n4).unsafe_load(t) % n)))


@always_inline
def _lower_bound(keys: LP, count: Int, v: Int64) -> Int:
    var a = 0
    var b = count
    while a < b:
        var mid = (a + b) // 2
        if keys.unsafe_load(mid) < v:
            a = mid + 1
        else:
            b = mid
    return a


@always_inline
def _sp_cell_start(t: Int, g: GA):
    """Cell t's first sorted position (n4 the sorted cell keys); t = cells gives n."""
    var n = _ip(g, P_N)
    _i(g, S_CSTART).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), n, Int64(t) * Int64(n))))


@always_inline
def _sp_nearest(g: GA, p: Int) -> Int:
    """Point p's nearest other point (exact squared distance, ties to the lower index); -2 when a point repeats
    p's coordinates; -1 when p is alone."""
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var c = _cell_xy(g, p)
    var px = _xi(g, p)
    var py = _yi(g, p)
    var best = -1
    var bx = Int64(0)
    var by = Int64(0)
    var bound = bitcast[DType.float32](UInt32(0x7F800000))
    var last = _ring_last(g, c[0], c[1])
    for k in range(last + 1):
        if best >= 0 and _stop(g, k, bound):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell(g, c[0], c[1], k, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == p:
                    continue
                # (`best`, `bx`, `by`: the nearest so far and its exact offset)
                var sx = _xi(g, s) - px
                var sy = _yi(g, s) - py
                if sx == Int64(0) and sy == Int64(0):
                    return -2
                var better = best < 0
                if not better:
                    var cmp = w_sign(w_sub(sp_sq(sx, sy), sp_sq(bx, by)))
                    better = cmp < 0 or (cmp == 0 and s < best)
                if better:
                    best = s
                    bx = sx
                    by = sy
                    bound = _dist(g, p, s)
    return best


@always_inline
def _sp_step(g: GA, p: Int, q: Int, ccw: Bool) -> Int:
    """The Delaunay neighbour of p after q, counterclockwise (ccw) or clockwise (module note); -1 when the wrap
    ends on the hull."""
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var c = _cell_xy(g, p)
    var px = _xi(g, p)
    var py = _yi(g, p)
    var qx = _xi(g, q) - px
    var qy = _yi(g, q) - py
    var sgn = 1 if ccw else -1
    var dq = _dist(g, p, q)
    var e2 = 2 * _ip(g, P_E)
    var best = -1
    var bx = Int64(0)
    var by = Int64(0)
    var behind = -1
    var hx = Int64(0)
    var hy = Int64(0)
    var bound = bitcast[DType.float32](UInt32(0x7F800000))
    var last = _ring_last(g, c[0], c[1])
    for k in range(last + 1):
        if best >= 0 and _stop(g, k, bound):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell(g, c[0], c[1], k, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == p or s == q:
                    continue
                var sx = _xi(g, s) - px
                var sy = _yi(g, s) - py
                var o = sp_orient(qx, qy, sx, sy) * sgn
                if o > 0:
                    var better = best < 0
                    if not better:
                        var ic = sp_incircle(qx, qy, bx, by, sx, sy) * sgn
                        better = ic < 0 or (ic == 0 and sp_orient(bx, by, sx, sy) * sgn > 0)
                    if better:
                        best = s
                        bx = sx
                        by = sy
                        # the circle through p, q, s lies within 2 R of p: R = |q| |s| |s - q| / (2 |q x s|)
                        var area = w_abs_f32(sp_cross(qx, qy, sx, sy), e2)
                        var num = identical_mul(identical_mul(dq, _dist(g, p, s)), _dist(g, q, s))
                        bound = identical_div(num, area)
                elif o == 0 and best < 0:
                    # exactly on q's line through p: a candidate only behind p (q's opposite ray), the nearest
                    if w_is_neg(w_add(w_mul_i64(qx, sx), w_mul_i64(qy, sy))):
                        var nearer = behind < 0
                        if not nearer:
                            var cmp = w_sign(w_sub(sp_sq(sx, sy), sp_sq(hx, hy)))
                            nearer = cmp < 0 or (cmp == 0 and s < behind)
                        if nearer:
                            behind = s
                            hx = sx
                            hy = sy
    if best >= 0:
        return best
    return behind


@always_inline
def _sp_emit(g: GA, p: Int, cap: Int, mut deg: Int, s: Int):
    if deg < cap:
        _i(g, S_NBR).unsafe_store(p * cap + deg, Int32(s))
    deg += 1


@always_inline
def _sp_wrap(t: Int, g: GA):
    """Point t's Delaunay neighbours (module note) into its cap slots, their count into S_DEG[t] (the true
    count even past cap, the maximum into S_INFO[0]); a repeated coordinate pair lowers S_INFO[1] to t."""
    var n = _ip(g, P_N)
    var cap = _ip(g, P_CAP)
    var deg = 0
    var q0 = _sp_nearest(g, t)
    if q0 == -2:
        _ = Atomic[Int32].min(_i(g, S_INFO) + 1, Int32(t))
        _i(g, S_DEG).unsafe_store(t, Int32(0))
        return
    if q0 >= 0:
        _sp_emit(g, t, cap, deg, q0)
        var cur = q0
        var closed = False
        for _ in range(n):  # at most n - 1 neighbours
            var nxt = _sp_step(g, t, cur, True)
            if nxt < 0:
                break
            if nxt == q0:
                closed = True
                break
            _sp_emit(g, t, cap, deg, nxt)
            cur = nxt
        if not closed:
            cur = q0
            for _ in range(n):  # at most n - 1 neighbours
                var nxt = _sp_step(g, t, cur, False)
                if nxt < 0 or nxt == q0:
                    break
                _sp_emit(g, t, cap, deg, nxt)
                cur = nxt
    _i(g, S_DEG).unsafe_store(t, Int32(deg))
    _ = Atomic[Int32].max(_i(g, S_INFO), Int32(deg))


@always_inline
def _sp_dt_keys(t: Int, g: GA):
    """Point t's Delaunay neighbours as entry keys at its scanned offset."""
    var n = Int64(_ip(g, P_N))
    var cap = _ip(g, P_CAP)
    var deg = _i(g, S_DEG)
    var off = Int(deg.unsafe_load(t))
    var cnt = Int(deg.unsafe_load(t + 1)) - off
    var keys = _l(g, S_EKEY)
    for j in range(cnt):
        keys.unsafe_store(off + j, Int64(t) * n + Int64(Int(_i(g, S_NBR).unsafe_load(t * cap + j))))


@always_inline
def _sp_knn_keys(t: Int, g: GA):
    """Point t's k nearest other points (the image's k-NN body) as entry keys."""
    var n = _ip(g, P_N)
    var k = _ip(g, P_K)
    var xy = _f(g, S_XY)
    knn_sq_item(t, xy, xy, _f(g, S_KD), _i(g, S_KI), n, n, 2, k, 1)
    var keys = _l(g, S_EKEY)
    for j in range(k):
        keys.unsafe_store(t * k + j, Int64(t) * Int64(n) + Int64(Int(_i(g, S_KI).unsafe_load(t * k + j))))


@always_inline
def _sp_radius(t: Int, g: GA):
    """Point t's other points within the radius (distance <= radius32, inclusive). n4 = 0: their count into
    S_DEG[t]; n4 = 1: their entry keys at the scanned offset S_DEG[t]. The same visits in the same order.

    WHY THE CELL GRID AND NOT `RadiusNeighbors`' RANDOM BALL COVER (lane spatial-2, 2026-11-29, by cost). The
    ball cover (neighbors/impl/ball_cover, the core image) is the package's radius search for points of any
    dimension under any triangle-inequality metric: it samples about sqrt(n) landmarks, assigns every point to
    its nearest landmark (n sqrt(n) distances) and prunes a query's landmarks by the triangle inequality, so a
    query still scans about sqrt(n) landmarks before its candidates. For points in the plane the grid this
    stage reads is already built for the call (the Delaunay and kNN stages share it): one sort of n keys, and
    a query visits only the rings of cells within radius + three cells, about (2 r / h + 7)^2 cells of about
    two points each, with no sqrt(n) term and no landmark draw. The ball cover also lives in the core image
    and is reached through the stateful `RadiusNeighbors` estimator (fit, then query), so serving this stage
    would mean a second binary call and a copy of the points per call. So the grid stays for 2-D points and
    the ball cover keeps every other dimension and metric: one search per job, not two for the same one."""
    var n = _ip(g, P_N)
    var fill = g.n4 != 0
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var radius = _fp(g, Q_RADIUS)
    var c = _cell_xy(g, t)
    var last = _ring_last(g, c[0], c[1])
    var off = Int(_i(g, S_DEG).unsafe_load(t)) if fill else 0
    var keys = _l(g, S_EKEY)
    var cnt = 0
    for k in range(last + 1):
        if _stop(g, k, radius):
            break
        for idx in range(_ring_cells(k)):
            var cell = _ring_cell(g, c[0], c[1], k, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == t:
                    continue
                if _dist(g, t, s) <= radius:
                    if fill:
                        keys.unsafe_store(off + cnt, Int64(t) * Int64(n) + Int64(s))
                    cnt += 1
    if not fill:
        _i(g, S_DEG).unsafe_store(t, Int32(cnt))


@always_inline
def _sp_diag_keys(t: Int, g: GA):
    """The diagonal entry of row t after the n4 edge entries."""
    var n = Int64(_ip(g, P_N))
    _l(g, S_EKEY).unsafe_store(g.n4 + t, Int64(t) * n + Int64(t))


@always_inline
def _sp_eval(t: Int, g: GA):
    """Sorted entry t (n4 the sorted entry keys): its distance and its state after the radius interval
    (Squidpy prunes an edge whose distance is below lo32 or above hi32; the diagonal is kept); with a
    percentile (n5 = 1) its percentile key: the distance, 0 for a pruned edge or the diagonal, as float bits
    above the entry index."""
    var n = Int64(_ip(g, P_N))
    var key = _l(g, g.n4).unsafe_load(t)
    var r = Int(key // n)
    var col = Int(key - Int64(r) * n)
    var d = Float32(0)
    var alive = 2
    if r != col:
        d = _dist(g, r, col)
        alive = 1
        if _ip(g, P_INTERVAL) != 0 and (d < _fp(g, Q_LO) or d > _fp(g, Q_HI)):
            alive = 0
    _f(g, S_D).unsafe_store(t, d)
    _i(g, S_ALIVE).unsafe_store(t, Int32(alive))
    if g.n5 != 0:
        var v = d if alive == 1 else Float32(0)
        var bits = Int64(Int(bitcast[DType.uint32](v)))
        _l(g, S_PKEY).unsafe_store(t, (bits << Int64(32)) | Int64(t))


@always_inline
def _sp_pick(t: Int, g: GA):
    """The percentile's two order statistics: combined rank n6 + t (t = 0, 1) of the zero offset's zeros
    followed by the sorted percentile keys (n4 their slot) into Q_PICK + t."""
    var z = _ip(g, P_ZERO)
    var rank = g.n6 + t
    var v = Float32(0)
    if rank >= z:
        var bits = (_l(g, g.n4).unsafe_load(rank - z) >> Int64(32)) & Int64(0xFFFFFFFF)
        v = bitcast[DType.float32](UInt32(Int(bits)))
    _f(g, S_FPAR).unsafe_store(Q_PICK + t, v)


@always_inline
def _sp_prune(t: Int, g: GA):
    """The percentile: an edge whose distance is above thr32 is pruned."""
    if Int(_i(g, S_ALIVE).unsafe_load(t)) == 1 and _f(g, S_D).unsafe_load(t) > _fp(g, Q_THR):
        _i(g, S_ALIVE).unsafe_store(t, Int32(0))


@always_inline
def _sp_flags(t: Int, g: GA):
    """Entry t's keep flags: conn keeps every live entry (the diagonal included), dist every live edge whose
    distance is not zero (Squidpy's `eliminate_zeros`)."""
    var alive = Int(_i(g, S_ALIVE).unsafe_load(t))
    _i(g, S_FC).unsafe_store(t, Int32(1 if alive > 0 else 0))
    _i(g, S_FD).unsafe_store(t, Int32(1 if alive == 1 and _f(g, S_D).unsafe_load(t) != Float32(0) else 0))


@always_inline
def _sp_row_start(t: Int, g: GA):
    """Row t's first sorted entry (n4 the sorted entry keys); t = n gives the entry count."""
    var n = Int64(_ip(g, P_N))
    _i(g, S_ROWS).unsafe_store(t, Int32(_lower_bound(_l(g, g.n4), _ip(g, P_ENTRIES), Int64(t) * n)))


@always_inline
def _sp_col_count(t: Int, g: GA):
    """Entry t, when conn keeps it, counts once in its column (an integer atomic: order-free)."""
    if Int(_i(g, S_ALIVE).unsafe_load(t)) > 0:
        var n = Int64(_ip(g, P_N))
        var key = _l(g, g.n4).unsafe_load(t)
        var col = Int(key - (key // n) * n)
        _ = Atomic[Int32].fetch_add(_i(g, S_COL) + col, Int32(1))


@always_inline
def _sp_spec_d(t: Int, g: GA):
    """Column t's spectral factor sqrt(1 / its sum); every kept entry weighs 1, so the sum is its count,
    exact. A column with no entry gives +inf, as Squidpy's 1 / 0."""
    var s = Float32(Int(_i(g, S_COL).unsafe_load(t)))
    _f(g, S_SPEC).unsafe_store(t, identical_sqrt(identical_div(Float32(1), s)))


@always_inline
def _sp_out(t: Int, g: GA):
    """Entry t into its scanned places of the two outputs (n4 the sorted entry keys)."""
    var n = Int64(_ip(g, P_N))
    var key = _l(g, g.n4).unsafe_load(t)
    var r = Int(key // n)
    var col = Int(key - Int64(r) * n)
    var fc = _i(g, S_FC)
    var fd = _i(g, S_FD)
    if Int(fc.unsafe_load(t + 1)) > Int(fc.unsafe_load(t)):
        var at = Int(fc.unsafe_load(t))
        _i(g, S_CIX).unsafe_store(at, Int32(col))
        var w = Float32(1)
        if _ip(g, P_TRANSFORM) == SP_TRANSFORM_SPECTRAL:
            w = identical_mul(_f(g, S_SPEC).unsafe_load(r), _f(g, S_SPEC).unsafe_load(col))
        _f(g, S_CDA).unsafe_store(at, w)
    if Int(fd.unsafe_load(t + 1)) > Int(fd.unsafe_load(t)):
        var at = Int(fd.unsafe_load(t))
        _i(g, S_DIX).unsafe_store(at, Int32(col))
        _f(g, S_DDA).unsafe_store(at, _f(g, S_D).unsafe_load(t))


@always_inline
def _sp_indptr(t: Int, g: GA):
    """Row t's offsets in the two outputs: the scanned flags at its first entry."""
    var first = Int(_i(g, S_ROWS).unsafe_load(t))
    _i(g, S_CIP).unsafe_store(t, _i(g, S_FC).unsafe_load(first))
    _i(g, S_DIP).unsafe_store(t, _i(g, S_FD).unsafe_load(first))


@always_inline
def sp_item[S: Int](t: Int, g: GA):
    """Stage S's item t: graph_par's scan and sort stages as they are, then this module's."""
    comptime if S < SP_ZERO_I:
        gp_item[S](t, g)
    elif S == SP_ZERO_I:
        _sp_zero_i(t, g)
    elif S == SP_BOX_PART:
        _sp_box_part(t, g)
    elif S == SP_BOX_FIN:
        _sp_box_fin(t, g)
    elif S == SP_CELL_KEYS:
        _sp_cell_keys(t, g)
    elif S == SP_CELL_PERM:
        _sp_cell_perm(t, g)
    elif S == SP_CELL_START:
        _sp_cell_start(t, g)
    elif S == SP_WRAP:
        _sp_wrap(t, g)
    elif S == SP_DT_KEYS:
        _sp_dt_keys(t, g)
    elif S == SP_KNN_KEYS:
        _sp_knn_keys(t, g)
    elif S == SP_RADIUS:
        _sp_radius(t, g)
    elif S == SP_DIAG_KEYS:
        _sp_diag_keys(t, g)
    elif S == SP_EVAL:
        _sp_eval(t, g)
    elif S == SP_PICK:
        _sp_pick(t, g)
    elif S == SP_PRUNE:
        _sp_prune(t, g)
    elif S == SP_FLAGS:
        _sp_flags(t, g)
    elif S == SP_ROW_START:
        _sp_row_start(t, g)
    elif S == SP_COL_COUNT:
        _sp_col_count(t, g)
    elif S == SP_SPEC_D:
        _sp_spec_d(t, g)
    elif S == SP_OUT:
        _sp_out(t, g)
    elif S == SP_INDPTR:
        _sp_indptr(t, g)


# ------------------------------------------------------------------ the driver (both columns)
@fieldwise_init
struct SpatialRequest(Copyable, Movable):
    """One `spatial_neighbors` graph: `coords` (n x 2 float32, finite), the source, k (kNN), radius32 (the
    largest float32 at most the radius: the search's inclusive bound), the interval (lo32 the smallest float32
    at least its low end, hi32 the largest at most its high end), the percentile (< 0: none) and its zero
    offset, set_diag, the transform, and the caller's output words (`room` entries each, the indptrs n + 1,
    info SP_INFO_WORDS int32)."""
    var coords: Int
    var n: Int
    var source: Int
    var k: Int
    var radius32: Float32
    var interval: Bool
    var lo32: Float32
    var hi32: Float32
    var percentile: Float64
    var set_diag: Bool
    var transform: Int
    var room: Int
    var conn_indptr: Int
    var conn_indices: Int
    var conn_data: Int
    var dist_indptr: Int
    var dist_indices: Int
    var dist_data: Int
    var info: Int


def _sp_cells_max(n: Int) -> Int:
    """The most grid cells any extent can take (`_sp_grid`): n / 2 + 2 n + 1, rounded up."""
    return 3 * n + 2


def _sp_layout(mut lb: Lay, n: Int, room: Int, cap: Int, request: SpatialRequest):
    var nb = (n + SP_BOX_BLOCK - 1) // SP_BOX_BLOCK
    var kn = n * request.k if request.source == SP_SOURCE_KNN else 1
    var pct = request.percentile >= 0.0
    lb.f(S_XY, 2 * n)
    lb.f(S_BOXP, 4 * nb)
    lb.f(S_FPAR, Q_WORDS)
    lb.f(S_D, room)
    lb.f(S_SPEC, n if request.transform == SP_TRANSFORM_SPECTRAL else 1)
    lb.f(S_KD, kn)
    lb.f(S_CDA, room)
    lb.f(S_DDA, room)
    lb.i(S_EXPP, 2 * nb)
    lb.i(S_IPAR, P_WORDS)
    lb.i(S_CSTART, _sp_cells_max(n) + 1)
    lb.i(S_PERM, n)
    lb.i(S_NBR, n * cap if request.source == SP_SOURCE_DELAUNAY else 1)
    lb.i(S_DEG, n + 1)
    lb.i(S_DEGP, gp_scan_blocks(n) + 1)
    lb.i(S_ALIVE, room)
    lb.i(S_FC, room + 1)
    lb.i(S_FCP, gp_scan_blocks(room) + 1)
    lb.i(S_FD, room + 1)
    lb.i(S_FDP, gp_scan_blocks(room) + 1)
    lb.i(S_ROWS, n + 1)
    lb.i(S_COL, n if request.transform == SP_TRANSFORM_SPECTRAL else 1)
    lb.i(S_INFO, 2)
    lb.i(S_KI, kn)
    lb.i(S_CIX, room)
    lb.i(S_DIX, room)
    lb.i(S_CIP, n + 1)
    lb.i(S_DIP, n + 1)
    lb.l(S_IXY, 2 * n)
    lb.l(S_CKEY, n)
    lb.l(S_CKEY2, n)
    lb.l(S_EKEY, room)
    lb.l(S_EKEY2, room)
    lb.l(S_PKEY, room if pct else 1)
    lb.l(S_PKEY2, room if pct else 1)


def _sp_grid(n: Int, w: Float32, hh: Float32) -> Float32:
    """The cell side: about two points per cell over the extent's area, and never narrower than the longer
    side over n (so at most n / 2 + 2 n + 1 cells); 1 for a single point. A cost rule over n and the extent."""
    var wd = Float64(w)
    var hd = Float64(hh)
    var side = max(wd, hd)
    if not (side > 0.0):
        return Float32(1)
    var h = side / Float64(n)
    var area = wd * hd
    if area > 0.0:
        h = max(h, sqrt(2.0 * area / Float64(n)))
    var h32 = Float32(h)
    if not (h32 > Float32(0)) or h32 > Float32(3.0e38):
        return Float32(1)
    return h32


def sp_float_below(v: Float64) -> Float32:
    """The largest float32 at most v (v >= 0 and finite): `d <= v` for a float32 d is `d <= sp_float_below(v)`
    and `d > v` is `d > sp_float_below(v)`."""
    var f = Float32(v)
    if Float64(f) > v:
        var bits = bitcast[DType.uint32](f)
        f = bitcast[DType.float32](bits - UInt32(1)) if bits > UInt32(0) else Float32(0)
    return f


def _sp_info(request: SpatialRequest, word: Int, value: Int):
    IPU(unsafe_from_address=request.info).unsafe_store(word, Int32(value))


def sp_drive[E: GExec](mut ex: E, request: SpatialRequest) raises:
    """The whole graph on one column (module note). The info words say what happened: the two nnz, or the
    room a second run needs, or a refusal code and its point."""
    var n = request.n
    var room = request.room
    for w in range(SP_INFO_WORDS):  # driver-loop: over the fixed info words
        _sp_info(request, w, 0)
    var cap = SP_CAP0
    # driver-loop: over at most two runs (the second with the counted Delaunay degree)
    for _attempt in range(2):
        var lb = Lay(S_NSLOT)
        _sp_layout(lb, n, room, cap, request)
        var g = ex.alloc(lb)
        ex.up_f(S_XY, request.coords, 2 * n)
        var ipar = List[Int32](length=P_WORDS, fill=Int32(0))
        ipar[P_N] = Int32(n)
        ipar[P_CAP] = Int32(cap)
        ipar[P_K] = Int32(request.k)
        ipar[P_DIAG] = Int32(1 if request.set_diag else 0)
        ipar[P_TRANSFORM] = Int32(request.transform)
        ipar[P_INTERVAL] = Int32(1 if request.interval else 0)
        ipar[P_ZERO] = Int32(0 if request.set_diag else n)
        ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
        # the extent and the exponent range
        var nb = (n + SP_BOX_BLOCK - 1) // SP_BOX_BLOCK
        var q = g
        q.n4 = nb
        ex.run(SP_BOX_PART, nb, q)
        ex.run(SP_BOX_FIN, 1, q)
        var box = ex.get_fs(S_BOXP, 4)
        var exps = ex.get_is(S_EXPP, 2)
        var low = Int(exps[0])
        var top = Int(exps[1])
        var exact = request.source == SP_SOURCE_DELAUNAY
        if exact and top > low and top - low > SP_EXACT_BITS:
            _sp_info(request, 3, SP_REFUSE_RANGE)
            _sp_info(request, 4, top - low)
            return
        var h = _sp_grid(n, ftz(box[1] - box[0]), ftz(box[3] - box[2]))
        var gx = Int(Float64(ftz(box[1] - box[0])) / Float64(h)) + 1
        var gy = Int(Float64(ftz(box[3] - box[2])) / Float64(h)) + 1
        if gx * gy > _sp_cells_max(n):
            # a rounding at the cap: one more row of cells is folded into the last
            gy = max(1, _sp_cells_max(n) // gx)
        ipar[P_GX] = Int32(gx)
        ipar[P_GY] = Int32(gy)
        ipar[P_E] = Int32(low if top > low else 0)
        ipar[P_EXACT] = Int32(1 if exact else 0)
        ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
        var fpar = List[Float32](length=Q_WORDS, fill=Float32(0))
        fpar[Q_H] = h
        fpar[Q_XMIN] = box[0]
        fpar[Q_YMIN] = box[2]
        fpar[Q_RADIUS] = request.radius32
        fpar[Q_LO] = request.lo32
        fpar[Q_HI] = request.hi32
        ex.up_f(S_FPAR, Int(fpar.unsafe_ptr()), Q_WORDS)
        # the grid: (cell, point) keys sorted, the points in that order, the cell starts
        ex.run(SP_CELL_KEYS, n, q)
        var ck = gp_sort(ex, g, S_CKEY, S_CKEY2, n)
        q.n4 = ck
        ex.run(SP_CELL_PERM, n, q)
        ex.run(SP_CELL_START, gx * gy + 1, q)
        # the source's edges as entry keys
        var edges: Int
        if request.source == SP_SOURCE_KNN:
            edges = n * request.k
            if edges + (n if request.set_diag else 0) > room:
                _sp_info(request, 2, edges + (n if request.set_diag else 0))
                return
            ex.run(SP_KNN_KEYS, n, q)
        else:
            if request.source == SP_SOURCE_DELAUNAY:
                # the maximum degree from 0, the lowest repeated point from n (none)
                var info0: List[Int32] = [Int32(0), Int32(n)]
                ex.up_i(S_INFO, Int(info0.unsafe_ptr()), 2)
                ex.run(SP_WRAP, n, q)
                var flags = ex.get_is(S_INFO, 2)
                if Int(flags[1]) < n:
                    _sp_info(request, 3, SP_REFUSE_DUPLICATE)
                    _sp_info(request, 4, Int(flags[1]))
                    return
                if Int(flags[0]) > cap:
                    cap = Int(flags[0])
                    continue
            else:
                var c0 = q
                c0.n4 = 0
                ex.run(SP_RADIUS, n, c0)
            gp_scan(ex, g, S_DEG, S_DEGP, n)
            edges = ex.get_i(S_DEG, n)
            if edges + (n if request.set_diag else 0) > room:
                _sp_info(request, 2, edges + (n if request.set_diag else 0))
                return
            if request.source == SP_SOURCE_DELAUNAY:
                ex.run(SP_DT_KEYS, n, q)
            else:
                var c1 = q
                c1.n4 = 1
                ex.run(SP_RADIUS, n, c1)
        var entries = edges
        if request.set_diag:
            var dg = q
            dg.n4 = edges
            ex.run(SP_DIAG_KEYS, n, dg)
            entries = edges + n
        ipar[P_ENTRIES] = Int32(entries)
        ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
        var ek = gp_sort(ex, g, S_EKEY, S_EKEY2, entries) if entries > 0 else S_EKEY
        var ev = q
        ev.n4 = ek
        ev.n5 = 1 if request.percentile >= 0.0 else 0
        ex.run(SP_EVAL, entries, ev)
        if request.percentile >= 0.0:
            # numpy's percentile ('linear') over Squidpy's Dst.data: the entries' percentile keys and, without
            # the diagonal entries, n zeros (its explicit diagonal); the virtual index and the interpolation
            # are numpy's float64 arithmetic on the two float32 order statistics, on the host
            var m = entries + (0 if request.set_diag else n)
            var pk = gp_sort(ex, g, S_PKEY, S_PKEY2, entries) if entries > 0 else S_PKEY
            var vi = request.percentile / 100.0 * Float64(m - 1)
            var prev = Int(vi)
            if Float64(prev) > vi:
                prev -= 1
            var gamma = vi - Float64(prev)
            var pick = q
            pick.n4 = pk
            pick.n6 = prev
            ex.run(SP_PICK, 2 if prev + 1 < m else 1, pick)
            var picked = ex.get_fs(S_FPAR, Q_WORDS)
            var a = Float64(picked[Q_PICK])
            var b = Float64(picked[Q_PICK + 1]) if prev + 1 < m else a
            var diff = b - a
            var thr = a + diff * gamma
            if gamma >= 0.5:
                thr = b - diff * (1.0 - gamma)
            fpar[Q_THR] = sp_float_below(thr)
            ex.up_f(S_FPAR, Int(fpar.unsafe_ptr()), Q_WORDS)
            ex.run(SP_PRUNE, entries, q)
        ex.run(SP_FLAGS, entries, q)
        gp_scan(ex, g, S_FC, S_FCP, entries)
        gp_scan(ex, g, S_FD, S_FDP, entries)
        var rs = q
        rs.n4 = ek
        ex.run(SP_ROW_START, n + 1, rs)
        if request.transform == SP_TRANSFORM_SPECTRAL:
            var zc = g
            zc.n4 = S_COL
            zc.n5 = 0
            ex.run(SP_ZERO_I, n, zc)
            ex.run(SP_COL_COUNT, entries, rs)
            ex.run(SP_SPEC_D, n, q)
        ex.run(SP_OUT, entries, rs)
        ex.run(SP_INDPTR, n + 1, q)
        var nc = ex.get_i(S_FC, entries)
        var nd = ex.get_i(S_FD, entries)
        ex.down_i(S_CIP, request.conn_indptr, n + 1)
        ex.down_i(S_DIP, request.dist_indptr, n + 1)
        ex.down_i(S_CIX, request.conn_indices, nc)
        ex.down_f(S_CDA, request.conn_data, nc)
        ex.down_i(S_DIX, request.dist_indices, nd)
        ex.down_f(S_DDA, request.dist_data, nd)
        _sp_info(request, 0, nc)
        _sp_info(request, 1, nd)
        return
    raise Error("RuntimeError: spatial_neighbors: the Delaunay degree count did not settle")


def sp_float_above(v: Float64) -> Float32:
    """The smallest float32 at least v (v >= 0 and finite): `d < v` for a float32 d is `d < sp_float_above(v)`."""
    var f = Float32(v)
    if Float64(f) < v:
        f = bitcast[DType.float32](bitcast[DType.uint32](f) + UInt32(1))
    return f


def sp_request_of(a: List[Int], p: List[Int], f: List[Float64]) raises -> SpatialRequest:
    """The descriptor operation `spatial_graph`'s words (x_neighbors/native_descriptor_aux_*.mojo, aux 24):
    addresses (coords n x 2 float32, conn indptr n + 1, conn indices room, conn data room, dist indptr n + 1,
    dist indices room, dist data room, info SP_INFO_WORDS int32), ints (n, source, k, interval, set_diag,
    transform, room), floats (radius32, lo32, hi32, percentile; the first three are float32 values)."""
    for w in range(8):  # driver-loop: over the operation's fixed address words
        if a[w] == 0:
            raise Error("x_neighbors: null buffer address")
    for w in range(7):  # driver-loop: over the operation's fixed dimension words
        if p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[0] < 1 or p[1] > SP_SOURCE_RADIUS or p[5] > SP_TRANSFORM_SPECTRAL:
        raise Error("x_neighbors: spatial_graph: an invalid word was passed")
    return SpatialRequest(a[0], p[0], p[1], p[2], Float32(f[0]), p[3] != 0, Float32(f[1]), Float32(f[2]), f[3],
                          p[4] != 0, p[5], p[6], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
