# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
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
through the points.

REPEATED POINTS (2-D and 3-D). Of points with the same coordinates the lowest is in the graph and the others have no edge, as
scipy.spatial.Delaunay leaves all but one of them out of its simplices. A search that meets one says so; only then are the
others' cell keys put past the last cell (SD_TWINS2, SD_TWINS3), where no search looks, and the searches run once more. A call
of distinct points runs nothing for it. The `lent` form, whose caller gives distinct places, refuses them.

kNN: the k nearest other points by squared distance ascending, ties to the lower index, the point itself
excluded: the answer of `x_neighbors/items.mojo knn_sq_item` (the image's exact k-NN body, the same
`sqeuclidean_rows` statements), found from the grid's rings (lane spatial-3: a point visits rings until the
k-th distance so far is inside the visited rings, so its candidates are bounded by its neighbourhood, not n;
the insertion orders candidates by (value, index), so the visiting order cannot change the answer). RADIUS:
every other point whose distance is at most the radius (the boundary inclusive, as `radius_neighbors`), from
the grid's rings. Every distance of every source is `neighbors/impl/distance/detail/distance_cells.mojo sqeuclidean_rows` (the one
by-difference body) and `identical_sqrt`.

THREE DIMENSIONS (lane spatial-3, 2026-11-29). n x 3 coordinates take the same kNN and radius searches over a
3-D grid of cubes (about two points per cube; a ring k is the shell of cubes at Chebyshev distance k, its
lowest z face first, then the 2-D rings of the slices between, then the top face) and every distance over the
three coordinates. The 2-D stages keep their own 2-D bodies (comptime per dimension, separate stages), so a
2-D call executes no dimension test. The 3-D Delaunay graph is the next section's.

3-D DELAUNAY (lane spatial-4, 2026-11-29; exact, x_neighbors/spatial_exact.mojo "THE 3-D PREDICATES").
Point q is a Delaunay neighbour of p exactly when some sphere through p and q has every other point strictly
outside (the edge set of the DELAUNAY SUBDIVISION, as the planar graph's): equivalently, when q's Voronoi
facet with p has a positive area, and, inverting every other point j about p (d_j / |d_j|^2, the origin
standing for p), exactly when q's inverted point is a VERTEX of the convex hull of the inverted points and the
origin (polarity of p's Voronoi cell). A plane of inverted points not through the origin is a sphere through p,
the side away from the origin its inside. Each point is an independent item that wraps that hull (the gift
wrap, the 3-D form of the planar wrap): its nearest point q0 (exact, ties to the lower index) is a vertex; the
plane tangent at q0 to the sphere |a| = |a_q0| touches the hull at q0 only, and rotating it about a line in it
(through q0 and the auxiliary point Z = a_q0 + t / |d_q0|^2, t = d_q0 x the axis of d_q0's smallest
component, an exact integer direction in that plane) gives the first supporting plane, then the first face.
From a face, each edge's other face is the pivot about it: the candidate strictly outside the plane through
the edge and the current best replaces it (the angle about the edge only grows, so the origin, offered first,
stays inside every later plane), the shells stop once the current plane's sphere (diameter
|cofactors_xyz| / |cofactor_w|, widened as every stop bound) lies inside the visited ones, and a plane through
the origin (a sphere degenerated to a plane through p: p on the points' hull) scans every point. Every face is
recorded once (an open edge closes against its mate), until none is open. COSPHERICAL POINTS, THE FIXED RULE:
points on one sphere through p are coplanar after the inversion, so a face may hold more than three of them;
the face is then walked as a polygon in its plane (the next vertex is the face point with every other on its
left, and of collinear ones the farthest), so only its corners are neighbours: on a cube grid the 8 corners of
every cube are cospherical and the graph is the cube edges, with no face or body diagonal (Qhull keeps an
arbitrary triangulation of each cube), a unique and deterministic edge set. DEGENERATE INPUT: of
repeated points the lowest is in the graph (as in 2-D); points that all lie on one plane (a line, fewer than four points
included) leave the hull flat, which the first supporting plane or a pivot finds (no candidate strictly
inside), and are refused by name (SP_REFUSE_COPLANAR; scipy's Qhull refuses them too): pass them as two
columns in their plane. PARALLEL: every point's star is its own item (the launch covers a chunk of points for
the open-edge scratch, a memory bound); the wrap within one star is serial by nature, each face found from an
edge of a face already found. A star that outgrows its room (more than cap neighbours or open edges) makes the
driver rerun with twice the room. The neighbours then take the planar graph's stages (keys, sort, the 3-D
distances, the interval, the percentile, the transforms, the grid's rings).

ANY OTHER NUMBER OF COLUMNS (kNN and radius graphs, as Squidpy's NearestNeighbors takes them). One column, or four and more,
takes the 3-D grid over the first three of them (a column that is not there is 0) and every distance over all of them: the
first three alone never put two points farther apart than they are, so a ring whose reach passes the bound still holds no
answer outside it. The width is a word of the call here (D = 0 below) and a constant of the 2-D and 3-D stages. The Delaunay
graph of four columns and more is x_neighbors/hull.mojo's exact triangulation (scipy.spatial.Delaunay's, points on one empty
sphere triangulated in one fixed way), whose edges come here as the source SP_SOURCE_GIVEN.

GRID COORDINATES (lane spatial-3; Squidpy `_build_grid`). The base graph is the kNN graph pruned by Squidpy's
`neigh_correct` (an edge is kept when its distance is below 1.3 times the median of all n k kNN distances,
the median and the cutoff in float32: numpy's float32 median and NEP 50's float32 product), or the Delaunay
graph with `delaunay=True` (not pruned, as Squidpy). Rings: point t's neighbours are the points within
n_rings directed hops of t over the base graph (Squidpy's `Walk @ Adj` with the diagonal set), every one
weighted 1 in the connectivities and by its hop count in the distances (Squidpy's ring-distance weights; one
ring: every distance is 1). Each point walks its own rings in its own scratch (a sorted reached list and
the current ring, a membership test by binary search), so the items are independent; a point whose rings
outgrow the scratch makes the driver rerun with twice the room (the Delaunay degree's pattern).

COSINE (lane spatial-3; Squidpy `_transform_a_cosine`, scikit-learn's `cosine_similarity(a,
dense_output=False)`): the connectivities A (every weight 1, the diagonal as set) become A A^T over the
row norms: entry (i, j) for every pair of rows sharing a column, c_ij / sqrt(d_i d_j) with c_ij the shared
columns and d the row sizes (float32; scikit-learn's float64 sum of the same terms). It is the
shared-neighbour merge that already exists, x_neighbors/graph_par.mojo `sn_drive` / `sn_row_item` (the
transpose by one unique-key sort, a k-way merge per row giving each j ascending with its shared count),
with its cosine weight (SN_W_COSINE), run on the connectivities this driver wrote (`sp_cosine`). The
distances are not transformed.
"""
from std.atomic import Atomic
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.d64_math import lerp64
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # lane w530-t3: the one distance body
from x_neighbors.items import FP, IP
from x_neighbors.graph_par import (
    GA, GExec, Lay, LP, FPU, IPU, LPU, GP_SCAN_PART, GP_SCAN_MID, GP_SCAN_FIN, GP_SORT_RUN_ST, GP_SORT_MERGE,
    gp_item, gp_scan, gp_sort, gp_scan_blocks,
)
from x_neighbors.graph_par import SN_W_COSINE, sn_drive
from x_neighbors.spatial_exact import (
    W8, SP_EXACT_BITS, w_sign, w_sub, w_add, w_is_neg, w_mul_i64, w_abs_f32, sp_orient, sp_cross, sp_sq,
    sp_incircle, sp_low_bit, sp_top_bit, sp_exact_int,
)
from x_neighbors.spatial_exact import HRow, HPlane, h_point, h_origin, h_plane, h_side, h_farther, h_diameter
from std.math import sqrt

# ------------------------------------------------------------------ sources, info words, refusal codes
comptime SP_SOURCE_DELAUNAY = 0
comptime SP_SOURCE_KNN = 1
comptime SP_SOURCE_RADIUS = 2
comptime SP_SOURCE_GIVEN = 3  # the edges are the caller's (SpatialRequest.given): Delaunay in four columns and more

comptime SP_TRANSFORM_NONE = 0
comptime SP_TRANSFORM_SPECTRAL = 1
comptime SP_TRANSFORM_COSINE = 2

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
comptime SP_ATTEMPTS = 40
"""Runs the driver may take: the Delaunay degree's second run, or the ring scratch doubled until it holds
every point's rings (it reaches n words, which always holds them, within log2(n) + 1 doublings)."""
comptime SP_NC_FACTOR = Float32(1.3)
"""Squidpy's `neigh_correct` cutoff: 1.3 times the median kNN distance."""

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
# lane spatial-3 (2026-11-29): grid rings
comptime S_HOP = 35        # f: each ring entry's hop count (room, grid only)
comptime S_RB = 36         # i: per point 3 rcap ring scratch: reached (sorted), their hops, the new ring
# lane spatial-4 (2026-11-29): the 3-D Delaunay star's open edges, per point of a chunk (3 words an edge)
comptime S_DSCR = 37
comptime S_NSLOT = 38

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
comptime P_GZ = 12         # lane spatial-3: the z cells (1 in 2-D)
comptime P_DIM = 13        # the coordinates' dimension (2, 3)
comptime P_RINGS = 14      # grid: n_rings
comptime P_RCAP = 15       # grid: the ring scratch words per region
comptime P_WORDS = 16

# F_PAR words
comptime Q_H = 0
comptime Q_XMIN = 1
comptime Q_YMIN = 2
comptime Q_RADIUS = 3
comptime Q_LO = 4
comptime Q_HI = 5
comptime Q_THR = 6
comptime Q_PICK = 7
comptime Q_ZMIN = 10       # lane spatial-3: the extent's lowest z (3-D)
comptime Q_NC = 11         # grid: Squidpy's neigh_correct cutoff (float32)
comptime Q_WORDS = 12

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
# lane w834: the cell keys and the Delaunay wrap of lent integer places of two words (`SpatialRequest.lent`)
comptime SP_PLACE_KEYS = 25
comptime SP_PLACE_WRAP = 26
comptime SP_NST = 27
#: a lent place is hi 2^SP_PLACE_BITS + lo, hi and lo whole numbers that a float32 holds exactly
comptime SP_PLACE_BITS = 24
comptime SP_PLACE_UNIT = Float32(5.9604644775390625e-08)  # 2^-24

# lane spatial-3 (2026-11-29): the 3-D and grid-coordinate stages, a range of their own AFTER the
# spatial statistics' range (x_neighbors/spatial_stats.mojo SS_END = 95, asserted there), so the executors
# test them in a third chain and no older stage pays their compares
comptime SG_BASE = 96
comptime SG_BOX3_PART = SG_BASE + 0
comptime SG_BOX3_FIN = SG_BASE + 1
comptime SG_CELL_KEYS3 = SG_BASE + 2
comptime SG_KNN3 = SG_BASE + 3
comptime SG_RADIUS3 = SG_BASE + 4
comptime SG_EVAL3 = SG_BASE + 5
comptime SG_NC_KEYS = SG_BASE + 6
comptime SG_NC_PRUNE = SG_BASE + 7
comptime SG_RING = SG_BASE + 8
comptime SG_EVAL_GRID = SG_BASE + 9
comptime SG_END = SG_BASE + 10

# lane spatial-4 (2026-11-29): the 3-D Delaunay stages, a range of their own after every older range (the
# statistics' grid stages end at x_neighbors/spatial_nhood.mojo CG_END = 122, asserted in spatial_stats.mojo),
# so the executors test them in a fifth chain and no older stage pays their compares
comptime SD_BASE = 128
comptime SD_BOX3_PART = SD_BASE + 0
comptime SD_BOX3_FIN = SD_BASE + 1
comptime SD_CELL_KEYS3 = SD_BASE + 2
comptime SD_STAR = SD_BASE + 3
# points of one column, or of four and more (the module note's ANY OTHER NUMBER OF COLUMNS)
comptime SD_BOXW_PART = SD_BASE + 4
comptime SD_CELL_KEYSW = SD_BASE + 5
comptime SD_KNNW = SD_BASE + 6
comptime SD_RADIUSW = SD_BASE + 7
comptime SD_EVALW = SD_BASE + 8
comptime SD_GIVEN_KEYS = SD_BASE + 9
# the cell keys again once a point is found to repeat another (the module note's REPEATED POINTS): of the plane, of space
comptime SD_TWINS2 = SD_BASE + 10
comptime SD_TWINS3 = SD_BASE + 11
comptime SD_END = SD_BASE + 12

#: The products one launch of SD_KNNW or SD_RADIUSW may take when every point is a candidate of every other (points x
#: points x columns): a bound on a launch's time, never on the answer.
comptime SD_WIDE_TERMS = 1 << 33

comptime SP_REFUSE_COPLANAR = 3
"""The 3-D Delaunay refusal of coordinates that lie on one plane (or one line); its point is the lowest one
whose star found it."""
comptime SD_CAP0 = 64
"""3-D Delaunay neighbours a point holds before the driver reruns with twice the room (the mean degree of a
3-D Delaunay graph of points in general position is about 15.5; a point ringed by more than 64 neighbours,
which takes cospherical shells or a point inside a sphere of others, is handled exactly by the rerun)."""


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
def _dist[PLACES: Bool = False](g: GA, a: Int, b: Int) -> Float32:
    """The euclidean distance of points a and b: the one by-difference body, then the square root. PLACES (lane w834): from the
    exact integer places, in units of their high words, so that two points of one high word are not at 0 (a bound of the
    search, never an answer)."""
    comptime if PLACES:
        var dx = identical_mul(Float32(_xi(g, a) - _xi(g, b)), SP_PLACE_UNIT)
        var dy = identical_mul(Float32(_yi(g, a) - _yi(g, b)), SP_PLACE_UNIT)
        return identical_sqrt(identical_mul(dx, dx) + identical_mul(dy, dy))
    else:
        var xy = _f(g, S_XY)
        return identical_sqrt(sqeuclidean_rows(xy, a * 2, xy, b * 2, 2))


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
    """Cell idx of the ring at Chebyshev distance k around (cx, cy), or -1 outside the grid (`_ring_cell_of`
    over this grid's columns and rows)."""
    return _ring_cell_of(cx, cy, k, idx, _ip(g, P_GX), _ip(g, P_GY))


@always_inline
def _ring_cell_of(cx: Int, cy: Int, k: Int, idx: Int, gx: Int, gy: Int) -> Int:
    """Cell idx of the ring at Chebyshev distance k around (cx, cy) of a gx x gy grid, or -1 outside it. Ring
    k > 0 holds 8 k cells, its four sides of 2 k cells each in turn; ring 0 is the cell itself. The one ring
    order of every grid search of the spatial family (lane spatial-3: the statistics' grids call it too)."""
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
    if x < 0 or y < 0 or x >= gx or y >= gy:
        return -1
    return y * gx + x


@always_inline
def _ring_cells(k: Int) -> Int:
    return 8 * k if k > 0 else 1


@always_inline
def first_radius_within[SQUARED: Bool = True](radii: FP, first: Int, count: Int, d: Float32) -> Int:
    """The first k with a pair at distance `d` within the ascending radius r_k = radii[first + k], `count` when none.
    SQUARED (a euclidean pair): `d` is the squared distance and the test is `d <= r_k^2`, the bound of every radius
    search (`rbc_cmp_bound`; lane w1032: Ripley's pairs and the co-occurrence thresholds compared the rounded root).
    The square keeps its radius's sign: a negative radius holds nothing, and the squares stay in order. Not SQUARED (a
    metric whose distance has no root to round): `d <= r_k`."""
    var a = 0
    var b = count
    while a < b:
        var mid = (a + b) // 2
        var r = radii.unsafe_load(first + mid)
        comptime if SQUARED:
            r = ftz(identical_mul(r, abs(r)))
        if r < d:
            a = mid + 1
        else:
            b = mid
    return a


@always_inline
def _ring_last(g: GA, cx: Int, cy: Int) -> Int:
    """The ring that reaches the farthest cell of the grid."""
    return _ring_last_of(cx, cy, _ip(g, P_GX), _ip(g, P_GY))


@always_inline
def _ring_last_of(cx: Int, cy: Int, gx: Int, gy: Int) -> Int:
    return max(max(cx, gx - 1 - cx), max(cy, gy - 1 - cy))


@always_inline
def _stop(g: GA, k: Int, bound: Float32) -> Bool:
    """No point outside rings 0 .. k - 1 can lie within `bound` of the centre (module note: the bound and the
    rings are widened). A NaN or infinite bound never stops."""
    return _stop_of(k, bound, _fp(g, Q_H))


@always_inline
def _stop_of(k: Int, bound: Float32, h: Float32) -> Bool:
    """`_stop` for a grid of cell side h. It holds for any point whose cell is that of its position clamped
    into the grid's extent: clamping into a box never lengthens a distance, so a clamped point is still at
    least the rings' reach away."""
    var reach = Float32(k - SP_RING_MARGIN) * h
    return reach > bound * SP_REL_MARGIN


# ------------------------------------------------------------------ the grid per dimension (lane spatial-3)
# D = 2 calls the 2-D helpers above as they are (the same statements as before); D = 3 the shells below. The
# stop rule `_stop` holds for both: a point outside the Chebyshev rings 0 .. k - 1 lies at least (k - 1) h away.
@always_inline
def _ring_xy(cx: Int, cy: Int, k: Int, idx: Int) -> Tuple[Int, Int]:
    """Cell idx of the 2-D ring at Chebyshev distance k > 0 around (cx, cy), unclipped (`_ring_cell`'s order)."""
    var side = 2 * k
    var edge = idx // side
    var o = idx - edge * side
    if edge == 0:
        return (cx - k + o, cy - k)
    if edge == 1:
        return (cx + k, cy - k + o)
    if edge == 2:
        return (cx + k - o, cy + k)
    return (cx - k, cy + k - o)


@always_inline
def _shell_z(g: GA, cz: Int, k: Int) -> Tuple[Int, Int, Int, Int]:
    """Shell k > 0 around slice cz: (its bottom face is in the grid, its top face is, the first slice between,
    the slices between in the grid)."""
    return _shell_z_of(cz, k, _ip(g, P_GZ))


@always_inline
def _shell_z_of(cz: Int, k: Int, gz: Int) -> Tuple[Int, Int, Int, Int]:
    """`_shell_z` for a grid of gz slices (lane spatial-4: the slot-free form `grid_knn_of` calls)."""
    var bot = 1 if cz - k >= 0 else 0
    var top = 1 if cz + k <= gz - 1 else 0
    var lo = max(cz - k + 1, 0)
    var hi = min(cz + k - 1, gz - 1)
    return (bot, top, lo, max(hi - lo + 1, 0))


@always_inline
def _shell_cells3(g: GA, cz: Int, k: Int) -> Int:
    """The cells shell k visits: its faces of (2 k + 1)^2 cells inside the grid's slices, and a 2-D ring of
    8 k cells on every slice between; 1 for k = 0."""
    return _shell_cells3_of(cz, k, _ip(g, P_GZ))


@always_inline
def _shell_cells3_of(cz: Int, k: Int, gz: Int) -> Int:
    """`_shell_cells3` for a grid of gz slices."""
    if k == 0:
        return 1
    var s = _shell_z_of(cz, k, gz)
    var side = 2 * k + 1
    return (s[0] + s[1]) * side * side + s[3] * 8 * k


@always_inline
def _shell_cell3(g: GA, cx: Int, cy: Int, cz: Int, k: Int, idx: Int) -> Int:
    """Cell idx of shell k around (cx, cy, cz) (its bottom face row by row, the rings of the slices between
    bottom up, its top face), or -1 outside the grid."""
    return _shell_cell3_of(cx, cy, cz, k, idx, _ip(g, P_GX), _ip(g, P_GY), _ip(g, P_GZ))


@always_inline
def _shell_cell3_of(cx: Int, cy: Int, cz: Int, k: Int, idx: Int, gx: Int, gy: Int, gz: Int) -> Int:
    """`_shell_cell3` for a gx x gy x gz grid."""
    var x = cx
    var y = cy
    var z = cz
    if k > 0:
        var s = _shell_z_of(cz, k, gz)
        var side = 2 * k + 1
        var face = side * side
        var i = idx
        var on_face = False
        if s[0] == 1 and i < face:
            z = cz - k
            on_face = True
        else:
            if s[0] == 1:
                i -= face
            var mid = s[3] * 8 * k
            if i < mid:
                var sl = i // (8 * k)
                z = s[2] + sl
                var xy = _ring_xy(cx, cy, k, i - sl * 8 * k)
                x = xy[0]
                y = xy[1]
            else:
                i -= mid
                z = cz + k
                on_face = True
        if on_face:
            var row = i // side
            x = cx - k + (i - row * side)
            y = cy - k + row
    if x < 0 or y < 0 or x >= gx or y >= gy:
        return -1
    return (z * gy + y) * gx + x


@always_inline
def _width[D: Int](g: GA) -> Int:
    """The points' columns: D, or for D = 0 the call's."""
    comptime if D == 0:
        return _ip(g, P_DIM)
    else:
        return D


@always_inline
def _cell_d[D: Int](g: GA, t: Int) -> Tuple[Int, Int, Int]:
    """Point t's cell (cz = 0 in 2-D)."""
    comptime if D == 2:
        var c = _cell_xy(g, t)
        return (c[0], c[1], 0)
    else:
        var xy = _f(g, S_XY)
        var h = _fp(g, Q_H)
        var w = _width[D](g)
        var x = _cell_axis(xy.unsafe_load(w * t), _fp(g, Q_XMIN), h, _ip(g, P_GX))
        comptime if D == 0:
            if w == 1:
                return (x, 0, 0)
        return (x, _cell_axis(xy.unsafe_load(w * t + 1), _fp(g, Q_YMIN), h, _ip(g, P_GY)),
                _cell_axis(xy.unsafe_load(w * t + 2), _fp(g, Q_ZMIN), h, _ip(g, P_GZ)))


@always_inline
def _last_d[D: Int](g: GA, cx: Int, cy: Int, cz: Int) -> Int:
    comptime if D == 2:
        return _ring_last(g, cx, cy)
    else:
        return max(_ring_last(g, cx, cy), max(cz, _ip(g, P_GZ) - 1 - cz))


@always_inline
def _dist2_d[D: Int](g: GA, a: Int, b: Int) -> Float32:
    var xy = _f(g, S_XY)
    var w = _width[D](g)
    return sqeuclidean_rows(xy, a * w, xy, b * w, w)


@always_inline
def _dist_d[D: Int](g: GA, a: Int, b: Int) -> Float32:
    return identical_sqrt(_dist2_d[D](g, a, b))


@always_inline
def _grid_knn[D: Int](t: Int, g: GA):
    """Point t's k nearest other points into S_KD (squared distances) and S_KI, ascending by (value, index):
    `knn_sq_item`'s answer (its `sqeuclidean_rows` values; its strict insertion over ascending indices keeps
    the k smallest (value, index) pairs in that order), found from the grid's rings: once k are held, a ring
    whose reach passes the k-th distance ends the search (`_stop`), so the candidates are the points of the
    rings around t, not every point. Lane spatial-4: the search itself is `grid_knn_of` (slot-free, the same
    statements in the same order; the grid's sizes are read once here instead of once per cell)."""
    var c = _cell_d[D](g, t)
    var xy = _f(g, S_XY)
    grid_knn_of[D](xy, t, xy, t, _ip(g, P_K), _f(g, S_KD), _i(g, S_KI), t, _i(g, S_CSTART), 0, _i(g, S_PERM),
                   c[0], c[1], c[2], _ip(g, P_GX), _ip(g, P_GY), _ip(g, P_GZ), _fp(g, Q_H),
                   bitcast[DType.float32](UInt32(0x7F800000)), _width[D](g))


@always_inline
def grid_knn_of[D: Int, CAPPED: Bool = False](
    xq: FP, row: Int, xr: FP, skip: Int, k: Int, kd: FP, ki: IP, at: Int, cs: IP, cb: Int, perm: IP, cx: Int,
    cy: Int, cz: Int, gx: Int, gy: Int, gz: Int, h: Float32, cap: Float32, columns: Int = 0,
):
    """The grid k-NN (lane spatial-4: `_grid_knn`'s search without the graph's slots, so the spatial statistics
    share it): query `row` of `xq` (its cell (cx, cy, cz) of a gx x gy x gz grid of side h; cz = 0, gz = 1 in
    2-D) against the points of `xr` listed by cell in perm (cell starts cs[cb ..]), `skip` excluded (-1: none):
    the k smallest (`sqeuclidean_rows(xq, row * D, xr, j * D, D)`, j) pairs ascending into kd / ki[at k ..]. CAPPED: a
    ring whose reach passes `cap` also ends the search (the caller needs only distances up to cap: every point
    within cap is visited, so the k nearest among them are the first of the slots, the rest +inf or farther). D = 0: rows of
    `columns` words over a 3-D grid of the first three."""
    var w = D
    comptime if D == 0:
        w = columns
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    for s in range(k):
        kd.unsafe_store(at * k + s, inf)
        ki.unsafe_store(at * k + s, Int32(-1))
    var worst = inf
    var wj = -1  # the last slot's index: -1 until k are held
    var last = _ring_last_of(cx, cy, gx, gy)
    comptime if D != 2:
        last = max(last, max(cz, gz - 1 - cz))
    for r in range(last + 1):
        if wj >= 0 and _stop_of(r, identical_sqrt(worst), h):
            break
        comptime if CAPPED:
            if _stop_of(r, cap, h):
                break
        var cells = 0
        comptime if D == 2:
            cells = _ring_cells(r)
        else:
            cells = _shell_cells3_of(cz, r, gz)
        for idx in range(cells):
            var cell = -1
            comptime if D == 2:
                cell = _ring_cell_of(cx, cy, r, idx, gx, gy)
            else:
                cell = _shell_cell3_of(cx, cy, cz, r, idx, gx, gy, gz)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cb + cell)), Int(cs.unsafe_load(cb + cell + 1))):
                var j = Int(perm.unsafe_load(pos))
                if j == skip:
                    continue
                var v = sqeuclidean_rows(xq, row * w, xr, j * w, w)
                if not (v < worst or (v == worst and j < wj)):
                    continue
                var s = k - 1
                while s > 0:
                    var pv = kd.unsafe_load(at * k + s - 1)
                    if not (v < pv or (v == pv and j < Int(ki.unsafe_load(at * k + s - 1)))):
                        break
                    kd.unsafe_store(at * k + s, pv)
                    ki.unsafe_store(at * k + s, ki.unsafe_load(at * k + s - 1))
                    s -= 1
                kd.unsafe_store(at * k + s, v)
                ki.unsafe_store(at * k + s, Int32(j))
                worst = kd.unsafe_load(at * k + k - 1)
                wj = Int(ki.unsafe_load(at * k + k - 1))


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
def _sp_place_keys(t: Int, g: GA):
    """`_sp_cell_keys` of a lent place (lane w834): its integer coordinates from the two float32 words of each, the high ones first
    in S_XY (the cells are theirs: less than a unit from the place, inside the search's margin), then the low ones."""
    var n = _ip(g, P_N)
    var xy = _f(g, S_XY)
    var places = _l(g, S_IXY)
    for e in range(2):  # small-loop(the two axes)
        var high = Int64(Int(xy[unsafe_offset=2 * t + e]))
        var low = Int64(Int(xy[unsafe_offset=2 * n + 2 * t + e]))
        places[unsafe_offset=2 * t + e] = (high << Int64(SP_PLACE_BITS)) + low
    var c = _cell_xy(g, t)
    var keys = _l(g, S_CKEY)
    keys[unsafe_offset=t] = Int64(c[1] * _ip(g, P_GX) + c[0]) * Int64(n) + Int64(t)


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
def _sp_nearest[PLACES: Bool = False](g: GA, p: Int) -> Int:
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
                    bound = _dist[PLACES](g, p, s)
    return best


@always_inline
def _sp_step[PLACES: Bool = False](g: GA, p: Int, q: Int, ccw: Bool) -> Int:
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
    var dq = _dist[PLACES](g, p, q)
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
                        var num = identical_mul(identical_mul(dq, _dist[PLACES](g, p, s)), _dist[PLACES](g, q, s))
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
def _sp_wrap[PLACES: Bool = False](t: Int, g: GA):
    """Point t's Delaunay neighbours (module note) into its cap slots, their count into S_DEG[t] (the true
    count even past cap, the maximum into S_INFO[0]); a repeated coordinate pair lowers S_INFO[1] to t."""
    var n = _ip(g, P_N)
    var cap = _ip(g, P_CAP)
    var deg = 0
    var q0 = _sp_nearest[PLACES](g, t)
    if q0 == -2:
        _ = Atomic[Int32].min(_i(g, S_INFO).unsafe_offset(1), Int32(t))
        _i(g, S_DEG).unsafe_store(t, Int32(0))
        return
    if q0 >= 0:
        _sp_emit(g, t, cap, deg, q0)
        var cur = q0
        var closed = False
        for _ in range(n):  # at most n - 1 neighbours
            var nxt = _sp_step[PLACES](g, t, cur, True)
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
                var nxt = _sp_step[PLACES](g, t, cur, False)
                if nxt < 0 or nxt == q0:
                    break
                _sp_emit(g, t, cap, deg, nxt)
                cur = nxt
    _i(g, S_DEG).unsafe_store(t, Int32(deg))
    _ = Atomic[Int32].max(_i(g, S_INFO), Int32(deg))


@always_inline
def _sp_dt_keys[GIVEN: Bool = False](t: Int, g: GA):
    """Point t's Delaunay neighbours as entry keys at its scanned offset. GIVEN: the caller's neighbours, which stand one
    row after another."""
    var n = Int64(_ip(g, P_N))
    var cap = _ip(g, P_CAP)
    var deg = _i(g, S_DEG)
    var off = Int(deg.unsafe_load(t))
    var cnt = Int(deg.unsafe_load(t + 1)) - off
    var keys = _l(g, S_EKEY)
    var row = t * cap
    comptime if GIVEN:
        row = off
    for j in range(cnt):
        keys.unsafe_store(off + j, Int64(t) * n + Int64(Int(_i(g, S_NBR).unsafe_load(row + j))))


@always_inline
def _sp_knn_keys[D: Int](t: Int, g: GA):
    """Point t's k nearest other points (`_grid_knn`: the k-NN body's answer from the grid's rings) as entry
    keys. Lane spatial-3 (2026-11-29): this was `knn_sq_item` over all n points; the answer is the same. D = 0: point
    n7 + t of a slice (SD_WIDE_TERMS)."""
    var n = _ip(g, P_N)
    var k = _ip(g, P_K)
    var p = t
    comptime if D == 0:
        p = g.n7 + t
    _grid_knn[D](p, g)
    var keys = _l(g, S_EKEY)
    for j in range(k):
        keys.unsafe_store(p * k + j, Int64(p) * Int64(n) + Int64(Int(_i(g, S_KI).unsafe_load(p * k + j))))


@always_inline
def _sp_radius(t: Int, g: GA):
    """Point t's other points within the radius (squared distance <= squared radius, inclusive). n4 = 0: their count into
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
    # a point is within the radius by its SQUARED distance (audit w1011a: the rounded root was compared; every radius
    # search of the library decides so: neighbors/impl/ball_cover/common.mojo `rbc_cmp_bound`)
    var bound = identical_mul(radius, radius)
    var xy = _f(g, S_XY)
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
                if sqeuclidean_rows(xy, t * 2, xy, s * 2, 2) <= bound:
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
def _sp_eval[D: Int](t: Int, g: GA):
    """Sorted entry t (n4 the sorted entry keys): its distance (D coordinates) and its state after the radius interval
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
        var d2 = _dist2_d[D](g, r, col)
        d = identical_sqrt(d2)
        alive = 1
        if _ip(g, P_INTERVAL) != 0:  # both ends by the squares, as the radius is (lane w1032)
            var lo = _fp(g, Q_LO)
            var hi = _fp(g, Q_HI)
            if d2 < ftz(identical_mul(lo, lo)) or d2 > ftz(identical_mul(hi, hi)):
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
        _ = Atomic[Int32].fetch_add(_i(g, S_COL).unsafe_offset(col), Int32(1))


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


# ------------------------------------------------------------------ 3-D items (lane spatial-3)
@always_inline
def _sg_box3_part[X: Bool = False, D: Int = 3](t: Int, g: GA):
    """Extent block t (SP_BOX_BLOCK points of n x 3): min / max of x, y and z (comparisons only; D = 0: of the first three of
    the call's columns, 0 for one that is not there). X (lane
    spatial-4, the 3-D Delaunay graph's own stage SD_BOX3_PART): also the lowest-bit and top-bit exponents of
    the block's nonzero coordinates into S_EXPP, as `_sp_box_part`; the kNN and radius stages (X = False) run
    the statements they ran before."""
    var n = _ip(g, P_N)
    var xy = _f(g, S_XY)
    var lo = t * SP_BOX_BLOCK
    var hi = min(lo + SP_BOX_BLOCK, n)
    var bp = _f(g, S_BOXP)
    var w = _width[D](g)
    for a in range(3):
        comptime if D == 0:
            if a >= w:
                bp.unsafe_store(6 * t + 2 * a, Float32(0))
                bp.unsafe_store(6 * t + 2 * a + 1, Float32(0))
                continue
        var v0 = xy.unsafe_load(w * lo + a)
        var v1 = v0
        for p in range(lo, hi):
            var v = xy.unsafe_load(w * p + a)
            if v < v0:
                v0 = v
            if v > v1:
                v1 = v
        bp.unsafe_store(6 * t + 2 * a, v0)
        bp.unsafe_store(6 * t + 2 * a + 1, v1)
    comptime if X:
        var low = 100000
        var top = -100000
        for e in range(3 * lo, 3 * hi):
            var v = xy.unsafe_load(e)
            if v != Float32(0):
                low = min(low, sp_low_bit(v))
                top = max(top, sp_top_bit(v))
        _i(g, S_EXPP).unsafe_store(2 * t, Int32(low))
        _i(g, S_EXPP).unsafe_store(2 * t + 1, Int32(top))


@always_inline
def _sg_box3_fin[X: Bool = False](t: Int, g: GA):
    """ONE item: the blocks' 3-D extents folded into block 0's six words (n4 the block count); X (lane
    spatial-4): the exponents too, as `_sp_box_fin`."""
    var bp = _f(g, S_BOXP)
    for b in range(1, g.n4):
        for a in range(3):
            if bp.unsafe_load(6 * b + 2 * a) < bp.unsafe_load(2 * a):
                bp.unsafe_store(2 * a, bp.unsafe_load(6 * b + 2 * a))
            if bp.unsafe_load(6 * b + 2 * a + 1) > bp.unsafe_load(2 * a + 1):
                bp.unsafe_store(2 * a + 1, bp.unsafe_load(6 * b + 2 * a + 1))
    comptime if X:
        var ep = _i(g, S_EXPP)
        for b in range(1, g.n4):
            if ep.unsafe_load(2 * b) < ep.unsafe_load(0):
                ep.unsafe_store(0, ep.unsafe_load(2 * b))
            if ep.unsafe_load(2 * b + 1) > ep.unsafe_load(1):
                ep.unsafe_store(1, ep.unsafe_load(2 * b + 1))


@always_inline
def _sg_cell_keys3[X: Bool = False, D: Int = 3](t: Int, g: GA):
    """Point t's unique (cube, point) key; X (lane spatial-4, SD_CELL_KEYS3): first its three exact integer
    coordinates into S_IXY (`_sp_cell_keys`' rule, three words a point)."""
    var n = _ip(g, P_N)
    comptime if X:
        var e = _ip(g, P_E)
        var xy = _f(g, S_XY)
        for a in range(3):
            _l(g, S_IXY).unsafe_store(3 * t + a, sp_exact_int(xy.unsafe_load(3 * t + a), e))
    var c = _cell_d[D](g, t)
    var cell = (c[2] * _ip(g, P_GY) + c[1]) * _ip(g, P_GX) + c[0]
    _l(g, S_CKEY).unsafe_store(t, Int64(cell) * Int64(n) + Int64(t))


@always_inline
def _sd_twins[D: Int](t: Int, g: GA):
    """Point t's (cell, point) key with every point that repeats a lower one past the last cell, where no search looks. A
    cell lists its points ascending, so the first equal one met is the lowest."""
    var n = _ip(g, P_N)
    var c = _cell_d[D](g, t)
    var cell = (c[2] * _ip(g, P_GY) + c[1]) * _ip(g, P_GX) + c[0]
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var at = _l(g, S_IXY)
    for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
        var s = Int(perm.unsafe_load(pos))
        if s >= t:
            break
        var same = True
        for a in range(D):  # small-loop(the axes)
            if at.unsafe_load(D * s + a) != at.unsafe_load(D * t + a):
                same = False
        if same:
            cell = _ip(g, P_GX) * _ip(g, P_GY) * _ip(g, P_GZ)
            break
    _l(g, S_CKEY).unsafe_store(t, Int64(cell) * Int64(n) + Int64(t))


@always_inline
def _sg_radius3[D: Int = 3](item: Int, g: GA):
    """`_sp_radius` over the 3-D shells: point t's other points within the radius (inclusive); n4 = 0 their
    count into S_DEG[t], n4 = 1 their entry keys at the scanned offset. The same visits in the same order. The item is
    point t, or for D = 0 point n7 + t of a slice (SD_WIDE_TERMS)."""
    var t = item
    comptime if D == 0:
        t = g.n7 + item
    var w = _width[D](g)
    var n = _ip(g, P_N)
    var fill = g.n4 != 0
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var radius = _fp(g, Q_RADIUS)
    var bound = identical_mul(radius, radius)  # (the squared distance decides, as `_sp_radius`)
    var xy = _f(g, S_XY)
    var c = _cell_d[D](g, t)
    var last = _last_d[D](g, c[0], c[1], c[2])
    var off = Int(_i(g, S_DEG).unsafe_load(t)) if fill else 0
    var keys = _l(g, S_EKEY)
    var cnt = 0
    for k in range(last + 1):
        if _stop(g, k, radius):
            break
        for idx in range(_shell_cells3(g, c[2], k)):
            var cell = _shell_cell3(g, c[0], c[1], c[2], k, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == t:
                    continue
                if sqeuclidean_rows(xy, t * w, xy, s * w, w) <= bound:
                    if fill:
                        keys.unsafe_store(off + cnt, Int64(t) * Int64(n) + Int64(s))
                    cnt += 1
    if not fill:
        _i(g, S_DEG).unsafe_store(t, Int32(cnt))


# ------------------------------------------------------------------ grid coordinates (lane spatial-3)
@always_inline
def _sg_nc_keys(t: Int, g: GA):
    """kNN entry t: its distance's percentile-style key (float bits above the entry), for the median."""
    var d = identical_sqrt(_f(g, S_KD).unsafe_load(t))
    var bits = Int64(Int(bitcast[DType.uint32](d)))
    _l(g, S_PKEY).unsafe_store(t, (bits << Int64(32)) | Int64(t))


@always_inline
def _sg_nc_prune(t: Int, g: GA):
    """kNN entry t: kept when its distance is below Squidpy's cutoff Q_NC (strict, counted into S_INFO[0]);
    otherwise its key becomes n n + t, unique and above every edge's, so the sort moves it past the kept ones."""
    var d = identical_sqrt(_f(g, S_KD).unsafe_load(t))
    if d < _fp(g, Q_NC):
        _ = Atomic[Int32].fetch_add(_i(g, S_INFO), Int32(1))
    else:
        var n = Int64(_ip(g, P_N))
        _l(g, S_EKEY).unsafe_store(t, n * n + Int64(t))


@always_inline
def _sg_find(p: IP, count: Int, v: Int) -> Int:
    """The first place of sorted p[0 .. count) holding at least v."""
    var a = 0
    var b = count
    while a < b:
        var mid = (a + b) // 2
        if Int(p.unsafe_load(mid)) < v:
            a = mid + 1
        else:
            b = mid
    return a


@always_inline
def _sg_rings(g: GA, t: Int, ra: IP, rh: IP, rn: IP, rcap: Int) -> Int:
    """Point t's points within P_RINGS directed hops over the base graph (n4 its sorted keys, S_ROWS its row
    starts), t itself excluded: their indices ascending into ra, their hop counts into rh (rn: one ring's new
    points, ascending). Ring h's points are the base neighbours of ring h - 1's (of t for h = 1) not reached
    before: tested by binary search in the reached list and in the ring, inserted in order, then the ring is
    merged into the reached list from the back. Returns the reached count, or -1 when rcap cannot hold them."""
    var n = Int64(_ip(g, P_N))
    var rings = _ip(g, P_RINGS)
    var rows = _i(g, S_ROWS)
    var keys = _l(g, g.n4)
    var na = 0
    for h in range(1, rings + 1):
        var nb = 0
        var fcount = 1 if h == 1 else na
        for f in range(fcount):
            var u = t
            if h > 1:
                if Int(rh.unsafe_load(f)) != h - 1:
                    continue
                u = Int(ra.unsafe_load(f))
            for e in range(Int(rows.unsafe_load(u)), Int(rows.unsafe_load(u + 1))):
                var v = Int(keys.unsafe_load(e) - Int64(u) * n)
                if v == t:
                    continue
                var at = _sg_find(ra, na, v)
                if at < na and Int(ra.unsafe_load(at)) == v:
                    continue
                var bt = _sg_find(rn, nb, v)
                if bt < nb and Int(rn.unsafe_load(bt)) == v:
                    continue
                if na + nb >= rcap:
                    return -1
                var w = nb
                while w > bt:
                    rn.unsafe_store(w, rn.unsafe_load(w - 1))
                    w -= 1
                rn.unsafe_store(bt, Int32(v))
                nb += 1
        if nb == 0:
            break
        var i = na - 1
        var j = nb - 1
        var w = na + nb - 1
        while j >= 0:
            if i >= 0 and Int(ra.unsafe_load(i)) > Int(rn.unsafe_load(j)):
                ra.unsafe_store(w, ra.unsafe_load(i))
                rh.unsafe_store(w, rh.unsafe_load(i))
                i -= 1
            else:
                ra.unsafe_store(w, rn.unsafe_load(j))
                rh.unsafe_store(w, Int32(h))
                j -= 1
            w -= 1
        na += nb
    return na


@always_inline
def _sg_ring(t: Int, g: GA):
    """Point n7 + t of a chunk (its scratch: t's three rcap regions of S_RB): n5 = 0 its ring count (+ 1 for the
    diagonal) into S_DEG, or S_INFO[1] = 1 when the scratch is short; n5 = 1 its entry keys (row-major, so
    already sorted: the reached list is ascending and the diagonal is merged into its place) into slot n6 at the
    scanned offset, their hop counts into S_HOP (0 for the diagonal). The fill recomputes the rings (a pure
    function of the base graph), so a chunk's scratch is reused."""
    var p = g.n7 + t
    var n = Int64(_ip(g, P_N))
    var rcap = _ip(g, P_RCAP)
    var diag = _ip(g, P_DIAG) != 0
    var base = _i(g, S_RB).unsafe_offset(3 * rcap * t).unsafe_origin_cast[MutAnyOrigin]()
    var ra = base
    var rh = base.unsafe_offset(rcap).unsafe_origin_cast[MutAnyOrigin]()
    var rn = base.unsafe_offset(2 * rcap).unsafe_origin_cast[MutAnyOrigin]()
    var na = _sg_rings(g, p, ra, rh, rn, rcap)
    var deg = _i(g, S_DEG)
    if g.n5 == 0:
        if na < 0:
            _ = Atomic[Int32].max(_i(g, S_INFO).unsafe_offset(1), Int32(1))
            deg.unsafe_store(p, Int32(0))
            return
        deg.unsafe_store(p, Int32(na + (1 if diag else 0)))
        return
    var off = Int(deg.unsafe_load(p))
    var keys = _l(g, g.n6)
    var hop = _f(g, S_HOP)
    var w = off
    var placed = not diag
    for a in range(na):
        var v = Int(ra.unsafe_load(a))
        if not placed and p < v:
            keys.unsafe_store(w, Int64(p) * n + Int64(p))
            hop.unsafe_store(w, Float32(0))
            w += 1
            placed = True
        keys.unsafe_store(w, Int64(p) * n + Int64(v))
        hop.unsafe_store(w, Float32(Int(rh.unsafe_load(a))))
        w += 1
    if not placed:
        keys.unsafe_store(w, Int64(p) * n + Int64(p))
        hop.unsafe_store(w, Float32(0))


@always_inline
def _sg_eval_grid(t: Int, g: GA):
    """Ring entry t (n4 the ring keys): its distance is its hop count (Squidpy's grid Dst), the diagonal 0;
    no interval or percentile applies (Squidpy prunes generic coordinates only)."""
    var n = Int64(_ip(g, P_N))
    var key = _l(g, g.n4).unsafe_load(t)
    var r = Int(key // n)
    var col = Int(key - Int64(r) * n)
    var d = Float32(0)
    var alive = 2
    if r != col:
        d = _f(g, S_HOP).unsafe_load(t)
        alive = 1
    _f(g, S_D).unsafe_store(t, d)
    _i(g, S_ALIVE).unsafe_store(t, Int32(alive))


# ------------------------------------------------------------------ 3-D Delaunay (lane spatial-4)
# The module note "3-D DELAUNAY". Index n stands for the centre point itself (the origin of the inverted
# points), n + 1 for the walk's auxiliary tangent point Z; neither is ever a neighbour.
@fieldwise_init
struct SdScan(ImplicitlyCopyable, Movable):
    """One supporting-plane search of the star: the point that ends it, a point strictly inside the plane
    (-1: none, every point lies on it), how many other points lie on it, its cofactors and its sphere bound."""
    var best: Int
    var wit: Int
    var ties: Int
    var plane: HPlane
    var bound: Float32


@always_inline
def _sd_row(g: GA, p: Int, j: Int, z: HRow) -> HRow:
    """The inverted row of point j about point p (n: the origin, n + 1: Z)."""
    var n = _ip(g, P_N)
    if j == n:
        return h_origin()
    if j == n + 1:
        return z
    var ixy = _l(g, S_IXY)
    return h_point(ixy.unsafe_load(3 * j) - ixy.unsafe_load(3 * p),
                   ixy.unsafe_load(3 * j + 1) - ixy.unsafe_load(3 * p + 1),
                   ixy.unsafe_load(3 * j + 2) - ixy.unsafe_load(3 * p + 2))


@always_inline
def _sd_nearest(g: GA, p: Int) -> Int:
    """`_sp_nearest` over the 3-D shells: point p's nearest other point (exact squared distance, ties to the
    lower index); -2 when a point repeats p's coordinates; -1 when p is alone."""
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var c = _cell_d[3](g, p)
    var best = -1
    var bw = W8(0)
    var bound = bitcast[DType.float32](UInt32(0x7F800000))
    var z0 = h_origin()
    var last = _last_d[3](g, c[0], c[1], c[2])
    for k in range(last + 1):
        if best >= 0 and _stop(g, k, bound):
            break
        for idx in range(_shell_cells3(g, c[2], k)):
            var cell = _shell_cell3(g, c[0], c[1], c[2], k, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == p:
                    continue
                var r = _sd_row(g, p, s, z0)
                if r.x == Int64(0) and r.y == Int64(0) and r.z == Int64(0):
                    return -2
                var better = best < 0
                if not better:
                    var cmp = w_sign(w_sub(r.w, bw))
                    better = cmp < 0 or (cmp == 0 and s < best)
                if better:
                    best = s
                    bw = r.w
                    bound = _dist_d[3](g, p, s)
    return best


@always_inline
def _sd_offer(c: Int, rc: HRow, ru: HRow, rv: HRow, e: Int, mut best: Int, mut wit: Int, mut ties: Int,
              mut k: HPlane, mut bound: Float32):
    """One candidate of a pivot (`_sd_pivot`): it ends the search so far when it lies strictly outside the
    current plane (the old end becomes the inside witness), a point strictly inside is a witness, one on the
    plane is a tie of the current end."""
    if best < 0:
        best = c
        k = h_plane(rv, ru, rc)
        bound = h_diameter(k, e)
        ties = 0
        return
    var o = h_side(k, rc)
    if o < 0:
        wit = best
        best = c
        k = h_plane(rv, ru, rc)
        bound = h_diameter(k, e)
        ties = 0
    elif o > 0:
        wit = c
    else:
        ties += 1


@always_inline
def _sd_pivot(g: GA, p: Int, u: Int, v: Int, refp: Int, z: HRow) -> SdScan:
    """The supporting plane through the edge (u, v) of the inverted hull on the far side from `refp` (a point
    of the known plane through the edge, not on its line; refp < 0: the walk's first plane, started by the
    first candidate): the gift wrap over the candidates, the origin first, then point p's shells until the
    sphere of the current plane is inside the visited ones (module note)."""
    var n = _ip(g, P_N)
    var e = _ip(g, P_E)
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var ru = _sd_row(g, p, u, z)
    var rv = _sd_row(g, p, v, z)
    var best = refp
    var wit = -1
    var ties = 0
    var k = HPlane(W8(0), W8(0), W8(0), W8(0))
    if refp >= 0:
        k = h_plane(rv, ru, _sd_row(g, p, refp, z))
    var bound = bitcast[DType.float32](UInt32(0x7F800000))
    if u != n and v != n and refp != n:
        _sd_offer(n, h_origin(), ru, rv, e, best, wit, ties, k, bound)
    var c = _cell_d[3](g, p)
    var last = _last_d[3](g, c[0], c[1], c[2])
    for kr in range(last + 1):
        if best >= 0 and _stop(g, kr, bound):
            break
        for idx in range(_shell_cells3(g, c[2], kr)):
            var cell = _shell_cell3(g, c[0], c[1], c[2], kr, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == p or s == u or s == v or s == refp:
                    continue
                _sd_offer(s, _sd_row(g, p, s, z), ru, rv, e, best, wit, ties, k, bound)
    return SdScan(best, wit, ties, k, bound)


@always_inline
def _sd_turn(c: Int, rc: HRow, face: HPlane, rx: HRow, rr: HRow, mut cur: Int, mut rcur: HRow,
             mut line: HPlane):
    """One candidate of a face trace (`_sd_next`): on the face's plane and strictly right of x -> cur, or on
    that ray and beyond cur, it becomes cur."""
    if h_side(face, rc) != 0:
        return
    var o = -h_side(line, rc)  # det(x, cur, c, r) = -det(x, cur, r, c)
    if o < 0 or (o == 0 and h_farther(rx, rcur, rc)):
        cur = c
        rcur = rc
        line = h_plane(rx, rc, rr)


@always_inline
def _sd_next(g: GA, p: Int, face: HPlane, fbound: Float32, r: Int, x: Int, init: Int, z: HRow) -> Int:
    """The vertex after x, counterclockwise seen from outside, of the face (polygon) of plane `face` (r a
    point strictly inside it, init a point of the face other than x): the face's point with every other one
    on its left or on the segment from x (exact). Its points all lie on the face's sphere, so p's shells up
    to `fbound` hold them."""
    var n = _ip(g, P_N)
    var cs = _i(g, S_CSTART)
    var perm = _i(g, S_PERM)
    var rr = _sd_row(g, p, r, z)
    var rx = _sd_row(g, p, x, z)
    var cur = init
    var rcur = _sd_row(g, p, cur, z)
    var line = h_plane(rx, rcur, rr)
    if x != n and cur != n:
        _sd_turn(n, h_origin(), face, rx, rr, cur, rcur, line)
    var c = _cell_d[3](g, p)
    var last = _last_d[3](g, c[0], c[1], c[2])
    for kr in range(last + 1):
        if _stop(g, kr, fbound):
            break
        for idx in range(_shell_cells3(g, c[2], kr)):
            var cell = _shell_cell3(g, c[0], c[1], c[2], kr, idx)
            if cell < 0:
                continue
            for pos in range(Int(cs.unsafe_load(cell)), Int(cs.unsafe_load(cell + 1))):
                var s = Int(perm.unsafe_load(pos))
                if s == p or s == x or s == cur:
                    continue
                _sd_turn(s, _sd_row(g, p, s, z), face, rx, rr, cur, rcur, line)
    return cur


@always_inline
def _sd_vertex(nbr: IP, cap: Int, n: Int, mut deg: Int, mut over: Bool, x: Int):
    """A face vertex: a neighbour, once (the origin and Z are not points)."""
    if x >= n:
        return
    for i in range(deg):
        if Int(nbr.unsafe_load(i)) == x:
            return
    if deg >= cap:
        over = True
        return
    nbr.unsafe_store(deg, Int32(x))
    deg += 1


@always_inline
def _sd_edge(ed: IP, ecap: Int, mut ne: Int, mut over: Bool, a: Int, b: Int, r: Int):
    """A face's edge a -> b (r a vertex of that face off the edge): it closes its open mate b -> a, else it
    is open until the face beyond it is found."""
    for i in range(ne):
        if Int(ed.unsafe_load(3 * i)) == b and Int(ed.unsafe_load(3 * i + 1)) == a:
            ne -= 1
            ed.unsafe_store(3 * i, ed.unsafe_load(3 * ne))
            ed.unsafe_store(3 * i + 1, ed.unsafe_load(3 * ne + 1))
            ed.unsafe_store(3 * i + 2, ed.unsafe_load(3 * ne + 2))
            return
    if ne >= ecap:
        over = True
        return
    ed.unsafe_store(3 * ne, Int32(a))
    ed.unsafe_store(3 * ne + 1, Int32(b))
    ed.unsafe_store(3 * ne + 2, Int32(r))
    ne += 1


@always_inline
def _sd_face(g: GA, p: Int, z: HRow, s: SdScan, v0: Int, v1: Int, first: Int, skip_first: Bool, nbr: IP,
             cap: Int, mut deg: Int, ed: IP, ecap: Int, mut ne: Int, mut over: Bool):
    """The face of plane s, counterclockwise seen from outside, starting v0 -> v1: its vertices become
    neighbours and its edges are opened or closed (skip_first: v0 -> v1 is the mate of the edge just
    popped). Without ties the face is the triangle (v0, v1, s.best); else the trace walks it from v1 (first:
    the vertex after v1 when already known) back to v0."""
    var n = _ip(g, P_N)
    _sd_vertex(nbr, cap, n, deg, over, v0)
    _sd_vertex(nbr, cap, n, deg, over, v1)
    if s.ties == 0 and first < 0:
        var b = s.best
        _sd_vertex(nbr, cap, n, deg, over, b)
        if not skip_first:
            _sd_edge(ed, ecap, ne, over, v0, v1, b)
        _sd_edge(ed, ecap, ne, over, v1, b, v0)
        _sd_edge(ed, ecap, ne, over, b, v0, v1)
        return
    var x = v1
    var nx = first if first >= 0 else _sd_next(g, p, s.plane, s.bound, s.wit, v1, s.best, z)
    if not skip_first:
        _sd_edge(ed, ecap, ne, over, v0, v1, nx)
    # driver-loop: over the face's vertices (at most cap + 1: the origin and every neighbour)
    for _ in range(cap + 3):
        if over:
            return
        if nx == v0:
            if x == v1:
                over = True  # a two-vertex face cannot occur exactly; the driver's reruns end in an error
                return
            _sd_edge(ed, ecap, ne, over, x, v0, v1)
            return
        _sd_vertex(nbr, cap, n, deg, over, nx)
        _sd_edge(ed, ecap, ne, over, x, nx, v0)
        x = nx
        nx = _sd_next(g, p, s.plane, s.bound, s.wit, x, v0, z)
    over = True


@always_inline
def _sd_star(t: Int, g: GA):
    """Point n7 + t of a chunk (its open-edge scratch: t's 3 ecap words of S_DSCR): its 3-D Delaunay
    neighbours (module note) into its cap slots of S_NBR and their count into S_DEG; S_INFO[0] the maximum
    degree, or twice cap when a star outgrows its room (the driver reruns), S_INFO[1] lowered to the point
    when a point repeats its coordinates, S_INFO[2] when every point lies on one plane."""
    var p = g.n7 + t
    var n = _ip(g, P_N)
    var cap = _ip(g, P_CAP)
    var ecap = 3 * (cap + 1)
    var nbr = _i(g, S_NBR).unsafe_offset(p * cap).unsafe_origin_cast[MutAnyOrigin]()
    var ed = _i(g, S_DSCR).unsafe_offset(3 * ecap * t).unsafe_origin_cast[MutAnyOrigin]()
    var info = _i(g, S_INFO)
    var degs = _i(g, S_DEG)
    var deg = 0
    var ne = 0
    var over = False
    var flat = False
    var q0 = _sd_nearest(g, p)
    if q0 == -2:
        _ = Atomic[Int32].min(info.unsafe_offset(1), Int32(p))
        degs.unsafe_store(p, Int32(0))
        return
    if q0 < 0:
        _ = Atomic[Int32].min(info.unsafe_offset(2), Int32(p))
        degs.unsafe_store(p, Int32(0))
        return
    # Z: q0's inverted point moved along t = d_q0 x (the axis of d_q0's smallest component), a direction in
    # the plane tangent at q0 to the sphere |a| = |a_q0| that holds every other inverted point strictly inside
    var dq = _sd_row(g, p, q0, h_origin())
    var ax = abs(dq.x)
    var ay = abs(dq.y)
    var az = abs(dq.z)
    var tx = Int64(0)
    var ty = Int64(0)
    var tz = Int64(0)
    if ax <= ay and ax <= az:
        ty = dq.z
        tz = -dq.y
    elif ay <= az:
        tx = -dq.z
        tz = dq.x
    else:
        tx = dq.y
        ty = -dq.x
    var z = HRow(dq.x + tx, dq.y + ty, dq.z + tz, dq.w)
    var zi = n + 1
    # the first supporting plane: about the line through q0 and Z
    var p1 = _sd_pivot(g, p, q0, zi, -1, z)
    if p1.wit < 0:
        flat = True
    else:
        # the start: a face of the first plane through q0 (traced: its every edge open), or, when the plane
        # holds only the edge (q0, y1), the pivot about that edge from Z (its every edge open too)
        var y1 = p1.best
        var y2 = -1
        if p1.ties > 0:
            y1 = _sd_next(g, p, p1.plane, p1.bound, p1.wit, q0, p1.best, z)
            y2 = _sd_next(g, p, p1.plane, p1.bound, p1.wit, y1, q0, z)
        var start_face = y2 >= 0 and y2 != q0
        var a = q0
        var b = y1
        if not start_face:
            var s = h_side(h_plane(dq, _sd_row(g, p, y1, z), z), _sd_row(g, p, p1.wit, z))
            a = q0 if s > 0 else y1
            b = y1 if s > 0 else q0
        var r = zi
        var first_round = True
        # the faces beyond every open edge until none is open; ONE pivot and ONE face record per round
        # driver-loop: over the star's faces (at most 2 (cap + 1) - 4)
        for _ in range(4 * cap + 16):
            if over or flat:
                break
            var f = p1
            var v0 = q0
            var v1 = y1
            var nxt = y2
            if not (first_round and start_face):
                if not first_round:
                    if ne == 0:
                        break
                    ne -= 1
                    a = Int(ed.unsafe_load(3 * ne))
                    b = Int(ed.unsafe_load(3 * ne + 1))
                    r = Int(ed.unsafe_load(3 * ne + 2))
                f = _sd_pivot(g, p, a, b, r, z)
                if f.wit < 0:
                    flat = True
                    break
                v0 = b
                v1 = a
                nxt = -1
            # the first round's face opens every edge; a later face's first edge is the popped edge's mate
            _sd_face(g, p, z, f, v0, v1, nxt, not first_round, nbr, cap, deg, ed, ecap, ne, over)
            first_round = False
        if ne > 0 and not flat:
            over = True
    if flat:
        _ = Atomic[Int32].min(info.unsafe_offset(2), Int32(p))
        degs.unsafe_store(p, Int32(0))
        return
    if over:
        _ = Atomic[Int32].max(info, Int32(2 * cap))
        degs.unsafe_store(p, Int32(0))
        return
    degs.unsafe_store(p, Int32(deg))
    _ = Atomic[Int32].max(info, Int32(deg))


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
        _sp_knn_keys[2](t, g)
    elif S == SP_RADIUS:
        _sp_radius(t, g)
    elif S == SP_DIAG_KEYS:
        _sp_diag_keys(t, g)
    elif S == SP_EVAL:
        _sp_eval[2](t, g)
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
    elif S == SP_PLACE_KEYS:
        _sp_place_keys(t, g)
    elif S == SP_PLACE_WRAP:
        _sp_wrap[True](t, g)
    # lane spatial-3: the third chain's stages (SG_BASE .. SG_END - 1)
    elif S == SG_BOX3_PART:
        _sg_box3_part(t, g)
    elif S == SG_BOX3_FIN:
        _sg_box3_fin(t, g)
    elif S == SG_CELL_KEYS3:
        _sg_cell_keys3(t, g)
    elif S == SG_KNN3:
        _sp_knn_keys[3](t, g)
    elif S == SG_RADIUS3:
        _sg_radius3(t, g)
    elif S == SG_EVAL3:
        _sp_eval[3](t, g)
    elif S == SG_NC_KEYS:
        _sg_nc_keys(t, g)
    elif S == SG_NC_PRUNE:
        _sg_nc_prune(t, g)
    elif S == SG_RING:
        _sg_ring(t, g)
    elif S == SG_EVAL_GRID:
        _sg_eval_grid(t, g)
    # lane spatial-4: the 3-D Delaunay stages (SD_BASE .. SD_END - 1)
    elif S == SD_BOX3_PART:
        _sg_box3_part[True](t, g)
    elif S == SD_BOX3_FIN:
        _sg_box3_fin[True](t, g)
    elif S == SD_CELL_KEYS3:
        _sg_cell_keys3[True](t, g)
    elif S == SD_STAR:
        _sd_star(t, g)
    elif S == SD_BOXW_PART:
        _sg_box3_part[False, 0](t, g)
    elif S == SD_CELL_KEYSW:
        _sg_cell_keys3[False, 0](t, g)
    elif S == SD_KNNW:
        _sp_knn_keys[0](t, g)
    elif S == SD_RADIUSW:
        _sg_radius3[0](t, g)
    elif S == SD_EVALW:
        _sp_eval[0](t, g)
    elif S == SD_GIVEN_KEYS:
        _sp_dt_keys[True](t, g)
    elif S == SD_TWINS2:
        _sd_twins[2](t, g)
    elif S == SD_TWINS3:
        _sd_twins[3](t, g)


def _sp_cells[E: GExec](mut ex: E, n: Int, cells: Int, g: GA) raises:
    """The points in the order of their (cell, point) keys, and where each of the `cells` cells begins."""
    var q = g
    q.n4 = gp_sort(ex, g, S_CKEY, S_CKEY2, n)
    ex.run(SP_CELL_PERM, n, q)
    ex.run(SP_CELL_START, cells + 1, q)


def _sp_stars[E: GExec](mut ex: E, star: Bool, lent: Bool, n: Int, cap: Int, g: GA) raises -> List[Int32]:
    """Every point's Delaunay neighbours; then S_INFO's words: the maximum degree, the lowest point that repeats another and
    the lowest that found every point on one plane (n: none)."""
    var none: List[Int32] = [Int32(0), Int32(n), Int32(n)]
    ex.up_i(S_INFO, Int(none.unsafe_ptr()), 3)
    _ = none^  # up_i read it through an address (it drains before returning)
    if not star:
        ex.run(SP_PLACE_WRAP if lent else SP_WRAP, n, g)
        return ex.get_is(S_INFO, 3)
    # lane spatial-4: the 3-D stars in chunks (the open-edge scratch is a memory bound)
    var chunk = sd_star_chunk(n, cap)
    var q = g
    var p0 = 0
    while p0 < n:  # driver-loop: over chunks of points (a memory bound)
        q.n7 = p0
        ex.run(SD_STAR, min(chunk, n - p0), q)
        p0 += chunk
    return ex.get_is(S_INFO, 3)


def _sp_slices[E: GExec](mut ex: E, stage: Int, n: Int, rows: Int, g: GA) raises:
    """The stage over the n points, `rows` of them a launch (item t of a launch is point n7 + t)."""
    var q = g
    var p0 = 0
    while p0 < n:  # driver-loop: over slices of points (a bound on a launch's time)
        q.n7 = p0
        ex.run(stage, min(rows, n - p0), q)
        p0 += rows


# ------------------------------------------------------------------ the driver (both columns)
@fieldwise_init
struct SpatialRequest(Copyable, Movable):
    """One `spatial_neighbors` graph: `coords` (n x 2 float32, finite), the source, k (kNN), radius32 (the
    radius in float32, inclusive, as every radius search takes it), the interval (lo32 and hi32 its ends in
    float32, both inclusive), the percentile (< 0: none) and its zero
    offset, set_diag, the transform, and the caller's output words (`room` entries each, the indptrs n + 1,
    info SP_INFO_WORDS int32). Lane spatial-3: `dim` the coordinates' columns (any number, for Delaunay 2 or 3: `coords` is n x dim),
    `grid` Squidpy's grid coordinates with `n_rings` rings (the source then kNN or Delaunay). Lane w779: `lent`:
    `coords`, `conn_indptr` and `conn_indices` are addresses in the column's own memory (a GPU's, on a GPU column), so
    nothing of the size of the data crosses to the host, and the graph is all that is written: no data, no distances. Its points
    are whole numbers below 2^49 (lane w834: below 2^24 before, on which points nearer than that part of the range shared a
    place): `coords` holds n x 2 float32 high words, then n x 2 low ones (SP_PLACE_BITS); the source is the planar Delaunay graph.
    SP_SOURCE_GIVEN: `given` edges, both directions of each, as each point's place in `given_items` (`given_starts`, n + 1
    int32) and the neighbours there, ascending (int32); host addresses or, on a GPU column, hand-off words."""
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
    var dim: Int
    var grid: Bool
    var n_rings: Int
    var lent: Bool
    var given: Int
    var given_starts: Int
    var given_items: Int


def _sp_cells_max(n: Int) -> Int:
    """The most grid cells any extent can take (`_sp_grid`): n / 2 + 2 n + 1, rounded up."""
    return 3 * n + 2


comptime SP_RING_WORDS = 1 << 24
"""Ring scratch words a chunk of points may take: a memory bound, not a size rule."""


def sp_ring_cap(request: SpatialRequest) -> Int:
    """The first ring scratch per region: the points a hexagonal (or k-regular) lattice holds within n_rings
    hops, deg * R (R + 1) / 2 + 1 (deg = k, or 8 for the Delaunay graph, 16 for the 3-D one), at least 16, at
    most n; a second run
    doubles it when a point reaches more. A rule from k and n_rings, not a dataset size."""
    var deg = request.k if request.source == SP_SOURCE_KNN else (16 if request.dim == 3 else 8)
    var r = request.n_rings
    return min(request.n, max(16, deg * r * (r + 1) // 2 + 1))


def sp_ring_chunk(n: Int, rcap: Int) -> Int:
    """Points per ring chunk: as many as SP_RING_WORDS hold (3 rcap words each), at least one."""
    return max(1, min(n, SP_RING_WORDS // max(3 * rcap, 1)))


def sd_edge_words(cap: Int) -> Int:
    """A 3-D star's open-edge scratch (lane spatial-4): 3 words an edge, at most 3 (cap + 1) edges open (the
    inverted hull of cap neighbours and the origin has at most 3 V - 6 edges)."""
    return 9 * (cap + 1)


def sd_star_chunk(n: Int, cap: Int) -> Int:
    """Points per 3-D star launch: as many as SP_RING_WORDS hold, at least one (a memory bound)."""
    return max(1, min(n, SP_RING_WORDS // sd_edge_words(cap)))


def _sp_layout(mut lb: Lay, n: Int, room: Int, cap: Int, rcap: Int, request: SpatialRequest):
    var nb = (n + SP_BOX_BLOCK - 1) // SP_BOX_BLOCK
    var kn = n * request.k if request.source == SP_SOURCE_KNN else 1
    var pct = request.percentile >= 0.0
    lb.f(S_XY, (4 if request.lent else request.dim) * n)
    lb.f(S_BOXP, (4 if request.dim == 2 else 6) * nb)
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
    lb.i(S_NBR, n * cap if request.source == SP_SOURCE_DELAUNAY else max(request.given, 1))
    lb.i(S_DEG, n + 1)
    lb.i(S_DEGP, gp_scan_blocks(n) + 1)
    lb.i(S_ALIVE, room)
    lb.i(S_FC, room + 1)
    lb.i(S_FCP, gp_scan_blocks(room) + 1)
    lb.i(S_FD, room + 1)
    lb.i(S_FDP, gp_scan_blocks(room) + 1)
    lb.i(S_ROWS, n + 1)
    lb.i(S_COL, n if request.transform == SP_TRANSFORM_SPECTRAL else 1)
    var star = request.dim == 3 and request.source == SP_SOURCE_DELAUNAY  # lane spatial-4
    lb.i(S_INFO, 3)
    lb.i(S_KI, kn)
    lb.i(S_CIX, room)
    lb.i(S_DIX, room)
    lb.i(S_CIP, n + 1)
    lb.i(S_DIP, n + 1)
    lb.l(S_IXY, 3 * n if star else 2 * n)
    lb.l(S_CKEY, n)
    lb.l(S_CKEY2, n)
    lb.l(S_EKEY, room)
    lb.l(S_EKEY2, room)
    lb.l(S_PKEY, room if pct or request.grid else 1)
    lb.l(S_PKEY2, room if pct or request.grid else 1)
    lb.f(S_HOP, room if request.grid else 1)
    lb.i(S_RB, 3 * rcap * sp_ring_chunk(n, rcap) if request.grid else 1)
    lb.i(S_DSCR, sd_edge_words(cap) * sd_star_chunk(n, cap) if star else 1)


def _sp_grid3(n: Int, wx: Float32, wy: Float32, wz: Float32) -> Float32:
    """The cube side of the 3-D grid (lane spatial-3): the smallest of side / n, 1.25 side / n, ... (side the
    longest extent) that makes at most max(n / 2, 1) cubes: about two points per cube, whatever the shape of
    the extent (a flat or a thin cloud folds into the axes it spans); 1 for a single point. A cost rule over n
    and the extent; every product is a double over the float32 side the items use."""
    var side = max(Float64(wx), max(Float64(wy), Float64(wz)))
    if not (side > 0.0):
        return Float32(1)
    var target = Float64(max(n // 2, 1))
    var h = side / Float64(n)
    # driver-loop: over at most about 3 log_1.25(n) growths of the side (a cost rule, not data)
    for _ in range(400):
        var h32 = Float32(h)
        if h32 > Float32(0) and h32 < Float32(3.0e38):
            var hd = Float64(h32)
            var cells = (Float64(Int(Float64(wx) / hd)) + 1.0) * (Float64(Int(Float64(wy) / hd)) + 1.0) * (
                Float64(Int(Float64(wz) / hd)) + 1.0)
            if cells <= target:
                return h32
        h *= 1.25
    return Float32(side)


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
    var three = request.dim != 2  # the 3-D grid
    var wide = three and request.dim != 3  # over the first three of another number of columns
    var slice = max(1, min(n, SD_WIDE_TERMS // (n * request.dim))) if wide else n
    var knn = SD_KNNW if wide else (SG_KNN3 if three else SP_KNN_KEYS)
    var within = SD_RADIUSW if wide else (SG_RADIUS3 if three else SP_RADIUS)
    var exact = request.source == SP_SOURCE_DELAUNAY
    var star = three and exact  # lane spatial-4: the 3-D Delaunay star
    var cap = SD_CAP0 if star else SP_CAP0
    var rcap = sp_ring_cap(request) if request.grid else 1
    # driver-loop: over at most SP_ATTEMPTS runs (the second with the counted Delaunay degree; for grid rings,
    # the ring scratch doubled until it holds every point's rings)
    for _attempt in range(SP_ATTEMPTS):
        var lb = Lay(S_NSLOT)
        _sp_layout(lb, n, room, cap, rcap, request)
        var g = ex.alloc(lb)
        ex.up_f(S_XY, request.coords, (4 if request.lent else request.dim) * n)
        var ipar = List[Int32](length=P_WORDS, fill=Int32(0))
        ipar[P_N] = Int32(n)
        ipar[P_CAP] = Int32(cap)
        ipar[P_K] = Int32(request.k)
        ipar[P_DIAG] = Int32(1 if request.set_diag else 0)
        ipar[P_TRANSFORM] = Int32(request.transform)
        ipar[P_INTERVAL] = Int32(1 if request.interval else 0)
        # api-gaps-sc (2026-11-29): Squidpy's percentile leaves the diagonal out ("builders store explicit zeros on
        # the diagonal; they are not edges", squidpy gr/neighbors.py:459-461), so with set_diag the n diagonal
        # entries (the lowest keys, 0) are skipped (offset -n) and without it nothing is added (was n zeros).
        # (grid: the zero offset of the neigh_correct median, which has no diagonal zeros)
        ipar[P_ZERO] = Int32(-n if request.set_diag and not request.grid else 0)
        ipar[P_GZ] = Int32(1)
        ipar[P_DIM] = Int32(request.dim)
        ipar[P_RINGS] = Int32(request.n_rings)
        ipar[P_RCAP] = Int32(rcap)
        ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
        # the extent and the exponent range
        var nb = (n + SP_BOX_BLOCK - 1) // SP_BOX_BLOCK
        var q = g
        q.n4 = nb
        var box = List[Float32]()
        var low = 0
        var top = 0
        if not three:
            ex.run(SP_BOX_PART, nb, q)
            ex.run(SP_BOX_FIN, 1, q)
            box = ex.get_fs(S_BOXP, 4)
            var exps = ex.get_is(S_EXPP, 2)
            low = Int(exps[0])
            top = Int(exps[1])
        elif star:
            # lane spatial-4: the 3-D extent with the exponent range of the exact predicates
            ex.run(SD_BOX3_PART, nb, q)
            ex.run(SD_BOX3_FIN, 1, q)
            box = ex.get_fs(S_BOXP, 6)
            var exps = ex.get_is(S_EXPP, 2)
            low = Int(exps[0])
            top = Int(exps[1])
        else:
            ex.run(SD_BOXW_PART if wide else SG_BOX3_PART, nb, q)
            ex.run(SG_BOX3_FIN, 1, q)
            box = ex.get_fs(S_BOXP, 6)
        if exact and top > low and top - low > SP_EXACT_BITS:
            _sp_info(request, 3, SP_REFUSE_RANGE)
            _sp_info(request, 4, top - low)
            return
        var h: Float32
        var gx: Int
        var gy: Int
        var gz = 1
        if not three:
            h = _sp_grid(n, ftz(box[1] - box[0]), ftz(box[3] - box[2]))
            gx = Int(Float64(ftz(box[1] - box[0])) / Float64(h)) + 1
            gy = Int(Float64(ftz(box[3] - box[2])) / Float64(h)) + 1
            if gx * gy > _sp_cells_max(n):
                # a rounding at the cap: one more row of cells is folded into the last
                gy = max(1, _sp_cells_max(n) // gx)
        else:
            var wx = ftz(box[1] - box[0])
            var wy = ftz(box[3] - box[2])
            var wz = ftz(box[5] - box[4])
            h = _sp_grid3(n, wx, wy, wz)
            gx = Int(Float64(wx) / Float64(h)) + 1
            gy = Int(Float64(wy) / Float64(h)) + 1
            gz = Int(Float64(wz) / Float64(h)) + 1
            if gx * gy * gz > _sp_cells_max(n):
                # a rounding at the cap: the top slices are folded into the last
                gz = max(1, _sp_cells_max(n) // (gx * gy))
        ipar[P_GX] = Int32(gx)
        ipar[P_GY] = Int32(gy)
        ipar[P_GZ] = Int32(gz)
        ipar[P_E] = Int32(-SP_PLACE_BITS if request.lent else (low if top > low else 0))
        ipar[P_EXACT] = Int32(1 if exact else 0)
        ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
        var fpar = List[Float32](length=Q_WORDS, fill=Float32(0))
        fpar[Q_H] = h
        fpar[Q_XMIN] = box[0]
        fpar[Q_YMIN] = box[2]
        fpar[Q_RADIUS] = request.radius32
        fpar[Q_LO] = request.lo32
        fpar[Q_HI] = request.hi32
        if three:
            fpar[Q_ZMIN] = box[4]
        ex.up_f(S_FPAR, Int(fpar.unsafe_ptr()), Q_WORDS)
        # the grid: (cell, point) keys sorted, the points in that order, the cell starts
        var plane_keys = SP_PLACE_KEYS if request.lent else SP_CELL_KEYS
        var cube_keys = SD_CELL_KEYS3 if star else (SD_CELL_KEYSW if wide else SG_CELL_KEYS3)
        if request.source != SP_SOURCE_GIVEN:  # (given edges: nothing is searched)
            ex.run(cube_keys if three else plane_keys, n, q)
            _sp_cells(ex, n, gx * gy * gz, g)
        # the source's edges as entry keys (grid: the base graph, its diagonal is the rings')
        var diag_room = n if request.set_diag and not request.grid else 0
        var edges: Int
        if request.source == SP_SOURCE_KNN:
            edges = n * request.k
            if edges + diag_room > room:
                _sp_info(request, 2, edges + diag_room)
                return
            _sp_slices(ex, knn, n, slice, q)
        elif request.source == SP_SOURCE_GIVEN:
            edges = request.given
            if edges + diag_room > room:
                _sp_info(request, 2, edges + diag_room)
                return
            ex.up_i(S_DEG, request.given_starts, n + 1)
            ex.up_i(S_NBR, request.given_items, edges)
            ex.run(SD_GIVEN_KEYS, n, q)
        else:
            if request.source == SP_SOURCE_DELAUNAY:
                var flags = _sp_stars(ex, star, request.lent, n, cap, q)
                if Int(flags[1]) < n:
                    if request.lent:  # (its caller's places are distinct)
                        _sp_info(request, 3, SP_REFUSE_DUPLICATE)
                        _sp_info(request, 4, Int(flags[1]))
                        return
                    # the graph of the distinct points: a repeating one leaves the cells and finds itself again, no neighbour
                    ex.run(SD_TWINS3 if star else SD_TWINS2, n, q)
                    _sp_cells(ex, n, gx * gy * gz, g)
                    flags = _sp_stars(ex, star, False, n, cap, q)
                if Int(flags[2]) < n:
                    _sp_info(request, 3, SP_REFUSE_COPLANAR)
                    _sp_info(request, 4, Int(flags[2]))
                    return
                if Int(flags[0]) > cap:
                    cap = Int(flags[0])
                    continue
            else:
                var c0 = q
                c0.n4 = 0
                _sp_slices(ex, within, n, slice, c0)
            gp_scan(ex, g, S_DEG, S_DEGP, n)
            edges = ex.get_i(S_DEG, n)
            if edges + diag_room > room:
                _sp_info(request, 2, edges + diag_room)
                return
            if request.source == SP_SOURCE_DELAUNAY:
                ex.run(SP_DT_KEYS, n, q)
            else:
                var c1 = q
                c1.n4 = 1
                _sp_slices(ex, within, n, slice, c1)
        var entries = edges
        var ek = S_EKEY
        if request.grid:
            # Squidpy's grid (module note): the base graph, then every point's rings
            var base = edges
            var bk = S_EKEY
            if request.source == SP_SOURCE_KNN:
                # neigh_correct: the median of the n k kNN distances (numpy's float32 median: the middle
                # order statistic, or the float32 mean of the two), times 1.3 in float32, kept below it
                ex.run(SG_NC_KEYS, edges, q)
                var mk = gp_sort(ex, g, S_PKEY, S_PKEY2, edges)
                var two = edges % 2 == 0
                var mpick = q
                mpick.n4 = mk
                mpick.n6 = (edges - 1) // 2
                ex.run(SP_PICK, 2 if two else 1, mpick)
                var picked = ex.get_fs(S_FPAR, Q_WORDS)
                var med = picked[Q_PICK]
                if two:
                    med = identical_mul(ftz(ftz(picked[Q_PICK]) + ftz(picked[Q_PICK + 1])), Float32(0.5))
                fpar[Q_NC] = identical_mul(med, SP_NC_FACTOR)
                ex.up_f(S_FPAR, Int(fpar.unsafe_ptr()), Q_WORDS)
                var kept0: List[Int32] = [Int32(0), Int32(0)]
                ex.up_i(S_INFO, Int(kept0.unsafe_ptr()), 2)
                _ = kept0^
                ex.run(SG_NC_PRUNE, edges, q)
                base = ex.get_i(S_INFO, 0)
                bk = gp_sort(ex, g, S_EKEY, S_EKEY2, edges)
            elif edges > 0:
                bk = gp_sort(ex, g, S_EKEY, S_EKEY2, edges)
            ipar[P_ENTRIES] = Int32(base)
            ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
            var br = q
            br.n4 = bk
            ex.run(SP_ROW_START, n + 1, br)
            var ring0: List[Int32] = [Int32(0), Int32(0)]
            ex.up_i(S_INFO, Int(ring0.unsafe_ptr()), 2)
            _ = ring0^
            var rq = q
            rq.n4 = bk
            rq.n5 = 0
            rq.n6 = S_EKEY2 if bk == S_EKEY else S_EKEY
            var chunk = sp_ring_chunk(n, rcap)
            var p0 = 0
            while p0 < n:  # driver-loop: over chunks of points (a memory bound)
                rq.n7 = p0
                ex.run(SG_RING, min(chunk, n - p0), rq)
                p0 += chunk
            if ex.get_i(S_INFO, 1) != 0:
                rcap = min(n, 2 * rcap)
                continue
            gp_scan(ex, g, S_DEG, S_DEGP, n)
            entries = ex.get_i(S_DEG, n)
            if entries > room:
                _sp_info(request, 2, entries)
                return
            rq.n5 = 1
            p0 = 0
            while p0 < n:  # driver-loop: over chunks of points (a memory bound)
                rq.n7 = p0
                ex.run(SG_RING, min(chunk, n - p0), rq)
                p0 += chunk
            ek = rq.n6
            ipar[P_ENTRIES] = Int32(entries)
            ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
            _ = ipar^
            var eg = q
            eg.n4 = ek
            ex.run(SG_EVAL_GRID, entries, eg)
        else:
            if request.set_diag:
                var dg = q
                dg.n4 = edges
                ex.run(SP_DIAG_KEYS, n, dg)
                entries = edges + n
            ipar[P_ENTRIES] = Int32(entries)
            ex.up_i(S_IPAR, Int(ipar.unsafe_ptr()), P_WORDS)
            _ = ipar^
            ek = gp_sort(ex, g, S_EKEY, S_EKEY2, entries) if entries > 0 else S_EKEY
            var ev = q
            ev.n4 = ek
            ev.n5 = 1 if request.percentile >= 0.0 else 0
            ex.run(SD_EVALW if wide else (SG_EVAL3 if three else SP_EVAL), entries, ev)
        var m = entries - (n if request.set_diag else 0)
        if request.percentile >= 0.0 and not request.grid and m > 0:
            # numpy's percentile ('linear') over Squidpy's off-diagonal Dst.data (squidpy gr/neighbors.py:459-463;
            # api-gaps-sc: the diagonal is no longer counted): the edges' percentile keys, a pruned edge's 0
            # included; with no edge Squidpy returns the graph unchanged. The virtual index and the interpolation
            # are numpy's float64 arithmetic on the two float32 order statistics, on the host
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
            var thr = lerp64(a, b, gamma)
            fpar[Q_THR] = sp_float_below(thr)
            ex.up_f(S_FPAR, Int(fpar.unsafe_ptr()), Q_WORDS)
            _ = fpar^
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
        ex.down_i(S_CIX, request.conn_indices, nc)
        if not request.lent:
            ex.down_i(S_DIP, request.dist_indptr, n + 1)
            ex.down_f(S_CDA, request.conn_data, nc)
            ex.down_i(S_DIX, request.dist_indices, nd)
            ex.down_f(S_DDA, request.dist_data, nd)
        _sp_info(request, 0, nc)
        _sp_info(request, 1, nd)
        return
    raise Error("RuntimeError: spatial_neighbors: the Delaunay degree count or the grid's ring scratch did not "
                "settle")


def sp_cosine[E: GExec](mut ex: E, request: SpatialRequest) raises:
    """transform='cosine' (module note, lane spatial-3) on a graph executor E (graph_dev's or graph_host's,
    whose chains hold graph_par's merge stages), after `sp_drive` wrote the connectivities: graph_par
    `sn_drive` with the cosine weight reads them (indptr, indices: unit weights) and writes the cosine CSR
    over them, within the same room. Nothing runs when the graph was refused or needs a larger room; when
    the cosine CSR needs one, info[2] asks for it (the caller reruns the whole graph with that room)."""
    var info = IPU(unsafe_from_address=request.info)
    if Int(info.unsafe_load(2)) != 0 or Int(info.unsafe_load(3)) != 0:
        return
    var res: List[Int32] = [Int32(0), Int32(0)]
    sn_drive[E, SN_W_COSINE](ex, request.n, Int(info.unsafe_load(0)), request.conn_indptr, request.conn_indices,
                             0, Float32(0), request.room, request.conn_indptr, request.conn_indices,
                             request.conn_data, Int(res.unsafe_ptr()))
    if Int(res[1]) != 0:
        info.unsafe_store(2, Int32(max(Int(res[0]), request.room)))
        return
    info.unsafe_store(0, res[0])


def sp_request_of(a: List[Int], p: List[Int], f: List[Float64]) raises -> SpatialRequest:
    """The descriptor operation `spatial_graph`'s words (x_neighbors/native_descriptor_aux_*.mojo, aux 24):
    addresses (coords n x 2 float32, conn indptr n + 1, conn indices room, conn data room, dist indptr n + 1,
    dist indices room, dist data room, info SP_INFO_WORDS int32), ints (n, source, k, interval, set_diag,
    transform, room, dim, grid, n_rings), floats (radius32, lo32, hi32, percentile; the first three are float32
    values). Lane spatial-3: dim at least 1, for Delaunay 2 or 3 (coords n x dim), grid 0 / 1 (its source kNN or Delaunay, n_rings >= 1),
    transform up to cosine. Lane spatial-4: the Delaunay source takes three columns too. Lane w779: an eleventh int
    may follow, 1: `lent` (SpatialRequest; the data's and the distances' addresses are not read, no transform, the planar
    Delaunay graph of places of two words). Three more after it, for the source SP_SOURCE_GIVEN: the edges, then the
    addresses of their offsets and neighbours (SpatialRequest.given)."""
    var lent = len(p) > 10 and p[10] != 0
    var given = len(p) > 13 and p[1] == SP_SOURCE_GIVEN
    for w in range(8):  # driver-loop: over the operation's fixed address words
        if a[w] == 0 and not (lent and w > 2 and w < 7):
            raise Error("x_neighbors: null buffer address")
    for w in range(10):  # driver-loop: over the operation's fixed dimension words
        if p[w] < 0:
            raise Error("x_neighbors: a negative size was passed")
    if p[0] < 1 or (p[1] > SP_SOURCE_RADIUS and not given) or p[5] > SP_TRANSFORM_COSINE or p[7] < 1 or \
            (p[1] == SP_SOURCE_DELAUNAY and (p[7] < 2 or p[7] > 3)) or \
            (p[8] != 0 and (p[1] == SP_SOURCE_RADIUS or p[9] < 1)) or \
            (lent and (p[5] != SP_TRANSFORM_NONE or p[1] != SP_SOURCE_DELAUNAY or p[7] != 2 or p[8] != 0)):
        raise Error("x_neighbors: spatial_graph: an invalid word was passed")
    return SpatialRequest(a[0], p[0], p[1], p[2], Float32(f[0]), p[3] != 0, Float32(f[1]), Float32(f[2]), f[3],
                          p[4] != 0, p[5], p[6], a[1], a[2], a[3], a[4], a[5], a[6], a[7], p[7], p[8] != 0,
                          p[9] if p[8] != 0 else 1, lent, p[11] if given else 0, p[12] if given else 0,
                          p[13] if given else 0)
