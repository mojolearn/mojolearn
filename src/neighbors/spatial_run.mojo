# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""`spatial_neighbors` RUN (lane spatial-1, 2026-11-29): a typed request in, the two CSR graphs out.

The boundary (bindings/neighbors_spatial_native_door.mojo) admits the public arguments into `SpatialGraphRequest`,
releases the GIL once for `spatial_graph_run` and publishes the result. Nothing here imports Python. The
coordinates' address is admitted storage the boundary keeps alive through the call; the outputs are native
scratch of this module (the room-then-exact pattern of neighbors/graph_fit_run.mojo `snn_run`). The graph is
the x_neighbors image's `spatial_graph` operation (x_neighbors/spatial_par.mojo).
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.xn_request_run import xn_request_run, xn_scratch_f32, xn_scratch_i32
from neighbors.neighbors_graph_run import XnOpRequest, xn_i32_word
from x_neighbors.spatial_par import (
    SP_SOURCE_DELAUNAY, SP_SOURCE_KNN, SP_SOURCE_RADIUS, SP_TRANSFORM_NONE, SP_TRANSFORM_SPECTRAL, SP_INFO_WORDS,
    SP_REFUSE_DUPLICATE, SP_REFUSE_RANGE, SP_SOURCE_GIVEN, SP_TRANSFORM_COSINE,
)
from x_neighbors.spatial_par import SP_REFUSE_COPLANAR


@fieldwise_init
struct SpatialGraphRequest(Copyable, Movable):
    """`coords`: the address of n x dim C-order float32 coordinates (finite). `source`: SP_SOURCE_*. `k`: the
    neighbours of the kNN source. `radius`: the radius source's radius (its largest end when an interval is
    given). `interval`: prune the edges whose distance is outside [lo, hi]. `percentile` < 0: none. The
    double words are the caller's values as given; the bounds the image compares with are those values in
    float32, as every radius search takes its radius (lane w1032: they were rounded towards the inside, so a
    row at float32's 0.1 was outside a radius of 0.1 here and inside it in radius_neighbors). Lane spatial-3 (2026-11-29): `dim` the coordinates'
    columns (any number, for SP_SOURCE_DELAUNAY 2 or 3; `coords` is n x dim), `grid` Squidpy's grid coordinates (source
    kNN or Delaunay) with `n_rings` rings; `transform` may be SP_TRANSFORM_COSINE. `given`: the edges of SP_SOURCE_GIVEN,
    their offsets and neighbours at the two address words (x_neighbors/hull.mojo `DelaunayEdges`), else 0."""
    var coords: Int
    var n: Int
    var source: Int
    var k: Int
    var radius: Float64
    var interval: Bool
    var lo: Float64
    var hi: Float64
    var percentile: Float64
    var set_diag: Bool
    var transform: Int
    var dim: Int
    var grid: Bool
    var n_rings: Int
    var given: Int
    var given_starts: Int
    var given_items: Int


struct SpatialGraphOutcome(Movable):
    """The connectivities and the distances CSR (native scratch, `conn_nnz` / `dist_nnz` entries filled)."""
    var conn_indptr: List[Int32]
    var conn_indices: List[Int32]
    var conn_data: List[Float32]
    var dist_indptr: List[Int32]
    var dist_indices: List[Int32]
    var dist_data: List[Float32]
    var conn_nnz: Int
    var dist_nnz: Int

    def __init__(out self):
        self.conn_indptr = List[Int32]()
        self.conn_indices = List[Int32]()
        self.conn_data = List[Float32]()
        self.dist_indptr = List[Int32]()
        self.dist_indices = List[Int32]()
        self.dist_data = List[Float32]()
        self.conn_nnz = 0
        self.dist_nnz = 0


def spatial_graph_room(request: SpatialGraphRequest) -> Int:
    """The first output room: exact for kNN (n k edges), a bound for Delaunay (a planar graph holds at most
    3 n - 6 edges, so 6 n directed entries), eight entries per point for a radius graph (the second run, with
    the exact room the first one counted, is then the exception for a radius of a few spacings), plus the
    diagonal. A rule from the point count, not a dataset size. Lane spatial-3: grid coordinates hold what a
    k-regular lattice reaches within n_rings hops (`sp_ring_cap` - 1 per point, at least the base graph's
    entries); the cosine transform's candidates (every pair of rows sharing a column) take about the base
    degree times the room. A short room is counted by the image and the second run has exactly that."""
    var n = request.n
    var diag = n if request.set_diag else 0
    var room: Int
    if request.source == SP_SOURCE_KNN:
        room = max(n * request.k + diag, 1)
    elif request.source == SP_SOURCE_DELAUNAY:
        # lane spatial-4: a 3-D Delaunay graph of points in general position averages about 15.5 neighbours
        # (16 n directed entries); its worst case is quadratic, which the counted second run takes
        room = max((16 if request.dim == 3 else 6) * n + diag, 2)
    elif request.source == SP_SOURCE_GIVEN:
        room = max(request.given + diag, 1)  # exact
    else:
        room = max(8 * n + diag, 1)
    if request.grid:
        var deg = request.k if request.source == SP_SOURCE_KNN else (16 if request.dim == 3 else 6)
        var r = request.n_rings
        room = max(room, n * (deg * r * (r + 1) // 2) + diag)
    if request.transform == SP_TRANSFORM_COSINE:
        var deg = request.k if request.source == SP_SOURCE_KNN else 8
        room = min(max(room * (deg + 1), 1), max(n * n, 1))
    return room


def _spatial_op(request: SpatialGraphRequest, at: Array[Int, 6], info: List[Int32], room: Int) -> XnOpRequest:
    var hi = request.hi if request.interval else 0.0
    var lo = request.lo if request.interval else 0.0
    var radius = request.radius if request.source == SP_SOURCE_RADIUS else 0.0
    var ints: List[Int] = [request.n, request.source, request.k, 1 if request.interval else 0, 1 if request.set_diag else 0,
                           request.transform, room, request.dim, 1 if request.grid else 0, request.n_rings]
    if request.source == SP_SOURCE_GIVEN:
        ints.append(0)  # (not `lent`)
        ints.append(request.given)
        ints.append(request.given_starts)
        ints.append(request.given_items)
    return XnOpRequest("spatial_graph",
        [request.coords, at[0], at[1], at[2], at[3], at[4], at[5], Int(info.unsafe_ptr())], ints^,
        [Float64(Float32(radius)), Float64(Float32(lo)), Float64(Float32(hi)),
         request.percentile])


def spatial_graph_run(driver: XnDriver, request: SpatialGraphRequest) raises -> SpatialGraphOutcome:
    """The `spatial_graph` operation with the first room of `spatial_graph_room`; when a radius graph (or a
    grid's rings, or a cosine transform's candidates) is larger the image has counted it (info[2]) and wrote
    nothing, and the next run has exactly that room. The
    image's refusals come back as ValueErrors from "spatial_neighbors:" on."""
    var out = SpatialGraphOutcome()
    var info = xn_scratch_i32(SP_INFO_WORDS)
    var room = spatial_graph_room(request)
    var n = request.n
    out.conn_indptr = List[Int32](unsafe_uninit_length=n + 1)
    out.dist_indptr = List[Int32](unsafe_uninit_length=n + 1)
    for _ in range(SPATIAL_GRAPH_RUNS):  # driver-loop: the first room, then the rooms the image counted
        out.conn_indices = List[Int32](unsafe_uninit_length=max(room, 1))
        out.conn_data = List[Float32](unsafe_uninit_length=max(room, 1))
        out.dist_indices = List[Int32](unsafe_uninit_length=max(room, 1))
        out.dist_data = List[Float32](unsafe_uninit_length=max(room, 1))
        var at: Array[Int, 6] = [
            Int(out.conn_indptr.unsafe_ptr()), Int(out.conn_indices.unsafe_ptr()), Int(out.conn_data.unsafe_ptr()),
            Int(out.dist_indptr.unsafe_ptr()), Int(out.dist_indices.unsafe_ptr()), Int(out.dist_data.unsafe_ptr()),
        ]
        var need = spatial_graph_fill(driver, request, at, room, info)
        if need == 0:
            out.conn_nnz = Int(info[0])
            out.dist_nnz = Int(info[1])
            return out^
        room = need
    raise Error("RuntimeError: spatial_neighbors: the image refused the room it counted")


#: how often a graph is run at most: with the first room, then with the rooms the image counted (a radius graph's or the
#: rings' entries, then, lane spatial-3, the cosine transform's candidates)
comptime SPATIAL_GRAPH_RUNS = 3


def spatial_graph_fill(driver: XnDriver, request: SpatialGraphRequest, at: Array[Int, 6], room: Int,
                       mut info: List[Int32]) raises -> Int:
    """One `spatial_graph` operation into rooms of `room` entries: 0, the entries written in info[0] (connectivities) and
    info[1] (distances), or the room it needs, nothing written. `at`: the connectivities' offsets (n + 1), indices and
    data, then the distances': host addresses or, for a call that was lent its points on the device (lane w911a), hand-off
    words (x_neighbors/spatial_dev.mojo `SpatialDev.down_i`). `info`: SP_INFO_WORDS words."""
    _ = xn_request_run(driver, _spatial_op(request, at, info, room))
    var info_at = Int(info.unsafe_ptr())
    var code = xn_i32_word(info_at, 3)
    if code == SP_REFUSE_DUPLICATE:
        raise Error("ValueError: spatial_neighbors: delaunay=True needs distinct points; point "
                    + String(xn_i32_word(info_at, 4)) + " repeats another point's coordinates")
    if code == SP_REFUSE_RANGE:
        raise Error("ValueError: spatial_neighbors: delaunay=True evaluates its predicates exactly on the "
                    "coordinates as given, which needs their largest magnitude within 2^60 of the finest "
                    "binary digit of their smallest nonzero one; these span 2^"
                    + String(xn_i32_word(info_at, 4)) + ". Round the coordinates (for example to a pixel "
                    "or micron grid) first")
    if code == SP_REFUSE_COPLANAR:
        raise Error("ValueError: spatial_neighbors: delaunay=True with three coordinate columns needs points "
                    "that span three dimensions; these all lie on one plane (or one line), as point "
                    + String(xn_i32_word(info_at, 4)) + "'s star found, and have no tetrahedral Delaunay "
                    "graph. Pass two coordinates in their plane for the planar Delaunay graph")
    return xn_i32_word(info_at, 2)


def planar_delaunay_room(n: Int) -> Int:
    """The neighbours that `planar_delaunay_run` may write for n points: a planar graph's edges, each from both ends."""
    return max(6 * n, 2)


def planar_delaunay_run(driver: XnDriver, coords: Int, n: Int, starts: Int, neighbors: Int) raises -> Int:
    """Lane w779: the Delaunay graph of n distinct points of the plane from and to the column's own memory (a GPU's, on a GPU
    column; x_neighbors/spatial_par.mojo `SpatialRequest.lent`), so nothing of the size of the data crosses to the host.
    `coords` addresses n x 2 whole numbers of at most 2^48 (inside the exact predicates' range) in two float32 words each, all
    the high ones (the number over 2^24), then all the low ones (lane w834), `starts` n + 1
    int32 and `neighbors` `planar_delaunay_room(n)` of them, ascending in each row; how many were written."""
    var info = xn_scratch_i32(SP_INFO_WORDS)
    var info_at = Int(info.unsafe_ptr())
    _ = xn_request_run(driver, XnOpRequest("spatial_graph",
        [coords, starts, neighbors, 0, 0, 0, 0, info_at],
        [n, SP_SOURCE_DELAUNAY, 1, 0, 0, SP_TRANSFORM_NONE, planar_delaunay_room(n), 2, 0, 1, 1],
        [0.0, 0.0, 0.0, -1.0]))
    var written = xn_i32_word(info_at, 0)
    var refused = xn_i32_word(info_at, 2) != 0 or xn_i32_word(info_at, 3) != 0
    _ = info^
    if refused:
        raise Error("RuntimeError: the planar Delaunay graph takes distinct points on a grid of 2^48 steps")
    return written
