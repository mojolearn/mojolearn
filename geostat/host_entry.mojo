# SPDX-License-Identifier: Apache-2.0
"""THE GEOSTAT FUNCTIONS' TYPED ENTRY (lane P3-F6B FN-BAYESCHEM, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4, the
"Ed" families: a host typed entry over the family's RUN): `vario_estimate` and `standard_bins` (GSTools' names),
called by the generic C function call (core/function_call.mojo) and by every generated adapter. Python-free: it
holds the sequence the door holds between its UNPACK and its PACK (bindings/geostat_door.mojo `geo_vario`,
`geo_standard_bins`, `_bins`, `_pos_rows`) and CALLS the family's own bodies (geostat/door_run.mojo's checks and
words, geostat/run.mojo's requests and `run_host`; the device column's typed table geostat/native_entry.mojo
`geostat_native_v1`), never a copy. The door keeps its own sequence until the Python pass, which switches it here.
The estimator members (VariogramModel and the kriging classes) are lane N-GEO's (geostat/geostat_member.mojo).

ONE ENTRY, BOTH COLUMNS: the request names the column's device entry by address (GEOSTAT_FN_DEVICE_SLOT, the route
row's companion on a GPU column: core/function_rows_f6b.mojo); 0 (the CPU column) runs `run_host` on the host cores.
Both read the same request words and write the same words (bits as the door's on the same column).

THE REQUEST (descriptor; every address borrowed for the call):
  addresses (GEOSTAT_FN_ADDRESSES):
    0 pos: d x n float32 (GSTools' (dim, n_points); the core cast it once)
    1 field: f float32            2 bin_edges: e float32 (0: None)
    3 direction: g x h float32 (0: None)     4 angles: a float32 (0: None)
    5 vario_estimate's bin_center (b float32) / standard_bins' edges (e float32)
    6 gamma: r x b float32        7 counts: r x b int64 (0: return_counts False)
    8 the column's device entry: the address of a `NativeDescriptorCall` (0: the host cores)
    9 the size words (GEOSTAT_FN_SIZE_OP only): one Int64 per shape symbol of the function, in its schema's order
  ints (GEOSTAT_FN_INTS): 0 d, 1 n, 2 f, 3 e, 4 g, 5 h, 6 a (the arrays' extents, -1 / 0 for an absent array),
    7 estimator (1 cressie, 0 matheron), 8 return_counts (0 / 1), 9 bin_no (GEOSTAT_FN_NONE: None),
    10 b (the bins), 11 r (the direction groups; 1 isotropic)
  floats (GEOSTAT_FN_FLOATS): 0 angles_tol, 1 bandwidth given (0 / 1), 2 bandwidth, 3 no_data, 4 max_dist given
    (0 / 1), 5 max_dist
THE SIZE CALL (SHARED NEED S-SIZE): operation + GEOSTAT_FN_SIZE_OP decides the symbols the inputs do not give, from
the extents and the packed words only (no element is read): vario_estimate's b (e - 1 with bin_edges, else GSTools'
Sturges bins of n, geostat/run.mojo `standard_bin_count`) and r (the angles' count, else the direction rows, else 1);
standard_bins' e (bin_no + 1, else Sturges(n) + 1).
THE RESULT word: 0. A refusal is the door's text.
Module state: none (a second binary compiling this file holds nothing).
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_finite_scan import host_all_finite_f32_strided
from geostat.native_abi import GEOSTAT_OP_DEVICE_RUN
from geostat.run import Words, VarioRequest, BinsRequest, run_host
from geostat.door_run import (
    geo_refuse_if, geo_f32, geo_words, geo_store_words, geo_pos_rows, geo_bins_check_max_dist, geo_bins_check_bin_no,
    geo_bins_need_pos, geo_bin_count, geo_bins_points, geo_vario_check_no_data, geo_vario_check_points,
    geo_vario_check_field, geo_vario_check_edges, geo_vario_check_angles_dim, geo_vario_dirs_from_angles,
    geo_vario_direction_count, geo_vario_direction_width, geo_vario_dirs_normalised, geo_vario_check_tol,
    geo_vario_cos_tol, geo_vario_bandwidth2, geo_bin_centers,
)

comptime GEOSTAT_FN_ABI = "mojolearn.geostat.functions.v1"
comptime GEOSTAT_FN_VARIO = 0
comptime GEOSTAT_FN_STANDARD_BINS = 1
comptime GEOSTAT_FN_OPERATION_COUNT = 2
comptime GEOSTAT_FN_ADDRESSES = 10
comptime GEOSTAT_FN_INTS = 12
comptime GEOSTAT_FN_FLOATS = 6
comptime GEOSTAT_FN_DEVICE_SLOT = 8
comptime GEOSTAT_FN_SIZES_SLOT = 9
#: SHARED NEED S-SIZE (p3-f6b-RESULT.md): `operation + GEOSTAT_FN_SIZE_OP` is the size call; equal to
#: core/function_call.mojo FUNCTION_SIZE_OPERATION once the shared need lands.
comptime GEOSTAT_FN_SIZE_OP = 16777216
#: bin_no's None (the schema packs it as the int's "none")
comptime GEOSTAT_FN_NONE = -9223372036854775808
#: the size words' order (the schema's dims): vario_estimate d n f e g h a b r; standard_bins d n e
comptime _VARIO_E = 3
comptime _VARIO_G = 4
comptime _VARIO_A = 6
comptime _VARIO_B = 7
comptime _VARIO_R = 8
comptime _VARIO_N = 1
comptime _BINS_N = 1
comptime _BINS_E = 2

#: The operation list GEN reads (code, public name, the parameter the float words carry).
comptime GEOSTAT_FN_OPERATIONS = "0 vario_estimate angles_tol;1 standard_bins max_dist"

comptime _API = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _run(device: Int, words: Words) raises:
    """RUN of a request on this library's column (the door's `_run`): `run_host` on the host cores when no device
    entry is named, else operation GEOSTAT_OP_DEVICE_RUN of the column's device entry over the same words."""
    if device == 0:
        run_host(words.address(), words.count())
        return
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=device)[0]
    _ = native_descriptor_call(call, GEOSTAT_OP_DEVICE_RUN, [words.address()], [words.count()], List[Float64]())
    _ = words.count()  # read in place by the device entry above


def _finite(address: Int, count: Int, name: String) raises:
    """The door's `admit_family(..., finite=True)` refusal of a non-finite input, in its words
    (bindings/admitted_family_door.mojo:259): one scan over the cast words."""
    if count > 0 and not host_all_finite_f32_strided(address, count * 4, 4, 1, count):
        # lane AUDIT-W2-CORE: the refusal carries Python's exception class word (the door's ValueError)
        raise Error("ValueError: Input " + name + " contains NaN or infinity")


def _pos(a: _API, q: _API) raises -> List[Float32]:
    """GSTools' `pos` (d x n float32 words) as n x d row-major words, refused when not finite (the door's
    `_pos_rows`)."""
    var d = q[0]
    var n = q[1]
    _finite(a[0], n * d, "pos")
    return geo_pos_rows(a[0], n, d)


def _bins(device: Int, rows: List[Float32], n: Int, d: Int, bin_no: Int, max_dist: Float32, dst: Int) raises -> Int:
    """GSTools' `standard_bins` as the door's `_bins` (bindings/geostat_door.mojo:215-229): bin_no + 1 edges from 0
    to max_dist into `dst`; the bin count it used."""
    var nb = geo_bin_count(bin_no, n)
    var req = BinsRequest(geo_bins_points(n, max_dist), d, Int(rows.unsafe_ptr()), nb, max_dist, dst)
    var words = req.write()
    _run(device, words)
    _ = words^
    _ = len(rows)
    return nb


def _sizes(op: Int, a: _API, q: _API) raises:
    """THE SIZE CALL (module note): the symbols this entry decides, into the size words at address 9."""
    if not a[GEOSTAT_FN_SIZES_SLOT]:
        raise Error("RuntimeError: geostat function entry: the size call names no size words")
    var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[GEOSTAT_FN_SIZES_SLOT])
    if op == GEOSTAT_FN_VARIO:
        var n = max(Int(s[_VARIO_N]), 0)
        var e = Int(s[_VARIO_E])
        s[_VARIO_B] = Int64(max(e - 1, 0)) if e >= 0 else Int64(geo_bin_count(-1, n))
        var groups = 1
        if Int(s[_VARIO_A]) >= 0:
            groups = Int(s[_VARIO_A])
        elif Int(s[_VARIO_G]) >= 0:
            groups = geo_vario_direction_count(2, Int(s[_VARIO_G]))
        s[_VARIO_R] = Int64(groups)
        return
    var bin_no = -1 if q[9] == GEOSTAT_FN_NONE else q[9]
    s[_BINS_E] = Int64(max(geo_bin_count(bin_no, max(Int(s[_BINS_N]), 0)) + 1, 1))


def _vario(a: _API, q: _API, f: _F64P) raises:
    """vario_estimate in the door's order (bindings/geostat_door.mojo:262-344): the value checks the schema leaves to
    RUN, the points, the field, the edges (GSTools' standard bins when none), the directions, the tolerances, the
    request on the column, the bin centres."""
    var who = String("vario_estimate")
    var device = a[GEOSTAT_FN_DEVICE_SLOT]
    geo_vario_check_no_data(f[3], who)
    var d = q[0]
    var n = q[1]
    var rows = _pos(a, q)
    geo_vario_check_points(n, who)
    _finite(a[1], q[2], "field")
    geo_vario_check_field(q[2], n, who)
    var edges = List[Float32]()
    if a[2] == 0:
        var nb0 = geo_bin_count(-1, n)
        edges = List[Float32](length=nb0 + 1, fill=Float32(0.0))
        _ = _bins(device, rows, n, d, -1, Float32(-1.0), Int(edges.unsafe_ptr()))
    else:
        _finite(a[2], q[3], "bin_edges")
        edges = geo_words(a[2], q[3])
    var nb = geo_vario_check_edges(edges, who)
    geo_refuse_if(a[3] != 0 and a[4] != 0, who, "give direction or angles, not both")
    var iso = 1
    var groups = 1
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    if a[4] != 0:
        geo_vario_check_angles_dim(d, who)
        _finite(a[4], q[6], "angles")
        iso = 0
        groups = q[6]
        dirs = geo_vario_dirs_from_angles(a[4], q[6])
    elif a[3] != 0:
        _finite(a[3], q[4] * q[5], "direction")
        var nd = geo_vario_direction_count(2, q[4])
        var dw = geo_vario_direction_width(2, q[4], q[5])
        iso = 0
        groups = nd
        dirs = geo_vario_dirs_normalised(a[3], nd, dw, d, who)
    var tol = geo_f32(f[0])
    geo_vario_check_tol(tol, who)
    var bw2 = Float32(0.0)
    var use_bw = 0
    if f[1] != 0.0:
        bw2 = geo_vario_bandwidth2(geo_f32(f[2]), who)
        use_bw = 1
    # the outputs were sized by the size call: they must hold what the request writes
    if q[10] != nb or q[11] != groups or not a[5] or not a[6]:
        raise Error("RuntimeError: geostat function entry: the outputs are sized " + String(q[11]) + " x "
                    + String(q[10]) + ", the request writes " + String(groups) + " x " + String(nb))
    var cells = groups * nb
    var mean_h = List[Float32](length=max(cells, 1), fill=Float32(0.0))
    var own_counts = List[Int64]()
    var counts = a[7]
    if counts == 0:
        # return_counts False: the request still counts the pairs (the door's `counts` array, not returned)
        own_counts = List[Int64](length=max(cells, 1), fill=Int64(0))
        counts = Int(own_counts.unsafe_ptr())
    var req = VarioRequest(n, d, Int(rows.unsafe_ptr()), a[1], nb, Int(edges.unsafe_ptr()), groups, iso,
                           Int(dirs.unsafe_ptr()), geo_vario_cos_tol(tol), bw2, use_bw, q[7], a[6],
                           Int(mean_h.unsafe_ptr()), counts)
    var words = req.write()
    _run(device, words)
    _ = words^
    _ = len(rows)
    _ = len(dirs)
    _ = len(mean_h)  # the request names mean_h's words; the run writes them
    _ = len(own_counts)
    geo_store_words(a[5], geo_bin_centers(edges, nb), nb)
    _ = len(edges)


def _standard_bins(a: _API, q: _API, f: _F64P) raises:
    """standard_bins in the door's order (bindings/geostat_door.mojo:232-259; latlon, mesh_type and field_shape are
    the schema's refusals): max_dist, bin_no, the points when they are needed, the request on the column."""
    var who = String("standard_bins")
    var md = Float32(-1.0)
    if f[4] != 0.0:
        md = geo_f32(f[5])
        geo_bins_check_max_dist(md, who)
    var nb = -1
    if q[9] != GEOSTAT_FN_NONE:
        nb = q[9]
        geo_bins_check_bin_no(nb, who)
    var n = 0
    var d = 0
    var rows = List[Float32]()
    if geo_bins_need_pos(md, nb):
        geo_refuse_if(a[0] == 0, who, "pos is needed unless max_dist and bin_no are both given")
        d = q[0]
        n = q[1]
        rows = _pos(a, q)
    if q[10] != geo_bin_count(nb, n) + 1 or not a[5]:
        raise Error("RuntimeError: geostat function entry: the edges are sized " + String(q[10]) + ", the request "
                    + "writes " + String(geo_bin_count(nb, n) + 1))
    _ = _bins(a[GEOSTAT_FN_DEVICE_SLOT], rows, n, d, nb, md, a[5])
    _ = len(rows)


def geostat_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                  result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != GEOSTAT_FN_ADDRESSES or np != GEOSTAT_FN_INTS or nf != GEOSTAT_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: geostat function entry: the request layout differs")
        var a = _API(unsafe_from_address=aa)
        var q = _API(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var op = operation
        var sizing = op >= GEOSTAT_FN_SIZE_OP
        if sizing:
            op -= GEOSTAT_FN_SIZE_OP
        if op < 0 or op >= GEOSTAT_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown geostat function " + String(op))
        if sizing:
            _sizes(op, a, q)
        elif op == GEOSTAT_FN_VARIO:
            _vario(a, q, f)
        else:
            _standard_bins(a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
