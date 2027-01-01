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
    7 estimator (1 cressie, 0 matheron) / standard_bins' dim, 8 return_counts (0 / 1), 9 bin_no (GEOSTAT_FN_NONE: None),
    10 b (the bins), 11 r (the direction groups; 1 isotropic), 12 pos' and 13 field's dtype word (float32,
    core/device_write.mojo DEVICE_ARRAY_BIT where it is lent on the device: lane w923. Such a call's answers without an
    address are device fields of the RESULT this entry mints), 14 bin_edges', 15 direction's and 16 angles' dtype word
  floats (GEOSTAT_FN_FLOATS): 0 angles_tol, 1 bandwidth given (0 / 1), 2 bandwidth, 3 no_data, 4 max_dist given
    (0 / 1), 5 max_dist, 6 mean (a constant added to a field is in no difference: not read), 7 trend (0: none),
    8 geo_scale, the unit of a latlon call's edges and centres: radians times it (GSTools' KM_SCALE, DEGREE_SCALE); read with latlon alone
THE POINTS (lane w1379; geostat/vario_prepare.mojo), for a call that asks for one of these, tested once a call: address 10 mask (k float32, one a
point, not 0: left out); standard_bins' address 1 field_shape (float64); ints 17 k, 18 field_shape given and 25 its count, 19 sampling_size
(GEOSTAT_FN_NONE: every point), 20 its seed, 21 latlon, 22 mesh_type (1 structured), 23 normalizer (VARIO_*), 24 fit_normalizer, 26 mask's dtype
word. Such a call's points are made where its column runs: on the host cores' side in lists, on the device by geostat/vario_prepare_lent.mojo (a
host array sent there once, a lent one read where it lies), by the same steps in the same order; the pairs are then counted by the column's run
as for any other.
THE SIZE CALL (SHARED NEED S-SIZE): operation + GEOSTAT_FN_SIZE_OP decides the symbols the inputs do not give, from
the extents and the packed words only (no element is read): vario_estimate's b (e - 1 with bin_edges, else GSTools'
Sturges bins of n, geostat/run.mojo `standard_bin_count`) and r (the angles' count, else the direction rows, else 1);
standard_bins' e (bin_no + 1, else Sturges(n) + 1).
THE RESULT word: 0, or the handle of the RESULT of a call lent an array on the device. A refusal is the door's text.
Module state: none (a second binary compiling this file holds nothing).
"""
from std.memory import bitcast
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LentAnswers, device_view, device_words_copy, lent_marks, words_home,
)
from geostat.vario_lent import dirs_there, edges_there
from geostat.vario_prepare import (
    VARIO_LOG_NORMAL, edge_scaled, vario_angle, vario_chords, vario_kept, vario_mesh, vario_mesh_points, vario_normalized, vario_picked, vario_present,
    normal_refused, vario_sphere, vario_unmasked,
)
from geostat.vario_prepare_lent import (
    chords_there, kept_there, mesh_there, normalized_there, picked_there, present_there, scaled_there, sphere_there, unmasked_there,
)
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_finite_scan import host_all_finite_f32_strided
from core.result_store import ResultArray, result_mint
from core.session_context import sequence_ctx
from geostat.native_abi import (
    GEOSTAT_OP_DEVICE_RUN, GEO_LENT_BINS, GEO_LENT_COUNTS, GEO_LENT_DIRS, GEO_LENT_EDGES, GEO_LENT_FIELD, GEO_LENT_GAMMA,
    GEO_LENT_POS,
)
from geostat.run import Words, VarioRequest, BinsRequest, run_host
from geostat.door_run import (
    geo_refuse_if, geo_f32, geo_words, geo_store_words, geo_pos_rows, geo_bins_check_max_dist, geo_bins_check_bin_no,
    geo_bins_need_pos, geo_bin_count, geo_bins_points, geo_vario_check_no_data, geo_vario_check_points,
    geo_vario_check_field, geo_vario_check_edges, geo_vario_check_angles_dim, geo_vario_dirs_from_angles,
    geo_vario_direction_count, geo_vario_direction_width, geo_vario_dirs_normalised, geo_vario_check_tol,
    geo_vario_cos_tol, geo_vario_bandwidth2, geo_bin_centers,
)

comptime GEOSTAT_FN_ABI = "mojolearn.geostat.functions.v3"  # (2, lanes w1379 and w1398: a mask, a field's shape, ints 17 .. 25, floats 6 .. 8; 3: int 26)
comptime GEOSTAT_FN_VARIO = 0
comptime GEOSTAT_FN_STANDARD_BINS = 1
comptime GEOSTAT_FN_OPERATION_COUNT = 2
comptime GEOSTAT_FN_ADDRESSES = 11
comptime GEOSTAT_FN_INTS = 27
#: lane w1379: what a call may ask of its points (module note THE POINTS)
comptime _MASK = 10
comptime _SHAPE = 1       # standard_bins' field_shape
comptime _MASK_COUNT = 17
comptime _SHAPE_GIVEN = 18
comptime _SAMPLE_SIZE = 19
comptime _SAMPLE_SEED = 20
comptime _LATLON = 21
comptime _STRUCTURED = 22
comptime _NORMALIZER = 23
comptime _FIT = 24
comptime _SHAPE_COUNT = 25
comptime _MASK_DTYPE = 26
comptime _F_TREND = 7
comptime _F_SCALE = 8
comptime _POS_DTYPE = 12
comptime _FIELD_DTYPE = 13
comptime _EDGES_DTYPE = 14
comptime _DIRECTION_DTYPE = 15
comptime _ANGLES_DTYPE = 16
comptime GEOSTAT_FN_FLOATS = 9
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
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=device)[unsafe_offset=0]
    _ = native_descriptor_call(call, GEOSTAT_OP_DEVICE_RUN, [words.address()], [words.count()], List[Float64]())
    _ = words.count()  # read in place by the device entry above


def _finite(address: Int, count: Int, name: String, there: Bool = False) raises:
    """The door's `admit_family(..., finite=True)` refusal of a non-finite input, in its words
    (bindings/admitted_family_door.mojo:259): one scan over the cast words, or (`there`) one launch over an array lent on
    the device."""
    var finite = True
    if there:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            finite = (lent_marks(sequence_ctx(), address, count) & (LENT_NAN | LENT_INFINITE)) == 0
    elif count > 0:
        finite = host_all_finite_f32_strided(address, count * 4, 4, 1, count)
    if not finite:
        # lane AUDIT-W2-CORE: the refusal carries Python's exception class word (the door's ValueError)
        raise Error("ValueError: Input " + name + " contains NaN or infinity")


struct _Points(Movable):
    """GSTools' `pos` of one call: its n x d rows on the host, or the (d, n) words lent on the device, which the device
    run lays out itself (geostat/device.mojo `_points`)."""
    var rows: List[Float32]
    var lent: Int

    def __init__(out self):
        self.rows = List[Float32]()
        self.lent = 0

    def address(self) -> Int:
        return self.lent if self.lent != 0 else Int(self.rows.unsafe_ptr())

    def bit(self) -> Int:
        """The request's lent word of the points."""
        return GEO_LENT_POS if self.lent != 0 else 0


def _pos(a: _API, q: _API) raises -> _Points:
    """GSTools' `pos` (d x n float32 words) as n x d row-major words, refused when not finite (the door's
    `_pos_rows`)."""
    var d = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    var there = on_device(q[unsafe_offset=_POS_DTYPE])
    var points = _Points()
    _finite(a[unsafe_offset=0], n * d, "pos", there)
    if there:
        points.lent = a[unsafe_offset=0]
    else:
        points.rows = geo_pos_rows(a[unsafe_offset=0], n, d)
    return points^


def _lent_word(mut words: Words, lent: Int):
    """The request's last word, for a call that was lent an array; a request without one names host addresses only."""
    if lent != 0:
        words.put(lent)


def _bins(device: Int, points: _Points, n: Int, d: Int, bin_no: Int, max_dist: Float32, dst: Int,
          there: Int = 0) raises -> Int:
    """GSTools' `standard_bins` as the door's `_bins` (bindings/geostat_door.mojo:215-229): bin_no + 1 edges from 0
    to max_dist into `dst` (`there` GEO_LENT_EDGES: device memory); the bin count it used."""
    var nb = geo_bin_count(bin_no, n)
    var req = BinsRequest(geo_bins_points(n, max_dist), d, points.address(), nb, max_dist, dst)
    var words = req.write()
    _lent_word(words, points.bit() | there)
    _run(device, words)
    _ = words^
    _ = len(points.rows)
    return nb


def _asked_bins(a: _API, q: _API, f: _F64P, mut bin_no: Int, mut limit: Float32) raises:
    """What a variogram call says of its standard bins (GSTools' **std_bins): how many, -1 as GSTools counts them, and their last edge, below 0
    a third of the box's diagonal. A few compares, once a call."""
    bin_no = -1
    limit = Float32(-1.0)
    var counted = q[unsafe_offset=9] != GEOSTAT_FN_NONE
    var ended = f[unsafe_offset=4] != 0.0
    if not counted and not ended:
        return
    var who = String("vario_estimate")
    geo_refuse_if(a[unsafe_offset=2] != 0, who, "bin_no and max_dist make the bins that bin_edges gives: give the one or the other")
    if counted:
        bin_no = q[unsafe_offset=9]
        geo_bins_check_bin_no(bin_no, who)
    if ended:
        limit = geo_f32(f[unsafe_offset=5])
        geo_bins_check_max_dist(limit, who)


def _asks(a: _API, q: _API, f: _F64P) -> Bool:
    """Whether a variogram call asks something of its points (module note THE POINTS): a few compares of request words, once."""
    return (a[unsafe_offset=_MASK] != 0 or q[unsafe_offset=_SAMPLE_SIZE] != GEOSTAT_FN_NONE or q[unsafe_offset=_LATLON] != 0
            or q[unsafe_offset=_STRUCTURED] != 0 or q[unsafe_offset=_NORMALIZER] != 0 or f[unsafe_offset=_F_TREND] != 0.0
            or f[unsafe_offset=3] == f[unsafe_offset=3])


def _points_read(a: _API, q: _API, n: Int, d: Int, who: String) raises -> Int:
    """The points a call reads of its n places (an axis', when structured): what the mask keeps of them, and the sample's size at most."""
    var count = vario_mesh_points(n, d, who) if q[unsafe_offset=_STRUCTURED] != 0 else n
    if a[unsafe_offset=_MASK] != 0:
        if q[unsafe_offset=_MASK_COUNT] != count:
            raise Error("ValueError: " + who + ": mask holds " + String(q[unsafe_offset=_MASK_COUNT]) + " values for " + String(count) + " points")
        if on_device(q[unsafe_offset=_MASK_DTYPE]):
            comptime if not MEMBER_ROUTE_COLUMN_HOST:
                count = unmasked_there(a[unsafe_offset=_MASK], count)
        else:
            count = vario_unmasked(a[unsafe_offset=_MASK], count)
    if q[unsafe_offset=_SAMPLE_SIZE] != GEOSTAT_FN_NONE:
        count = min(count, q[unsafe_offset=_SAMPLE_SIZE])
    return count


def _sizes(op: Int, a: _API, q: _API, f: _F64P) raises:
    """THE SIZE CALL (module note): the symbols this entry decides, into the size words at address 9."""
    if not a[unsafe_offset=GEOSTAT_FN_SIZES_SLOT]:
        raise Error("RuntimeError: geostat function entry: the size call names no size words")
    var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=GEOSTAT_FN_SIZES_SLOT])
    if op == GEOSTAT_FN_VARIO:
        var n = max(Int(s[unsafe_offset=_VARIO_N]), 0)
        var e = Int(s[unsafe_offset=_VARIO_E])
        if e < 0 and _asks(a, q, f):
            n = _points_read(a, q, n, Int(s[unsafe_offset=0]), "vario_estimate")
        var bins = -1
        var limit = Float32(-1.0)
        _asked_bins(a, q, f, bins, limit)
        s[unsafe_offset=_VARIO_B] = Int64(max(e - 1, 0)) if e >= 0 else Int64(geo_bin_count(bins, n))
        var groups = 1
        if Int(s[unsafe_offset=_VARIO_A]) >= 0:
            groups = Int(s[unsafe_offset=_VARIO_A])
        elif Int(s[unsafe_offset=_VARIO_G]) >= 0:
            groups = geo_vario_direction_count(2, Int(s[unsafe_offset=_VARIO_G]))
        s[unsafe_offset=_VARIO_R] = Int64(groups)
        return
    var bin_no = -1 if q[unsafe_offset=9] == GEOSTAT_FN_NONE else q[unsafe_offset=9]
    var points = max(Int(s[unsafe_offset=_BINS_N]), 0)
    if bin_no < 1 and q[unsafe_offset=_STRUCTURED] != 0:
        points = vario_mesh_points(points, max(Int(s[unsafe_offset=0]), 0), "standard_bins")
    s[unsafe_offset=_BINS_E] = Int64(max(geo_bin_count(bin_no, points) + 1, 1))


def _sent(mut rooms: LentAnswers, address: Int, count: Int) raises -> Int:
    """`count` host float32 of a call lent another array, sent to the device once: their address there, a room of
    `rooms`. Waits."""
    var at = rooms.room(count)
    if count < 1:
        return at
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var to = device_view[DType.float32](ctx, at, count)
        ctx.enqueue_copy(dst_buf=to, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address))
        ctx.synchronize()
        _ = to^  # a view of the room, written by the copy above
    return at


def _vario(a: _API, q: _API, f: _F64P, middles: Int = 0) raises -> Int:
    """vario_estimate in the door's order (bindings/geostat_door.mojo:262-344): the value checks the schema leaves to
    RUN, the points, the field, the edges (GSTools' standard bins when none), the directions, the tolerances, the
    request on the column, the bin centres (`middles`: those at this device address, for edges that are not the caller's
    own). Answers the RESULT word (0, or the RESULT of a call given an array on the device: every array of it stays
    there; geostat/vario_lent.mojo)."""
    var who = String("vario_estimate")
    var device = a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT]
    geo_vario_check_no_data(f[unsafe_offset=3], who)
    var d = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    var rows = _pos(a, q)
    geo_vario_check_points(n, who)
    var field_there = on_device(q[unsafe_offset=_FIELD_DTYPE])
    var lent = rows.bit() | (GEO_LENT_FIELD if field_there else 0)
    _finite(a[unsafe_offset=1], q[unsafe_offset=2], "field", field_there)
    geo_vario_check_field(q[unsafe_offset=2], n, who)
    var edges_lent = a[unsafe_offset=2] != 0 and on_device(q[unsafe_offset=_EDGES_DTYPE])
    var angles_lent = a[unsafe_offset=4] != 0 and on_device(q[unsafe_offset=_ANGLES_DTYPE])
    var dirs_lent = a[unsafe_offset=3] != 0 and on_device(q[unsafe_offset=_DIRECTION_DTYPE])
    var any_there = lent != 0 or edges_lent or angles_lent or dirs_lent
    var rooms = LentAnswers(True)  # (the edges, the centres and the directions a lent call makes there; nothing for a host one)
    var edges = List[Float32]()
    var edges_at = 0
    var centers_at = 0  # the bin centres on the device
    var nb: Int
    var bin_no = -1
    var limit = Float32(-1.0)
    _asked_bins(a, q, f, bin_no, limit)
    if any_there:
        # an array lent on the device: the edges and their centres stay there too, one word home says whether they rise
        var count = geo_bin_count(bin_no, n) + 1 if a[unsafe_offset=2] == 0 else q[unsafe_offset=3]
        if a[unsafe_offset=2] == 0:
            edges_at = rooms.room(count)
            _ = _bins(device, rows, n, d, bin_no, limit, edges_at, GEO_LENT_EDGES)
        elif edges_lent:
            edges_at = a[unsafe_offset=2]
            _finite(edges_at, count, "bin_edges", True)
        else:
            _finite(a[unsafe_offset=2], count, "bin_edges")
            edges_at = _sent(rooms, a[unsafe_offset=2], count)
        nb = count - 1
        geo_refuse_if(nb < 1, who, "bin_edges must hold at least two edges")
        centers_at = rooms.room(nb)
        geo_refuse_if(not edges_there(edges_at, nb, centers_at), who, "bin_edges must be strictly increasing")
        if middles != 0:
            centers_at = middles
        lent |= GEO_LENT_BINS
    else:
        if a[unsafe_offset=2] == 0:
            var nb0 = geo_bin_count(bin_no, n)
            edges = List[Float32](length=nb0 + 1, fill=Float32(0.0))
            _ = _bins(device, rows, n, d, bin_no, limit, Int(edges.unsafe_ptr()))
        else:
            _finite(a[unsafe_offset=2], q[unsafe_offset=3], "bin_edges")
            edges = geo_words(a[unsafe_offset=2], q[unsafe_offset=3])
        nb = geo_vario_check_edges(edges, who)
        edges_at = Int(edges.unsafe_ptr())
    geo_refuse_if(a[unsafe_offset=3] != 0 and a[unsafe_offset=4] != 0, who, "give direction or angles, not both")
    var iso = 1
    var groups = 1
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    var dirs_at = 0  # the unit directions made on the device
    if a[unsafe_offset=4] != 0:
        geo_vario_check_angles_dim(d, who)
        _finite(a[unsafe_offset=4], q[unsafe_offset=6], "angles", angles_lent)
        iso = 0
        groups = q[unsafe_offset=6]
        if angles_lent and groups > 0:
            dirs_at = rooms.room(2 * groups)
            _ = dirs_there(a[unsafe_offset=4], groups, 2, True, dirs_at)
        else:
            dirs = geo_vario_dirs_from_angles(a[unsafe_offset=4], q[unsafe_offset=6])
    elif a[unsafe_offset=3] != 0:
        _finite(a[unsafe_offset=3], q[unsafe_offset=4] * q[unsafe_offset=5], "direction", dirs_lent)
        var nd = geo_vario_direction_count(2, q[unsafe_offset=4])
        var dw = geo_vario_direction_width(2, q[unsafe_offset=4], q[unsafe_offset=5])
        iso = 0
        groups = nd
        if dirs_lent and nd > 0:
            geo_refuse_if(dw != d, who, "each direction must have " + String(d) + " components")
            dirs_at = rooms.room(nd * d)
            geo_refuse_if(not dirs_there(a[unsafe_offset=3], nd, d, False, dirs_at), who, "a direction vector must not be zero")
        else:
            dirs = geo_vario_dirs_normalised(a[unsafe_offset=3], nd, dw, d, who)
    if dirs_at != 0:
        lent |= GEO_LENT_DIRS
    else:
        dirs_at = Int(dirs.unsafe_ptr())
    var tol = geo_f32(f[unsafe_offset=0])
    geo_vario_check_tol(tol, who)
    var bw2 = Float32(0.0)
    var use_bw = 0
    if f[unsafe_offset=1] != 0.0:
        bw2 = geo_vario_bandwidth2(geo_f32(f[unsafe_offset=2]), who)
        use_bw = 1
    # the outputs were sized by the size call: they must hold what the request writes
    if q[unsafe_offset=10] != nb or q[unsafe_offset=11] != groups or (lent == 0 and (not a[unsafe_offset=5] or not a[unsafe_offset=6])):
        raise Error("RuntimeError: geostat function entry: the outputs are sized " + String(q[unsafe_offset=11]) + " x "
                    + String(q[unsafe_offset=10]) + ", the request writes " + String(groups) + " x " + String(nb))
    var cells = groups * nb
    # an answer the core gave no address, of a call lent an array, is this entry's own field (core/function_call.mojo)
    var fields = List[ResultArray]()
    var answers = LentAnswers(lent != 0)
    var centers = a[unsafe_offset=5]
    if any_there and centers == 0:
        var to = answers.make(String("bin_center"), MEMBER_F32, List[Int](length=1, fill=nb), 4 * nb, len(fields))
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_words_copy(sequence_ctx(), to, centers_at, nb)
    var gamma = a[unsafe_offset=6]
    if gamma == 0:
        gamma = answers.make(String("gamma"), MEMBER_F32, [groups, nb], 4 * cells, len(fields))
        lent |= GEO_LENT_GAMMA
    var mean_h = List[Float32]()
    var mean_at = 0
    var own_counts = List[Int64]()
    var counts = a[unsafe_offset=7]
    if counts == 0 and lent != 0 and q[unsafe_offset=8] == 1:
        counts = answers.make(String("counts"), MEMBER_I64, [groups, nb], 8 * cells, len(fields))
        lent |= GEO_LENT_COUNTS
    if device == 0:
        # the host run writes every word it is given an address for; the device run skips an address of 0
        mean_h = List[Float32](length=max(cells, 1), fill=Float32(0.0))
        mean_at = Int(mean_h.unsafe_ptr())
        if counts == 0:
            # return_counts False: the request still counts the pairs (the door's `counts` array, not returned)
            own_counts = List[Int64](length=max(cells, 1), fill=Int64(0))
            counts = Int(own_counts.unsafe_ptr())
    var req = VarioRequest(n, d, rows.address(), a[unsafe_offset=1], nb, edges_at, groups, iso, dirs_at,
                           geo_vario_cos_tol(tol), bw2, use_bw, q[unsafe_offset=7], gamma, mean_at, counts)
    var words = req.write()
    _lent_word(words, lent)
    _run(device, words)
    _ = words^
    _ = len(rows.rows)
    _ = len(dirs)
    _ = len(mean_h)  # the request names mean_h's words; the run writes them
    _ = len(own_counts)
    if not any_there:
        geo_store_words(centers, geo_bin_centers(edges, nb), nb)
    elif centers != 0:  # (the caller's own host array)
        geo_store_words(centers, words_home(centers_at, nb), nb)
    _ = len(edges)
    _ = rooms^
    answers.give_into(fields)
    return result_mint(-1, fields^) if len(fields) > 0 else 0


def _dim_fits(a: _API, q: _API) raises:
    """Lane w1379: standard_bins' dim was accepted and ignored. Its default 2 stands for "as pos says" (GSTools' default)."""
    # a request without the word holds 0 (the schema's least dim is 1)
    var dim = q[unsafe_offset=7]
    if dim != 2 and dim != 0 and a[unsafe_offset=0] != 0 and dim != q[unsafe_offset=0]:
        raise Error("ValueError: standard_bins: dim is " + String(dim) + ", and pos has " + String(q[unsafe_offset=0])
                    + " rows, one a dimension")


def _standard_bins(a: _API, q: _API, f: _F64P) raises -> Int:
    """standard_bins in the door's order (bindings/geostat_door.mojo:232-259; latlon, mesh_type and field_shape are
    `_bins_asked`'s): max_dist, bin_no, the points when they are needed, the request on the column. Answers the
    RESULT word (0, or the RESULT of a call given its points on the device: the edges stay there)."""
    var who = String("standard_bins")
    var md = Float32(-1.0)
    if f[unsafe_offset=4] != 0.0:
        md = geo_f32(f[unsafe_offset=5])
        geo_bins_check_max_dist(md, who)
    var nb = -1
    if q[unsafe_offset=9] != GEOSTAT_FN_NONE:
        nb = q[unsafe_offset=9]
        geo_bins_check_bin_no(nb, who)
    var n = 0
    var d = 0
    var rows = _Points()
    if geo_bins_need_pos(md, nb):
        geo_refuse_if(a[unsafe_offset=0] == 0, who, "pos is needed unless max_dist and bin_no are both given")
        d = q[unsafe_offset=0]
        n = q[unsafe_offset=1]
        rows = _pos(a, q)
    _dim_fits(a, q)
    var there = on_device(q[unsafe_offset=_POS_DTYPE]) and a[unsafe_offset=5] == 0
    if q[unsafe_offset=10] != geo_bin_count(nb, n) + 1 or (not a[unsafe_offset=5] and not there):
        raise Error("RuntimeError: geostat function entry: the edges are sized " + String(q[unsafe_offset=10]) + ", the request "
                    + "writes " + String(geo_bin_count(nb, n) + 1))
    if not there:
        _ = _bins(a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT], rows, n, d, nb, md, a[unsafe_offset=5])
        return 0
    var fields = List[ResultArray]()
    var answers = LentAnswers(True)
    var edges = answers.make(String("edges"), MEMBER_F32, List[Int](length=1, fill=q[unsafe_offset=10]), 4 * q[unsafe_offset=10], 0)
    _ = _bins(a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT], rows, n, d, nb, md, edges, GEO_LENT_EDGES)
    answers.give_into(fields)
    return result_mint(-1, fields^)


def _there(mut rooms: LentAnswers, address: Int, count: Int, dtype: Int) raises -> Int:
    """The device address of `count` float32 words of the caller's: where they are lent, or a host array sent there once."""
    return address if on_device(dtype) else _sent(rooms, address, count)


def _standard_edges_there(device: Int, pos_at: Int, n: Int, d: Int, bin_no: Int, latlon: Bool, scale: Float32, dst: Int,
                          there: Int) raises:
    """`_standard_edges` of (d, n) points at device `pos_at`, times geo_scale, into the edges at `dst` (`there` GEO_LENT_EDGES: device
    memory). One word, the last edge, comes home where the edges are angles."""
    var nb = geo_bin_count(bin_no, n)
    var points = _Points()
    points.lent = pos_at
    _ = _bins(device, points, n, d, nb, Float32(-1.0), dst, there)
    if latlon:
        var last = dst + 4 * nb
        var chord = words_home(last, 1)[0] if there != 0 else geo_words(last, 1)[0]
        if chord > Float32(0):
            _ = _bins(device, points, n, d, nb, vario_angle(chord), dst, there)
    if scale != Float32(1):
        if there != 0:
            scaled_there(dst, nb + 1, scale)
        else:
            var edges = geo_words(dst, nb + 1)
            _times(edges, scale)
            geo_store_words(dst, edges, nb + 1)


def _vario_asked_there(a: _API, q: _API, f: _F64P, count: Int, scale: Float32) raises -> Int:
    """`_vario_asked` past its checks, on the device: the same steps in the same order, each array of them in a room of the call's own
    (geostat/vario_prepare_lent.mojo); then `_vario` over the arrays made there, whose answers stay or come home as any lent call's."""
    var who = String("vario_estimate")
    var device = a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT]
    var d = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    var latlon = q[unsafe_offset=_LATLON] != 0
    var kind = q[unsafe_offset=_NORMALIZER]
    var rooms = LentAnswers(True)
    var pos_at = _there(rooms, a[unsafe_offset=0], d * n, q[unsafe_offset=_POS_DTYPE])
    if q[unsafe_offset=_STRUCTURED] != 0:
        var points = vario_mesh_points(n, d, who)
        var mesh_at = rooms.room(d * points)
        mesh_there(pos_at, n, d, points, mesh_at)
        pos_at = mesh_at
        n = points
    geo_vario_check_field(q[unsafe_offset=2], n, who)
    var field_at = _there(rooms, a[unsafe_offset=1], n, q[unsafe_offset=_FIELD_DTYPE])
    if count != n:
        var size = -1 if q[unsafe_offset=_SAMPLE_SIZE] == GEOSTAT_FN_NONE else q[unsafe_offset=_SAMPLE_SIZE]
        var mask_at = 0
        var left = n
        if a[unsafe_offset=_MASK] != 0:
            mask_at = _there(rooms, a[unsafe_offset=_MASK], n, q[unsafe_offset=_MASK_DTYPE])
            left = count if size < 0 else unmasked_there(mask_at, n)
        var kept = kept_there(mask_at, n, left, size, q[unsafe_offset=_SAMPLE_SEED])
        var pos_kept = rooms.room(d * count)
        var field_kept = rooms.room(count)
        picked_there(kept, pos_at, field_at, d, count, pos_kept, field_kept)
        pos_at = pos_kept
        field_at = field_kept
        n = count
    geo_vario_check_points(n, who)
    if latlon:
        var sphere_at = rooms.room(3 * n)
        sphere_there(pos_at, n, sphere_at)
        pos_at = sphere_at
        d = 3
    _finite(pos_at, n * d, "pos", True)
    var edges_at: Int
    var edge_count: Int
    if a[unsafe_offset=2] == 0:
        var bin_no = -1
        var limit = Float32(-1.0)
        _asked_bins(a, q, f, bin_no, limit)
        edge_count = geo_bin_count(bin_no, n) + 1
        edges_at = rooms.room(edge_count)
        if limit >= Float32(0):  # (in the edges' own unit already)
            _ = _bins(device, _Points(), 0, 0, edge_count - 1, limit, edges_at, GEO_LENT_EDGES)
        else:
            _standard_edges_there(device, pos_at, n, d, bin_no, latlon, scale, edges_at, GEO_LENT_EDGES)
    else:
        edge_count = q[unsafe_offset=3]
        edges_at = _there(rooms, a[unsafe_offset=2], edge_count, q[unsafe_offset=_EDGES_DTYPE])
    var middles = 0
    if latlon:
        # the pairs are parted by chords; the centres answered are the angles'
        geo_refuse_if(edge_count < 2, who, "bin_edges must hold at least two edges")
        middles = rooms.room(edge_count - 1)
        geo_refuse_if(not edges_there(edges_at, edge_count - 1, middles), who, "bin_edges must be strictly increasing")
        var chords_at = rooms.room(edge_count)
        chords_there(edges_at, edge_count, Float32(1) / scale, chords_at)
        edges_at = chords_at
    if f[unsafe_offset=3] == f[unsafe_offset=3]:
        var left = 0
        var present = present_there(field_at, n, f[unsafe_offset=3], left)
        var pos_kept = rooms.room(d * left)
        var field_kept = rooms.room(left)
        picked_there(present, pos_at, field_at, d, left, pos_kept, field_kept)
        pos_at = pos_kept
        field_at = field_kept
        n = left
    if kind != 0 or f[unsafe_offset=_F_TREND] != 0.0:
        var normal_at = rooms.room(n)
        if not normalized_there(field_at, n, f[unsafe_offset=_F_TREND], kind, normal_at):
            normal_refused(who)
        field_at = normal_at
    var ints = _ints_of(q, d, n, edge_count)
    for k in range(_POS_DTYPE, _EDGES_DTYPE + 1):  # small-loop(the three arrays made here)
        ints[k] = MEMBER_F32 | DEVICE_ARRAY_BIT
    var addresses = _addresses_of(a, pos_at, field_at, edges_at)
    var floats = _floats_of(f)
    var minted = _vario(_API(unsafe_from_address=Int(addresses.unsafe_ptr())), _API(unsafe_from_address=Int(ints.unsafe_ptr())),
                        _F64P(unsafe_from_address=Int(floats.unsafe_ptr())), middles)
    _ = len(addresses) + len(ints) + len(floats)  # read through their addresses above
    _ = rooms^  # every array made here, read by the run
    return minted


def _ints_of(q: _API, d: Int, n: Int, edges: Int) -> List[Int]:
    """The request's int words over `n` points of `d` numbers and `edges` edges made for it."""
    var ints = List[Int](capacity=GEOSTAT_FN_INTS)
    for k in range(GEOSTAT_FN_INTS):  # small-loop(the request's words)
        ints.append(q[unsafe_offset=k])
    ints[0] = d
    ints[1] = n
    ints[2] = n
    ints[3] = edges
    ints[9] = GEOSTAT_FN_NONE  # (the bins are made)
    return ints^


def _addresses_of(a: _API, pos: Int, field: Int, edges: Int) -> List[Int]:
    """The request's addresses over the points, the values and the edges made for it."""
    var addresses = List[Int](capacity=GEOSTAT_FN_ADDRESSES)
    for k in range(GEOSTAT_FN_ADDRESSES):  # small-loop(the request's words)
        addresses.append(a[unsafe_offset=k])
    addresses[0] = pos
    addresses[1] = field
    addresses[2] = edges
    return addresses^


def _floats_of(f: _F64P) -> List[Float64]:
    """The request's float words, its missing value dealt with and its bins made."""
    var floats = List[Float64](capacity=GEOSTAT_FN_FLOATS)
    for k in range(GEOSTAT_FN_FLOATS):  # small-loop(the request's words)
        floats.append(f[unsafe_offset=k])
    floats[3] = bitcast[DType.float64](UInt64(0x7FF8000000000000))
    floats[4] = 0.0
    return floats^


def _standard_edges(device: Int, pos: List[Float32], n: Int, d: Int, bin_no: Int, latlon: Bool) raises -> List[Float32]:
    """GSTools' standard bins of (d, n) points, on the column; of points of the unit sphere a third of the box's diagonal as an angle."""
    var nb = geo_bin_count(bin_no, n)
    var edges = List[Float32](length=nb + 1, fill=Float32(0))
    var points = _Points()
    points.rows = geo_pos_rows(Int(pos.unsafe_ptr()), n, d)
    _ = _bins(device, points, n, d, nb, Float32(-1.0), Int(edges.unsafe_ptr()))
    if latlon and edges[nb] > Float32(0):
        _ = _bins(device, points, n, d, nb, vario_angle(edges[nb]), Int(edges.unsafe_ptr()))
    _ = len(pos)  # read through its address above
    return edges^


def _scale(f: _F64P, latlon: Bool, who: String) raises -> Float32:
    """The unit of a latlon call's edges, in radians' place; 1 of every other call, whose distances have pos' own."""
    if not latlon:
        return Float32(1)
    var scale = geo_f32(f[unsafe_offset=_F_SCALE])
    geo_refuse_if(not (scale > Float32(0)) or not (scale < Float32(3.0e38)), who, "geo_scale must be a finite number above 0")
    return scale


def _times(mut edges: List[Float32], by: Float32):
    for k in range(len(edges)):  # small-loop(the bins' edges)
        edges[k] = edge_scaled(edges[k], by)


def _vario_asked(a: _API, q: _API, f: _F64P) raises -> Int:
    """vario_estimate of a call that asks something of its points (module note THE POINTS), in GSTools' order: the mesh, the mask, the
    sample, the bins, the missing values, the trend and the normalizer; then `_vario` on what is left."""
    var who = String("vario_estimate")
    var d = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    var latlon = q[unsafe_offset=_LATLON] != 0
    var kind = q[unsafe_offset=_NORMALIZER]
    if q[unsafe_offset=_FIT] != 0 and kind > VARIO_LOG_NORMAL:
        raise Error("ValueError: vario_estimate: fit_normalizer is served for 'LogNormal', which has no number to fit; fit the normalizer's "
                    + "number first and pass the transformed field")
    geo_refuse_if(latlon and (a[unsafe_offset=3] != 0 or a[unsafe_offset=4] != 0), who,
                  "latlon=True estimates an isotropic variogram: give no direction and no angles")
    geo_refuse_if(latlon and d != 2, who, "latlon=True takes pos as latitudes and longitudes, two rows")
    var scale = _scale(f, latlon, who)
    var count = _points_read(a, q, n, d, who)  # (its checks; the points kept)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT] != 0:
            return _vario_asked_there(a, q, f, count, scale)
    var pos = geo_words(a[unsafe_offset=0], d * n)
    if q[unsafe_offset=_STRUCTURED] != 0:
        var points = vario_mesh_points(n, d, who)
        pos = vario_mesh(pos, n, d, points)
        n = points
    geo_vario_check_field(q[unsafe_offset=2], n, who)
    var field = geo_words(a[unsafe_offset=1], n)
    if count != n:
        var size = -1 if q[unsafe_offset=_SAMPLE_SIZE] == GEOSTAT_FN_NONE else q[unsafe_offset=_SAMPLE_SIZE]
        var places = vario_kept(a[unsafe_offset=_MASK], n, size, q[unsafe_offset=_SAMPLE_SEED])
        pos = vario_picked(pos, d, n, places)
        field = vario_picked(field, 1, n, places)
        n = count
    geo_vario_check_points(n, who)
    if latlon:
        pos = vario_sphere(pos, n)
        d = 3
    _finite(Int(pos.unsafe_ptr()), n * d, "pos")
    var edges: List[Float32]
    if a[unsafe_offset=2] == 0:
        var bin_no = -1
        var limit = Float32(-1.0)
        _asked_bins(a, q, f, bin_no, limit)
        if limit >= Float32(0):  # (in the edges' own unit already)
            edges = List[Float32](length=geo_bin_count(bin_no, n) + 1, fill=Float32(0))
            _ = _bins(a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT], _Points(), 0, 0, len(edges) - 1, limit, Int(edges.unsafe_ptr()))
        else:
            edges = _standard_edges(a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT], pos, n, d, bin_no, latlon)
            if scale != Float32(1):
                _times(edges, scale)
    else:
        edges = geo_words(a[unsafe_offset=2], q[unsafe_offset=3])
    var nb = geo_vario_check_edges(edges, who)
    if f[unsafe_offset=3] == f[unsafe_offset=3]:
        var present = vario_present(field, n, f[unsafe_offset=3])
        pos = vario_picked(pos, d, n, present)
        field = vario_picked(field, 1, n, present)
        n = len(present)
    if kind != 0 or f[unsafe_offset=_F_TREND] != 0.0:
        vario_normalized(field, n, f[unsafe_offset=_F_TREND], kind, who)
    var apart = vario_chords(edges, Float32(1) / scale) if latlon else edges.copy()
    # the same request over the points made here
    var ints = _ints_of(q, d, n, nb + 1)
    var addresses = _addresses_of(a, Int(pos.unsafe_ptr()), Int(field.unsafe_ptr()), Int(apart.unsafe_ptr()))
    var floats = _floats_of(f)
    _ = _vario(_API(unsafe_from_address=Int(addresses.unsafe_ptr())), _API(unsafe_from_address=Int(ints.unsafe_ptr())),
               _F64P(unsafe_from_address=Int(floats.unsafe_ptr())))
    if latlon:
        geo_store_words(a[unsafe_offset=5], geo_bin_centers(edges, nb), nb)  # the angles' centres, not the chords'
    _ = len(addresses)
    _ = len(pos) + len(field) + len(apart) + len(ints) + len(floats)  # read through their addresses above
    return 0


def _bins_asked(a: _API, q: _API, f: _F64P) raises -> Int:
    """standard_bins with latlon, mesh_type='structured' or field_shape (module note THE POINTS)."""
    var who = String("standard_bins")
    var structured = q[unsafe_offset=_STRUCTURED] != 0
    var latlon = q[unsafe_offset=_LATLON] != 0
    var d = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    _dim_fits(a, q)
    if q[unsafe_offset=_SHAPE_GIVEN] != 0:
        geo_refuse_if(not structured, who, "field_shape belongs to mesh_type 'structured'")
        var fits = a[unsafe_offset=0] != 0 and q[unsafe_offset=_SHAPE_COUNT] == d
        if fits:
            var shape = _F64P(unsafe_from_address=a[unsafe_offset=_SHAPE])
            for k in range(d):  # small-loop(the axes)
                fits = fits and shape[unsafe_offset=k] == Float64(n)
        geo_refuse_if(not fits, who, "field_shape must be the lengths of pos' axes, " + String(d) + " times " + String(n))
    var limit = Float32(-1.0)
    if f[unsafe_offset=4] != 0.0:
        limit = geo_f32(f[unsafe_offset=5])
        geo_bins_check_max_dist(limit, who)
    var bin_no = -1
    if q[unsafe_offset=9] != GEOSTAT_FN_NONE:
        bin_no = q[unsafe_offset=9]
        geo_bins_check_bin_no(bin_no, who)
    geo_refuse_if(geo_bins_need_pos(limit, bin_no) and a[unsafe_offset=0] == 0, who, "pos is needed unless max_dist and bin_no are both given")
    geo_refuse_if(latlon and a[unsafe_offset=0] != 0 and d != 2, who, "latlon=True takes pos as latitudes and longitudes, two rows")
    var scale = _scale(f, latlon, who)
    var points = 0
    if a[unsafe_offset=0] != 0:
        points = vario_mesh_points(n, d, who) if structured else n
    var nb = geo_bin_count(bin_no, points)
    geo_refuse_if(q[unsafe_offset=10] != nb + 1, who, "the edges are sized " + String(q[unsafe_offset=10]) + ", the request writes " + String(nb + 1))
    var device = a[unsafe_offset=GEOSTAT_FN_DEVICE_SLOT]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if device != 0:
            # the points and the edges on the device; an answer without an address stays there
            var there = GEO_LENT_EDGES if a[unsafe_offset=5] == 0 else 0
            var fields = List[ResultArray]()
            var answers = LentAnswers(there != 0)
            var dst = a[unsafe_offset=5]
            if there != 0:
                dst = answers.make(String("edges"), MEMBER_F32, List[Int](length=1, fill=nb + 1), 4 * (nb + 1), 0)
            if limit >= Float32(0):
                _ = _bins(device, _Points(), 0, 0, nb, limit, dst, there)
            else:
                var rooms = LentAnswers(True)
                var pos_at = _there(rooms, a[unsafe_offset=0], d * n, q[unsafe_offset=_POS_DTYPE])
                if structured:
                    var mesh_at = rooms.room(d * points)
                    mesh_there(pos_at, n, d, points, mesh_at)
                    pos_at = mesh_at
                if latlon:
                    var sphere_at = rooms.room(3 * points)
                    sphere_there(pos_at, points, sphere_at)
                    pos_at = sphere_at
                    d = 3
                _finite(pos_at, points * d, "pos", True)
                _standard_edges_there(device, pos_at, points, d, nb, latlon, scale, dst, there)
                _ = rooms^  # the points made here, read by the run
            answers.give_into(fields)
            return result_mint(-1, fields^) if len(fields) > 0 else 0
    var edges: List[Float32]
    if limit >= Float32(0):
        edges = List[Float32](length=nb + 1, fill=Float32(0))
        _ = _bins(device, _Points(), 0, 0, nb, limit, Int(edges.unsafe_ptr()))
    else:
        var pos = geo_words(a[unsafe_offset=0], d * n)
        if structured:
            pos = vario_mesh(pos, n, d, points)
        if latlon:
            pos = vario_sphere(pos, points)
            d = 3
        _finite(Int(pos.unsafe_ptr()), points * d, "pos")
        edges = _standard_edges(device, pos, points, d, nb, latlon)
        if scale != Float32(1):
            _times(edges, scale)
    geo_store_words(a[unsafe_offset=5], edges, nb + 1)
    return 0


def geostat_fn_v3(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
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
        var minted = 0
        if sizing:
            _sizes(op, a, q, f)
        elif op == GEOSTAT_FN_VARIO:
            minted = _vario_asked(a, q, f) if _asks(a, q, f) else _vario(a, q, f)
        elif q[unsafe_offset=_LATLON] != 0 or q[unsafe_offset=_STRUCTURED] != 0 or q[unsafe_offset=_SHAPE_GIVEN] != 0:
            minted = _bins_asked(a, q, f)
        else:
            minted = _standard_bins(a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
