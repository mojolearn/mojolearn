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
    10 b (the bins), 11 r (the direction groups; 1 isotropic), 12 pos' and 13 field's dtype word (float32,
    core/device_write.mojo DEVICE_ARRAY_BIT where it is lent on the device: lane w923. Such a call's answers without an
    address are fields of the RESULT this entry mints: gamma, counts and the edges on the device. bin_edges, direction
    and angles are a few numbers the request is made of: read on the host)
  floats (GEOSTAT_FN_FLOATS): 0 angles_tol, 1 bandwidth given (0 / 1), 2 bandwidth, 3 no_data, 4 max_dist given
    (0 / 1), 5 max_dist
THE SIZE CALL (SHARED NEED S-SIZE): operation + GEOSTAT_FN_SIZE_OP decides the symbols the inputs do not give, from
the extents and the packed words only (no element is read): vario_estimate's b (e - 1 with bin_edges, else GSTools'
Sturges bins of n, geostat/run.mojo `standard_bin_count`) and r (the angles' count, else the direction rows, else 1);
standard_bins' e (bin_no + 1, else Sturges(n) + 1).
THE RESULT word: 0, or the handle of the RESULT of a call lent an array on the device. A refusal is the door's text.
Module state: none (a second binary compiling this file holds nothing).
"""
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_marks
from core.device_write import on_device
from core.fn_f5_shared import f5_addr, f5_field
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_finite_scan import host_all_finite_f32_strided
from core.result_store import ResultArray, result_mint
from core.session_context import sequence_ctx
from geostat.native_abi import (
    GEOSTAT_OP_DEVICE_RUN, GEO_LENT_COUNTS, GEO_LENT_EDGES, GEO_LENT_FIELD, GEO_LENT_GAMMA, GEO_LENT_POS,
)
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
comptime GEOSTAT_FN_INTS = 14
comptime _POS_DTYPE = 12
comptime _FIELD_DTYPE = 13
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


def _sizes(op: Int, a: _API, q: _API) raises:
    """THE SIZE CALL (module note): the symbols this entry decides, into the size words at address 9."""
    if not a[unsafe_offset=GEOSTAT_FN_SIZES_SLOT]:
        raise Error("RuntimeError: geostat function entry: the size call names no size words")
    var s = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=GEOSTAT_FN_SIZES_SLOT])
    if op == GEOSTAT_FN_VARIO:
        var n = max(Int(s[unsafe_offset=_VARIO_N]), 0)
        var e = Int(s[unsafe_offset=_VARIO_E])
        s[unsafe_offset=_VARIO_B] = Int64(max(e - 1, 0)) if e >= 0 else Int64(geo_bin_count(-1, n))
        var groups = 1
        if Int(s[unsafe_offset=_VARIO_A]) >= 0:
            groups = Int(s[unsafe_offset=_VARIO_A])
        elif Int(s[unsafe_offset=_VARIO_G]) >= 0:
            groups = geo_vario_direction_count(2, Int(s[unsafe_offset=_VARIO_G]))
        s[unsafe_offset=_VARIO_R] = Int64(groups)
        return
    var bin_no = -1 if q[unsafe_offset=9] == GEOSTAT_FN_NONE else q[unsafe_offset=9]
    s[unsafe_offset=_BINS_E] = Int64(max(geo_bin_count(bin_no, max(Int(s[unsafe_offset=_BINS_N]), 0)) + 1, 1))


def _vario(a: _API, q: _API, f: _F64P) raises -> Int:
    """vario_estimate in the door's order (bindings/geostat_door.mojo:262-344): the value checks the schema leaves to
    RUN, the points, the field, the edges (GSTools' standard bins when none), the directions, the tolerances, the
    request on the column, the bin centres. Answers the RESULT word (0, or the RESULT of a call given an array on the
    device: gamma and the counts stay there, the bin centres are the host's few numbers)."""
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
    var edges = List[Float32]()
    if a[unsafe_offset=2] == 0:
        var nb0 = geo_bin_count(-1, n)
        edges = List[Float32](length=nb0 + 1, fill=Float32(0.0))
        _ = _bins(device, rows, n, d, -1, Float32(-1.0), Int(edges.unsafe_ptr()))
    else:
        _finite(a[unsafe_offset=2], q[unsafe_offset=3], "bin_edges")
        edges = geo_words(a[unsafe_offset=2], q[unsafe_offset=3])
    var nb = geo_vario_check_edges(edges, who)
    geo_refuse_if(a[unsafe_offset=3] != 0 and a[unsafe_offset=4] != 0, who, "give direction or angles, not both")
    var iso = 1
    var groups = 1
    var dirs = List[Float32](length=d, fill=Float32(0.0))
    if a[unsafe_offset=4] != 0:
        geo_vario_check_angles_dim(d, who)
        _finite(a[unsafe_offset=4], q[unsafe_offset=6], "angles")
        iso = 0
        groups = q[unsafe_offset=6]
        dirs = geo_vario_dirs_from_angles(a[unsafe_offset=4], q[unsafe_offset=6])
    elif a[unsafe_offset=3] != 0:
        _finite(a[unsafe_offset=3], q[unsafe_offset=4] * q[unsafe_offset=5], "direction")
        var nd = geo_vario_direction_count(2, q[unsafe_offset=4])
        var dw = geo_vario_direction_width(2, q[unsafe_offset=4], q[unsafe_offset=5])
        iso = 0
        groups = nd
        dirs = geo_vario_dirs_normalised(a[unsafe_offset=3], nd, dw, d, who)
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
    if centers == 0:
        fields.append(f5_field(String("bin_center"), MEMBER_F32, List[Int](length=1, fill=nb), False))
        centers = f5_addr(fields[0])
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
    var req = VarioRequest(n, d, rows.address(), a[unsafe_offset=1], nb, Int(edges.unsafe_ptr()), groups, iso,
                           Int(dirs.unsafe_ptr()), geo_vario_cos_tol(tol), bw2, use_bw, q[unsafe_offset=7], gamma, mean_at, counts)
    var words = req.write()
    _lent_word(words, lent)
    _run(device, words)
    _ = words^
    _ = len(rows.rows)
    _ = len(dirs)
    _ = len(mean_h)  # the request names mean_h's words; the run writes them
    _ = len(own_counts)
    geo_store_words(centers, geo_bin_centers(edges, nb), nb)
    _ = len(edges)
    answers.give_into(fields)
    return result_mint(-1, fields^) if len(fields) > 0 else 0


def _standard_bins(a: _API, q: _API, f: _F64P) raises -> Int:
    """standard_bins in the door's order (bindings/geostat_door.mojo:232-259; latlon, mesh_type and field_shape are
    the schema's refusals): max_dist, bin_no, the points when they are needed, the request on the column. Answers the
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
        var minted = 0
        if sizing:
            _sizes(op, a, q)
        elif op == GEOSTAT_FN_VARIO:
            minted = _vario(a, q, f)
        else:
            minted = _standard_bins(a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = minted
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
