# SPDX-License-Identifier: Apache-2.0
"""THE DECOMPOSITION FUNCTIONS' ENTRY (lane P3-F3b, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F3b and
section 4): `mojolearn.decomposition.functions.v1`, one Python-free `NativeDescriptorCall` for the seven top-level
decomposition functions (lu_factor, lu_solve, solve, lstsq, randomized_svd: bindings/mojolearn/_decomp_linalg.py;
sparse_encode: bindings/mojolearn/_decomp_dl.py; johnson_lindenstrauss_min_dim: bindings/mojolearn/_decomp_jl.py): the
typed entry of the sequences their Python doors hold today (bindings/linalg_decomp_native_pack.mojo `lu_factor_call`,
`lu_solve_call`, `solve_call`, `lstsq_call`, `randomized_svd_call` with bindings/linalg_decomp_dev_door.mojo
`rsvd_params`; bindings/dict_learning_native_unpack.mojo `sparse_encode_call` / `_encode_words`;
bindings/jl_native_pack.mojo `jl_c` with bindings/jl_scalar_pyapi_unpack.mojo). It CALLS the RUN pieces those doors call
(core/linalg_decomp_run.mojo `ld_*`, core/dict_learning_run.mojo `dl_sparse_encode` / `dl_encode_budget`,
x_decomp/jl_run.mojo `jl_bound`) over the typed kit (core/decomp_kit_run.mojo `DKit`), never copies them, with the same
x_decomp words in the same order on the same column: the bits are the door's. The doors keep their own UNPACK until the
Python pass, which switches each to this entry (their Python object reads stay; the decisions below go).

THE KIT. The x_decomp table of this library's column is the COMPANION the route row names (core/function_rows_f3b.mojo:
x_decomp/descriptor_host.mojo `x_decomp_host_v1` on the CPU column, x_decomp/descriptor_device.mojo
`x_decomp_device_v1` on a GPU column, the tables `decomp_kit_unpack` resolves for the Python door), with its layout
word and its DK_HAS_* / resident bits OR-ed into ints 0 and 1 by the route (the words core/member_route_rows_fam2e.mojo
gives the XDecomp kit kinds). The kit is made once per call and closed on every path (its device buffers return to the
pool).

THE OPERATION WORD: DECOMP_FN_OP_* below.
THE REQUEST (borrowed until return; DECOMP_FN_ADDRESSES / _INTS / _FLOATS):
  addresses 0 in0 (a, M, X, or lu), 1 in1 (b, piv or dictionary), 2 in2 (lu_solve's b; sparse_encode's init: 0 when
            not given), 3 out0 (lu_factor's lu; sparse_encode's code; the jl scalar's frame word), 4 out1 (lu_factor's
            piv, int32), 5 the x_decomp table entry (the address of a `NativeDescriptorCall`)
  ints      0 the table's layout word (route), 1 the kit bits (route: bit 0 resident, DK_HAS_* << 8),
            2, 3 in0's rows and cols, 4, 5 in1's, 6, 7 in2's (the function's dims),
            8 the right-hand side's rank, 9 .. 16 its extents (rank_pack: SHARED NEED SN1),
            17 .. 23 the function's own words (per operation, below)
  floats    0, 1 the function's own float words
THE RESULT WORD: lu_factor: the singular diagonal number (0: regular; Python warns "Diagonal number <i> is exactly zero.
Singular matrix."); lu_solve, solve, lstsq, randomized_svd: a RESULT handle this entry mints (SHARED NEED SN2: their
outputs' shapes follow b's rank or a param); sparse_encode, johnson_lindenstrauss_min_dim: 0.

Refusals: the doors' words and order, with the class word their ladders raise (no class word is a ValueError). The
arrays' ranks and dtypes, the finiteness of the arrays the doors refuse as not finite (finite_text) and the kinds of
the scalar settings are refused before this entry by the function's schema
(core/schema/functions/decomposition.json).

Care: once per public call: one kit, the doors' own operations (each parallel inside the x_decomp table), the result's
words (the doors allocate the same Arrays). No state, no global: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef
from core.result_store import ResultArray, result_mint
from core.member_abi import MEMBER_F32, MEMBER_I64
from core.host_finite_scan import host_all_finite_f32_strided
from core.decomp_native_impl import decomp_piv_valid
from core.decomp_kit_run import DKit, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS, DK_HAS_IDN_FLAGS
from core.linalg_decomp_run import (
    LstsqOut, ld_rsvd_run, ld_gesv_run, ld_dev_lu_factor_run, ld_device_buffers, ld_resident_solve_run,
    ld_lu_solve_run, ld_lstsq_run,
)
from core.dict_learning_run import EncodeWords, Gram, dl_sparse_encode, dl_encode_budget
from x_decomp.jl_run import jl_bound

comptime DECOMP_FN_ABI = "mojolearn.decomposition.functions.v1"
comptime DECOMP_FN_OP_LU_FACTOR = 0
comptime DECOMP_FN_OP_LU_SOLVE = 1
comptime DECOMP_FN_OP_SOLVE = 2
comptime DECOMP_FN_OP_LSTSQ = 3
comptime DECOMP_FN_OP_RANDOMIZED_SVD = 4
comptime DECOMP_FN_OP_SPARSE_ENCODE = 5
comptime DECOMP_FN_OP_JL_MIN_DIM = 6
comptime DECOMP_FN_OPERATIONS = "0 lu_factor; 1 lu_solve; 2 solve; 3 lstsq; 4 randomized_svd; 5 sparse_encode; 6 johnson_lindenstrauss_min_dim"
comptime DECOMP_FN_OPERATION_COUNT = 7
comptime DECOMP_FN_ADDRESSES = 6
comptime DECOMP_FN_INTS = 24
comptime DECOMP_FN_FLOATS = 2

#: The kit bits of int 1 (the route row ORs them in): bit 0 the kit's `resident`, DK_HAS_* << DECOMP_FN_KIT_SHIFT.
comptime DECOMP_FN_KIT_RESIDENT = 1
comptime DECOMP_FN_KIT_SHIFT = 8
#: None of an int or float setting the schema packs ("none"): -2**62 (DOUBT 3 of the lane's RESULT: only that exact
#: value reads as None).
comptime DECOMP_FN_NONE = -4611686018427387904
#: randomized_svd n_iter='auto' (its spelling's code) and transpose='auto' (the enum's code; else 0 / 1 by truthiness)
comptime DECOMP_FN_AUTO = -4611686018427387904
comptime DECOMP_FN_TRANSPOSE_AUTO = 2
#: lstsq's default cutoff: float32 epsilon times max(M, N) (bindings/linalg_decomp_native_pack.mojo:343
#: LINALG_F32_EPS; the Python pass imports this one and deletes that copy)
comptime DECOMP_FN_F32_EPS = 1.1920928955078125e-07
#: johnson_lindenstrauss_min_dim's refusals (bindings/jl_scalar_pyapi_unpack.mojo:26-27; ValueErrors; the Python pass
#: imports these and deletes those copies)
comptime DECOMP_FN_JL_POSITIVE = "The JL bound is defined for n_samples greater than zero"
comptime DECOMP_FN_JL_EPSILON = "The JL bound is defined for eps in ]0, 1["

# the request's slots (module note)
comptime _A_IN0 = 0
comptime _A_IN1 = 1
comptime _A_IN2 = 2
comptime _A_OUT0 = 3
comptime _A_OUT1 = 4
comptime _A_TABLE = 5
comptime _I_WORD = 0
comptime _I_KIT = 1
comptime _I_R0 = 2
comptime _I_C0 = 3
comptime _I_R1 = 4
comptime _I_C1 = 5
comptime _I_R2 = 6
comptime _I_C2 = 7
comptime _I_B_RANK = 8
comptime _I_P0 = 17
comptime _I_P1 = 18
comptime _I_P2 = 19
comptime _I_P3 = 20
comptime _I_P4 = 21
comptime _I_P5 = 22
comptime _I_P6 = 23

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _kit(a: _IntP, q: _IntP) raises -> DKit:
    """`decomp_kit_unpack` of the route's words: the column's x_decomp table, keyed, its residency and DK_HAS_* bits."""
    if not a[_A_TABLE]:
        raise Error("RuntimeError: decomposition functions entry: no x_decomp table on this column")
    var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[_A_TABLE])[0]
    var bits = q[_I_KIT]
    return DKit(EntryRef(table, q[_I_WORD]), True, (bits & DECOMP_FN_KIT_RESIDENT) != 0, bits >> DECOMP_FN_KIT_SHIFT)


def _shape2(rows: Int, cols: Int) -> String:
    return "(" + String(rows) + ", " + String(cols) + ")"


def _nonempty(name: String, rows: Int, cols: Int) raises:
    """`decomp_input`'s emptiness refusal (bindings/decomp_kit_native_door.mojo:260-264)."""
    if rows * cols == 0:
        var shape = _shape2(rows, cols)
        var what = String("feature(s)") if rows > 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape="
                    + shape + ") while a minimum of 1 is required.")


def _square(n: Int, m: Int) raises:
    if n != m:
        raise Error("expected a square matrix, got " + String(n) + " x " + String(m))


struct _Rhs(ImplicitlyCopyable, Movable):
    """A right-hand side as the doors read it: `vec` (1-D b), its rows and columns."""
    var vec: Bool
    var rows: Int
    var cols: Int

    def __init__(out self, vec: Bool, rows: Int, cols: Int):
        self.vec = vec
        self.rows = rows
        self.cols = cols


def _rhs_shape(q: _IntP) -> _Rhs:
    """b's rank and extents (rank_pack, ints 8 ..): a vector is one column."""
    var vec = q[_I_B_RANK] == 1
    var rows = q[_I_B_RANK + 1]
    var cols = 1 if vec else q[_I_B_RANK + 2]
    return _Rhs(vec, rows, cols)


def _rhs(mut kit: DKit, address: Int, b: _Rhs) raises -> Int:
    """`_rhs` (bindings/linalg_decomp_native_unpack.mojo:51-64): a 1-D b is admitted as the row (1, n), emptiness
    refused in that shape's words, and transposed (a view: no operation runs); a 2-D b as it is."""
    if b.vec:
        _nonempty("b", 1, b.rows)
        var m = kit.borrow(address, 1, b.rows)
        return kit.transpose(m)
    _nonempty("b", b.rows, b.cols)
    return kit.borrow(address, b.rows, b.cols)


def _field(mut kit: DKit, m: Int, var name: String, vec: Bool) raises -> ResultArray:
    """`decomp_kit_out_shape` / `decomp_kit_publish`: kit matrix m's words in a new float32 field (one copy, a device
    matrix comes down once), shape (rows,) when `vec`, else (rows, cols)."""
    var count = kit.size(m)
    var data = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    if count:
        kit.copy_out(m, Int(data.unsafe_ptr()))
    if vec:
        return ResultArray(name^, MEMBER_F32, 1, count, 0, data^)
    return ResultArray(name^, MEMBER_F32, 2, kit.nrows(m), kit.ncols(m), data^)


def _int_field(var name: String, value: Int) -> ResultArray:
    """A Python int return (lstsq's rank, solve's singular number) as an int64 scalar field."""
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, data^)


def _lu_factor(a: _IntP, q: _IntP) raises -> Int:
    """`lu_factor_call` (bindings/linalg_decomp_native_pack.mojo:399-497): the resident route (LU_FAST_RESIDENT /
    IDN_LU_RESIDENT_PAIR) factors on the device into the outputs, else the kit's factor; the singular diagonal number
    is the result word. The device A, LU and piv the Python pair keeps for lu_solve are the kit's here (returned at
    close): a C pair is its two arrays (DOUBT 6)."""
    var n = q[_I_R0]
    var m = q[_I_C0]
    _nonempty("a", n, m)
    _square(n, m)
    var kit = _kit(a, q)
    var singular = 0
    try:
        var sf = kit.flags(DK_HAS_S_FLAGS)
        var routed = ((sf & 4) != 0 and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0) or (sf & 8) != 0
        if routed:
            var info = List[Float32](length=1, fill=Float32(0))
            var buffers = ld_device_buffers(kit, n)
            var rc = ld_dev_lu_factor_run(kit, a[_A_IN0], a[_A_OUT0], a[_A_OUT1], Int(info.unsafe_ptr()), buffers[0],
                                          buffers[1], buffers[2], n)
            if rc < 0:
                raise Error("a: input must be finite; NaN/inf are unsupported")
            singular = Int(info[0])
        else:
            var am = kit.borrow(a[_A_IN0], n, n)
            var factor = kit.lu(am)
            singular = factor[2]
            kit.copy_out(factor[0], a[_A_OUT0])
            unsafe_memcpy(dest=_I32P(unsafe_from_address=a[_A_OUT1]), src=_I32P(unsafe_from_address=kit.iaddr(factor[1])),
                          count=n)
    finally:
        kit.close()
    return singular


def _lu_solve(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`lu_solve_call` (bindings/linalg_decomp_native_pack.mojo:500-561) on a plain (lu, piv) pair (the kit's solve,
    no resident pair and no LU_QFIX copy of A: a C pair carries neither, DOUBT 6): trans, lu, the pivots, b, the
    solve; x in b's shape."""
    var trans = f[0]
    if not (trans == 0.0 or trans == 1.0 or trans == 2.0):
        raise Error("trans must be 0, 1 or 2")
    var n = q[_I_R0]
    var lu_cols = q[_I_C0]
    _nonempty("lu", n, lu_cols)
    var piv_count = q[_I_R1]
    var b = _rhs_shape(q)
    var kit = _kit(a, q)
    try:
        var l = kit.borrow(a[_A_IN0], n, lu_cols)
        if piv_count != n or not decomp_piv_valid(_I32P(unsafe_from_address=a[_A_IN1]), n):
            raise Error("piv must hold one row index in [0, n) per row")
        var bm = _rhs(kit, a[_A_IN2], b)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        var x = ld_lu_solve_run(kit, l, a[_A_IN1], bm, 1 if trans != 0.0 else 0, -1)
        var fields = List[ResultArray]()
        fields.append(_field(kit, x, String("x"), b.vec))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _solve(a: _IntP, q: _IntP) raises -> Int:
    """`solve_call` (bindings/linalg_decomp_native_pack.mojo:197-340): gesv (IDN_FLAGS bit 2), else the resident LU
    pair route (its device solve when the factor is regular), else the kit's factor; then the kit's solve with
    LU_QFIX's refinement. The singular diagonal number Python warns with is the RESULT's field "singular"."""
    var n = q[_I_R0]
    var m = q[_I_C0]
    _nonempty("a", n, m)
    var b = _rhs_shape(q)
    var kit = _kit(a, q)
    try:
        var fields = List[ResultArray]()
        if (kit.flags(DK_HAS_IDN_FLAGS) & 2) != 0:
            var am = kit.borrow(a[_A_IN0], n, m)
            _square(n, m)
            var bm = _rhs(kit, a[_A_IN1], b)
            if kit.nrows(bm) != n:
                raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
            var solved = ld_gesv_run(kit, am, bm)
            fields.append(_field(kit, solved[0], String("x"), b.vec))
            fields.append(_int_field(String("singular"), solved[1]))
            return result_mint(-1, fields^)
        var sf = kit.flags(DK_HAS_S_FLAGS)
        var qf = kit.flags(DK_HAS_QFIX_FLAGS)
        _square(n, m)
        # the factor's words in this call's own host stores (the door publishes them into Arrays and borrows those)
        var lu_words = List[Float32](length=n * n, fill=Float32(0))
        var piv_words = List[Int32](length=n, fill=Int32(0))
        var lu_at = Int(lu_words.unsafe_ptr())
        var piv_at = Int(piv_words.unsafe_ptr())
        var singular = 0
        var qfix_a = -1
        var resident = False
        var da = -1
        var dlu = -1
        var dp = -1
        if ((sf & 4) != 0 and (qf & 4) != 0) or (sf & 8) != 0:
            # `_lu_factor_resident`: A up once, the factor on the device, LU and piv down
            var info = List[Float32](length=1, fill=Float32(0))
            var buffers = ld_device_buffers(kit, n)
            da = buffers[0]
            dlu = buffers[1]
            dp = buffers[2]
            var rc = ld_dev_lu_factor_run(kit, a[_A_IN0], lu_at, piv_at, Int(info.unsafe_ptr()), da, dlu, dp, n)
            if rc < 0:
                raise Error("a: input must be finite; NaN/inf are unsupported")
            singular = Int(info[0])
            if singular == 0:
                resident = True
        else:
            var am = kit.borrow(a[_A_IN0], n, n)
            var factor = kit.lu(am)
            singular = factor[2]
            kit.copy_out(factor[0], lu_at)
            unsafe_memcpy(dest=_I32P(unsafe_from_address=piv_at), src=_I32P(unsafe_from_address=kit.iaddr(factor[1])),
                          count=n)
            if singular == 0 and (qf & 4) != 0:
                qfix_a = am
        if resident and (sf & 12) != 0:
            # `_resident_solve`: B up, the solve on the device factor, X down
            if b.vec:
                if b.rows != n:
                    raise Error("b has " + String(b.rows) + " rows, the factorization has " + String(n))
            else:
                _nonempty("b", b.rows, b.cols)
                if b.rows != n:
                    raise Error("b has " + String(b.rows) + " rows, the factorization has " + String(n))
            var x_words = List[UInt8](unsafe_uninit_length=max(n * b.cols * 4, 8))
            ld_resident_solve_run(kit, a[_A_IN1], Int(x_words.unsafe_ptr()), da, dlu, dp, n, b.cols, (sf & 4) != 0)
            if b.vec:
                fields.append(ResultArray(String("x"), MEMBER_F32, 1, n, 0, x_words^))
            else:
                fields.append(ResultArray(String("x"), MEMBER_F32, 2, n, b.cols, x_words^))
            fields.append(_int_field(String("singular"), singular))
            _ = len(lu_words)
            _ = len(piv_words)
            return result_mint(-1, fields^)
        var l = kit.borrow(lu_at, n, n)
        if not decomp_piv_valid(_I32P(unsafe_from_address=piv_at), n):
            raise Error("piv must hold one row index in [0, n) per row")
        var bm = _rhs(kit, a[_A_IN1], b)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        var refine = qfix_a >= 0 and kit.nrows(qfix_a) == n and kit.ncols(qfix_a) == n and (qf & 4) != 0
        var x = ld_lu_solve_run(kit, l, piv_at, bm, 0, qfix_a if refine else -1)
        fields.append(_field(kit, x, String("x"), b.vec))
        fields.append(_int_field(String("singular"), singular))
        _ = len(lu_words)  # read by the kit through their addresses: named again past the last read
        _ = len(piv_words)
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _lstsq(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`lstsq_call` (bindings/linalg_decomp_native_pack.mojo:346-381): a, then b (1-D: `_f32_input`'s words), the
    rows rule, rcond (None: float32 epsilon times max(M, N)), `ld_lstsq_run`; x, residuals, rank, s."""
    var m = q[_I_R0]
    var nn = q[_I_C0]
    _nonempty("a", m, nn)
    var b = _rhs_shape(q)
    if b.vec:
        if b.rows == 0:
            raise Error("mojolearn: b is empty, shape (0,): Found array with 0 sample(s) (shape=(0,)) while a minimum "
                        + "of 1 is required.")
    else:
        _nonempty("b", b.rows, b.cols)
    if b.rows != m:
        raise Error("Incompatible dimensions")
    # rcond: the union's form word (int 17, a float64 word: 0.0 None, 1.0 a number) and the value (float 0)
    var given = bitcast[DType.float64](Int64(q[_I_P0])) != 0.0
    var rcond = f[0] if given else DECOMP_FN_F32_EPS * Float64(max(m, nn))
    var kit = _kit(a, q)
    try:
        var am = kit.borrow(a[_A_IN0], m, nn)
        var bm = kit.borrow(a[_A_IN1], m, b.cols)
        var solved = ld_lstsq_run(kit, am, bm, rcond)
        var fields = List[ResultArray]()
        fields.append(_field(kit, solved.x, String("x"), b.vec))
        if solved.resid >= 0:
            fields.append(_field(kit, solved.resid, String("residuals"), True))
        else:
            fields.append(ResultArray(String("residuals"), MEMBER_F32, 1, 0, 0, List[UInt8](length=8, fill=UInt8(0))))
        fields.append(_int_field(String("rank"), solved.rank))
        fields.append(_field(kit, solved.s, String("s"), True))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _randomized_svd(a: _IntP, q: _IntP) raises -> Int:
    """`randomized_svd_call` with `rsvd_params` (bindings/linalg_decomp_native_pack.mojo:75-123,
    bindings/linalg_decomp_dev_door.mojo:186-212): M (its finite test on the host unless the image tests its device
    copy, RSVD_FAST_DEVSCAN), the option words, n_components' range, the seed, ONE driver call (XD_RANDOMIZED_SVD);
    u, s, vt. The normalizer, the counts and the seed's kind are refused by the schema before."""
    var rows = q[_I_R0]
    var cols = q[_I_C0]
    _nonempty("M", rows, cols)
    var kit = _kit(a, q)
    try:
        var devscan = (kit.flags(DK_HAS_S_FLAGS) & 1) != 0
        if not devscan and not host_all_finite_f32_strided(a[_A_IN0], cols * 4, 4, rows, cols):
            raise Error("M: input must be finite; NaN/inf are unsupported")
        var kc = q[_I_P0]
        var oversamples = q[_I_P1]
        var auto_iterations = q[_I_P2] == DECOMP_FN_AUTO
        var iterations = 0 if auto_iterations else q[_I_P2]
        var transpose = (rows < cols) if q[_I_P4] == DECOMP_FN_TRANSPOSE_AUTO else q[_I_P4] != 0
        if not (1 <= kc and kc <= min(rows, cols)):
            raise Error("n_components must be in [1, min(n_samples, n_features)]")
        var seed = q[_I_P6] & 0xFFFFFFFF
        var params: List[Int] = [rows, cols, kc, oversamples, iterations, Int(auto_iterations), Int(transpose),
                                 1 if q[_I_P5] != 0 else 0, seed, Int(devscan), -1, -1, -1, -1]
        var u = List[UInt8](unsafe_uninit_length=max(rows * kc * 4, 8))
        var s = List[UInt8](unsafe_uninit_length=max(kc * 4, 8))
        var vt = List[UInt8](unsafe_uninit_length=max(kc * cols * 4, 8))
        var addresses: List[Int] = [a[_A_IN0], Int(u.unsafe_ptr()), Int(s.unsafe_ptr()), Int(vt.unsafe_ptr())]
        ld_rsvd_run(kit, addresses, params)
        _ = len(addresses)
        var fields = List[ResultArray]()
        fields.append(ResultArray(String("u"), MEMBER_F32, 2, rows, kc, u^))
        fields.append(ResultArray(String("s"), MEMBER_F32, 1, kc, 0, s^))
        fields.append(ResultArray(String("vt"), MEMBER_F32, 2, kc, cols, vt^))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _sparse_encode(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`sparse_encode_call` with `_encode_words` (bindings/dict_learning_native_unpack.mojo:143-238): init (when
    given), X, dictionary, the options each read only where its algorithm reads them, `dl_sparse_encode`; the code
    into out0."""
    var kit = _kit(a, q)
    try:
        var init = -1
        if a[_A_IN2] != 0:
            _nonempty("init", q[_I_R2], q[_I_C2])
            init = kit.borrow(a[_A_IN2], q[_I_R2], q[_I_C2])
        _nonempty("X", q[_I_R0], q[_I_C0])
        var x = kit.borrow(a[_A_IN0], q[_I_R0], q[_I_C0])
        _nonempty("dictionary", q[_I_R1], q[_I_C1])
        var d = kit.borrow(a[_A_IN1], q[_I_R1], q[_I_C1])
        var index = q[_I_P0]
        var count = 0
        var reg = Float64(1.0)
        if index == 2 or index == 3:
            var has = q[_I_P1] != DECOMP_FN_NONE
            count = dl_encode_budget(has, q[_I_P1] if has else 0, kit.ncols(x), kit.nrows(d))
        elif f[0] != Float64(DECOMP_FN_NONE):
            reg = f[0]
        var iterations = 0
        var positive_word = 0
        var positive_flag = False
        if index == 4:
            positive_flag = q[_I_P3] != 0
        elif index == 0 or index == 1:
            iterations = q[_I_P2]
            positive_word = q[_I_P3]
        var words = EncodeWords(index, count, reg, iterations, positive_word, positive_flag, False)
        var gram = Gram(-1)
        var code = dl_sparse_encode(kit, x, d, words, init, gram)
        if kit.size(code):
            kit.copy_out(code, a[_A_OUT0])
    finally:
        kit.close()
    return 0


def _jl_min_dim(a: _IntP, f: _F64P) raises -> Int:
    """`jl_c` (bindings/jl_native_pack.mojo:58-97, bindings/jl_scalar_pyapi_unpack.mojo:99-140): eps, then n_samples,
    then the bound (`jl_bound`, the one copy) truncated as Python's int() of it, with int()'s refusals of NaN and
    infinity; written into out0 as a float64 word."""
    var eps = f[0]
    var n = f[1]
    if not (eps > 0.0 and eps < 1.0):
        raise Error(DECOMP_FN_JL_EPSILON)
    if n <= 0.0:
        raise Error(DECOMP_FN_JL_POSITIVE)
    var bound = jl_bound(eps, n)
    if bound != bound:
        raise Error("ValueError: cannot convert float NaN to integer")
    if bound - bound != 0.0:
        raise Error("OverflowError: cannot convert float infinity to integer")
    # a double of magnitude 2**52 or more is already whole; below, int() truncates toward zero
    var whole = Float64(Int(bound)) if (bound < 4503599627370496.0 and bound > -4503599627370496.0) else bound
    if a[_A_OUT0] == 0:
        raise Error("RuntimeError: decomposition functions entry: no frame word for the bound")
    _F64P(unsafe_from_address=a[_A_OUT0])[] = whole
    return 0


def decomp_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != DECOMP_FN_ADDRESSES or np != DECOMP_FN_INTS or nf != DECOMP_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: decomposition functions entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var word: Int
        if operation == DECOMP_FN_OP_LU_FACTOR:
            word = _lu_factor(a, q)
        elif operation == DECOMP_FN_OP_LU_SOLVE:
            word = _lu_solve(a, q, f)
        elif operation == DECOMP_FN_OP_SOLVE:
            word = _solve(a, q)
        elif operation == DECOMP_FN_OP_LSTSQ:
            word = _lstsq(a, q, f)
        elif operation == DECOMP_FN_OP_RANDOMIZED_SVD:
            word = _randomized_svd(a, q)
        elif operation == DECOMP_FN_OP_SPARSE_ENCODE:
            word = _sparse_encode(a, q, f)
        elif operation == DECOMP_FN_OP_JL_MIN_DIM:
            word = _jl_min_dim(a, f)
        else:
            raise Error("RuntimeError: unknown decomposition function operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
