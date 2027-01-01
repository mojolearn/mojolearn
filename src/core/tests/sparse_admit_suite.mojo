# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE'S SPARSE ADMISSION, NATIVE CASES (lane sparse, 2026-12-07; docs/plans/C_LIBRARY_SPARSE_INPUT.md 6 row SP1:
"the suite: CSR / CSC / COO x I32 / I64 x F32 / F64 x zero / one-based give the same member words as a stored fixture
CSR; CSC and CSR of one matrix give identical words; the parallel densify equals the serial one's words; each
structure refusal's text"). Run by core/tests/core_member_smoke.mojo `main` (`run_checks`). The fixture is a stored
6 x 4 count matrix of 11 entries (the C smoke's, capi/tests/smoke_sparse.h); the expected words are that fixture, the
serial densify written out here, and core/csr_structure_check.mojo's texts. No Python; serial (eleven entries).
"""
from core.sparse_admit import (
    SparseDesc, SparseCsr32, sparse_desc_read, sparse_admit_csr32, sparse_densify, sparse_rows_canonical,
    sparse_coo_triples, SPARSE_CSR, SPARSE_CSC, SPARSE_COO, SPARSE_ONE_BASED, SPARSE_CANONICAL,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_dtypes import MEMBER_I8, MEMBER_U16, MEMBER_F16  # lane w675a: widths_case
from core.result_store import ResultArray
from core.sparse_result import sparse_csr_result  # lane sparse2
from hierarchy.hierarchy_connectivity_plan import connectivity_descriptor  # lane sparse2

comptime _N = 6
comptime _D = 4
comptime _NNZ = 11
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _require(ok: Bool, message: String) raises:
    if not ok:
        raise Error("sparse_admit_suite: " + message)


def _ptr() -> List[Int32]:
    var v: List[Int32] = [0, 2, 3, 5, 7, 8, 11]
    return v^


def _idx() -> List[Int32]:
    var v: List[Int32] = [1, 3, 0, 1, 2, 0, 3, 2, 0, 1, 3]
    return v^


def _val() -> List[Float32]:
    var v: List[Float32] = [1.0, 2.0, 3.0, 1.0, 4.0, 1.0, 1.0, 2.0, 1.0, 1.0, 5.0]
    return v^


def _desc(layout: Int, nnz: Int, data: Int, data_dtype: Int, indices: Int, index_dtype: Int, pointers: Int,
          pointer_dtype: Int, flags: Int, mut words: List[Int64]) raises -> SparseDesc:
    words = List[Int64](length=12, fill=0)
    words[0] = Int64(layout)
    words[1] = Int64(_N)
    words[2] = Int64(_D)
    words[3] = Int64(nnz)
    words[4] = Int64(data)
    words[5] = Int64(data_dtype)
    words[6] = Int64(indices)
    words[7] = Int64(index_dtype)
    words[8] = Int64(pointers)
    words[9] = Int64(pointer_dtype)
    words[10] = Int64(flags)
    return sparse_desc_read(Int(words.unsafe_ptr()), _N, _D, String("Suite"))


def _same_as_fixture(held: SparseCsr32, what: String) raises:
    """The member words equal the stored fixture CSR."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    _require(held.block[3] == _NNZ, what + ": nnz " + String(held.block[3]))
    var hp = _I32P(unsafe_from_address=held.block[0])
    var hi = _I32P(unsafe_from_address=held.block[1])
    var hv = _F32P(unsafe_from_address=held.block[2])
    for r in range(_N + 1):  # small-loop(the fixture's offsets)
        _require(hp[r] == p[r], what + ": indptr[" + String(r) + "]")
    for e in range(_NNZ):  # small-loop(the fixture's entries)
        _require(hi[e] == i[e], what + ": indices[" + String(e) + "]")
        _require(hv[e] == v[e], what + ": data[" + String(e) + "]")


def forms_case() raises:
    """CSR borrowed; CSR int64 / one-based / float64; CSC (both index widths); COO out of order: the same words."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    var w = List[Int64]()
    var d = _desc(SPARSE_CSR, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32,
                  Int(p.unsafe_ptr()), MEMBER_I32, 0, w)
    var held = sparse_admit_csr32(d, String("Suite"), True, False, False)
    _require(held.block[0] == Int(p.unsafe_ptr()) and held.block[2] == Int(v.unsafe_ptr()), "CSR int32 / float32 is borrowed")
    _same_as_fixture(held, "CSR borrowed")
    _require(sparse_rows_canonical(held), "the fixture's rows ascend")
    # one-based int64 pointers and indices, float64 values
    var p64 = List[Int64](length=_N + 1, fill=0)
    var i64 = List[Int64](length=_NNZ, fill=0)
    var v64 = List[Float64](length=_NNZ, fill=0.0)
    for r in range(_N + 1):  # small-loop(the fixture's offsets)
        p64[r] = Int64(p[r]) + 1
    for e in range(_NNZ):  # small-loop(the fixture's entries)
        i64[e] = Int64(i[e]) + 1
        v64[e] = Float64(v[e])
    var w2 = List[Int64]()
    var d2 = _desc(SPARSE_CSR, _NNZ, Int(v64.unsafe_ptr()), MEMBER_F64, Int(i64.unsafe_ptr()), MEMBER_I64,
                   Int(p64.unsafe_ptr()), MEMBER_I64, SPARSE_ONE_BASED, w2)
    _same_as_fixture(sparse_admit_csr32(d2, String("Suite"), True, False, False), "CSR one-based int64 / float64")
    # the same matrix as CSC (int64 indices): the transposition's words are the CSR's
    var cp: List[Int64] = [0, 3, 6, 8, 11]
    var ci: List[Int64] = [1, 3, 5, 0, 2, 5, 2, 4, 0, 3, 5]
    var cv: List[Float32] = [3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0, 2.0, 2.0, 1.0, 5.0]
    var w3 = List[Int64]()
    var d3 = _desc(SPARSE_CSC, _NNZ, Int(cv.unsafe_ptr()), MEMBER_F32, Int(ci.unsafe_ptr()), MEMBER_I64,
                   Int(cp.unsafe_ptr()), MEMBER_I64, SPARSE_CANONICAL, w3)
    var t = sparse_admit_csr32(d3, String("Suite"), True, True, False)
    _same_as_fixture(t, "CSC transposed")
    _require(t.positions(), "a CSC asked with positions keeps them")
    var tp = t.pos.unsafe_ptr()
    for e in range(_NNZ):  # small-loop(the fixture's entries)
        _require(cv[Int(tp[e])] == v[e], "CSC position " + String(e) + " maps back to its value")
    # COO, rows descending (stored out of order): the summed grouping gives the canonical fixture
    var rr = List[Int32]()
    var cc = List[Int32]()
    var vv = List[Float32]()
    for r in range(_N - 1, -1, -1):  # small-loop(the fixture's rows, reversed)
        for e in range(Int(p[r]), Int(p[r + 1])):  # small-loop(the row's entries)
            rr.append(Int32(r))
            cc.append(i[e])
            vv.append(v[e])
    var w4 = List[Int64]()
    var d4 = _desc(SPARSE_COO, _NNZ, Int(vv.unsafe_ptr()), MEMBER_F32, Int(cc.unsafe_ptr()), MEMBER_I32,
                   Int(rr.unsafe_ptr()), MEMBER_I32, 0, w4)
    _same_as_fixture(sparse_admit_csr32(d4, String("Suite"), True, False, False), "COO grouped")
    # the COO triples form keeps the caller's stored order
    var tri = sparse_coo_triples(d4, String("Suite"))
    _require(tri.block[3] == _NNZ and _I32P(unsafe_from_address=tri.block[0])[0] == 5, "COO triples keep stored order")
    # w51-native: `held`, `t` and `tri` own the words read through their addresses above (block, pos): named again
    # after the reads, as Mojo frees a local at its last named use (AGENTS.md part 6)
    _ = len(held.block)
    _ = len(t.pos)
    _ = len(tri.block)
    _ = len(p)
    _ = len(i)
    _ = len(v)
    _ = len(p64)
    _ = len(i64)
    _ = len(v64)
    _ = len(cp)
    _ = len(ci)
    _ = len(cv)
    _ = len(rr)
    _ = len(cc)
    _ = len(vv)


def densify_case() raises:
    """The parallel densify against the serial one written out here; a repeated COO entry is summed."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    var want = List[Float32](length=_N * _D, fill=0.0)
    for r in range(_N):  # small-loop(the serial reference: the fixture's rows)
        for e in range(Int(p[r]), Int(p[r + 1])):  # small-loop(the row's entries)
            want[r * _D + Int(i[e])] += v[e]
    var w = List[Int64]()
    var d = _desc(SPARSE_CSR, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32,
                  Int(p.unsafe_ptr()), MEMBER_I32, 0, w)
    var held = List[Float32]()
    var view = sparse_densify(d, String("Suite"), held)
    _require(view.rows == _N and view.cols == _D, "the dense view's shape")
    for k in range(_N * _D):  # small-loop(the 24 dense words)
        _require(held[k] == want[k], "dense word " + String(k))
    var rr: List[Int32] = [5, 0, 5]
    var cc: List[Int32] = [3, 1, 3]
    var vv: List[Float64] = [2.0, 1.0, 3.0]
    var w2 = List[Int64]()
    var d2 = _desc(SPARSE_COO, 3, Int(vv.unsafe_ptr()), MEMBER_F64, Int(cc.unsafe_ptr()), MEMBER_I32,
                   Int(rr.unsafe_ptr()), MEMBER_I32, 0, w2)
    var held2 = List[Float32]()
    _ = sparse_densify(d2, String("Suite"), held2)
    _require(held2[5 * _D + 3] == 5.0 and held2[0 * _D + 1] == 1.0, "a repeated COO entry is summed")
    # audit w1092b: a dense copy past the bound is refused with its size, before anything is allocated: 6 x 2^30 float32
    # values are 25769803776 bytes
    d.cols = 1 << 30
    var got = String("")
    try:
        _ = sparse_densify(d, String("Suite"), held)
    except error:
        got = String(error)
    _require(got == "ValueError: Suite works on a dense X: its sparse X of 6 x 1073741824 made dense is 25.8 GB, and X exceeds "
             + "the native Int32 indexing bound (2147483647 values)", "the size of a refused dense copy: got '" + got + "'")
    _ = len(p)
    _ = len(i)
    _ = len(v)
    _ = len(rr)
    _ = len(cc)
    _ = len(vv)


def _width_case(var data: List[UInt8], dtype: Int, last: Float32, what: String) raises:
    """The fixture CSR whose values are `data`'s bytes as `dtype` (the fixture's values, the last one `last`): the
    member words' values and the dense words are those values as float32, worked by hand (the fixture's integers are
    exact in every width)."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    v[_NNZ - 1] = last
    var w = List[Int64]()
    var d = _desc(SPARSE_CSR, _NNZ, Int(data.unsafe_ptr()), dtype, Int(i.unsafe_ptr()), MEMBER_I32,
                  Int(p.unsafe_ptr()), MEMBER_I32, 0, w)
    var held = sparse_admit_csr32(d, String("Suite"), True, False, False)
    var hv = _F32P(unsafe_from_address=held.block[2])
    for e in range(_NNZ):  # small-loop(the fixture's entries)
        _require(hv[e] == v[e], what + ": data[" + String(e) + "] = " + String(hv[e]) + ", want " + String(v[e]))
    var dense = List[Float32]()
    _ = sparse_densify(d, String("Suite"), dense)
    for r in range(_N):  # small-loop(the serial reference: the fixture's rows)
        for e in range(Int(p[r]), Int(p[r + 1])):  # small-loop(the row's entries; the fixture repeats no cell)
            _require(dense[r * _D + Int(i[e])] == v[e], what + ": dense word (" + String(r) + ", " + String(i[e]) + ")")
    _ = len(held.val)  # the cast values, read through hv above
    _ = len(data)
    _ = len(w)
    _ = len(p)
    _ = len(i)


def widths_case() raises:
    """Lane w675a (core/sparse_admit.mojo sparse_data_item / sparse_data_kind, the one rule both admissions read): a
    sparse X's values of int8, uint16 and float16 (widths read_h5ad serves as a file stores them; they were refused,
    "data are float32, float64, int32 or int64") are cast once to float32, in the member words and in the densify. The
    fixture's values 1, 2, 3, 4 and its last one: int8 -5 (byte 251); uint16 60000 (0xEA60: no int16 holds it, so a
    sign-extending read gives -5536); float16 1.5 (0x3E00; 1.0 0x3C00, 2.0 0x4000, 3.0 0x4200, 4.0 0x4400)."""
    var i8: List[UInt8] = [UInt8(1), UInt8(2), UInt8(3), UInt8(1), UInt8(4), UInt8(1), UInt8(1), UInt8(2), UInt8(1),
                           UInt8(1), UInt8(251)]
    _width_case(i8^, MEMBER_I8, -5.0, "int8 values")
    var u16 = List[UInt8]()
    var lows: List[Int] = [1, 2, 3, 1, 4, 1, 1, 2, 1, 1]
    for k in range(len(lows)):  # small-loop(the fixture's first ten values, little-endian words)
        u16.append(UInt8(lows[k]))
        u16.append(UInt8(0))
    u16.append(UInt8(0x60))
    u16.append(UInt8(0xEA))
    _width_case(u16^, MEMBER_U16, 60000.0, "uint16 values")
    var halves: List[Int] = [0x3C00, 0x4000, 0x4200, 0x3C00, 0x4400, 0x3C00, 0x3C00, 0x4000, 0x3C00, 0x3C00, 0x3E00]
    var f16 = List[UInt8]()
    for k in range(len(halves)):  # small-loop(the eleven half words, little-endian)
        f16.append(UInt8(halves[k] & 255))
        f16.append(UInt8(halves[k] >> 8))
    _width_case(f16^, MEMBER_F16, 1.5, "float16 values")


def _refused(d: SparseDesc, want: String) raises:
    var got = String("")
    try:
        _ = sparse_admit_csr32(d, String("Suite"), True, False, False)
    except error:
        got = String(error)
    _require(got == want, "refusal: got '" + got + "', want '" + want + "'")


def refusal_case() raises:
    """Each structure refusal in core/csr_structure_check.mojo's words, a COO outside the shape, a bad layout."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    var bad_i = _idx()
    bad_i[4] = Int32(_D)
    var w = List[Int64]()
    _refused(_desc(SPARSE_CSR, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(bad_i.unsafe_ptr()), MEMBER_I32,
                   Int(p.unsafe_ptr()), MEMBER_I32, 0, w), "ValueError: Suite: a CSR column index lies outside [0, 4)")
    var bad_p = _ptr()
    bad_p[0] = Int32(1)
    _refused(_desc(SPARSE_CSR, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32,
                   Int(bad_p.unsafe_ptr()), MEMBER_I32, 0, w), "ValueError: Suite: the CSR indptr must start at 0")
    _refused(_desc(SPARSE_CSR, _NNZ - 1, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32,
                   Int(p.unsafe_ptr()), MEMBER_I32, 0, w),
             "ValueError: Suite: the CSR indptr must end at the number of stored values (10)")
    var dec = _ptr()
    dec[2] = Int32(1)
    _refused(_desc(SPARSE_CSR, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32,
                   Int(dec.unsafe_ptr()), MEMBER_I32, 0, w),
             "ValueError: Suite: the CSR indptr must not decrease and must stay within [0, 11]")
    var rr: List[Int32] = [0, 6]
    var cc: List[Int32] = [0, 0]
    _refused(_desc(SPARSE_COO, 2, Int(v.unsafe_ptr()), MEMBER_F32, Int(cc.unsafe_ptr()), MEMBER_I32,
                   Int(rr.unsafe_ptr()), MEMBER_I32, 0, w),
             "ValueError: Suite: a COO row index lies outside [0, 6) or a column index outside [0, 4)")
    var got = String("")
    var w5 = List[Int64]()
    try:
        _ = _desc(7, _NNZ, Int(v.unsafe_ptr()), MEMBER_F32, Int(i.unsafe_ptr()), MEMBER_I32, Int(p.unsafe_ptr()),
                  MEMBER_I32, 0, w5)
    except error:
        got = String(error)
    _require(got.startswith("ValueError: mojolearn core C API: a sparse X's layout is"), "an unknown layout: " + got)
    _ = len(p)
    _ = len(i)
    _ = len(v)
    _ = len(bad_i)
    _ = len(bad_p)
    _ = len(dec)
    _ = len(rr)
    _ = len(cc)


def result_case() raises:
    """Lane sparse2 (WIRE_WAVE1_CONTRACT.md A3.6): `sparse_csr_result` appends data (float32), indices and indptr
    (int64, the member's int32 words widened) and shape (int64 [rows, cols]) in that order; nnz is indptr[rows]. The
    expected words are the fixture's own (6 x 4, 11 entries), written out here."""
    var p = _ptr()
    var i = _idx()
    var v = _val()
    var sink = List[ResultArray]()
    sparse_csr_result(Int(MutPointer(to=sink)), _N, _D, Int(p.unsafe_ptr()), Int(i.unsafe_ptr()), Int(v.unsafe_ptr()))
    _require(len(sink) == 4, "the CSR result has four fields, got " + String(len(sink)))
    _require(sink[0].name == "data" and sink[1].name == "indices" and sink[2].name == "indptr"
             and sink[3].name == "shape", "the CSR result's field names")
    _require(sink[0].dtype == MEMBER_F32 and sink[0].rows == _NNZ, "data: float32 of nnz values")
    _require(sink[1].dtype == MEMBER_I64 and sink[1].rows == _NNZ, "indices: int64 of nnz values")
    _require(sink[2].dtype == MEMBER_I64 and sink[2].rows == _N + 1, "indptr: int64 of rows + 1 values")
    var dv = _F32P(unsafe_from_address=Int(sink[0].data.unsafe_ptr()))
    var di = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(sink[1].data.unsafe_ptr()))
    var dp = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(sink[2].data.unsafe_ptr()))
    var ds = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(sink[3].data.unsafe_ptr()))
    for e in range(_NNZ):  # small-loop(the fixture's entries)
        _require(dv[e] == v[e], "data[" + String(e) + "]")
        _require(di[e] == Int64(i[e]), "indices[" + String(e) + "]")
    for r in range(_N + 1):  # small-loop(the fixture's offsets)
        _require(dp[r] == Int64(p[r]), "indptr[" + String(r) + "]")
    _require(ds[0] == Int64(_N) and ds[1] == Int64(_D), "shape")
    # w51-native (job 0105 core_member_smoke_cases "data[0]"): dv, di, dp and ds read the result list's fields through
    # their addresses; `sink` was last named at `ds` above, so Mojo freed the list (and every field's words) before
    # the reads. Named again here, after the last read (AGENTS.md part 6)
    _ = len(sink)
    _ = len(p)
    _ = len(i)
    _ = len(v)


def connectivity_case() raises:
    """Lane sparse2: `connectivity_descriptor` reads a 3 x 3 NON-symmetric connectivity as Python's
    `hierarchy_connectivity` reads it: CSR edges row-major in stored order, a COO in its stored order, a CSC as its
    columns' (row = the stored index, col = the major); duplicates kept; a shape other than X's refused in Python's
    words. The matrix: (0, 1) = 1, (0, 2) = 2, (2, 0) = 3."""
    var cp: List[Int32] = [0, 2, 2, 3]
    var ci: List[Int32] = [1, 2, 0]
    var cv: List[Float32] = [1.0, 2.0, 3.0]
    var w = List[Int64](length=12, fill=0)
    w[0] = 1
    w[1] = 3
    w[2] = 3
    w[3] = 3
    w[4] = Int64(Int(cv.unsafe_ptr()))
    w[5] = Int64(MEMBER_F32)
    w[6] = Int64(Int(ci.unsafe_ptr()))
    w[7] = Int64(MEMBER_I32)
    w[8] = Int64(Int(cp.unsafe_ptr()))
    w[9] = Int64(MEMBER_I32)
    var plan = connectivity_descriptor(Int(w.unsafe_ptr()), 3)
    _require(plan.edges == 3, "CSR connectivity: 3 edges, got " + String(plan.edges))
    var e = _F32P(unsafe_from_address=plan.address())
    _require(e[0] == 0.0 and e[1] == 0.0 and e[2] == 2.0, "CSR connectivity: the rows in stored order")
    _require(e[3] == 1.0 and e[4] == 2.0 and e[5] == 0.0, "CSR connectivity: the columns in stored order")
    _require(e[6] == 1.0 and e[7] == 2.0 and e[8] == 3.0, "CSR connectivity: the values in stored order")
    # the same matrix as CSC (columns 0: (2, 3); 1: (0, 1); 2: (0, 2)), int64 pointers and float64 values
    var kp: List[Int64] = [0, 1, 2, 3]
    var ki: List[Int64] = [2, 0, 0]
    var kv: List[Float64] = [3.0, 1.0, 2.0]
    w[0] = 2
    w[4] = Int64(Int(kv.unsafe_ptr()))
    w[5] = Int64(MEMBER_F64)
    w[6] = Int64(Int(ki.unsafe_ptr()))
    w[7] = Int64(MEMBER_I64)
    w[8] = Int64(Int(kp.unsafe_ptr()))
    w[9] = Int64(MEMBER_I64)
    var csc = connectivity_descriptor(Int(w.unsafe_ptr()), 3)
    var c = _F32P(unsafe_from_address=csc.address())
    _require(csc.edges == 3 and c[0] == 2.0 and c[3] == 0.0 and c[6] == 3.0, "CSC connectivity: edge 0 is (2, 0) = 3")
    _require(c[1] == 0.0 and c[4] == 1.0 and c[7] == 1.0, "CSC connectivity: edge 1 is (0, 1) = 1")
    # a COO with a repeated entry: kept separate (the Python door never sums them)
    var rr: List[Int32] = [2, 0, 0]
    var cc: List[Int32] = [0, 1, 1]
    var vv: List[Float32] = [3.0, 1.0, 4.0]
    w[0] = 3
    w[4] = Int64(Int(vv.unsafe_ptr()))
    w[5] = Int64(MEMBER_F32)
    w[6] = Int64(Int(cc.unsafe_ptr()))
    w[7] = Int64(MEMBER_I32)
    w[8] = Int64(Int(rr.unsafe_ptr()))
    w[9] = Int64(MEMBER_I32)
    var coo = connectivity_descriptor(Int(w.unsafe_ptr()), 3)
    var o = _F32P(unsafe_from_address=coo.address())
    _require(coo.edges == 3 and o[1] == 0.0 and o[2] == 0.0 and o[7] == 1.0 and o[8] == 4.0,
             "COO connectivity: the repeated (0, 1) kept as two edges")
    # a shape other than X's rows: Python's words
    var got = String("")
    try:
        _ = connectivity_descriptor(Int(w.unsafe_ptr()), 4)
    except error:
        got = String(error)
    _require(got == "Wrong shape for connectivity matrix when X has 4 samples", "shape refusal: " + got)
    _ = len(cp)
    _ = len(ci)
    _ = len(cv)
    _ = len(kp)
    _ = len(ki)
    _ = len(kv)
    _ = len(rr)
    _ = len(cc)
    _ = len(vv)
    _ = len(w)
    _ = plan.edges
    _ = csc.edges
    _ = coo.edges


def run_checks() raises:
    forms_case()
    densify_case()
    widths_case()
    refusal_case()
    result_case()
    connectivity_case()
    print("sparse_admit_suite: PASS")
