# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF sparse.linalg's DIRECT SOLVES, MATRIX FUNCTIONS AND NORMS (lane w786, 2026-12-23): the table
"mojolearn.sparse.direct.v1", one `NativeDescriptorCall` per column (`sparse_direct_fn_v1[DEVICE]`: DEVICE False the host
column, True this library's GPU). core/schema/functions/sparse_linalg_direct.json describes the public functions over the
operations below; the work is decomposition/sparse_lu_run.mojo's and sparse_work_run.mojo's.

Searched before adding: no public name and no body factored a sparse matrix (the dense LUs are x_decomp/cells.mojo's and
structured_cells.mojo's `_band_lu`; the arithmetic of a step is shared with them, cholesky/trsm_cell.mojo).
`sparse_expm_action_v1` is not in the table: it is what linalg's entry (gemm/linalg_fn_entry.mojo `_expm_multiply`) calls
for a sparse A, an order past 16 or a matrix B, through its route row.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SD_ADDRESSES): 0, 1, 2 the arrays k = 0 .. 2 (a descriptor when the dtype word says sparse), 3 perm_r, 4
    perm_c (int32), 5 norm's axis as a list (float64), 6, 7, 8 the column's linalg, x_decomp and pkpd tables (the route's
    companions)
  ints (SD_INTS): 9 k the rank of array k, 9 k + 1 .. 9 k + 8 its extents, 27 + k its dtype; 30 .. 41 the operation's, as
    its function names them
  floats (SD_FLOATS): 0 .. 2 the operation's
THE RESULT: a RESULT this entry mints. The arithmetic is float64 on every column (core/d64_words.mojo says how a GPU
without it does it); an answer is float32 when every array of the call is, else float64, rounded once. norm and
onenormest answer float64, as SciPy does; expm float32, as linalg.expm.

ON THE HOST, ON EVERY COLUMN: the admission (the structure, the one conversion of the values, the scan for an infinity or
NaN), the ordering, the elimination tree and the rows' levels (serial by nature: each step reads the one before; they read
the structure and no value), and the packing of a sparse answer. EVERY NUMBER is computed where the call asked: a run
says where its launches were made, and `_served` refuses an answer made elsewhere.

SciPy 1.18.1's order of checks and its words are kept (scipy/sparse/linalg/_dsolve/linsolve.py, _norm.py, _onenormest.py,
_matfuncs.py). A singular matrix is refused with SciPy's words; its spsolve warns with them and answers NaN.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy
from core.d64_words import D64_ONE, D64_ZERO, dabs, dw, dv
from core.fn_entry_kit import (
    FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, fn_as_f32, fn_numbers, fn_shape_text, FnArray, FN_F32, FN_F64, FN_I32, FN_I64,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import result_at, result_release
from core.sparse_admit import sparse_densify, sparse_desc_read
from decomposition.sparse_lu_cells import LuArgs, SV_PLACE, SV_ZERO
from decomposition.sparse_lu_order import PERMC_COLAMD
from decomposition.sparse_lu_plan import LU_SINGULAR
from decomposition.sparse_lu_run import LU_PANEL, LU_RAN_DEVICE, LU_RAN_HOST, LU_RELAX, LuRules, SparseLu, lu_launch
from decomposition.sparse_matrix64 import (
    SpCsr, SpD64, SpI32, _of_dense, sp_admit, sp_fields, sp_given, sp_tasks, sp_turned, sp_words,
)
from decomposition.sparse_work_cells import FD_LEAST, FD_MOST
from decomposition.sparse_work_run import (
    OneNorm, WkFold, WkWords, expm_action, expm_shift, frobenius, line_norms, onenorm_estimate, onenorm_exact, permuted, tri_solve,
)
from decomposition.structured_fn_entry import SfArray, _array, _finite, _wide
from decomposition.structured_run import StWords, po_run, st_wait
from gemm.linalg_fn_entry import LINALG_FN_ADDRESSES, LINALG_FN_LIN, LINALG_FN_PKPD, LINALG_FN_XD, linalg_fn_expm_into
from spectral.seam_sparse_linalg import seam_sparse_linalg
from spectral.sparse_linalg_request import (
    SPARSE_SOLVE_SVDS, sparse_solve_floats, sparse_svds_addresses, sparse_svds_ints,
)

comptime SD_ABI = "mojolearn.sparse.direct.v1"
comptime SD_OPERATION_COUNT = 10
comptime SD_OPERATIONS = "0 spsolve -;1 splu -;2 spilu -;3 factorized -;4 splu_solve -;5 spsolve_triangular -;6 inv -;7 expm -;8 norm -;9 onenormest -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SD_ADDRESSES = 9
comptime SD_INTS = 42
comptime SD_FLOATS = 3

comptime SD_SPSOLVE = 0
comptime SD_SPLU = 1
comptime SD_SPILU = 2
comptime SD_FACTORIZED = 3
comptime SD_SPLU_SOLVE = 4
comptime SD_TRIANGULAR = 5
comptime SD_INV = 6
comptime SD_EXPM = 7
comptime SD_NORM = 8
comptime SD_ONENORMEST = 9

comptime _A_PERM_R = 3
comptime _A_PERM_C = 4
comptime _A_AXIS = 5
#: the slots the route row's companions fill: the linalg table, the x_decomp table, the pkpd table
comptime SD_LIN = 6
comptime SD_XD = 7
comptime SD_PKPD = 8
#: the operation's integers
comptime _Q = 30

comptime SX_ADDRESSES = 5
comptime SX_INTS = 4


def _served[DEVICE: Bool](ran: Int) raises:
    """An answer whose launches were made elsewhere than on the column asked for is refused. One compare a call."""
    if ran != (LU_RAN_DEVICE if DEVICE else LU_RAN_HOST):
        raise Error(String("RuntimeError: a mojolearn.sparse.linalg call was asked to run on the ")
            + ("GPU and ran on the CPU" if DEVICE else "CPU and ran on the GPU") + ": refused")


def _single(x: SfArray, who: String) raises -> Bool:
    """The array's numbers are float32."""
    if not sp_given(x):
        return x.dtype == FN_F32
    if x.rank() != 2:
        return False
    return sparse_desc_read(x.address, x.dims[0], x.dims[1], who).data_dtype == FN_F32


def _no_fields() -> FnResult:
    return FnResult(List[String](), List[Int]())


def _field(mut fields: FnResult, name: String, dtype: Int, shape: List[Int]) raises -> Int:
    """A new field: where its words go."""
    var which = fields.named(name.copy(), dtype)
    return fields.alloc(which, shape)


def _between(who: String, name: String, value: Float64) raises -> Float64:
    if not (value >= 0.0 and value <= 1.0):
        raise Error("ValueError: mojolearn." + who + ": " + name + " must be between 0 and 1")
    return value


# ---------------------------------------------------------------- the systems


def _nonzero_columns(words: SpD64, n: Int, width: Int) raises -> SpCsr:
    """The nonzeros of the columns of an n x width block, a column a row of the answer."""
    var made = SpI32(width + 1)
    var wp = words.at()
    var cp = made.at()
    var tasks = sp_tasks(width, n * width)
    var chunk = host_predict_chunk(width, tasks)

    def count(t: Int) {imm wp, imm cp, imm n, imm width, imm chunk}:
        for c in range(t * chunk, min((t + 1) * chunk, width)):  # parallel: this task's columns
            var kept = 0
            for r in range(n):
                if dabs(wp[r * width + c]) != D64_ZERO:
                    kept += 1
            cp[c + 1] = Int32(kept)

    host_parallelize(count, tasks)
    for c in range(width):  # driver-loop: prefix sum over columns (serial by nature: each offset needs the previous)
        made.host[c + 1] += made.host[c]
    var held = SpCsr(width, n, Int(made.host[width]))
    var ip = held.idx.at()
    var vp = held.val.at()

    def fill(t: Int) {imm wp, imm cp, imm ip, imm vp, imm n, imm width, imm chunk}:
        for c in range(t * chunk, min((t + 1) * chunk, width)):  # parallel: this task's columns
            var at = Int(cp[c])
            for r in range(n):
                if dabs(wp[r * width + c]) != D64_ZERO:
                    ip[at] = Int32(r)
                    vp[at] = wp[r * width + c]
                    at += 1

    host_parallelize(fill, tasks)
    swap(held.ptr, made)
    words.keep()  # read through their words above
    return held^


def _joined(mut parts: List[SpCsr], cols: Int) raises -> SpCsr:
    """Matrices of `cols` columns, one under the other."""
    var rows = 0
    var entries = 0
    for k in range(len(parts)):  # small-loop(the blocks of right sides)
        rows += parts[k].rows
        entries += parts[k].nnz()
    if entries > 2147483647:
        raise Error("MemoryError: mojolearn.sparse.linalg: the solution has more than 2^31 - 1 nonzeros")
    var made = SpCsr(rows, cols, entries)
    var row = 0
    var at = 0
    for k in range(len(parts)):  # small-loop(the blocks of right sides)
        var count = parts[k].nnz()
        for r in range(parts[k].rows):  # small-loop(one offset a right side)
            made.ptr.host[row + r + 1] = Int32(at) + parts[k].ptr.host[r + 1]
        if count > 0:
            made.idx.load(Int(parts[k].idx.at()), count, at)
            made.val.load(Int(parts[k].val.at()), count, at)
        parts[k].val.keep()  # read through its words above
        row += parts[k].rows
        at += count
    return made^


def _solve_sparse[DEVICE: Bool](mut lu: SparseLu[DEVICE], sides: SpCsr) raises -> SpCsr:
    """X of A X = B, B n x k given as its transpose `sides` (k rows): the nonzeros of X."""
    var n = lu.plan.n
    var k = sides.rows
    var most = lu.sides(k)
    lu.open_sides(most)
    var ptr = StWords[DType.int32, DEVICE](k + 1, Int(sides.ptr.at()))
    var idx = StWords[DType.int32, DEVICE](sides.nnz(), Int(sides.idx.at()))
    var val = StWords[DType.uint64, DEVICE](sides.nnz(), Int(sides.val.at()))
    var parts = List[SpCsr]()
    for first in range(0, k, most):  # driver-loop: over the blocks of right sides
        var width = min(most, k - first)
        var a = LuArgs(0, 0, 0, 0, 0, n, width, first)
        _ = lu_launch[SV_ZERO, 0, DEVICE](n * width, 1, a, lu.t.at(), idx.at(), ptr.at(), lu.v.at(), val.at(), lu.y.at(),
                                          lu.s.at())
        _ = lu_launch[SV_PLACE, 0, DEVICE](width, sides.nnz() // k + 1, a, lu.t.at(), idx.at(), ptr.at(), lu.v.at(),
                                           val.at(), lu.y.at(), lu.s.at())
        lu.solve(width)
        var words = SpD64(n * width, 0, False)
        lu.y.store(Int(words.at()), n * width)
        st_wait[DEVICE]()
        parts.append(_nonzero_columns(words, n, width))
    ptr.keep()  # read by launches the waits ended
    idx.keep()
    val.keep()
    sides.val.keep()
    return sp_turned(_joined(parts, n))


def _solve_dense[DEVICE: Bool](mut lu: SparseLu[DEVICE], b: List[Float64], k: Int, dst: Int, single: Bool) raises:
    """X of A X = B, B n x k by rows, to the field at dst."""
    var n = lu.plan.n
    var most = lu.sides(k)
    lu.open_sides(most)
    if most == k:
        lu.y.load(Int(b.unsafe_ptr()), n * k)
        lu.solve(k)
        if single:
            po_run[DType.uint32, DEVICE](lu.y.at(), n * k, dst)
        else:
            po_run[DType.uint64, DEVICE](lu.y.at(), n * k, dst)
        _ = len(b)  # read by the upload the wait ended
        return
    var given = SpD64(n * k, Int(b.unsafe_ptr()))
    _ = len(b)
    var found = SpD64(n * k, 0, False)
    var gp = given.at()
    var fp = found.at()
    for first in range(0, k, most):  # driver-loop: over the blocks of right sides
        var width = min(most, k - first)
        var block = SpD64(n * width, 0, False)
        var bp = block.at()
        var tasks = sp_tasks(n, n * width)
        var chunk = host_predict_chunk(n, tasks)

        def gather(t: Int) {imm gp, imm bp, imm n, imm k, imm width, imm first, imm chunk}:
            for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows of the caller's array
                for c in range(width):
                    bp[r * width + c] = gp[r * k + first + c]

        host_parallelize(gather, tasks)
        lu.y.load(Int(block.at()), n * width)
        lu.solve(width)
        var made = SpD64(n * width, 0, False)
        lu.y.store(Int(made.at()), n * width)
        st_wait[DEVICE]()
        block.keep()  # read by the upload the wait ended
        var mp = made.at()

        def scatter(t: Int) {imm fp, imm mp, imm n, imm k, imm width, imm first, imm chunk}:
            for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows of the answer
                for c in range(width):
                    fp[r * k + first + c] = mp[r * width + c]

        host_parallelize(scatter, tasks)
        made.keep()
    sp_words(fp, n * k, dst, single)
    given.keep()  # read and written through their words above
    found.keep()


def _square(x: SfArray, text: String) raises -> Int:
    """The order of a square matrix; `text` before the shape."""
    if x.rank() != 2 or x.dims[0] != x.dims[1]:
        raise Error(text)
    return x.dims[0]


def _spsolve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 permc_spec's code."""
    var who = String("sparse.linalg.spsolve")
    var x = _array(a, q, 0)
    var b = _array(a, q, 1)
    var n = _square(x, "ValueError: matrix must be square (has shape " + fn_shape_text(x.dims) + ")")
    if b.rank() < 1 or b.rank() > 2 or b.dims[0] != n:
        raise Error("ValueError: matrix - rhs dimension mismatch (" + fn_shape_text(x.dims) + " - "
            + (String(b.dims[0]) if b.rank() > 0 else String("a scalar")) + ")")
    var k = b.dims[1] if b.rank() == 2 else 1
    var single = _single(x, who) and _single(b, who)
    var rules = LuRules(q[_Q])
    rules.singular = String("RuntimeError: Matrix is exactly singular")
    var matrix = sp_admit(x, who)
    if sp_given(b) and k != 1:
        # SciPy: a sparse solution of a sparse matrix of right sides
        var sides = sp_turned(sp_admit(b, who))
        rules.singular = String(LU_SINGULAR)
        var solution = SpCsr(n, k, 0)
        if n > 0 and k > 0:
            var lu = SparseLu[DEVICE](matrix, sp_turned(matrix), rules)
            solution = _solve_sparse[DEVICE](lu, sides)
            _served[DEVICE](lu.ran)
        sp_fields(fields, "x", solution, single)
        return
    # a vector, (n,) or (n, 1), is answered (n,); a matrix with its shape
    var shape: List[Int] = [n]
    if k != 1:
        shape.append(k)
    var words: List[Float64]
    if sp_given(b):
        words = List[Float64](length=max(n, 1), fill=0.0)
        var column = sp_admit(b, who)
        for r in range(n):  # small-loop(one word a row of a sparse vector)
            if column.ptr.host[r + 1] > column.ptr.host[r]:
                words[r] = dv(column.val.host[Int(column.ptr.host[r])])
    else:
        _finite(b)
        words = _wide(b)
    var dst = _field(fields, "x", FN_F32 if single else FN_F64, shape)
    if n == 0 or k == 0:
        return
    var lu = SparseLu[DEVICE](matrix, sp_turned(matrix), rules)
    _solve_dense[DEVICE](lu, words, k, dst, single)
    _served[DEVICE](lu.ran)


def _factor[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """splu, spilu and factorized: 30 permc_spec's code, 31 relax (0 None), 32 panel_size (0 None), 33 diag_pivot_thresh
    given, 34 drop_tol given, 35 fill_factor given, 36 drop_rule's code; floats 0 diag_pivot_thresh, 1 drop_tol, 2
    fill_factor."""
    var names: List[String] = ["sparse.linalg.splu", "sparse.linalg.spilu", "sparse.linalg.factorized"]
    var who = names[operation - SD_SPLU].copy()
    var x = _array(a, q, 0)
    var n = _square(x, String("ValueError: can only factor square matrices"))
    if n == 0:
        raise Error("ValueError: mojolearn." + who + ": the matrix is empty")
    var single = _single(x, who)
    var rules = LuRules(PERMC_COLAMD)
    if operation != SD_FACTORIZED:
        rules.spec = q[_Q]
        rules.relax = min(q[_Q + 1], n) if q[_Q + 1] > 0 else LU_RELAX
        rules.panel = min(q[_Q + 2], n) if q[_Q + 2] > 0 else LU_PANEL
        if q[_Q + 3] != 0:
            rules.threshold = _between(who, "diag_pivot_thresh", f[0])
    if operation == SD_SPILU:
        if q[_Q + 3] == 0:
            rules.threshold = 0.1
        rules.drop = 1 if q[_Q + 6] != 0 else 2
        rules.drop_tol = _between(who, "drop_tol", f[1]) if q[_Q + 4] != 0 else 1e-4
        rules.fill_factor = f[2] if q[_Q + 5] != 0 else 10.0
        if not (rules.fill_factor >= 1.0):
            raise Error("ValueError: mojolearn." + who + ": fill_factor must be at least 1")
        if rules.drop == 2 and q[_Q + 2] > 1:
            raise Error("ValueError: mojolearn." + who + ": panel_size must be None or 1 with the drop rule 'column', "
                + "which keeps the largest entries of a whole row before the next column is taken")
    var matrix = sp_admit(x, who)
    var lu = SparseLu[DEVICE](matrix, sp_turned(matrix), rules)
    var low = SpCsr(1, 1, 0)
    var up = SpCsr(1, 1, 0)
    var perm_r = SpI32(n)
    var perm_c = SpI32(n)
    lu.factors(low, up, perm_r, perm_c)
    _served[DEVICE](lu.ran)
    sp_fields(fields, "L", low, single)
    sp_fields(fields, "U", up, single)
    perm_r.store(_field(fields, "perm_r", FN_I32, [n]), n)
    perm_c.store(_field(fields, "perm_c", FN_I32, [n]), n)
    var counts = StWords[DType.int64, False](3)
    counts.host[0] = Int64(low.nnz() + up.nnz())
    counts.host[1] = Int64(n)
    counts.host[2] = Int64(n)
    var shape = StWords[DType.int64, False](2, Int(counts.at() + 1))
    shape.store(_field(fields, "shape", FN_I64, [2]), 2)
    counts.store(_field(fields, "nnz", FN_I64, List[Int]()), 1)


def _permutation(address: Int, count: Int, n: Int, name: String) raises -> SpI32:
    """perm_r or perm_c: each of 0 .. n - 1 once."""
    var text = ("ValueError: mojolearn.sparse.linalg.splu_solve: " + name + " must hold each of 0 .. " + String(n - 1)
        + " once")
    if address == 0 or count != n:
        raise Error(text)
    var places = SpI32(n, address)
    var seen = List[Bool](length=n, fill=False)
    for k in range(n):  # small-loop(one test a row, at admission)
        var at = Int(places.host[k])
        if at < 0 or at >= n or seen[at]:
            raise Error(text)
        seen[at] = True
    return places^


def _triangle(a: SpCsr, lower: Bool, unit: Bool, other: String) raises:
    """`a` has no nonzero on the other side of its diagonal (`other` before the place in the refusal), and none missing on
    it unless `unit`. SciPy's order: the diagonal first."""
    var n = a.rows
    var tasks = sp_tasks(n, a.nnz() + n)
    var chunk = host_predict_chunk(n, tasks)
    var found = SpI32(3 * tasks)  # a task's: 1 a zero diagonal; 1 + the row and 1 + the column of an entry outside
    var pp = a.ptr.at()
    var ip = a.idx.at()
    var vp = a.val.at()
    var fp = found.at()

    def part(t: Int) {imm pp, imm ip, imm vp, imm fp, imm lower, imm unit, imm n, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows
            var own = unit
            for e in range(Int(pp[r]), Int(pp[r + 1])):
                if dabs(vp[e]) == D64_ZERO:
                    continue
                var c = Int(ip[e])
                if c == r:
                    own = True
                elif (c < r) != lower and fp[3 * t + 1] == Int32(0):
                    fp[3 * t + 1] = Int32(r + 1)
                    fp[3 * t + 2] = Int32(c + 1)
            if not own:
                fp[3 * t] = Int32(1)

    host_parallelize(part, tasks)
    a.val.keep()  # read through its words above
    for t in range(tasks):  # small-loop(the tasks' answers)
        if found.host[3 * t] != Int32(0):
            raise Error("LinAlgError: A is singular: zero entry on diagonal.")
    for t in range(tasks):  # small-loop(the tasks' answers)
        if found.host[3 * t + 1] != Int32(0):
            raise Error("LinAlgError: " + other + "[" + String(Int(found.host[3 * t + 1]) - 1) + ", "
                + String(Int(found.host[3 * t + 2]) - 1) + "] is nonzero.")


def _sides(b: SfArray, n: Int) raises -> List[Float64]:
    """A right side's words, (n,) or (n, k), n k >= 1."""
    _finite(b)
    return _wide(b)


def _publish[DEVICE: Bool](mut y: StWords[DType.uint64, DEVICE], count: Int, dst: Int, single: Bool) raises:
    if single:
        po_run[DType.uint32, DEVICE](y.at(), count, dst)
    else:
        po_run[DType.uint64, DEVICE](y.at(), count, dst)


def _splu_solve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """Arrays 0 L, 1 U, 2 rhs; 30 trans' code (0 'N', 1 'T', 2 'H', the same for real numbers), 31 perm_r's length, 32
    perm_c's."""
    var who = String("sparse.linalg.splu_solve")
    var x = _array(a, q, 0)
    var u = _array(a, q, 1)
    var b = _array(a, q, 2)
    var n = _square(x, String("ValueError: mojolearn.sparse.linalg.splu_solve: L must be a square matrix"))
    if n == 0 or u.rank() != 2 or u.dims[0] != n or u.dims[1] != n:
        raise Error("ValueError: mojolearn.sparse.linalg.splu_solve: L and U must be square matrices of one order")
    var perm_r = _permutation(a[_A_PERM_R], q[_Q + 1], n, "perm_r")
    var perm_c = _permutation(a[_A_PERM_C], q[_Q + 2], n, "perm_c")
    if b.rank() < 1 or b.rank() > 2 or b.dims[0] != n:
        raise Error("ValueError: b is of incompatible size")
    var single = _single(x, who) and _single(u, who) and b.dtype == FN_F32
    var low = sp_admit(x, who)
    var up = sp_admit(u, who)
    _triangle(low, True, True, "mojolearn.sparse.linalg.splu_solve: L is not lower triangular: L")
    _triangle(up, False, False, "mojolearn.sparse.linalg.splu_solve: U is not upper triangular: U")
    var k = b.dims[1] if b.rank() == 2 else 1
    var dst = _field(fields, "x", FN_F32 if single else FN_F64, b.dims)
    if k == 0:
        return
    var words = _sides(b, n)
    var given = StWords[DType.uint64, DEVICE](n * k, Int(words.unsafe_ptr()))
    var blank = SpCsr(1, 1, 0)
    var run = WkWords[DEVICE](blank)
    var turned = q[_Q] != 0
    if turned:
        # A^T = Pc U^T L^T Pr
        low = sp_turned(low)
        up = sp_turned(up)
        swap(perm_r, perm_c)
    var y = permuted[True, DEVICE](run, perm_r, given, k)
    _ = len(words)  # read by the upload the wait ended, as the blank matrix is
    blank.val.keep()
    var ran: Int
    if turned:
        ran = tri_solve[DEVICE](up, True, False, y, k)
        _served[DEVICE](ran)
        ran = tri_solve[DEVICE](low, False, True, y, k)
    else:
        ran = tri_solve[DEVICE](low, True, True, y, k)
        _served[DEVICE](ran)
        ran = tri_solve[DEVICE](up, False, False, y, k)
    _served[DEVICE](ran)
    var solution = permuted[False, DEVICE](run, perm_c, y, k)
    _publish[DEVICE](solution, n * k, dst, single)


def _spsolve_triangular[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 lower, 31 unit_diagonal."""
    var who = String("sparse.linalg.spsolve_triangular")
    var x = _array(a, q, 0)
    var b = _array(a, q, 1)
    var n = _square(x, "ValueError: A must be a square matrix but its shape is " + fn_shape_text(x.dims) + ".")
    var lower = q[_Q] != 0
    var unit = q[_Q + 1] != 0
    var single = _single(x, who) and b.dtype == FN_F32
    var matrix = sp_admit(x, who)
    if n > 0:
        _triangle(matrix, lower, unit, "A is not triangular: A")
    if b.rank() < 1 or b.rank() > 2:
        raise Error("ValueError: b must have 1 or 2 dims but its shape is " + fn_shape_text(b.dims) + ".")
    if b.dims[0] != n:
        raise Error("ValueError: The size of the dimensions of A must be equal to the size of the first dimension of b but "
            + "the shape of A is " + fn_shape_text(x.dims) + " and the shape of b is " + fn_shape_text(b.dims) + ".")
    var k = b.dims[1] if b.rank() == 2 else 1
    var dst = _field(fields, "x", FN_F32 if single else FN_F64, b.dims)
    if n == 0 or k == 0:
        return
    var words = _sides(b, n)
    var y = StWords[DType.uint64, DEVICE](n * k, Int(words.unsafe_ptr()))
    var ran = tri_solve[DEVICE](matrix, lower, unit, y, k)
    _ = len(words)  # read by the upload the wait ended
    _served[DEVICE](ran)
    _publish[DEVICE](y, n * k, dst, single)


def _inv[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """SciPy's: A X = I with I sparse."""
    var who = String("sparse.linalg.inv")
    var x = _array(a, q, 0)
    if not sp_given(x):
        raise Error("TypeError: Input must be a sparse arrays")
    var n = _square(x, "ValueError: matrix must be square (has shape " + fn_shape_text(x.dims) + ")")
    var single = _single(x, who)
    var solution = SpCsr(n, n, 0)
    if n > 0:
        var matrix = sp_admit(x, who)
        var lu = SparseLu[DEVICE](matrix, sp_turned(matrix), LuRules(PERMC_COLAMD))
        var ones = SpCsr(n, n, n)
        for r in range(n):  # small-loop(the identity's entries)
            ones.ptr.host[r + 1] = Int32(r + 1)
            ones.idx.host[r] = Int32(r)
            ones.val.host[r] = D64_ONE
        solution = _solve_sparse[DEVICE](lu, ones)
        _served[DEVICE](lu.ran)
    sp_fields(fields, "Ainv", solution, single)


# ---------------------------------------------------------------- functions and norms


def _expm(a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """linalg.expm's body (gemm/linalg_fn_entry.mojo `linalg_fn_expm_into`) on the column's own tables, its answer stored
    as A is: the exponential of a connected matrix has no zeros, so nothing would be saved by a sparse body."""
    var x = _array(a, q, 0)
    var n = _square(x, String("ValueError: expected a square matrix"))
    if n > 0 and n > 2147483647 // n:
        raise Error("NotImplementedError: mojolearn.sparse.linalg.expm: the exponential is a full matrix, computed as one: "
            + "at most 46340 rows; expm_multiply gives its product with a matrix for a larger A")
    var extents: List[Int] = [n, n]
    var answer = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
    if n > 0:
        var words = List[Float32]()
        if sp_given(x):
            _ = sparse_densify(sparse_desc_read(x.address, n, n, "sparse.linalg.expm"), "sparse.linalg.expm", words)
        else:
            var narrow = fn_as_f32(FnArray(x.address, x.dtype, extents.copy()))
            words = List[Float32](length=n * n, fill=Float32(0.0))
            unsafe_memcpy(dest=words.unsafe_ptr(), src=FnF32Ptr(unsafe_from_address=narrow.address), count=n * n)
            _ = len(narrow.held)  # read through its address above
        var own = List[Int](length=LINALG_FN_ADDRESSES, fill=0)
        own[LINALG_FN_LIN] = a[SD_LIN]
        own[LINALG_FN_XD] = a[SD_XD]
        own[LINALG_FN_PKPD] = a[SD_PKPD]
        linalg_fn_expm_into(FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), Int(words.unsafe_ptr()), answer, 1, n)
        _ = len(own)  # read through their addresses above
        _ = len(words)
    if sp_given(x):
        var made = _of_dense(SfArray(Int(answer.unsafe_ptr()), FN_F32, extents^), n, n)
        _ = len(answer)  # read through its address above
        sp_fields(fields, "expm", made, True)
        return
    var dst = _field(fields, "expm", FN_F32, extents)
    unsafe_memcpy(dest=FnF32Ptr(unsafe_from_address=dst), src=answer.unsafe_ptr(), count=n * n)


def _spectral_norm(a: FnIntPtr, x: SfArray) raises -> Float64:
    """The largest singular value: sparse.linalg.svds' (k = 1), on the column's own table; float32."""
    var handle = seam_sparse_linalg(SPARSE_SOLVE_SVDS, sparse_svds_addresses(x.address, a[SD_XD]),
                                    sparse_svds_ints(x.dtype, x.dims[0], x.dims[1], 1),
                                    sparse_solve_floats(0.0, 0.0, 0.0, 0.0))
    var value = 0.0
    try:
        var held = result_at(handle)
        for k in range(len(held[].arrays)):  # small-loop(the RESULT's fields)
            if held[].arrays[k].name == "s":
                value = Float64(held[].arrays[k].data.unsafe_ptr().bitcast[Float32]()[0])
    finally:
        result_release(handle)
    return value


def _scalar(mut fields: FnResult, name: String, value: Float64) raises:
    var word = SpD64(1)
    word.host[0] = dw(value)
    word.store(_field(fields, name, FN_F64, List[Int]()), 1)


def _axis_text(axes: List[Int], pair: Bool) -> String:
    return fn_shape_text(axes) if pair else "(" + String(axes[0]) + ",)"


def _norm[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """30 ord's form (0 None, 1 a number, 2 'fro' or 'f'), 31 axis' form (0 None, 1 an int, 2 a list), 32 the int, 33 the
    list's length; float 0 ord."""
    var who = String("sparse.linalg.norm")
    var x = _array(a, q, 0)
    if not sp_given(x):
        raise Error("TypeError: input is not sparse. use mojolearn.linalg.norm")
    var form = q[_Q]
    var order = f[0]
    var axes = List[Int]()
    if q[_Q + 1] == 0:
        axes = [0, 1]
    elif q[_Q + 1] == 1:
        axes.append(q[_Q + 2])
    else:
        var given = fn_numbers(a[_A_AXIS], q[_Q + 3])
        for k in range(len(given)):  # small-loop(the axes)
            if given[k] != Float64(Int(given[k])):
                raise Error("TypeError: 'axis' must be None, an integer or a tuple of integers")
            axes.append(Int(given[k]))
    if len(axes) != 1 and len(axes) != 2:
        raise Error("ValueError: Improper number of dimensions to norm.")
    for k in range(len(axes)):  # small-loop(one axis or two)
        if axes[k] < -2 or axes[k] >= 2:
            raise Error("ValueError: Invalid axis " + _axis_text(axes, len(axes) == 2) + " for an array with shape "
                + fn_shape_text(x.dims))
    var first = axes[0] + 2 if axes[0] < 0 else axes[0]
    if len(axes) == 1:
        # a vector norm of every row (axis 1) or column (axis 0)
        if form == 2 or order != order:
            raise Error("ValueError: Invalid norm order for vectors.")
        var matrix = sp_admit(x, who)
        if first == 0:
            matrix = sp_turned(matrix)
        var dst = _field(fields, "n", FN_F64, [matrix.rows])
        if matrix.rows == 0:
            return
        var run = WkWords[DEVICE](matrix)
        var found = line_norms[DEVICE](run, matrix, 2.0 if form == 0 else order)
        _publish[DEVICE](found, matrix.rows, dst, False)
        matrix.val.keep()  # read by the upload the wait ended
        _served[DEVICE](run.ran)
        return
    var second = axes[1] + 2 if axes[1] < 0 else axes[1]
    if first == second:
        raise Error("ValueError: Duplicate axes given.")
    if form == 1 and order == -2.0:
        raise Error("NotImplementedError: mojolearn.sparse.linalg.norm: ord=-2, the smallest singular value, is not "
            + "implemented for a sparse matrix (nor is it in SciPy); mojolearn.linalg.norm takes it of a dense one")
    var infinite = order == Float64.INFINITY or order == -Float64.INFINITY
    if form == 1 and not infinite and order != 1.0 and order != -1.0 and order != 2.0:
        raise Error("ValueError: Invalid norm order for matrices.")
    if form == 1 and min(x.dims[0], x.dims[1]) == 0:
        raise Error("ValueError: zero-size array to reduction operation maximum which has no identity")
    if form == 1 and order == 2.0 and min(x.dims[0], x.dims[1]) > 1:
        _scalar(fields, "n", _spectral_norm(a, x))
        return
    var matrix = sp_admit(x, who)
    if form != 1 or order == 2.0:
        # (of one row or one column the largest singular value is the Frobenius norm)
        var run = WkWords[DEVICE](matrix)
        var value = frobenius[DEVICE](run, matrix)
        matrix.val.keep()
        _served[DEVICE](run.ran)
        _scalar(fields, "n", value)
        return
    # the sums along `first` for ord 1 and -1, along `second` for the infinities: along the rows they are the columns'
    if (second if infinite else first) == 0:
        matrix = sp_turned(matrix)
    var run = WkWords[DEVICE](matrix)
    var sums = line_norms[DEVICE](run, matrix, 1.0)
    var fold = WkFold[DEVICE](matrix.rows)
    var value = dv(fold.fold[FD_MOST](run, sums.at(), matrix.rows) if order > 0.0
                   else fold.fold[FD_LEAST](run, sums.at(), matrix.rows))
    sums.keep()  # read by launches the wait ended, as the matrix is
    matrix.val.keep()
    _served[DEVICE](run.ran)
    _scalar(fields, "n", value)


def _onenormest[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 t, 31 itmax, 32 compute_v, 33 compute_w."""
    var who = String("sparse.linalg.onenormest")
    var x = _array(a, q, 0)
    var n = _square(x, String("ValueError: expected the operator to act like a square matrix"))
    if n == 0:
        raise Error("ValueError: mojolearn.sparse.linalg.onenormest: the matrix is empty")
    var t = q[_Q]
    if q[_Q + 1] < 2:
        raise Error("ValueError: at least two iterations are required")
    if t < 1:
        raise Error("ValueError: at least one column is required")
    var matrix = sp_admit(x, who)
    var turned = sp_turned(matrix)
    var found: OneNorm
    if t >= n:
        found = onenorm_exact[DEVICE](matrix, turned)
    else:
        found = onenorm_estimate[DEVICE](matrix, turned, t, q[_Q + 1])
    _served[DEVICE](found.ran)
    _scalar(fields, "est", found.estimate)
    if q[_Q + 2] != 0:
        sp_words(found.v.at(), n, _field(fields, "v", FN_F64, [n]), False)
        found.v.keep()
    if q[_Q + 3] != 0:
        sp_words(found.w.at(), n, _field(fields, "w", FN_F64, [n]), False)
        found.w.keep()


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    if operation == SD_SPSOLVE:
        _spsolve[DEVICE](a, q, fields)
    elif operation == SD_SPLU or operation == SD_SPILU or operation == SD_FACTORIZED:
        _factor[DEVICE](operation, a, q, f, fields)
    elif operation == SD_SPLU_SOLVE:
        _splu_solve[DEVICE](a, q, fields)
    elif operation == SD_TRIANGULAR:
        _spsolve_triangular[DEVICE](a, q, fields)
    elif operation == SD_INV:
        _inv[DEVICE](a, q, fields)
    elif operation == SD_EXPM:
        _expm(a, q, fields)
    elif operation == SD_NORM:
        _norm[DEVICE](a, q, f, fields)
    else:
        _onenormest[DEVICE](a, q, fields)


def sparse_direct_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.direct.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SD_ADDRESSES or np != SD_INTS or nf != SD_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg direct entry: the request layout differs")
        if operation < 0 or operation >= SD_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg direct entry: unknown operation " + String(operation))
        var fields = _no_fields()
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                     FnF64Ptr(unsafe_from_address=ff), fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- exp(t A) B, for linalg's entry


def _with_input(a: SpCsr, u: List[Float64], k: Int) raises -> SpCsr:
    """[[A, U], [0, 0]], U n x k: exp(t of it) [B; I] is exp(t A) B and the integral of exp(s A) U over 0 .. t."""
    var n = a.rows
    var entries = a.nnz()
    for i in range(n * k):  # small-loop(the constant input, a vector or a few)
        if u[i] != 0.0:
            entries += 1
    var made = SpCsr(n + k, n + k, entries)
    var at = 0
    for r in range(n + k):  # small-loop(the rows, copied once a call)
        if r < n:
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                made.idx.host[at] = a.idx.host[e]
                made.val.host[at] = a.val.host[e]
                at += 1
            for c in range(k):
                if u[r * k + c] != 0.0:
                    made.idx.host[at] = Int32(n + c)
                    made.val.host[at] = dw(u[r * k + c])
                    at += 1
        made.ptr.host[r + 1] = Int32(at)
    return made^


def _expm_multiply[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises:
    """addresses: 0 A (sparse, or n x n float32 words), 1 B (n x k float32 words), 2 U (as B; 0: none), 3 the times
    (float64), 4 the answer (times x n x k float32 words); ints: 0 A's dtype word, 1 n, 2 k, 3 the times' count."""
    var n = q[1]
    var k = q[2]
    var times = fn_numbers(a[3], q[3])
    var extents: List[Int] = [n, n]
    var matrix = sp_admit(SfArray(a[0], q[0], extents^), "sparse.linalg.expm_multiply")
    var given: List[Int] = [n * k]
    var b = _wide(SfArray(a[1], FN_F32, given^))
    var rows = n
    if a[2] != 0:
        var beside: List[Int] = [n * k]
        matrix = _with_input(matrix, _wide(SfArray(a[2], FN_F32, beside^)), k)
        rows = n + k
    var words = SpD64(rows * k)
    if n * k > 0:
        words.load(Int(b.unsafe_ptr()), n * k)
    _ = len(b)  # read through its address above
    if rows > n:
        for c in range(k):  # small-loop(the identity beside B)
            words.host[(n + c) * k + c] = D64_ONE
    var turned = sp_turned(matrix)
    var norm = 0.0
    var mean = expm_shift[DEVICE](turned, norm)
    var found = StWords[DType.uint64, DEVICE](rows * k, 0, False)
    for i in range(len(times)):  # driver-loop: over the times
        var ran = expm_action[DEVICE](matrix, norm, mean, times[i], Int(words.at()), k, found)
        _served[DEVICE](ran)
        po_run[DType.uint32, DEVICE](found.at(), n * k, a[4] + 4 * i * n * k)
    words.keep()  # read by the uploads the waits ended


def sparse_expm_action_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """exp(t A) B on the column DEVICE names, for gemm/linalg_fn_entry.mojo (module note)."""
    try:
        if na != SX_ADDRESSES or np != SX_INTS or not aa or not pp:
            raise Error("RuntimeError: mojolearn.sparse.linalg exponential entry: the request layout differs")
        _expm_multiply[DEVICE](FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
