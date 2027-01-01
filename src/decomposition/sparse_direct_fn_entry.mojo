# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF sparse.linalg's DIRECT SOLVES, MATRIX FUNCTIONS AND NORMS (lanes w786 and w791, 2026-12-23): the table
"mojolearn.sparse.direct.v1", one `NativeDescriptorCall` per column (`sparse_direct_fn_v1[DEVICE]`: DEVICE False the host
column, True this library's GPU). core/schema/functions/sparse_linalg_direct.json describes the public functions over the
operations below; the work is that of decomposition/sparse_square_run.mojo (a factorization and its solves),
sparse_column_lu_run.mojo (spilu), sparse_work_run.mojo, sparse_algebra_run.mojo (expm, matrix_power) and
sparse_spectral_run.mojo (norm's ord 2 and -2).

Searched before adding: no public name and no body factored a sparse matrix (the dense LUs are x_decomp/cells.mojo's and
structured_cells.mojo's `_band_lu`; the arithmetic of a step is shared with them, cholesky/trsm_cell.mojo).
`sparse_expm_action_v1` is not in the table: it is what linalg's entry (gemm/linalg_fn_entry.mojo `_expm_multiply`) calls
for a sparse A, an order past 16 or a matrix B, through its route row.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SD_ADDRESSES): 0, 1, 2 the arrays k = 0 .. 2 (a descriptor when the dtype word says sparse), 3 perm_r, 4
    perm_c (int32), 5 norm's axis as a list (float64) or spilu's drop_rule (its text), 6, 7, 8 the column's linalg, x_decomp
    and pkpd tables (the route's companions)
  ints (SD_INTS): 9 k the rank of array k, 9 k + 1 .. 9 k + 8 its extents, 27 + k its dtype; 30 .. 41 the operation's, as
    its function names them
  floats (SD_FLOATS): 0 .. 2 the operation's
THE RESULT: a RESULT this entry mints. The arithmetic is float64 on every column (core/d64_words.mojo says how a GPU
without it does it); an answer is float32 when every array of the call is, else float64, rounded once. norm and
onenormest answer float64, as SciPy does; expm of a dense array float32, as linalg.expm.

ON THE HOST, ON EVERY COLUMN: the admission (the structure, the one conversion of the values, the scan for an infinity or
NaN), the ordering and the elimination tree (they read the structure and no value, and say why they are serial in their
own files), and the packing of a sparse answer. EVERY NUMBER is computed where the call asked: a run
says where its launches were made, and `_served` refuses an answer made elsewhere. THE RECORD of splu, spilu and
factorized, their field `execution` (three int32, the same on every column, so no digest differs by the device): 1, the
numbers were made on the device asked for; 1, the ordering and the elimination tree were made on the host's cores; the
levels of the tree, each one round of independent work. Every call that orders a matrix says it in a notice on a GPU library
too (core/host_ran.mojo), which a session's record reads: splu, spilu, factorized, spsolve, inv, expm of a sparse array and
norm's ord -2.

SciPy 1.18.1's order of checks and its words are kept (scipy/sparse/linalg/_dsolve/linsolve.py, _norm.py, _onenormest.py,
_matfuncs.py). A singular matrix: spsolve of a dense b warns 'Matrix is exactly singular' and answers NaN, every other
factorization raises 'Factor is exactly singular', as SciPy's.

ON THE DEVICE (lane w913b). A dense right side of spsolve, splu_solve and spsolve_triangular and laplacian_nd_apply's x are
read where a session has them, and the answer stays there (decomposition/sparse_sides.mojo); is_sptriangular and spbandwidth
read a dense matrix there and leave a sparse one's values there unread; expm_multiply reads every array there
(decomposition/sparse_series.mojo). A DENSE MATRIX on the device (lane w1283) is read there by spsolve_triangular and
splu_solve (the triangle's test, the nonzeros, the levels of the rows), matrix_power, whose three arrays stay there, and
onenormest. The factorizations, spsolve, splu, spilu and factorized, leave its values there and bring its STRUCTURE home once,
counted: the ordering and the elimination tree are made of it on the host, each pivot of an ordering following the ones
before it, and splu's factors, a sparse answer, are packed there for the next solve's admission. A SPARSE matrix' values on
the device are read there by all of these, by inv and by norm: its index arrays, host arrays, are put in order on the host, and
the values follow them on the device; a sparse b of spsolve is put in order and scattered into the right sides the same way, and
expm's, norm's and inv's answers stay there, as spsolve's of such a b does (decomposition/sparse_solution.mojo packs a sparse one). They come home once, counted, for one factor of splu_solve beside a host one.

CARE: once per call. No state: a second binary compiling this file holds nothing. What a caller keeps, a factorization's RESULT
given back to splu_solve as `factor`, is the RESULT's own (decomposition/sparse_factor_handle.mojo)."""
from std.math import inf
from std.memory import unsafe_memcpy
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dabs, dw, dv
from core.device_lent import LentAnswers, device_words_copy
from core.device_write import DEVICE_ARRAY_BIT
from core.entry_table import EntryRef
from core.float_text import decimal_float64
from core.fn_entry_kit import (
    FnF32, FnF32Ptr, FnF64Ptr, FnIntPtr, FnResult, fn_as_f32, fn_numbers, fn_shape_text, fn_text, FnArray, FN_F32, FN_F64,
    FN_I32, FN_I64, FN_U8,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_dtypes import MEMBER_I8, MEMBER_U32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_MATRIX_RANK, MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_desc_read
from decomposition.laplacian_nd import (
    Grid, GridModes, GridRows, grid_csr, grid_dense, grid_dense_fits, grid_dense_there, grid_fits, grid_product, grid_product_there,
    grid_values, grid_vectors, whole_out,
)
from decomposition.operator_times import OperatorTimes
from decomposition.sparse_algebra_run import SpMat, sp_expm, sp_expm_there, sp_power, sp_power_of
from decomposition.sparse_column_lu_run import (
    ColumnRules, DROP_AREA, DROP_COLUMN, DROP_NONE, DROP_PROWS, column_lu,
)
from core.native_json_value import (
    JSON_ARRAY, JSON_FALSE, JSON_NULL, JSON_NUMBER, JSON_OBJECT, JSON_STRING, JSON_TRUE, JsonDoc, json_parse_unique,
)
from decomposition.sparse_lu_order import PERMC_AUTO, PERMC_SYMMETRIC
from decomposition.sparse_lu_plan import LU_SINGULAR
from decomposition.sparse_lu_run import LU_PANEL, LU_RAN_DEVICE, LU_RAN_HOST, LU_RELAX, LuRules
from decomposition.sparse_matrix64 import (
    SpCsr, SpD64, SpI32, sp_admit, sp_fields, sp_given, sp_identity, sp_send, sp_sent, sp_sent64, sp_tasks, sp_turned, sp_words,
)
from decomposition.sparse_series import dense_structure, dense_words, series_sides, sparse_pair, sparse_structure, sparse_words
from decomposition.sparse_sides import (
    HomeSides, dense_reach, dense_triangle, places_out, sides_finite, sides_in, sides_nan, sides_out, sides_there, sparse_lies,
    words_triangle,
)
from decomposition.sparse_solution import solved_sparse_there
from decomposition.sparse_spectral_run import singular_value
from decomposition.sparse_factor_handle import (
    FACTOR_FREE, factor_attached, factor_freed, factor_given, factor_holder, factor_taken,
)
from decomposition.sparse_square_run import FactorPlan, SquareSolver, factor_solve_there
from decomposition.sparse_work_cells import FD_LEAST, FD_MOST
from decomposition.sparse_work_run import (
    OneNorm, WkFold, WkWords, expm_action, expm_shift, frobenius, frobenius_word, line_norms, onenorm_estimate, onenorm_exact,
    onenorm_of_operator, onenorm_there, reach, tri_solve, tri_solve_there,
)
from decomposition.structured_fn_entry import SfArray, _array, _finite, _numbers, _wide
from decomposition.structured_run import StWords
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import (
    LINALG_FN_LIN, LINALG_FN_OWN_WORDS, LINALG_FN_PKPD, LINALG_FN_XD, linalg_fn_expm_into, linalg_fn_expm_there,
)
from operators.words import (
    OW_BOTH, OperatorView, operator_admit, operator_as_matrix, operator_held_dense, operator_needs,
)

comptime SD_ABI = "mojolearn.sparse.direct.v1"
comptime SD_OPERATION_COUNT = 18
comptime SD_OPERATIONS = "0 spsolve -;1 splu -;2 spilu -;3 factorized -;4 splu_solve -;5 spsolve_triangular -;6 inv -;7 expm -;8 norm -;9 onenormest -;10 is_sptriangular -;11 spbandwidth -;12 matrix_power -;13 laplacian_nd_apply -;14 laplacian_nd_toarray -;15 laplacian_nd_tosparse -;16 laplacian_nd_eigenvalues -;17 laplacian_nd_eigenvectors -"  # (the operations as text: tools/ops/check_hand_numbers.py)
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
comptime SD_IS_TRIANGULAR = 10
comptime SD_BANDWIDTH = 11
comptime SD_MATRIX_POWER = 12
#: LaplacianNd's (lane w804): its product, the matrix dense and sparse, its eigenvalues and its eigenvectors
comptime SD_LAPLACIAN_APPLY = 13
comptime SD_LAPLACIAN_DENSE = 14
comptime SD_LAPLACIAN_SPARSE = 15
comptime SD_LAPLACIAN_VALUES = 16
comptime SD_LAPLACIAN_VECTORS = 17

comptime _A_PERM_R = 3
comptime _A_PERM_C = 4
comptime _A_AXIS = 5
comptime _A_RULE = 5
comptime _A_OPTIONS = 1  # (splu and spilu take one array)
#: the slots the route row's companions fill: the linalg table, the x_decomp table, the pkpd table
comptime SD_LIN = 6
comptime SD_XD = 7
comptime SD_PKPD = 8
#: the operation's integers
comptime _Q = 30

comptime SX_ADDRESSES = 5
comptime SX_INTS = 6


def _served[DEVICE: Bool](ran: Int) raises:
    """An answer whose launches were made elsewhere than on the column asked for is refused. One compare a call."""
    if ran != (LU_RAN_DEVICE if DEVICE else LU_RAN_HOST):
        raise Error(String("RuntimeError: a mojolearn.sparse.linalg call was asked to run on the ")
            + ("GPU and ran on the CPU" if DEVICE else "CPU and ran on the GPU") + ": refused")


def _ordered_here(mut fields: FnResult, who: String):
    """On a GPU library, the call's notice that a factorization's ordering was made on the CPU (module note)."""
    comptime if HOST_RAN_REPORTS:
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text(who.copy(),
            String("the ordering of the columns and the elimination tree"),
            String("each pivot of the ordering follows the ones taken before it; every number is made on the device")))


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


def _answer_field(mut answers: LentAnswers, mut fields: FnResult, name: String, dtype: Int, shape: List[Int]) raises -> Int:
    """`_field`, whose words stay on the device in a call that was lent its right side."""
    var which = fields.named(name.copy(), dtype)
    return answers.alloc(fields, which, shape)


def _scalar(mut fields: FnResult, name: String, value: Float64) raises:
    var word = SpD64(1)
    word.host[0] = dw(value)
    word.store(_field(fields, name, FN_F64, List[Int]()), 1)


def _count(mut fields: FnResult, name: String, value: Int) raises:
    var word = StWords[DType.int64, False](1)
    word.host[0] = Int64(value)
    word.store(_field(fields, name, FN_I64, List[Int]()), 1)


def _truth(mut fields: FnResult, name: String, value: Bool) raises:
    var word = StWords[DType.uint8, False](1)
    word.host[0] = UInt8(1 if value else 0)
    word.store(_field(fields, name, FN_U8, List[Int]()), 1)


def _between(who: String, name: String, value: Float64) raises -> Float64:
    if not (value >= 0.0 and value <= 1.0):
        raise Error("ValueError: mojolearn." + who + ": " + name + " must be between 0 and 1")
    return value


# ---------------------------------------------------------------- the systems


def _square(x: SfArray, text: String) raises -> Int:
    """The order of a square matrix; `text` before the shape."""
    if x.rank() != 2 or x.dims[0] != x.dims[1]:
        raise Error(text)
    return x.dims[0]


def _matrix[DEVICE: Bool](x: SfArray, there: Bool, who: String) raises -> SpCsr:
    """A square matrix to factor: the host's admission, or of one whose values lie on the device (`there`: a dense one) its structure,
    for the ordering, with its values left there (decomposition/sparse_series.mojo `dense_structure`, `sparse_structure`)."""
    comptime if DEVICE:
        if there:
            return dense_structure[DEVICE](_lying(x))
        if sparse_lies(x):
            return sparse_structure[DEVICE](x, who, False)
    return sp_admit(x, who)


def _lying(x: SfArray) -> SfArray:
    """The array, whose mark `sides_there` took off, said to lie on the device."""
    return SfArray(x.address, x.dtype, x.dims.copy(), True)


def _spsolve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 permc_spec's code."""
    var who = String("sparse.linalg.spsolve")
    var x = _array(a, q, 0)
    var b = _array(a, q, 1)
    var there = sides_there(b)
    var x_there = sides_there(x)
    var lies = False  # (a sparse b's values lie on the device: they are ordered, summed and scattered there)
    comptime if DEVICE:
        lies = sparse_lies(b)
    var home = HomeSides()  # (one of no entry: its descriptor's mark taken off)
    comptime if DEVICE:
        if not lies:
            home.take(b)
    var n = _square(x, "ValueError: matrix must be square (has shape " + fn_shape_text(x.dims) + ")")
    if b.rank() < 1 or b.rank() > 2 or b.dims[0] != n:
        raise Error("ValueError: matrix - rhs dimension mismatch (" + fn_shape_text(x.dims) + " - "
            + (String(b.dims[0]) if b.rank() > 0 else String("a scalar")) + ")")
    var k = b.dims[1] if b.rank() == 2 else 1
    var single = _single(x, who) and _single(b, who)
    var matrix = _matrix[DEVICE](x, x_there, who)
    var sides = SpCsr(1, 1, 0)
    comptime if DEVICE:
        if lies:
            sides = sparse_structure[DEVICE](b, who, True)
    if sp_given(b) and k != 1:
        # SciPy: a sparse solution of a sparse matrix of right sides
        if not lies:
            sides = sp_turned(sp_admit(b, who))
        home.keep()
        var solution = SpCsr(n, k, 0)
        if n > 0 and k > 0:
            var lu = SquareSolver[DEVICE](matrix, sp_turned(matrix), LuRules(q[unsafe_offset=_Q]))
            _served[DEVICE](lu.ran)
            _ordered_here(fields, who)
            if lu.singular:
                raise Error(LU_SINGULAR)
            comptime if DEVICE:
                if lies:  # (what it answers stays, as of a dense b that was lent)
                    var made = List[SpMat[DEVICE]]()
                    if solved_sparse_there[DEVICE](lu, sides, made):
                        _served[DEVICE](lu.ran)
                        _sparse_there[DEVICE](fields, "x", made[0], single)
                        return
            solution = lu.solve_sparse(sides)
            _served[DEVICE](lu.ran)
        sp_fields(fields, "x", solution, single)
        return
    # a vector, (n,) or (n, 1), is answered (n,); a matrix with its shape
    var shape: List[Int] = [n]
    if k != 1:
        shape.append(k)
    var words = List[Float64]()
    if lies:
        there = True  # (what it answers stays, as of a dense b that was lent)
    elif sp_given(b):
        words = List[Float64](length=max(n, 1), fill=0.0)
        var column = sp_admit(b, who)
        home.keep()
        for r in range(n):  # small-loop(one word a row of a sparse vector)
            if column.ptr.host[r + 1] > column.ptr.host[r]:
                words[r] = dv(column.val.host[Int(column.ptr.host[r])])
    elif there:
        _finite_there[DEVICE](b)
    else:
        _finite(b)
        words = _wide(b)
    var answers = LentAnswers(there)
    var dst = _answer_field(answers, fields, "x", FN_F32 if single else FN_F64, shape)
    if n == 0 or k == 0:
        return
    var lu = SquareSolver[DEVICE](matrix, sp_turned(matrix), LuRules(q[unsafe_offset=_Q]))
    _served[DEVICE](lu.ran)
    _ordered_here(fields, who)
    if lu.singular:
        # SciPy: MatrixRankWarning, and NaN
        fields.notice(MEMBER_NOTICE_CATEGORY_MATRIX_RANK, String("Matrix is exactly singular"))
        comptime if DEVICE:
            if there:
                sides_nan(dst, single, n * k)
                answers.give(fields)
                return
        var blank = SpD64(1)
        blank.count = n * k
        blank.host = List[D64](length=n * k, fill=D64_NAN)
        sp_words(blank, n * k, dst, single)
        return
    if there:
        if lies:
            lu.solve_placed(sides, dst, single)
        else:
            lu.solve_there(b.address, b.dtype == FN_F64, k, dst, single)
        answers.give(fields)
    else:
        lu.solve_words(words, k, dst, single)
    _served[DEVICE](lu.ran)


def _rule_words(text: String) -> List[String]:
    """drop_rule's words: between the commas, in lower case, spaces and underscores left out, as SciPy compares them."""
    var words = List[String]()
    var parts = text.split(",")
    for k in range(len(parts)):  # small-loop(the words of one short text)
        words.append(String(parts[k]).lower().replace(" ", "").replace("_", ""))
    return words^


def _drop_rules(text: String, drop_tol: Float64, mut rules: ColumnRules) raises:
    """`text`'s words into the rules (decomposition/sparse_column_lu_run.mojo THE DROP RULES)."""
    var prows = False
    var column = False
    var area = False
    var words = _rule_words(text)
    for k in range(len(words)):  # small-loop(the rule's words)
        if words[k] == "basic":
            rules.drop_tol = drop_tol
        elif words[k] == "prows":
            prows = True
        elif words[k] == "column":
            column = True
        elif words[k] == "area":
            area = True
        elif words[k] == "secondary":
            prows = True
            column = True
            area = True
        elif words[k] == "dynamic":
            rules.dynamic = True
        elif words[k] == "interp":
            rules.interp = True
        else:
            raise Error("ValueError: invalid value for 'ILU_DropRule' parameter")
    rules.share = DROP_PROWS if prows else (DROP_COLUMN if column else (DROP_AREA if area else DROP_NONE))


struct _Asked(Movable):
    """What splu and spilu are asked by their keywords, then by `options`, which SciPy lets win over them."""
    var spec: Int
    var relax: Int            # 0: not given, as panel
    var panel: Int
    var threshold: Optional[Float64]
    var drop_tol: Optional[Float64]
    var fill_factor: Optional[Float64]
    var rule: Optional[String]
    var symmetric: Bool
    var milu: Int

    def __init__(out self, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises:
        self.spec = q[unsafe_offset=_Q]
        self.relax = q[unsafe_offset=_Q + 1]
        self.panel = q[unsafe_offset=_Q + 2]
        self.threshold = Optional[Float64](f[unsafe_offset=0]) if q[unsafe_offset=_Q + 3] != 0 else Optional[Float64](None)
        self.drop_tol = Optional[Float64](f[unsafe_offset=1]) if q[unsafe_offset=_Q + 4] != 0 else Optional[Float64](None)
        self.fill_factor = Optional[Float64](f[unsafe_offset=2]) if q[unsafe_offset=_Q + 5] != 0 else Optional[Float64](None)
        self.rule = Optional[String](fn_text(a[unsafe_offset=_A_RULE], q[unsafe_offset=_Q + 6])) if q[unsafe_offset=_Q + 7] != 0 else Optional[String](None)
        self.symmetric = False
        self.milu = 0


def _option_word(doc: JsonDoc, node: Int, key: String, words: List[String]) raises -> Int:
    """The place among `words` of an option's word, in any case, or of its number, as SciPy reads both."""
    var kind = doc.kind[node]
    if kind == JSON_STRING:
        var given = String(doc.text[node].upper())
        for k in range(len(words)):  # small-loop(the option's words)
            if given == words[k]:
                return k
    elif kind == JSON_NUMBER:
        var at = Int(decimal_float64(doc.text[node]))
        if at >= 0 and at < len(words):
            return at
    elif (kind == JSON_TRUE or kind == JSON_FALSE) and len(words) == 2:
        return 1 if kind == JSON_TRUE else 0
    raise Error("ValueError: invalid value for '" + key + "' parameter")


def _option_number(doc: JsonDoc, node: Int, key: String) raises -> Float64:
    if doc.kind[node] != JSON_NUMBER:
        raise Error("TypeError: mojolearn.sparse.linalg: options: " + key + " must be a number")
    return decimal_float64(doc.text[node])


def _options(text: String, who: String, mut asked: _Asked) raises:
    """splu's and spilu's `options` (lane w844), SuperLU's names. Four change the factors and are read: ColPerm,
    SymmetricMode (the columns stay in the ordering's own order, not in its elimination tree's postorder), DiagPivotThresh,
    and for spilu ILU_DropRule, ILU_DropTol, ILU_FillFactor and ILU_MILU; Relax and PanelSize are the keywords of those
    names. SuperLU's factorization, which is all SciPy's splu and spilu call, does not read the others, so they are checked
    and change nothing: Equil, IterRefine, Trans, RowPerm, ConditionNumber, PivotGrowth, PrintStat, ReplaceTinyPivot,
    SolveInitialized and RefineInitialized belong to its solve drivers; ILU_FillTol replaces a zero pivot, which SciPy
    refuses as singular; ILU_Norm measures the rows of a supernode, and a multiplier is dropped by its own size here."""
    var doc = JsonDoc()
    var raw = List[UInt8]()
    raw.extend(text.as_bytes())
    var root = json_parse_unique(doc, raw)
    if doc.kind[root] == JSON_NULL:
        return
    if doc.kind[root] != JSON_OBJECT:
        raise Error("TypeError: mojolearn." + who + ": options must be a dict or None")
    var yes_no: List[String] = ["NO", "YES"]
    for i in range(len(doc.kids[root])):  # small-loop(the options given)
        var key = doc.names[root][i].copy()
        var node = doc.kids[root][i]
        if key == "ColPerm":
            asked.spec = _option_word(doc, node, key, ["NATURAL", "MMD_ATA", "MMD_AT_PLUS_A", "COLAMD"])
        elif key == "SymmetricMode":
            asked.symmetric = _option_word(doc, node, key, yes_no) == 1
        elif key == "DiagPivotThresh":
            asked.threshold = _option_number(doc, node, key)
        elif key == "Relax" or key == "PanelSize":
            var size = Int(_option_number(doc, node, key))
            if size < 1:
                raise Error("ValueError: mojolearn." + who + ": options: " + key + " must be a positive integer")
            if key == "Relax":
                asked.relax = size
            else:
                asked.panel = size
        elif key == "ILU_DropTol":
            asked.drop_tol = _option_number(doc, node, key)
        elif key == "ILU_FillFactor":
            asked.fill_factor = _option_number(doc, node, key)
        elif key == "ILU_DropRule":
            if doc.kind[node] == JSON_STRING:
                asked.rule = doc.text[node].copy()
            elif doc.kind[node] == JSON_ARRAY:  # (SciPy takes a sequence of words too)
                var words = String("")
                for k in range(len(doc.kids[node])):  # small-loop(the rule's words)
                    words += ("," if k > 0 else "") + doc.text[doc.kids[node][k]]
                asked.rule = words^
            else:
                raise Error("ValueError: invalid value for 'ILU_DropRule' parameter")
        elif key == "ILU_MILU":
            asked.milu = _option_word(doc, node, key, ["SILU", "SMILU_1", "SMILU_2", "SMILU_3"])
        elif key == "ILU_Norm":
            _ = _option_word(doc, node, key, ["ONE_NORM", "TWO_NORM", "INF_NORM"])
        elif key == "ILU_FillTol":
            _ = _option_number(doc, node, key)
        elif key == "Fact":
            if _option_word(doc, node, key, ["DOFACT", "SAMEPATTERN", "SAMEPATTERN_SAMEROWPERM", "FACTORED"]) != 0:
                raise Error("ValueError: mojolearn." + who + ": options: Fact must be 'DOFACT': the others start from an "
                    + "earlier factorization, which neither SciPy nor this function takes")
        elif key == "Trans":
            _ = _option_word(doc, node, key, ["NOTRANS", "TRANS", "CONJ"])
        elif key == "RowPerm":
            _ = _option_word(doc, node, key, ["NOROWPERM", "LARGEDIAG", "MY_PERMR"])
        elif key == "IterRefine":
            _ = _option_word(doc, node, key, ["NOREFINE", "SINGLE", "DOUBLE", "EXTRA"])
        elif (key == "Equil" or key == "ConditionNumber" or key == "PivotGrowth" or key == "PrintStat"
              or key == "ReplaceTinyPivot" or key == "SolveInitialized" or key == "RefineInitialized"):
            _ = _option_word(doc, node, key, yes_no)
        else:
            raise Error("TypeError: '" + key + "' is an invalid keyword argument for this function")


def _factor[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """splu, spilu and factorized: 30 permc_spec's code, 31 relax (0 None), 32 panel_size (0 None), 33 diag_pivot_thresh
    given, 34 drop_tol given, 35 fill_factor given, 36 the bytes of drop_rule (address 5), 37 it is given, 38 the bytes of
    options' JSON text (address 1); floats 0 diag_pivot_thresh, 1 drop_tol, 2 fill_factor."""
    var names: List[String] = ["sparse.linalg.splu", "sparse.linalg.spilu", "sparse.linalg.factorized"]
    var who = names[operation - SD_SPLU].copy()
    var x = _array(a, q, 0)
    var there = sides_there(x)
    var n = _square(x, String("ValueError: can only factor square matrices"))
    if n == 0:
        raise Error("ValueError: mojolearn." + who + ": the matrix is empty")
    var single = _single(x, who)
    var rules = LuRules(PERMC_AUTO)
    var asked = _Asked(a, q, f)
    if operation != SD_FACTORIZED:
        if a[unsafe_offset=_A_OPTIONS] != 0 and q[unsafe_offset=_Q + 8] > 0:
            _options(fn_text(a[unsafe_offset=_A_OPTIONS], q[unsafe_offset=_Q + 8]), who, asked)
        rules.spec = asked.spec | (PERMC_SYMMETRIC if asked.symmetric else 0)
        rules.relax = min(asked.relax, n) if asked.relax > 0 else LU_RELAX
        rules.panel = min(asked.panel, n) if asked.panel > 0 else LU_PANEL
        if asked.threshold:
            rules.threshold = _between(who, "diag_pivot_thresh", asked.threshold.value())
    var low = SpCsr(1, 1, 0)
    var up = SpCsr(1, 1, 0)
    var perm_r = SpI32(n)
    var perm_c = SpI32(n)
    var levels = 0
    if operation == SD_SPILU:
        # (SuperLU's defaults of an incomplete factorization)
        var dropping = ColumnRules(rules.spec, rules.threshold if asked.threshold else 0.1)
        var drop_tol = _between(who, "drop_tol", asked.drop_tol.value()) if asked.drop_tol else 1e-4
        dropping.fill_factor = asked.fill_factor.value() if asked.fill_factor else 10.0
        dropping.milu = asked.milu
        if not (dropping.fill_factor >= 1.0):
            raise Error("ValueError: mojolearn." + who + ": fill_factor must be at least 1")
        _drop_rules(asked.rule.value().copy() if asked.rule else String("basic,area"), drop_tol, dropping)
        var matrix = _matrix[DEVICE](x, there, who)
        var made = column_lu[DEVICE](matrix, sp_turned(matrix), dropping)
        _served[DEVICE](made.ran)
        if made.singular:
            raise Error(LU_SINGULAR)
        # fill_factor's bound: kept under a word that gives rooms (decomposition/sparse_column_lu_run.mojo THE BOUND);
        # without one nothing bounds the factors, and that is said, never passed in silence. One compare a call.
        var beside = made.low.nnz() + made.up.nnz() - 2 * n
        if dropping.share == DROP_NONE and Float64(beside) > dropping.fill_factor * Float64(matrix.nnz()):
            fields.notice(MEMBER_NOTICE_CATEGORY_USER, "mojolearn.sparse.linalg.spilu: L and U hold " + String(beside)
                + " entries beside their diagonals, more than fill_factor times the " + String(matrix.nnz())
                + " of A: drop_rule has none of 'prows', 'column', 'area' and 'secondary', the words that bound them")
        levels = made.levels
        swap(low, made.low)
        swap(up, made.up)
        swap(perm_r, made.perm_r)
        swap(perm_c, made.perm_c)
    else:
        var matrix = _matrix[DEVICE](x, there, who)
        var lu = SquareSolver[DEVICE](matrix, sp_turned(matrix), rules)
        _served[DEVICE](lu.ran)
        if lu.singular:
            raise Error(LU_SINGULAR)
        levels = lu.levels
        lu.factors(low, up, perm_r, perm_c)
    sp_fields(fields, "L", low, single)
    sp_fields(fields, "U", up, single)
    perm_r.store(_field(fields, "perm_r", FN_I32, [n]), n)
    perm_c.store(_field(fields, "perm_c", FN_I32, [n]), n)
    var shape = StWords[DType.int64, False](2)
    shape.host[0] = Int64(n)
    shape.host[1] = Int64(n)
    shape.store(_field(fields, "shape", FN_I64, [2]), 2)
    _count(fields, "nnz", low.nnz() + up.nnz())
    var record = SpI32(3)
    record.host[0] = Int32(1)  # (`_served` let the answer pass)
    record.host[1] = Int32(1)
    record.host[2] = Int32(levels)
    record.store(_field(fields, "execution", FN_I32, [3]), 3)
    _ordered_here(fields, who)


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
    var found = List[Int](length=3 * tasks, fill=0)  # a task's: 1 a zero diagonal; 1 + the row, 1 + the column outside

    def part(t: Int) {mut found, imm a, imm lower, imm unit, imm n, imm chunk}:
        for r in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's rows
            var own = unit
            for e in range(Int(a.ptr.host[r]), Int(a.ptr.host[r + 1])):
                if dabs(a.val.host[e]) == D64_ZERO:
                    continue
                var c = Int(a.idx.host[e])
                if c == r:
                    own = True
                elif (c < r) != lower and found[3 * t + 1] == 0:
                    found[3 * t + 1] = r + 1
                    found[3 * t + 2] = c + 1
            if not own:
                found[3 * t] = 1

    host_parallelize(part, tasks)
    for t in range(tasks):  # small-loop(the tasks' answers)
        if found[3 * t] != 0:
            raise Error("LinAlgError: A is singular: zero entry on diagonal.")
    for t in range(tasks):  # small-loop(the tasks' answers)
        if found[3 * t + 1] != 0:
            raise Error("LinAlgError: " + other + "[" + String(found[3 * t + 1] - 1) + ", " + String(found[3 * t + 2] - 1)
                + "] is nonzero.")


def _finite_there[DEVICE: Bool](b: SfArray) raises:
    """`_finite` of an array on the device."""
    comptime if DEVICE:
        if not sides_finite(b.address, b.count(), b.dtype == FN_F64):
            raise Error("ValueError: array must not contain infs or NaNs")


def _sides[DEVICE: Bool](b: SfArray, there: Bool, n: Int, k: Int, mut words: List[Float64]) raises -> StWords[DType.uint64,
                                                                                                      DEVICE]:
    """A right side as the run's words, (n,) or (n, k), n k >= 1. `words` is read by the upload: named after the run's
    wait."""
    comptime if DEVICE:
        if there:
            _finite_there[DEVICE](b)
            var y = StWords[DType.uint64, DEVICE](n * k, 0, False)
            sides_in(b.address, b.dtype == FN_F64, y.at(), n, k)
            return y^
    _finite(b)
    words = _wide(b)
    return sp_sent64[DEVICE](words, n * k)


def _solution[DEVICE: Bool](y: StWords[DType.uint64, DEVICE], n: Int, k: Int, dst: Int, single: Bool,
                            mut answers: LentAnswers, mut fields: FnResult) raises:
    """The run's n x k words as the answer at dst, on the device when it is there. Waits."""
    comptime if DEVICE:
        if answers.there:
            sides_out(y.at(), dst, single, n, k)
            y.keep()  # read by the launch the wait ended
            answers.give(fields)
            return
    sp_words(y, n * k, dst, single)


def _words_there[DEVICE: Bool](x: SfArray, who: String, turned: Bool, mut entries: Int) raises -> List[WkWords[DEVICE]]:
    """A matrix whose values lie on the device, dense (`x.there`) or sparse, as a run's words, how many entries; `turned`: its
    transpose is the last of the list, behind the matrix itself where that is sparse, for `_triangle_there`. An infinity or a NaN is
    refused, as by the host's admission."""
    if turned and not x.there:
        return sparse_pair[DEVICE](x, who, entries)
    var made = List[WkWords[DEVICE]]()
    if x.there:
        made.append(dense_words[DEVICE](x, turned, entries))
        return made^
    var lines = SpCsr(1, 1, 0)
    made.append(sparse_words[DEVICE](x, who, False, lines))
    entries = lines.nnz()
    return made^


def _triangle_there[DEVICE: Bool](x: SfArray, words: WkWords[DEVICE], lower: Bool, unit: Bool, other: String) raises:
    """`_triangle` of a matrix on the device: a dense one's own numbers, or a sparse one's `words`."""
    if x.there:
        dense_triangle(x.address, x.dtype == FN_F64, x.dims[0], lower, unit, other)
    else:
        words_triangle(words.ptr.at(), words.idx.at(), words.val.at(), x.dims[0], lower, unit, other)


def _splu_solve_there[DEVICE: Bool](
    low: SfArray, up: SfArray, b: SfArray, there: Bool, perm_r: SpI32, perm_c: SpI32, turned: Bool, single: Bool,
    who: String, mut fields: FnResult,
) raises:
    """`_splu_solve` with two factors whose values lie on the device: no number of them is read on the host."""
    var n = low.dims[0]
    var low_entries = 0
    var up_entries = 0
    var l = _words_there[DEVICE](low, who, turned, low_entries)
    var u = _words_there[DEVICE](up, who, turned, up_entries)
    _triangle_there[DEVICE](low, l[0], True, True, String("mojolearn.sparse.linalg.splu_solve: L is not lower triangular: L"))
    _triangle_there[DEVICE](up, u[0], False, False, String("mojolearn.sparse.linalg.splu_solve: U is not upper triangular: U"))
    var k = b.dims[1] if b.rank() == 2 else 1
    var answers = LentAnswers(True)
    var dst = _answer_field(answers, fields, "x", FN_F32 if single else FN_F64, b.dims)
    if k == 0:
        return
    var words = List[Float64]()
    var y = _sides[DEVICE](b, there, n, k, words)
    _served[DEVICE](factor_solve_there[DEVICE](l[len(l) - 1], low_entries, u[len(u) - 1], up_entries, perm_r, perm_c, turned, y, k))
    _ = len(words)  # read by the upload the waits ended
    _solution[DEVICE](y, n, k, dst, single, answers, fields)


def _entries_told(x: SfArray, who: String) raises -> Int:
    """How many entries a sparse matrix' descriptor says it stores; -1 for a dense array."""
    return sparse_desc_read(x.address, x.dims[0], x.dims[1], who).nnz if sp_given(x) else -1


def _factor_plan[DEVICE: Bool](mut x: SfArray, mut u: SfArray, l_there: Bool, u_there: Bool, perm_r: SpI32, perm_c: SpI32,
                               turned: Bool, who: String) raises -> FactorPlan[DEVICE]:
    """L and U admitted on the host, found to be triangles, and their plan. Waits."""
    var home_l = HomeSides()  # (a factor whose values lie on the device comes home once: its levels are found with the other's)
    var home_u = HomeSides()
    comptime if DEVICE:
        home_l.take(x)
        home_u.take(u)
        if l_there:
            home_l.take_dense(x)
        if u_there:
            home_u.take_dense(u)
    var low = sp_admit(x, who)
    var up = sp_admit(u, who)
    home_l.keep()
    home_u.keep()
    _triangle(low, True, True, "mojolearn.sparse.linalg.splu_solve: L is not lower triangular: L")
    _triangle(up, False, False, "mojolearn.sparse.linalg.splu_solve: U is not upper triangular: U")
    return FactorPlan[DEVICE](low, up, perm_r, perm_c, turned)


def _splu_solve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """Arrays 0 L, 1 U, 2 rhs; 30 trans' code (0 'N', 1 'T', 2 'H', the same for real numbers), 31 perm_r's length, 32
    perm_c's, 33 factor: the RESULT handle of the factorization L, U, perm_r and perm_c are fields of, 0 None
    (decomposition/sparse_factor_handle.mojo)."""
    var who = String("sparse.linalg.splu_solve")
    var x = _array(a, q, 0)
    var u = _array(a, q, 1)
    var b = _array(a, q, 2)
    var there = sides_there(b)
    var l_there = sides_there(x)
    var u_there = sides_there(u)
    var n = _square(x, String("ValueError: mojolearn.sparse.linalg.splu_solve: L must be a square matrix"))
    if n == 0 or u.rank() != 2 or u.dims[0] != n or u.dims[1] != n:
        raise Error("ValueError: mojolearn.sparse.linalg.splu_solve: L and U must be square matrices of one order")
    var turned = q[unsafe_offset=_Q] != 0
    var holder = 0
    if q[unsafe_offset=_Q + 3] != 0:
        holder = factor_holder[DEVICE](q[unsafe_offset=_Q + 3], n, _entries_told(x, who), _entries_told(u, who))
    var perm_r: SpI32
    var perm_c: SpI32
    if holder == 0:
        perm_r = _permutation(a[unsafe_offset=_A_PERM_R], q[unsafe_offset=_Q + 1], n, "perm_r")
        perm_c = _permutation(a[unsafe_offset=_A_PERM_C], q[unsafe_offset=_Q + 2], n, "perm_c")
    else:  # (a given factorization's are read once, when its plan is made)
        perm_r = SpI32(1)
        perm_c = SpI32(1)
    if b.rank() < 1 or b.rank() > 2 or b.dims[0] != n:
        raise Error("ValueError: b is of incompatible size")
    var single = _single(x, who) and _single(u, who) and b.dtype == FN_F32
    comptime if DEVICE:
        if holder == 0 and (l_there or sparse_lies(x)) and (u_there or sparse_lies(u)):
            _splu_solve_there[DEVICE](_lying(x) if l_there else x.copy(), _lying(u) if u_there else u.copy(), b, there, perm_r, perm_c,
                                      turned, single, who, fields)
            return
    var plan = List[FactorPlan[DEVICE]]()
    if holder == 0:
        plan.append(_factor_plan[DEVICE](x, u, l_there, u_there, perm_r, perm_c, turned, who))
    var k = b.dims[1] if b.rank() == 2 else 1
    var answers = LentAnswers(there)
    var dst = _answer_field(answers, fields, "x", FN_F32 if single else FN_F64, b.dims)
    if k == 0:
        return
    var words = List[Float64]()
    var y = _sides[DEVICE](b, there, n, k, words)
    if holder != 0:  # (taken once nothing of the right side can be refused, so that a refusal leaves it in its place)
        plan = factor_taken[DEVICE](holder, turned)
        if len(plan) == 0:
            perm_r = _permutation(a[unsafe_offset=_A_PERM_R], q[unsafe_offset=_Q + 1], n, "perm_r")
            perm_c = _permutation(a[unsafe_offset=_A_PERM_C], q[unsafe_offset=_Q + 2], n, "perm_c")
            plan.append(_factor_plan[DEVICE](x, u, l_there, u_there, perm_r, perm_c, turned, who))
    _served[DEVICE](plan[0].solve(y, k))
    _solution[DEVICE](y, n, k, dst, single, answers, fields)  # (waits)
    _ = len(words)  # read by the upload the wait ended
    if holder != 0:
        factor_given[DEVICE](holder, turned, plan^)


def _spsolve_triangular[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 lower, 31 unit_diagonal."""
    var who = String("sparse.linalg.spsolve_triangular")
    var x = _array(a, q, 0)
    var b = _array(a, q, 1)
    var there = sides_there(b)
    var x_there = sides_there(x)
    var dense = x_there
    comptime if DEVICE:
        x_there = x_there or sparse_lies(x)
    var n = _square(x, "ValueError: A must be a square matrix but its shape is " + fn_shape_text(x.dims) + ".")
    var lower = q[unsafe_offset=_Q] != 0
    var unit = q[unsafe_offset=_Q + 1] != 0
    var single = _single(x, who) and b.dtype == FN_F32
    # (a triangle on the device, which has an element, is read there: its test, its nonzeros and its rows' levels)
    var lying = List[WkWords[DEVICE]]()
    var entries = 0
    comptime if DEVICE:
        if x_there:
            var given = _lying(x) if dense else x.copy()
            lying = _words_there[DEVICE](given, who, False, entries)
            _triangle_there[DEVICE](given, lying[0], lower, unit, String("A is not triangular: A"))
    var matrix = SpCsr(1, 1, 0) if x_there else sp_admit(x, who)
    if n > 0 and not x_there:
        _triangle(matrix, lower, unit, "A is not triangular: A")
    if b.rank() < 1 or b.rank() > 2:
        raise Error("ValueError: b must have 1 or 2 dims but its shape is " + fn_shape_text(b.dims) + ".")
    if b.dims[0] != n:
        raise Error("ValueError: The size of the dimensions of A must be equal to the size of the first dimension of b but "
            + "the shape of A is " + fn_shape_text(x.dims) + " and the shape of b is " + fn_shape_text(b.dims) + ".")
    var k = b.dims[1] if b.rank() == 2 else 1
    var answers = LentAnswers(there or x_there)
    var dst = _answer_field(answers, fields, "x", FN_F32 if single else FN_F64, b.dims)
    if n == 0 or k == 0:
        return
    var words = List[Float64]()
    var y = _sides[DEVICE](b, there, n, k, words)
    var ran = 0
    comptime if DEVICE:
        if x_there:
            ran = tri_solve_there[DEVICE](lying[0], n, entries, lower, unit, y, k)
    if not x_there:
        ran = tri_solve[DEVICE](matrix, lower, unit, y, k)
    _ = len(words)  # read by the upload the wait ended
    _served[DEVICE](ran)
    _solution[DEVICE](y, n, k, dst, single, answers, fields)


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
        var matrix = _matrix[DEVICE](x, False, who)
        var lu = SquareSolver[DEVICE](matrix, sp_turned(matrix), LuRules(PERMC_AUTO))
        _served[DEVICE](lu.ran)
        if lu.singular:
            raise Error(LU_SINGULAR)
        _ordered_here(fields, who)
        comptime if DEVICE:
            if sparse_lies(x):  # (the inverse of a matrix on the device stays there)
                var made = List[SpMat[DEVICE]]()
                if solved_sparse_there[DEVICE](lu, sp_identity(n), made):
                    _served[DEVICE](lu.ran)
                    _sparse_there[DEVICE](fields, "Ainv", made[0], single)
                    return
        solution = lu.solve_sparse(sp_identity(n))
        _served[DEVICE](lu.ran)
    sp_fields(fields, "Ainv", solution, single)


# ---------------------------------------------------------------- functions and norms


def _expm[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """A sparse A by sparse products (decomposition/sparse_algebra_run.mojo `sp_expm`); a dense one by linalg.expm's body
    (gemm/linalg_fn_entry.mojo `linalg_fn_expm_into`) on the column's own tables, as SciPy's keeps a dense array dense. A dense
    float32 A on the device is read there and its exponential left there, and so are the values of a sparse one."""
    var who = String("sparse.linalg.expm")
    var x = _array(a, q, 0)
    var there = sides_there(x)
    var home = HomeSides()
    var n = _square(x, String("ValueError: expected a square matrix"))
    comptime if DEVICE:
        if sparse_lies(x):  # (a matrix of a stored entry has an order of at least 1)
            var ran = 0
            var made = sp_expm_there[DEVICE](sparse_structure[DEVICE](x, who, False), ran)
            _served[DEVICE](ran)
            if n > 1:  # (as below)
                _ordered_here(fields, who)
            _sparse_there[DEVICE](fields, "expm", made, _single(x, who))
            return
        home.take(x)  # (one of no entry: its descriptor's mark taken off)
    if sp_given(x):
        var single = _single(x, who)
        var made = SpCsr(n, n, 0)
        if n > 0:
            var ran = 0
            made = sp_expm[DEVICE](sp_admit(x, who), ran)
            _served[DEVICE](ran)
            if n > 1:  # (a matrix of one number is factored by nothing)
                _ordered_here(fields, who)
        sp_fields(fields, "expm", made, single)
        home.keep()  # (its words were read by the admission above)
        return
    if n > 0 and n > 2147483647 // n:
        raise Error("ValueError: mojolearn.sparse.linalg.expm: a dense array has at most 2^31 - 1 elements; give a larger "
            + "matrix as a sparse one")
    var extents: List[Int] = [n, n]
    var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
    own[LINALG_FN_LIN] = a[unsafe_offset=SD_LIN]
    own[LINALG_FN_XD] = a[unsafe_offset=SD_XD]
    own[LINALG_FN_PKPD] = a[unsafe_offset=SD_PKPD]
    comptime if DEVICE:
        if there:  # (an array on the device has an element)
            var answers = LentAnswers(True)
            var to = _answer_field(answers, fields, "expm", FN_F32, extents)
            linalg_fn_expm_there(FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), x.address, to, 1, n)
            _ = len(own)  # read through its address above
            answers.give(fields)  # (the exponential has published its words and waited)
            return
    var answer = List[Float32](length=max(n * n, 1), fill=Float32(0.0))
    if n > 0:
        var words = fn_as_f32(FnArray(x.address, x.dtype, extents.copy()))
        linalg_fn_expm_into(FnIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), words.address, answer, 1, n)
        _ = len(own)  # read through their addresses above
        _ = len(words.held)
    var dst = _field(fields, "expm", FN_F32, extents)
    unsafe_memcpy(dest=FnF32Ptr(unsafe_from_address=dst), src=answer.unsafe_ptr(), count=n * n)


def _matrix_power[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """Float 0 power, a whole number."""
    var who = String("sparse.linalg.matrix_power")
    var x = _array(a, q, 0)
    var there = sides_there(x)
    var n = _square(x, String("TypeError: sparse matrix is not square"))
    if not (abs(f[unsafe_offset=0]) < 9007199254740992.0) or f[unsafe_offset=0] != Float64(Int(f[unsafe_offset=0])):
        raise Error("ValueError: exponent must be an integer")
    var power = Int(f[unsafe_offset=0])
    if power < 0:
        raise Error("ValueError: exponent must be >= 0")
    var single = _single(x, who)
    comptime if DEVICE:
        if there or sparse_lies(x):  # (a matrix on the device has an element)
            var entries = 0
            var words = _words_there[DEVICE](_lying(x) if there else x.copy(), who, False, entries)
            if power == 0:  # (the identity of A's order, whatever finite numbers A holds: a host's list, as a CPU's)
                var ones = sp_identity(n)
                sp_fields(fields, "Ap", ones, single)
                return
            var made = sp_power_of[DEVICE](SpMat[DEVICE](words[0], n, entries), SpMat[DEVICE](words[0], n, entries), power)
            _sparse_there[DEVICE](fields, "Ap", made, single)
            _ = len(words)  # (the matrix' words, named past the waits)
            return
    var made = SpCsr(n, n, 0)
    if n > 0:
        var ran = 0
        made = sp_power[DEVICE](sp_admit(x, who), power, ran)
        _served[DEVICE](ran)
    sp_fields(fields, "Ap", made, single)


def _sparse_there[DEVICE: Bool](mut fields: FnResult, name: String, mut a: SpMat[DEVICE], single: Bool) raises:
    """`sp_fields` of a matrix on the device whose three arrays stay there. Waits."""
    var answers = LentAnswers(True)
    var entries = a.entries
    var offsets = _answer_field(answers, fields, name + ".indptr", FN_I64, [a.rows + 1])
    var columns = _answer_field(answers, fields, name + ".indices", FN_I32, [entries])
    var values = _answer_field(answers, fields, name + ".data", FN_F32 if single else FN_F64, [entries])
    places_out(a.ptr.at(), offsets, a.rows + 1)
    if entries > 0:
        device_words_copy(process_ctx[TD_CTX_SLOT](), columns, Int(a.idx.at()), entries, FN_I32)
        sp_words(a.val, entries, values, single, True)
    answers.give(fields)
    var shape = StWords[DType.int64, False](2)
    shape.host[0] = Int64(a.rows)
    shape.host[1] = Int64(a.cols)
    shape.store(_field(fields, name + ".shape", FN_I64, [2]), 2)


def _structure[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """is_sptriangular and spbandwidth: how far the stored entries lie from the diagonal, whatever their values."""
    var who = String("sparse.linalg.is_sptriangular" if operation == SD_IS_TRIANGULAR else "sparse.linalg.spbandwidth")
    var x = _array(a, q, 0)
    var there = sides_there(x) and x.rank() == 2  # (a dense matrix on the device; another rank is refused below)
    var home = HomeSides()
    comptime if DEVICE:
        home.take_structure(x)
    var matrix = SpCsr(1, 1, 0)
    if not there:
        matrix = sp_admit(x, who, False)
    home.keep()
    var below = 0
    var above = 0
    comptime if DEVICE:
        if there:
            dense_reach(x.address, x.dtype == FN_F64, x.dims[0], x.dims[1], below, above)
    if matrix.nnz() > 0:
        var run = WkWords[DEVICE](matrix)
        below = reach[DEVICE](run, matrix, True)
        above = reach[DEVICE](run, matrix, False)
        matrix.val.keep()  # read by the upload the waits ended
        _served[DEVICE](run.ran)
    if operation == SD_IS_TRIANGULAR:
        _truth(fields, "lower", above == 0)
        _truth(fields, "upper", below == 0)
    else:
        _count(fields, "below", below)
        _count(fields, "above", above)


def _axis_text(axes: List[Int], pair: Bool) -> String:
    return fn_shape_text(axes) if pair else "(" + String(axes[0]) + ",)"


def _norms_there[DEVICE: Bool](found: StWords[DType.uint64, DEVICE], count: Int, shape: List[Int], mut fields: FnResult) raises:
    """The run's first `count` words as the answer `n`, which stays on the device. Waits."""
    var answers = LentAnswers(True)
    sp_words(found, count, _answer_field(answers, fields, "n", FN_F64, shape), False, True)
    answers.give(fields)


def _matrix_norm_there[DEVICE: Bool](x: SfArray, who: String, squares: Bool, turned: Bool, most: Bool, mut fields: FnResult) raises:
    """`_norm`'s number of a sparse matrix whose values lie on the device: the root of the sum of the squares (`squares`), or the largest
    (`most`) or smallest sum of |x| over its rows, or `turned` its columns."""
    var lines = SpCsr(1, 1, 0)
    var run = sparse_words[DEVICE](x, who, turned and not squares, lines)
    if squares:
        var word = SpD64(1)
        var total = frobenius_word[DEVICE](run, lines, word)
        _norms_there[DEVICE](total, 1, List[Int](), fields)
        word.keep()  # read by an upload the wait ended
        _served[DEVICE](run.ran)  # (and the matrix named past the wait)
        return
    var sums = line_norms[DEVICE](run, lines, 1.0)
    var fold = WkFold[DEVICE](lines.rows)
    if most:
        _ = fold.fold[FD_MOST](run, sums.at(), lines.rows)
    else:
        _ = fold.fold[FD_LEAST](run, sums.at(), lines.rows)
    sums.keep()  # read by launches the wait ended
    _norms_there[DEVICE](fold.answer, 1, List[Int](), fields)
    _served[DEVICE](run.ran)


def _norm[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """30 ord's form (0 None, 1 a number, 2 'fro' or 'f'), 31 axis' form (0 None, 1 an int, 2 a list), 32 the int, 33 the
    list's length; float 0 ord."""
    var who = String("sparse.linalg.norm")
    var x = _array(a, q, 0)
    if not sp_given(x):
        raise Error("TypeError: input is not sparse. use mojolearn.linalg.norm")
    var form = q[unsafe_offset=_Q]
    var order = f[unsafe_offset=0]
    var axes = List[Int]()
    if q[unsafe_offset=_Q + 1] == 0:
        axes = [0, 1]
    elif q[unsafe_offset=_Q + 1] == 1:
        axes.append(q[unsafe_offset=_Q + 2])
    else:
        var given = fn_numbers(a[unsafe_offset=_A_AXIS], q[unsafe_offset=_Q + 3])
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
        comptime if DEVICE:
            if sparse_lies(x):
                var lines = SpCsr(1, 1, 0)
                var run = sparse_words[DEVICE](x, who, first == 0, lines)
                var found = line_norms[DEVICE](run, lines, 2.0 if form == 0 else order)
                _norms_there[DEVICE](found, lines.rows, [lines.rows], fields)
                _served[DEVICE](run.ran)  # (and the matrix named past the wait)
                return
        var matrix = sp_admit(x, who)
        if first == 0:
            matrix = sp_turned(matrix)
        var dst = _field(fields, "n", FN_F64, [matrix.rows])
        if matrix.rows == 0:
            return
        var run = WkWords[DEVICE](matrix)
        var found = line_norms[DEVICE](run, matrix, 2.0 if form == 0 else order)
        sp_words(found, matrix.rows, dst, False)
        matrix.val.keep()  # read by the upload the wait ended
        _served[DEVICE](run.ran)
        return
    var second = axes[1] + 2 if axes[1] < 0 else axes[1]
    if first == second:
        raise Error("ValueError: Duplicate axes given.")
    var infinite = abs(order) == inf[DType.float64]()
    if form == 1 and not infinite and abs(order) != 1.0 and abs(order) != 2.0:
        raise Error("ValueError: Invalid norm order for matrices.")
    if form == 1 and min(x.dims[0], x.dims[1]) == 0:
        raise Error("ValueError: zero-size array to reduction operation maximum which has no identity")
    var spectral = form == 1 and abs(order) == 2.0 and min(x.dims[0], x.dims[1]) > 1
    var home = HomeSides()
    var matrix = SpCsr(1, 1, 0)
    var lies = False
    comptime if DEVICE:
        lies = sparse_lies(x)
        if lies and not spectral:
            _matrix_norm_there[DEVICE](x, who, form != 1 or abs(order) == 2.0, (second if infinite else first) == 0, order > 0.0, fields)
            return
        if lies:  # (its values stay there: the ordering of ord -2's factorization reads the structure alone)
            matrix = sparse_structure[DEVICE](x, who, False)
        elif spectral:  # (one of no entry: its descriptor's mark taken off)
            home.take(x)
    if not lies:
        matrix = sp_admit(x, who)
    home.keep()
    if spectral:
        var ran = 0
        var value = singular_value[DEVICE](matrix^, order > 0.0, ran)
        _served[DEVICE](ran)
        if order < 0.0:
            _ordered_here(fields, who)
        comptime if DEVICE:
            if lies:  # (the number is the host's, from the last step's tridiagonal: put beside the answers of the other orders)
                var word = SpD64(1)
                word.host[0] = dw(value)
                var sent = sp_sent[DType.uint64, DEVICE](word.host, 1)
                _norms_there[DEVICE](sent, 1, List[Int](), fields)
                word.keep()  # read by the upload the wait ended
                return
        _scalar(fields, "n", value)
        return
    if form != 1 or abs(order) == 2.0:
        # (of one row or one column the one singular value is the Frobenius norm)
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


def _onenorm_lying[DEVICE: Bool](x: SfArray, who: String, t: Int, itmax: Int, want_w: Bool) raises -> OneNorm:
    """onenormest of a matrix whose values lie on the device, dense (`x.there`) or sparse: its entries and its transpose's are put in
    order there."""
    comptime if DEVICE:
        var n = x.dims[0]
        var entries = 0
        if not x.there:
            var both = sparse_pair[DEVICE](x, who, entries)
            var other = both.pop()
            var given = both.pop()
            return onenorm_there[DEVICE](given^, other^, n, entries, t, itmax, want_w)
        var straight = dense_words[DEVICE](x, False, entries)
        var turned = dense_words[DEVICE](x, True, entries)
        return onenorm_there[DEVICE](straight^, turned^, n, entries, t, itmax, want_w)
    else:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")


def _onenormest[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """30 t, 31 itmax, 32 compute_v, 33 compute_w."""
    var who = String("sparse.linalg.onenormest")
    var x = _array(a, q, 0)
    var acting = List[OperatorView]()
    var desc = List[Int64]()
    if x.dtype == MEMBER_U32:  # lane w1188: a LinearOperator's words
        if x.rank() != 1:
            raise Error("ValueError: mojolearn.sparse.linalg.onenormest: an unsigned integer A is a LinearOperator's array of one "
                + "axis; give a matrix as float32, float64, int32 or int64")
        var one = operator_admit(x.address, x.dims[0], String("onenormest"), String("A"))
        x.dims = [one.rows, one.cols]
        var held = operator_held_dense(one)
        if held != 0:  # (a dense matrix on the device: from here on the array it was made of)
            x.address = held
            x.dtype = FN_F32 | DEVICE_ARRAY_BIT
        elif operator_as_matrix(one, desc):
            x.address = Int(desc.unsafe_ptr())
            x.dtype = FN_F32 | SPARSE_LAYOUT_BIT
        else:
            acting.append(one)
    var there = sides_there(x)
    var lies = False
    comptime if DEVICE:
        lies = there or (len(acting) == 0 and sparse_lies(x))
    var n = _square(x, String("ValueError: expected the operator to act like a square matrix"))
    if n == 0:
        raise Error("ValueError: mojolearn.sparse.linalg.onenormest: the matrix is empty")
    var t = q[unsafe_offset=_Q]
    if q[unsafe_offset=_Q + 1] < 2:
        raise Error("ValueError: at least two iterations are required")
    if t < 1:
        raise Error("ValueError: at least one column is required")
    var found: OneNorm
    if len(acting) > 0:
        operator_needs(acting[0], OW_BOTH, String("onenormest"), String("A"))
        found = onenorm_of_operator[DEVICE](acting[0], t, q[unsafe_offset=_Q + 1], String("onenormest"))
    elif lies:
        found = _onenorm_lying[DEVICE](_lying(x) if there else x.copy(), who, t, q[unsafe_offset=_Q + 1], q[unsafe_offset=_Q + 3] != 0)
    else:
        var matrix = sp_admit(x, who)
        var turned = sp_turned(matrix)
        if t >= n:
            found = onenorm_exact[DEVICE](matrix, turned)
        else:
            found = onenorm_estimate[DEVICE](matrix, turned, t, q[unsafe_offset=_Q + 1])
    _ = len(desc)  # (an operator's matrix: read through its address by either branch)
    _served[DEVICE](found.ran)
    _scalar(fields, "est", found.estimate)
    if q[unsafe_offset=_Q + 2] != 0:
        sp_words(found.v, n, _field(fields, "v", FN_F64, [n]), False)
    if q[unsafe_offset=_Q + 3] != 0:
        sp_words(found.w, n, _field(fields, "w", FN_F64, [n]), False)


def _grid_dtype(code: Int) -> Int:
    """The dtype word of LaplacianNd's matrix: 0 int8 (SciPy's default), 1 int32, 2 int64, 3 float32, 4 float64."""
    if code == 0:
        return MEMBER_I8
    if code == 1:
        return FN_I32
    if code == 2:
        return FN_I64
    return FN_F32 if code == 3 else FN_F64


def _write_as[T: DType](address: Int, values: List[Int32]):
    var dst = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=address)
    for i in range(len(values)):  # small-loop(the answer's whole numbers, packed)
        dst[unsafe_offset=i] = values[i].cast[T]()


def _store_as(mut fields: FnResult, name: String, values: List[Int32], shape: List[Int], dtype: Int) raises:
    """Whole numbers as a field of `dtype`."""
    var dst = _field(fields, name, dtype, shape)
    if dtype == MEMBER_I8:
        _write_as[DType.int8](dst, values)
    elif dtype == FN_I32:
        _write_as[DType.int32](dst, values)
    elif dtype == FN_I64:
        _write_as[DType.int64](dst, values)
    elif dtype == FN_F32:
        _write_as[DType.float32](dst, values)
    else:
        _write_as[DType.float64](dst, values)


def _laplacian[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, mut fields: FnResult) raises:
    """LaplacianNd's functions (decomposition/laplacian_nd.mojo). Address 5 the grid's shape; 30 the ends (GRID_*), 31 whether m
    is given, 32 m, 33 the shape's length, 34 the matrix's dtype (`_grid_dtype`); the product's array 0 x."""
    var given = fn_numbers(a[unsafe_offset=_A_AXIS], q[unsafe_offset=_Q + 3])
    var dims = List[Int]()
    for k in range(len(given)):  # small-loop(the grid's axes)
        if not (abs(given[k]) < 9007199254740992.0) or given[k] != Float64(Int(given[k])):
            raise Error("TypeError: mojolearn.sparse.linalg.LaplacianNd: grid_shape takes whole numbers")
        dims.append(Int(given[k]))
    if len(dims) == 0:
        raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: grid_shape is empty")
    var grid = Grid(dims, q[unsafe_offset=_Q])
    var n = grid.n
    if operation == SD_LAPLACIAN_APPLY:
        var x = _array(a, q, 0)
        var there = sides_there(x)
        if x.rank() < 1 or x.rank() > 2 or x.dims[0] != n:
            raise Error("ValueError: dimension mismatch: the matrix is (" + String(n) + ", " + String(n) + "), x "
                + fn_shape_text(x.dims))
        var k = x.dims[1] if x.rank() == 2 else 1
        var single = x.dtype == FN_F32
        var answers = LentAnswers(there)
        var dst = _answer_field(answers, fields, "y", FN_F32 if single else FN_F64, x.dims)
        if k > 0 and there:
            grid_product_there[DEVICE](grid, x.address, x.dtype == FN_F64, k, dst, single)
            answers.give(fields)
        elif k > 0:
            grid_product[DEVICE](grid, _wide(x), k, dst, single)
        return
    comptime if DEVICE:
        # (lent nothing: int 41 says that the caller, a session of the device, keeps the answer there: "device_answers")
        if operation <= SD_LAPLACIAN_SPARSE and q[unsafe_offset=_Q + 11] != 0:
            var answers = LentAnswers(True)
            var dtype = _grid_dtype(q[unsafe_offset=_Q + 4])
            if operation == SD_LAPLACIAN_DENSE:
                grid_dense_fits(n)
                grid_dense_there[DEVICE](grid, _answer_field(answers, fields, "L", dtype, [n, n]), dtype)
                answers.give(fields)
                return
            var rows = GridRows[DEVICE](grid, True)
            places_out(rows.ptr.at(), _answer_field(answers, fields, "L.indptr", FN_I64, [n + 1]), n + 1)
            whole_out(rows.idx.at(), rows.entries, _answer_field(answers, fields, "L.indices", FN_I32, [rows.entries]), FN_I32)
            whole_out(rows.val.at(), rows.entries, _answer_field(answers, fields, "L.data", dtype, [rows.entries]), dtype)
            rows.keep()  # read by the launches the waits ended
            answers.give(fields)
            var shape: List[Int32] = [Int32(n), Int32(n)]
            _store_as(fields, "L.shape", shape, [2], FN_I64)
            return
    if operation == SD_LAPLACIAN_DENSE:
        _store_as(fields, "L", grid_dense[DEVICE](grid), [n, n], _grid_dtype(q[unsafe_offset=_Q + 4]))
    elif operation == SD_LAPLACIAN_SPARSE:
        var made = grid_csr[DEVICE](grid)
        var entries = len(made.val)
        _store_as(fields, "L.indptr", made.ptr, [n + 1], FN_I64)
        _store_as(fields, "L.indices", made.idx, [entries], FN_I32)
        _store_as(fields, "L.data", made.val, [entries], _grid_dtype(q[unsafe_offset=_Q + 4]))
        var shape: List[Int32] = [Int32(n), Int32(n)]
        _store_as(fields, "L.shape", shape, [2], FN_I64)
    else:
        var m = q[unsafe_offset=_Q + 2] if q[unsafe_offset=_Q + 1] != 0 else n
        if m < 1:
            raise Error("ValueError: mojolearn.sparse.linalg.LaplacianNd: m must be a positive integer, got " + String(m))
        m = min(m, n)
        if operation == SD_LAPLACIAN_VECTORS:
            grid_fits(n, m)
        var modes = GridModes[DEVICE](grid, m)
        # (lent nothing: int 41 says that the caller, a session of the device, keeps the answer there: "device_answers")
        var answers = LentAnswers(DEVICE and q[unsafe_offset=_Q + 11] != 0)
        if operation == SD_LAPLACIAN_VALUES:
            grid_values(modes, _answer_field(answers, fields, "eigenvalues", FN_F64, [m]), answers.there)
        else:
            grid_vectors(grid, modes, _answer_field(answers, fields, "eigenvectors", FN_F64, [n, m]), answers.there)
        answers.give(fields)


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
        _expm[DEVICE](a, q, fields)
    elif operation == SD_NORM:
        _norm[DEVICE](a, q, f, fields)
    elif operation == SD_ONENORMEST:
        _onenormest[DEVICE](a, q, fields)
    elif operation == SD_MATRIX_POWER:
        _matrix_power[DEVICE](a, q, f, fields)
    elif operation >= SD_LAPLACIAN_APPLY:
        _laplacian[DEVICE](operation, a, q, fields)
    else:
        _structure[DEVICE](operation, a, q, fields)


def sparse_direct_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.direct.v1" on the column DEVICE names (module note)."""
    try:
        if operation == FACTOR_FREE and np == 1 and pp != 0:  # (a RESULT of splu ends: core/result_store.mojo `result_drop`)
            factor_freed[DEVICE](FnIntPtr(unsafe_from_address=pp)[])
            return 0
        if (na != SD_ADDRESSES or np != SD_INTS or nf != SD_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg direct entry: the request layout differs")
        if operation < 0 or operation >= SD_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg direct entry: unknown operation " + String(operation))
        var fields = _no_fields()
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                     FnF64Ptr(unsafe_from_address=ff), fields)
        var minted = fields.mint()
        if operation >= SD_SPLU and operation <= SD_FACTORIZED:
            factor_attached[DEVICE](minted, EntryRef(sparse_direct_fn_v1[DEVICE], 0))  # (its free alone is called through it)
        FnIntPtr(unsafe_from_address=result)[] = minted
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


# ---------------------------------------------------------------- exp(t A) B, for linalg's entry


#: the bits of the request's integer 4: which arrays lie on the device
comptime SX_THERE_A = 1
comptime SX_THERE_B = 2
comptime SX_THERE_U = 4
comptime SX_THERE_ANSWER = 8


def _operator_multiply[DEVICE: Bool](acting: OperatorView, a: FnIntPtr, k: Int, times: List[Float64], there: Int) raises:
    """`_expm_multiply` of a square linear operator (lane w1188): the same series over its products. Its diagonal is not known,
    so nothing is taken from it (SciPy estimates its trace by draws), and its 1-norm is the estimate of `onenorm_of_operator`,
    by products with it and with its transpose, as SciPy's is."""
    var who = String("expm_multiply")
    var n = acting.rows
    operator_needs(acting, OW_BOTH, who, String("A"))
    if a[unsafe_offset=2] != 0:
        raise Error("NotImplementedError: mojolearn.sparse.linalg.expm_multiply: u takes A as a matrix, sparse or dense; with a "
            + "LinearOperator leave it None")
    var given: List[Int] = [n * k]
    var b = _numbers[DEVICE](SfArray(a[unsafe_offset=1], FN_F32, given^, (there & SX_THERE_B) != 0))
    var words = StWords[DType.uint64, DEVICE](n * k, 0, False)
    b.into(words, n * k)
    var norm = onenorm_of_operator[DEVICE](acting, 2, 5, who).estimate  # (it waits: B's upload has ended)
    if not (norm < inf[DType.float64]()):
        raise Error("ValueError: mojolearn.sparse.linalg.expm_multiply: the linear operator answers infs or NaNs")
    b.keep()
    var none = SpCsr(n, n, 0)
    var run = WkWords[DEVICE](none)
    run.acting.append(OperatorTimes[DEVICE](acting, False, k, who))
    var found = StWords[DType.uint64, DEVICE](n * k, 0, False)
    for i in range(len(times)):  # driver-loop: over the times
        var ran = expm_action[DEVICE](run, n, 0, norm, 0.0, times[i], words, k, found)
        _served[DEVICE](ran)
        sp_words(found, n * k, a[unsafe_offset=4] + 4 * i * n * k, True, (there & SX_THERE_ANSWER) != 0)
    none.val.keep()  # read by the upload the waits ended


def _expm_multiply[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises:
    """addresses: 0 A (sparse, or n x n float32 words), 1 B (n x k float32 words), 2 U (as B; 0: none), 3 the times
    (float64), 4 the answer (times x n x k float32 words); ints: 0 A's dtype word, 1 n, 2 k, 3 the times' count, 4 which
    of them lie on the device (SX_THERE_*; of a sparse A, its values), 5 how many words A has where it is a linear operator,
    else 0. n and k are at least 1."""
    var n = q[unsafe_offset=1]
    var k = q[unsafe_offset=2]
    var there = q[unsafe_offset=4]
    var times = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=3])
    var a_at = a[unsafe_offset=0]
    var a_dtype = q[unsafe_offset=0]
    var desc = List[Int64]()
    if q[unsafe_offset=5] != 0:
        var acting = operator_admit(a_at, q[unsafe_offset=5], String("expm_multiply"), String("A"))
        if acting.rows != n or acting.cols != n:
            var shape: List[Int] = [acting.rows, acting.cols]
            raise Error("ValueError: expm_multiply: A is a LinearOperator of shape " + fn_shape_text(shape) + "; B's " + String(n)
                + " rows ask for a square one of that order")
        var held = operator_held_dense(acting)
        if held != 0:  # (a dense matrix on the device: from here on the array it was made of)
            a_at = held
            a_dtype = FN_F32
            there |= SX_THERE_A
        elif operator_as_matrix(acting, desc):
            a_at = Int(desc.unsafe_ptr())
            a_dtype = FN_F32 | SPARSE_LAYOUT_BIT
        else:
            _operator_multiply[DEVICE](acting, a, k, times, there)
            return
    var extents: List[Int] = [n, n]
    var given: List[Int] = [n * k]
    var beside = SfArray(a[unsafe_offset=2], FN_F32, given.copy(), (there & SX_THERE_U) != 0)
    var sides = series_sides[DEVICE](
        SfArray(a_at, a_dtype, extents^, (there & SX_THERE_A) != 0), beside, k)
    _ = len(desc)  # read through its address above
    var rows = sides.order
    var b = _numbers[DEVICE](SfArray(a[unsafe_offset=1], FN_F32, given^, (there & SX_THERE_B) != 0))
    var words = StWords[DType.uint64, DEVICE](rows * k, 0, False)
    b.into(words, n * k)
    var ones = SpD64(k * k if rows > n else 1)
    if rows > n:
        for c in range(k):  # small-loop(the identity below B, for the constant input)
            ones.host[c * k + c] = D64_ONE
        sp_send(words, ones.host, k * k, n * k)
    var norm = 0.0
    var mean = expm_shift[DEVICE](sides.turned, rows, sides.entries, norm)
    sides.keep()  # read by uploads the wait inside ended, as B and the identity are
    b.keep()
    ones.keep()
    var found = StWords[DType.uint64, DEVICE](rows * k, 0, False)
    for i in range(len(times)):  # driver-loop: over the times
        var ran = expm_action[DEVICE](sides.straight, rows, sides.entries, norm, mean, times[i], words, k, found)
        _served[DEVICE](ran)
        sp_words(found, n * k, a[unsafe_offset=4] + 4 * i * n * k, True, (there & SX_THERE_ANSWER) != 0)


def sparse_expm_action_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """exp(t A) B on the column DEVICE names, for gemm/linalg_fn_entry.mojo (module note)."""
    try:
        if na != SX_ADDRESSES or np != SX_INTS or not aa or not pp:
            raise Error("RuntimeError: mojolearn.sparse.linalg exponential entry: the request layout differs")
        _expm_multiply[DEVICE](FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp))
        if result:
            FnIntPtr(unsafe_from_address=result)[] = 0
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
