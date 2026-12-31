# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF sparse.linalg's SOLVERS (lane w740, 2026-12-23; section E of docs/plans/OPEN_WORK_0.9.2.md): the
table "mojolearn.sparse.linalg.v1", one `NativeDescriptorCall` per column (`sparse_linalg_fn_v1[DEVICE]`: DEVICE False
the host column, True this library's GPU; spectral/function_rows_sparse_linalg.mojo names the instance of the column).
core/schema/functions/sparse_linalg_solvers.json describes the fifteen public functions over the operations below.

Searched before adding: no public name solved a sparse system or answered a few eigenvalues of a sparse matrix; the
Lanczos and the LOBPCG served the spectral estimators alone (they are the bodies of eigsh and svds here). Ridge's
solver='sparse_cg' and 'lsqr' run cg and lsqr here (glm/ridge_named_run.mojo, lane w768a). The matrix-vector product is
the Lanczos' (spectral/spmv_order.mojo).

THE OPERATIONS: 0 cg, 1 bicgstab, 2 gmres, 3 minres, 4 lsqr, 5 lsmr, 6 eigsh, 7 eigs, 8 svds, 9 bicg, 10 cgs, 11 tfqmr,
12 qmr, 13 lgmres, 14 gcrotmk.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SL_FN_ADDRESSES): 0 A (a descriptor when its dtype word says so, else rows x cols float32 words), 1 b, 2 x0
    or v0 (0: not given), 3 the column's x_decomp table (the route row's companion: the dense steps of eigsh and svds),
    4 M (0: not given; as A), 5 Minv, 6 OPinv (likewise); 7 eigs' sigma, a number of the dtype at int 30, its rank at int 3.
    qmr's M1 and M2 are at 4 and 5; lgmres' outer_v and gcrotmk's CU at 5 (the vectors, one a row) and 6 (their images), with int 49 (what is left is
    wanted) and int 41 (discard_C): `_kept_given`
  ints (SL_FN_INTS): 0 A's dtype word, 1 rows, 2 columns, 3 b's rank, 4 .. 11 its extents, 12 x0's or v0's rank, 13 .. 20
    its extents, 21 maxiter / iter_lim (0: None), 22 restart (0: None), 23 preconditioner's code (0 None, 1 'jacobi'), 24
    check, 25 calc_var, 26 k, 27 which's code, 28 ncv (0: None), 29 return the vectors (svds: 2 'u', 3 'vh'), 30 solver's
    code, 31 rng's seed, 32 M's dtype word, 33 its rows, 34 its columns, 35 lgmres' inner_m / gcrotmk's m, 36 lgmres'
    outer_k / gcrotmk's k, 37 prepend_outer_v, 38 store_outer_Av, 39 gcrotmk's k given, 40 truncate's code, 41 sigma
    given, 42 mode's code; eigsh's and eigs' operators (lane w844): 43 Minv's dtype word, 44 its rows, 45 its columns, 46 .. 48
    OPinv's; 49 OPpart's code (0 None, 1 'r', 2 'i'); 50 b's dtype word, 51 x0's (the starts of the eigenvalue
    functions have none: read on the host); 52 .. 55 the ranks of A, M, Minv and OPinv (lgmres' and gcrotmk's lists: not
    read); 56 how many numbers args has, 57 its dtype word (address 8: the float32 numbers of the operator A's programs)
  floats (SL_FN_FLOATS): 0 rtol, 1 atol, 2 btol, 3 conlim, 4 damp, 5 shift, 6 tol, 7 sigma
THE RESULT: a RESULT this entry mints, its fields in the order SciPy returns them.

A LINEAR OPERATOR (lane w1188) stands where a matrix does: A, M (qmr's M1 and M2), Minv and OPinv may each be the uint32 words of
sparse.linalg's LinearOperator (operators/words.mojo), an array of one axis. `MatrixArgument` (spectral/sparse_lent.mojo) checks
the words and reads the shape from them, `SolveMatrix` holds either, and a solver's product is one operation whatever stands
there. An operator shows no entries: its size, by which a system is scaled, is what a few products with fixed signs show
(operators/measure.mojo), and preconditioner='jacobi', which reads A's diagonal, is refused. eigsh and svds iterate on an
operator by the Arnoldi basis of eigs (spectral/sparse_shift_solve.mojo `operator_solve`), and a problem that is solved whole
takes the operator's matrix, made by its products with the unit vectors.

THE SCALE of a linear system: when A's norm or b's largest entry is beyond 2^-10 .. 2^10 the solve runs on 2^e A and 2^f b
(sparse_mild_exponent), whose solution is 2^(f - e) x, and the answers are scaled back, all exactly; else a small b's
square would vanish in float32 and the solve end at 0. minres with a preconditioner keeps A as it is: its norms are taken
through M, whose scale is the caller's.

THE DIFFERENCES FROM SCIPY are in the docstrings: float32 results; the named preconditioner beside M; the fixed start
vector; the refused keywords. SciPy's order of checks is kept: A square, b's shape, M's shape, x0's shape, the
tolerances.

ON THE DEVICE (lane w913b). The twelve linear solvers read A, M (qmr's M1 and M2), b and x0 where a session has them: a dense
matrix or a sparse one's values, and the vectors (spectral/sparse_lent.mojo `SolveMatrix`, `lent_largest`); x, and lsqr's
var, then stay there, and the counts and norms are host numbers. Nothing of a solve crosses between two iterations but the
words of its stopping test. eigs and eigsh (lane w924a) read A so and leave v there, with sigma, M, Minv or OPinv too where
the problem is solved whole (spectral/sparse_pencil_run.mojo); w, by which the host chooses the wanted pairs, is a host
field. svds reads A there, assembles the matrix its iteration runs
on, [[0, A], [A^T, 0]], there and leaves u and vh there. A problem with sigma or M that is iterated on a sparse
factorization (spectral/sparse_shift_solve.mojo) reads the matrices as host words, which the factorization's ordering walks,
and leaves v on the device where A was lent there. Read on the host in every function: v0, lgmres' outer_v and gcrotmk's CU
(short lists the host reorders between two calls).

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import FnResult, fn_lent, fn_shape_text, FN_C64, FN_C128, FN_F32, FN_F64, FN_I64, FnF64Ptr, FnIntPtr
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.host.krylov_host import KrylovHostOps
from spectral.impl.sparse.solver.lanczos_types import LANCZOS_BE, LANCZOS_LA, LANCZOS_LM, LANCZOS_SA, LANCZOS_SM
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovMatrices, KrylovOps, KrylovWords, LS_EXTRA, PRE_JACOBI, PRE_MATRIX, PRE_NONE, gmres_sizes,
    gmres_solve, least_squares_sizes, lsmr_solve, lsqr_solve, minres_sizes, minres_solve,
)
from spectral.krylov_cells import (
    BD_STATE, KW_WORDS, LM_CONDA, LM_NORMA, LM_NORMAR, LM_NORMR, LM_NORMX, LQ_ACOND, LQ_ANORM, LQ_ARNORM, LQ_R1NORM,
    LQ_R2NORM, LQ_XNORM,
)
from spectral.krylov_device import KrylovDeviceOps
from spectral.krylov_flexible import (
    KeptVectors, gcrotmk_sizes, gcrotmk_solve, gcrotmk_steps, lgmres_sizes, lgmres_solve, lgmres_steps,
)
from spectral.krylov_short import (
    SHORT_BICG, SHORT_BICGSTAB, SHORT_CG, SHORT_CGS, SHORT_QMR, SHORT_TFQMR, short_sizes, short_solve,
)
from spectral.lobpcg import LOBPCG_MAX_ITERATIONS
from spectral.sparse_eigs_run import (
    EIGSH_NORMAL, EigsAsk, SVDS_ARPACK, SVDS_LOBPCG, SVDS_PROPACK, eigs_run, eigsh_run, svds_basis, svds_run, svds_whole,
)
from spectral.sparse_pencil_run import pencil_eigs, pencil_eigs_real, pencil_eigsh
from spectral.sparse_shift_solve import (
    operator_block_rows, operator_solve, operator_top_rows, shift_iterates, shift_solve,
)
from spectral.sparse_linalg_request import (
    SPARSE_SOLVE_A, SPARSE_SOLVE_ADDRESSES, SPARSE_SOLVE_ATOL, SPARSE_SOLVE_B, SPARSE_SOLVE_B_RANK, SPARSE_SOLVE_BTOL,
    SPARSE_SOLVE_CG, SPARSE_SOLVE_COLS, SPARSE_SOLVE_CONLIM, SPARSE_SOLVE_DAMP, SPARSE_SOLVE_FLOATS, SPARSE_SOLVE_INTS,
    SPARSE_SOLVE_LSQR, SPARSE_SOLVE_MAXITER, SPARSE_SOLVE_ROWS, SPARSE_SOLVE_RTOL,
    SPARSE_SOLVE_A_RANK, SPARSE_SOLVE_B_DTYPE, SPARSE_SOLVE_BICGSTAB, SPARSE_SOLVE_DTYPE, SPARSE_SOLVE_GMRES, SPARSE_SOLVE_M,
    SPARSE_SOLVE_M_DTYPE, SPARSE_SOLVE_M_RANK, SPARSE_SOLVE_MINRES, SPARSE_SOLVE_X0, SPARSE_SOLVE_X0_DTYPE, SPARSE_SOLVE_X0_RANK,
)
from core.member_dtypes import MEMBER_U32
from operators.words import OW_ADJOINT, OW_WORDS, OperatorView, op_int, op_words, operator_needs, operator_unsymmetric
from spectral.sparse_lent import (
    HomeOperand, LaidOperator, MatrixArgument, SolveMatrix, lay_out, lent_home_operand, lent_largest, operand_there,
)
from spectral.sparse_lent import slot_words  # lane w1090i: A and b in hand-off slots
from core.device_write import DEVICE_ARRAY_BIT
from max.gpu.host import DeviceBuffer
from spectral.sparse_operand import (
    SparseOperand, sparse_largest_word, sparse_mild_exponent, sparse_scaled_words, sparse_unit_exponent,
)
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.eigh_tridiag_cells import tf_ldexp
from x_decomp.linalg_ops_kit_run import LinKit

comptime SL_FN_ABI = "mojolearn.sparse.linalg.v1"
comptime SL_FN_OPERATION_COUNT = 15
comptime SL_FN_OPERATIONS = "0 cg -;1 bicgstab -;2 gmres -;3 minres -;4 lsqr -;5 lsmr -;6 eigsh -;7 eigs -;8 svds -;9 bicg -;10 cgs -;11 tfqmr -;12 qmr -;13 lgmres -;14 gcrotmk -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SL_FN_ADDRESSES = 9
comptime SL_FN_INTS = 58
comptime SL_FN_FLOATS = 8

comptime SL_OP_CG = 0
comptime SL_OP_BICGSTAB = 1
comptime SL_OP_GMRES = 2
comptime SL_OP_MINRES = 3
comptime SL_OP_LSQR = 4
comptime SL_OP_LSMR = 5
comptime SL_OP_EIGSH = 6
comptime SL_OP_EIGS = 7
comptime SL_OP_SVDS = 8
comptime SL_OP_BICG = 9
comptime SL_OP_CGS = 10
comptime SL_OP_TFQMR = 11
comptime SL_OP_QMR = 12
comptime SL_OP_LGMRES = 13
comptime SL_OP_GCROTMK = 14

comptime _A_A = 0
comptime _A_B = 1
comptime _A_X0 = 2
#: the slot the route row's companion fills
comptime SL_FN_XD = 3
comptime _A_M = 4
comptime _Q_DTYPE = 0
comptime _Q_ROWS = 1
comptime _Q_COLS = 2
comptime _Q_B_RANK = 3
comptime _Q_X0_RANK = 12
comptime _Q_MAXITER = 21
comptime _Q_RESTART = 22
comptime _Q_JACOBI = 23
comptime _Q_CHECK = 24
comptime _Q_VARIANCE = 25
comptime _Q_K = 26
comptime _Q_WHICH = 27
comptime _Q_NCV = 28
comptime _Q_VECTORS = 29
comptime _Q_SOLVER = 30
comptime _Q_SEED = 31
comptime _Q_M_DTYPE = 32
comptime _Q_INNER = 35
comptime _Q_OUTER = 36
comptime _Q_FRONT = 37
comptime _Q_STORED = 38
comptime _Q_K_GIVEN = 39
comptime _Q_TRUNCATE = 40
comptime _Q_SHIFTED = 41
comptime _Q_MODE = 42
comptime _A_MINV = 5
comptime _A_OPINV = 6
comptime _A_SIGMA = 7
comptime _Q_MINV = 43
comptime _Q_OPINV = 46
comptime _Q_PART = 49
comptime _Q_B_DTYPE = 50
comptime _Q_X0_DTYPE = 51
#: the ranks of the four matrix arguments (lane w1188): 1 is a linear operator's words, or refused
comptime _Q_A_RANK = 52
comptime _Q_M_RANK = 53
comptime _Q_MINV_RANK = 54
comptime _Q_OPINV_RANK = 55
comptime _A_ARGS = 8
comptime _Q_ARGS = 56
comptime _Q_ARGS_DTYPE = 57
comptime _F_SIGMA = 7
comptime _F_RTOL = 0
comptime _F_ATOL = 1
comptime _F_BTOL = 2
comptime _F_CONLIM = 3
comptime _F_DAMP = 4
comptime _F_SHIFT = 5
comptime _F_TOL = 6

comptime _I32_MAX = 2147483647
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _name(operation: Int) -> String:
    var names: List[String] = [
        "cg", "bicgstab", "gmres", "minres", "lsqr", "lsmr", "eigsh", "eigs", "svds", "bicg", "cgs", "tfqmr", "qmr",
        "lgmres", "gcrotmk",
    ]
    return names[operation].copy()


def _dims(q: FnIntPtr, at: Int) raises -> List[Int]:
    """The shape at ints `at` .. (rank, then the extents)."""
    var rank = q[unsafe_offset=at]
    if rank < 0 or rank > 8:
        raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request gives an array of rank " + String(rank))
    var dims = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[unsafe_offset=at + 1 + k])
    return dims^


def _is_vector(dims: List[Int], n: Int) -> Bool:
    """(n,) or (n, 1), SciPy's forms of a right side and a start."""
    return (len(dims) == 1 and dims[0] == n) or (len(dims) == 2 and dims[0] == n and dims[1] == 1)


def _argument(a: FnIntPtr, q: FnIntPtr, slot: Int, dtype_at: Int, rank_at: Int, who: String,
              what: String) raises -> MatrixArgument:
    """The matrix argument at address `slot`: its dtype word at int `dtype_at`, its extents the two after it."""
    return MatrixArgument(a[unsafe_offset=slot], q[unsafe_offset=dtype_at], q[unsafe_offset=rank_at],
                          q[unsafe_offset=dtype_at + 1], q[unsafe_offset=dtype_at + 2], who, what)


def _system(a: FnIntPtr, q: FnIntPtr, who: String) raises -> MatrixArgument:
    """A, with args' numbers in its programs where the call gives any."""
    var one = _argument(a, q, _A_A, _Q_DTYPE, _Q_A_RANK, who, String("A"))
    one.take_args(a[unsafe_offset=_A_ARGS], q[unsafe_offset=_Q_ARGS], q[unsafe_offset=_Q_ARGS_DTYPE], who)
    return one^


def _vector[DEVICE: Bool](who: String, what: String, address: Int, dtype: Int, dims: List[Int], n: Int, rows: Int,
                          cols: Int) raises -> Float32:
    """b or x0 checked where it lies; the largest magnitude of a lent one, which its check has found (a host one's: 0, the
    entry looks for b's when it needs it)."""
    if not _is_vector(dims, n):
        var shape: List[Int] = [rows, cols]
        raise Error("ValueError: shapes of A " + fn_shape_text(shape) + " and " + what + " " + fn_shape_text(dims)
            + " are incompatible")
    var most = Float32(0.0)
    var finite = True
    comptime if DEVICE:
        if on_device(dtype):
            most = lent_largest(address, n)
            finite = most >= Float32(0.0)
        else:
            finite = host_all_finite_f32(_F32P(unsafe_from_address=address), n)
    else:
        finite = host_all_finite_f32(_F32P(unsafe_from_address=address), n)
    if not finite:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + " must not contain infs or NaNs")
    return most


def _not_negative(who: String, name: String, value: Float64) raises -> Float32:
    if not (value >= 0.0):
        raise Error("ValueError: 'mojolearn.sparse.linalg." + who + "' called with invalid `" + name + "`; if set, `"
            + name + "` must be a real, non-negative number.")
    return Float32(value)


def _finite_number(who: String, name: String, value: Float64) raises -> Float32:
    var x = Float32(value)
    if not (abs(x) <= Float32.MAX):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " must be a finite number")
    return x


def _word(mut fields: FnResult, which: Int, value: Int) raises:
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(which, List[Int]()))[] = Int64(value)


def _number(mut fields: FnResult, which: Int, value: Float32) raises:
    _F32P(unsafe_from_address=fields.alloc(which, List[Int]()))[] = value


# ---------------------------------------------------------------- the linear systems


def _answer[O: KrylovOps](mut ops: O, buffer: Int, which: Int, n: Int, back: Int, mut held: LentAnswers,
                          mut fields: FnResult) raises:
    """Field `which`: the n words of a solve's buffer times 2^back; it stays on the device in a call that was lent an array
    (complete after the entry's one wait)."""
    var at = held.alloc(fields, which, [n])
    if held.there:
        ops.give(buffer, n, KrylovWords(at, True, back))
        return
    ops.fetch(buffer, n, at)
    if back != 0:
        _scale_in_place(at, n, back)


def _scale_in_place(at: Int, count: Int, k: Int):
    var p = _F32P(unsafe_from_address=at)
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def part(t: Int) {imm p, imm count, imm chunk, imm k}:
        for i in range(t * chunk, min(t * chunk + chunk, count)):  # this task's words
            p.unsafe_store(i, tf_ldexp(p.unsafe_load(i), k))

    host_parallelize(part, tasks)


def _solve[O: KrylovOps](operation: Int, mut ops: O, m: Int, n: Int, ask: KrylovAsk, e: Int, f: Int,
                         mut kept: KeptVectors, mut held: LentAnswers, mut fields: FnResult) raises:
    """The solver of `operation` on 2^e A and 2^f b, and its answer's fields scaled back."""
    if operation == SL_OP_LSQR or operation == SL_OP_LSMR:
        var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
        var itn = 0
        if operation == SL_OP_LSQR:
            itn = lsqr_solve(ops, m, n, ask, words)
        else:
            itn = lsmr_solve(ops, m, n, ask, words)
        _answer(ops, KB_X, 0, n, e - f, held, fields)
        _word(fields, 1, Int(words[BD_STATE]))
        _word(fields, 2, itn)
        if operation == SL_OP_LSQR:
            _number(fields, 3, tf_ldexp(words[LQ_R1NORM], -f))
            _number(fields, 4, tf_ldexp(words[LQ_R2NORM], -f))
            _number(fields, 5, tf_ldexp(words[LQ_ANORM], -e))
            _number(fields, 6, words[LQ_ACOND])
            _number(fields, 7, tf_ldexp(words[LQ_ARNORM], -e - f))
            _number(fields, 8, tf_ldexp(words[LQ_XNORM], e - f))
            # without calc_var SciPy's var is the zeros the buffer started with
            _answer(ops, LS_EXTRA, 9, n, 2 * e if ask.variance else 0, held, fields)
        else:
            _number(fields, 3, tf_ldexp(words[LM_NORMR], -f))
            _number(fields, 4, tf_ldexp(words[LM_NORMAR], -e - f))
            _number(fields, 5, tf_ldexp(words[LM_NORMA], -e))
            _number(fields, 6, words[LM_CONDA])
            _number(fields, 7, tf_ldexp(words[LM_NORMX], e - f))
        return
    var info = 0
    if operation == SL_OP_CG:
        info = short_solve[SHORT_CG](ops, n, ask)
    elif operation == SL_OP_BICGSTAB:
        info = short_solve[SHORT_BICGSTAB](ops, n, ask)
    elif operation == SL_OP_BICG:
        info = short_solve[SHORT_BICG](ops, n, ask)
    elif operation == SL_OP_CGS:
        info = short_solve[SHORT_CGS](ops, n, ask)
    elif operation == SL_OP_TFQMR:
        info = short_solve[SHORT_TFQMR](ops, n, ask)
    elif operation == SL_OP_QMR:
        info = short_solve[SHORT_QMR](ops, n, ask)
    elif operation == SL_OP_GMRES:
        info = gmres_solve(ops, n, ask)
    elif operation == SL_OP_LGMRES:
        info = lgmres_solve(ops, n, ask, kept)
    elif operation == SL_OP_GCROTMK:
        info = gcrotmk_solve(ops, n, ask, kept)
    else:
        info = minres_solve(ops, n, ask)
    _answer(ops, KB_X, 0, n, e - f, held, fields)
    _word(fields, 1, info)


def _kept_given(who: String, a: FnIntPtr, q: FnIntPtr, n: Int) raises -> KeptVectors:
    """(lane w844) lgmres' outer_v and gcrotmk's CU: the vectors, one a row, at address 5, the images of the last of them
    at address 6; int 49: whether the caller wants what is left."""
    var kept = KeptVectors()
    kept.want = q[unsafe_offset=_Q_PART] != 0
    var name = String("outer_v") if who == "lgmres" else String("CU")
    var rows = q[unsafe_offset=_Q_MINV + 1] if a[unsafe_offset=_A_MINV] != 0 else 0
    var with_image = q[unsafe_offset=_Q_OPINV + 1] if a[unsafe_offset=_A_OPINV] != 0 else 0
    if rows > 0 and q[unsafe_offset=_Q_MINV + 2] != n or with_image > 0 and q[unsafe_offset=_Q_OPINV + 2] != n:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " holds vectors of another length than b's, "
            + String(n))
    if with_image > rows:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " holds more images than vectors")
    if rows == 0:
        return kept^
    var first = max(rows - n, 0) if who == "gcrotmk" else 0  # (no more than n of them are independent: the newest)
    kept.count = rows - first
    kept.imaged = min(with_image, kept.count)
    kept.vectors.extend(fn_lent[DType.float32](a[unsafe_offset=_A_MINV] + 4 * first * n, kept.count * n))
    kept.images = List[Float32](length=(kept.count - kept.imaged) * n, fill=Float32(0.0))
    kept.images.extend(fn_lent[DType.float32](a[unsafe_offset=_A_OPINV] + 4 * (with_image - kept.imaged) * n, kept.imaged * n))
    if not (host_all_finite_f32(_F32P(unsafe_from_address=Int(kept.vectors.unsafe_ptr())), kept.count * n)
            and host_all_finite_f32(_F32P(unsafe_from_address=Int(kept.images.unsafe_ptr())), kept.count * n)):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " must not contain infs or NaNs")
    return kept^


def _kept_answer(operation: Int, kept: KeptVectors, n: Int, discard: Bool, mut fields: FnResult) raises:
    """What the call leaves in outer_v or CU, in the order the next call takes it: the vectors, those without an image
    first, and the images of the last of them. gcrotmk adds the solution, without an image; discard_C leaves no image and
    the solution last, as SciPy orders its list."""
    var u = kept.vectors.copy()
    var c = List[Float32]()
    var imaged = 0 if operation == SL_OP_GCROTMK and discard else kept.imaged
    var count = kept.count
    if imaged > 0:
        c.extend(Span(kept.images)[(count - imaged) * n : count * n])
    if operation == SL_OP_GCROTMK and kept.solved:
        var x = fn_lent[DType.float32](Int(fields.fields[0].data.unsafe_ptr()), n)
        if discard:
            u.extend(x)
        else:
            u = List[Float32](capacity=(count + 1) * n)
            u.extend(x)
            u.extend(Span(kept.vectors))
        count += 1
    var outer = operation == SL_OP_LGMRES
    var to = fields.alloc(fields.named(String("outer_v_next") if outer else String("U_next"), FN_F32), [count, n])
    fn_lent[DType.float32](to, count * n).copy_from(Span(u)[: count * n])
    var at = fields.alloc(fields.named(String("outer_Av_next") if outer else String("C_next"), FN_F32), [imaged, n])
    fn_lent[DType.float32](at, imaged * n).copy_from(Span(c)[: imaged * n])


def _preconditioner[DEVICE: Bool](address: Int, dtype: Int, n: Int, who: String) raises -> SolveMatrix[DEVICE]:
    """The matrix given, or the identity for the one of qmr's M1 and M2 that was not (0)."""
    if address != 0:
        return SolveMatrix[DEVICE](address, dtype, n, n, who)
    var one = SparseOperand()
    for i in range(n):  # driver-loop: over the identity's rows (structure)
        one.offsets.append(Int32(i))
        one.columns.append(Int32(i))
        one.values.append(Float32(1.0))
    one.offsets.append(Int32(n))
    one.own(n, n)
    return SolveMatrix[DEVICE](one^)


def _linear[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    var who = _name(operation)
    var a_given = _system(a, q, who)
    var m = a_given.rows
    var n = a_given.cols
    var least_squares = operation == SL_OP_LSQR or operation == SL_OP_LSMR
    if not least_squares and m != n:
        var shape: List[Int] = [m, n]
        raise Error("ValueError: expected square matrix, but got shape=(" + fn_shape_text(shape) + ",)")
    if m == 0 or n == 0:
        raise Error("ValueError: `A` must not be empty.")
    # A AND b IN HAND-OFF SLOTS (lane w1090i; an estimator's request, glm/ridge_named_run.mojo: an address below 0 is THE
    # FOLD X WORD of a slot of dense float32 words): each copied device to device into a buffer of this entry's context,
    # which the solve then reads as an array lent on the device; its answers come home, as an estimator's coefficients
    # do. Two compares for every other call
    var a_at = a_given.address
    var a_dtype = a_given.dtype
    var b_from = a[unsafe_offset=_A_B]
    var b_dtype = q[unsafe_offset=_Q_B_DTYPE]
    var slotted = List[DeviceBuffer[DType.float32]]()
    if a_at < 0 or b_from < 0:
        comptime if DEVICE:
            var a_slotted = a_at < 0
            var b_slotted = b_from < 0
            if a_slotted:
                slotted.append(slot_words(a_at, m * n))
            if b_slotted:
                slotted.append(slot_words(b_from, m))
            # (both addresses after the list's last growth: A's copy first, b's last)
            if a_slotted:
                a_at = Int(slotted[0].unsafe_ptr())
                a_dtype = a_dtype | DEVICE_ARRAY_BIT
            if b_slotted:
                b_from = Int(slotted[len(slotted) - 1].unsafe_ptr())
                b_dtype = b_dtype | DEVICE_ARRAY_BIT
        else:
            raise Error("RuntimeError: mojolearn.sparse.linalg entry: a device slot was handed to the host column")
    var b_most = _vector[DEVICE](who, String("b"), b_from, b_dtype, _dims(q, _Q_B_RANK), m, m, n)
    var pre = PRE_JACOBI if q[unsafe_offset=_Q_JACOBI] != 0 else PRE_NONE
    var m_given = _argument(a, q, _A_M, _Q_M_DTYPE, _Q_M_RANK, who, String("M1") if operation == SL_OP_QMR else String("M"))
    if m_given.address != 0:
        if m_given.rows != m or m_given.cols != n:
            raise Error("ValueError: matrix and preconditioner have different shapes")
        if pre != PRE_NONE:
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": M and preconditioner are two preconditioners; "
                + "pass one of them")
        if (operation == SL_OP_CG or operation == SL_OP_MINRES) and m_given.is_operator() and operator_unsymmetric(
                OperatorView(m_given.address, op_int(op_words(m_given.address), OW_WORDS))):
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": M must be symmetric, and this multigrid cycle is not: "
                + "take cycle='V' or 'W', the same presmoother and postsmoother, and a hierarchy of a symmetric matrix, or solve "
                + "with gmres or bicgstab")
        pre = PRE_MATRIX
    var kept = KeptVectors()
    var m2_given = Optional[MatrixArgument](None)
    if operation == SL_OP_LGMRES or operation == SL_OP_GCROTMK:
        kept = _kept_given(who, a, q, n)
    elif a[unsafe_offset=_A_MINV] != 0:  # qmr's M2 (its M1 is M; lane w844)
        var other = _argument(a, q, _A_MINV, _Q_MINV, _Q_MINV_RANK, who, String("M2"))
        if other.rows != m or other.cols != n:
            raise Error("ValueError: matrix and preconditioner have different shapes")
        pre = PRE_MATRIX
        m2_given = Optional(other^)
    if a[unsafe_offset=_A_X0] != 0:
        _ = _vector[DEVICE](who, String("x0"), a[unsafe_offset=_A_X0], q[unsafe_offset=_Q_X0_DTYPE], _dims(q, _Q_X0_RANK), n, m, n)
    var atol = _not_negative(who, String("atol"), f[unsafe_offset=_F_ATOL])
    var btol = _not_negative(who, String("btol"), f[unsafe_offset=_F_BTOL])
    var rtol = _finite_number(who, String("rtol"), f[unsafe_offset=_F_RTOL])
    var conlim = _not_negative(who, String("conlim"), f[unsafe_offset=_F_CONLIM])
    var damp = _finite_number(who, String("damp"), f[unsafe_offset=_F_DAMP])
    var shift = _finite_number(who, String("shift"), f[unsafe_offset=_F_SHIFT])
    var maxiter = q[unsafe_offset=_Q_MAXITER]
    if maxiter == 0:
        # SciPy's defaults
        maxiter = 10 * n
        if operation == SL_OP_MINRES:
            maxiter = 5 * n
        elif operation == SL_OP_LSQR:
            maxiter = 2 * n
        elif operation == SL_OP_LSMR:
            maxiter = min(m, n)
        elif operation == SL_OP_TFQMR:
            maxiter = min(10000, 10 * n)
        elif operation == SL_OP_LGMRES or operation == SL_OP_GCROTMK:
            maxiter = 1000
    # the steps of a cycle, the vectors kept between two, and the rows of the basis
    var restart = min(q[unsafe_offset=_Q_RESTART] if q[unsafe_offset=_Q_RESTART] > 0 else 20, n)
    var outer = 0
    var basis = 0
    if operation == SL_OP_GMRES:
        basis = restart + 1
    elif operation == SL_OP_LGMRES:
        restart = q[unsafe_offset=_Q_INNER]
        outer = q[unsafe_offset=_Q_OUTER]
        basis = lgmres_steps(n, restart, max(outer, kept.count)) + 1
    elif operation == SL_OP_GCROTMK:
        restart = q[unsafe_offset=_Q_INNER]
        outer = q[unsafe_offset=_Q_OUTER] if q[unsafe_offset=_Q_K_GIVEN] != 0 else restart
        basis = gcrotmk_steps(n, restart, max(outer, kept.count)) + 1
    if basis > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": a basis of " + String(basis) + " vectors of "
            + String(n) + " elements passes 2^31 - 1 elements; ask for fewer steps a cycle")
    var system = SolveMatrix[DEVICE](a_at, a_dtype, m, n, who)
    if pre == PRE_JACOBI and system.is_operator():
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": preconditioner='jacobi' divides by A's diagonal, which a "
            + "linear operator does not show; pass M, an operator or a matrix that approximates A's inverse")
    # A and M finite; the powers of two that bring A and b near 1 (module note)
    var norm = system.norm(who)
    var e = 0 if operation == SL_OP_MINRES and pre != PRE_NONE else sparse_mild_exponent(norm)
    var b_there = on_device(b_dtype)
    var b_exp = sparse_mild_exponent(b_most if b_there else sparse_largest_word(b_from, m))
    system.scale(e)
    var held_b = List[Float32]()
    var b_at = KrylovWords(b_from, b_there, b_exp if b_there else 0)
    if b_exp != 0 and not b_there:
        held_b = sparse_scaled_words(b_at.address, m, b_exp)
        b_at.address = Int(held_b.unsafe_ptr())
    var held_x = List[Float32]()
    var x_there = a[unsafe_offset=_A_X0] != 0 and on_device(q[unsafe_offset=_Q_X0_DTYPE])
    var x_at = KrylovWords(a[unsafe_offset=_A_X0], x_there, b_exp - e if x_there else 0)
    if x_at.given() and b_exp != e and not x_there:
        held_x = sparse_scaled_words(x_at.address, n, b_exp - e)
        x_at.address = Int(held_x.unsafe_ptr())
    # (gcrotmk's list of kept vectors, which the host assembles, takes the solution too: then x is a host field)
    var answers = LentAnswers((system.there() or b_there or x_there) and len(slotted) == 0
                              and not (operation == SL_OP_GCROTMK and kept.want))
    # lsqr's and lsmr's tolerances are relative to b and A; the others' atol is a norm of b's size
    var ask = KrylovAsk(b=b_at.copy(), x0=x_at.copy(), rtol=rtol,
                        atol=atol if least_squares else tf_ldexp(atol, b_exp), btol=btol, conlim=conlim,
                        damp=tf_ldexp(abs(damp), e), shift=tf_ldexp(shift, e), maxiter=maxiter,
                        restart=restart, pre=pre, check=q[unsafe_offset=_Q_CHECK] != 0, variance=q[unsafe_offset=_Q_VARIANCE] != 0, outer=outer,
                        front=q[unsafe_offset=_Q_FRONT] != 0, stored=q[unsafe_offset=_Q_STORED] != 0, smallest=q[unsafe_offset=_Q_TRUNCATE] != 0)
    var turned = SolveMatrix[DEVICE]()
    if least_squares or operation == SL_OP_BICG or operation == SL_OP_QMR:
        turned = system.turned(who)
    var m_op = SolveMatrix[DEVICE]()
    var m_turned = SolveMatrix[DEVICE]()
    var m_exp = 0
    if pre == PRE_MATRIX:
        m_op = _preconditioner[DEVICE](m_given.address, m_given.dtype, n, who)
        # M's scale changes no iterate (but minres' tests), so its norm is brought to 1 where that keeps it in range
        var g = sparse_mild_exponent(m_op.norm(who))
        if g != 0 and operation != SL_OP_MINRES:
            m_op.scale(g)
            m_exp = g
        if operation == SL_OP_BICG or operation == SL_OP_QMR:
            m_turned = m_op.turned(who)
    # the scale of an image M A dx (jacobi's M undoes A's); gcrotmk's c = A u stays a unit vector and u takes A's
    var image_exp = 0 if pre == PRE_JACOBI else e + m_exp
    if kept.count > 0:
        if operation == SL_OP_LGMRES and image_exp != 0:
            _scale_in_place(Int(kept.images.unsafe_ptr()), kept.count * n, image_exp)
        elif operation == SL_OP_GCROTMK and e != 0:
            _scale_in_place(Int(kept.vectors.unsafe_ptr()), kept.count * n, -e)
    var matrices = KrylovMatrices(system.csr(), turned.csr(), m_op.csr(), m_turned.csr())
    var right = SolveMatrix[DEVICE]()
    var right_turned = SolveMatrix[DEVICE]()
    if pre == PRE_MATRIX and operation == SL_OP_QMR:
        right = _preconditioner[DEVICE](m2_given.value().address if m2_given else 0, m2_given.value().dtype if m2_given else 0,
                                        n, who)
        right.scale(sparse_mild_exponent(right.norm(who)))  # its scale changes no iterate either
        right_turned = right.turned(who)
        matrices.m2 = right.csr()
        matrices.m2t = right_turned.csr()
    var sizes: List[Int]
    if operation == SL_OP_GMRES:
        sizes = gmres_sizes(n, restart, pre)
    elif operation == SL_OP_LGMRES:
        sizes = lgmres_sizes(n, restart, max(outer, kept.count), ask.stored, pre)
    elif operation == SL_OP_GCROTMK:
        sizes = gcrotmk_sizes(n, restart, max(outer, kept.count), ask.smallest or kept.count > 0, pre)
    elif operation == SL_OP_MINRES:
        sizes = minres_sizes(n, pre)
    elif least_squares:
        sizes = least_squares_sizes(m, n)
    else:
        sizes = short_sizes(_short(operation), n, pre)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, matrices, sizes, basis)
        _solve(operation, ops, m, n, ask, e, b_exp, kept, answers, fields)
        if answers.there:
            ctx.synchronize()  # the answers that stay are complete
        _ = ops^
    else:
        var ops = KrylovHostOps(matrices, sizes)
        _solve(operation, ops, m, n, ask, e, b_exp, kept, answers, fields)
        _ = ops^
    if kept.want:
        if operation == SL_OP_LGMRES and image_exp != 0:
            _scale_in_place(Int(kept.images.unsafe_ptr()), kept.count * n, -image_exp)
        elif operation == SL_OP_GCROTMK and e != 0:
            _scale_in_place(Int(kept.vectors.unsafe_ptr()), kept.count * n, e)
        _kept_answer(operation, kept, n, q[unsafe_offset=_Q_SHIFTED] != 0, fields)
    answers.give(fields)
    system.keep()  # read through their addresses above
    turned.keep()
    m_op.keep()
    m_turned.keep()
    right.keep()
    right_turned.keep()
    _ = len(a_given.desc)  # likewise, a matrix' description made of an operator's words
    _ = len(m_given.desc)
    _ = m2_given^
    _ = len(slotted)  # the slots' copies, read through their addresses above
    _ = len(held_b)
    _ = len(held_x)


def _short(operation: Int) -> Int:
    """The number spectral/krylov_short.mojo gives the method of `operation`."""
    if operation == SL_OP_CG:
        return SHORT_CG
    if operation == SL_OP_BICGSTAB:
        return SHORT_BICGSTAB
    if operation == SL_OP_BICG:
        return SHORT_BICG
    if operation == SL_OP_CGS:
        return SHORT_CGS
    return SHORT_TFQMR if operation == SL_OP_TFQMR else SHORT_QMR


# ---------------------------------------------------------------- the eigenvalues


def _start_vector(who: String, a: FnIntPtr, q: FnIntPtr, n: Int, at: Int, total: Int) raises -> List[Float32]:
    """v0 (n elements) at place `at` of a vector of `total`, the rest 0; empty without a v0."""
    if a[unsafe_offset=_A_X0] == 0:
        return List[Float32]()
    var dims = _dims(q, _Q_X0_RANK)
    if not _is_vector(dims, n):
        raise Error("ValueError: `v0` must have shape (" + String(n) + ",).")
    var src = _F32P(unsafe_from_address=a[unsafe_offset=_A_X0])
    if not host_all_finite_f32(src, n):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": v0 must not contain infs or NaNs")
    var v0 = List[Float32](length=total, fill=Float32(0.0))
    var nonzero = False
    for i in range(n):  # native input marshaling: the caller's start vector, once a call
        v0[at + i] = src[unsafe_offset=i]
        if src[unsafe_offset=i] != Float32(0.0):
            nonzero = True
    if not nonzero:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": Starting vector is zero.")
    return v0^


def _eigen_ask(who: String, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> EigsAsk:
    var ask = EigsAsk()
    ask.address = a[unsafe_offset=_A_A]
    ask.dtype = q[unsafe_offset=_Q_DTYPE]
    ask.k = q[unsafe_offset=_Q_K]
    ask.which = q[unsafe_offset=_Q_WHICH]
    ask.tol = _not_negative(who, String("tol"), f[unsafe_offset=_F_TOL])
    ask.seed = UInt64(q[unsafe_offset=_Q_SEED])
    ask.vectors = q[unsafe_offset=_Q_VECTORS] != 0
    ask.side = q[unsafe_offset=_Q_VECTORS]
    ask.shifted = q[unsafe_offset=_Q_SHIFTED] != 0
    ask.sigma = _finite_number(who, String("sigma"), f[unsafe_offset=_F_SIGMA]) if ask.shifted else Float32(0.0)
    if a[unsafe_offset=_A_SIGMA] != 0:  # eigs' sigma: a number, real or complex (lane w844)
        if q[unsafe_offset=_Q_B_RANK] > 1 or (q[unsafe_offset=_Q_B_RANK] == 1 and q[unsafe_offset=_Q_B_RANK + 1] != 1):
            raise Error("TypeError: mojolearn.sparse.linalg." + who + ": sigma must be one number or None")
        var dtype = q[unsafe_offset=_Q_SOLVER]
        var re: Float64
        var im = Float64(0.0)
        if dtype == FN_C128 or dtype == FN_F64:
            var words = fn_lent[DType.float64](a[unsafe_offset=_A_SIGMA], 2 if dtype == FN_C128 else 1)
            re = words[0]
            im = words[1] if dtype == FN_C128 else im
        else:
            var words = fn_lent[DType.float32](a[unsafe_offset=_A_SIGMA], 2 if dtype == FN_C64 else 1)
            re = Float64(words[0])
            im = Float64(words[1]) if dtype == FN_C64 else im
        ask.shifted = True
        ask.sigma = _finite_number(who, String("sigma"), re)
        ask.sigma_im = _finite_number(who, String("sigma"), im)
    ask.mode = q[unsafe_offset=_Q_MODE]
    return ask^


def _kit(a: FnIntPtr) raises -> LinKit:
    """The typed kit over the column's x_decomp table."""
    if a[unsafe_offset=SL_FN_XD] == 0:
        raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request names no x_decomp table")
    var xd = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=SL_FN_XD])[unsafe_offset=0], 0)
    var caps = entry_ref_call(xd, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return LinKit(xd, caps)


def _operators(who: String, a: FnIntPtr, q: FnIntPtr, n: Int, mut ask: EigsAsk, mut held: List[MatrixArgument]) raises:
    """Minv, OPinv and OPpart, in SciPy's words (scipy/sparse/linalg/_eigen/arpack/arpack.py)."""
    if not ask.shifted:
        if a[unsafe_offset=_A_OPINV] != 0:
            raise Error("ValueError: OPinv should not be specified with sigma = None.")
        if q[unsafe_offset=_Q_PART] != 0:
            raise Error("ValueError: OPpart should not be specified with sigma = None or complex A")
        if a[unsafe_offset=_A_MINV] != 0 and a[unsafe_offset=_A_M] == 0:
            raise Error("ValueError: Minv should not be specified with M = None.")
    else:
        if a[unsafe_offset=_A_MINV] != 0:
            raise Error("ValueError: Minv should not be specified when sigma is")
        ask.imaginary = q[unsafe_offset=_Q_PART] == 2
        if ask.imaginary and ask.sigma_im == Float32(0.0):
            raise Error("ValueError: OPpart cannot be 'i' if sigma is real")
    for which in range(2):  # small-loop(the two operators)
        var name = String("Minv") if which == 0 else String("OPinv")
        var one = _argument(a, q, _A_MINV if which == 0 else _A_OPINV, _Q_MINV if which == 0 else _Q_OPINV,
                            _Q_MINV_RANK if which == 0 else _Q_OPINV_RANK, who, name)
        if one.address != 0 and (one.rows != n or one.cols != n):
            var given: List[Int] = [one.rows, one.cols]
            var wanted: List[Int] = [n, n]
            raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name
                + " has shape " + fn_shape_text(given) + ", should be " + fn_shape_text(wanted))
        if which == 0:
            ask.minv = one.address
            ask.minv_dtype = one.dtype
        else:
            ask.opinv = one.address
            ask.opinv_dtype = one.dtype
        held.append(one^)


def _lanczos_which(code: Int) -> Int:
    """The Lanczos' word for eigsh's `which` of the request."""
    var codes: List[Int] = [LANCZOS_LM, LANCZOS_SM, LANCZOS_LA, LANCZOS_SA, LANCZOS_BE]
    return codes[code]


def _brought_home(mut address: Int, mut dtype: Int, n: Int, mut home: List[HomeOperand]) raises:
    """An n x n matrix argument that lies on the device as a host caller would give it, over words `home` keeps."""
    if operand_there(address, dtype):
        home.append(lent_home_operand(address, dtype, n, n))
        address = home[len(home) - 1].address()
        dtype = home[len(home) - 1].dtype


def _operator_eigenvalues[DEVICE: Bool](who: String, a: FnIntPtr, n: Int, symmetric: Bool, mut ask: EigsAsk,
                                        mut laid: List[LaidOperator[DEVICE]], mut fields: FnResult) raises -> Bool:
    """eigsh and eigs where a matrix argument is a linear operator (lane w1188). True: solved here, matrix-free
    (spectral/sparse_shift_solve.mojo `operator_solve`). False: the entry goes on, as with matrices: eigs of A alone, whose
    iteration takes an operator as it takes a matrix; and a problem that is solved whole, of a basis as long as the matrix or,
    because sigma came without OPinv or M without Minv, with an inverse to make: then each operator is laid out in `laid`."""
    if not symmetric and not ask.shifted and ask.m == 0:
        return False
    var inverse = ask.opinv != 0 if ask.shifted else (ask.m == 0 or ask.minv != 0)
    if not inverse or ask.ncv >= n:
        ask.laid = ask.dtype == MEMBER_U32
        lay_out[DEVICE](ask.address, ask.dtype, who, laid)
        lay_out[DEVICE](ask.m, ask.m_dtype, who, laid)
        lay_out[DEVICE](ask.minv, ask.minv_dtype, who, laid)
        lay_out[DEVICE](ask.opinv, ask.opinv_dtype, who, laid)
        return False
    var there = False
    var home = List[HomeOperand]()
    comptime if DEVICE:
        # (an operator made of a matrix holds its words: one download of each that lies on the device, once a call)
        there = operand_there(ask.address, ask.dtype)
        _brought_home(ask.address, ask.dtype, n, home)
        _brought_home(ask.m, ask.m_dtype, n, home)
        _brought_home(ask.minv, ask.minv_dtype, n, home)
        _brought_home(ask.opinv, ask.opinv_dtype, n, home)
    if symmetric:
        ask.which = _lanczos_which(ask.which)
    var kit = _kit(a)
    try:
        operator_solve[DEVICE](kit, n, ask, symmetric, there, fields)
    finally:
        kit.close()
    _ = len(home)  # read through its addresses above
    return True


def _eigenvalues[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """eigsh and eigs, in SciPy's order of checks."""
    var who = _name(operation)
    var symmetric = operation == SL_OP_EIGSH
    var held = List[MatrixArgument]()  # what the arguments' addresses name past the solve
    held.append(_system(a, q, who))
    held.append(_argument(a, q, _A_M, _Q_M_DTYPE, _Q_M_RANK, who, String("M")))
    var rows = held[0].rows
    var n = held[0].cols
    if rows != n:
        var shape: List[Int] = [rows, n]
        raise Error("ValueError: expected square matrix (shape=" + fn_shape_text(shape) + ")")
    if held[1].address != 0 and (held[1].rows != n or held[1].cols != n):
        var given: List[Int] = [held[1].rows, held[1].cols]
        var wanted: List[Int] = [n, n]
        raise Error("ValueError: wrong M dimensions " + fn_shape_text(given) + ", should be " + fn_shape_text(wanted))
    var ask = _eigen_ask(who, a, q, f)
    ask.address = held[0].address
    ask.dtype = held[0].dtype
    ask.m = held[1].address
    ask.m_dtype = held[1].dtype
    var k = ask.k
    if k <= 0:
        if symmetric:
            raise Error("ValueError: k must be greater than 0.")
        raise Error("ValueError: k=" + String(k) + " must be greater than 0.")
    if k >= (n if symmetric else n - 1):
        # (SciPy raises for a sparse A and calls the dense solver, with a warning, for a dense one)
        if symmetric:
            raise Error("TypeError: mojolearn.sparse.linalg.eigsh: k must be less than N = " + String(n)
                + ". Use mojolearn.linalg.eigh on the dense matrix for all the eigenvalues, or reduce k.")
        raise Error("TypeError: mojolearn.sparse.linalg.eigs: k must be less than N - 1 = " + String(n - 1)
            + ". Use mojolearn.linalg.eig on the dense matrix for all the eigenvalues, or reduce k.")
    var ncv = q[unsafe_offset=_Q_NCV]
    if ncv == 0:
        ncv = min(n, max(2 * k + 1, 20))
    elif symmetric and (ncv > n or ncv <= k):
        raise Error("ValueError: ncv must be k<ncv<=n, ncv=" + String(ncv))
    elif not symmetric and (ncv > n or ncv <= k + 1):
        raise Error("ValueError: ncv must be k+1<ncv<=n, ncv=" + String(ncv))
    if ask.mode != EIGSH_NORMAL and (not ask.shifted or ask.sigma == Float32(0.0)):
        raise Error("ValueError: mojolearn.sparse.linalg.eigsh: mode chooses the shifted eigenvalues of a sigma other than "
            + "0; pass sigma, or mode='normal'")
    _operators(who, a, q, n, ask, held)
    # the restart needs a vector beside the k kept ones and the residual's
    ask.ncv = max(ncv, k + 2)
    if ask.ncv + 1 > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": a basis of ncv = " + String(ask.ncv)
            + " vectors of " + String(n) + " elements passes 2^31 - 1 elements; pass a smaller ncv")
    ask.maxiter = q[unsafe_offset=_Q_MAXITER] if q[unsafe_offset=_Q_MAXITER] > 0 else 10 * n
    ask.v0 = _start_vector(who, a, q, n, 0, n)
    var laid = List[LaidOperator[DEVICE]]()
    if (held[0].is_operator() or held[1].is_operator() or held[2].is_operator() or held[3].is_operator()):
        if _operator_eigenvalues[DEVICE](who, a, n, symmetric, ask, laid, fields):
            _ = len(held)
            return
    var iterates = shift_iterates(n, ask)
    var there = False
    var home = List[HomeOperand]()
    comptime if DEVICE:
        there = operand_there(ask.address, ask.dtype)
        if iterates:
            # (the sparse factorization is ordered on the host: a download of each matrix that lies on the device, then the
            # factorization's own upload; every other route reads them where they lie)
            _brought_home(ask.address, ask.dtype, n, home)
            _brought_home(ask.m, ask.m_dtype, n, home)
            _brought_home(ask.minv, ask.minv_dtype, n, home)
            _brought_home(ask.opinv, ask.opinv_dtype, n, home)
    there = there and not ask.laid
    var matrix = SolveMatrix[DEVICE](ask.address, ask.dtype, n, n, who)
    if iterates:
        if symmetric:
            ask.which = _lanczos_which(ask.which)
        var kit = _kit(a)
        try:
            shift_solve[DEVICE](kit, n, matrix, ask, symmetric, there, fields)
        finally:
            kit.close()
    elif symmetric:
        ask.which = _lanczos_which(ask.which)
        var kit = _kit(a)
        try:
            if ask.m != 0 or ask.opinv != 0:
                _ = matrix.norm(who)  # A finite
                pencil_eigsh[DEVICE](kit, n, ask, there, fields)
            else:
                eigsh_run[DEVICE](kit, n, matrix, ask, fields)
        finally:
            kit.close()
    elif ask.shifted or ask.m != 0:  # (Minv comes with M, OPinv with sigma)
        var kit = _kit(a)
        try:
            _ = matrix.norm(who)  # A finite
            if ask.sigma_im != Float32(0.0):
                pencil_eigs[DEVICE](kit, n, ask, there, fields)
            else:
                pencil_eigs_real[DEVICE](kit, n, ask, there, fields)
        finally:
            kit.close()
    else:
        eigs_run[DEVICE](n, matrix, ask, fields)
    matrix.keep()  # read through its addresses above
    _ = len(home)
    _ = len(laid)
    _ = len(held)


def _singular[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """svds, in SciPy's order of checks (scipy/sparse/linalg/_eigen/_svds.py `_iv`)."""
    var who = _name(SL_OP_SVDS)
    var given = _system(a, q, who)
    var m = given.rows
    var n = given.cols
    var solver = q[unsafe_offset=_Q_SOLVER]
    if m == 0 or n == 0:
        raise Error("ValueError: `A` must not be empty.")
    var p = min(m, n)
    var ask = _eigen_ask(who, a, q, f)
    ask.address = given.address
    ask.dtype = given.dtype
    var k = ask.k
    if k <= 0 or k > (p if solver == SVDS_PROPACK else p - 1):
        raise Error("ValueError: `k` must be an integer satisfying `0 < k < min(A.shape)`.")
    # ncv is solver 'arpack''s alone: SciPy documents it as ignored by 'lobpcg' and 'propack', and does not check it there
    var ncv = q[unsafe_offset=_Q_NCV] if solver == SVDS_ARPACK else 0
    if ncv != 0 and (ncv <= k or ncv >= p):
        raise Error("ValueError: `ncv` must be an integer satisfying `k < ncv < min(A.shape)`.")
    ask.ncv = ncv if ncv != 0 else min(p, max(2 * k + 1, 20))
    if a[unsafe_offset=_A_X0] != 0:
        # SciPy's sides: 'arpack' and 'lobpcg' start on the shorter side, 'propack' on the left one
        var left = solver == SVDS_PROPACK or m < n
        var side = m if left else n
        if solver == SVDS_LOBPCG and k != 1:
            # SciPy: "If `k` is 1, the starting vector for iteration ... Ignored otherwise", its shape checked all the same
            if not _is_vector(_dims(q, _Q_X0_RANK), side):
                raise Error("ValueError: `v0` must have shape (" + String(side) + ",).")
        else:
            ask.v0 = _start_vector(who, a, q, side, 0 if left else m, m + n)
            if solver == SVDS_LOBPCG:
                # brought near 1 by a power of two: the block iteration squares its start before it normalizes it
                var top = Float32(0.0)
                for i in range(m + n):  # native input marshaling: the caller's start vector, once a call
                    top = max(top, abs(ask.v0[i]))
                var e = sparse_unit_exponent(top)
                for i in range(m + n):  # native input marshaling: the same words, scaled
                    ask.v0[i] = tf_ldexp(ask.v0[i], e)
    ask.maxiter = q[unsafe_offset=_Q_MAXITER]
    if ask.maxiter == 0:
        ask.maxiter = LOBPCG_MAX_ITERATIONS if solver == SVDS_LOBPCG else 10 * p
    if 2 * ask.ncv + 1 > _I32_MAX // (m + n):
        raise Error("ValueError: mojolearn.sparse.linalg.svds: the Lanczos basis passes 2^31 - 1 elements; pass a "
            + "smaller ncv or solver='lobpcg'")
    var matrix = SolveMatrix[DEVICE](ask.address, ask.dtype, m, n, who)
    var laid = List[LaidOperator[DEVICE]]()
    var iterates = False
    if given.is_operator():
        # (lane w1188) a problem that is solved whole, and the zero operator, take the operator's matrix; another its products
        operator_needs(matrix.view(), OW_ADJOINT, who, String("A"))
        iterates = not svds_whole(m, n, ask, solver, ask.which != 0) and matrix.norm(who) > Float32(0.0)
        if not iterates:
            ask.laid = True
            lay_out[DEVICE](ask.address, ask.dtype, who, laid)
            matrix = SolveMatrix[DEVICE](ask.address, ask.dtype, m, n, who)
    var turned = matrix.turned(who)
    var kit = _kit(a)
    try:
        var rows = 0
        if iterates and solver == SVDS_LOBPCG:
            rows = operator_block_rows[DEVICE](kit, matrix, ask, fields)
        elif iterates:
            rows = operator_top_rows[DEVICE](kit, matrix, ask, svds_basis(ask))
        svds_run[DEVICE](kit, m, n, matrix, turned, ask, solver, ask.which != 0, fields, rows)
    finally:
        kit.close()
    _ = len(laid)  # read through their addresses above
    _ = len(given.desc)


def _fields(operation: Int) -> FnResult:
    """The answer's fields by name, in SciPy's order."""
    var names = List[String]()
    var dtypes = List[Int]()
    if operation <= SL_OP_MINRES or operation > SL_OP_SVDS:
        names = [String("x"), String("info")]
        dtypes = [FN_F32, FN_I64]
    elif operation == SL_OP_LSQR:
        names = [String("x"), String("istop"), String("itn"), String("r1norm"), String("r2norm"), String("anorm"),
                 String("acond"), String("arnorm"), String("xnorm"), String("var")]
        dtypes = [FN_F32, FN_I64, FN_I64, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32]
    elif operation == SL_OP_LSMR:
        names = [String("x"), String("istop"), String("itn"), String("normr"), String("normar"), String("norma"),
                 String("conda"), String("normx")]
        dtypes = [FN_F32, FN_I64, FN_I64, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32]
    elif operation == SL_OP_SVDS:
        names = [String("u"), String("s"), String("vh")]
        dtypes = [FN_F32, FN_F32, FN_F32]
    else:
        var dtype = FN_C64 if operation == SL_OP_EIGS else FN_F32
        names = [String("w"), String("v")]
        dtypes = [dtype, dtype]
    return FnResult(names^, dtypes^)


def sparse_linalg_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.linalg.v1" on the column DEVICE names (module note)."""
    # an estimator's request (spectral/sparse_linalg_request.mojo) is this entry's
    comptime assert SPARSE_SOLVE_CG == SL_OP_CG and SPARSE_SOLVE_LSQR == SL_OP_LSQR, "sparse solve operations differ"
    comptime assert (SPARSE_SOLVE_ADDRESSES == SL_FN_ADDRESSES and SPARSE_SOLVE_INTS == SL_FN_INTS
                     and SPARSE_SOLVE_FLOATS == SL_FN_FLOATS and SPARSE_SOLVE_A == _A_A and SPARSE_SOLVE_B == _A_B
                     and SPARSE_SOLVE_ROWS == _Q_ROWS and SPARSE_SOLVE_COLS == _Q_COLS
                     and SPARSE_SOLVE_B_RANK == _Q_B_RANK and SPARSE_SOLVE_MAXITER == _Q_MAXITER
                     and SPARSE_SOLVE_RTOL == _F_RTOL and SPARSE_SOLVE_ATOL == _F_ATOL and SPARSE_SOLVE_BTOL == _F_BTOL
                     and SPARSE_SOLVE_CONLIM == _F_CONLIM and SPARSE_SOLVE_DAMP == _F_DAMP), "sparse solve words differ"
    comptime assert (SPARSE_SOLVE_BICGSTAB == SL_OP_BICGSTAB and SPARSE_SOLVE_GMRES == SL_OP_GMRES
                     and SPARSE_SOLVE_MINRES == SL_OP_MINRES and SPARSE_SOLVE_X0 == _A_X0 and SPARSE_SOLVE_M == _A_M
                     and SPARSE_SOLVE_DTYPE == _Q_DTYPE and SPARSE_SOLVE_X0_RANK == _Q_X0_RANK
                     and SPARSE_SOLVE_M_DTYPE == _Q_M_DTYPE and SPARSE_SOLVE_B_DTYPE == _Q_B_DTYPE
                     and SPARSE_SOLVE_X0_DTYPE == _Q_X0_DTYPE and SPARSE_SOLVE_A_RANK == _Q_A_RANK
                     and SPARSE_SOLVE_M_RANK == _Q_M_RANK), "preconditioned sparse solve words differ"
    try:
        if (na != SL_FN_ADDRESSES or np != SL_FN_INTS or nf != SL_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request layout differs")
        if operation < 0 or operation >= SL_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var fields = _fields(operation)
        if operation <= SL_OP_LSMR or operation > SL_OP_SVDS:
            _linear[DEVICE](operation, a, q, f, fields)
        elif operation == SL_OP_SVDS:
            _singular[DEVICE](a, q, f, fields)
        else:
            _eigenvalues[DEVICE](operation, a, q, f, fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
