# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR-MODEL FUNCTIONS' TYPED ENTRY (lane w550-a3, 2026-12-20; ~/mojolearn-evidence/briefs-20261220b/w523-result.md
task A3): scikit-learn 1.9.1's function forms, paths and helpers of sklearn.linear_model, sklearn.isotonic and sklearn.svm.
Table mojolearn.linear_model.functions.v1, routed by x_linear/function_rows_linear_model.mojo with ONE companion, the
x_linear operations entry of this library's column (address LMF_XL: the host entry on the CPU column, the device entry
on a GPU column), so every fit below runs on the column the function runs on.

ONE BODY EACH (AGENTS.md "One body per operation", "No duplicates": scikit-learn itself has the class and the function):

  op  public name                    the body it runs
  0   linear_model.ridge_regression  Ridge (core/schema/linear.json) made by name and fitted once (core/estimator_form.mojo):
                                     the solver named; coef_, n_iter_ (None: no iterations) and intercept_ read back
  1   linear_model.lars_path         the LARS path of Lars / LassoLars (x_linear/lars.mojo `lars_fit`, ALGO_LARS on the
                                     companion), uncentred (fit_intercept 0), every step recorded
  2   linear_model.lars_path_gram    the same path from the caller's Gram and X'y (LARS_GRAM: no moments formed)
  3   linear_model.lasso_path        the warm-started coordinate-descent path LassoCV runs on each fold
                                     (x_linear/cd.mojo `enetcv_fit`, ALGO_ENETCV with ECV_IP_PATH), on all rows, l1_ratio 1
  4   linear_model.enet_path         the same with the caller's l1_ratio (ElasticNetCV's path); of either, a y of several
                                     targets: MultiTaskElasticNet's path (x_linear/linext_run.mojo `mt_path_on`), the
                                     same coordinate-descent sweep over the targets' rows
  5   isotonic.isotonic_regression   IsotonicRegression's PAV body on y in its given order (ALGO_ISOTONIC with
                                     ISO_IP_ORDERED on the companion, x_linear/isotonic.mojo: no x, no sort)
  6   isotonic.check_increasing      the exact sign of Spearman's rho IsotonicRegression(increasing='auto') takes and
                                     the exact rank sums rho is formed from (XL_OP_SPEARMAN with its sums words on the
                                     companion, x_linear/spearman.mojo), scikit-learn's Fisher-z warning a notice
  7   svm.l1_min_c                   max |(Y'X)_cj| over scikit-learn's {-1, 1} class coding: Y'X by the coded X'y body
                                     (XL_OP_CODED_XTY on the companion, x_linear/path_sums.mojo), the intercept column's
                                     |sum Y_c| exactly from the class counts

THE REQUEST (LMF_ADDRESSES 8, LMF_INTS 40, LMF_FLOATS 8; every word borrowed until return):
  addresses 0 the first array (X float32 n x d; lars_path_gram's Xy, d; isotonic_regression's y, n; check_increasing's
            x, n), 1 the second (y float32 n, or n x t for ridge_regression; lars_path_gram's Gram, d x d; l1_min_c's
            labels, float64 n), 2 sample_weight (float32 n; 0 none), 3 the alphas array (lent float64 elements, their
            count in ints 2), 4 coef_init (float32 d, or t x d; 0 none), 5 the x_linear operations entry (the companion), 6 the
            paths' Xy (float32 d, or d x t; 0 none), 7 the paths' given Gram matrix (LMF_GRAM)
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")
  ints      0 n, 1 d, 2 the alphas array's element count, 3 y's second extent (ridge_regression, the paths), 4 y's rank, 5 X's
            dtype word (the array at address 0 of every operation: sparse, or lent on the device), 6 address 1's
            (lars_path, lars_path_gram, the paths, check_increasing, l1_min_c), 7 reserved, 8 .. the operation's parameters (each `_op_*` names
            its words), every enum the code of the function row's spellings, every int-or-None with its given flag
  floats    0 .. the operation's float parameters

AN ARRAY LENT ON THE DEVICE (lanes w923, w925, w928; the schema's "device_read") is a slot of the resident store over the
lent words (core/device_lent.mojo `LentSlots.word`), which the companion's own upload copies device to device
(core/fold_x_device.mojo `fold_x_fill`), or the record Ridge's fit reads (core/estimator_form.mojo `FormX`). The family's context is the
session's (x_linear/device.mojo `linear_ctx`), so nothing waits before the fit and Metal reads it there too. Read this way:
X, the y of the paths and of check_increasing, lars_path_gram's two arrays, the isotonic functions' y and weights (ints 16 the
weights' dtype word, as ridge_regression's); l1_min_c's labels are coded there (x_prep/lent_labels.mojo). lasso_path's and
enet_path's answers for one target and the isotonic functions' then stay there too (x_linear/path_lent.mojo). Every other answer is a host field: LARS' steps, a model's coefficients or one number, which the fits hand
home as model structure. The other arrays (a starting vector, a given Gram matrix and X'y)
are host words: they are joined into one request there.

CARE: once per public call: one construction or one fit request per fit (the class's own program, or the x_linear
entry's, parallel inside), the result's words copied once into the RESULT. Host loops here run over model structure (a
path's steps, its alphas, the classes) or are the admission's one pass over the labels (l1_min_c's class coding, as
every classifier's admission codes its labels, the rows split across the cores).
State: none kept between calls.
"""
from std.memory import unsafe_memcpy
from std.builtin.sort import sort
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.abi.abi_core import MEMBER_OP_FIT, MemberMatrix
from core.lent_sparse import HomeSparse, sparse_values_lent
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.sparse_admit import SPARSE_LAYOUT_BIT, sparse_densify, sparse_desc_read
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE
from core.fn_words import fn_given, fn_word_int
from max.gpu.host import DeviceContext
from core.device_lent import (
    LENT_NEGATIVE, LENT_ZERO, LentAnswers, LentSlots, device_answer_end, device_view, device_words_copy, lent_home, lent_marks, words_home,
)
from x_linear.path_lent import path_answers_there, pools_there
from core.device_write import on_device
from core.member_labels import MEMBER_LABELS_ANY_NUMBER
from x_prep.lent_labels import lent_code_counts, lent_label_codes
from core.estimator_form import EstimatorForm, FormX
from core.estimator_form import FORM_READS_WEIGHTS, FORM_READS_Y, FormBeside  # lane w1143: `_op_ridge`
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.result_store import ResultArray, result_mint
from core.result_array import result_notices_append
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from glm.linear_refusals import linear_index_bounds
from x_linear.isotonic import ISO_ORDERED_POOLS  # lane w830: SciPy's pools
from x_linear.door_run import XlFitRequest, xl_fit_run
from x_linear.door_run import xl_coded_xty_run  # lane w550-a3a: l1_min_c's Y'X (XL_OP_CODED_XTY)
from x_linear.spearman_rule import spearman_direction  # check_increasing's direction and warning
from x_linear.dispatch import ALGO_LARS, ALGO_ENETCV, ALGO_ISOTONIC
from x_linear.linear_entry_table_ext import XL_OP_SPEARMAN
from x_linear.linear_entry_table_ext import XL_SPEARMAN_ADDRESSES, XL_SPEARMAN_INTS  # lane w611a
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from x_linear.lars import LARS_GRAM, lars_ask_floor, lars_path_words
# the path request's words: ip[8] ECV_IP_PATH = 1 and ip[9] ECV_IP_COEF_INIT, written in place in `_op_cd_path`'s list
from x_linear.cd import ecv_path_base, ecv_path_words, ECV_IP_XY
# lane w850: a given Gram matrix and lars_path's Xy
from x_linear.cd import ECV_IP_GRAM
from x_linear.lars import lars_given_targets
from solver.impl.cd_gram_rule import cd_gram_element_col, cd_gram_element_refusal, cd_gram_element_row
from core.admitted_cast_elements import admitted_cast_elements
from core.hotpath_impl import HP_F32, HP_F64
from core.host_finite_scan import host_all_finite_list
from solver.impl.cd_selection import cd_seed_word  # lane w689: random_state's low 32 bits as a signed request word
# lane w1107: the paths of several targets, the multi-task driver on this library's column
from x_linear.linext_host import LxHost
from x_linear.linext_device import LxDevice
from x_linear.linext_mt import mt_record_words
from x_linear.linext_run import LxFitted, mt_path_on

comptime LMF_ABI = "mojolearn.linear_model.functions.v1"
comptime LMF_RIDGE_REGRESSION = 0
comptime LMF_LARS_PATH = 1
comptime LMF_LARS_PATH_GRAM = 2
comptime LMF_LASSO_PATH = 3
comptime LMF_ENET_PATH = 4
comptime LMF_ISOTONIC_REGRESSION = 5
comptime LMF_CHECK_INCREASING = 6
comptime LMF_L1_MIN_C = 7
#: lane w641 (T1, capability task 20): SciPy's optimize.isotonic_regression on the isotonic body
comptime LMF_SCIPY_ISOTONIC = 8
comptime LMF_OPERATION_COUNT = 9
comptime LMF_ADDRESSES = 8
comptime LMF_INTS = 40
comptime LMF_FLOATS = 8
#: the companion's address slot: the x_linear operations entry of this column (the route row's companion)
comptime LMF_XL = 5
#: the address slot of lasso_path's and enet_path's Xy (lane w849)
comptime LMF_XY = 6
#: the address slot of a given Gram matrix (lane w850: lars_path's Gram, lasso_path's and enet_path's precompute): lent
#: float64 elements, their count in ints 18 and their columns in ints 19; ints 17 is 3 where one is given
comptime LMF_GRAM = 7
comptime LMF_GRAM_GIVEN = 3
#: The operation list a later tool reads (code, public name, the body it runs).
comptime LMF_OPERATIONS = "0 ridge_regression Ridge;1 lars_path lars_fit;2 lars_path_gram lars_fit;3 lasso_path enetcv_fit;4 enet_path enetcv_fit;5 isotonic_regression IsotonicRegression;6 check_increasing spearman;7 l1_min_c coded_xty;8 optimize.isotonic_regression IsotonicRegression"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[NativeDescriptorCall, MutUntrackedOrigin]

# the shape words (ints 0 .. 4) and the first parameter word
comptime _N = 0
comptime _D = 1
comptime _ALPHAS = 2
comptime _T = 3
comptime _RANK = 4
comptime _X_DTYPE = 5
comptime _Y_DTYPE = 6
comptime _RIDGE_W_DTYPE = 16  # ridge_regression's sample_weight dtype word (its device bit: lane w1143)
comptime _I = 8
#: lane w1107: the ranks of the paths' coef_init (its eight extents after it) and Xy
comptime _INIT_RANK = 21
comptime _XY_RANK = 30
#: the RESULT notice category of a FutureWarning's text (core/member_notice_text.mojo: UserWarning 1 is the nearest the
#: notice table has; the text names the deprecation)
comptime _NOTICE_USER = 1


# ---------------------------------------------------------------- the RESULT's fields


def _f32_field(var name: String, src: _F32P, rank: Int, rows: Int, cols: Int) -> ResultArray:
    """`rows` x max(cols, 1) float32 words from `src` as a field (rank 1: a vector, cols 0; rank 2: a matrix). One copy."""
    var count = rows * max(cols, 1)
    var bytes = List[UInt8](length=max(count * 4, 4), fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(bytes.unsafe_ptr())), src=src, count=count)
    return ResultArray(name^, MEMBER_F32, rank, rows, cols, bytes^)


def _f64_scalar(var name: String, value: Float64) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    _F64P(unsafe_from_address=Int(bytes.unsafe_ptr()))[] = value
    return ResultArray(name^, MEMBER_F64, 0, 1, 0, bytes^)


def _i64_scalar(var name: String, value: Int) -> ResultArray:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, bytes^)


def _i64_vector(var name: String, values: List[Int]) -> ResultArray:
    var count = len(values)
    var bytes = List[UInt8](length=max(count * 8, 8), fill=UInt8(0))
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for k in range(count):  # small-loop(a path's active features or iteration counts: model structure)
        dst[unsafe_offset=k] = Int64(values[k])
    return ResultArray(name^, MEMBER_I64, 1, count, 0, bytes^)


def _bool_scalar(var name: String, value: Bool) -> ResultArray:
    """A Python bool: one U8 byte 0 / 1 of rank 0, the output's "text": "bool" decoding it (the form the functions that
    answer True / False use, e.g. nn_training's `aligned`; lane w550-a3a: was a BOOL dtype no function output has)."""
    var bytes = List[UInt8](length=1, fill=UInt8(1) if value else UInt8(0))
    return ResultArray(name^, MEMBER_U8, 0, 1, 0, bytes^)


# ---------------------------------------------------------------- the values a class's constructor reads


struct _Settings(Movable):
    """The keys and values one class is made with (core/estimator_form.mojo `EstimatorForm`)."""
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()

    def put_int(mut self, var key: String, value: Int):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), String("")))

    def put_float(mut self, var key: String, value: Float64):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, value, String("")))

    def put_flag(mut self, var key: String, word: Int):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if word != 0 else 0.0, String("")))

    def put_text(mut self, var key: String, var value: String):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value^))

    def put_none(mut self, var key: String):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))


def _companion(a: _IntP) raises -> NativeDescriptorCall:
    """The x_linear operations entry the route row lent (address LMF_XL)."""
    if a[unsafe_offset=LMF_XL] == 0:
        raise Error("RuntimeError: linear-model function entry: the request names no x_linear entry")
    return _CallPtr(unsafe_from_address=a[unsafe_offset=LMF_XL])[unsafe_offset=0]


def _x_words(a: _IntP, q: _IntP, name: String, mut held: List[Float32], mut lent: LentSlots) raises -> Int:
    """The address of X's n x d float32 words: the caller's own (a slot's address word where they lie on the device), or
    a sparse X (its dtype word carries the sparse layout bit, address 0 its descriptor) made dense once in `held` by the
    core's one densify, as the linear models' X is (core/sparse_admit.mojo), from host words: lent values come home
    first. The caller keeps `held` and `lent` until its fit has returned. Two bit tests for a dense host X."""
    if (q[unsafe_offset=_X_DTYPE] & SPARSE_LAYOUT_BIT) == 0:
        return lent.word(a[unsafe_offset=0], q[unsafe_offset=_N] * q[unsafe_offset=_D], on_device(q[unsafe_offset=_X_DTYPE]))
    var home = HomeSparse()
    var made = sparse_densify(sparse_desc_read(home.address_of(a[unsafe_offset=0]), q[unsafe_offset=_N], q[unsafe_offset=_D], name), name, held).data
    _ = home^  # (a lent matrix's parts, read above)
    return made


def _say_dense(a: _IntP, q: _IntP, name: String, mut texts: List[String], mut categories: List[Int]):
    """The notice of a lent sparse X laid out dense on the host. Nothing for any other X, or in a CPU library."""
    comptime if HOST_RAN_REPORTS:
        if (q[unsafe_offset=_X_DTYPE] & SPARSE_LAYOUT_BIT) != 0 and sparse_values_lent(a[unsafe_offset=0]):
            texts.append(host_ran_text(name, "the dense layout of a sparse X",
                                       "its fit reads dense rows; give a dense X"))
            categories.append(_NOTICE_USER)


# ---------------------------------------------------------------- 0 ridge_regression


def _ridge_solver(code: Int) raises -> String:
    var names: List[String] = [String("auto"), String("svd"), String("cholesky"), String("lsqr"), String("sparse_cg"),
                               String("sag"), String("saga"), String("lbfgs")]
    if code < 0 or code >= len(names):
        raise Error("RuntimeError: mojolearn ridge_regression: solver code " + String(code) + " is not one of 8")
    return names[code].copy()


def _op_ridge_regression(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """ridge_regression(X, y, alpha, *, sample_weight, solver, max_iter, tol, verbose, positive, random_state,
    return_n_iter, return_intercept, check_input). ints 8 solver (auto 0, svd 1, cholesky 2, lsqr 3, sparse_cg 4, sag 5,
    saga 6, lbfgs 7), 9 positive, 10 return_n_iter, 11 return_intercept, 12 max_iter, 13 its given flag, 14 random_state,
    15 its given flag; floats 0 alpha, 1 tol. The solver is Ridge's of the same name (lane w768a). scikit-learn fits no
    intercept unless return_intercept, which its solvers allow
    with 'sag' only (its 'auto' then); 'auto' here is Ridge's closed-form solve with fit_intercept, the solution 'sag'
    converges to, and another named solver is refused as scikit-learn refuses it. positive=True (lane w708a) is Ridge's
    non-negative fit, with its warning when max_iter cuts it; scikit-learn refuses it with a named solver other than
    'lbfgs' and with return_intercept (its 'auto' is then 'lbfgs')."""
    var solver = _ridge_solver(fn_word_int(q, _I))
    var with_intercept = q[unsafe_offset=_I + 3] != 0
    var positive = q[unsafe_offset=_I + 1] != 0
    if positive and solver != "auto" and solver != "lbfgs":
        raise Error("ValueError: When positive=True, only 'lbfgs' solver can be used. Please change solver " + solver
                    + " to 'lbfgs' or set positive=False.")
    if with_intercept and (positive or (solver != "auto" and solver != "sag")):
        raise Error("ValueError: In Ridge, only 'sag' solver can directly fit the intercept. Please change solver to "
                    + "'sag' or set return_intercept=False.")
    var stepping = solver == "sag" or solver == "saga"
    var iterative = positive or stepping or solver == "lsqr" or solver == "sparse_cg"
    var s = _Settings()
    s.put_float(String("alpha"), f[unsafe_offset=0])
    s.put_flag(String("fit_intercept"), 1 if with_intercept else 0)
    s.put_text(String("solver"), solver^)
    s.put_float(String("tol"), f[unsafe_offset=1])
    # (max_iter is read by the iterative solvers only; ridge_regression's 0, which Ridge refuses, stays accepted without
    # one)
    if iterative and fn_given(q, _I + 5):
        s.put_int(String("max_iter"), fn_word_int(q, _I + 4))
    else:
        s.put_none(String("max_iter"))
    s.put_flag(String("positive"), 1 if positive else 0)
    if fn_given(q, _I + 7):
        s.put_int(String("random_state"), fn_word_int(q, _I + 6))
    else:
        s.put_none(String("random_state"))
    var form = EstimatorForm(String("Ridge"), String("ridge_regression"), s.keys, s.values)
    var n = q[unsafe_offset=_N]
    var t = max(q[unsafe_offset=_T], 1) if q[unsafe_offset=_RANK] == 2 else 1
    var dense = List[Float32]()
    var x_at = a[unsafe_offset=0]
    var x_dtype = q[unsafe_offset=_X_DTYPE]
    if (x_dtype & SPARSE_LAYOUT_BIT) != 0:
        var lent = LentSlots()  # (a sparse X is made dense on the host: no slot is made)
        x_at = _x_words(a, q, String("ridge_regression"), dense, lent)
        x_dtype = MEMBER_F32
    # rows lent on the device (lane w925): Ridge reads its hand-off X (glm/linear_member.mojo `_handoff_op`) under the
    # class's own admission and refusals, on every GPU (lane w999: on Metal they came home). The rows are a slot of the
    # resident store there; Ridge's kernels run on a context of their own, whose one upload copies that slot into a buffer
    # of its own, as it copies a Pipeline's (core/device_store.mojo `store_from`: Metal copies into the enqueuing context's
    # buffer from any of the device's; a kernel alone needs the buffer to be its own context's)
    var x = FormX(form, x_at, n, q[unsafe_offset=_D], x_dtype, MEMBER_OP_FIT, True)
    # (lane w1143: the targets and the weights beside them, read there by the same fit)
    var y = FormBeside(form, x, a[unsafe_offset=1], n, t, q[unsafe_offset=_Y_DTYPE], FORM_READS_Y)
    var weights = FormBeside(form, x, a[unsafe_offset=2], n, 1, q[unsafe_offset=_RIDGE_W_DTYPE], FORM_READS_WEIGHTS)
    form.fit(x.view, y.view, weights.view, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    y.keep()
    weights.keep()
    _ = len(dense)  # read by the fit through X's address
    form.attribute(String("coef_"), String("coef"), fields)
    if q[unsafe_offset=_I + 2] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)
    if with_intercept:
        form.attribute(String("intercept_"), String("intercept"), fields)
    var texts = List[String]()
    var categories = List[Int]()
    if positive:
        form.notices(texts, categories)
    _say_dense(a, q, String("ridge_regression"), texts, categories)
    result_notices_append(fields, texts, categories)  # (nothing without a notice)


def _given_gram(a: _IntP, q: _IntP, d: Int, name: String) raises -> List[Float32]:
    """The caller's d x d Gram matrix (`LMF_GRAM`) in float32, refused in words where it is not one or holds a value
    that is not finite; empty when none is given. One conversion and one scan on the host's cores, once per call."""
    var gram = List[Float32]()
    if fn_word_int(q, _I + 9) != LMF_GRAM_GIVEN:
        return gram^
    var count = fn_word_int(q, _I + 10)
    var cols = fn_word_int(q, _I + 11)
    if cols != d or count != d * d:
        raise Error("ValueError: " + name + " must be of shape (n_features, n_features) = (" + String(d) + ", "
                    + String(d) + "), got " + ("(" + String(count) + ",)" if cols == 0 else "("
                    + String(count // cols) + ", " + String(cols) + ")"))
    gram = List[Float32](length=max(count, 1), fill=Float32(0))
    _ = admitted_cast_elements(a[unsafe_offset=LMF_GRAM], HP_F64, Int(gram.unsafe_ptr()), HP_F32, count)
    if not host_all_finite_list(gram):
        raise Error("ValueError: " + name + " contains NaN or infinity.")
    return gram^


# ---------------------------------------------------------------- 1, 2 lars_path, lars_path_gram


def _op_lars(gram: Bool, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """lars_path(X, y, Xy, *, Gram, max_iter, alpha_min, method, copy_X, eps, copy_Gram, verbose, return_path,
    return_n_iter, positive) and lars_path_gram(Xy, Gram, *, n_samples, ...): ONE fit request of the LARS body
    (ALGO_LARS: ip [max_iter, fit_intercept 0, lasso, positive, the path's capacity, flags, n_samples]), uncentred as
    scikit-learn's lars_path is. ints 8 max_iter, 9 method (lar 0, lasso 1), 10 return_path, 11 return_n_iter, 12
    positive, 13 lars_path_gram's n_samples; floats 0 alpha_min, 1 eps. lars_path: X at address 0 (n x d), y at 1 (n);
    lars_path_gram: Xy at 0 (d), the Gram at 1 (d x d). Returns alphas (steps), active (the active features in the
    order the path took them), coefs (d x steps), or with return_path=False the last alpha, active and the last
    coefficients, then n_iter with return_n_iter (scikit-learn's order)."""
    var max_iter = fn_word_int(q, _I)
    var lasso = fn_word_int(q, _I + 1) == 1
    var return_path = q[unsafe_offset=_I + 2] != 0
    var positive = q[unsafe_offset=_I + 4] != 0
    var d = q[unsafe_offset=_D]
    var n = fn_word_int(q, _I + 5) if gram else q[unsafe_offset=_N]
    if max_iter < 0:
        raise Error("ValueError: The 'max_iter' parameter of lars_path must be an int in the range [0, inf). Got "
                    + String(max_iter) + " instead.")
    if gram and n < 0:
        raise Error("ValueError: The 'n_samples' parameter of lars_path_gram must be an int in the range [0, inf). Got "
                    + String(n) + " instead.")
    # the path's capacity: one step per iteration plus the start; LAR adds a feature each step (at most d)
    var cap = (max_iter if lasso else min(max_iter, d)) + 1
    # the alpha scale: lars_path's rows; lars_path_gram's n_samples (0 read as 1: the host and the device divide alike)
    var n_scale = max(n, 1) if gram else n
    var ip: List[Int] = [max_iter, 0, 1 if lasso else 0, 1 if positive else 0, cap, LARS_GRAM if gram else 0,
                         n_scale if gram else 0]
    var fp: List[Float64] = [f[unsafe_offset=0]]
    lars_ask_floor(ip, fp, f[unsafe_offset=1])
    var n_out = lars_path_words(d, cap, False)
    var res = List[Float32](length=n_out, fill=Float32(0))
    var x_words = d * d if gram else n * d
    var y_words = d if gram else n
    # lars_path_gram: X is the Gram (address 1), y is X'y (address 0)
    var x_which = 1 if gram else 0
    var y_which = 1 - x_which
    var lent = LentSlots()  # (lanes w923, w925) the two arrays where they lie on the device
    var x_at = lent.word(a[unsafe_offset=x_which], x_words, on_device(q[unsafe_offset=_X_DTYPE + x_which]))
    # lane w850: lars_path's own Gram and Xy, after the targets (x_linear/lars.mojo `lars_given_targets`)
    var given = List[Float32]() if gram else _given_gram(a, q, d, String("Gram"))
    var targets = List[Float32]()
    var y_there = on_device(q[unsafe_offset=_X_DTYPE + y_which])
    var y_at = a[unsafe_offset=y_which]
    if len(given) > 0 or (not gram and a[unsafe_offset=LMF_XY] != 0):
        var y_home = List[Float32]()  # (a y lent on the device is joined to host words: it comes home once)
        var y_from = y_at  # (a name of its own: `y_at` is the targets' address after the join)
        if y_there and y_words > 0:
            y_home = lent_home(y_at, y_words)
            y_from = Int(y_home.unsafe_ptr())
        targets = lars_given_targets(ip, y_from, n, d, Int(given.unsafe_ptr()) if len(given) > 0 else 0, a[unsafe_offset=LMF_XY])
        _ = len(given)  # read through their addresses by the call above
        _ = len(y_home)
        y_at = Int(targets.unsafe_ptr())
        y_words = len(targets)
    else:
        y_at = lent.word(y_at, y_words, y_there)
    var request = XlFitRequest(_companion(a), ALGO_LARS, x_at, x_words, n_scale, d, y_at, y_words,
                               ip^, fp^, n_out, 2 * d * d + 8 * d, 2 * d, Int(res.unsafe_ptr()))
    xl_fit_run(request)
    lent.keep()
    _ = len(targets)
    var k = max(Int(res[d + 3]), 0)
    var active = List[Int](capacity=k)
    for i in range(k):  # driver-loop: over the active features (model structure)
        active.append(Int(res[d + 4 + i]))
    var base = 2 * d + 4
    var steps = min(max(Int(res[base]), 0), cap)
    if return_path:
        fields.append(_f32_field(String("alphas"), _F32P(unsafe_from_address=Int(res.unsafe_ptr()) + 4 * (base + 1)), 1,
                                 steps, 0))
        fields.append(_i64_vector(String("active"), active))
        # coefs (d x steps, scikit-learn's orientation) from the step-major record
        var coefs = List[Float32](length=max(d * steps, 1), fill=Float32(0))
        for s in range(steps):  # driver-loop: over the path's steps (model structure)
            for j in range(d):  # small-loop(one step's features, transposed)
                coefs[j * steps + s] = res[base + 1 + cap + s * d + j]
        fields.append(_f32_field(String("coefs"), _F32P(unsafe_from_address=Int(coefs.unsafe_ptr())), 2, d, steps))
        _ = len(coefs)
    else:
        # scikit-learn returns the last alpha as a one-element array (its `alpha = np.array([0.0])`)
        fields.append(_f32_field(String("alphas"), _F32P(unsafe_from_address=Int(res.unsafe_ptr()) + 4 * (d + 2)), 1, 1,
                                 0))
        fields.append(_i64_vector(String("active"), active))
        fields.append(_f32_field(String("coefs"), _F32P(unsafe_from_address=Int(res.unsafe_ptr())), 1, d, 0))
    if q[unsafe_offset=_I + 3] != 0:
        fields.append(_i64_scalar(String("n_iter"), Int(res[d + 1])))
    _ = len(res)


# ---------------------------------------------------------------- 3, 4 lasso_path, enet_path


def _shape_said(q: _IntP, rank_at: Int) raises -> String:
    """An array's shape as Python prints it, from its rank word and the extents after it."""
    var rank = fn_word_int(q, rank_at)
    var said = String("(")
    for k in range(rank):  # small-loop(an array's few extents, refusal path only)
        if k > 0:
            said += ", "
        said += String(fn_word_int(q, rank_at + 1 + k))
    if rank == 1:
        said += ","
    return said + ")"


def _path_shapes(lasso: Bool, several: Bool, a: _IntP, q: _IntP) raises:
    """The shapes of a path's coef_init (ints 21 its rank, 22 .. its extents) and Xy (ints 30 its rank): (n_features,)
    beside a vector y; beside a y of several targets (n_targets, n_features) and (n_features, n_targets), the second
    extent of Xy matched with y's by the core. A few compares, once per call that gives one."""
    var name = String("lasso_path") if lasso else String("enet_path")
    var d = q[unsafe_offset=_D]
    if a[unsafe_offset=4] != 0:
        var rank = fn_word_int(q, _INIT_RANK)
        if several:
            if rank != 2 or fn_word_int(q, _INIT_RANK + 1) != q[unsafe_offset=_T] or fn_word_int(q, _INIT_RANK + 2) != d:
                raise Error("ValueError: mojolearn " + name + ": coef_init must be (n_targets, n_features) = ("
                            + String(q[unsafe_offset=_T]) + ", " + String(d) + "), got shape " + _shape_said(q, _INIT_RANK))
        elif rank != 1:
            raise Error("ValueError: mojolearn " + name + ": coef_init must be (n_features,), got shape "
                        + _shape_said(q, _INIT_RANK))
        elif fn_word_int(q, _INIT_RANK + 1) != d:
            raise Error("ValueError: mojolearn " + name + ": coef_init has " + String(fn_word_int(q, _INIT_RANK + 1))
                        + " values for " + String(d) + " features")
    if a[unsafe_offset=LMF_XY] != 0 and (fn_word_int(q, _XY_RANK) == 2) != several:
        raise Error("ValueError: mojolearn " + name + ": Xy must be "
                    + (String("(n_features, n_targets) beside a y of several targets") if several else String("(n_features,)"))
                    + ", got " + String(fn_word_int(q, _XY_RANK)) + "-D")


def _cd_path_several(lasso: Bool, a: _IntP, q: _IntP, f: _F64P, l1_ratio: Float64, count: Int, explicit: List[Float64],
                     mut notices: List[String], mut categories: List[Int], mut fields: List[ResultArray]) raises:
    """enet_path / lasso_path with y of shape (n_samples, n_targets) (lane w1107; the words are `_op_cd_path`'s):
    MultiTaskElasticNet's path, its coefficients (n_targets, n_features, n_alphas). THE SAME SWEEP as one target's
    (solver/impl/cd_gram_rows.mojo `gram_cd_team`, there with one target fixed at compile time), run by the driver
    x_linear/linext_run.mojo `mt_path_on` on this library's column. As in scikit-learn, positive=True is refused, a given
    Gram matrix is compared with X's own and not descended on, and Xy is read for the grid alone, where a Gram matrix is
    in play."""
    if fn_word_int(q, _I + 5) != 0:
        raise Error("ValueError: positive=True is not allowed for multi-output (y.ndim != 1)")
    var name = String("lasso_path") if lasso else String("enet_path")
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var tn = q[unsafe_offset=_T]
    var start = List[Float32]()
    if a[unsafe_offset=4] != 0:
        start = List[Float32](length=max(tn * d, 1), fill=Float32(0))
        unsafe_memcpy(dest=start.unsafe_ptr(), src=_F32P(unsafe_from_address=a[unsafe_offset=4]), count=tn * d)
    var precompute = fn_word_int(q, _I + 9)
    var xy = List[Float32]()
    if a[unsafe_offset=LMF_XY] != 0 and (precompute == 1 or precompute == LMF_GRAM_GIVEN or (precompute == 2 and n > d)):
        xy = List[Float32](length=max(d * tn, 1), fill=Float32(0))
        unsafe_memcpy(dest=xy.unsafe_ptr(), src=_F32P(unsafe_from_address=a[unsafe_offset=LMF_XY]), count=d * tn)
    var gram = _given_gram(a, q, d, String("precompute"))
    var element = cd_gram_element_row(d) * d + cd_gram_element_col(d)
    var checks = len(gram) > 0 and (lasso or q[unsafe_offset=_I + 12] != 0)  # ints 20: enet_path's check_input
    var lent = LentSlots()
    var dense = List[Float32]()
    var x_at = _x_words(a, q, name, dense, lent)
    _say_dense(a, q, name, notices, categories)
    var random = fn_word_int(q, _I + 7) != 0
    var fit: LxFitted
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var col = LxHost(x_at, a[unsafe_offset=1], 0, n, tn)
        fit = mt_path_on(col, n, d, tn, l1_ratio, explicit, count, f[unsafe_offset=1], fn_word_int(q, _I + 6),
                         f[unsafe_offset=2], start, xy, random, fn_word_int(q, _I + 8), element if checks else -1)
    else:
        var col = LxDevice(x_at, lent.word(a[unsafe_offset=1], n * tn, on_device(q[unsafe_offset=_Y_DTYPE])), 0, n, d, tn)
        fit = mt_path_on(col, n, d, tn, l1_ratio, explicit, count, f[unsafe_offset=1], fn_word_int(q, _I + 6),
                         f[unsafe_offset=2], start, xy, random, fn_word_int(q, _I + 8), element if checks else -1)
    lent.keep()
    _ = len(dense)  # read by the fit through x_at
    if checks:
        var refusal = cd_gram_element_refusal(d, Float32(fit.scalars[0]), gram[element])
        if refusal.byte_length() > 0:
            raise Error(refusal)
    fields.append(_f32_field(String("alphas"), _F32P(unsafe_from_address=Int(fit.first.unsafe_ptr())), 1, count, 0))
    _ = len(fit.first)  # copied through its address above
    var per = mt_record_words(d, tn)
    var coefs = List[Float32](length=max(tn * d * count, 1), fill=Float32(0))
    var gaps = List[UInt8](length=max(count * 8, 8), fill=UInt8(0))
    var gp = _F64P(unsafe_from_address=Int(gaps.unsafe_ptr()))
    var iters = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over the path's alphas (model structure)
        var rec = k * per
        for j in range(d):  # small-loop(one point's coefficients, feature by target, laid out target by feature)
            for t in range(tn):
                coefs[(t * d + j) * count + k] = fit.coef[rec + j * tn + t]
        gp[unsafe_offset=k] = Float64(fit.coef[rec + d * tn]) / Float64(max(n, 1))
        iters.append(Int(fit.coef[rec + d * tn + 1]))
    var field = _f32_field(String("coefs"), _F32P(unsafe_from_address=Int(coefs.unsafe_ptr())), 3, tn, d * count)
    field.shape = [tn, d, count]
    _ = len(coefs)
    fields.append(field^)
    fields.append(ResultArray(String("dual_gaps"), MEMBER_F64, 1, count, 0, gaps^))
    if q[unsafe_offset=_I + 4] != 0:
        fields.append(_i64_vector(String("n_iters"), iters))


def _path_targets_there(mut rooms: LentAnswers, y: Int, n: Int, gram: List[Float32]) raises -> Int:
    """`_op_cd_path`'s targets of a y lent at device `y`: y, the n zero fold ids and the given Gram matrix (host words, or none)
    laid end to end there, on the session's queue, which the fit follows; their address, which `rooms` owns."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var there = rooms.room(2 * n + len(gram), True)
        var ctx = sequence_ctx()
        var whole = device_view[DType.float32](ctx, there, 2 * n + len(gram))
        var head = whole.create_sub_buffer[DType.float32](0, n)
        var given = device_view[DType.float32](ctx, y, n)
        ctx.enqueue_copy(dst_buf=head, src_buf=given)
        if len(gram) > 0:
            var tail = whole.create_sub_buffer[DType.float32](2 * n, len(gram))
            ctx.enqueue_copy(dst_buf=tail, src_ptr=gram.unsafe_ptr())
            ctx.synchronize()  # the host words are the caller's
            _ = tail^
        _ = head^  # views of the room, and of the caller's words
        _ = given^
        _ = whole^
        return there


def _op_cd_path(lasso: Bool, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """enet_path(X, y, *, l1_ratio, eps, n_alphas, alphas, precompute, Xy, copy_X, coef_init, verbose, return_n_iter,
    positive, check_input, **params) and lasso_path (l1_ratio 1, scikit-learn's own call): ONE path request of the
    coordinate-descent body LassoCV / ElasticNetCV run (ALGO_ENETCV with ECV_IP_PATH, no folds), uncentred. ints 8
    alphas' form (0 'warn', the default 100-point grid; 1 a count, at 9; 2 the array at address 3, its count in ints 2;
    3 None, deprecated: the 100-point grid with scikit-learn's FutureWarning), 9 the count, 10 n_alphas given (its
    value at 11; deprecated), 11 n_alphas, 12 return_n_iter, 13 positive, 14 max_iter, 15 selection (lane w689: 0
    'cyclic', 1 'random'), 16 random_state (the draws' seed), 17 precompute (0 False, 1 True, 2 'auto', 3 the
    matrix at address 7: what the descent reads and whether Xy is read), 20 check_input (enet_path); floats 0 l1_ratio
    (enet_path), 1 eps, 2 tol. coef_init at address 4 (ints 21 its rank, 22 .. 29 its extents), Xy at address 6 (ints 30
    its rank). A y of rank 2 (ints 4; its columns ints 3) is `_cd_path_several`'s. Returns alphas (descending), coefs (d x alphas), dual_gaps (each the gap / n_samples, scikit-learn's scale) and n_iters with return_n_iter.
    The FutureWarnings scikit-learn raises for n_alphas and alphas=None are the RESULT's notices."""
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]

    def descending(x: Float64, y: Float64) {imm d} -> Bool:
        _ = d
        return x > y

    var notices = List[String]()
    var categories = List[Int]()
    var count = 100
    var explicit = List[Float64]()
    var form = fn_word_int(q, _I)
    if q[unsafe_offset=_I + 2] != 0:
        notices.append(String("'n_alphas' was deprecated in 1.9 and will be removed in 1.11. 'alphas' now accepts an "
                              + "integer value which removes the need to pass 'n_alphas'. The default value of 'alphas' "
                              + "will change from None to 100 in 1.11. Pass an explicit value to 'alphas' and leave "
                              + "'n_alphas' to its default value to silence this warning."))
        categories.append(_NOTICE_USER)
        count = fn_word_int(q, _I + 3)
    if form == 1:
        count = fn_word_int(q, _I + 1)
    elif form == 2:
        var given = q[unsafe_offset=_ALPHAS]
        var src = _F64P(unsafe_from_address=a[unsafe_offset=3])
        for k in range(given):  # small-loop(the caller's alphas: model structure)
            explicit.append(src[unsafe_offset=k])
        var m = len(explicit)
        if m > 1:
            # scikit-learn: np.sort(alphas)[::-1] (a list of one is kept as given)
            sort(Span(unsafe_ptr=explicit.unsafe_ptr(), length=m), descending)
        count = len(explicit)
    elif form == 3:
        # alphas=None (deprecated): the 100-point grid, with scikit-learn's FutureWarning
        notices.append(String("'alphas=None' is deprecated and will be removed in 1.11, at which point the default "
                              + "value will be set to 100. Set 'alphas=100' to silence this warning."))
        categories.append(_NOTICE_USER)
    if count < 1:
        raise Error("ValueError: The 'alphas' parameter of " + (String("lasso_path") if lasso else String("enet_path"))
                    + " must be an int in the range [1, inf), an array-like or None. Got " + String(count)
                    + " instead.")
    var l1_ratio = 1.0 if lasso else f[unsafe_offset=0]
    var several = fn_word_int(q, _RANK) == 2
    _path_shapes(lasso, several, a, q)
    if several:
        # lane w1107: a y of several targets is the multi-task path (one compare for a vector y)
        _cd_path_several(lasso, a, q, f, l1_ratio, count, explicit, notices, categories, fields)
        result_notices_append(fields, notices, categories)
        return
    var has_init = a[unsafe_offset=4] != 0
    # lane w689: ip[10] selection (ints 15: 0 'cyclic', 1 'random') and ip[11] random_state (ints 16), the
    # cross-validated fit's ECV_IP_RANDOM / ECV_IP_SEED; each alpha k of the path draws its own order (call k)
    var random_word = 0
    if fn_word_int(q, _I + 7) != 0:
        random_word = 1
    var seed_word = Int(cd_seed_word(fn_word_int(q, _I + 8)))
    var ip: List[Int] = [fn_word_int(q, _I + 6), 0, count, 0, 1, 1 if len(explicit) > 0 else 0,
                         1 if q[unsafe_offset=_I + 5] != 0 else 0, 0, 1, 1 if has_init else 0, random_word, seed_word,
                         0,  # (ip[12] ECV_IP_GRAM: where a given Gram matrix starts in the targets, below)
                         0]  # (ip[13] ECV_IP_XY: where the caller's X'y starts in fp, below)
    var fp: List[Float64] = [f[unsafe_offset=1], f[unsafe_offset=2], l1_ratio]
    for k in range(len(explicit)):  # small-loop(the caller's alphas, descending)
        fp.append(explicit[k])
    if has_init:
        var init = _F32P(unsafe_from_address=a[unsafe_offset=4])
        for j in range(d):  # small-loop(coef_init: one value per feature)
            fp.append(Float64(init[unsafe_offset=j]))
    # lane w849: Xy is read where scikit-learn descends on the Gram matrix (its `_pre_fit`: precompute=True, or 'auto'
    # with more rows than features), and not read otherwise, as there ("cannot use Xy if precompute is not Gram")
    var precompute = fn_word_int(q, _I + 9)
    if a[unsafe_offset=LMF_XY] != 0 and (precompute == 1 or precompute == LMF_GRAM_GIVEN or (precompute == 2 and n > d)):
        ip[ECV_IP_XY] = len(fp)
        var given = _F32P(unsafe_from_address=a[unsafe_offset=LMF_XY])
        for j in range(d):  # small-loop(X'y: one value per feature)
            fp.append(Float64(given[unsafe_offset=j]))
    # y | n zero fold ids (the path request's targets: the fold-id words its statistics read, none excluded)
    # and, lane w850, a Gram matrix given as precompute after them, used in place of X'X (scikit-learn's `_pre_fit`)
    var gram = _given_gram(a, q, d, String("precompute"))
    var y_words = 2 * n + len(gram)
    var y_there = on_device(q[unsafe_offset=_Y_DTYPE]) and n > 0
    var parts = List[Float32](length=max(0 if y_there else y_words, 1), fill=Float32(0))
    if n > 0 and not y_there:
        unsafe_memcpy(dest=parts.unsafe_ptr(), src=_F32P(unsafe_from_address=a[unsafe_offset=1]), count=n)
    var record = ecv_path_words(d, count)
    var n_out = record
    if len(gram) > 0:
        if not y_there:
            unsafe_memcpy(dest=parts.unsafe_ptr().unsafe_offset(2 * n), src=gram.unsafe_ptr(), count=len(gram))
        ip[ECV_IP_GRAM] = 2 * n
        n_out += 2  # the element of X's own Gram matrix the check compares (x_linear/cd.mojo `ecv_gram_record`)
    var lent = LentSlots()
    var rooms = LentAnswers(True)  # (the targets joined on the device, of a y lent there, and the record of a path that stays)
    # an array lent on the device: the record stays there, and the answers are made from it
    var stays = d > 0 and n > 0 and (y_there or on_device(q[unsafe_offset=_X_DTYPE]))
    var res = List[Float32](length=1 if stays else n_out, fill=Float32(0))
    var res_at = Int(res.unsafe_ptr())
    var record_at = 0
    if stays:
        record_at = rooms.room(n_out)
        res_at = lent.word(record_at, n_out, True)
    var parts_at = Int(parts.unsafe_ptr())
    if y_there:
        parts_at = lent.word(_path_targets_there(rooms, a[unsafe_offset=1], n, gram), y_words, True)
    var dense = List[Float32]()
    var x_at = _x_words(a, q, String("lasso_path") if lasso else String("enet_path"), dense, lent)
    _say_dense(a, q, String("lasso_path") if lasso else String("enet_path"), notices, categories)
    var request = XlFitRequest(_companion(a), ALGO_ENETCV, x_at, n * d, n, d, parts_at, y_words, ip^, fp^,
                               n_out, d * d + 4 * d + 3 + count * (d + 2), 1, res_at)
    xl_fit_run(request)
    lent.keep()
    _ = len(parts)
    _ = len(dense)  # read by the fit through x_at
    if len(gram) > 0 and (lasso or q[unsafe_offset=_I + 12] != 0):  # ints 20: enet_path's check_input
        var own = words_home(record_at + 4 * (record + 1), 1)[0] if stays else res[record + 1]  # (X's own element: it decides)
        var refusal = cd_gram_element_refusal(d, own, gram[cd_gram_element_row(d) * d + cd_gram_element_col(d)])
        if refusal.byte_length() > 0:
            raise Error(refusal)
    var base = ecv_path_base(d, count)
    if stays:
        path_answers_there(record_at, d + 4, base, n, d, count, q[unsafe_offset=_I + 4] != 0, fields)
        _ = rooms^
        _ = len(res)
        result_notices_append(fields, notices, categories)
        return
    _ = rooms^
    fields.append(_f32_field(String("alphas"), _F32P(unsafe_from_address=Int(res.unsafe_ptr()) + 4 * (d + 4)), 1, count,
                             0))
    var coefs = List[Float32](length=max(d * count, 1), fill=Float32(0))
    for k in range(count):  # driver-loop: over the path's alphas (model structure)
        for j in range(d):  # small-loop(one point's features, transposed into d x alphas)
            coefs[j * count + k] = res[base + k * d + j]
    fields.append(_f32_field(String("coefs"), _F32P(unsafe_from_address=Int(coefs.unsafe_ptr())), 2, d, count))
    _ = len(coefs)
    # dual_gaps: scikit-learn's gap / n_samples (the objective's scale); float64 words
    var gaps = List[UInt8](length=max(count * 8, 8), fill=UInt8(0))
    var gp = _F64P(unsafe_from_address=Int(gaps.unsafe_ptr()))
    var iters = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over the path's alphas (model structure)
        gp[unsafe_offset=k] = Float64(res[base + count * d + k]) / Float64(max(n, 1))
        iters.append(Int(res[base + count * d + count + k]))
    fields.append(ResultArray(String("dual_gaps"), MEMBER_F64, 1, count, 0, gaps^))
    if q[unsafe_offset=_I + 4] != 0:
        fields.append(_i64_vector(String("n_iters"), iters))
    _ = len(res)
    result_notices_append(fields, notices, categories)


# ---------------------------------------------------------------- 5 isotonic_regression


def _iso_laid(ctx: DeviceContext, dst: Int, src: Int, n: Int, lent: Bool) raises:
    """`n` float32 words at `src`, on the device (`lent`) or the host's, to device `dst`, enqueued."""
    if lent:
        device_words_copy(ctx, dst, src, n, MEMBER_I32, False)  # (as whole words: an input, which nothing publishes)
        return
    var to = device_view[DType.float32](ctx, dst, n)
    ctx.enqueue_copy(dst_buf=to, src_ptr=_F32P(unsafe_from_address=src))
    _ = to^  # a view: the room's owner keeps the words, and the caller its array, past the fit's wait


struct _IsoTargets(Movable):
    """The targets of one ordered isotonic fit of n >= 1 rows, as the two isotonic functions hand them over: y (address 0)
    and, where the call has them, the weights (address 2) after it. A y lent on the device (lanes w923, w928) is the
    targets itself; with weights, where one of the two lies on the device, one copy each (device to device, or an upload of
    the one that is the host's) lays them end to end there, on the session's queue, which the fit follows. Host arrays: one
    copy each, as before. The holder names it after the run.
    WHERE THE FIT ANSWERS (lane w1402): of a call lent an array there, `record_word` is a slot of device words of this value's
    or of an answer's, which the fit leaves its result in."""
    #: the fit's address word: host words, or a hand-off slot's
    var at: Int
    var words: Int
    #: an array of the call lies on the device: so do the targets, and the answers stay there
    var there: Bool
    var joined: List[Float32]
    var slots: LentSlots
    var rooms: LentAnswers

    def __init__(out self, a: _IntP, q: _IntP, n: Int) raises:
        var weighted = a[unsafe_offset=2] != 0
        self.words = 2 * n if weighted else n
        self.joined = List[Float32]()
        self.slots = LentSlots()
        self.rooms = LentAnswers(True)
        self.at = 0
        var y_there = on_device(q[unsafe_offset=_X_DTYPE])
        var w_there = weighted and on_device(q[unsafe_offset=_RIDGE_W_DTYPE])
        self.there = y_there or w_there
        if self.there:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
            else:
                var there = a[unsafe_offset=0]
                if weighted:
                    there = self.rooms.room(2 * n)
                    var ctx = sequence_ctx()
                    _iso_laid(ctx, there, a[unsafe_offset=0], n, y_there)
                    _iso_laid(ctx, there + 4 * n, a[unsafe_offset=2], n, w_there)
                self.at = self.slots.word(there, self.words, True)
                return
        self.joined = List[Float32](length=self.words, fill=Float32(0))
        unsafe_memcpy(dest=self.joined.unsafe_ptr(), src=_F32P(unsafe_from_address=a[unsafe_offset=0]), count=n)
        if weighted:
            unsafe_memcpy(dest=self.joined.unsafe_ptr().unsafe_offset(n), src=_F32P(unsafe_from_address=a[unsafe_offset=2]), count=n)
        self.at = Int(self.joined.unsafe_ptr())

    def record_word(mut self, address: Int, words: Int) raises -> Int:
        """The address word of `words` device words at `address`, which the fit leaves its result in."""
        return self.slots.word(address, words, True)


def _op_isotonic_regression(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """isotonic_regression(y, *, sample_weight, y_min, y_max, increasing): IsotonicRegression's PAV body run on y in its
    given order (ALGO_ISOTONIC with ISO_IP_ORDERED, x_linear/isotonic.mojo: each row its own block, zero weights kept,
    the chunked-then-merged PAVA, the fill and the clip of the class, as scikit-learn's function runs
    `_inplace_contiguous_isotonic_regression` then np.clip), each row's fitted value returned (scikit-learn's y). No x
    is formed or read, so no row count limit comes from an order held as float32. ints 8 increasing, 9 y_min given,
    10 y_max given; floats 0 y_min, 1 y_max. AUDIT (lane w550-a3a): the first form fitted IsotonicRegression on x =
    the row order as float32 (refusing more than 2**24 rows), then interpolated its knots back."""
    var n = q[unsafe_offset=_N]
    if n == 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var weighted = a[unsafe_offset=2] != 0
    var held = _IsoTargets(a, q, n)
    var ip: List[Int] = [1 if q[unsafe_offset=_I] != 0 else 0, 1 if fn_given(q, _I + 1) else 0, 1 if fn_given(q, _I + 2) else 0,
                         1 if weighted else 0, 1]
    var fp: List[Float64] = [f[unsafe_offset=0], f[unsafe_offset=1]]
    var n_out = 3 + 2 * n
    var kept = LentAnswers(held.there)
    var fitted = List[Float32](length=1 if held.there else n_out, fill=Float32(0))
    var fitted_at = Int(fitted.unsafe_ptr())
    var answer = 0
    if held.there:  # the fit's n values are the answer's own words (x_linear/device.mojo `_iso_fit_grid`)
        answer = kept.make(String("y_"), MEMBER_F32, [n], 4 * n, 0)
        fitted_at = held.record_word(answer, n)
    # x is the targets' own words (read by the finite check only: the ordered fit takes no x), one column
    var request = XlFitRequest(_companion(a), ALGO_ISOTONIC, held.at, n, n, 1, held.at, held.words, ip^, fp^, n_out,
                               6 * n, 3 * n, fitted_at)
    xl_fit_run(request)
    if held.there:
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            device_answer_end(sequence_ctx(), answer, n, MEMBER_F32)
        kept.give_into(fields)
        _ = held^
        _ = len(fitted)
        return
    _ = held^  # its words were the fit's targets
    fields.append(_f32_field(String("y_"), _F32P(unsafe_from_address=Int(fitted.unsafe_ptr())), 1, n, 0))
    _ = len(fitted)


# ---------------------------------------------------------------- 8 SciPy's optimize.isotonic_regression


def _op_scipy_isotonic(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """lane w641 (T1 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md, capability task 20): SciPy's
    optimize.isotonic_regression(y, *, weights, increasing) (scipy/optimize/_isotonic.py:15-170) on the one isotonic
    body (`_op_isotonic_regression`'s request: ALGO_ISOTONIC with ISO_IP_ORDERED, no clip). It answers SciPy's
    OptimizeResult: x (each row's fit), blocks (the B + 1 start indices of the pools, then n) and weights (each pool's
    summed case weights). The body pools ties (x_linear/isotonic.mojo `iso_pava_chunk` continues unless the next value
    is strictly larger) and lists its pools where it made them (ISO_ORDERED_POOLS, lane w830: a mark a row, the marks'
    scan, each pool's first row and the weight the pooling summed), on the column's device. ints 8 increasing; address 2
    the weights. SciPy's words for weights of another length and for a weight that is not strictly positive. Once per
    call."""
    var n = q[unsafe_offset=_N]
    var weighted = a[unsafe_offset=2] != 0
    if weighted:
        # (the weights' length is the row's dims check, in SciPy's words: core/schema/functions/optimize.json)
        var bad = False
        if on_device(q[unsafe_offset=_RIDGE_W_DTYPE]):
            comptime if not MEMBER_ROUTE_COLUMN_HOST:  # (the same check where they lie, by two launches and their marks)
                var ctx = sequence_ctx()
                bad = (lent_marks(ctx, a[unsafe_offset=2], n) & LENT_NEGATIVE) != 0
                bad = bad or (lent_marks[DType.uint32, True](ctx, a[unsafe_offset=2], n) & LENT_ZERO) != 0
        else:
            var w = _F32P(unsafe_from_address=a[unsafe_offset=2])
            for j in range(n):  # admission: the weights' sign check, SciPy's np.any(w <= 0), once per call
                if w[unsafe_offset=j] <= Float32(0):
                    bad = True
                    break
        if bad:
            raise Error("ValueError: Weights w must be strictly positive.")
    if n == 0:
        # SciPy's empty answer: no pools, blocks [0]
        fields.append(_f32_field(String("x"), _F32P(unsafe_from_address=a[unsafe_offset=0]), 1, 0, 0))
        fields.append(_f32_field(String("weights"), _F32P(unsafe_from_address=a[unsafe_offset=0]), 1, 0, 0))
        var none: List[Int] = [0]
        fields.append(_i64_vector(String("blocks"), none))
        return
    var held = _IsoTargets(a, q, n)
    # lane w641a: the flags as named locals (a conditional inside a typed list literal does not compile)
    var increasing = 0
    if q[unsafe_offset=_I] != 0:
        increasing = 1
    var weighted_word = 0
    if weighted:
        weighted_word = 1
    var ip: List[Int] = [increasing, 0, 0, weighted_word, ISO_ORDERED_POOLS]
    var fp: List[Float64] = [0.0, 0.0]
    var n_out = 4 + 3 * n
    var fitted = List[Float32](length=1 if held.there else n_out, fill=Float32(0))
    var record = 0
    var fitted_at = Int(fitted.unsafe_ptr())
    if held.there:  # the record stays there, and the answers are made of it
        record = held.rooms.room(n_out)
        fitted_at = held.record_word(record, n_out)
    var request = XlFitRequest(_companion(a), ALGO_ISOTONIC, held.at, n, n, 1, held.at, held.words, ip^, fp^, n_out,
                               6 * n, 3 * n, fitted_at)
    xl_fit_run(request)
    if held.there:
        pools_there(record, n, fields)
        _ = held^  # (the record's owner)
        _ = len(fitted)
        return
    var xs = Int(fitted.unsafe_ptr())
    _ = held^  # its words were the fit's targets
    # the pools as the fit listed them: B of them at 3 n, their weights at n, their first rows at 2 n
    var firsts = _I32P(unsafe_from_address=xs + 8 * n)
    var B = Int(_I32P(unsafe_from_address=xs + 12 * n)[unsafe_offset=0])
    var starts = List[Int](length=B + 1, fill=n)  # the last word is n (SciPy's blocks[-1])
    for b in range(B):  # native data loop (the pools' first rows, packed as int64)
        starts[b] = Int(firsts[unsafe_offset=b])
    fields.append(_f32_field(String("x"), _F32P(unsafe_from_address=xs), 1, n, 0))
    fields.append(_f32_field(String("weights"), _F32P(unsafe_from_address=xs + 4 * n), 1, B, 0))
    fields.append(_i64_vector(String("blocks"), starts))
    _ = len(fitted)


# ---------------------------------------------------------------- 6 check_increasing


def _op_check_increasing(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """check_increasing(x, y): scikit-learn's `rho >= 0` with rho Spearman's correlation of (x, y), and its warning when
    the Fisher-z 95% interval of rho spans zero. ONE call of the sign body IsotonicRegression(increasing='auto') uses
    (XL_OP_SPEARMAN with its sums words, x_linear/spearman.mojo: both columns ranked once, the centred doubled-rank
    products summed exactly in integers), then the rule both share (x_linear/spearman_rule.mojo `spearman_direction`).
    AUDIT (lane w550-a3a): the first form ran the sign body three times and never warned."""
    var n = q[unsafe_offset=_N]
    var increasing = False
    var warn = False
    if n > 0:
        var words = List[Int64](length=6, fill=Int64(0))
        var lent = LentSlots()  # a column lent on the device: a hand-off word (lanes w923, w925)
        var x_at = lent.word(a[unsafe_offset=0], n, on_device(q[unsafe_offset=_X_DTYPE]))
        var y_at = lent.word(a[unsafe_offset=1], n, on_device(q[unsafe_offset=_Y_DTYPE]))
        # the admission's own counts (x_linear/linear_entry_table_ext.mojo XL_SPEARMAN_*; lane w611a)
        var columns: Array[Int, XL_SPEARMAN_ADDRESSES] = [x_at, y_at, Int(words.unsafe_ptr())]
        var count: Array[Int, XL_SPEARMAN_INTS] = [n]
        var no_floats: Array[Float64, 0] = []
        var sign = native_descriptor_call_fixed(_companion(a), XL_OP_SPEARMAN, columns, count, no_floats)
        lent.keep()
        var found = spearman_direction(words, sign, n)
        increasing = found[0]
        warn = found[1]
    fields.append(_bool_scalar(String("increasing_bool"), increasing))
    if warn:
        var notices: List[String] = [String("Confidence interval of the Spearman correlation coefficient spans zero. "
                                            + "Determination of ``increasing`` may be suspect.")]
        var categories: List[Int] = [_NOTICE_USER]
        result_notices_append(fields, notices, categories)


# ---------------------------------------------------------------- 7 l1_min_c


def _op_l1_min_c(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """l1_min_c(X, y, *, loss, fit_intercept, intercept_scaling): scikit-learn's den = max |Y'X| over its LabelBinarizer
    (neg_label=-1) coding Y of the labels (one column for two classes, the second class +1; one column of -1 for one
    class; one column per class otherwise), with the intercept column of intercept_scaling: den = max(den, |sum_i Y_ci
    intercept_scaling|); 0.5 / den for 'squared_hinge', 2 / den for 'log'; den 0 refused in its words. ints 8 loss
    (squared_hinge 0, log 1), 9 fit_intercept; floats 0 intercept_scaling.
    Y'X is ONE call of the coded X'y body on this column (XL_OP_CODED_XTY, x_linear/path_sums.mojo: every coded column's
    X'y_c in the family's blocked order, on the device on a GPU column), the classes' int32 codes its input; |sum_i Y_ci|
    = |2 count_c - n| from the exact class counts. AUDIT (lane w550-a3a): the first form ran a LARS fit per coded column
    (a d x d Gram each) to read X'y from its first step, and coded each column on the host. The labels (address 1,
    float64 n) are turned into class codes once on the host (the sorted distinct labels, then each row's code by a
    search, rows split across the cores): the admission every classifier makes of its labels."""
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    if n == 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(d) + ")) while a minimum of 1 is "
                    + "required.")
    if on_device(q[unsafe_offset=_Y_DTYPE]):
        # labels lent on the device: sorted, coded and counted there; their k counts come home, as the classes do
        var rooms = LentAnswers(True)
        var slots = LentSlots()
        var there = 0
        var found = lent_label_codes(rooms, a[unsafe_offset=1], q[unsafe_offset=_Y_DTYPE], n, "l1_min_c", there, MEMBER_LABELS_ANY_NUMBER)
        var tallied = lent_code_counts(there, n, found.count())
        _l1_min_c_of(a, q, f, slots.word(there, n, True), tallied, fields)
        slots.keep()
        _ = rooms^
        return
    var labels = _F64P(unsafe_from_address=a[unsafe_offset=1])
    # the classes: the sorted distinct labels (one sort of a copy; the admission's pass over the labels)
    var sorted_labels = List[Float64](length=max(n, 1), fill=0.0)
    if n > 0:
        unsafe_memcpy(dest=sorted_labels.unsafe_ptr(), src=labels, count=n)

    def ascending(x: Float64, y: Float64) {imm n} -> Bool:
        _ = n
        return x < y

    sort(Span(unsafe_ptr=sorted_labels.unsafe_ptr(), length=n), ascending)
    var classes = List[Float64]()
    for i in range(n):  # the distinct values of the sorted copy (the admission's pass)
        if i == 0 or sorted_labels[i] != sorted_labels[i - 1]:
            classes.append(sorted_labels[i])
    var c = len(classes)
    # each row's class code (its index among the sorted classes), by a binary search, rows split across the cores
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var codes_at = Int(codes.unsafe_ptr())
    var classes_at = Int(classes.unsafe_ptr())
    var labels_at = a[unsafe_offset=1]
    var halvings = 1
    while (1 << halvings) < c:  # small-loop(the search's depth)
        halvings += 1
    var tasks = host_predict_task_count_work(n, 6 * n * halvings)
    var chunk = host_predict_chunk(n, tasks)

    def code_rows(task: Int) {imm codes_at, imm classes_at, imm labels_at, imm c, imm chunk, imm n}:
        var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
        var cls = _F64P(unsafe_from_address=classes_at)
        var src = _F64P(unsafe_from_address=labels_at)
        for i in range(task * chunk, min(n, (task + 1) * chunk)):  # this task's rows
            var lo = 0
            var hi = c - 1
            while lo < hi:  # the first class not below the label (it is one of them)
                var mid = (lo + hi) // 2
                if cls[unsafe_offset=mid] < src[unsafe_offset=i]:
                    lo = mid + 1
                else:
                    hi = mid
            dst[unsafe_offset=i] = Int32(lo)

    if n > 0:
        host_parallelize(code_rows, tasks)
    # the class counts (index bookkeeping over the sorted copy: each class's run length)
    var counts = List[Int](length=max(c, 1), fill=0)
    var at = 0
    for i in range(n):  # the sorted copy's runs (the admission's pass)
        if i > 0 and sorted_labels[i] != sorted_labels[i - 1]:
            at += 1
        counts[at] += 1
    _l1_min_c_of(a, q, f, codes_at, counts, fields)
    _ = len(codes)
    _ = len(classes)


def _l1_min_c_of(a: _IntP, q: _IntP, f: _F64P, codes_at: Int, counts: List[Int], mut fields: List[ResultArray]) raises:
    """`_op_l1_min_c` from the class codes (an address, or the slot of codes made on the device) and the class counts."""
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var c = len(counts)
    # the coded columns: class 1 for two classes (shift 1, one column), every class otherwise (shift 0), and for one
    # class one column of -1 (a shift past every code)
    var cols = 1 if c <= 2 else c
    var shift = 1 if c == 2 else (0 if c > 2 else 2)
    var den = 0.0
    if d > 0 and n > 0:
        var xty = List[Float32](length=cols * d, fill=Float32(0))
        var dense = List[Float32]()
        var lent = LentSlots()
        var x_at = _x_words(a, q, String("l1_min_c"), dense, lent)
        xl_coded_xty_run(_companion(a), x_at, codes_at, n, d, cols, shift, Int(xty.unsafe_ptr()))
        lent.keep()
        _ = len(dense)  # read by the run through x_at
        for u in range(cols * d):  # small-loop(the cols x d coded correlations: model structure)
            den = max(den, abs(Float64(xty[u])))
        _ = len(xty)
    if q[unsafe_offset=_I + 1] != 0:
        for col in range(cols):  # driver-loop: over the coded columns (model structure)
            var total = Float64(n) if c == 1 else Float64(abs(2 * counts[col + shift] - n))
            den = max(den, total * abs(f[unsafe_offset=0]))
    if den == 0.0:
        raise Error("ValueError: Ill-posed l1_min_c calculation: l1 will always select zero coefficients for this data")
    var value = 0.5 / den if fn_word_int(q, _I) == 0 else 2.0 / den
    fields.append(_f64_scalar(String("l1_min_c"), value))
    var texts = List[String]()
    var categories = List[Int]()
    _say_dense(a, q, String("l1_min_c"), texts, categories)
    result_notices_append(fields, texts, categories)  # (nothing without a notice)


# ---------------------------------------------------------------- the entry


def linear_model_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != LMF_ADDRESSES or np != LMF_INTS or nf != LMF_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: linear-model function entry: the request layout differs")
        if operation < 0 or operation >= LMF_OPERATION_COUNT:
            raise Error("RuntimeError: unknown linear-model function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: linear-model function entry: the request layout differs (no data)")
        # the sizes the family's launches count in Int32, as the members refuse them: once a call, before any body
        linear_index_bounds("mojolearn linear-model function", q[unsafe_offset=_N], q[unsafe_offset=_D] + 1,
            max(q[unsafe_offset=_T], 1) if q[unsafe_offset=_RANK] == 2 else 1)
        var fields = List[ResultArray]()
        if operation == LMF_RIDGE_REGRESSION:
            _op_ridge_regression(a, q, f, fields)
        elif operation == LMF_LARS_PATH or operation == LMF_LARS_PATH_GRAM:
            _op_lars(operation == LMF_LARS_PATH_GRAM, a, q, f, fields)
        elif operation == LMF_LASSO_PATH or operation == LMF_ENET_PATH:
            _op_cd_path(operation == LMF_LASSO_PATH, a, q, f, fields)
        elif operation == LMF_ISOTONIC_REGRESSION:
            _op_isotonic_regression(a, q, f, fields)
        elif operation == LMF_CHECK_INCREASING:
            _op_check_increasing(a, q, f, fields)
        elif operation == LMF_SCIPY_ISOTONIC:
            _op_scipy_isotonic(a, q, f, fields)
        else:
            _op_l1_min_c(a, q, f, fields)
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
