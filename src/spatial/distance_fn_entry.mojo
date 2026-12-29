# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PAIRWISE DISTANCE FUNCTIONS' TYPED ENTRY "mojolearn.spatial.distance.v1" (lane w530-t3, 2026-12-20; AGENTS.md
"What we compute and is useful, we expose", "Two references, two names, one body"; task T3 of
~/mojolearn-evidence/briefs-20261220b/w522-expose-result.md with the four names w523-result.md added to it).

The generic C function call (core/function_call.mojo) reaches it through the route row of
spatial/function_rows_distance.mojo; core/schema/functions/spatial.json (SciPy's `spatial.distance`) and
metrics_pairwise.json (scikit-learn's `metrics` and `metrics.pairwise`) describe every public function over the
operations below. ONE BODY: every distance is neighbors/impl/distance/detail/distance_cells.mojo `pair_distance`,
the body the k-NN search, KDE, OPTICS, MeanShift, Isomap, MDS, the x_neighbors ops, covariance's Mahalanobis rows and
the GP device kernels call (the GP host reference keeps its own statements); this file holds the admission (the references' refusals in their words), the layout
(full, symmetric, condensed), the data-derived parameters (SciPy's default V and VI) and the launches.

TWO REFERENCES, TWO NAMES, ONE BODY (AGENTS.md "No duplicates"): `spatial.distance.cdist` / `pdist` and scikit-learn's
`metrics.pairwise_distances` are each in their reference's module with its signature, on this one table; they differ
where the references differ (SciPy's metric aliases, case-insensitive; scikit-learn's own euclidean, manhattan, cosine,
haversine and nan_euclidean; `Y=None` is SciPy's squareform(pdist(X)) in scikit-learn, a symmetric matrix with a
zero diagonal; scikit-learn checks finiteness, SciPy does not).

  op  function                                                    output
  0   spatial.distance.cdist(XA, XB, metric, *, out, p, w, V, VI)  (mA, mB) float32, or written into out (float64)
  1   spatial.distance.pdist(X, metric, *, out, p, w, V, VI)       (m (m - 1) / 2,) float32, or into out
  2   spatial.distance.squareform(X, force, checks)                the other form, X's dtype
  3   metrics.pairwise_distances(X, Y, metric, *, n_jobs, ensure_all_finite, p, w, V, VI)   (m, n) float32
  4   metrics.euclidean_distances(X, Y, *, Y_norm_squared, squared, X_norm_squared)
  5   metrics.pairwise.manhattan_distances(X, Y)
  6   metrics.pairwise.cosine_distances(X, Y)
  7   metrics.pairwise.haversine_distances(X, Y)
  8   metrics.nan_euclidean_distances(X, Y, *, squared, missing_values, copy)
  9   metrics.pairwise_distances_argmin(X, Y, *, axis, metric, metric_kwargs, w, V, VI)    (m,) int64
  10  metrics.pairwise_distances_argmin_min(X, Y, *, axis, metric, metric_kwargs, w, V, VI) (m,) int64, (m,) float32
  11  metrics.pairwise_distances_chunked(X, Y, *, reduce_func, metric, n_jobs, working_memory, ...)   the row blocks
  12  metrics.pairwise_kernels(X, Y, metric, *, filter_params, n_jobs, gamma, degree, coef0)    (m, n) float32
  13  metrics.pairwise.linear_kernel(X, Y, dense_output)            14 polynomial_kernel(X, Y, degree, gamma, coef0)
  15  metrics.pairwise.sigmoid_kernel(X, Y, gamma, coef0)           16 rbf_kernel(X, Y, gamma)
  17  metrics.pairwise.laplacian_kernel(X, Y, gamma)                18 cosine_similarity(X, Y, dense_output)
  19  metrics.pairwise.additive_chi2_kernel(X, Y)                   20 chi2_kernel(X, Y, gamma)
  21  metrics.pairwise.paired_distances(X, Y, *, metric)            (m,) float32
  22  metrics.pairwise.paired_euclidean_distances(X, Y)  23 paired_manhattan_distances(X, Y)  24 paired_cosine_distances(X, Y)
(ops 12-24: lane w530-t4. Every kernel value is kernel_methods/kernel_cells.mojo `pair_kernel`, the body the estimators'
kernel matrices call, itself on distance_cells.mojo; every paired distance is distance_cells.mojo's row body for the pair
(X[i], Y[i]).)

THE REQUEST (descriptor; every word borrowed until return):
  addresses (DISTANCE_FN_ADDRESSES = 10): 0 X (XA; squareform's input in its own dtype and rank), 1 Y (XB; 0: None),
    2 w (float32 [d]; 0: None), 3 V (float32 [d]; 0: None), 4 VI (float32 [d, d]; 0: None), 5 out (float64, written in
    place; 0: None, a RESULT is minted), 6 X_norm_squared, 7 Y_norm_squared (accepted, never read: the distances are
    computed by difference), 8 metric_kwargs' numbers, 9 their keys (chr(31)-joined text; S-DICT)
  ints (DISTANCE_FN_INTS = 40): 0 m (rows of X), 1 d (columns of X), 2 n (rows of Y; 0 absent), 3 e (columns of Y),
    4 metric (distance_cells.mojo PD_*; PD_PRECOMPUTED -1; pairwise_kernels: kernel_cells.mojo PK_*, -1 'precomputed';
    paired_distances: PD_EUCLIDEAN, PD_CITYBLOCK or PD_COSINE), 5 squared, 6 axis, 7 force (0 'no', 1 'tomatrix',
    2 'tovector'), 8 checks, 9 X's rank, 10..17 X's extents, 18 ensure_all_finite (0 False, 1 True, 2 'allow-nan'),
    19 X's dtype code (core/member_dtypes.mojo), 20 p given (1) or None (0), 21 missing_values given (1) or its NaN,
    22 working_memory given, 23 out's rank, 24..31 out's extents, 32 Y's dtype code, 33 metric_kwargs' count,
    34 metric_kwargs' key bytes, 35 reduce_func given (refused), 36 gamma given (1) or None (0) (cdist, pdist:
    out's dtype word, with core/device_write.mojo DEVICE_ARRAY_BIT when out is device memory), 37 degree given
    (pairwise_kernels' keyword; the named polynomial_kernel always gives it), 38 coef0 given (likewise), 39 filter_params;
    in the distances' rows, which take none of the three, 37 V's, 38 VI's and 39 w's dtype word
  floats (DISTANCE_FN_FLOATS = 6): 0 p, 1 missing_values, 2 working_memory (MiB), 3 gamma, 4 degree, 5 coef0
  result: the handle of the RESULT minted here, 0 when `out` was given

THE COLUMNS: `distance_fn_v1[DEVICE]` (the route row names the instance of its column; a host build never elaborates
the device one). DEVICE False: every row of the output is a task across the host's cores (core/host_parallel.mojo).
DEVICE True: the inputs uploaded once, ONE kernel per metric (a compile-time METRIC: AGENTS.md part 6), one thread per
output cell, the output downloaded once; the data-derived parameters (SciPy's V: a kernel per column; VI: the
covariance family's own program on this column's transport, covariance/run.mojo `cov_fit_run`) and the widening into
a float64 `out` (an integer kernel, so Apple's GPU, which has no float64, runs it too) stay on the device. No host
loop over rows or elements on the GPU path; the admission's finiteness test (scikit-learn's ensure_all_finite) is the
one host pass every function's admission makes (core/function_call.mojo's finite_text does the same). The blocked
forms (pairwise_distances_argmin(_min), pairwise_distances_chunked) upload the inputs once too and launch per block
of rows into one device buffer (`_device_blocks`); the argmin reduces each block on the device.

ON THE DEVICE FROM THE NODE BEFORE (lane w891; core/device_lent.mojo). A float32 array whose dtype word carries
DEVICE_ARRAY_BIT (X, Y, w, V, VI; squareform's X in each of its dtypes) lies in device memory: the run reads it there and
its answer is the RESULT's device field, written by the run's own launch: nothing crosses to the host but the words an
admission rule raises (`lent_marks`, `_sq_marks_there`) and mahalanobis' default VI, a d x d parameter that the covariance
program answers on the host as every fit does. One number (a function of two vectors) is the host's. The context is the
session's own (core/session_queue.mojo). A bool array is not lent: it is widened from the caller's bytes.

CARE: once per call: the admission (a handful of compares), at most one copy of each input (BOOL inputs widened to
float32 on their column, the stacked rows of SciPy's default VI), the launches, the output once. A caller who does not
ask for weights, V, VI, out or a condensed form pays none of their work: each is chosen once per call, outside every
loop, and the unweighted metrics run their own compile-time instances (no weight is read per element). State: none
(the entry keeps nothing between calls; the device context is the process's, core/neural_context.mojo).
"""
from std.memory import unsafe_memcpy, bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_BOOL
from core.result_store import ResultArray, result_mint
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.device_lent import (
    LENT_INFINITE, LENT_NAN, LENT_NEGATIVE, answer_land, answer_words, is_lent_word, lent_address, lent_marks, lent_words,
)
from core.host_finite_scan import host_all_finite_f32_strided
# lane w1050: a metric and its keywords as an estimator holds them (`distance_rows`)
from neighbors.metric_space import MSPACE_FORM_NONE, MSPACE_FORM_V, MSPACE_FORM_VI, MSPACE_FORM_W
from core.pairwise_ask import PairwiseAsk
from core.device_result import DeviceAnswer
from core.device_write import DEVICE_ARRAY_BIT, land_words, on_device
from core.fold_x_word import fold_x_word
from core.session_context import sequence_ctx
from core.session_queue import DISTANCE_CTX_SLOT
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from checks.numerics import identical_log64
from std.math import sqrt
from neighbors.impl.distance.detail.distance_cells import (
    pair_distance, pd_nan, pd_metric_name, pd_metric_takes_weights, pd_metric_is_boolean, l2_unexp_core,
    PD_EUCLIDEAN, PD_SQEUCLIDEAN, PD_CITYBLOCK, PD_CHEBYSHEV, PD_MINKOWSKI, PD_COSINE, PD_CORRELATION, PD_CANBERRA,
    PD_BRAYCURTIS, PD_JENSENSHANNON, PD_SEUCLIDEAN, PD_MAHALANOBIS, PD_HAMMING, PD_JACCARD, PD_DICE,
    PD_ROGERSTANIMOTO, PD_RUSSELLRAO, PD_SOKALSNEATH, PD_YULE, PD_HAVERSINE, PD_NAN_EUCLIDEAN, PD_METRIC_COUNT,
    PD_PRECOMPUTED, sqeuclidean_rows, cityblock_rows, paired_cosine_rows, jensenshannon_rows,
)
from core.result_store import result_shaped
from core.transfer import transfer_download_list, transfer_upload_list
# lane w530-t4: the one pairwise kernel body (scikit-learn's metrics.pairwise kernels)
from kernel_methods.kernel_cells import (
    pair_kernel, PK_LINEAR, PK_POLYNOMIAL, PK_POLYNOMIAL_REAL, PK_SIGMOID, PK_RBF, PK_LAPLACIAN, PK_COSINE, PK_CHI2,
    PK_ADDITIVE_CHI2, PK_KIND_COUNT, PK_MAX_INT_DEGREE,
)
# SciPy's default VI: the covariance family's own fit program (one body with EmpiricalCovariance's precision_)
from covariance.fn_entry import cov_fn_plan
from covariance.run import cov_fit_run
from covariance.words import COV_KIND_EMPIRICAL
from x_prep.prep_classify_prog_run import ClsBorrowed
from x_prep.store_slot import X_PREP_STORE, x_prep_ctx

comptime DPtr = MutPointer[Float32, MutAnyOrigin]
comptime _I = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _U8P = MutPointer[UInt8, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]

# ------------------------------------------------------------------------------------------------ the table's words
comptime DISTANCE_FN_ABI = "mojolearn.spatial.distance.v1"
comptime DISTANCE_FN_CDIST = 0
comptime DISTANCE_FN_PDIST = 1
comptime DISTANCE_FN_SQUAREFORM = 2
comptime DISTANCE_FN_PAIRWISE = 3
comptime DISTANCE_FN_EUCLIDEAN = 4
comptime DISTANCE_FN_MANHATTAN = 5
comptime DISTANCE_FN_COSINE = 6
comptime DISTANCE_FN_HAVERSINE = 7
comptime DISTANCE_FN_NAN_EUCLIDEAN = 8
comptime DISTANCE_FN_ARGMIN = 9
comptime DISTANCE_FN_ARGMIN_MIN = 10
comptime DISTANCE_FN_CHUNKED = 11
# lane w530-t4: scikit-learn's pairwise kernels and paired distances on the same table (the one kernel body
# kernel_methods/kernel_cells.mojo on the one distance body; the admission, layouts and launches shared below)
comptime DISTANCE_FN_PAIRWISE_KERNELS = 12
comptime DISTANCE_FN_LINEAR_KERNEL = 13
comptime DISTANCE_FN_POLYNOMIAL_KERNEL = 14
comptime DISTANCE_FN_SIGMOID_KERNEL = 15
comptime DISTANCE_FN_RBF_KERNEL = 16
comptime DISTANCE_FN_LAPLACIAN_KERNEL = 17
comptime DISTANCE_FN_COSINE_SIMILARITY = 18
comptime DISTANCE_FN_ADDITIVE_CHI2_KERNEL = 19
comptime DISTANCE_FN_CHI2_KERNEL = 20
comptime DISTANCE_FN_PAIRED = 21
comptime DISTANCE_FN_PAIRED_EUCLIDEAN = 22
comptime DISTANCE_FN_PAIRED_MANHATTAN = 23
comptime DISTANCE_FN_PAIRED_COSINE = 24
# lane w780: scipy.spatial.distance's functions of two vectors, one per metric (the metric word is the row's constant)
comptime DISTANCE_FN_TWO_VECTORS = 25
comptime DISTANCE_FN_OPERATION_COUNT = 26
comptime DISTANCE_FN_OPERATIONS = "0 cdist -;1 pdist -;2 squareform -;3 pairwise_distances -;4 euclidean_distances -;5 manhattan_distances -;6 cosine_distances -;7 haversine_distances -;8 nan_euclidean_distances -;9 pairwise_distances_argmin -;10 pairwise_distances_argmin_min -;11 pairwise_distances_chunked -;12 pairwise_kernels -;13 linear_kernel -;14 polynomial_kernel -;15 sigmoid_kernel -;16 rbf_kernel -;17 laplacian_kernel -;18 cosine_similarity -;19 additive_chi2_kernel -;20 chi2_kernel -;21 paired_distances -;22 paired_euclidean_distances -;23 paired_manhattan_distances -;24 paired_cosine_distances -;25 two_vectors -"
comptime DISTANCE_FN_ADDRESSES = 10
comptime DISTANCE_FN_INTS = 40
comptime DISTANCE_FN_FLOATS = 6

# the request's words (module note)
comptime _A_X = 0
comptime _A_Y = 1
comptime _A_W = 2
comptime _A_V = 3
comptime _A_VI = 4
comptime _A_OUT = 5
comptime _A_KW_VALUES = 8
comptime _A_KW_KEYS = 9
comptime _I_M = 0
comptime _I_D = 1
comptime _I_N = 2
comptime _I_E = 3
comptime _I_METRIC = 4
comptime _I_SQUARED = 5
comptime _I_AXIS = 6
comptime _I_FORCE = 7
comptime _I_CHECKS = 8
comptime _I_RANK = 9
comptime _I_EXT = 10
comptime _I_FINITE = 18
comptime _I_XDTYPE = 19
comptime _I_PGIVEN = 20
comptime _I_MVGIVEN = 21
comptime _I_WMGIVEN = 22
comptime _I_ORANK = 23
comptime _I_OEXT = 24
comptime _I_YDTYPE = 32
comptime _I_KW_COUNT = 33
comptime _I_KW_BYTES = 34
comptime _I_REDUCE = 35
comptime _I_GGIVEN = 36
comptime _I_OUT_DTYPE = 36  # (cdist and pdist, which take no gamma: out's dtype word)
#: (lane w891) V's, VI's and w's dtype words, in the distances' rows, which take no degree, coef0 or filter_params
comptime _I_V_DTYPE = 37
comptime _I_VI_DTYPE = 38
comptime _I_W_DTYPE = 39
comptime _I_DGIVEN = 37
comptime _I_CGIVEN = 38
comptime _I_FILTER = 39
comptime _F_P = 0
comptime _F_MV = 1
comptime _F_WM = 2
comptime _F_GAMMA = 3
comptime _F_DEGREE = 4
comptime _F_COEF0 = 5
#: pairwise_kernels' metric word for 'precomputed' (the PK_* codes are the kernels)
comptime _PK_PRECOMPUTED = -1

# the output layouts
comptime _MODE_FULL = 0       # out[i, j] = d(X_i, Y_j), m x n
comptime _MODE_SYM = 1        # Y is X: the upper triangle computed once and mirrored, the diagonal exactly 0
comptime _MODE_COND = 2       # pdist: the pairs i < j in row order, m (m - 1) / 2 words

#: threads per block of every launch: one thread owns one output cell (the fold order is the cell's own, so the
#: block width moves no bit; the value of distance_ops.mojo's METRIC_ELEM_TPB)
comptime _TPB = 256
#: scikit-learn's working_memory default (sklearn.get_config()['working_memory'], MiB): pairwise_distances_chunked's
#: block and the argmin's block of output rows
comptime _WORKING_MEMORY_MIB = 1024.0


# which of a run's arrays are device memory (`_Plan.lent`, `_KPlan.lent`; lane w891)
comptime _ON_X = 1
comptime _ON_Y = 2
comptime _ON_W = 4
comptime _ON_V = 8
comptime _ON_VI = 16


struct _Held(Movable):
    """What a run reads through addresses beside the caller's arrays, named after its last wait (`keep`): the float32 words
    made of bool inputs, the parameters derived from the data, and the buffers of those that were derived on the device."""
    var x: List[Float32]
    var y: List[Float32]
    var w: List[Float32]
    var vi: List[Float32]
    var there: List[DeviceBuffer[DType.float32]]

    def __init__(out self):
        self.x = List[Float32]()
        self.y = List[Float32]()
        self.w = List[Float32]()
        self.vi = List[Float32]()
        self.there = List[DeviceBuffer[DType.float32]]()

    def keep(self):
        """Named after the run (AGENTS.md part 6)."""
        pass


struct _Plan(ImplicitlyCopyable, Movable):
    """One computation of distances: the float32 rows (addresses), the layout and the metric's values, decided once
    by the admission."""
    var x: Int
    var y: Int
    var w: Int
    var vi: Int
    var m: Int
    var n: Int
    var k: Int
    var mode: Int
    var p: Float32
    var scale: Float32
    var mv: Float32
    var mv_is_nan: Bool
    var undef_nan: Bool
    var root: Bool
    #: pairwise_distances_argmin(_min): the addresses of the int64 indices and float32 minima of the block's rows (0:
    #: the distances themselves are the output)
    var am_idx: Int
    var am_min: Int
    #: lane w701b: cdist's and pdist's `out` (0: none) and its dtype word (core/device_write.mojo `on_device`), read by a
    #: GPU column, which widens the distances on the device and hands them over once
    var out_addr: Int
    var out_word: Int
    #: lane w891: the arrays above that are device memory (_ON_*), and whether the answers' addresses are (a RESULT's device
    #: fields, core/device_result.mojo); both 0 on the CPU column
    var lent: Int
    var stays: Bool

    def __init__(out self, mode: Int):
        """No array yet, the values the references default to."""
        self.x = 0
        self.y = 0
        self.w = 0
        self.vi = 0
        self.m = 0
        self.n = 0
        self.k = 0
        self.mode = mode
        self.p = Float32(2.0)
        self.scale = Float32(1.0)
        self.mv = pd_nan()
        self.mv_is_nan = True
        self.undef_nan = True
        self.root = False
        self.am_idx = 0
        self.am_min = 0
        self.out_addr = 0
        self.out_word = 0
        self.lent = 0
        self.stays = False


# ------------------------------------------------------------------------------------------------ the cell and the row
@always_inline
def _cell[METRIC: Int, WEIGHTED: Bool](
    x: DPtr, xo: Int, y: DPtr, yo: Int, k: Int, w: DPtr, vi: DPtr,
    p: Float32, scale: Float32, mv: Float32, mv_is_nan: Bool, undef_nan: Bool, root: Bool,
) -> Float32:
    """One distance: distance_cells.mojo `pair_distance`, then the root of nan_euclidean's squared value when asked
    (scikit-learn's squared=False)."""
    var v = pair_distance[METRIC, WEIGHTED](x, xo, y, yo, k, w, vi, p, scale, mv, mv_is_nan, undef_nan)
    if root:
        v = ftz(identical_sqrt(v))
    return v


@always_inline
def _pair_at[METRIC: Int, WEIGHTED: Bool](
    i: Int, j: Int, o: DPtr, x: DPtr, y: DPtr, w: DPtr, vi: DPtr, m: Int, n: Int, k: Int, mode: Int,
    p: Float32, scale: Float32, mv: Float32, mv_is_nan: Bool, undef_nan: Bool, root: Bool,
):
    """Cell (i, j) of the layout `mode`: written where the layout keeps it (the host row and the device thread both
    call this, so the two columns store the same words in the same places)."""
    if mode == _MODE_FULL:
        o.unsafe_store(i * n + j, _cell[METRIC, WEIGHTED](x, i * k, y, j * k, k, w, vi, p, scale, mv, mv_is_nan,
                                                          undef_nan, root))
    elif mode == _MODE_SYM:
        if j > i:
            var v = _cell[METRIC, WEIGHTED](x, i * k, x, j * k, k, w, vi, p, scale, mv, mv_is_nan, undef_nan, root)
            o.unsafe_store(i * m + j, v)
            o.unsafe_store(j * m + i, v)
        elif j == i:
            o.unsafe_store(i * m + i, Float32(0))
    else:
        if j > i:
            o.unsafe_store(m * i - (i * (i + 1)) // 2 + j - i - 1,
                           _cell[METRIC, WEIGHTED](x, i * k, x, j * k, k, w, vi, p, scale, mv, mv_is_nan, undef_nan,
                                                   root))


def _pair_kernel[METRIC: Int, WEIGHTED: Bool](
    o: DPtr, x: DPtr, y: DPtr, w: DPtr, vi: DPtr, m_in: Int64, n_in: Int64, k_in: Int64, mode_in: Int32,
    p: Float32, scale: Float32, mv: Float32, mv_is_nan: Int32, undef_nan: Int32, root: Int32,
):
    """One thread per cell (i, j) of the layout: m x n cells (full), m x m (symmetric, condensed: the thread of a
    cell below the diagonal does nothing)."""
    var m = Int(m_in)
    var n = Int(n_in)
    var mode = Int(mode_in)
    var cols = n if mode == _MODE_FULL else m
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= m * cols:
        return
    var i = t // cols
    var j = t - i * cols
    _pair_at[METRIC, WEIGHTED](i, j, o, x, y, w, vi, m, n, Int(k_in), mode, p, scale, mv, mv_is_nan != 0,
                               undef_nan != 0, root != 0)


def _widen_kernel(src: DPtr, dst: _U64P, count: Int64):
    """dst[t] = the float64 word of the float32 src[t], by integer operations only (Apple's GPU has no float64): the
    exponent rebiased by 1023 - 127 and the mantissa moved up 29 bits; a zero exponent (a zero: the body flushes
    subnormals) keeps its sign only; inf and NaN keep their class and payload."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, _widen_word(bitcast[DType.uint32](src.unsafe_load(t))))


@always_inline
def _widen_word(b: UInt32) -> UInt64:
    var sign = UInt64(b >> 31) << 63
    var e = (b >> 23) & UInt32(0xFF)
    var mant = UInt64(b & UInt32(0x7FFFFF)) << 29
    if e == UInt32(0):
        return sign
    if e == UInt32(0xFF):
        return sign | (UInt64(0x7FF) << 52) | mant
    return sign | (UInt64(e + UInt32(896)) << 52) | mant


def _bool_kernel(dst: DPtr, src: _U8P, count: Int64):
    """dst[t] = 1.0 where the bool byte src[t] is nonzero, else 0.0 (SciPy reads a bool array as such)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        dst.unsafe_store(t, Float32(1.0) if src.unsafe_load(t) != UInt8(0) else Float32(0.0))


@always_inline
def _column_weight(f: Int, x: DPtr, m: Int, y: DPtr, n: Int, k: Int, v: DPtr, given: Bool) -> Float32:
    """SciPy's seuclidean weight of column f: 1 / V[f] given, else 1 / the column's variance over the rows of X then
    Y (ddof 1: the mean an ascending sum over the m + n rows divided by their count, the squared deviations folded by
    fused multiply-adds, divided by m + n - 1)."""
    if given:
        return ftz(identical_div(Float32(1.0), ftz(v.unsafe_load(f))))
    var s = Float32(0)
    for r in range(m):
        s = ftz(s + ftz(x.unsafe_load(r * k + f)))
    for r in range(n):
        s = ftz(s + ftz(y.unsafe_load(r * k + f)))
    var cnt = Float32(m + n)
    var mean = ftz(identical_div(s, cnt))
    var s2 = Float32(0)
    for r in range(m):
        s2 = l2_unexp_core(s2, ftz(x.unsafe_load(r * k + f)), mean)  # the one distance body (audit w530-t3a)
    for r in range(n):
        s2 = l2_unexp_core(s2, ftz(y.unsafe_load(r * k + f)), mean)  # the one distance body (audit w530-t3a)
    var var_f = ftz(identical_div(s2, Float32(m + n - 1)))
    return ftz(identical_div(Float32(1.0), var_f))


def _weight_kernel(dst: DPtr, x: DPtr, m_in: Int64, y: DPtr, n_in: Int64, k_in: Int64, v: DPtr, given: Int32):
    var f = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if f < Int(k_in):
        dst.unsafe_store(f, _column_weight(f, x, Int(m_in), y, Int(n_in), Int(k_in), v, given != 0))


@always_inline
def _argmin_row(i: Int, dist: DPtr, n: Int, idx: _I64P, mins: DPtr, base: Int):
    """numpy's argmin over row i of the block (n values): the first NaN when any (NaN propagates as numpy's), else
    the first smallest under a strict `<` (a tie keeps the lowest index)."""
    var best = dist.unsafe_load(i * n)
    var bi = 0
    if best == best:
        for j in range(1, n):
            var v = dist.unsafe_load(i * n + j)
            if v != v:
                best = v
                bi = j
                break
            if v < best:
                best = v
                bi = j
    idx.unsafe_store(base + i, Int64(bi))
    mins.unsafe_store(base + i, best)


def _argmin_kernel(dist: DPtr, rows: Int64, n: Int64, idx: _I64P, mins: DPtr, base: Int64):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(rows):
        _argmin_row(i, dist, Int(n), idx, mins, Int(base))


# ------------------------------------------------------------------------------------------------ the two columns
def _grid(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB if count > 0 else 1


def _cells_of(pl: _Plan) -> Int:
    """The words of the layout's output."""
    if pl.mode == _MODE_FULL:
        return pl.m * pl.n
    if pl.mode == _MODE_SYM:
        return pl.m * pl.m
    return (pl.m * (pl.m - 1)) // 2


def _dist_ctx() raises -> DeviceContext:
    return process_ctx[DISTANCE_CTX_SLOT]()


def _host_pairs[METRIC: Int, WEIGHTED: Bool](pl: _Plan, dst: Int) raises:
    """The CPU column: every row of the layout a task across the host's cores (`_pair_at` per cell)."""
    var x = DPtr(unsafe_from_address=pl.x)
    var y = DPtr(unsafe_from_address=pl.y)
    var w = DPtr(unsafe_from_address=pl.w)
    var vi = DPtr(unsafe_from_address=pl.vi)
    var o = DPtr(unsafe_from_address=dst)
    var m = pl.m
    var n = pl.n
    var k = pl.k
    var mode = pl.mode
    var p = pl.p
    var scale = pl.scale
    var mv = pl.mv
    var mvn = pl.mv_is_nan
    var und = pl.undef_nan
    var root = pl.root
    var cols = n if mode == _MODE_FULL else m

    def row(i: Int) {imm x, imm y, imm w, imm vi, imm o, imm m, imm n, imm k, imm mode, imm p, imm scale, imm mv,
                     imm mvn, imm und, imm root, imm cols}:
        var j0 = 0 if mode == _MODE_FULL else i
        for j in range(j0, cols):
            _pair_at[METRIC, WEIGHTED](i, j, o, x, y, w, vi, m, n, k, mode, p, scale, mv, mvn, und, root)

    host_parallelize(row, m, m * cols * (k if k > 0 else 1))
    if pl.am_idx != 0:
        # pairwise_distances_argmin(_min): numpy's argmin of every row of the block just written (`dst`)
        var pidx = _I64P(unsafe_from_address=pl.am_idx)
        var pmin = DPtr(unsafe_from_address=pl.am_min)

        def am(i: Int) {imm o, imm n, imm pidx, imm pmin}:
            _argmin_row(i, o, n, pidx, pmin, 0)

        host_parallelize(am, m, m * n)


def _device_pairs[METRIC: Int, WEIGHTED: Bool](pl: _Plan, dst: Int) raises:
    """A GPU column: X (and Y, w, VI) uploaded once, or read where a caller lent them, one kernel launch, the output
    downloaded once into `dst` (left there where `dst` is the RESULT's device memory, `pl.stays`), or into the caller's
    float64 `out` (`pl.out_addr`: `dst` is not read)."""
    var ctx = _dist_ctx()
    var cells = _cells_of(pl)
    var dx = lent_words[DType.float32](ctx, pl.x, pl.m * pl.k, (pl.lent & _ON_X) != 0)
    var full = pl.mode == _MODE_FULL
    var dy = lent_words[DType.float32](ctx, pl.y if full else 0, pl.n * pl.k if full else 0, (pl.lent & _ON_Y) != 0)
    var dw = lent_words[DType.float32](ctx, pl.w, pl.k if pl.w != 0 else 0, (pl.lent & _ON_W) != 0)
    var dvi = lent_words[DType.float32](ctx, pl.vi, pl.k * pl.k if pl.vi != 0 else 0, (pl.lent & _ON_VI) != 0)
    var dout = answer_words[DType.float32](ctx, dst, cells, pl.stays)
    var launch_cells = pl.m * (pl.n if full else pl.m)
    if launch_cells > 0:
        ctx.enqueue_function[_pair_kernel[METRIC, WEIGHTED]](
            dout.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), dw.unsafe_ptr(), dvi.unsafe_ptr(),
            Int64(pl.m), Int64(pl.n), Int64(pl.k), Int32(pl.mode), pl.p, pl.scale, pl.mv,
            Int32(1 if pl.mv_is_nan else 0), Int32(1 if pl.undef_nan else 0), Int32(1 if pl.root else 0),
            grid_dim=_grid(launch_cells), block_dim=_TPB,
        )
    if cells > 0 and pl.out_addr != 0:
        # lane w701b: the caller's float64 `out`, widened on the device and handed over once (was: the float32 distances
        # down, up again, widened, down)
        var wide = ctx.enqueue_create_buffer[DType.uint64](cells)
        ctx.enqueue_function[_widen_kernel](dout.unsafe_ptr(), wide.unsafe_ptr(), Int64(cells), grid_dim=_grid(cells),
                                            block_dim=_TPB)
        land_words[DType.uint64](ctx, wide, pl.out_addr, cells, pl.out_word)
        ctx.synchronize()
        _ = wide^
    else:
        answer_land(ctx, dout, dst, cells, pl.stays, MEMBER_F32)
    ctx.synchronize()
    _ = dx^  # read by the launch: named after the synchronize (AGENTS.md part 6)
    _ = dy^
    _ = dw^
    _ = dvi^
    _ = dout^


def _host_blocks[METRIC: Int, WEIGHTED: Bool](pl: _Plan, block: Int, dsts: List[Int]) raises:
    """The CPU column of the blocked forms (pairwise_distances_argmin(_min), pairwise_distances_chunked): the rows of
    X in blocks of `block` (working_memory), each block's full layout by `_host_pairs` into dsts[b] (the chunked
    form's fields), or, for the argmin (pl.am_idx set), into the one scratch dsts[0] and reduced by numpy's argmin
    per row into the indices and minima at the block's rows."""
    var r0 = 0
    var b = 0
    while r0 < pl.m:  # driver-loop: over the blocks of output rows (working_memory), not over rows
        var rows = block if r0 + block <= pl.m else pl.m - r0
        var sub = pl
        sub.x = pl.x + 4 * r0 * pl.k
        sub.m = rows
        sub.mode = _MODE_FULL
        var dst = dsts[0]
        if pl.am_idx != 0:
            sub.am_idx = pl.am_idx + 8 * r0
            sub.am_min = pl.am_min + 4 * r0
        else:
            dst = dsts[b]
        _host_pairs[METRIC, WEIGHTED](sub, dst)
        r0 += rows
        b += 1


def _device_blocks[METRIC: Int, WEIGHTED: Bool](pl: _Plan, block: Int, dsts: List[Int]) raises:
    """A GPU column of the blocked forms: X, Y, w and VI uploaded ONCE (audit w530-t3a: the blocks used to upload
    them again per block), or read where a caller lent them, then one launch per block of `block` rows of X into ONE
    device buffer every block reuses.
    pairwise_distances_chunked downloads each block into its field dsts[b]; pairwise_distances_argmin(_min) reduces
    each block on the device (`_argmin_row`, one thread per row, at the block's rows) and downloads the indices and
    minima of every row once at the end. Only the distances of one block are ever held on the device. Where the answers
    stay (`pl.stays`), each chunk is written in its own field, and the indices and minima in theirs."""
    var ctx = _dist_ctx()
    var dx = lent_words[DType.float32](ctx, pl.x, pl.m * pl.k, (pl.lent & _ON_X) != 0)
    var dy = lent_words[DType.float32](ctx, pl.y, pl.n * pl.k, (pl.lent & _ON_Y) != 0)
    var dw = lent_words[DType.float32](ctx, pl.w, pl.k if pl.w != 0 else 0, (pl.lent & _ON_W) != 0)
    var dvi = lent_words[DType.float32](ctx, pl.vi, pl.k * pl.k if pl.vi != 0 else 0, (pl.lent & _ON_VI) != 0)
    var am = pl.am_idx != 0
    var in_place = pl.stays and not am
    var cap = (block if block < pl.m else pl.m) * pl.n
    var dout = ctx.enqueue_create_buffer[DType.float32](cap if (cap > 0 and not in_place) else 1)
    var reduced = pl.m if am else 0
    var di = answer_words[DType.int64](ctx, pl.am_idx, reduced, pl.stays)
    var dm = answer_words[DType.float32](ctx, pl.am_min, reduced, pl.stays)
    var r0 = 0
    var b = 0
    while r0 < pl.m:  # driver-loop: over the blocks of output rows (working_memory), not over rows
        var rows = block if r0 + block <= pl.m else pl.m - r0
        var cells = rows * pl.n
        if in_place:
            dout = answer_words[DType.float32](ctx, dsts[b], cells, True)
        if cells > 0:
            ctx.enqueue_function[_pair_kernel[METRIC, WEIGHTED]](
                dout.unsafe_ptr(), dx.unsafe_ptr().unsafe_offset(r0 * pl.k), dy.unsafe_ptr(), dw.unsafe_ptr(), dvi.unsafe_ptr(),
                Int64(rows), Int64(pl.n), Int64(pl.k), Int32(_MODE_FULL), pl.p, pl.scale, pl.mv,
                Int32(1 if pl.mv_is_nan else 0), Int32(1 if pl.undef_nan else 0), Int32(1 if pl.root else 0),
                grid_dim=_grid(cells), block_dim=_TPB,
            )
        if am:
            if rows > 0:
                ctx.enqueue_function[_argmin_kernel](dout.unsafe_ptr(), Int64(rows), Int64(pl.n), di.unsafe_ptr(),
                                                     dm.unsafe_ptr(), Int64(r0), grid_dim=_grid(rows), block_dim=_TPB)
        elif in_place:
            answer_land(ctx, dout, dsts[b], cells, True, MEMBER_F32)  # (its own words: nothing rewrites them)
        elif cells > 0:
            var part = dout.create_sub_buffer[DType.float32](0, cells)
            ctx.enqueue_copy(dst_ptr=DPtr(unsafe_from_address=dsts[b]), src_buf=part)
            ctx.synchronize()  # the next block's launch rewrites dout: this block's words are home first
            _ = part^
        r0 += rows
        b += 1
    answer_land(ctx, di, pl.am_idx, reduced, pl.stays, MEMBER_I64)
    answer_land(ctx, dm, pl.am_min, reduced, pl.stays, MEMBER_F32)
    ctx.synchronize()
    _ = dx^  # read by the launches: named after the synchronize (AGENTS.md part 6)
    _ = dy^
    _ = dw^
    _ = dvi^
    _ = dout^
    _ = di^
    _ = dm^


def _pairs_of[DEVICE: Bool, METRIC: Int, WEIGHTED: Bool](pl: _Plan, dst: Int, block: Int, dsts: List[Int]) raises:
    """One layout into `dst` (block 0), or the blocked forms over dsts (block > 0), on this column."""
    comptime if DEVICE:
        if block > 0:
            _device_blocks[METRIC, WEIGHTED](pl, block, dsts)
        else:
            _device_pairs[METRIC, WEIGHTED](pl, dst)
    else:
        if block > 0:
            _host_blocks[METRIC, WEIGHTED](pl, block, dsts)
        else:
            _host_pairs[METRIC, WEIGHTED](pl, dst)


def _pairs_w[DEVICE: Bool, METRIC: Int](pl: _Plan, dst: Int, block: Int, dsts: List[Int]) raises:
    """A metric that takes SciPy's weights: the weighted instance only when the caller gave w."""
    if pl.w != 0:
        _pairs_of[DEVICE, METRIC, True](pl, dst, block, dsts)
    else:
        _pairs_of[DEVICE, METRIC, False](pl, dst, block, dsts)


def _run_pairs[DEVICE: Bool](metric: Int, pl: _Plan, dst: Int, block: Int, dsts: List[Int]) raises:
    """The metric's compile-time instance, chosen once per call (one kernel per metric: AGENTS.md part 6)."""
    if metric == PD_EUCLIDEAN:
        _pairs_w[DEVICE, PD_EUCLIDEAN](pl, dst, block, dsts)
    elif metric == PD_SQEUCLIDEAN:
        _pairs_w[DEVICE, PD_SQEUCLIDEAN](pl, dst, block, dsts)
    elif metric == PD_CITYBLOCK:
        _pairs_w[DEVICE, PD_CITYBLOCK](pl, dst, block, dsts)
    elif metric == PD_CHEBYSHEV:
        _pairs_w[DEVICE, PD_CHEBYSHEV](pl, dst, block, dsts)
    elif metric == PD_MINKOWSKI:
        _pairs_w[DEVICE, PD_MINKOWSKI](pl, dst, block, dsts)
    elif metric == PD_COSINE:
        _pairs_w[DEVICE, PD_COSINE](pl, dst, block, dsts)
    elif metric == PD_CORRELATION:
        _pairs_w[DEVICE, PD_CORRELATION](pl, dst, block, dsts)
    elif metric == PD_CANBERRA:
        _pairs_w[DEVICE, PD_CANBERRA](pl, dst, block, dsts)
    elif metric == PD_BRAYCURTIS:
        _pairs_w[DEVICE, PD_BRAYCURTIS](pl, dst, block, dsts)
    elif metric == PD_JENSENSHANNON:
        _pairs_of[DEVICE, PD_JENSENSHANNON, False](pl, dst, block, dsts)
    elif metric == PD_SEUCLIDEAN:
        _pairs_of[DEVICE, PD_SEUCLIDEAN, False](pl, dst, block, dsts)
    elif metric == PD_MAHALANOBIS:
        _pairs_of[DEVICE, PD_MAHALANOBIS, False](pl, dst, block, dsts)
    elif metric == PD_HAMMING:
        _pairs_w[DEVICE, PD_HAMMING](pl, dst, block, dsts)
    elif metric == PD_JACCARD:
        _pairs_w[DEVICE, PD_JACCARD](pl, dst, block, dsts)
    elif metric == PD_DICE:
        _pairs_w[DEVICE, PD_DICE](pl, dst, block, dsts)
    elif metric == PD_ROGERSTANIMOTO:
        _pairs_w[DEVICE, PD_ROGERSTANIMOTO](pl, dst, block, dsts)
    elif metric == PD_RUSSELLRAO:
        _pairs_w[DEVICE, PD_RUSSELLRAO](pl, dst, block, dsts)
    elif metric == PD_SOKALSNEATH:
        _pairs_w[DEVICE, PD_SOKALSNEATH](pl, dst, block, dsts)
    elif metric == PD_YULE:
        _pairs_w[DEVICE, PD_YULE](pl, dst, block, dsts)
    elif metric == PD_HAVERSINE:
        _pairs_of[DEVICE, PD_HAVERSINE, False](pl, dst, block, dsts)
    elif metric == PD_NAN_EUCLIDEAN:
        _pairs_of[DEVICE, PD_NAN_EUCLIDEAN, False](pl, dst, block, dsts)
    else:
        raise Error("RuntimeError: mojolearn distance entry: unknown metric code " + String(metric))


def _seuclidean_weights[DEVICE: Bool](x: Int, m: Int, y: Int, n: Int, k: Int, v: Int, mut held: _Held,
                                      mut lent: Int) raises -> Int:
    """The address of SciPy's seuclidean weights 1 / V (k words, in `held`): V given, or the variance of each column over
    the rows of X then Y. A GPU column computes them on the device (one thread per column) and leaves them there (`lent`
    gains _ON_W), queued before the run that reads them: they used to come down and go up again."""
    comptime if DEVICE:
        var ctx = _dist_ctx()
        var dx = lent_words[DType.float32](ctx, x, m * k, (lent & _ON_X) != 0)
        var dy = lent_words[DType.float32](ctx, y, n * k, (lent & _ON_Y) != 0)
        var dv = lent_words[DType.float32](ctx, v, k if v != 0 else 0, (lent & _ON_V) != 0)
        var dw = ctx.enqueue_create_buffer[DType.float32](k if k > 0 else 1)
        ctx.enqueue_function[_weight_kernel](
            dw.unsafe_ptr(), dx.unsafe_ptr(), Int64(m), dy.unsafe_ptr(), Int64(n), Int64(k), dv.unsafe_ptr(),
            Int32(1 if v != 0 else 0), grid_dim=_grid(k), block_dim=_TPB,
        )
        var address = Int(dw.unsafe_ptr())
        # the launch above is waited for by the run: its buffers are held to there
        held.there.append(dx^)
        held.there.append(dy^)
        held.there.append(dv^)
        held.there.append(dw^)
        lent |= _ON_W
        return address
    else:
        held.w = List[Float32](length=k if k > 0 else 1, fill=Float32(0))
        var hp = Int(held.w.unsafe_ptr())
        var px = DPtr(unsafe_from_address=x)
        var py = DPtr(unsafe_from_address=y)
        var pv = DPtr(unsafe_from_address=v)
        var po = DPtr(unsafe_from_address=hp)
        var given = v != 0

        def col(f: Int) {imm px, imm py, imm pv, imm po, imm m, imm n, imm k, imm given}:
            po.unsafe_store(f, _column_weight(f, px, m, py, n, k, pv, given))

        host_parallelize(col, k, k * (m + n))
        return hp


def _stacked_there(x: Int, m: Int, y: Int, n: Int, k: Int, lent: Int) raises -> Int:
    """`_scipy_vi`'s stacked rows for arrays of which one is lent on the device: a slot of the resident store the covariance
    program reads its X from, each array brought to it there (a lent one device to device). The slot's id."""
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var rows = m + n
    var id = store[].create(ctx, rows * k)
    var words = lent_words[DType.float32](ctx, Int(store[].ptr(id, rows * k)), rows * k, True)
    var dx = lent_words[DType.float32](ctx, x, m * k, (lent & _ON_X) != 0)
    var dy = lent_words[DType.float32](ctx, y, n * k, (lent & _ON_Y) != 0)
    if m * k > 0:
        ctx.enqueue_copy(dst_buf=words.create_sub_buffer[DType.float32](0, m * k), src_buf=dx)
    if n * k > 0:
        ctx.enqueue_copy(dst_buf=words.create_sub_buffer[DType.float32](m * k, n * k), src_buf=dy)
    ctx.synchronize()
    _ = dx^  # read by the copies: named after the wait
    _ = dy^
    _ = words^
    return id


def _scipy_vi[DEVICE: Bool](x: Int, m: Int, y: Int, n: Int, k: Int, lent: Int, mut held: List[Float32]) raises -> Float32:
    """SciPy's default VI (`inv(cov(vstack([XA, XB]).T)).T`, the covariance with ddof 1): the precision of the
    maximum-likelihood covariance of the stacked rows, computed by the covariance family's own program on this
    column (covariance/run.mojo `cov_fit_run`, EmpiricalCovariance's precision_: one body), into `held`; returns the
    factor (rows - 1) / rows that turns it into SciPy's VI, applied to the quadratic form before its root. The k x k
    precision is a parameter of the call: the program answers it on the host, as every fit's is."""
    var rows = m + n
    comptime if DEVICE:
        if lent != 0:
            var id = _stacked_there(x, m, y, n, k, lent)
            var none = 0
            try:
                var made = cov_fit_run(cov_fn_plan[DEVICE](), ClsBorrowed(fold_x_word(id), rows * k, 0, 0, 0, 0), rows, k,
                                       COV_KIND_EMPIRICAL, False, 0.0, True, -1, none)
                held = made.precision.copy()
            finally:
                X_PREP_STORE.get_or_create_ptr()[].free(x_prep_ctx(), id)
            return ftz(identical_div(Float32(rows - 1), Float32(rows)))
    var stacked = List[Float32](length=rows * k if rows * k > 0 else 1, fill=Float32(0))
    if m * k > 0:
        unsafe_memcpy(dest=stacked.unsafe_ptr(), src=DPtr(unsafe_from_address=x), count=m * k)
    if n * k > 0:
        unsafe_memcpy(dest=stacked.unsafe_ptr().unsafe_offset(m * k), src=DPtr(unsafe_from_address=y), count=n * k)
    var kept = 0
    var fitted = cov_fit_run(cov_fn_plan[DEVICE](), ClsBorrowed(Int(stacked.unsafe_ptr()), rows * k, 0, 0, 0, 0),
                             rows, k, COV_KIND_EMPIRICAL, False, 0.0, True, -1, kept)
    _ = len(stacked)  # read by the run: named after it (AGENTS.md part 6)
    held = fitted.precision.copy()
    return ftz(identical_div(Float32(rows - 1), Float32(rows)))


def _widen_out(src: Int, out_addr: Int, count: Int):
    """The CPU column: the float32 distances at `src` written as float64 into the caller's `out` (SciPy's dtype), the
    words `_widen_kernel` writes on a GPU column (`_device_pairs`)."""
    if count <= 0:
        return
    var ps = DPtr(unsafe_from_address=src)
    var pd = _U64P(unsafe_from_address=out_addr)

    def one(t: Int) {imm ps, imm pd}:
        pd.unsafe_store(t, _widen_word(bitcast[DType.uint32](ps.unsafe_load(t))))

    host_parallelize(one, count, count)


def _float_rows[DEVICE: Bool](addr: Int, dtype: Int, count: Int, mut held: List[Float32]) raises -> Int:
    """The address of `count` float32 words for an input lent in `dtype`: as given when float32; a BOOL array (one
    byte an element) read as 1.0 / 0.0 into `held`, on this column."""
    if dtype != MEMBER_BOOL or addr == 0:
        return addr
    held = List[Float32](length=count if count > 0 else 1, fill=Float32(0))
    var hp = Int(held.unsafe_ptr())
    if count <= 0:
        return hp
    comptime if DEVICE:
        var ctx = _dist_ctx()
        var db = ctx.enqueue_create_buffer[DType.uint8](count)
        ctx.enqueue_copy(dst_buf=db, src_ptr=_U8P(unsafe_from_address=addr))
        var df = ctx.enqueue_create_buffer[DType.float32](count)
        ctx.enqueue_function[_bool_kernel](df.unsafe_ptr(), db.unsafe_ptr(), Int64(count),
                                           grid_dim=_grid(count), block_dim=_TPB)
        ctx.enqueue_copy(dst_ptr=DPtr(unsafe_from_address=hp), src_buf=df)
        ctx.synchronize()
        _ = db^
        _ = df^
    else:
        var pb = _U8P(unsafe_from_address=addr)
        var pf = DPtr(unsafe_from_address=hp)

        def one(t: Int) {imm pb, imm pf}:
            pf.unsafe_store(t, Float32(1.0) if pb.unsafe_load(t) != UInt8(0) else Float32(0.0))

        host_parallelize(one, count, count)
    return hp


# ------------------------------------------------------------------------------------------------ admission
def _finite_words(infinite: Bool, nan: Bool, mode: Int, name: String) raises:
    """`_finite_check`'s refusals of what a pass over an input found."""
    if infinite:
        raise Error("ValueError: Input " + name + " contains infinity or a value too large for dtype('float32').")
    if mode == 1 and nan:
        raise Error("ValueError: Input " + name + " contains NaN.")


def _finite_check[DEVICE: Bool](addr: Int, count: Int, mode: Int, name: String, dtype_word: Int) raises:
    """scikit-learn's ensure_all_finite on an input (mode 1 True: no NaN, no infinity; 2 'allow-nan': no infinity),
    in its words. One parallel pass over the words (the admission's own pass, as every function's finite test); of an array
    lent on the device (`dtype_word`), one launch there."""
    if mode == 0 or addr == 0 or count <= 0:
        return
    comptime if DEVICE:
        if on_device(dtype_word):
            var marks = lent_marks(_dist_ctx(), addr, count)
            _finite_words((marks & LENT_INFINITE) != 0, (marks & LENT_NAN) != 0, mode, name)
            return
    var px = DPtr(unsafe_from_address=addr)
    var chunk = 65536
    var tasks = (count + chunk - 1) // chunk
    var flags = List[Int32](length=tasks * 2, fill=Int32(0))
    var pf = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(c: Int) {imm px, imm pf, imm count, imm chunk}:
        var lo = c * chunk
        var hi = min(count, lo + chunk)
        for t in range(lo, hi):
            var v = px.unsafe_load(t)
            if v != v:
                pf.unsafe_store(2 * c, Int32(1))
            elif v - v != v - v:
                pf.unsafe_store(2 * c + 1, Int32(1))

    host_parallelize(scan, tasks, count)
    var nan = False
    var infinite = False
    for c in range(tasks):  # driver-loop: over the scan's tasks (one per 65536 words), not over elements
        nan = nan or flags[2 * c] != 0
        infinite = infinite or flags[2 * c + 1] != 0
    _finite_words(infinite, nan, mode, name)


def _metric_kwargs_p(a: _I, q: _I, mut p: Float32, mut given: Bool, who: String) raises:
    """pairwise_distances_argmin's metric_kwargs (a dict lent with its text keys, S-DICT): `p` (Minkowski's) is read;
    any other key is refused in words (the metric's arrays w, V and VI are this function's own keyword arguments,
    addresses 2-4, admitted by `_prepare` as pairwise_distances' are)."""
    var count = q[unsafe_offset=_I_KW_COUNT]
    if count <= 0 or a[unsafe_offset=_A_KW_VALUES] == 0:
        return
    var values = _F64P(unsafe_from_address=a[unsafe_offset=_A_KW_VALUES])
    var nbytes = q[unsafe_offset=_I_KW_BYTES]
    var keys = String("")
    if a[unsafe_offset=_A_KW_KEYS] != 0 and nbytes > 0:
        var kp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_KW_KEYS])
        for b in range(nbytes):  # driver-loop: over the key text's bytes (a parameter, not data)
            keys += chr(Int(kp[unsafe_offset=b]))
    var parts = keys.split(chr(31))
    for kk in range(count):  # driver-loop: over the dict's keys
        var name = String(parts[kk]) if kk < len(parts) else String("")
        if name == "p":
            p = Float32(values[unsafe_offset=kk])
            given = True
        else:
            # scikit-learn's words first (its DistanceMetric's __init__ refuses the key), then what is taken here
            raise Error("TypeError: __init__() got an unexpected keyword argument '" + name + "' (" + who
                        + ": metric_kwargs takes the number 'p'; the metric's arrays are keyword arguments of this "
                        + "function: w=, V=, VI=)")


def _metric_values[qo: MutOrigin, fo: MutOrigin, //](
    metric: Int, k: Int, mut pl: _Plan, f: MutPointer[Float64, fo], q: MutPointer[Int, qo], scipy_fn: Bool, who: String
) raises -> Int:
    """The metric's values decided once: Minkowski's p (refused outside the finite positive normals, SciPy's 'p must
    be greater than 0'; p = inf runs Chebyshev, the limit SciPy's norm takes), haversine's two columns. Returns the
    metric code that runs."""
    var run = metric
    if metric == PD_MINKOWSKI:
        var p = Float32(2.0)
        if q[unsafe_offset=_I_PGIVEN] != 0:
            p = Float32(f[unsafe_offset=_F_P])
        if not (p > Float32(0)):
            raise Error("ValueError: p must be greater than 0")
        if p == bitcast[DType.float32](UInt32(0x7F800000)):
            run = PD_CHEBYSHEV
        elif p < Float32(1.1754943508222875e-38):
            raise Error("ValueError: " + who + ": p = " + String(p) + " is subnormal in float32; the flush policy "
                        + "differs by device, so it cannot be one arithmetic: pass a larger p")
        pl.p = p
    elif q[unsafe_offset=_I_PGIVEN] != 0:
        # (lane w848) metric='euclidean' with p=3 answered the euclidean distances and dropped the 3; the reference's
        # metric functions refuse the keyword, as w, V and VI of another metric are refused in `_prepare`
        raise Error("TypeError: " + who + ": p is the minkowski metric's; metric '" + pd_metric_name(metric)
                    + "' takes none")
    if metric == PD_HAVERSINE and k != 2:
        raise Error("ValueError: Haversine distance only valid in 2 dimensions")
    return run


def _prepare[ao: MutOrigin, qo: MutOrigin, fo: MutOrigin, //, DEVICE: Bool](
    op: Int, a: MutPointer[Int, ao], q: MutPointer[Int, qo], f: MutPointer[Float64, fo], mut pl: _Plan,
    mut held: _Held, who: String,
) raises -> Int:
    """Admission and the data-derived values of ops 0, 1, 3-11: returns the metric code that runs; fills `pl`, and `held`
    with what the run reads beside the caller's arrays. The
    request's words are the caller's, or a list a function here made (its pointer keeps the list alive)."""
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    var has_y = a[unsafe_offset=_A_Y] != 0
    var n = q[unsafe_offset=_I_N] if has_y else 0
    var scipy_fn = op == DISTANCE_FN_CDIST or op == DISTANCE_FN_PDIST
    var metric = q[unsafe_offset=_I_METRIC]
    if op == DISTANCE_FN_EUCLIDEAN:
        metric = PD_SQEUCLIDEAN if q[unsafe_offset=_I_SQUARED] != 0 else PD_EUCLIDEAN
    elif op == DISTANCE_FN_MANHATTAN:
        metric = PD_CITYBLOCK
    elif op == DISTANCE_FN_COSINE:
        metric = PD_COSINE
    elif op == DISTANCE_FN_HAVERSINE:
        metric = PD_HAVERSINE
    elif op == DISTANCE_FN_NAN_EUCLIDEAN:
        metric = PD_NAN_EUCLIDEAN
    if metric < 0 or metric >= PD_METRIC_COUNT:
        raise Error("RuntimeError: mojolearn distance entry: unknown metric code " + String(metric))
    if has_y and q[unsafe_offset=_I_E] != k:
        if scipy_fn:
            raise Error("ValueError: XA and XB must have the same number of columns (i.e. feature dimension.)")
        raise Error("ValueError: Incompatible dimension for X and Y matrices: X.shape[1] == " + String(k)
                    + " while Y.shape[1] == " + String(q[unsafe_offset=_I_E]))
    # scikit-learn's finiteness (its own metrics and the ones it hands to SciPy alike); nan_euclidean allows NaN
    if not scipy_fn:
        var fin = q[unsafe_offset=_I_FINITE]
        if metric == PD_NAN_EUCLIDEAN or op == DISTANCE_FN_NAN_EUCLIDEAN:
            fin = 2 if fin != 0 else 0
        if q[unsafe_offset=_I_XDTYPE] != MEMBER_BOOL:
            _finite_check[DEVICE](a[unsafe_offset=_A_X], m * k, fin, "X", q[unsafe_offset=_I_XDTYPE])
        if has_y and q[unsafe_offset=_I_YDTYPE] != MEMBER_BOOL:
            _finite_check[DEVICE](a[unsafe_offset=_A_Y], n * k, fin, "Y", q[unsafe_offset=_I_YDTYPE])
    var x = _float_rows[DEVICE](a[unsafe_offset=_A_X], q[unsafe_offset=_I_XDTYPE], m * k, held.x)
    var y = _float_rows[DEVICE](a[unsafe_offset=_A_Y], q[unsafe_offset=_I_YDTYPE], n * k, held.y) if has_y else 0
    comptime if DEVICE:
        # lane w891: which arrays a caller lent on the device (once per call; float32, the dtype the schema lends)
        pl.lent = ((_ON_X if on_device(q[unsafe_offset=_I_XDTYPE]) else 0) | (_ON_Y if has_y and on_device(q[unsafe_offset=_I_YDTYPE]) else 0)
                   | (_ON_W if on_device(q[unsafe_offset=_I_W_DTYPE]) else 0) | (_ON_V if on_device(q[unsafe_offset=_I_V_DTYPE]) else 0)
                   | (_ON_VI if on_device(q[unsafe_offset=_I_VI_DTYPE]) else 0))
        pl.stays = pl.lent != 0
    pl.x = x
    pl.y = y if has_y else x
    pl.m = m
    pl.n = n if has_y else m
    pl.k = k
    pl.scale = Float32(1.0)
    pl.mv = Float32(f[unsafe_offset=_F_MV]) if (op == DISTANCE_FN_NAN_EUCLIDEAN and q[unsafe_offset=_I_MVGIVEN] != 0) else pd_nan()
    pl.mv_is_nan = pl.mv != pl.mv
    # scikit-learn's own cosine_distances (and pairwise_distances' 'cosine', which is it) give a zero row distance 1;
    # SciPy's metrics answer NaN for their undefined cases
    pl.undef_nan = not (metric == PD_COSINE and not scipy_fn)
    # `squared` is nan_euclidean_distances' own; metric='nan_euclidean' of the other functions is its default, the root
    pl.root = metric == PD_NAN_EUCLIDEAN and (op != DISTANCE_FN_NAN_EUCLIDEAN or q[unsafe_offset=_I_SQUARED] == 0)
    var w = a[unsafe_offset=_A_W]
    if w != 0 and not pd_metric_takes_weights(metric):
        raise Error("TypeError: " + who + ": metric '" + pd_metric_name(metric) + "' takes no weights w")
    if (pl.lent & _ON_W) != 0:
        comptime if DEVICE:
            if (lent_marks(_dist_ctx(), w, k) & LENT_NEGATIVE) != 0:
                raise Error("ValueError: Input weights should be all non-negative")
    elif w != 0:
        # SciPy's _validate_weights: the k weights (a parameter vector, read once at admission)
        var pw = DPtr(unsafe_from_address=w)
        for t in range(k):  # driver-loop: over the weight vector's k words (a parameter of the call, not data rows)
            if pw.unsafe_load(t) < Float32(0):
                raise Error("ValueError: Input weights should be all non-negative")
    pl.w = w
    pl.vi = 0
    var run = _metric_values(metric, k, pl, f, q, scipy_fn, who)
    var y_given = has_y and not scipy_fn  # scikit-learn derives V / VI from X alone, and only when Y is None
    if metric == PD_SEUCLIDEAN:
        if a[unsafe_offset=_A_V] == 0 and y_given:
            raise Error("ValueError: The 'V' parameter is required for the seuclidean metric when Y is passed.")
        pl.w = _seuclidean_weights[DEVICE](x, m, y if (has_y and scipy_fn) else 0, n if (has_y and scipy_fn) else 0, k,
                                           a[unsafe_offset=_A_V], held, pl.lent)
    elif a[unsafe_offset=_A_V] != 0:
        raise Error("TypeError: " + who + ": V is the seuclidean metric's; metric '" + pd_metric_name(metric)
                    + "' takes none")
    if metric == PD_MAHALANOBIS:
        if a[unsafe_offset=_A_VI] != 0:
            pl.vi = a[unsafe_offset=_A_VI]
        else:
            if y_given:
                raise Error("ValueError: The 'VI' parameter is required for the mahalanobis metric when Y is passed.")
            var rows = m + (n if (has_y and scipy_fn) else 0)
            if rows <= k:
                raise Error("ValueError: The number of observations (" + String(rows) + ") is too small; the "
                            + "covariance matrix is singular. For observations with " + String(k) + " dimensions, "
                            + "at least " + String(k + 1) + " observations are required.")
            pl.scale = _scipy_vi[DEVICE](x, m, y if (has_y and scipy_fn) else 0, n if (has_y and scipy_fn) else 0, k,
                                         pl.lent & (_ON_X | _ON_Y), held.vi)
            pl.vi = Int(held.vi.unsafe_ptr())
    elif a[unsafe_offset=_A_VI] != 0:
        raise Error("TypeError: " + who + ": VI is the mahalanobis metric's; metric '" + pd_metric_name(metric)
                    + "' takes none")
    return run


# ------------------------------------------------------------------------------------------------ the operations
def _f32_field(var name: String, rank: Int, rows: Int, cols: Int) -> ResultArray:
    """A float32 RESULT field whose words the caller writes (every word is written by the computation)."""
    var count = rows * (cols if rank == 2 else 1)
    var data = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    return ResultArray(name^, MEMBER_F32, rank, rows, cols, data^)


def _out_name(op: Int) -> String:
    """The operation's answer field, by the name its schema output carries (core/schema/functions/spatial.json,
    metrics_pairwise.json and metrics_pairwise_named.json: the reference's own return names, SciPy's Y, scikit-learn's
    D, distance, kernel, similarities, K, distances), which every adapter reads the answer by. Lane w612: the entry
    named every matrix 'distances', 'K' or 'X', so the C replay's 47 judged cases of cdist, pdist, squareform,
    pairwise_distances, haversine_distances and the named kernels found no field. Once per call."""
    if op == DISTANCE_FN_CDIST or op == DISTANCE_FN_PDIST or op == DISTANCE_FN_SQUAREFORM:
        return String("Y")
    if op == DISTANCE_FN_PAIRWISE:
        return String("D")
    if op == DISTANCE_FN_HAVERSINE:
        return String("distance")
    if op == DISTANCE_FN_PAIRWISE_KERNELS:
        return String("K")
    if op == DISTANCE_FN_COSINE_SIMILARITY:
        return String("similarities")
    if op >= DISTANCE_FN_LINEAR_KERNEL and op <= DISTANCE_FN_CHI2_KERNEL:
        return String("kernel")
    return String("distances")


def _out_check(q: _I, count: Int, rank: Int, rows: Int, cols: Int) raises:
    """SciPy's `_prepare_out_argument`: out has the result's shape (its dtype, float64, the schema admits)."""
    var ok = q[unsafe_offset=_I_ORANK] == rank and q[unsafe_offset=_I_OEXT] == rows and (rank == 1 or q[unsafe_offset=_I_OEXT + 1] == cols)
    if not ok:
        raise Error("ValueError: Output array has incorrect shape.")


def _distances[DEVICE: Bool](op: Int, a: _I, q: _I, f: _F64P, who: String) raises -> Int:
    """cdist, pdist, pairwise_distances and the scikit-learn named forms: one layout of one metric."""
    var pl = _Plan(_MODE_FULL)
    var held = _Held()
    if op == DISTANCE_FN_PAIRWISE and q[unsafe_offset=_I_METRIC] == PD_PRECOMPUTED:
        return _precomputed[DEVICE](a, q)
    var metric = _prepare[DEVICE](op, a, q, f, pl, held, who)
    var has_y = a[unsafe_offset=_A_Y] != 0
    var rank = 2
    var rows = pl.m
    var cols = pl.n
    if op == DISTANCE_FN_PDIST:
        pl.mode = _MODE_COND
        rank = 1
        rows = (pl.m * (pl.m - 1)) // 2
        cols = 0
    elif op != DISTANCE_FN_CDIST and not has_y:
        # scikit-learn's X with itself: squareform(pdist(X)) for the metrics it hands to SciPy, and the diagonal set
        # to 0 by its own euclidean / cosine / nan_euclidean (manhattan and haversine give 0 there by definition)
        pl.mode = _MODE_SYM
    var count = rows * (cols if rank == 2 else 1)
    if a[unsafe_offset=_A_OUT] != 0:
        _out_check(q, count, rank, rows, cols)
        pl.stays = False  # (the answer goes to the caller's `out`)
        comptime if DEVICE:
            pl.out_addr = a[unsafe_offset=_A_OUT]
            pl.out_word = q[unsafe_offset=_I_OUT_DTYPE]
            _run_pairs[DEVICE](metric, pl, 0, 0, List[Int]())
        else:
            var narrow = List[Float32](unsafe_uninit_length=max(count, 1))  # (every word is written by the run)
            _run_pairs[DEVICE](metric, pl, Int(narrow.unsafe_ptr()), 0, List[Int]())
            _widen_out(Int(narrow.unsafe_ptr()), a[unsafe_offset=_A_OUT], count)
            _ = len(narrow)
        held.keep()  # read by the run (AGENTS.md part 6: named after the last use)
        return 0
    var fields = List[ResultArray]()
    comptime if DEVICE:
        if pl.stays and count > 0:
            # lane w891: an array was lent on the device, so the distances stay there: the run's one launch writes the field
            var answer = DeviceAnswer(_dist_ctx(), 4 * count)
            _run_pairs[DEVICE](metric, pl, answer.address, 0, List[Int]())
            held.keep()
            fields.append(answer.field(_out_name(op), MEMBER_F32, _shape_of(rank, rows, cols)))
            return result_mint(-1, fields^)
        pl.stays = False  # (no distance: an empty host field)
    var field = _f32_field(_out_name(op), rank, rows, cols)
    _run_pairs[DEVICE](metric, pl, Int(field.data.unsafe_ptr()), 0, List[Int]())
    held.keep()  # read by the run (AGENTS.md part 6: named after the last use)
    fields.append(field^)
    return result_mint(-1, fields^)


def _shape_of(rank: Int, rows: Int, cols: Int) -> List[Int]:
    """The extents of a vector or a matrix."""
    var shape = List[Int](length=1, fill=rows)
    if rank == 2:
        shape.append(cols)
    return shape^


def distance_condensed[DEVICE: Bool](x: Int, m: Int, k: Int, metric: Int, dst: Int, lent: Bool) raises:
    """pdist(X, metric) of the m x k float32 rows at `x` into the m (m - 1) / 2 float32 words at `dst`, the metric's
    values pdist's defaults (p 2, V and VI of the rows): the run of pdist without its request and result, for
    cluster.hierarchy (spatial/seam_condensed.mojo; lane w780). `lent` (lane w1011): the rows and the distances are device
    memory of the session's queue, so the run reads and writes there (`_prepare` marks the rows lent, and the distances of
    a run that was lent its rows stay). Once per call."""
    var a = List[Int](length=DISTANCE_FN_ADDRESSES, fill=0)
    var q = List[Int](length=DISTANCE_FN_INTS, fill=0)
    var f = List[Float64](length=DISTANCE_FN_FLOATS, fill=0.0)
    a[_A_X] = x
    q[_I_M] = m
    q[_I_D] = k
    q[_I_METRIC] = metric
    q[_I_XDTYPE] = MEMBER_F32 | (DEVICE_ARRAY_BIT if lent else 0)
    var pl = _Plan(_MODE_COND)
    var held = _Held()
    var run = _prepare[DEVICE](DISTANCE_FN_PDIST, a.unsafe_ptr(), q.unsafe_ptr(), f.unsafe_ptr(), pl, held, "pdist")
    _run_pairs[DEVICE](run, pl, dst, 0, List[Int]())
    held.keep()  # read by the run through their addresses: named after it


def _ask_values(ask: PairwiseAsk, k: Int) raises -> List[Float32]:
    """The values of metric_params (`w`, `V` or `VI`, by the form) in float32, one a feature or k x k; their count and their
    range refused in the words of the functions' own rows. Once per call, over the metric's own values."""
    var expected = k * k if ask.form == MSPACE_FORM_VI else k
    if len(ask.values) != expected:
        if ask.form == MSPACE_FORM_W:
            raise Error("ValueError: Weights must have same size as input vector. " + String(len(ask.values)) + " vs. "
                        + String(k))
        if ask.form == MSPACE_FORM_V:
            raise Error("ValueError: Variance vector V must be of the same dimension as the vectors on which the "
                        + "distances are computed.")
        raise Error("ValueError: VI must be an n by n array for n features, got " + String(ask.size) + ", expected "
                    + String(k))
    var values = List[Float32](capacity=expected)
    for t in range(expected):  # small-loop(the metric's own values, once per call)
        var v = Float32(ask.values[t])
        if v - v != Float32(0):
            raise Error("ValueError: metric_params holds " + String(ask.values[t]) + ", which float32 cannot hold")
        values.append(v)
    return values^


def distance_rows[DEVICE: Bool](x: Int, m: Int, k: Int, first: Int, rows: Int, ask: PairwiseAsk, dst: Int,
                                others: Int = 0, n_others: Int = 0) raises:
    """Rows first .. first + rows - 1 of pairwise_distances(X, metric, **metric_params) of the m x k float32 rows at `x`, as
    rows x m float32 words at `dst` (lane w1050): the run of pairwise_distances without its request and result, for the
    estimators that take any of its metrics (spatial/seam_pairwise.mojo). All the rows are that function's symmetric layout;
    a part of them its full one, each cell the same distance. `x` and `dst` are host addresses or, on a GPU column,
    hand-off words of slots, read and written where they lie. A variance or a matrix left out is X's own, of all its rows.
    X with a NaN or an infinity is refused, and so is a pair without a finite distance (correlation of a constant row): no
    fit can use one; asked with THE MISSING WORD (core/pairwise_ask.mojo), X is tested as pairwise_distances tests it and
    such a pair is answered NaN. X is tested by the block of row 0, which a caller that asks by blocks asks first.

    With `others` (an address word as `x`) the distances are pairwise_distances(X, Y): of the m rows at `x` to the
    `n_others` rows there, m x n_others words; first 0 and rows m. The V and VI of the metrics that need one must be given."""
    var a = List[Int](length=DISTANCE_FN_ADDRESSES, fill=0)
    var q = List[Int](length=DISTANCE_FN_INTS, fill=0)
    var f = List[Float64](length=DISTANCE_FN_FLOATS, fill=0.0)
    var cells = rows * (m if others == 0 else n_others)
    var at = dst
    a[_A_X] = x
    q[_I_XDTYPE] = MEMBER_F32
    if others != 0:
        a[_A_Y] = others
        q[_I_YDTYPE] = MEMBER_F32
        q[_I_N] = n_others
        q[_I_E] = k
    comptime if DEVICE:
        if is_lent_word(others):
            a[_A_Y] = lent_address(others, n_others * k)
            q[_I_YDTYPE] = MEMBER_F32 | DEVICE_ARRAY_BIT
        if is_lent_word(x):
            a[_A_X] = lent_address(x, m * k)
            q[_I_XDTYPE] = MEMBER_F32 | DEVICE_ARRAY_BIT
        if is_lent_word(dst):
            at = lent_address(dst, cells)
    q[_I_M] = m
    q[_I_D] = k
    q[_I_METRIC] = ask.code
    q[_I_FINITE] = 1 if first == 0 else 0
    if ask.p != 0.0 and ask.code == PD_MINKOWSKI:
        q[_I_PGIVEN] = 1
        f[_F_P] = ask.p
    var values = List[Float32]()
    if ask.form != MSPACE_FORM_NONE:
        values = _ask_values(ask, k)
        a[_A_W if ask.form == MSPACE_FORM_W else (_A_V if ask.form == MSPACE_FORM_V else _A_VI)] = Int(values.unsafe_ptr())
    if ask.code == PD_NAN_EUCLIDEAN and ask.missing == 0 and first == 0:
        # (`_prepare` lets this metric's NaN through; an estimator that validates X itself refuses one whatever the metric)
        _finite_check[DEVICE](a[_A_X], m * k, 1, "X", q[_I_XDTYPE])
        _finite_check[DEVICE](a[_A_Y], n_others * k, 1, "Y", q[_I_YDTYPE])
    var pl = _Plan(_MODE_SYM)
    var held = _Held()
    var run = _prepare[DEVICE](DISTANCE_FN_PAIRWISE, a.unsafe_ptr(), q.unsafe_ptr(), f.unsafe_ptr(), pl, held,
                               "pairwise_distances")
    if others != 0:
        pl.mode = _MODE_FULL
    elif rows != m:
        pl.mode = _MODE_FULL
        pl.x = pl.y + 4 * first * k
        pl.m = rows
        if (pl.lent & _ON_X) != 0:
            pl.lent |= _ON_Y
    pl.stays = is_lent_word(dst)
    _run_pairs[DEVICE](run, pl, at, 0, List[Int]())
    held.keep()  # read by the run through their addresses: named after it
    _ = len(values)
    if ask.missing != 0:
        return
    var finite = True
    comptime if DEVICE:
        if pl.stays:
            finite = (lent_marks(_dist_ctx(), at, cells) & (LENT_NAN | LENT_INFINITE)) == 0
    if not pl.stays:
        finite = host_all_finite_f32_strided(at, 4 * cells, 4, 1, cells)
    if not finite:
        raise Error("ValueError: metric '" + pd_metric_name(ask.code) + "' gives two rows of X no finite distance")


def _precomputed_check[DEVICE: Bool](a: _I, q: _I) raises:
    """pairwise_distances(metric='precomputed')'s checks of X (scikit-learn's check_pairwise_arrays(precomputed=True)
    and check_non_negative, their words): (n_queries, n_indexed) against Y when Y is given, finite as asked, no
    negative value. One parallel pass over the rows (admission)."""
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    if a[unsafe_offset=_A_Y] != 0 and q[unsafe_offset=_I_N] != k:
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(m) + ", "
                    + String(k) + ") for " + String(q[unsafe_offset=_I_N]) + " indexed.")
    _finite_check[DEVICE](a[unsafe_offset=_A_X], m * k, q[unsafe_offset=_I_FINITE], "X", q[unsafe_offset=_I_XDTYPE])
    if _any_negative[DEVICE](a[unsafe_offset=_A_X], m * k, q[unsafe_offset=_I_XDTYPE]):
        raise Error("ValueError: Negative values in data passed to `pairwise_distances`. Precomputed distance  need "
                    + "to have non-negative values.")


def _rows_field[DEVICE: Bool](var name: String, address: Int, rows: Int, k: Int, dtype_word: Int) raises -> ResultArray:
    """The rows x k float32 words at `address` as a RESULT field of their own: one copy, on the device for an array lent
    there."""
    var count = rows * k
    comptime if DEVICE:
        if on_device(dtype_word) and count > 0:
            var ctx = _dist_ctx()
            var answer = DeviceAnswer(ctx, 4 * count)
            var theirs = lent_words[DType.float32](ctx, address, count, True)
            var own = answer_words[DType.float32](ctx, answer.address, count, True)
            ctx.enqueue_copy(dst_buf=own, src_buf=theirs)
            answer_land(ctx, own, answer.address, count, True, MEMBER_F32)
            ctx.synchronize()
            _ = theirs^  # read by the copy: named after the wait
            _ = own^
            return answer.field(name^, MEMBER_F32, _shape_of(2, rows, k))
    var field = _f32_field(name^, 2, rows, k)
    if count > 0:
        unsafe_memcpy(dest=DPtr(unsafe_from_address=Int(field.data.unsafe_ptr())), src=DPtr(unsafe_from_address=address),
                      count=count)
    return field^


def _precomputed[DEVICE: Bool](a: _I, q: _I) raises -> Int:
    """pairwise_distances(metric='precomputed'): X itself (its words copied once), after `_precomputed_check`."""
    _precomputed_check[DEVICE](a, q)
    var fields = List[ResultArray]()
    fields.append(_rows_field[DEVICE](_out_name(DISTANCE_FN_PAIRWISE), a[unsafe_offset=_A_X], q[unsafe_offset=_I_M], q[unsafe_offset=_I_D], q[unsafe_offset=_I_XDTYPE]))  # D
    return result_mint(-1, fields^)


def _precomputed_blocks[DEVICE: Bool](a: _I, q: _I, block: Int) raises -> Int:
    """pairwise_distances_chunked(metric='precomputed'): X's own rows in blocks of `block` rows (each copied once),
    after `_precomputed_check`, as the RESULT's fields D_chunk_0 .."""
    _precomputed_check[DEVICE](a, q)
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    var fields = List[ResultArray]()
    var r0 = 0
    var c = 0
    while r0 < m:  # driver-loop: over the output's row blocks (Python's generator items)
        var rows = block if r0 + block <= m else m - r0
        fields.append(_rows_field[DEVICE](String("D_chunk_") + String(c), a[unsafe_offset=_A_X] + 4 * r0 * k, rows, k, q[unsafe_offset=_I_XDTYPE]))
        r0 += rows
        c += 1
    return result_mint(-1, fields^)


def _block_rows(n: Int, working_memory_mib: Float64) -> Int:
    """scikit-learn's get_chunk_n_rows(row_bytes=8 n, working_memory): the output rows one block holds, at least 1."""
    var row_bytes = 8 * (n if n > 0 else 1)
    var rows = Int(working_memory_mib * 1048576.0 / Float64(row_bytes))
    return rows if rows >= 1 else 1


def _argmin[DEVICE: Bool](op: Int, a: _I, q: _I, f: _F64P, who: String) raises -> Int:
    """pairwise_distances_argmin(_min): for each row of X (axis=1; of Y with axis=0, X and Y swapped as
    scikit-learn does) the index of the nearest row of the other, and its distance: the distances of one block of
    rows by the one body (`_run_pairs`), then numpy's argmin per row (first NaN, else the first smallest)."""
    var aa = List[Int](length=DISTANCE_FN_ADDRESSES, fill=0)
    var qq = List[Int](length=DISTANCE_FN_INTS, fill=0)
    for t in range(DISTANCE_FN_ADDRESSES):  # driver-loop: over the request's address words
        aa[t] = a[unsafe_offset=t]
    for t in range(DISTANCE_FN_INTS):  # driver-loop: over the request's int words
        qq[t] = q[unsafe_offset=t]
    if q[unsafe_offset=_I_AXIS] == 0:
        aa[_A_X] = a[unsafe_offset=_A_Y]
        aa[_A_Y] = a[unsafe_offset=_A_X]
        qq[_I_M] = q[unsafe_offset=_I_N]
        qq[_I_N] = q[unsafe_offset=_I_M]
        qq[_I_D] = q[unsafe_offset=_I_E]
        qq[_I_E] = q[unsafe_offset=_I_D]
        qq[_I_XDTYPE] = q[unsafe_offset=_I_YDTYPE]
        qq[_I_YDTYPE] = q[unsafe_offset=_I_XDTYPE]
    var p = Float32(2.0)
    var p_given = False
    _metric_kwargs_p(a, q, p, p_given, who)
    var ff = List[Float64](length=DISTANCE_FN_FLOATS, fill=0.0)
    for t in range(DISTANCE_FN_FLOATS):  # driver-loop: over the request's float words
        ff[t] = f[unsafe_offset=t]
    if p_given:
        ff[_F_P] = Float64(p)
        qq[_I_PGIVEN] = 1
    var pa = _I(unsafe_from_address=Int(aa.unsafe_ptr()))
    var pq = _I(unsafe_from_address=Int(qq.unsafe_ptr()))
    var pf = _F64P(unsafe_from_address=Int(ff.unsafe_ptr()))
    var pl = _Plan(_MODE_FULL)
    var held = _Held()
    var metric = _prepare[DEVICE](DISTANCE_FN_PAIRWISE, pa, pq, pf, pl, held, who)
    # lane w612a: aa, qq and ff named after the call that reads them through pa, pq and pf (their last named use was
    # the address, so Mojo freed them before `_prepare` read the swapped request: AGENTS.md part 6)
    _ = len(aa)
    _ = len(qq)
    _ = len(ff)
    var m = pl.m
    var n = pl.n
    if n < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(pl.k) + ")) while a minimum of 1 "
                    + "is required.")
    comptime if DEVICE:
        if pl.stays and m > 0:
            # lane w891: an array was lent on the device: the indices and the minima are written where they stay
            var where = DeviceAnswer(_dist_ctx(), 8 * m)
            var least = DeviceAnswer(_dist_ctx(), 4 * m)
            pl.am_idx = where.address
            pl.am_min = least.address
            _run_pairs[DEVICE](metric, pl, 0, _block_rows(n, _WORKING_MEMORY_MIB), List[Int]())
            held.keep()
            var there = List[ResultArray]()
            there.append(where.field(String("argmin"), MEMBER_I64, _shape_of(1, m, 0)))
            if op == DISTANCE_FN_ARGMIN_MIN:
                there.append(least.field(String("distances"), MEMBER_F32, _shape_of(1, m, 0)))
            return result_mint(-1, there^)
        pl.stays = False
    var idx_data = List[UInt8](unsafe_uninit_length=max(m * 8, 8))
    var min_field = _f32_field(String("distances"), 1, m, 0)
    var pidx = _I64P(unsafe_from_address=Int(idx_data.unsafe_ptr()))
    var pmin = DPtr(unsafe_from_address=Int(min_field.data.unsafe_ptr()))
    var block = _block_rows(n, _WORKING_MEMORY_MIB)
    var buf = List[Float32]()
    var dsts = List[Int]()
    comptime if not DEVICE:
        # the CPU column's one scratch block of distances (a GPU column keeps its block on the device)
        buf = List[Float32](length=(block if block < m else m) * n if m > 0 else 1, fill=Float32(0))
        dsts.append(Int(buf.unsafe_ptr()))
    pl.mode = _MODE_FULL
    pl.am_idx = Int(pidx)
    pl.am_min = Int(pmin)
    # every block's distances by the one body, then numpy's argmin per row on the same column (`_host_blocks` /
    # `_device_blocks`: the inputs uploaded once, each block reduced on the device)
    _run_pairs[DEVICE](metric, pl, 0, block, dsts)
    held.keep()
    _ = len(buf)
    # lane w611a: the swapped request's words were last named at `pa`, `pq` and `pf`, so Mojo freed them before
    # `_prepare` read through those pointers (a read of freed heap): named again here, past every read
    _ = len(aa)
    _ = len(qq)
    _ = len(ff)
    var fields = List[ResultArray]()
    # the schema's names (metrics_pairwise.json): argmin, and argmin_min's distances (lane w612: was 'indices')
    fields.append(ResultArray(String("argmin"), MEMBER_I64, 1, m, 0, idx_data^))
    if op == DISTANCE_FN_ARGMIN_MIN:
        fields.append(min_field^)
    return result_mint(-1, fields^)


def _chunked_bound(rows: Int, cols: Int, wm: Float64) raises:
    """pairwise_distances_chunked's memory bound (audit w530-t3a): the function exists to keep at most
    working_memory MiB of distances at a time. The generic call returns a function's blocks together (the RESULT's
    fields; a function has no lazy, block-at-a-time answer form), so the blocks it holds at once are all of them: a
    matrix whose float32 words exceed working_memory is refused in words BEFORE any work, never built whole. Once
    per call, outside every loop."""
    var held = Float64(4) * Float64(rows) * Float64(cols)
    if held > wm * 1048576.0:
        raise Error("ValueError: mojolearn.metrics.pairwise_distances_chunked: its blocks are returned together, so "
                    + "all " + String(rows) + " x " + String(cols) + " float32 distances must fit in working_memory "
                    + "MiB; pass a larger working_memory, or call pairwise_distances on row slices of X")


def _chunked[DEVICE: Bool](a: _I, q: _I, f: _F64P, who: String) raises -> Int:
    """pairwise_distances_chunked: the distance matrix of X against Y (X when None) as blocks of whole rows, each at
    most `working_memory` MiB of float64 rows as scikit-learn sizes them, the RESULT's fields D_chunk_0 .. in row
    order (Python iterates them; a reduce_func, a Python callable, is refused before any work). The blocks together
    stay within working_memory (`_chunked_bound`)."""
    if q[unsafe_offset=_I_REDUCE] != 0:
        raise Error("TypeError: mojolearn.metrics.pairwise_distances_chunked: reduce_func must be None: a Python "
                    + "function is never called inside the library; reduce each block D_chunk yourself (for "
                    + "example mojolearn.metrics.pairwise_distances_argmin gives the nearest rows directly)")
    var wm = _WORKING_MEMORY_MIB
    if q[unsafe_offset=_I_WMGIVEN] != 0:
        wm = f[unsafe_offset=_F_WM]
    if q[unsafe_offset=_I_METRIC] == PD_PRECOMPUTED:
        # X is the distance matrix: checked as pairwise_distances checks it, then its own rows in blocks
        _chunked_bound(q[unsafe_offset=_I_M], q[unsafe_offset=_I_D], wm)
        return _precomputed_blocks[DEVICE](a, q, _block_rows(q[unsafe_offset=_I_D], wm))
    _chunked_bound(q[unsafe_offset=_I_M], q[unsafe_offset=_I_N] if a[unsafe_offset=_A_Y] != 0 else q[unsafe_offset=_I_M], wm)
    var pl = _Plan(_MODE_FULL)
    var held = _Held()
    var metric = _prepare[DEVICE](DISTANCE_FN_PAIRWISE, a, q, f, pl, held, who)
    var block = _block_rows(pl.n, wm)
    var fields = List[ResultArray]()
    var dsts = List[Int]()
    var there = List[DeviceAnswer]()  # lane w891: the blocks' own device words, for an array lent on the device
    pl.stays = pl.stays and pl.n > 0
    var r0 = 0
    var c = 0
    while r0 < pl.m:  # driver-loop: over the output's row blocks (their fields made first), not over rows
        var rows = block if r0 + block <= pl.m else pl.m - r0
        if pl.stays:
            there.append(DeviceAnswer(sequence_ctx(), 4 * rows * pl.n))
            dsts.append(there[c].address)
            r0 += rows
            c += 1
            continue
        var field = _f32_field(String("D_chunk_") + String(c), 2, rows, pl.n)
        dsts.append(Int(field.data.unsafe_ptr()))
        fields.append(field^)
        r0 += rows
        c += 1
    if a[unsafe_offset=_A_Y] == 0 and block >= pl.m and pl.m > 0:
        # one block holding every row: scikit-learn passes X itself (X is Y), so the block is pairwise_distances(X):
        # the symmetric layout, its diagonal exactly 0, as op 3 computes it
        pl.mode = _MODE_SYM
        _run_pairs[DEVICE](metric, pl, dsts[0], 0, List[Int]())
    else:
        pl.mode = _MODE_FULL
        # every block by the one body into its field (`_host_blocks` / `_device_blocks`: the inputs uploaded once)
        _run_pairs[DEVICE](metric, pl, 0, block, dsts)
    held.keep()
    for t in range(len(there)):  # driver-loop: over the output's row blocks
        fields.append(there[t].field(String("D_chunk_") + String(t), MEMBER_F32,
                                     _shape_of(2, min(block, pl.m - t * block), pl.n)))
    return result_mint(-1, fields^)


def _squareform[DEVICE: Bool](a: _I, q: _I) raises -> Int:
    """SciPy's squareform: a condensed vector (rank 1) to the symmetric matrix with a zero diagonal, or a square
    matrix (rank 2; checked symmetric with a zero diagonal when `checks`) to its condensed vector, in X's own dtype
    (4- or 8-byte words copied, never converted). The words move on this column: a GPU column copies on the device."""
    var rank = q[unsafe_offset=_I_RANK]
    var force = q[unsafe_offset=_I_FORCE]
    if force == 1 and rank != 1:
        raise Error("ValueError: Forcing 'tomatrix' but input X is not a distance vector.")
    if force == 2 and rank != 2:
        raise Error("ValueError: Forcing 'tovector' but input X is not a distance matrix.")
    if rank != 1 and rank != 2:
        raise Error("ValueError: The first argument must be one or two dimensional array. A " + String(rank)
                    + "-dimensional array is not permitted")
    var dtype = q[unsafe_offset=_I_XDTYPE] & ~DEVICE_ARRAY_BIT
    var lent = on_device(q[unsafe_offset=_I_XDTYPE])
    var item = 8 if (dtype == MEMBER_F64 or dtype == MEMBER_I64) else 4
    var src = a[unsafe_offset=_A_X]
    if rank == 1:
        var s = q[unsafe_offset=_I_EXT]
        if s == 0:
            var zero = List[UInt8](length=item, fill=UInt8(0))
            var fields = List[ResultArray]()
            fields.append(ResultArray(_out_name(DISTANCE_FN_SQUAREFORM), dtype, 2, 1, 1, zero^))
            return result_mint(-1, fields^)
        var d = 1
        while d * (d - 1) < 2 * s:  # driver-loop: the integer root of the binomial size (a shape, not data)
            d += 1
        if d * (d - 1) != 2 * s:
            raise Error("ValueError: Incompatible vector size. It must be a binomial coefficient n choose 2 for some "
                        + "integer n >= 2.")
        var fields = List[ResultArray]()
        if lent:
            fields.append(_sq_there[DEVICE](src, d, item, True, dtype, _shape_of(2, d, d), d * d))
            return result_mint(-1, fields^)
        var data = List[UInt8](length=d * d * item, fill=UInt8(0))
        _sq_move[DEVICE](src, Int(data.unsafe_ptr()), d, item, True, False, dtype)
        fields.append(ResultArray(_out_name(DISTANCE_FN_SQUAREFORM), dtype, 2, d, d, data^))
        return result_mint(-1, fields^)
    var r = q[unsafe_offset=_I_EXT]
    var c = q[unsafe_offset=_I_EXT + 1]
    if r != c:
        raise Error("ValueError: The matrix argument must be square.")
    if q[unsafe_offset=_I_CHECKS] != 0:
        _sq_check[DEVICE](src, r, dtype, lent)
    var count = (r * (r - 1)) // 2 if r > 1 else 0
    var fields = List[ResultArray]()
    if lent and count > 0:
        fields.append(_sq_there[DEVICE](src, r, item, False, dtype, _shape_of(1, count, 0), count))
        return result_mint(-1, fields^)
    var data = List[UInt8](length=max(count * item, 8), fill=UInt8(0))
    if count > 0:
        _sq_move[DEVICE](src, Int(data.unsafe_ptr()), r, item, False, False, dtype)
    fields.append(ResultArray(_out_name(DISTANCE_FN_SQUAREFORM), dtype, 1, count, 0, data^))
    return result_mint(-1, fields^)


def _sq_there[DEVICE: Bool](src: Int, d: Int, item: Int, to_matrix: Bool, dtype: Int, shape: List[Int],
                            count: Int) raises -> ResultArray:
    """The other form of an array lent on the device (`count` elements of `dtype`), made and kept there (lane w891)."""
    comptime if DEVICE:
        var answer = DeviceAnswer(_dist_ctx(), item * count)
        _sq_move[DEVICE](src, answer.address, d, item, to_matrix, True, dtype)
        return answer.field(_out_name(DISTANCE_FN_SQUAREFORM), dtype, shape)
    else:
        raise Error("RuntimeError: mojolearn distance entry: a device array in the CPU library")


@always_inline
def _sq_pair[T: DType](t: Int, d: Int, s: MutPointer[Scalar[T], MutAnyOrigin], o: MutPointer[Scalar[T], MutAnyOrigin],
                       to_matrix: Bool):
    """Pair t of the d x d grid (i = t // d, j = t % d, j > i): the condensed word k = d i - i (i + 1) / 2 + j - i - 1
    and the two matrix words (i, j), (j, i), one direction or the other. T is the word (uint32 or uint64: X's bytes
    moved as they are); the pointers reach a kernel as pointers (AGENTS.md part 6: never an address in an Int)."""
    var i = t // d
    var j = t - i * d
    if j <= i:
        return
    var k = d * i - (i * (i + 1)) // 2 + j - i - 1
    if to_matrix:
        var v = s.unsafe_load(k)
        o.unsafe_store(i * d + j, v)
        o.unsafe_store(j * d + i, v)
    else:
        o.unsafe_store(k, s.unsafe_load(i * d + j))


def _sq_kernel[T: DType](src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin],
                         d_in: Int64, to_matrix: Int32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var d = Int(d_in)
    if t < d * d:
        _sq_pair[T](t, d, src, dst, to_matrix != 0)


def _sq_move_words[DEVICE: Bool, T: DType](src: Int, dst: Int, d: Int, to_matrix: Bool, lent: Bool, dtype: Int) raises:
    """Every pair of the d x d grid moved one way, words of type T holding MEMBER dtype `dtype` (the diagonal of a new
    matrix stays the zeros it was made with). A GPU column moves them on the device (`lent`: from and to device memory);
    the CPU column a row per task."""
    comptime if DEVICE:
        var nsrc = (d * (d - 1)) // 2 if to_matrix else d * d
        var ndst = d * d if to_matrix else (d * (d - 1)) // 2
        var ctx = _dist_ctx()
        var ds = lent_words[T](ctx, src, nsrc, lent)
        var dd = answer_words[T](ctx, dst, ndst, lent)
        ctx.enqueue_memset(dd, Scalar[T](0))
        ctx.enqueue_function[_sq_kernel[T]](ds.unsafe_ptr(), dd.unsafe_ptr(), Int64(d), Int32(1 if to_matrix else 0),
                                            grid_dim=_grid(d * d), block_dim=_TPB)
        answer_land(ctx, dd, dst, ndst, lent, dtype)
        ctx.synchronize()
        _ = ds^
        _ = dd^
    else:
        var ps = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=src)
        var po = MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=dst)

        def row(i: Int) {imm ps, imm po, imm d, imm to_matrix}:
            for j in range(i + 1, d):
                _sq_pair[T](i * d + j, d, ps, po, to_matrix)

        host_parallelize(row, d, d * d)


def _sq_move[DEVICE: Bool](src: Int, dst: Int, d: Int, item: Int, to_matrix: Bool, lent: Bool, dtype: Int) raises:
    """`_sq_move_words` for X's word size (8 bytes: float64 / int64; 4 bytes: float32 / int32)."""
    if item == 8:
        _sq_move_words[DEVICE, DType.uint64](src, dst, d, to_matrix, lent, dtype)
    else:
        _sq_move_words[DEVICE, DType.uint32](src, dst, d, to_matrix, lent, dtype)


@always_inline
def _sq_same_words[T: DType, FLOAT: Bool](u: Scalar[T], v: Scalar[T]) -> Bool:
    """`==` of two elements held as unsigned words: two integers by their bits; two floats (FLOAT: uint32 a float32, uint64
    a float64), a NaN equal to nothing and the two zeros to each other."""
    comptime if not FLOAT:
        return u == v
    else:
        comptime if T == DType.uint64:
            var a = u & Scalar[T](0x7FFFFFFFFFFFFFFF)
            var b = v & Scalar[T](0x7FFFFFFFFFFFFFFF)
            return a <= Scalar[T](0x7FF0000000000000) and (u == v or (a == Scalar[T](0) and b == Scalar[T](0)))
        else:
            var a = u & Scalar[T](0x7FFFFFFF)
            var b = v & Scalar[T](0x7FFFFFFF)
            return a <= Scalar[T](0x7F800000) and (u == v or (a == Scalar[T](0) and b == Scalar[T](0)))


def _sq_marks_kernel[T: DType, FLOAT: Bool](v: MutPointer[Scalar[T], MutAnyOrigin],
                                            marks: MutPointer[Int32, MutAnyOrigin], d_in: Int64):
    """`_sq_check`'s two tests of a matrix on the device, one thread a cell: marks[0] an uneven pair, marks[1] a diagonal
    entry that is not 0. Only 1 is ever stored."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var d = Int(d_in)
    if t >= d * d:
        return
    var i = t // d
    var j = t - i * d
    if j < i:
        return
    var own = v.unsafe_load(t)
    if not _sq_same_words[T, FLOAT](own, v.unsafe_load(j * d + i)):
        marks.unsafe_store(0, Int32(1))
    if i == j and not _sq_same_words[T, FLOAT](own, Scalar[T](0)):
        marks.unsafe_store(1, Int32(1))


def _sq_marks_there[T: DType, FLOAT: Bool](src: Int, d: Int) raises -> List[Int32]:
    """`_sq_marks_kernel` over the d x d matrix lent at device `src`: one launch, two words read back with its wait."""
    var ctx = _dist_ctx()
    var marks = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_memset(marks, Int32(0))
    ctx.enqueue_function[_sq_marks_kernel[T, FLOAT]](
        MutPointer[Scalar[T], MutAnyOrigin](unsafe_from_address=src), marks.unsafe_ptr(), Int64(d), grid_dim=_grid(d * d),
        block_dim=_TPB)
    return transfer_download_list[DType.int32](ctx, marks, 2)  # (waits)


def _sq_check[DEVICE: Bool](src: Int, d: Int, dtype: Int, lent: Bool) raises:
    """SciPy's is_valid_dm(X, throw=True, name='X') at tol 0: X == X.T elementwise and a zero diagonal, by value (a
    NaN anywhere off a symmetric pair, or on the diagonal, fails as numpy's == does). Admission: one parallel pass
    over the rows, or for an array lent on the device one launch there."""
    if lent:
        comptime if DEVICE:
            var marks: List[Int32]
            if dtype == MEMBER_F64:
                marks = _sq_marks_there[DType.uint64, True](src, d)
            elif dtype == MEMBER_I64:
                marks = _sq_marks_there[DType.uint64, False](src, d)
            elif dtype == MEMBER_I32:
                marks = _sq_marks_there[DType.uint32, False](src, d)
            else:
                marks = _sq_marks_there[DType.uint32, True](src, d)
            _sq_refuse(marks)
        return
    var bad = List[Int32](length=2, fill=Int32(0))
    var pb = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def row(i: Int) {imm src, imm d, imm dtype, imm pb}:
        for j in range(d):
            if not _sq_equal(src, dtype, i * d + j, j * d + i):
                pb.unsafe_store(0, Int32(1))
        if not _sq_zero(src, dtype, i * d + i):
            pb.unsafe_store(1, Int32(1))

    host_parallelize(row, d, d * d)
    _sq_refuse(bad)


def _sq_refuse(bad: List[Int32]) raises:
    """`_sq_check`'s refusals of what its pass found."""
    if bad[0] != 0:
        raise Error("ValueError: Distance matrix 'X' must be symmetric.")
    if bad[1] != 0:
        raise Error("ValueError: Distance matrix 'X' diagonal must be zero.")


@always_inline
def _sq_equal(src: Int, dtype: Int, a: Int, b: Int) -> Bool:
    if dtype == MEMBER_F64:
        var p = MutPointer[Float64, MutAnyOrigin](unsafe_from_address=src)
        return p.unsafe_load(a) == p.unsafe_load(b)
    if dtype == MEMBER_I64:
        var p = _I64P(unsafe_from_address=src)
        return p.unsafe_load(a) == p.unsafe_load(b)
    if dtype == MEMBER_I32:
        var p = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=src)
        return p.unsafe_load(a) == p.unsafe_load(b)
    var p = DPtr(unsafe_from_address=src)
    return p.unsafe_load(a) == p.unsafe_load(b)


@always_inline
def _sq_zero(src: Int, dtype: Int, a: Int) -> Bool:
    if dtype == MEMBER_F64:
        return MutPointer[Float64, MutAnyOrigin](unsafe_from_address=src).unsafe_load(a) == Float64(0)
    if dtype == MEMBER_I64:
        return _I64P(unsafe_from_address=src).unsafe_load(a) == Int64(0)
    if dtype == MEMBER_I32:
        return MutPointer[Int32, MutAnyOrigin](unsafe_from_address=src).unsafe_load(a) == Int32(0)
    return DPtr(unsafe_from_address=src).unsafe_load(a) == Float32(0)


# ------------------------------------------------------------------------------------------------ the kernels (w530-t4)
@fieldwise_init
struct _KPlan(ImplicitlyCopyable, Movable):
    """One kernel matrix: the float32 rows (addresses), the layout (sym: Y is X, the upper triangle computed once and
    mirrored, the diagonal computed) and the kernel's values, decided once by the admission."""
    var x: Int
    var y: Int
    var m: Int
    var n: Int
    var k: Int
    var sym: Bool
    var gamma: Float32
    var coef0: Float32
    var degree: Int
    var degree_f: Float32
    var whole: Bool
    var odd: Bool
    #: lane w891: the rows that are device memory (_ON_X, _ON_Y); the matrix stays there with either
    var lent: Int


@always_inline
def _kpair_at[KIND: Int](
    i: Int, j: Int, o: DPtr, x: DPtr, y: DPtr, m: Int, n: Int, k: Int, sym: Bool,
    gamma: Float32, coef0: Float32, degree: Int, degree_f: Float32, whole: Bool, odd: Bool,
):
    """Cell (i, j): kernel_cells.mojo `pair_kernel`, written where the layout keeps it (the host row and the device
    thread both call this). Every kernel is symmetric in its two rows word for word (a commuted product, a negated
    difference squared or taken absolutely, a commuted sum), so the mirrored cell is the computed one."""
    if not sym:
        o.unsafe_store(i * n + j, pair_kernel[KIND](x, i * k, y, j * k, k, gamma, coef0, degree, degree_f, whole, odd))
    elif j >= i:
        var v = pair_kernel[KIND](x, i * k, x, j * k, k, gamma, coef0, degree, degree_f, whole, odd)
        o.unsafe_store(i * m + j, v)
        if j != i:
            o.unsafe_store(j * m + i, v)


def _kpair_kernel[KIND: Int](
    o: DPtr, x: DPtr, y: DPtr, m_in: Int64, n_in: Int64, k_in: Int64, sym_in: Int32,
    gamma: Float32, coef0: Float32, degree_in: Int32, degree_f: Float32, whole_in: Int32, odd_in: Int32,
):
    """One thread per cell (i, j): m x n cells, m x m when Y is X (a thread below the diagonal does nothing)."""
    var m = Int(m_in)
    var n = Int(n_in)
    var sym = sym_in != 0
    var cols = m if sym else n
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= m * cols:
        return
    var i = t // cols
    var j = t - i * cols
    _kpair_at[KIND](i, j, o, x, y, m, n, Int(k_in), sym, gamma, coef0, Int(degree_in), degree_f, whole_in != 0,
                    odd_in != 0)


def _host_kernels[KIND: Int](kp: _KPlan, dst: Int) raises:
    """The CPU column: every row of the kernel matrix a task across the host's cores (`_kpair_at` per cell)."""
    var x = DPtr(unsafe_from_address=kp.x)
    var y = DPtr(unsafe_from_address=kp.y)
    var o = DPtr(unsafe_from_address=dst)
    var m = kp.m
    var n = kp.n
    var k = kp.k
    var sym = kp.sym
    var gamma = kp.gamma
    var coef0 = kp.coef0
    var degree = kp.degree
    var degree_f = kp.degree_f
    var whole = kp.whole
    var odd = kp.odd
    var cols = m if sym else n

    def row(i: Int) {imm x, imm y, imm o, imm m, imm n, imm k, imm sym, imm gamma, imm coef0, imm degree,
                     imm degree_f, imm whole, imm odd, imm cols}:
        var j0 = i if sym else 0
        for j in range(j0, cols):
            _kpair_at[KIND](i, j, o, x, y, m, n, k, sym, gamma, coef0, degree, degree_f, whole, odd)

    host_parallelize(row, m, m * cols * (k if k > 0 else 1))


def _device_kernels[KIND: Int](kp: _KPlan, dst: Int) raises:
    """A GPU column: X (and Y) uploaded once, one kernel launch, the matrix downloaded once into `dst`; for rows lent on
    the device no copy: they are read there and `dst` is device memory."""
    var ctx = _dist_ctx()
    var cols = kp.m if kp.sym else kp.n
    var cells = kp.m * cols
    var stays = kp.lent != 0
    var dx = lent_words[DType.float32](ctx, kp.x, kp.m * kp.k, (kp.lent & _ON_X) != 0)
    var dy = lent_words[DType.float32](ctx, 0 if kp.sym else kp.y, 0 if kp.sym else kp.n * kp.k, (kp.lent & _ON_Y) != 0)
    var dout = answer_words[DType.float32](ctx, dst, cells, stays)
    if cells > 0:
        ctx.enqueue_function[_kpair_kernel[KIND]](
            dout.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(), Int64(kp.m), Int64(kp.n), Int64(kp.k),
            Int32(1 if kp.sym else 0), kp.gamma, kp.coef0, Int32(kp.degree), kp.degree_f,
            Int32(1 if kp.whole else 0), Int32(1 if kp.odd else 0),
            grid_dim=_grid(cells), block_dim=_TPB,
        )
        answer_land(ctx, dout, dst, cells, stays, MEMBER_F32)
    ctx.synchronize()
    _ = dx^  # read by the launch: named after the synchronize (AGENTS.md part 6)
    _ = dy^
    _ = dout^


def _kernels_of[DEVICE: Bool, KIND: Int](kp: _KPlan, dst: Int) raises:
    comptime if DEVICE:
        _device_kernels[KIND](kp, dst)
    else:
        _host_kernels[KIND](kp, dst)


def _run_kernels[DEVICE: Bool](kind: Int, kp: _KPlan, dst: Int) raises:
    """The kernel's compile-time instance, chosen once per call (one kernel per kind: AGENTS.md part 6)."""
    if kind == PK_LINEAR:
        _kernels_of[DEVICE, PK_LINEAR](kp, dst)
    elif kind == PK_POLYNOMIAL:
        _kernels_of[DEVICE, PK_POLYNOMIAL](kp, dst)
    elif kind == PK_POLYNOMIAL_REAL:
        _kernels_of[DEVICE, PK_POLYNOMIAL_REAL](kp, dst)
    elif kind == PK_SIGMOID:
        _kernels_of[DEVICE, PK_SIGMOID](kp, dst)
    elif kind == PK_RBF:
        _kernels_of[DEVICE, PK_RBF](kp, dst)
    elif kind == PK_LAPLACIAN:
        _kernels_of[DEVICE, PK_LAPLACIAN](kp, dst)
    elif kind == PK_COSINE:
        _kernels_of[DEVICE, PK_COSINE](kp, dst)
    elif kind == PK_CHI2:
        _kernels_of[DEVICE, PK_CHI2](kp, dst)
    elif kind == PK_ADDITIVE_CHI2:
        _kernels_of[DEVICE, PK_ADDITIVE_CHI2](kp, dst)
    else:
        raise Error("RuntimeError: mojolearn distance entry: unknown kernel code " + String(kind))


def _kname(kind: Int) -> String:
    """scikit-learn's function of the kernel (its parameter refusals name it, as pairwise_kernels' do)."""
    if kind == PK_LINEAR:
        return "linear_kernel"
    if kind == PK_POLYNOMIAL:
        return "polynomial_kernel"
    if kind == PK_SIGMOID:
        return "sigmoid_kernel"
    if kind == PK_RBF:
        return "rbf_kernel"
    if kind == PK_LAPLACIAN:
        return "laplacian_kernel"
    if kind == PK_COSINE:
        return "cosine_similarity"
    if kind == PK_CHI2:
        return "chi2_kernel"
    return "additive_chi2_kernel"


def _op_kind(op: Int, q: _I) -> Int:
    """The kernel an operation computes (pairwise_kernels: its metric word)."""
    if op == DISTANCE_FN_PAIRWISE_KERNELS:
        return q[unsafe_offset=_I_METRIC]
    return _named_kind(op)


def _named_kind(op: Int) -> Int:
    """The kernel of a named kernel function (ops 13-20)."""
    if op == DISTANCE_FN_LINEAR_KERNEL:
        return PK_LINEAR
    if op == DISTANCE_FN_POLYNOMIAL_KERNEL:
        return PK_POLYNOMIAL
    if op == DISTANCE_FN_SIGMOID_KERNEL:
        return PK_SIGMOID
    if op == DISTANCE_FN_RBF_KERNEL:
        return PK_RBF
    if op == DISTANCE_FN_LAPLACIAN_KERNEL:
        return PK_LAPLACIAN
    if op == DISTANCE_FN_COSINE_SIMILARITY:
        return PK_COSINE
    if op == DISTANCE_FN_ADDITIVE_CHI2_KERNEL:
        return PK_ADDITIVE_CHI2
    if op == DISTANCE_FN_CHI2_KERNEL:
        return PK_CHI2
    return -2  # not a named kernel (the caller refuses it)


def _num(v: Float64) -> String:
    """A parameter's value in a refusal (Python's repr of a float)."""
    if v != v:
        return "nan"
    if v == bitcast[DType.float64](UInt64(0x7FF0000000000000)):
        return "inf"
    if v == -bitcast[DType.float64](UInt64(0x7FF0000000000000)):
        return "-inf"
    return String(v)


def _is_whole(d: Float64) -> Bool:
    """d is a whole number (every float64 at or above 2^52 in magnitude is)."""
    if d >= 4503599627370496.0 or d <= -4503599627370496.0:
        return True
    return Float64(Int(d)) == d


def _is_odd(d: Float64) -> Bool:
    """A whole d is odd (every float64 at or above 2^53 in magnitude is even)."""
    if d >= 9007199254740992.0 or d <= -9007199254740992.0:
        return False
    return Int(d) % 2 != 0


def _min_shape(rows: Int, cols: Int) raises:
    """check_array's minimums inside check_pairwise_arrays (at least one sample and one feature), in its words."""
    if rows < 1:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(" + String(rows) + ", " + String(cols)
                    + ")) while a minimum of 1 is required by check_pairwise_arrays.")
    if cols < 1:
        raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(rows) + ", " + String(cols)
                    + ")) while a minimum of 1 is required by check_pairwise_arrays.")


def _nonnegative_check[DEVICE: Bool](addr: Int, count: Int, name: String, dtype_word: Int) raises:
    """additive_chi2_kernel's 'X contains negative values.'"""
    if _any_negative[DEVICE](addr, count, dtype_word):
        raise Error("ValueError: " + name + " contains negative values.")


def _any_negative[DEVICE: Bool](addr: Int, count: Int, dtype_word: Int) raises -> Bool:
    """Whether a value is below 0: one parallel pass over the words (admission), or one launch over an array lent on the
    device."""
    if addr == 0 or count <= 0:
        return False
    comptime if DEVICE:
        if on_device(dtype_word):
            return (lent_marks(_dist_ctx(), addr, count) & LENT_NEGATIVE) != 0
    var px = DPtr(unsafe_from_address=addr)
    var chunk = 65536
    var tasks = (count + chunk - 1) // chunk
    var flags = List[Int32](length=tasks, fill=Int32(0))
    var pf = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(flags.unsafe_ptr()))

    def scan(c: Int) {imm px, imm pf, imm count, imm chunk}:
        var lo = c * chunk
        var hi = min(count, lo + chunk)
        for t in range(lo, hi):
            if px.unsafe_load(t) < Float32(0):
                pf.unsafe_store(c, Int32(1))

    host_parallelize(scan, tasks, count)
    for c in range(tasks):  # driver-loop: over the scan's tasks (one per 65536 words), not over elements
        if flags[c] != 0:
            return True
    return False


def _kprecomputed[DEVICE: Bool](a: _I, q: _I) raises -> Int:
    """pairwise_kernels(metric='precomputed'): X itself (its words copied once), after scikit-learn's
    check_pairwise_arrays(X, Y, precomputed=True): finite, and X.shape[1] the rows of Y (of X itself when Y is None,
    so X is square)."""
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    var has_y = a[unsafe_offset=_A_Y] != 0
    var n_idx = q[unsafe_offset=_I_N] if has_y else m
    _finite_check[DEVICE](a[unsafe_offset=_A_X], m * k, 1, "X", q[unsafe_offset=_I_XDTYPE])
    if has_y:
        _finite_check[DEVICE](a[unsafe_offset=_A_Y], q[unsafe_offset=_I_N] * q[unsafe_offset=_I_E], 1, "Y", q[unsafe_offset=_I_YDTYPE])
    if k != n_idx:
        raise Error("ValueError: Precomputed metric requires shape (n_queries, n_indexed). Got (" + String(m) + ", "
                    + String(k) + ") for " + String(n_idx) + " indexed.")
    var fields = List[ResultArray]()
    fields.append(_rows_field[DEVICE](String("K"), a[unsafe_offset=_A_X], m, k, q[unsafe_offset=_I_XDTYPE]))
    return result_mint(-1, fields^)


def _kernels[DEVICE: Bool](op: Int, a: _I, q: _I, f: _F64P, who: String) raises -> Int:
    """pairwise_kernels and the eight named kernels: the admission (scikit-learn's check_pairwise_arrays, its
    parameter constraints in its words, pairwise_kernels' keyword filter), the values read once (gamma's default 1 /
    n_features, chi2's 1; the polynomial degree's form), then one layout of one kernel by the one body."""
    if op == DISTANCE_FN_PAIRWISE_KERNELS and q[unsafe_offset=_I_METRIC] == _PK_PRECOMPUTED:
        return _kprecomputed[DEVICE](a, q)
    var kind = _op_kind(op, q)
    if kind < 0 or kind >= PK_KIND_COUNT or kind == PK_POLYNOMIAL_REAL:
        raise Error("RuntimeError: " + who + ": unknown kernel code " + String(kind))
    var fname = _kname(kind)
    var poly = kind == PK_POLYNOMIAL
    var takes_gamma = kind != PK_LINEAR and kind != PK_COSINE and kind != PK_ADDITIVE_CHI2
    var takes_coef0 = poly or kind == PK_SIGMOID
    var named = op != DISTANCE_FN_PAIRWISE_KERNELS
    # pairwise_kernels passes its keywords to the kernel function: one it does not take is refused (the Python call's
    # words), unless filter_params drops it (scikit-learn's KERNEL_PARAMS)
    if not named and q[unsafe_offset=_I_FILTER] == 0:
        if q[unsafe_offset=_I_GGIVEN] != 0 and not takes_gamma:
            raise Error("TypeError: got an unexpected keyword argument 'gamma'")
        if q[unsafe_offset=_I_DGIVEN] != 0 and not poly:
            raise Error("TypeError: got an unexpected keyword argument 'degree'")
        if q[unsafe_offset=_I_CGIVEN] != 0 and not takes_coef0:
            raise Error("TypeError: got an unexpected keyword argument 'coef0'")
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    var has_y = a[unsafe_offset=_A_Y] != 0
    var n = q[unsafe_offset=_I_N] if has_y else m
    _min_shape(m, k)
    if has_y:
        _min_shape(n, q[unsafe_offset=_I_E])
        if q[unsafe_offset=_I_E] != k:
            raise Error("ValueError: Incompatible dimension for X and Y matrices: X.shape[1] == " + String(k)
                        + " while Y.shape[1] == " + String(q[unsafe_offset=_I_E]))
    _finite_check[DEVICE](a[unsafe_offset=_A_X], m * k, 1, "X", q[unsafe_offset=_I_XDTYPE])
    if has_y:
        _finite_check[DEVICE](a[unsafe_offset=_A_Y], n * k, 1, "Y", q[unsafe_offset=_I_YDTYPE])
    if kind == PK_CHI2 or kind == PK_ADDITIVE_CHI2:
        _nonnegative_check[DEVICE](a[unsafe_offset=_A_X], m * k, "X", q[unsafe_offset=_I_XDTYPE])
        if has_y:
            _nonnegative_check[DEVICE](a[unsafe_offset=_A_Y], n * k, "Y", q[unsafe_offset=_I_YDTYPE])
    # gamma: None is 1 / n_features (chi2: 1.0, not None-able), read once; scikit-learn's Python float 1.0 / k, the
    # float32 the kernel then multiplies by (NumPy's cast of a Python scalar into a float32 array)
    var gamma = Float32(1.0 / Float64(k))
    if kind == PK_CHI2:
        gamma = Float32(1.0)
    if takes_gamma and q[unsafe_offset=_I_GGIVEN] != 0:
        var g = f[unsafe_offset=_F_GAMMA]
        var open_low = kind == PK_LAPLACIAN or kind == PK_CHI2
        # scikit-learn's Interval(Real, 0, None, ...) excludes inf as well (its upper bound is open; audit w530-t4a)
        var g_inf = g == bitcast[DType.float64](UInt64(0x7FF0000000000000))
        if g != g or g < 0.0 or g_inf or (open_low and g == 0.0):
            var rng = String("(0, inf)") if open_low else String("[0, inf)")
            var tail = String("") if kind == PK_CHI2 else String(" or None")
            raise Error("ValueError: The 'gamma' parameter of " + fname + " must be a float in the range " + rng
                        + tail + ". Got " + _num(g) + " instead.")
        gamma = Float32(g)
    # coef0: any real (scikit-learn's Interval(Real, None, None)); 1 by default
    var coef0 = Float32(1.0)
    if takes_coef0 and (named or q[unsafe_offset=_I_CGIVEN] != 0):
        var c0 = f[unsafe_offset=_F_COEF0]
        # scikit-learn's Interval(Real, None, None, closed='neither'): NaN and both infinities refused (audit w530-t4a)
        var c0_inf = c0 == bitcast[DType.float64](UInt64(0x7FF0000000000000)) or c0 == bitcast[DType.float64](
            UInt64(0xFFF0000000000000))
        if c0 != c0 or c0_inf:
            raise Error("ValueError: The 'coef0' parameter of " + fname
                        + " must be a float in the range (-inf, inf). Got " + _num(c0) + " instead.")
        coef0 = Float32(c0)
    # degree: a real >= 1 (3 by default); a whole degree up to PK_MAX_INT_DEGREE is the repeated product, any other
    # the portable power (kernel_cells.mojo poly_real_cell)
    var degree = 0
    var degree_f = Float32(0)
    var whole = False
    var odd = False
    if poly:
        var dv = Float64(3.0)
        if named or q[unsafe_offset=_I_DGIVEN] != 0:
            dv = f[unsafe_offset=_F_DEGREE]
        # scikit-learn's Interval(Real, 1, None, closed='left'): NaN, below 1 and inf refused in its words (audit
        # w530-t4a: inf had words of our own)
        if dv != dv or dv < 1.0 or dv == bitcast[DType.float64](UInt64(0x7FF0000000000000)):
            raise Error("ValueError: The 'degree' parameter of polynomial_kernel must be a float in the range [1, inf). "
                        + "Got " + _num(dv) + " instead.")
        whole = _is_whole(dv)
        if whole and dv <= Float64(PK_MAX_INT_DEGREE):
            degree = Int(dv)
        else:
            kind = PK_POLYNOMIAL_REAL
            degree_f = Float32(dv)
            odd = whole and _is_odd(dv)
    # the kernel's scalar operands flushed ONCE here (a float32 gamma below the smallest normal reads as 0 on every
    # column), never per cell: kernel_cells.mojo's epilogues multiply them as given (audit w530-t4a)
    gamma = ftz(gamma)
    coef0 = ftz(coef0)
    var kp = _KPlan(a[unsafe_offset=_A_X], a[unsafe_offset=_A_Y] if has_y else a[unsafe_offset=_A_X], m, n, k, not has_y, gamma, coef0, degree, degree_f, whole,
                    odd, 0)
    var fields = List[ResultArray]()
    comptime if DEVICE:
        kp.lent = (_ON_X if on_device(q[unsafe_offset=_I_XDTYPE]) else 0) | (_ON_Y if has_y and on_device(q[unsafe_offset=_I_YDTYPE]) else 0)
        if kp.lent != 0:
            # lane w891: rows lent on the device: the matrix stays there (m and n are at least 1: `_min_shape`)
            var answer = DeviceAnswer(_dist_ctx(), 4 * m * n)
            _run_kernels[DEVICE](kind, kp, answer.address)
            fields.append(answer.field(_out_name(op), MEMBER_F32, _shape_of(2, m, n)))
            return result_mint(-1, fields^)
    var field = _f32_field(_out_name(op), 2, m, n)
    _run_kernels[DEVICE](kind, kp, Int(field.data.unsafe_ptr()))
    fields.append(field^)
    return result_mint(-1, fields^)


# ------------------------------------------------------------------------------------------------ the paired distances
@always_inline
def _paired_cell[METRIC: Int](x: DPtr, y: DPtr, off: Int, k: Int) -> Float32:
    """The distance of the pair (X[i], Y[i]) (rows at the same offset): distance_cells.mojo's row bodies, euclidean
    the root of `sqeuclidean_rows` (scikit-learn's row_norms(X - Y)), manhattan `cityblock_rows`, cosine
    `paired_cosine_rows` (its 0.5 ||normalize(x) - normalize(y)||^2)."""
    comptime if METRIC == PD_EUCLIDEAN:
        return ftz(identical_sqrt(sqeuclidean_rows(x, off, y, off, k)))
    elif METRIC == PD_CITYBLOCK:
        return cityblock_rows[False](x, off, y, off, k, x)
    elif METRIC == PD_JENSENSHANNON:
        return _js_cell(x, off, y, off, k)
    else:
        return paired_cosine_rows(x, off, y, off, k)


@always_inline
def _js_cell[ox: Origin, oy: Origin, //](
    x: Pointer[Float32, ox], xo: Int, y: Pointer[Float32, oy], yo: Int, k: Int
) -> Float32:
    """SciPy's Jensen-Shannon distance of the k values of x from `xo` and of y from `yo`, both columns' one body."""
    return jensenshannon_rows[True](x, xo, y, yo, k)


def _paired_kernel[METRIC: Int](o: DPtr, x: DPtr, y: DPtr, m_in: Int64, k_in: Int64):
    """One thread per pair (row i of X and of Y)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(m_in):
        o.unsafe_store(i, _paired_cell[METRIC](x, y, i * Int(k_in), Int(k_in)))


def _paired_of[DEVICE: Bool, METRIC: Int](x: Int, y: Int, m: Int, k: Int, dst: Int, lent: Int) raises:
    """The m pair distances into `dst` on this column: a task per pair across the host's cores, or the rows uploaded
    once, one launch, the vector downloaded once (`lent`, _ON_X and _ON_Y: the rows that are device memory, and `dst`
    with either)."""
    comptime if DEVICE:
        var ctx = _dist_ctx()
        var dx = lent_words[DType.float32](ctx, x, m * k, (lent & _ON_X) != 0)
        var dy = lent_words[DType.float32](ctx, y, m * k, (lent & _ON_Y) != 0)
        var dout = answer_words[DType.float32](ctx, dst, m, lent != 0)
        if m > 0:
            ctx.enqueue_function[_paired_kernel[METRIC]](dout.unsafe_ptr(), dx.unsafe_ptr(), dy.unsafe_ptr(),
                                                        Int64(m), Int64(k), grid_dim=_grid(m), block_dim=_TPB)
        answer_land(ctx, dout, dst, m, lent != 0, MEMBER_F32)
        ctx.synchronize()
        _ = dx^  # read by the launch: named after the synchronize (AGENTS.md part 6)
        _ = dy^
        _ = dout^
    else:
        var px = DPtr(unsafe_from_address=x)
        var py = DPtr(unsafe_from_address=y)
        var po = DPtr(unsafe_from_address=dst)

        def one(i: Int) {imm px, imm py, imm po, imm k}:
            po.unsafe_store(i, _paired_cell[METRIC](px, py, i * k, k))

        host_parallelize(one, m, m * (k if k > 0 else 1))


def _paired[DEVICE: Bool](op: Int, a: _I, q: _I, who: String) raises -> Int:
    """paired_distances and its three named forms: scikit-learn's check_paired_arrays (check_pairwise_arrays, then
    one shape), in its words, then the pair distances by the one distance body."""
    var metric = q[unsafe_offset=_I_METRIC]
    if op == DISTANCE_FN_PAIRED_EUCLIDEAN:
        metric = PD_EUCLIDEAN
    elif op == DISTANCE_FN_PAIRED_MANHATTAN:
        metric = PD_CITYBLOCK
    elif op == DISTANCE_FN_PAIRED_COSINE:
        metric = PD_COSINE
    if metric != PD_EUCLIDEAN and metric != PD_CITYBLOCK and metric != PD_COSINE:
        raise Error("RuntimeError: " + who + ": unknown paired metric code " + String(metric))
    if a[unsafe_offset=_A_Y] == 0:
        raise Error("RuntimeError: " + who + ": the request layout differs (no second array)")
    var m = q[unsafe_offset=_I_M]
    var k = q[unsafe_offset=_I_D]
    var n = q[unsafe_offset=_I_N]
    var e = q[unsafe_offset=_I_E]
    _min_shape(m, k)
    _min_shape(n, e)
    if e != k:
        raise Error("ValueError: Incompatible dimension for X and Y matrices: X.shape[1] == " + String(k)
                    + " while Y.shape[1] == " + String(e))
    _finite_check[DEVICE](a[unsafe_offset=_A_X], m * k, 1, "X", q[unsafe_offset=_I_XDTYPE])
    _finite_check[DEVICE](a[unsafe_offset=_A_Y], n * e, 1, "Y", q[unsafe_offset=_I_YDTYPE])
    if n != m:
        raise Error("ValueError: X and Y should be of same shape. They were respectively (" + String(m) + ", "
                    + String(k) + ") and (" + String(n) + ", " + String(e) + ") long.")
    var fields = List[ResultArray]()
    comptime if DEVICE:
        var lent = (_ON_X if on_device(q[unsafe_offset=_I_XDTYPE]) else 0) | (_ON_Y if on_device(q[unsafe_offset=_I_YDTYPE]) else 0)
        if lent != 0:
            # lane w891: rows lent on the device: their distances stay there (m is at least 1: `_min_shape`)
            var answer = DeviceAnswer(_dist_ctx(), 4 * m)
            _paired_by[DEVICE](metric, a[unsafe_offset=_A_X], a[unsafe_offset=_A_Y], m, k, answer.address, lent)
            fields.append(answer.field(String("distances"), MEMBER_F32, _shape_of(1, m, 0)))
            return result_mint(-1, fields^)
    var field = _f32_field(String("distances"), 1, m, 0)
    _paired_by[DEVICE](metric, a[unsafe_offset=_A_X], a[unsafe_offset=_A_Y], m, k, Int(field.data.unsafe_ptr()), 0)
    fields.append(field^)
    return result_mint(-1, fields^)


def _paired_by[DEVICE: Bool](metric: Int, x: Int, y: Int, m: Int, k: Int, dst: Int, lent: Int) raises:
    """`_paired_of` at the metric's compile-time instance, chosen once per call."""
    if metric == PD_EUCLIDEAN:
        _paired_of[DEVICE, PD_EUCLIDEAN](x, y, m, k, dst, lent)
    elif metric == PD_CITYBLOCK:
        _paired_of[DEVICE, PD_CITYBLOCK](x, y, m, k, dst, lent)
    else:
        _paired_of[DEVICE, PD_COSINE](x, y, m, k, dst, lent)


def _two_vectors[DEVICE: Bool](a: _I, q: _I, f: _F64P) raises -> Int:
    """scipy.spatial.distance.<metric>(u, v, ...) (lane w780): cdist's admission and cell for one row of each side. Ints:
    1 u's length, 3 v's, 4 the metric (the function row's constant), 5 correlation's centered, 19 / 32 the dtypes, 20 p's
    flag; floats 0 p; arrays 0 u, 1 v, 2 w, 3 V, 4 VI. Field distance (a float32 scalar). jensenshannon, which takes
    arrays of any rank, is `_jensenshannon`."""
    var metric = q[unsafe_offset=_I_METRIC]
    var who = "mojolearn.spatial.distance." + pd_metric_name(metric)
    if metric == PD_JENSENSHANNON:
        return _jensenshannon[DEVICE](a, q, f, who)
    var k = q[unsafe_offset=_I_D]
    if q[unsafe_offset=_I_E] != k:
        raise Error("ValueError: " + who + ": the vectors have different lengths, " + String(k) + " and "
                    + String(q[unsafe_offset=_I_E]))
    if metric == PD_CORRELATION and q[unsafe_offset=_I_SQUARED] == 0:
        metric = PD_COSINE  # SciPy's centered=False: the correlation of the vectors as they are
    var own = List[Int](capacity=DISTANCE_FN_INTS)  # the request read as cdist's of one row each
    for t in range(DISTANCE_FN_INTS):  # driver-loop: over the request's words
        own.append(q[unsafe_offset=t])
    own[_I_M] = 1
    own[_I_N] = 1
    own[_I_METRIC] = metric
    var pl = _Plan(_MODE_FULL)
    var held = _Held()
    var run = _prepare[DEVICE](DISTANCE_FN_CDIST, a, own.unsafe_ptr(), f, pl, held, who)
    pl.stays = False  # (one number: the host's, whatever the vectors lie in)
    var field = _f32_field(String("distance"), 0, 1, 0)
    _run_pairs[DEVICE](run, pl, Int(field.data.unsafe_ptr()), 0, List[Int]())
    held.keep()  # read through its addresses above: named after the run
    var fields = List[ResultArray]()
    fields.append(field^)
    return result_mint(-1, fields^)


# ---- jensenshannon(p, q, base, *, axis, keepdims) of arrays of any rank (lane w781): the lines of the two arrays along
# `axis`, NumPy's broadcast of their other axes. A LINE of the answer reads its k values of an array at `base + j * step`,
# both read from `words`: the rank, the axis, then per axis the answer's extent, p's step and q's step.

comptime _LINE_HEAD = 2


@always_inline
def _line_word[o: Origin, //](words: Pointer[Int64, o], line: Int, j: Int, which: Int) -> Int:
    """Where value j of line `line` stands in array `which` (0 p, 1 q)."""
    var rank = Int(words.unsafe_load(0))
    var axis = Int(words.unsafe_load(1))
    var left = line
    var at = j * Int(words.unsafe_load(_LINE_HEAD + 3 * axis + 1 + which))
    for back in range(rank):  # the axes, the last one fastest (at most 8)
        var r = rank - 1 - back
        if r == axis:
            continue
        var extent = Int(words.unsafe_load(_LINE_HEAD + 3 * r))
        at += (left % extent) * Int(words.unsafe_load(_LINE_HEAD + 3 * r + 1 + which))
        left //= extent
    return at


def _lines_kernel(src: DPtr, dst: DPtr, words: _I64P, k: Int64, cells: Int64, which: Int32):
    """The lines of one array as the rows of a matrix, one thread per value."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(cells):
        var line = t // Int(k)
        dst.unsafe_store(t, src.unsafe_load(_line_word(words, line, t - line * Int(k), Int(which))))


def _over_kernel(values: DPtr, count: Int64, by: Float32):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(count):
        values.unsafe_store(t, ftz(identical_div(values.unsafe_load(t), by)))


def _js_lines[od: MutOrigin, //, DEVICE: Bool](
    p: Int, q: Int, p_count: Int, q_count: Int, words: List[Int64], plain: Bool, m: Int, k: Int, over: Float32,
    dst: MutPointer[Float32, od], lent: Int, stays: Bool,
) raises:
    """The m distances of the lines into `dst`: the lines gathered into rows (`plain`: they are the arrays' rows
    already), the pair distances of the rows, and each over `over` (1: as they are). A GPU column uploads each array
    once and downloads the distances once (`lent`, _ON_X and _ON_Y: the arrays that are device memory; `stays`: `dst` is)."""
    if m == 0:
        return
    comptime if DEVICE:
        var ctx = _dist_ctx()
        var dp = lent_words[DType.float32](ctx, p, p_count, (lent & _ON_X) != 0)
        var dq = lent_words[DType.float32](ctx, q, q_count, (lent & _ON_Y) != 0)
        if not plain:
            var dw = transfer_upload_list[DType.int64](ctx, words, len(words), len(words))
            var rp = ctx.enqueue_create_buffer[DType.float32](max(m * k, 1))
            var rq = ctx.enqueue_create_buffer[DType.float32](max(m * k, 1))
            if k > 0:
                ctx.enqueue_function[_lines_kernel](dp.unsafe_ptr(), rp.unsafe_ptr(), dw.unsafe_ptr(), Int64(k),
                                                    Int64(m * k), Int32(0), grid_dim=_grid(m * k), block_dim=_TPB)
                ctx.enqueue_function[_lines_kernel](dq.unsafe_ptr(), rq.unsafe_ptr(), dw.unsafe_ptr(), Int64(k),
                                                    Int64(m * k), Int32(1), grid_dim=_grid(m * k), block_dim=_TPB)
            ctx.synchronize()
            swap(dp, rp)
            swap(dq, rq)
            _ = dw^  # read by the launches: named after the synchronize
            _ = rp^
            _ = rq^
        var dout = answer_words[DType.float32](ctx, Int(dst), m, stays)
        ctx.enqueue_function[_paired_kernel[PD_JENSENSHANNON]](dout.unsafe_ptr(), dp.unsafe_ptr(), dq.unsafe_ptr(),
                                                               Int64(m), Int64(k), grid_dim=_grid(m), block_dim=_TPB)
        if over != Float32(1.0):
            ctx.enqueue_function[_over_kernel](dout.unsafe_ptr(), Int64(m), over, grid_dim=_grid(m), block_dim=_TPB)
        answer_land(ctx, dout, Int(dst), m, stays, MEMBER_F32)
        ctx.synchronize()
        _ = dp^
        _ = dq^
        _ = dout^
    else:
        var px = DPtr(unsafe_from_address=p)
        var py = DPtr(unsafe_from_address=q)
        if plain:
            _js_host(px, py, 0, m, k, over, dst)
            return
        var pw = words.unsafe_ptr()
        var rows = List[Float32](unsafe_uninit_length=max(2 * m * k, 1))  # p's lines, then q's
        var pr = rows.unsafe_ptr()

        def gather(i: Int) {imm px, imm py, imm pr, imm pw, imm k, imm m}:
            for j in range(k):  # the pair's values
                pr.unsafe_store(i * k + j, px.unsafe_load(_line_word(pw, i, j, 0)))
                pr.unsafe_store((m + i) * k + j, py.unsafe_load(_line_word(pw, i, j, 1)))

        host_parallelize(gather, m, 2 * m * k)
        # (one list read as both operands: the untracked form, the list named again past the call)
        var lines = pr.unsafe_origin_cast[MutUntrackedOrigin]()
        _js_host(lines, lines, m * k, m, k, over, dst)
        _ = len(rows)


def _js_host[ox: Origin, oy: Origin, od: MutOrigin, //](
    x: Pointer[Float32, ox], y: Pointer[Float32, oy], y_begin: Int, m: Int, k: Int, over: Float32,
    dst: MutPointer[Float32, od],
):
    """The m distances of the rows of `x` and of `y` (its first at `y_begin`) over the host's cores."""

    def one(i: Int) {imm x, imm y, imm y_begin, imm dst, imm k, imm over}:
        var got = _js_cell(x, i * k, y, y_begin + i * k, k)
        dst.unsafe_store(i, ftz(identical_div(got, over)) if over != Float32(1.0) else got)

    host_parallelize(one, m, m * (k if k > 0 else 1))


def _jensenshannon[DEVICE: Bool](a: _I, q: _I, f: _F64P, who: String) raises -> Int:
    """scipy.spatial.distance.jensenshannon(p, q, base=None, *, axis=0, keepdims=False). Ints: 6 keepdims, 7 axis, 9 p's
    rank, 10 .. 17 its extents, 23 q's rank, 24 .. 31 its extents, 19 / 32 the dtypes, 21 base's flag; floats 1 base.
    Field distance (float32): a scalar for two vectors, else the broadcast shape without `axis` (`keepdims`: with an
    extent of 1 there). Two arrays of one rank, or of two ranks with a negative axis (the same axis from the end)."""
    var over = Float32(1.0)
    if q[unsafe_offset=_I_MVGIVEN] != 0:
        # the divergence in another base: over log(base) before the root
        var base = f[unsafe_offset=_F_MV]
        if not (base > 1.0):
            raise Error("ValueError: " + who + ": base must be above 1, got " + String(base))
        over = Float32(sqrt(identical_log64(base)))
    var rp = q[unsafe_offset=_I_RANK]
    var rq = q[unsafe_offset=_I_ORANK]
    var rank = max(rp, rq)
    var given = q[unsafe_offset=_I_FORCE]
    var low = min(rp, rq)
    if given >= low or given < -low:
        raise Error("ValueError: axis " + String(given) + " is out of bounds for array of dimension " + String(low))
    if rp != rq and given >= 0:
        raise Error("ValueError: " + who + ": p has " + String(rp) + " dimensions and q " + String(rq)
                    + ": count axis from the end (a negative axis), so it is the same one in both")
    var axis = given if given >= 0 else given + rank
    # the answer's extents and each array's steps, the last axis first
    var extents = List[Int](length=rank, fill=1)
    var steps_p = List[Int](length=rank, fill=0)
    var steps_q = List[Int](length=rank, fill=0)
    var p_count = 1
    var q_count = 1
    var plain = axis == rank - 1 and rp == rq
    for back in range(rank):  # driver-loop: over the axes (at most 8)
        var r = rank - 1 - back
        var ep = q[unsafe_offset=_I_EXT + rp - 1 - back] if back < rp else 1
        var eq = q[unsafe_offset=_I_OEXT + rq - 1 - back] if back < rq else 1
        if ep != eq:
            if r == axis:
                raise Error("ValueError: " + who + ": the vectors have different lengths, " + String(ep) + " and "
                            + String(eq))
            if ep != 1 and eq != 1:
                raise Error("ValueError: " + who + ": the shapes of p and q do not broadcast: extents " + String(ep)
                            + " and " + String(eq))
            plain = False
        extents[r] = ep if eq == 1 else eq
        steps_p[r] = p_count if ep != 1 else 0
        steps_q[r] = q_count if eq != 1 else 0
        p_count *= ep
        q_count *= eq
    var k = extents[axis]
    var words: List[Int64] = [Int64(rank), Int64(axis)]
    var shape = List[Int]()
    var m = 1
    for r in range(rank):  # driver-loop: over the axes (at most 8)
        words.append(Int64(extents[r]))
        words.append(Int64(steps_p[r]))
        words.append(Int64(steps_q[r]))
        if r != axis:
            shape.append(extents[r])
            m *= extents[r]
        elif q[unsafe_offset=_I_AXIS] != 0:
            shape.append(1)
    var hx = List[Float32]()
    var hy = List[Float32]()
    var x = _float_rows[DEVICE](a[unsafe_offset=_A_X], q[unsafe_offset=_I_XDTYPE], p_count, hx)
    var y = _float_rows[DEVICE](a[unsafe_offset=_A_Y], q[unsafe_offset=_I_YDTYPE], q_count, hy)
    var fields = List[ResultArray]()
    var lent = 0
    comptime if DEVICE:
        lent = (_ON_X if on_device(q[unsafe_offset=_I_XDTYPE]) else 0) | (_ON_Y if on_device(q[unsafe_offset=_I_YDTYPE]) else 0)
        if lent != 0 and len(shape) > 0 and m > 0:
            # lane w891: an array lent on the device: the lines' distances stay there (one number is the host's)
            var answer = DeviceAnswer(_dist_ctx(), 4 * m)
            _js_lines[DEVICE](x, y, p_count, q_count, words, plain, m, k, over,
                              DPtr(unsafe_from_address=answer.address), lent, True)
            _ = len(hx)
            _ = len(hy)
            fields.append(answer.field(String("distance"), MEMBER_F32, shape))
            return result_mint(-1, fields^)
    var data = List[UInt8](unsafe_uninit_length=max(m * 4, 8))
    _js_lines[DEVICE](x, y, p_count, q_count, words, plain, m, k, over, data.unsafe_ptr().unsafe_bitcast[Float32](), lent, False)
    _ = len(hx)  # read through their addresses above: named after the run
    _ = len(hy)
    fields.append(result_shaped(String("distance"), MEMBER_F32, shape, data^))
    return result_mint(-1, fields^)


# ------------------------------------------------------------------------------------------------ the entry
def _who(op: Int) -> String:
    if op == DISTANCE_FN_CDIST:
        return "mojolearn.spatial.distance.cdist"
    if op == DISTANCE_FN_PDIST:
        return "mojolearn.spatial.distance.pdist"
    if op == DISTANCE_FN_SQUAREFORM:
        return "mojolearn.spatial.distance.squareform"
    if op == DISTANCE_FN_PAIRWISE:
        return "mojolearn.metrics.pairwise_distances"
    if op == DISTANCE_FN_EUCLIDEAN:
        return "mojolearn.metrics.euclidean_distances"
    if op == DISTANCE_FN_MANHATTAN:
        return "mojolearn.metrics.pairwise.manhattan_distances"
    if op == DISTANCE_FN_COSINE:
        return "mojolearn.metrics.pairwise.cosine_distances"
    if op == DISTANCE_FN_HAVERSINE:
        return "mojolearn.metrics.pairwise.haversine_distances"
    if op == DISTANCE_FN_NAN_EUCLIDEAN:
        return "mojolearn.metrics.nan_euclidean_distances"
    if op == DISTANCE_FN_ARGMIN:
        return "mojolearn.metrics.pairwise_distances_argmin"
    if op == DISTANCE_FN_ARGMIN_MIN:
        return "mojolearn.metrics.pairwise_distances_argmin_min"
    if op == DISTANCE_FN_CHUNKED:
        return "mojolearn.metrics.pairwise_distances_chunked"
    if op == DISTANCE_FN_PAIRWISE_KERNELS:
        return "mojolearn.metrics.pairwise_kernels"
    if op == DISTANCE_FN_PAIRED:
        return "mojolearn.metrics.pairwise.paired_distances"
    if op == DISTANCE_FN_PAIRED_EUCLIDEAN:
        return "mojolearn.metrics.pairwise.paired_euclidean_distances"
    if op == DISTANCE_FN_PAIRED_MANHATTAN:
        return "mojolearn.metrics.pairwise.paired_manhattan_distances"
    if op == DISTANCE_FN_PAIRED_COSINE:
        return "mojolearn.metrics.pairwise.paired_cosine_distances"
    return "mojolearn.metrics.pairwise." + _kname(_named_kind(op))


def _operation[DEVICE: Bool](op: Int, a: _I, q: _I, f: _F64P) raises -> Int:
    var who = _who(op)
    if op == DISTANCE_FN_SQUAREFORM:
        return _squareform[DEVICE](a, q)
    if a[unsafe_offset=_A_X] == 0 and q[unsafe_offset=_I_M] * q[unsafe_offset=_I_D] > 0:
        raise Error("RuntimeError: " + who + ": the request layout differs (no first array)")
    if op == DISTANCE_FN_TWO_VECTORS:
        return _two_vectors[DEVICE](a, q, f)
    if op >= DISTANCE_FN_PAIRWISE_KERNELS and op <= DISTANCE_FN_CHI2_KERNEL:
        return _kernels[DEVICE](op, a, q, f, who)
    if op >= DISTANCE_FN_PAIRED:
        return _paired[DEVICE](op, a, q, who)
    if op == DISTANCE_FN_ARGMIN or op == DISTANCE_FN_ARGMIN_MIN:
        return _argmin[DEVICE](op, a, q, f, who)
    if op == DISTANCE_FN_CHUNKED:
        return _chunked[DEVICE](a, q, f, who)
    return _distances[DEVICE](op, a, q, f, who)


def distance_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                 result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.spatial.distance.v1" on the column DEVICE names (module note)."""
    try:
        if (na != DISTANCE_FN_ADDRESSES or np != DISTANCE_FN_INTS or nf != DISTANCE_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: mojolearn distance entry: the request layout differs")
        if operation < 0 or operation >= DISTANCE_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn distance entry: unknown operation " + String(operation))
        var word = _operation[DEVICE](operation, _I(unsafe_from_address=aa), _I(unsafe_from_address=pp),
                                      _F64P(unsafe_from_address=ff))
        _I(unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
