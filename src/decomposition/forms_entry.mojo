# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ESTIMATOR FUNCTION FORMS' TYPED ENTRY (lane w520-s3a, 2026-12-20; docs/plans/SKLEARN_ALIGNMENT_2026-12-20.md
section A.2 "Function forms of estimators we have"): scikit-learn 1.9.1's functions that construct a class, fit it once
and return some of its fitted attributes, for the classes of ours in sklearn.cluster, sklearn.decomposition, sklearn.covariance and
sklearn.manifold. NECESSARY DUPLICATES (AGENTS.md "No duplicates"): scikit-learn itself has both the class and the
function; ONE BODY: each operation makes its class BY NAME with the function's settings and fits it once
(core/estimator_form.mojo `EstimatorForm`), so `k_means(X, 3)` and `KMeans(3).fit(X)` run the same member and give the
same words. Routed by decomposition/function_rows_f7.mojo (table mojolearn.estimator_forms.v1).

  op  public name                   class (scikit-learn's own body)            returns (in scikit-learn's order)
  0   cluster.k_means               KMeans                                     cluster_centers_, labels_, inertia_
                                                                               [, n_iter_ with return_n_iter]
  1   cluster.dbscan                DBSCAN                                     core_sample_indices_, labels_
  2   cluster.affinity_propagation  AffinityPropagation(affinity='precomputed') cluster_centers_indices_, labels_
                                                                               [, n_iter_]
  3   cluster.mean_shift            MeanShift                                  cluster_centers_, labels_
  4   cluster.spectral_clustering   SpectralClustering(affinity='precomputed') labels_
  5   cluster.compute_optics_graph  OPTICS                                     ordering_, core_distances_,
                                                                               reachability_, predecessor_
  6   cluster.ward_tree             AgglomerativeClustering(linkage='ward',     children_, n_connected_components_,
                                    compute_full_tree=True)                    n_leaves_, None [, distances_]
  7   cluster.linkage_tree          AgglomerativeClustering(compute_full_tree)  as ward_tree
  8   decomposition.dict_learning   DictionaryLearning (its fit_transform)     code, components_, error_ [, n_iter_]
  9   decomposition.dict_learning_online
                                    MiniBatchDictionaryLearning                [transform(X),] components_
  10  decomposition.non_negative_factorization
                                    NMF (its fit_transform)                    W, components_, n_iter_
  11  manifold.locally_linear_embedding
                                    LocallyLinearEmbedding                     embedding_, reconstruction_error_
  12  manifold.smacof               MDS(metric='precomputed')                  embedding_, stress_ [, n_iter_]
  13  decomposition.fastica         FastICA (fit_transform with compute_sources) whitening_ (K), _unmixing (W), S
                                                                               [, mean_][, n_iter_]
  14  covariance.fast_mcd           MinCovDet (its fast_mcd step)              raw_location_, raw_covariance_,
                                                                               raw_support_, _raw_dist
  15  covariance.graphical_lasso    GraphicalLasso(covariance='precomputed')   covariance_, precision_ [, costs_]
                                                                               [, n_iter_]

THE REQUEST (FORMS_ADDRESSES 6, FORMS_INTS 32, FORMS_FLOATS 6; all words borrowed until return):
  addresses 0 the data (float32 n x d: X, or S / affinity / dissimilarities, n x n), 1 sample_weight (float32 n; 0
            none), 2 the first optional matrix (float32: mean_shift's seeds, NMF's W, dict_init, smacof's init; k_means'
            init given as an array: the union's lent float64 elements, their count in ints 2), 3 the second (float32:
            NMF's H, dict_learning's code_init), 4 affinity_propagation's preference per sample (the union's lent
            float64 elements, their count in ints 7), 5 reserved. A dict parameter (lane w849: metric_params, fun_args)
            takes two free addresses, its numbers and its keys (`_Settings.put_dict`); the trees' connectivity is at 2
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")
  ints      0 n, 1 d, 2 3 the rows and columns of address 2 (k_means: the element count in 2), 4 5 of address 3, 6 X's dtype word (`_FormX`), 7 the element count of address 4;
            8 .. the operation's parameters (each operation's `_op_*` names its words), every enum as the code of the
            function row's spellings, every int-or-None with its given flag
  floats    0 .. the operation's float parameters

CARE: once per call: one construction by name, one fit (the class's own program, parallel inside), one read per
returned attribute, one free (core/estimator_form.mojo). An optional matrix the class takes as a parameter (KMeans'
starting centers, MeanShift's seeds, dict_init, code_init, NMF's W and H, the preference) is widened to float64 once
(the parameter's value form, as the C library's own construction receives it). Nothing per row or element here.
State: none kept between calls.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import (
    MemberMatrix, MEMBER_OP_TRANSFORM, MEMBER_OP_IMPORT, MEMBER_IMPORT_DONE, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY,
    member_new, member_call, member_call_of, member_free,
)
# lane w925a: X lent on the device (`_FormX`, `_nmf_fixed_h`)
from core.device_array_rule import DEVICE_ARRAY_OWN
from core.device_lent import LentSlots, lent_home
from core.device_route import DEVICE_ARRAY_WORDS, VENDOR_METAL
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.estimator_form import _take_fields
from core.member_abi import MEMBER_HOME_HANDOFF, MEMBER_OP_CAPABILITIES, MEMBER_OP_FIT
from core.member_device_io import member_device_x
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.verify_c import verify_c_call, verify_c_fit, verify_c_member_reads, verify_c_result_free
# lane w849: non_negative_factorization(update_H=False) runs the NMF member's transform on a given H
from core.member_families import MEMBER_FAMILY_XDECOMP
from core.member_route_rule import MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.member_route_resolve import member_route
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_NONE
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
)
from core.fn_words import fn_given, fn_word_int
from core.estimator_form import EstimatorForm
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.lent_options import lent_options  # lane w849: a dict parameter (metric_params, fun_args)
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER, MEMBER_NOTICE_CATEGORY_RUNTIME
# audit w736a: NMF's max_iter warning; lane w734: graphical_lasso's convergence warning
from core.result_array import result_notices_append
from core.result_store import ResultArray, result_mint
from core.result_words import result_words

comptime FORMS_ABI = "mojolearn.estimator_forms.v1"
comptime FORMS_K_MEANS = 0
comptime FORMS_DBSCAN = 1
comptime FORMS_AFFINITY_PROPAGATION = 2
comptime FORMS_MEAN_SHIFT = 3
comptime FORMS_SPECTRAL_CLUSTERING = 4
comptime FORMS_COMPUTE_OPTICS_GRAPH = 5
comptime FORMS_WARD_TREE = 6
comptime FORMS_LINKAGE_TREE = 7
comptime FORMS_DICT_LEARNING = 8
comptime FORMS_DICT_LEARNING_ONLINE = 9
comptime FORMS_NMF = 10
comptime FORMS_LLE = 11
comptime FORMS_SMACOF = 12
comptime FORMS_FASTICA = 13
comptime FORMS_FAST_MCD = 14
comptime FORMS_GRAPHICAL_LASSO = 15
comptime FORMS_OPERATION_COUNT = 16
comptime FORMS_ADDRESSES = 6
comptime FORMS_INTS = 32
comptime FORMS_FLOATS = 6
#: The operation list a later tool reads (code, public name, the class it runs).
comptime FORMS_OPERATIONS = "0 k_means KMeans;1 dbscan DBSCAN;2 affinity_propagation AffinityPropagation;3 mean_shift MeanShift;4 spectral_clustering SpectralClustering;5 compute_optics_graph OPTICS;6 ward_tree AgglomerativeClustering;7 linkage_tree AgglomerativeClustering;8 dict_learning DictionaryLearning;9 dict_learning_online MiniBatchDictionaryLearning;10 non_negative_factorization NMF;11 locally_linear_embedding LocallyLinearEmbedding;12 smacof MDS;13 fastica FastICA;14 fast_mcd MinCovDet;15 graphical_lasso GraphicalLasso"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _none(var name: String) -> ResultArray:
    """Python's None as a returned field (MOJOLEARN_DTYPE_NONE: no element; core/answer_fields.mojo `answer_none`'s form,
    written here so this entry does not compile the attribute reader's closure into its unit)."""
    return ResultArray(name^, MEMBER_NONE, 0, 0, 0, List[UInt8]())


# the shape words (ints 0 .. 7) and the first parameter word
comptime _N = 0
comptime _D = 1
comptime _M2_ROWS = 2
comptime _M2_COLS = 3
comptime _M3_ROWS = 4
comptime _M3_COLS = 5
comptime _X_DTYPE = 6  # X's dtype word where its row may be lent on the device (`_FormX`); 0 elsewhere
comptime _P_ROWS = 7
comptime _I = 8
#: the dtype word of the rows a form lends its class (autograd/function_lend.mojo `fn_lend_word`)
comptime _LENT_X = MEMBER_F32 | DEVICE_ARRAY_BIT | DEVICE_ARRAY_OWN


# ---------------------------------------------------------------- the values a class's constructor reads


struct _Settings(Movable):
    """The keys and values one class is made with (core/member_host_door.mojo `member_host_new_named`)."""
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()

    def put_int(mut self, var key: String, value: Int):
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), String("")))

    def put_int_or_none(mut self, var key: String, q: _IntP, slot: Int, flag: Int):
        """An int-or-None param: its word when its given flag is set, else None."""
        if fn_given(q, flag):
            self.put_int(key^, fn_word_int(q, slot))
        else:
            self.put_none(key^)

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

    def put_matrix(mut self, var key: String, address: Int, rows: Int, cols: Int):
        """A float32 matrix lent by address as the parameter's array value (float64 elements, row-major); not given
        (address 0): None."""
        if address == 0:
            self.put_none(key^)
            return
        self.keys.append(key^)
        self.values.append(_array_value(address, rows, cols))

    def put_dict(mut self, var key: String, a: _IntP, q: _IntP, at: Int, count: Int) raises:
        """A dict parameter (lane w849): its numbers lent at address `at`, their keys at `at` + 1 (core/lent_options.mojo:
        "aux_keys"), the two lengths in ints `count` and `count` + 1; None: the class's own default, no dict."""
        var given = lent_options(a[at], a[at + 1], q[count], q[count + 1])
        if not given.given:
            return
        self.keys.append(key^)
        self.values.append(SchemaValue(SCHEMA_VALUE_DICT, given.values.copy(), 0, given.keys.copy()))


def _array_value(address: Int, rows: Int, cols: Int) -> SchemaValue:
    """A float32 matrix (cols > 0) or vector (cols 0) as an ARRAY value, widened once."""
    var count = rows * max(cols, 1)
    var numbers = List[Float64](capacity=max(count, 0))
    var src = _F32P(unsafe_from_address=address)
    for k in range(count):  # small-loop(one parameter array: starting centers, seeds, W / H, a dictionary, once per call)
        numbers.append(Float64(src[k]))
    return SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())


def _lent_value(address: Int, count: Int, cols: Int) -> SchemaValue:
    """A union param's array form, lent as `count` float64 elements (the function call's {"address": k} pack, its
    count by "aux_counts"), as an ARRAY value of `cols` columns (0: a vector)."""
    var numbers = List[Float64](capacity=max(count, 0))
    var src = _F64P(unsafe_from_address=address)
    for k in range(count):  # small-loop(one parameter array: starting centers or a preference vector, once per call)
        numbers.append(src[k])
    return SchemaValue(SCHEMA_VALUE_ARRAY, numbers^, cols, List[String]())


@always_inline
def _spelling(code: Int, var names: List[String]) raises -> String:
    """The function row's spelling of enum code `code` (the order of its "spellings" codes)."""
    if code < 0 or code >= len(names):
        raise Error("RuntimeError: mojolearn estimator forms: enum code " + String(code) + " is not one of "
            + String(len(names)))
    return names[code].copy()


@always_inline
def _x(a: _IntP, q: _IntP) -> MemberMatrix:
    return MemberMatrix(a[0], q[_N], q[_D], MEMBER_F32)


struct _FormX(Movable):
    """The X of one operation of a form's class: the caller's host words, or float32 rows lent on the device (lane w925a;
    ints 6 is X's dtype word). The class is asked, as a session asks it of an estimator of its own (core/verify_c.mojo
    `verify_c_member_reads`), whether it reads that operation's rows where they lie; it is then lent the record a
    session lends, and its member tests them there before its state changes. Rows it reads on the host come home once.
    Named after the operation. One bit test and two empty lists for host rows."""
    var record: List[Int64]
    var home: List[Float32]
    var view: MemberMatrix

    def __init__(out self, form: EstimatorForm, a: _IntP, q: _IntP, operation: Int = MEMBER_OP_FIT) raises:
        self.record = List[Int64]()
        self.home = List[Float32]()
        self.view = _x(a, q)
        if not on_device(q[_X_DTYPE]) or q[_N] * q[_D] <= 0:
            return
        if not verify_c_member_reads(form.family, form.state, operation, -1):
            self.home = lent_home(a[0], q[_N] * q[_D])
            self.view.data = Int(self.home.unsafe_ptr())
            return
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            sequence_ctx().synchronize()  # the member copies the words on its own queue
        self.record = List[Int64](length=DEVICE_ARRAY_WORDS, fill=Int64(0))
        self.record[0] = Int64(a[0])
        self.record[1] = Int64(MEMBER_F32)
        self.record[2] = 2
        self.record[3] = Int64(MEMBER_ROUTE_VENDOR)
        self.record[6] = Int64(q[_N])  # the extents
        self.record[7] = Int64(q[_D])
        self.record[14] = Int64(4 * q[_D])  # the byte strides
        self.record[15] = 4
        self.view.data = Int(self.record.unsafe_ptr())

    def fit(self, mut form: EstimatorForm, fit_output: Int, dst: MemberMatrix, keys: List[String],
            values: List[SchemaValue]) raises:
        """`EstimatorForm.fit` on these rows alone (no y, no weights)."""
        if len(self.record) == 0:
            form.fit(self.view, MemberMatrix(), MemberMatrix(), fit_output, dst, keys, values)
            return
        if fit_output == 0:
            verify_c_fit(form.family, form.state, self.view.data, self.view.rows, self.view.cols, _LENT_X, 0, 0, 0,
                         MEMBER_F32, 0, 0, MEMBER_F32, 0, 0, keys, values)
            return
        var shape: List[Int64] = [Int64(dst.rows), Int64(dst.cols)]
        var handle = verify_c_call(form.family, form.state, MEMBER_OP_FIT, self.view.data, self.view.rows, self.view.cols,
                                   _LENT_X, 0, 0, 0, MEMBER_F32, 0, 0, MEMBER_F32, keys, values, List[String](),
                                   List[Int](), List[Int64](), List[Int](), List[Int64](), dst.data, 2,
                                   Int(shape.unsafe_ptr()), MEMBER_F32, fit_output)
        _ = len(shape)  # read through its address during the call (AGENTS.md part 6)
        verify_c_result_free(handle)

    def transform(self, mut form: EstimatorForm, var name: String, mut fields: List[ResultArray]) raises:
        """The class's transform of these rows, as the field `name`."""
        if len(self.record) == 0:
            form.call(MEMBER_OP_TRANSFORM, self.view, name, fields)
            return
        var handle = verify_c_call(form.family, form.state, MEMBER_OP_TRANSFORM, self.view.data, self.view.rows,
                                   self.view.cols, _LENT_X, 0, 0, 0, MEMBER_F32, 0, 0, MEMBER_F32, List[String](),
                                   List[SchemaValue](), List[String](), List[Int](), List[Int64](), List[Int](),
                                   List[Int64](), 0, 0, 0, 0, 0)
        _take_fields(handle, String(""), name, fields)

    def keep(self):
        """Named after the operation that read the rows."""
        pass


@always_inline
def _weights(a: _IntP, q: _IntP) -> MemberMatrix:
    if a[1] == 0:
        return MemberMatrix()
    return MemberMatrix(a[1], q[_N], 1, MEMBER_F32)


@always_inline
def _random_state(mut s: _Settings, q: _IntP, slot: Int):
    """random_state: an int, or None (its given flag at slot + 1): the class's own None (the fixed seed 0, AGENTS.md
    "Unseeded calls")."""
    s.put_int_or_none(String("random_state"), q, slot, slot + 1)


def _float32_field(var name: String, var data: List[Float32], rows: Int, cols: Int) -> ResultArray:
    """A float32 matrix the entry wrote (a fit_transform's output) as a RESULT field."""
    var count = rows * cols
    var bytes = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    if count > 0:
        var dst = _F32P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        for k in range(count):  # small-loop(one output's words, one copy per call)
            dst[k] = data[k]
    return ResultArray(name^, MEMBER_F32, 2, rows, cols, bytes^)


# ---------------------------------------------------------------- the operations


def _op_k_means(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """k_means(X, n_clusters, *, sample_weight, init, n_init, max_iter, verbose, tol, random_state, copy_x, algorithm,
    return_n_iter). ints 8 n_clusters, 9 init's spelling (0 'k-means++', 1 'random'), 10 n_init (0 'auto'), 11
    max_iter, 12 13 random_state, 14 algorithm (0 lloyd, 1 elkan), 15 return_n_iter, 16 init's form (0 a spelling, 1
    the starting centers at address 2); floats 0 tol."""
    var s = _Settings()
    s.put_int(String("n_clusters"), fn_word_int(q, _I))
    if fn_word_int(q, _I + 8) == 1 and a[2] != 0:
        # init given as the starting centers (the union's array form: float64 elements, their count in ints 2, as
        # many columns as X)
        s.keys.append(String("init"))
        s.values.append(_lent_value(a[2], q[_M2_ROWS], q[_D]))
    else:
        s.put_text(String("init"), _spelling(fn_word_int(q, _I + 1), [String("k-means++"), String("random")]))
    var n_init = fn_word_int(q, _I + 2)
    if n_init == 0:
        s.put_text(String("n_init"), String("auto"))
    else:
        s.put_int(String("n_init"), n_init)
    s.put_int(String("max_iter"), fn_word_int(q, _I + 3))
    s.put_float(String("tol"), f[0])
    _random_state(s, q, _I + 4)
    s.put_text(String("algorithm"), _spelling(fn_word_int(q, _I + 6), [String("lloyd"), String("elkan")]))
    var form = EstimatorForm(String("KMeans"), String("k_means"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), _weights(a, q), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    form.attribute(String("cluster_centers_"), String("centroid"), fields)
    form.attribute(String("labels_"), String("label"), fields)
    form.attribute(String("inertia_"), String("inertia"), fields)
    if q[_I + 7] != 0:
        form.attribute(String("n_iter_"), String("best_n_iter"), fields)


def _op_dbscan(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """dbscan(X, eps, *, min_samples, metric, metric_params, algorithm, leaf_size, p, sample_weight, n_jobs). ints 8
    min_samples, 9 metric (codes below), 10 algorithm (0 auto, 1 ball_tree, 2 kd_tree, 3 brute), 11 leaf_size, 12 p's
    given flag; floats 0 eps, 1 p; metric_params at addresses 2 and 3, its lengths in ints 2 and 3 (`put_dict`)."""
    var s = _Settings()
    s.put_float(String("eps"), f[0])
    s.put_int(String("min_samples"), fn_word_int(q, _I))
    s.put_text(String("metric"), _spelling(fn_word_int(q, _I + 1), [String("minkowski"), String("euclidean"),
        String("l2"), String("manhattan"), String("l1"), String("cityblock"), String("cosine"), String("precomputed"),
        String("seuclidean"), String("mahalanobis")]))
    s.put_dict(String("metric_params"), a, q, 2, _M2_ROWS)
    s.put_text(String("algorithm"), _spelling(fn_word_int(q, _I + 2), [String("auto"), String("ball_tree"),
        String("kd_tree"), String("brute")]))
    s.put_int(String("leaf_size"), fn_word_int(q, _I + 3))
    if fn_given(q, _I + 4):
        s.put_float(String("p"), f[1])
    else:
        s.put_none(String("p"))
    var form = EstimatorForm(String("DBSCAN"), String("dbscan"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), _weights(a, q), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    form.attribute(String("core_sample_indices_"), String("core_sample_indices"), fields)
    form.attribute(String("labels_"), String("labels"), fields)


def _op_affinity_propagation(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """affinity_propagation(S, *, preference, convergence_iter, max_iter, damping, copy, verbose, return_n_iter,
    random_state). ints 8 preference given (0 None, 1 the scalar in floats 0, 2 one value per sample at address 4),
    9 convergence_iter, 10 max_iter, 11 return_n_iter, 12 13 random_state; floats 0 preference, 1 damping."""
    var s = _Settings()
    s.put_text(String("affinity"), String("precomputed"))
    var mode = fn_word_int(q, _I)
    if mode == 2 and a[4] != 0:
        s.keys.append(String("preference"))
        s.values.append(_lent_value(a[4], q[_P_ROWS], 0))
    elif mode == 1:
        s.put_float(String("preference"), f[0])
    else:
        s.put_none(String("preference"))
    s.put_int(String("convergence_iter"), fn_word_int(q, _I + 1))
    s.put_int(String("max_iter"), fn_word_int(q, _I + 2))
    s.put_float(String("damping"), f[1])
    _random_state(s, q, _I + 4)
    var form = EstimatorForm(String("AffinityPropagation"), String("affinity_propagation"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), MemberMatrix(), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    form.attribute(String("cluster_centers_indices_"), String("cluster_centers_indices"), fields)
    form.attribute(String("labels_"), String("labels"), fields)
    if q[_I + 3] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)


def _op_mean_shift(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """mean_shift(X, *, bandwidth, seeds, bin_seeding, min_bin_freq, cluster_all, max_iter, n_jobs). ints 8
    bandwidth's given flag, 9 bin_seeding, 10 min_bin_freq, 11 cluster_all, 12 max_iter; floats 0 bandwidth; seeds at
    address 2."""
    var s = _Settings()
    if fn_given(q, _I):
        s.put_float(String("bandwidth"), f[0])
    else:
        s.put_none(String("bandwidth"))
    s.put_matrix(String("seeds"), a[2], q[_M2_ROWS], q[_M2_COLS])
    s.put_flag(String("bin_seeding"), q[_I + 1])
    s.put_int(String("min_bin_freq"), fn_word_int(q, _I + 2))
    s.put_flag(String("cluster_all"), q[_I + 3])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 4))
    var form = EstimatorForm(String("MeanShift"), String("mean_shift"), s.keys, s.values)
    var x = _FormX(form, a, q)
    x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    form.attribute(String("cluster_centers_"), String("cluster_centers"), fields)
    form.attribute(String("labels_"), String("labels"), fields)


def _op_spectral_clustering(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """spectral_clustering(affinity, *, n_clusters, n_components, eigen_solver, random_state, n_init, eigen_tol,
    assign_labels, verbose). ints 8 n_clusters, 9 10 n_components and its given flag, 11 12 random_state, 13 n_init,
    14 eigen_tol is 'auto', 15 assign_labels (0 kmeans, 1 discretize, 2 cluster_qr), 16 eigen_solver (0 None or
    'arpack', one solver; 1 'lobpcg'; lane w709); floats 0 eigen_tol."""
    var s = _Settings()
    s.put_text(String("affinity"), String("precomputed"))
    s.put_int(String("n_clusters"), fn_word_int(q, _I))
    s.put_int_or_none(String("n_components"), q, _I + 1, _I + 2)
    _random_state(s, q, _I + 3)
    s.put_int(String("n_init"), fn_word_int(q, _I + 5))
    if q[_I + 6] != 0:
        s.put_text(String("eigen_tol"), String("auto"))
    else:
        s.put_float(String("eigen_tol"), f[0])
    s.put_text(String("assign_labels"), _spelling(fn_word_int(q, _I + 7), [String("kmeans"), String("discretize"),
        String("cluster_qr")]))
    if q[_I + 8] != 0:
        s.put_text(String("eigen_solver"), String("lobpcg"))
    var form = EstimatorForm(String("SpectralClustering"), String("spectral_clustering"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), MemberMatrix(), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    form.attribute(String("labels_"), String("labels"), fields)


def _op_compute_optics_graph(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """compute_optics_graph(X, *, min_samples, max_eps, metric, p, metric_params, algorithm, leaf_size, n_jobs). ints
    8 min_samples is a fraction (floats 0 holds it; else ints 9), 9 min_samples, 10 metric (codes below), 11
    algorithm (0 auto, 1 ball_tree, 2 kd_tree, 3 brute), 12 leaf_size; floats 0 min_samples' fraction, 1 max_eps, 2
    p; metric_params at addresses 2 and 3, its lengths in ints 2 and 3 (`put_dict`)."""
    var s = _Settings()
    if q[_I] != 0:
        s.put_float(String("min_samples"), f[0])
    else:
        s.put_int(String("min_samples"), fn_word_int(q, _I + 1))
    s.put_float(String("max_eps"), f[1])
    s.put_text(String("metric"), _spelling(fn_word_int(q, _I + 2), [String("minkowski"), String("euclidean"),
        String("l2"), String("manhattan"), String("cityblock"), String("l1"), String("chebyshev"), String("infinity"),
        String("cosine"), String("precomputed")]))
    s.put_float(String("p"), f[2])
    s.put_dict(String("metric_params"), a, q, 2, _M2_ROWS)
    s.put_text(String("algorithm"), _spelling(fn_word_int(q, _I + 3), [String("auto"), String("ball_tree"),
        String("kd_tree"), String("brute")]))
    s.put_int(String("leaf_size"), fn_word_int(q, _I + 4))
    var form = EstimatorForm(String("OPTICS"), String("compute_optics_graph"), s.keys, s.values)
    var x = _FormX(form, a, q)
    x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    form.attribute(String("ordering_"), String("ordering_"), fields)
    form.attribute(String("core_distances_"), String("core_distances_"), fields)
    form.attribute(String("reachability_"), String("reachability_"), fields)
    form.attribute(String("predecessor_"), String("predecessor_"), fields)


#: scikit-learn's warning of an n_clusters without a connectivity matrix (sklearn/cluster/_agglomerative.py, ward_tree and
#: linkage_tree)
comptime _TREE_PARTIAL: StaticString = "Partial build of the tree is implemented only for structured clustering (i.e. with explicit connectivity). The algorithm will build the full tree and only retain the lower branches required for the specified number of clusters"


def _tree_parents(children: ResultArray, n: Int, n_clusters: Int) -> List[Int64]:
    """scikit-learn's `parents` of a structured tree of n leaves stopped at n_clusters: for each of its
    2 n - n_clusters nodes the node it was merged into, a node no merge took its own parent."""
    var nodes = 2 * n - n_clusters
    var parents = List[Int64](capacity=nodes)
    for node in range(nodes):  # small-loop(one output's words, once per call)
        parents.append(Int64(node))
    var width = 4 if children.dtype == MEMBER_I32 else 8  # children_ is int32; int64 where presented as positions
    for word in range(2 * min(children.rows, nodes - n)):  # small-loop(one output's words, once per call)
        var node = 0
        for byte in range(4):  # (a node index is below 2^31: the low four bytes of either width)
            node |= Int(children.data[word * width + byte]) << (8 * byte)
        if node < nodes:
            parents[node] = Int64(n + word // 2)
    return parents^


def _op_tree(operation: Int, a: _IntP, q: _IntP, mut fields: List[ResultArray]) raises:
    """ward_tree(X, *, connectivity, n_clusters, return_distance) and linkage_tree(X, connectivity, n_clusters,
    linkage, affinity, return_distance): the merge tree, limited to the connected rows with a connectivity matrix, and
    then stopped at n_clusters when it is given (single linkage builds its whole tree, as scikit-learn's does). Without
    a matrix n_clusters stops nothing and warns, scikit-learn's rule. ints 8 return_distance, 9 linkage (0 complete, 1
    average, 2 single, 3 ward), 10 affinity (0 euclidean, 1 l1, 2 l2, 3 manhattan, 4 cityblock, 5 cosine, 6
    precomputed), 11 12 n_clusters and its given flag; connectivity at address 2. parents is None without a
    connectivity matrix; distances_ with return_distance."""
    var s = _Settings()
    var n = q[_N]
    var constrained = a[2] != 0
    var stop = fn_word_int(q, _I + 3) if fn_given(q, _I + 4) else 1
    if constrained and stop > n:
        raise Error("ValueError: Cannot provide more clusters than samples. " + String(stop) + " n_clusters was asked, "
            + "and there are " + String(n) + " samples.")
    var single = operation == FORMS_LINKAGE_TREE and fn_word_int(q, _I + 1) == 2
    var partial = constrained and stop > 1 and not single
    s.put_int(String("n_clusters"), stop if partial else 1)
    s.put_flag(String("compute_full_tree"), 0 if partial else 1)
    if constrained:
        s.put_matrix(String("connectivity"), a[2], q[_M2_ROWS], q[_M2_COLS])
    var public = String("ward_tree")
    if operation == FORMS_WARD_TREE:
        s.put_text(String("linkage"), String("ward"))
    else:
        public = String("linkage_tree")
        s.put_text(String("linkage"), _spelling(fn_word_int(q, _I + 1), [String("complete"), String("average"),
            String("single"), String("ward")]))
        s.put_text(String("metric"), _spelling(fn_word_int(q, _I + 2), [String("euclidean"), String("l1"), String("l2"),
            String("manhattan"), String("cityblock"), String("cosine"), String("precomputed")]))
    var distances = q[_I] != 0
    s.put_flag(String("compute_distances"), 1 if distances else 0)
    var form = EstimatorForm(String("AgglomerativeClustering"), public, s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), MemberMatrix(), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    var merges_at = len(fields)
    form.attribute(String("children_"), String("children"), fields)
    form.attribute(String("n_connected_components_"), String("n_connected_components"), fields)
    form.attribute(String("n_leaves_"), String("n_leaves"), fields)
    if constrained:
        fields.append(result_words(String("parents"), _tree_parents(fields[merges_at], n, stop)))
    else:
        fields.append(_none(String("parents")))
    if distances:
        form.attribute(String("distances_"), String("distances"), fields)
    var texts = List[String]()
    var categories = List[Int]()
    if not constrained and fn_given(q, _I + 4):
        texts.append(String(_TREE_PARTIAL))
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
    form.notices(texts, categories)  # a connectivity matrix of several components
    comptime if HOST_RAN_REPORTS:
        if single and not constrained and fn_word_int(q, _I + 2) < 5:
            # (lane w924a: x_cluster/single_order.mojo, every metric but cosine and precomputed, whose merges are kernels)
            texts.append(host_ran_text(String("cluster.linkage_tree"), String("the order of the merges"),
                String("single linkage's tree is a walk whose every row depends on the rows visited before it")))
            categories.append(MEMBER_NOTICE_CATEGORY_USER)
    result_notices_append(fields, texts, categories)


def _op_dict_learning(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """dict_learning(X, n_components, *, alpha, max_iter, tol, method, n_jobs, dict_init, code_init, callback,
    verbose, random_state, return_n_iter, positive_dict, positive_code, method_max_iter): scikit-learn's own body,
    DictionaryLearning(...).fit_transform(X). ints 8 n_components, 9 max_iter, 10 method (0 lars, 1 cd), 11 12
    random_state, 13 return_n_iter, 14 positive_dict, 15 positive_code, 16 method_max_iter; floats 0 alpha, 1 tol;
    dict_init at address 2, code_init at address 3."""
    var s = _Settings()
    var k = fn_word_int(q, _I)
    s.put_int(String("n_components"), k)
    s.put_float(String("alpha"), f[0])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 1))
    s.put_float(String("tol"), f[1])
    s.put_text(String("fit_algorithm"), _spelling(fn_word_int(q, _I + 2), [String("lars"), String("cd")]))
    s.put_matrix(String("dict_init"), a[2], q[_M2_ROWS], q[_M2_COLS])
    s.put_matrix(String("code_init"), a[3], q[_M3_ROWS], q[_M3_COLS])
    _random_state(s, q, _I + 3)
    s.put_flag(String("positive_dict"), q[_I + 6])
    s.put_flag(String("positive_code"), q[_I + 7])
    s.put_int(String("transform_max_iter"), fn_word_int(q, _I + 8))
    var form = EstimatorForm(String("DictionaryLearning"), String("dict_learning"), s.keys, s.values)
    var n = q[_N]
    var code = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var x = _FormX(form, a, q)
    x.fit(form, MEMBER_OP_TRANSFORM, MemberMatrix(Int(code.unsafe_ptr()), n, k, MEMBER_F32), List[String](),
          List[SchemaValue]())
    x.keep()
    fields.append(_float32_field(String("code"), code^, n, k))
    form.attribute(String("components_"), String("dictionary"), fields)
    form.attribute(String("error_"), String("errors"), fields)
    if q[_I + 5] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)


def _op_dict_learning_online(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """dict_learning_online(X, n_components, *, alpha, max_iter, return_code, dict_init, callback, batch_size,
    verbose, shuffle, n_jobs, method, random_state, positive_dict, positive_code, method_max_iter, tol,
    max_no_improvement): scikit-learn's own body, MiniBatchDictionaryLearning(..., transform_algorithm='lasso_' +
    method, transform_alpha=alpha).fit(X), then transform(X) with return_code. ints 8 n_components, 9 max_iter, 10
    return_code, 11 batch_size, 12 shuffle, 13 method (0 lars, 1 cd), 14 15 random_state, 16 positive_dict, 17
    positive_code, 18 method_max_iter, 19 max_no_improvement (its given flag 20); floats 0 alpha, 1 tol; dict_init at
    address 2."""
    var s = _Settings()
    s.put_int(String("n_components"), fn_word_int(q, _I))
    s.put_float(String("alpha"), f[0])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 1))
    s.put_matrix(String("dict_init"), a[2], q[_M2_ROWS], q[_M2_COLS])
    s.put_int(String("batch_size"), fn_word_int(q, _I + 3))
    s.put_flag(String("shuffle"), q[_I + 4])
    var method = fn_word_int(q, _I + 5)
    s.put_text(String("fit_algorithm"), _spelling(method, [String("lars"), String("cd")]))
    s.put_text(String("transform_algorithm"), _spelling(method, [String("lasso_lars"), String("lasso_cd")]))
    s.put_float(String("transform_alpha"), f[0])
    _random_state(s, q, _I + 6)
    s.put_flag(String("positive_dict"), q[_I + 8])
    s.put_flag(String("positive_code"), q[_I + 9])
    s.put_int(String("transform_max_iter"), fn_word_int(q, _I + 10))
    s.put_float(String("tol"), f[1])
    s.put_int_or_none(String("max_no_improvement"), q, _I + 11, _I + 12)
    var form = EstimatorForm(String("MiniBatchDictionaryLearning"), String("dict_learning_online"), s.keys, s.values)
    var x = _FormX(form, a, q)
    x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    if q[_I + 2] != 0:
        var rows = _FormX(form, a, q, MEMBER_OP_TRANSFORM)  # (the fitted state is asked for its transform's rows)
        rows.transform(form, String("code"), fields)
        rows.keep()
    form.attribute(String("components_"), String("dictionary"), fields)


def _nmf_fixed_h(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """non_negative_factorization(update_H=False): W for the H given, which is what the NMF member's transform solves
    for its fitted H, so H is imported into an NMF state and X transformed by it once (the one body of
    `NMF.transform`, on this column); n_iter is that solve's. init is not read and a W given is not used, as
    scikit-learn's `_check_w_h`; its refusals of H. `_op_nmf` names the words."""
    var n = q[_N]
    var d = q[_D]
    var form_word = fn_word_int(q, _I)
    var rows = q[_M3_ROWS]
    var cols = q[_M3_COLS]
    if a[3] == 0:
        raise Error("ValueError: Expected 2D array, got scalar array instead: update_H=False needs H, the components W is "
            + "solved for")
    var k = rows if form_word == 0 else (fn_word_int(q, _I + 1) if form_word == 2 else d)  # None: n_features
    if rows != k:
        raise Error("ValueError: Array with wrong first dimension passed to NMF (input H). Expected " + String(k)
            + ", but got " + String(rows) + ".")
    if cols != d:
        raise Error("ValueError: Array with wrong second dimension passed to NMF (input H). Expected " + String(d)
            + ", but got " + String(cols) + ".")
    var solver = fn_word_int(q, _I + 3)
    # NMF's own two refusals of beta_loss (core/schema/xdecomp.json), which the class's construction would raise
    if f[4] - f[4] != 0.0:
        raise Error("InvalidParameterError: The 'beta_loss' parameter of NMF must be a str among {'frobenius', "
            + "'itakura-saito', 'kullback-leibler'} or a finite number.")
    if solver == 0 and f[4] != 2.0:
        raise Error("Invalid beta_loss parameter: solver 'cd' does not handle beta_loss other than 'frobenius'")
    var h = _F32P(unsafe_from_address=a[3])
    var positive = False
    for at in range(k * d):  # small-loop(the given components, once per call)
        if h[at] - h[at] != 0:
            raise Error("ValueError: Input contains NaN or infinity (H).")
        if h[at] < 0:
            raise Error("ValueError: Negative values in data passed to NMF (input H)")
        positive = positive or h[at] > 0
    if not positive:
        raise Error("ValueError: Array passed to NMF (input H) is full of zeros.")
    var seed = fn_word_int(q, _I + 7) & 0xFFFFFFFF if fn_given(q, _I + 8) else 0
    var max_iter = fn_word_int(q, _I + 5)
    # the member's kind: 3 NMF, its thirteen NEW words (decomposition/xdecomp_member.mojo); init 1 is not read here
    var plan = member_route(MEMBER_FAMILY_XDECOMP, 3, MEMBER_ROUTE_DEVICE, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR)
    var words: List[Float64] = [3.0, Float64(k), 1.0, Float64(solver), f[4], Float64(max_iter), f[0], f[1],
        f[1] if q[_I + 6] != 0 else f[2], f[3], 1.0 if q[_I + 9] != 0 else 0.0, Float64(seed), 0.0]
    plan.params = words^
    var state = member_new(plan)
    var iterations = 0
    var w = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var slots = LentSlots()
    var home = List[Float32]()
    try:
        var scalars: List[Float64] = [Float64(k), Float64(d), 0.0, 0.0]
        var take = member_call_of(plan, state.state)
        take.block = MEMBER_BLOCK_SCALARS
        take.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, len(scalars), MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, take)
        _ = len(scalars)  # copied by the import above
        take.block = MEMBER_BLOCK_FAMILY  # components_
        take.x = MemberMatrix(a[3], k, d, MEMBER_F32)
        take.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, take)
        _ = len(scalars)  # `take` was made over its address (the pointer lint names the owner past `take`'s last use)
        var solve = member_call_of(plan, state.state)
        solve.x = _x(a, q)
        if on_device(q[_X_DTYPE]) and n * d > 0:
            # (lane w925a) rows lent on the device: the transform's hand-off X, or home once on Metal
            var ask = member_call_of(plan, state.state)
            var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, ask)
            if MEMBER_ROUTE_VENDOR != VENDOR_METAL and member_device_x(mask, MEMBER_OP_TRANSFORM):
                comptime if not MEMBER_ROUTE_COLUMN_HOST:
                    sequence_ctx().synchronize()  # the member copies the words on its own queue
                solve.x.data = slots.slot(a[0], n * d)
                solve.x.home = MEMBER_HOME_HANDOFF
            else:
                home = lent_home(a[0], n * d)
                solve.x.data = Int(home.unsafe_ptr())
        solve.dst = MemberMatrix(Int(w.unsafe_ptr()), n, k, MEMBER_F32)
        _ = member_call(plan.member, MEMBER_OP_TRANSFORM, solve)
        iterations = Int(solve.value)
    finally:
        member_free(plan, state)
    slots.keep()  # read by the transform
    _ = len(home)
    fields.append(_float32_field(String("W"), w^, n, k))
    var kept = List[Float32](capacity=k * d)
    for at in range(k * d):  # small-loop(one output's words, one copy per call)
        kept.append(h[at])
    fields.append(result_words(String("H"), kept^, 2, d))
    fields.append(result_words(String("n_iter"), List[Int64](length=1, fill=Int64(iterations)), 0))
    var texts = List[String]()
    var categories = List[Int]()
    if a[2] != 0:
        texts.append(String("When update_H=False, the provided initial W is not used."))
        categories.append(MEMBER_NOTICE_CATEGORY_RUNTIME)
    if f[0] > 0.0 and iterations == max_iter:
        texts.append("Maximum number of iterations " + String(max_iter) + " reached. Increase it to improve convergence.")
        categories.append(MEMBER_NOTICE_CATEGORY_USER)
    result_notices_append(fields, texts, categories)


def _op_nmf(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """non_negative_factorization(X, W, H, n_components, *, init, update_H, solver, beta_loss, tol, max_iter, alpha_W,
    alpha_H, l1_ratio, random_state, verbose, shuffle): scikit-learn's own body with update_H=True, W =
    NMF(...).fit_transform(X, W=W, H=H), H = components_; with update_H=False (ints 18 is 0) `_nmf_fixed_h`. ints 8
    n_components' form (0 'auto', 1 None, 2 the int in ints 9), 9 n_components, 10 init (0 None, 1 random, 2 nndsvd, 3
    nndsvda, 4 nndsvdar, 5 custom), 11 solver (0 cd, 1 mu), 13 max_iter, 14 alpha_H is 'same', 15 16 random_state, 17
    shuffle, 18 update_H; floats 0 tol, 1 alpha_W, 2 alpha_H, 3 l1_ratio, 4 beta_loss (a name as its number); W at
    address 2, H at address 3. NMF's warning (max_iter reached) goes into the RESULT's notices."""
    if q[_I + 10] == 0:
        _nmf_fixed_h(a, q, f, fields)
        return
    var s = _Settings()
    var form_word = fn_word_int(q, _I)
    var n = q[_N]
    var d = q[_D]
    var k = d  # None: n_features (scikit-learn's _check_params)
    if form_word == 2:
        k = fn_word_int(q, _I + 1)
        s.put_int(String("n_components"), k)
    elif form_word == 0:
        s.put_text(String("n_components"), String("auto"))
        # 'auto': inferred from H, else W (scikit-learn's _check_w_h), else n_features
        if a[3] != 0:
            k = q[_M3_ROWS]
        elif a[2] != 0:
            k = q[_M2_COLS]
    else:
        s.put_none(String("n_components"))
    var init = fn_word_int(q, _I + 2)
    if init == 0:
        s.put_none(String("init"))
    else:
        s.put_text(String("init"), _spelling(init - 1, [String("random"), String("nndsvd"), String("nndsvda"),
            String("nndsvdar"), String("custom")]))
    s.put_text(String("solver"), _spelling(fn_word_int(q, _I + 3), [String("cd"), String("mu")]))
    s.put_float(String("beta_loss"), f[4])
    s.put_float(String("tol"), f[0])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 5))
    s.put_float(String("alpha_W"), f[1])
    if q[_I + 6] != 0:
        s.put_text(String("alpha_H"), String("same"))
    else:
        s.put_float(String("alpha_H"), f[2])
    s.put_float(String("l1_ratio"), f[3])
    _random_state(s, q, _I + 7)
    s.put_flag(String("shuffle"), q[_I + 9])
    var fit = _Settings()
    fit.put_matrix(String("W"), a[2], q[_M2_ROWS], q[_M2_COLS])
    fit.put_matrix(String("H"), a[3], q[_M3_ROWS], q[_M3_COLS])
    var form = EstimatorForm(String("NMF"), String("non_negative_factorization"), s.keys, s.values)
    var w = List[Float32](length=max(n * k, 1), fill=Float32(0))
    var x = _FormX(form, a, q)
    x.fit(form, MEMBER_OP_TRANSFORM, MemberMatrix(Int(w.unsafe_ptr()), n, k, MEMBER_F32), fit.keys, fit.values)
    x.keep()
    fields.append(_float32_field(String("W"), w^, n, k))
    form.attribute(String("components_"), String("H"), fields)
    form.attribute(String("n_iter_"), String("n_iter"), fields)
    var texts = List[String]()
    var categories = List[Int]()
    form.notices(texts, categories)
    result_notices_append(fields, texts, categories)


def _op_lle(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """locally_linear_embedding(X, *, n_neighbors, n_components, reg, eigen_solver, tol, max_iter, method,
    hessian_tol, modified_tol, random_state, n_jobs). ints 8 n_neighbors, 9 n_components, 10 eigen_solver (0 auto, 1
    arpack, 2 dense), 11 max_iter, 12 method (0 standard, 1 hessian, 2 modified, 3 ltsa), 13 14 random_state; floats 0
    reg, 1 tol, 2 hessian_tol, 3 modified_tol."""
    var s = _Settings()
    s.put_int(String("n_neighbors"), fn_word_int(q, _I))
    s.put_int(String("n_components"), fn_word_int(q, _I + 1))
    s.put_float(String("reg"), f[0])
    s.put_text(String("eigen_solver"), _spelling(fn_word_int(q, _I + 2), [String("auto"), String("arpack"),
        String("dense")]))
    s.put_float(String("tol"), f[1])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 3))
    s.put_text(String("method"), _spelling(fn_word_int(q, _I + 4), [String("standard"), String("hessian"),
        String("modified"), String("ltsa")]))
    s.put_float(String("hessian_tol"), f[2])
    s.put_float(String("modified_tol"), f[3])
    _random_state(s, q, _I + 5)
    var form = EstimatorForm(String("LocallyLinearEmbedding"), String("locally_linear_embedding"), s.keys, s.values)
    var x = _FormX(form, a, q)
    x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    form.attribute(String("embedding_"), String("Y"), fields)
    form.attribute(String("reconstruction_error_"), String("squared_error"), fields)


def _op_smacof(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """smacof(dissimilarities, *, metric, n_components, init, n_init, n_jobs, max_iter, verbose, eps, random_state,
    return_n_iter, normalized_stress): MDS(metric='precomputed', metric_mds=metric, ...).fit(D, init=init). ints 8
    metric, 9 n_components, 10 n_init, 11 max_iter, 12 13 random_state, 14 return_n_iter, 15 normalized_stress as a
    bool, 16 normalized_stress is 'auto'; floats 0 eps; init at address 2."""
    var s = _Settings()
    s.put_text(String("metric"), String("precomputed"))
    s.put_flag(String("metric_mds"), q[_I])
    s.put_int(String("n_components"), fn_word_int(q, _I + 1))
    s.put_int(String("n_init"), fn_word_int(q, _I + 2))
    s.put_int(String("max_iter"), fn_word_int(q, _I + 3))
    s.put_float(String("eps"), f[0])
    _random_state(s, q, _I + 4)
    if fn_word_int(q, _I + 8) == 1:
        s.put_text(String("normalized_stress"), String("auto"))
    else:
        s.put_flag(String("normalized_stress"), q[_I + 7])
    var fit = _Settings()
    if a[2] != 0:
        fit.put_matrix(String("init"), a[2], q[_M2_ROWS], q[_M2_COLS])
    var form = EstimatorForm(String("MDS"), String("smacof"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), MemberMatrix(), 0, MemberMatrix(), fit.keys, fit.values)
    form.attribute(String("embedding_"), String("X"), fields)
    form.attribute(String("stress_"), String("stress"), fields)
    if q[_I + 6] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)


def _op_fastica(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """fastica(X, n_components, *, algorithm, whiten, fun, fun_args, max_iter, tol, w_init, whiten_solver,
    random_state, return_X_mean, compute_sources, return_n_iter): scikit-learn's own body, FastICA(...) fitted with
    fit_transform when compute_sources (its sources S), else fit. Returns K = whitening_ (None without whitening),
    W = _unmixing (the solve's own W, kept by the member: no extra pass), S (None without compute_sources), then
    X_mean = mean_ (None without whitening) with return_X_mean and n_iter_ with return_n_iter. ints 8 9 n_components
    and its given flag, 10 algorithm (0 parallel, 1 deflation), 11 whiten (0 False, 1 'unit-variance', 2
    'arbitrary-variance'), 12 fun (0 logcosh, 1 exp, 2 cube), 13 max_iter, 14 15 random_state, 16 return_X_mean, 17
    compute_sources, 18 return_n_iter, 19 whiten_solver (0 eigh, 1 svd); floats 0 tol; w_init at address 2; fun_args at
    addresses 3 and 4, its lengths in ints 4 and 5 (`put_dict`)."""
    var s = _Settings()
    s.put_int_or_none(String("n_components"), q, _I, _I + 1)
    s.put_text(String("algorithm"), _spelling(fn_word_int(q, _I + 2), [String("parallel"), String("deflation")]))
    var whiten = fn_word_int(q, _I + 3)
    if whiten == 0:
        s.put_flag(String("whiten"), 0)
    else:
        s.put_text(String("whiten"), _spelling(whiten - 1, [String("unit-variance"), String("arbitrary-variance")]))
    s.put_text(String("fun"), _spelling(fn_word_int(q, _I + 4), [String("logcosh"), String("exp"), String("cube")]))
    s.put_dict(String("fun_args"), a, q, 3, _M3_ROWS)
    s.put_int(String("max_iter"), fn_word_int(q, _I + 5))
    s.put_float(String("tol"), f[0])
    s.put_matrix(String("w_init"), a[2], q[_M2_ROWS], q[_M2_COLS])
    s.put_text(String("whiten_solver"), _spelling(fn_word_int(q, _I + 11), [String("eigh"), String("svd")]))
    _random_state(s, q, _I + 6)
    var form = EstimatorForm(String("FastICA"), String("fastica"), s.keys, s.values)
    var n = q[_N]
    var d = q[_D]
    var compute = q[_I + 9] != 0
    var x = _FormX(form, a, q)
    if compute:
        # the sources' width, as the member sizes them (decomposition/xdecomp_member.mojo `_fit_ica_rows`):
        # min(n, d), or min(n_components, min(n, d)) when whitening with n_components given
        var nc = min(n, d)
        if whiten != 0 and fn_given(q, _I + 1):
            nc = min(fn_word_int(q, _I), nc)
        var sources = List[Float32](length=max(n * nc, 1), fill=Float32(0))
        x.fit(form, MEMBER_OP_TRANSFORM, MemberMatrix(Int(sources.unsafe_ptr()), n, nc, MEMBER_F32), List[String](),
              List[SchemaValue]())
        if whiten != 0:
            form.attribute(String("whitening_"), String("K"), fields)
        else:
            fields.append(_none(String("K")))
        form.attribute(String("_unmixing"), String("W"), fields)
        fields.append(_float32_field(String("S"), sources^, n, nc))
    else:
        x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
        if whiten != 0:
            form.attribute(String("whitening_"), String("K"), fields)
        else:
            fields.append(_none(String("K")))
        form.attribute(String("_unmixing"), String("W"), fields)
        fields.append(_none(String("S")))
    x.keep()
    if q[_I + 8] != 0:
        if whiten != 0:
            form.attribute(String("mean_"), String("X_mean"), fields)
        else:
            fields.append(_none(String("X_mean")))
    if q[_I + 10] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)
    # FastICA's warning of small eigenvalues under 'eigh' (audit w768a), as scikit-learn's function raises its class's
    var texts = List[String]()
    var categories = List[Int]()
    form.notices(texts, categories)
    result_notices_append(fields, texts, categories)


def _op_fast_mcd(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """fast_mcd(X, support_fraction, cov_computation_method, random_state): the raw estimate of MinCovDet's fit
    (scikit-learn's MinCovDet.fit calls fast_mcd first): raw_location_, raw_covariance_, raw_support_ and the raw
    distances (the member's `_raw_dist`, the fit's own words before correct_covariance). ints 8 support_fraction's
    given flag, 9 10 random_state; floats 0 support_fraction."""
    var s = _Settings()
    if fn_given(q, _I):
        s.put_float(String("support_fraction"), f[0])
    else:
        s.put_none(String("support_fraction"))
    _random_state(s, q, _I + 1)
    var form = EstimatorForm(String("MinCovDet"), String("fast_mcd"), s.keys, s.values)
    var x = _FormX(form, a, q)
    x.fit(form, 0, MemberMatrix(), List[String](), List[SchemaValue]())
    x.keep()
    form.attribute(String("raw_location_"), String("location"), fields)
    form.attribute(String("raw_covariance_"), String("covariance"), fields)
    form.attribute(String("raw_support_"), String("support"), fields)
    form.attribute(String("_raw_dist"), String("dist"), fields)


def _op_graphical_lasso(a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    """graphical_lasso(emp_cov, alpha, *, mode, tol, enet_tol, max_iter, verbose, return_costs, eps, return_n_iter):
    scikit-learn's own body, GraphicalLasso(covariance='precomputed', assume_centered=True) fitted on emp_cov, with its
    warning when max_iter cuts it. ints 8 mode (0 cd, 1 lars), 9 max_iter, 10 return_costs, 11 return_n_iter; floats 0
    alpha, 1 tol, 2 enet_tol, 3 eps."""
    var s = _Settings()
    s.put_float(String("alpha"), f[0])
    s.put_text(String("mode"), _spelling(fn_word_int(q, _I), [String("cd"), String("lars")]))
    s.put_text(String("covariance"), String("precomputed"))
    s.put_float(String("tol"), f[1])
    s.put_float(String("enet_tol"), f[2])
    s.put_int(String("max_iter"), fn_word_int(q, _I + 1))
    s.put_float(String("eps"), f[3])
    s.put_flag(String("assume_centered"), 1)
    var form = EstimatorForm(String("GraphicalLasso"), String("graphical_lasso"), s.keys, s.values)
    form.fit(_x(a, q), MemberMatrix(), MemberMatrix(), 0, MemberMatrix(), List[String](), List[SchemaValue]())
    form.attribute(String("covariance_"), String("covariance"), fields)
    form.attribute(String("precision_"), String("precision"), fields)
    if q[_I + 2] != 0:
        form.attribute(String("costs_"), String("costs"), fields)
    if q[_I + 3] != 0:
        form.attribute(String("n_iter_"), String("n_iter"), fields)
    var texts = List[String]()
    var categories = List[Int]()
    form.notices(texts, categories)
    result_notices_append(fields, texts, categories)


# ---------------------------------------------------------------- the entry


def estimator_forms_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != FORMS_ADDRESSES or np != FORMS_INTS or nf != FORMS_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: estimator forms entry: the request layout differs")
        if operation < 0 or operation >= FORMS_OPERATION_COUNT:
            raise Error("RuntimeError: unknown estimator function form " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[0]:
            raise Error("RuntimeError: estimator forms entry: the request layout differs (no data)")
        var fields = List[ResultArray]()
        if operation == FORMS_K_MEANS:
            _op_k_means(a, q, f, fields)
        elif operation == FORMS_DBSCAN:
            _op_dbscan(a, q, f, fields)
        elif operation == FORMS_AFFINITY_PROPAGATION:
            _op_affinity_propagation(a, q, f, fields)
        elif operation == FORMS_MEAN_SHIFT:
            _op_mean_shift(a, q, f, fields)
        elif operation == FORMS_SPECTRAL_CLUSTERING:
            _op_spectral_clustering(a, q, f, fields)
        elif operation == FORMS_COMPUTE_OPTICS_GRAPH:
            _op_compute_optics_graph(a, q, f, fields)
        elif operation == FORMS_WARD_TREE or operation == FORMS_LINKAGE_TREE:
            _op_tree(operation, a, q, fields)
        elif operation == FORMS_DICT_LEARNING:
            _op_dict_learning(a, q, f, fields)
        elif operation == FORMS_DICT_LEARNING_ONLINE:
            _op_dict_learning_online(a, q, f, fields)
        elif operation == FORMS_NMF:
            _op_nmf(a, q, f, fields)
        elif operation == FORMS_LLE:
            _op_lle(a, q, f, fields)
        elif operation == FORMS_SMACOF:
            _op_smacof(a, q, f, fields)
        elif operation == FORMS_FASTICA:
            _op_fastica(a, q, f, fields)
        elif operation == FORMS_FAST_MCD:
            _op_fast_mcd(a, q, f, fields)
        else:
            _op_graphical_lasso(a, q, f, fields)
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
