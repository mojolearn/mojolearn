# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The x_trees glue ABI shared by its entry and its native callers.

One `abi("C")` entry (`xtrees/glue_runs.mojo::x_trees_glue_v1`) runs every glue
operation below. A call is the descriptor shape of
`core/native_descriptor_abi.mojo`: `operation` (an `XT_*` code), a span of
buffer addresses, and the positional parameters as two parallel spans of
equal length: the int view (read where the operation reads an integer) and
the float view (read where it reads a float). The positions and address
order are those of the operation's former Python entry (`x_trees_<name>`),
documented on its run function. The caller owns every buffer and both spans
until the synchronous call returns. Nothing is retained; no Python object
crosses.
"""

comptime XT_ACCUMULATE = 0
comptime XT_ACCUMULATE_COLS = 1
comptime XT_ACCUMULATE_ONEHOT = 2
comptime XT_ACCUMULATE_ROWS = 3
comptime XT_APPLY = 4
comptime XT_ARGMAX_ROWS = 5
comptime XT_BAG_ROWS = 6
comptime XT_BINARY_PROBA = 7
comptime XT_CLASS_COUNTS = 8
comptime XT_CLASS_PRIORS = 9
comptime XT_COMPLEMENT_PAIRS = 10
comptime XT_COUNT_EQUAL = 11
comptime XT_COUNT_ROWS = 12
comptime XT_DART_RESCALE = 13
comptime XT_DART_THRESHOLDS = 14
comptime XT_DEVICE_FOLDS = 15
comptime XT_EXACT_SUM = 16
comptime XT_FILL_CLASS_MAJOR_F64 = 17
comptime XT_GATHER_F32 = 18
comptime XT_GATHER_I32 = 19
comptime XT_INDICATOR_CODES = 20
comptime XT_IOTA_I32 = 21
comptime XT_ISOTONIC_FIT = 22
comptime XT_ISOTONIC_PREDICT_STRIDED = 23
comptime XT_LEAF_NUMBERING = 24
comptime XT_LOG64 = 25
comptime XT_MARGIN2 = 26
comptime XT_NORMALIZE_ROWS = 27
comptime XT_ONEHOT_LEAVES = 28
comptime XT_OOB_R2 = 29
comptime XT_PLATT_APPLY_STRIDED = 30
comptime XT_PLATT_FIT = 31
comptime XT_POSITIVE_CODES = 32
comptime XT_PUT_F32 = 33
comptime XT_R2_STEP = 34
comptime XT_REMAP_COLS = 35
comptime XT_ROWS_ANY_UNSET = 36
comptime XT_SAMME_STEP = 37
comptime XT_SAMPLE_INDICES = 38
comptime XT_SCALE = 39
comptime XT_SCALE_TO_F32 = 40
comptime XT_SCATTER = 41
comptime XT_SOFTMAX_ROWS = 42
comptime XT_STACK_W64 = 43
comptime XT_TRANSPOSE_F32 = 44
comptime XT_TRANSPOSE_F64 = 45
comptime XT_UNIFORM = 46
comptime XT_UNSEEN_ROWS = 47
comptime XT_WEIGHTED_MEDIAN = 48
comptime XT_WEIGHTED_SAMPLE = 49
comptime XT_ACCUMULATE_COLS_MANY = 50
comptime XT_OVR_ASSEMBLE = 51
comptime XT_CALIBRATED_PROBA = 52
# The model-agnostic explainers' stages (lane bm-rest-shap, 2026-11-23): the
# former Python entries `x_trees_<name>` of bindings/xtrees_api_pyapi_door.mojo,
# same address order and int parameters (the float view mirrors them).
# Reached only natively, by xtrees/agnostic_values_run.mojo.
comptime XT_KSHAP_SCHEDULE = 53
comptime XT_KSHAP_SYNTH = 54
comptime XT_KSHAP_SOLVE = 55
comptime XT_KSHAP_MEANS = 56
comptime XT_KSHAP_SOLVE_EY = 57
comptime XT_PSHAP_SYNTH = 58
comptime XT_PSHAP_VALUES = 59
comptime XT_PSHAP_DSYNTH = 60
comptime XT_PSHAP_DVALUES = 61
comptime XT_PSHAP_VALUES_LINEAR = 62
comptime XT_AGN_MODEL_LOAD = 63
comptime XT_AGN_MODEL_RELEASE = 64
comptime XT_KSHAP_SOLVE_MODEL = 65
comptime XT_PSHAP_VALUES_MODEL = 66
comptime XT_AGN_POOL_RELEASE = 67
comptime XT_BLOCK_MEAN = 68
comptime XT_LOGIT = 69
# KernelExplainer over the resident linear block (lane vdf-explain, 2026-11-24).
comptime XT_KSHAP_SOLVE_LINEAR = 70
#: The linear model's link word of XT_PSHAP_VALUES_LINEAR and XT_KSHAP_SOLVE_LINEAR: which cell its own predict runs.
#: 0 .. 2 are x_linear's LINK_* (identity, exp, sigmoid) over `decision_one`: the x_linear, SGD and linext families.
#: PINNED: LinearRegression, Ridge: core/pinned_nt_cell.mojo, then the flushed intercept unless it is 0.0.
#: QN: LogisticRegression, QNRegressor, LinearSVC, LinearSVR: the same cell, then the intercept added as it is.
#: CONTRACT: Lasso, ElasticNet: the float32 product's cell (gemm/fold_cell.mojo), then the intercept unless it is 0.0.
comptime AGN_LINK_PINNED = 3
comptime AGN_LINK_QN = 4
comptime AGN_LINK_CONTRACT = 5
#: The same operations' head word: how the model's `fits` scores a row become the `k` outputs explained. NONE: they are
#: (k == fits). The three predict_proba heads (k == 2 for one score, else fits): SGDClassifier's, LogisticRegressionCV's
#: (glm/py2mojo_rows.mojo) and LogisticRegression's (glm/estimators_impl.mojo). The two label heads (k == 1): the label
#: of the row's class, one score deciding by > 0 (CLASS) or >= 0 (SIDE: SGDOneClassSVM), several by the first largest.
comptime AGN_HEAD_NONE = 0
comptime AGN_HEAD_SGD_PROBA = 1
comptime AGN_HEAD_LRCV_PROBA = 2
comptime AGN_HEAD_QN_PROBA = 3
comptime AGN_HEAD_CLASS = 4
comptime AGN_HEAD_SIDE = 5
# ImportedTreeModel.predict(pred_contribs / pred_contrib / pred_interactions): the exact TreeSHAP of an imported
# model (lane typed-core-L8 wave 5b; were the by-name exports x_trees_import_shap_prepare / _contribs / _release
# read by bindings/trees_import_door.mojo and called with boxed Python values).
comptime XT_IMPORT_SHAP_PREPARE = 71
comptime XT_IMPORT_SHAP_CONTRIBS = 72
comptime XT_IMPORT_SHAP_RELEASE = 73
# TreeExplainer (wave 6 lane L3e; were the by-name exports x_trees_spread_leaves, x_trees_tree_shap_prepare(_retain),
# x_trees_tree_shap, x_trees_tree_shap_cache_values / _interactions / _release, x_trees_tree_shap_interactions,
# x_trees_import_shap_values / _interactions / _release_model, x_trees_import_load / _release, read by
# bindings/trees_explainer_native_door.mojo and called with boxed Python values). The imported model's prepare and
# release are XT_IMPORT_SHAP_PREPARE / XT_IMPORT_SHAP_RELEASE above.
comptime XT_SPREAD_LEAVES = 74
comptime XT_TREE_SHAP_PREPARE = 75
comptime XT_TREE_SHAP_VALUES = 76
comptime XT_TREE_SHAP_INTERACTIONS = 77
comptime XT_TREE_SHAP_CACHE_VALUES = 78
comptime XT_TREE_SHAP_CACHE_INTERACTIONS = 79
comptime XT_TREE_SHAP_CACHE_RELEASE = 80
comptime XT_IMPORT_SHAP_VALUES = 81
comptime XT_IMPORT_SHAP_INTERACTIONS = 82
comptime XT_IMPORT_SHAP_RELEASE_MODEL = 83
comptime XT_IMPORT_LOAD = 84
comptime XT_IMPORT_RELEASE = 85
# ImportedTreeModel's own construction and predict (lane typed-core-L9 wave 6; were the by-name exports
# x_trees_import_objective / _feature_names / _predict, called by bindings/trees_import_door.mojo with boxed Python
# values). Its load and release are XT_IMPORT_LOAD / XT_IMPORT_RELEASE above (one operation each, shared with
# TreeExplainer): its stored texts (objective, feature names), its predict.
comptime XT_IMPORT_TEXTS = 86
comptime XT_IMPORT_PREDICT = 87
# The image's compile-time fast switch word (audit lane ATB, wave 6; was the by-name export x_trees_fast_switches,
# read by bindings/trees_public_boost_door.mojo `_switches` once per AdaBoost fit with no arguments): no addresses,
# no parameters; answers `XTREES_FAST_SWITCHES` (xtrees/glue_runs.mojo).
comptime XT_FAST_SWITCHES = 88
# The forests' leaf ids / staged prefixes / final raw scores (lane SCR, wave 6; was the by-name export
# x_trees_forest_auxiliary, called by bindings/trees_public_auxiliary_door.mojo `forest_auxiliary` with boxed
# Python values: RandomForest / ExtraTrees / DecisionTree apply, staged_predict, predict_with_leaves). Addresses
# [offsets, colid, quesval, left_child, leaves, x, leaf_out, prefix_out, pred_out] (an output address 0 is not
# requested), ints [n, d, trees, outputs, rf_input]; answers n (xtrees/glue_runs.mojo `forest_auxiliary_run`).
comptime XT_FOREST_AUXILIARY = 89
# (lane w520-s4a) scikit-learn's decision_path of a flat forest on the glue's own device (or the host column): addresses
# [offsets, colid, quesval, left_child, leaves, x, parent, starts, columns], ints [n, d, trees, outputs, rf_input, phase]
# (phase 0 the int64 row starts, 1 the int64 node columns; xtrees/glue_runs.mojo `forest_decision_path_run`)
comptime XT_FOREST_DECISION_PATH = 90
# (lane w520-s4a) predict_log_proba's log of n float64 probabilities in place on the glue's device (or the host column):
# addresses [buffer], ints [n] (xtrees/glue_runs.mojo `forest_log_proba_run`)
comptime XT_FOREST_LOG_PROBA = 91
# (lane w520-s4a) ExtraTrees(bootstrap=True, oob_score=True)'s out-of-bag outputs and score over the flat forest: addresses
# [offsets, colid, quesval, left_child, leaves, x (row-major), y (int32 codes or float32), out (rows x outputs float64),
# score (one float64), weights (float32 rows, 0: none)], ints [trees, outputs, rows, cols, classifier, seed, tree_start,
# max_samples, row_major (0: X column-major), rf (1: a RandomForest's draws, float 7 its max_samples fraction; lane
# w707a), n_outputs, stride]; answers the valid rows (xtrees/glue_runs.mojo `forest_et_oob_run`)
comptime XT_FOREST_ET_OOB = 92
# (lane w520-s4a) RandomTreesEmbedding(sparse_output=True)'s one-hot as CSR: addresses [nodes, tree_base, node_col, indices
# (int32 n x trees), indptr (int32 n + 1), data (float32 n x trees)], ints [n, n_trees, n_cols] (xtrees/glue_runs.mojo
# `onehot_leaves_csr_run`)
comptime XT_ONEHOT_LEAVES_CSR = 93
# (audit w550-a7a) the meta-estimators' per-row stages on the glue's own device (or the host column), one body per row
# (xtrees/ops_device_elem.mojo `ovo_vote_row`, `ecoc_nearest_row`, `threshold_row`; xtrees/glue_runs.mojo):
#   XT_OVO_VOTE         OneVsOneClassifier's `_ovr_decision_function`: addresses [codes (int32, pairs x n, pair-major),
#                       confidences (float32, or float64 when wide, pairs x n), res (float64 n x k)], ints [n, k, wide]
#   XT_ECOC_NEAREST     OutputCodeClassifier's nearest code row: addresses [scores (float64 n x m), book (float64 k x m),
#                       res (int32 n)], ints [n, m, k]
#   XT_THRESHOLD_CODES  a threshold classifier's labels (strict: OneVsOne's two-class predict), every threshold of
#                       one call at once: addresses [scores (float64 n x width), thresholds (float64 count), res
#                       (int32 count x n)], params [n, count, neg, pos, strict, width, col]
comptime XT_OVO_VOTE = 94
#: XT_OVO_VOTE's code of a pair fitted by a regressor: its number in `confidences` votes, where it is 0 or 1
comptime OVO_VOTE_BY_NUMBER = Int32(2)
#: XT_SCALE of an AdaBoost round's weights: the least one above 0 becomes, float64's eps, 2^-52.
comptime BOOST_LEAST = 2.220446049250313e-16
comptime XT_ECOC_NEAREST = 95
comptime XT_THRESHOLD_CODES = 96
# (lane w707a) each leaf's sum of w y and of w y ln y over the rows its tree drew (criterion='poisson' with ccp_alpha):
# addresses [offsets, colid, quesval, left_child, x, y (float32 rows x targets), weights of the terms (float32 rows, 0:
# none), weights steering a RandomForest's bootstrap (0: none), out (float64 nodes x targets x 2)], ints [trees, targets,
# rows, cols, seed, tree_start, max_samples (rf: float 6 its fraction), row_major, rf, bootstrap]; answers the nodes
# (xtrees/glue_runs.mojo `forest_poisson_sums_run`)
comptime XT_FOREST_POISSON_SUMS = 97
# (lane w1060) TreeExplainer's other algorithms over the import SHAP handle (xtrees/shap_imported.mojo; glue_runs.mojo):
#   XT_IMPORT_FLAT            one of this library's flat forests kept as a loaded model: addresses [offsets, colid,
#                             quesval, left, leaves, scales, node counts (int32), starts (float32 k), meta (out), missing
#                             sides (uint8 a node, 1 left; 0: none held, a NaN goes right)], ints [trees, nodes, k, d];
#                             answers the model's handle
#   XT_IMPORT_SHAP_BACKGROUND an explainer's background rows kept for the interventional values: addresses [rows, ev (out)],
#                             ints [handle, rows, output code, float32 bits of the model's sigmoid scale]
#   XT_IMPORT_SHAP_EXPLAIN    the values in the explainer's layout: addresses [x, dst (out), y or 0], ints [handle, n,
#                             slots, width, algorithm (SHAP_ALGORITHM_*), output code, scale bits, trees (0: all), 1 for
#                             both classes]
comptime XT_IMPORT_FLAT = 98
comptime XT_IMPORT_SHAP_BACKGROUND = 99
comptime XT_IMPORT_SHAP_EXPLAIN = 100
#: XT_IMPORT_SHAP_EXPLAIN's algorithms
comptime SHAP_ALGORITHM_PATH = 0            # the exact path-dependent values
comptime SHAP_ALGORITHM_SAABAS = 1          # approximate=True
comptime SHAP_ALGORITHM_INTERVENTIONAL = 2
comptime SHAP_ALGORITHM_PAIRS = 3           # the path-dependent interaction values
# (lane w1433) AdaBoostClassifier's answer from its rounds' class codes, all rounds in one call (xtrees/ops_device_elem.mojo
# `ada_vote_device`, xtrees/glue_runs.mojo `ada_vote_host`): addresses [answer (out), codes of round 0, codes of round 1, ...]
# (int32 n each; host words, or hand-off slots of a GPU library, the answer's of float64 or int32 words), params [n, k, finish,
# the sum of the rounds' weights, weight 0, weight 1, ...]
comptime XT_ADA_VOTE = 101
#: what XT_ADA_VOTE answers: the decision (float64 n for two classes, else n x k), the probabilities (float64 n x k), the codes
#: (int32 n)
comptime ADA_DECISION = 0
comptime ADA_PROBA = 1
comptime ADA_CODES = 2
comptime XT_OP_COUNT = 102


struct XtCall(Copyable, Movable):
    """Plain words of one glue call: span addresses and counts. `bad` is
    0 for a native caller; the Python unpacker sets it to a byte per
    parameter (bit 1: no integer value, bit 2: no float value) so a read of
    a missing view refuses as the former Python conversion did."""

    var addrs: Int
    var n_addrs: Int
    var ints: Int
    var floats: Int
    var n_params: Int
    var bad: Int

    def __init__(out self, addrs: Int, n_addrs: Int, ints: Int, floats: Int, n_params: Int, bad: Int):
        self.addrs = addrs
        self.n_addrs = n_addrs
        self.ints = ints
        self.floats = floats
        self.n_params = n_params
        self.bad = bad


struct XtOwned(Movable):
    """Owning storage behind an `XtCall` (the Python entries' unpack and the
    native callers' typed wrappers). Keep it alive past the call."""

    var addrs: List[Int]
    var ints: List[Int]
    var floats: List[Float64]
    var bad: List[UInt8]

    def __init__(out self, var addrs: List[Int], var ints: List[Int], var floats: List[Float64]):
        self.addrs = addrs^
        self.ints = ints^
        self.floats = floats^
        self.bad = List[UInt8]()

    def view(self) raises -> XtCall:
        if len(self.ints) != len(self.floats):
            raise Error("x_trees glue: parameter views differ in length")
        var bad = 0
        if len(self.bad):
            if len(self.bad) != len(self.ints):
                raise Error("x_trees glue: parameter flags differ in length")
            bad = Int(self.bad.unsafe_ptr())
        return XtCall(Int(self.addrs.unsafe_ptr()), len(self.addrs), Int(self.ints.unsafe_ptr()),
                      Int(self.floats.unsafe_ptr()), len(self.ints), bad)
