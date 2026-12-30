# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RandomTreesEmbedding and DART host fits for the Mojo checks that replaced numeric Python tests (lane
bm-rest-rte, 2026-11-23). Importable; no `main()`, no `test_*`.

Every fit runs the product's typed RUN through the host images' published native entries, as the boost door
(bindings/trees_public_boost_door.mojo) calls them after its UNPACK:

- `rte_fit` / `rte_transform`: `rte_fit_run` (xtrees/trees_boost_run.mojo: the uniform targets, their float32
  words, the ExtraTreesRegressor request and XF_FIT in the ET host image), the image's export (what the door's PACK
  `forest_export_handle` copies), `rte_numbering_run` and `rte_transform_run`. The forest's configuration is what
  `_rte_fit` builds its member with: ExtraTreesRegressor(n_estimators, max_depth, max_features=1, the
  min_samples_* / max_leaf_nodes / min_impurity_decrease defaults, random_state=seed), as
  `checks/native_tests/bm_trees_et_fits.mojo` `et_config` writes the door's `_et_config` slots.
- `dart_fit` / `dart_raw` / `dart_labels` / `dart_proba`: the DART member (gbdt/dart_member.mojo
  `dart_member_v2`, the path the public DART classes run since wave 4 of Python out of the core): NEW with the
  words `dart_params` writes as the public adapter's `_dart_params`, FIT (its `dart_starts`, `dart_round_plan`,
  `dart_rounds_run` over the x_trees glue and DART host entries and the RF host forest image's one-tree member
  fits), then DECISION / PREDICT / PREDICT_PROBA (XD_PREDICT over the state's per-tree words, then the glue).
  `DartSpec` holds the DARTRegressor / DARTClassifier constructor defaults (python/mojolearn/_expansion_trees.py);
  `dart_words_of` reads them as the door's UNPACK `dart_words` does.

Call `publish_host_images()` first (what the host bindings publish at module init). Each fit keeps its own
parallel builders; callers run independent fits as case-table rows across the host cores.
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from xtrees.trees_entry_table import TreesEntryKey
from ensemble.forest_calls import xf_caps, xf_export_sizes, xf_export_into, xf_export_release
from ensemble.forest_fit_request import XF_CAP_DEVICE_SCAN, XF_OP_COUNT
from extratrees.mojolearn_et_host_run import et_host_forest_entry_native
from ensemble.mojolearn_rf_host_run import rf_host_forest_entry_native
from xtrees.glue_runs import publish_x_trees_glue
from xtrees.dart_runs_host import x_trees_dart_host_v1
from xtrees.dart_abi import XD_OP_COUNT
from xtrees.glue_calls import xt_ref
from xtrees.trees_forest_run import forest_export_counts
from xtrees.trees_boost_run import rte_fit_run, rte_numbering_run, rte_transform_run, _dart_thr
from gbdt.trees_dart_rounds_run import DartWords, DartMemberShape, dart_member_config, DART_M_WORDS, DART_M_OFF_START
from std.memory import bitcast
from core.entry_table import EntryRef, entry_ref_word
from core.device_route import DeviceRoute, DEVICE_CPU
from core.member_families import MEMBER_FAMILY_DART
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, MemberRef, member_call, member_new, member_free, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_EXPORT,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS, MEMBER_F64, MEMBER_I32,
)
from gbdt.dart_member import dart_member_v2
from checks.native_tests.bm_trees_et_fits import EtSpec, et_config, ET_MSE
from checks.native_tests.py2mojo_forest_fits import Forest


def trees_key() -> TreesEntryKey:
    """The host images' key (this build's tier, the cpu vendor word)."""
    return TreesEntryKey(Int(GLOBAL_NUMERIC_MODE), 0)


def rf_host_entry() -> EntryRef:
    """The CPU column's RandomForest entry, as the route rows name it (ensemble/member_route_rows_forest.mojo)."""
    return EntryRef(rf_host_forest_entry_native, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XF_OP_COUNT))


def et_host_entry() -> EntryRef:
    """The CPU column's ExtraTrees entry, as the route rows name it."""
    return EntryRef(et_host_forest_entry_native, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XF_OP_COUNT))


def dart_host_entry() -> EntryRef:
    """The CPU column's DART entry, as the route rows name it (xtrees/member_route_rows_fam2c.mojo)."""
    return EntryRef(x_trees_dart_host_v1, entry_ref_word(Int(GLOBAL_NUMERIC_MODE), 0, XD_OP_COUNT))


def publish_host_images() raises:
    """The publication of the x_trees glue entry, which a META member's route with no `second` resolves by key
    (ensemble/ensemble_member.mojo `_glue_of`). A repeated publication is accepted (core/entry_table.mojo)."""
    publish_x_trees_glue("cpu")


# ---------------------------------------------------- RandomTreesEmbedding


def rte_spec(n_estimators: Int, max_depth: Int, seed: Int) -> EtSpec:
    """The embedding's forest (`_rte_fit`'s ExtraTreesRegressor settings): max_features=1 (one sampled feature per
    split: the count slot 1, fraction 0.0), squared error, no bootstrap, the other defaults."""
    var s = EtSpec(False, n_estimators, seed)
    s.max_depth = max_depth
    s.mf_spec = 1
    s.mf_fraction = 0.0
    s.criterion = ET_MSE
    return s^


struct Embedding(Movable):
    """A fitted embedding: its forest's export, the first node of every tree (`_tree_base`), every leaf's output
    column (`_node_col`) and the width (`n_output_features_`)."""
    var forest: Forest
    var tree_base: List[Int32]
    var node_col: List[Int32]
    var width: Int

    def __init__(out self, var forest: Forest, var tree_base: List[Int32], var node_col: List[Int32], width: Int):
        self.forest = forest^
        self.tree_base = tree_base^
        self.node_col = node_col^
        self.width = width


def rte_fit(s: EtSpec, x: List[Float32], n: Int, d: Int) raises -> Embedding:
    """`RandomTreesEmbedding(...).fit(X)` on a row-major float32 X."""
    var glue = xt_ref(trees_key())
    var forest = et_host_entry()
    var device_scan = (xf_caps(forest) & XF_CAP_DEVICE_SCAN) != 0
    var handle = rte_fit_run(glue, forest, et_config(s), Int(x.unsafe_ptr()), n, d, True, device_scan, s.seed)
    _ = len(x)  # the fit above read X through its address
    var offsets = List[Int32]()
    var colid = List[Int32]()
    var quesval = List[Float32]()
    var left = List[Int32]()
    var leaves = List[Float32]()
    var trees = 0
    var outputs = 0
    try:
        var sizes = xf_export_sizes(forest, handle)
        var counts = forest_export_counts(sizes)
        offsets = List[Int32](length=counts[0], fill=Int32(0))
        colid = List[Int32](length=counts[1], fill=Int32(0))
        quesval = List[Float32](length=counts[2], fill=Float32(0))
        left = List[Int32](length=counts[3], fill=Int32(0))
        leaves = List[Float32](length=counts[4], fill=Float32(0))
        var dst: List[Int] = [Int(offsets.unsafe_ptr()), Int(colid.unsafe_ptr()), Int(quesval.unsafe_ptr()),
                              Int(left.unsafe_ptr()), Int(leaves.unsafe_ptr())]
        xf_export_into(forest, sizes, dst)
        trees = sizes.meta[0]
        outputs = sizes.meta[1]
        _ = len(dst)
    finally:
        xf_export_release(forest, handle)
    # `_rte_fit`'s PACK reads: the node count at offsets[n_trees], the leaf numbering, the tree bases
    var nn = Int(offsets[trees])
    var node_col = List[Int32](length=max(nn, 1), fill=Int32(0))
    var width = rte_numbering_run(glue, Int(left.unsafe_ptr()), Int(node_col.unsafe_ptr()), nn)
    _ = len(left)
    var tree_base = List[Int32](capacity=trees)
    for t in range(trees):  # small-loop(the tree bases `_copy_i32(arrays[0], 0, n_trees)`: trees-sized)
        tree_base.append(offsets[t])
    var f = Forest(offsets^, colid^, quesval^, left^, leaves^, trees, outputs, d)
    return Embedding(f^, tree_base^, node_col^, width)


def rte_transform(e: Embedding, x: List[Float32], n: Int) raises -> List[Float64]:
    """`transform(X)`: the dense float64 one-hot, n x width row-major."""
    var glue = xt_ref(trees_key())
    var model = e.forest.model()
    var nodes = List[Int32](length=max(n * e.forest.trees, 1), fill=Int32(0))
    var out = List[Float64](length=max(n * e.width, 1), fill=0.0)
    rte_transform_run(glue, model, Int(x.unsafe_ptr()), Int(nodes.unsafe_ptr()), Int(e.tree_base.unsafe_ptr()),
                      Int(e.node_col.unsafe_ptr()), Int(out.unsafe_ptr()), n, e.forest.features, e.forest.trees,
                      e.width)
    _ = len(x)  # the calls above read these words through their addresses
    _ = len(nodes)
    _ = model^
    return out^


# --------------------------------------------------------------------- DART


struct DartSpec(Copyable, Movable):
    """DARTRegressor / DARTClassifier constructor arguments (python/mojolearn/_expansion_trees.py defaults; the
    seeds as `_seed` reads them: random_state None is 0)."""
    var n_estimators: Int
    var learning_rate: Float64
    var num_leaves: Int
    var max_depth: Int
    var min_child_samples: Int
    var reg_lambda: Float64
    var max_bin: Int
    var drop_rate: Float64
    var max_drop: Int
    var skip_drop: Float64
    var xgboost_dart_mode: Bool
    var uniform_drop: Bool
    var drop_seed: Int
    var seed: Int
    var reg_alpha: Float64
    var max_delta_step: Float64
    var colsample_bytree: Float64
    var subsample: Float64
    var subsample_freq: Int
    var feature_fraction_seed: Int
    var bagging_seed: Int

    def __init__(out self, n_estimators: Int = 100, seed: Int = 0):
        self.n_estimators = n_estimators
        self.learning_rate = 0.1
        self.num_leaves = 31
        self.max_depth = -1
        self.min_child_samples = 20
        self.reg_lambda = 0.0
        self.max_bin = 255
        self.drop_rate = 0.1
        self.max_drop = 50
        self.skip_drop = 0.5
        self.xgboost_dart_mode = False
        self.uniform_drop = False
        self.drop_seed = 4
        self.seed = seed
        self.reg_alpha = 0.0
        self.max_delta_step = 0.0
        self.colsample_bytree = 1.0
        self.subsample = 1.0
        self.subsample_freq = 0
        self.feature_fraction_seed = 2
        self.bagging_seed = 3


def dart_words_of(s: DartSpec) -> DartWords:
    """The door's UNPACK `dart_words` on typed settings: the row bag only when subsample_freq > 0 and
    subsample < 1 (its seed read only then), the column seed only when colsample_bytree < 1, the node cap
    2 * num_leaves - 1, skip_drop as the binding's 53-bit threshold (`_dart_thr`)."""
    var bag = s.subsample_freq > 0 and s.subsample < 1.0
    return DartWords(
        n_iters=s.n_estimators, node_cap=2 * s.num_leaves - 1, skip_thr=_dart_thr(s.skip_drop),
        uniform=1 if s.uniform_drop else 0, xgb=1 if s.xgboost_dart_mode else 0, max_drop=s.max_drop,
        drop_rate=s.drop_rate, lr=s.learning_rate, lam=s.reg_lambda, l1=s.reg_alpha, mds=s.max_delta_step,
        bag=bag, bag_freq=s.subsample_freq, bag_frac=s.subsample, bag_seed=s.bagging_seed if bag else 0,
        col_frac=s.colsample_bytree, col_seed=s.feature_fraction_seed if s.colsample_bytree < 1.0 else 0,
        col_seed_refusal=String(""), seed=s.seed, drop_seed=s.drop_seed)


def _int_word(value: Int) -> Float64:
    """An "int" NEW word of gbdt/dart_member.mojo: the Float64 bit pattern of its Int64, so seeds stay exact."""
    return bitcast[DType.float64](Int64(value))


def dart_params(s: DartSpec, kind: Int) -> List[Float64]:
    """The DART member's NEW parameter words (gbdt/dart_member.mojo docstring) from the typed settings, as the
    public adapter `_dart_params` (providers/python/member_dart_boundary_door.mojo) writes them: `kind` 0 a
    regressor (member kind word 1), else a classifier (member kind word 0); the members' typed configuration
    (`dart_member_config`) only when there are trees."""
    var words = dart_words_of(s)
    var params = List[Float64](capacity=27 + 60)
    params.append(1.0 if kind == 0 else 0.0)
    params.append(Float64(words.n_iters))
    params.append(Float64(words.node_cap))
    params.append(_int_word(words.skip_thr))
    params.append(Float64(words.uniform))
    params.append(Float64(words.xgb))
    params.append(Float64(words.max_drop))
    params.append(words.drop_rate)
    params.append(words.lr)
    params.append(words.lam)
    params.append(words.l1)
    params.append(words.mds)
    params.append(1.0 if words.bag else 0.0)
    params.append(Float64(words.bag_freq))
    params.append(words.bag_frac)
    params.append(_int_word(words.bag_seed))
    params.append(words.col_frac)
    params.append(_int_word(words.col_seed))
    params.append(1.0 if words.col_seed_refusal != "" else 0.0)
    params.append(_int_word(words.seed))
    params.append(_int_word(words.drop_seed))
    if words.n_iters > 0:
        var config = dart_member_config(DartMemberShape(max_depth=-1 if s.max_depth <= 0 else s.max_depth,
                                                        num_leaves=s.num_leaves,
                                                        min_child_samples=s.min_child_samples,
                                                        max_bin=s.max_bin), words.seed)
        params.append(Float64(config.criterion))
        params.append(Float64(config.features.form))
        params.append(Float64(config.features.count))
        params.append(config.features.fraction)
        params.append(1.0 if config.bins_image else 0.0)
        var slots = len(config.ints)
        params.append(Float64(slots))
        for j in range(slots):  # small-loop(the member configuration's parameter slots, about twenty)
            params.append(_int_word(config.ints[j]))
            params.append(config.floats[j])
            params.append(1.0 if config.bad[j] != 0 else 0.0)
    else:
        for _ in range(6):  # small-loop(the five configuration words and S = 0, unused without trees)
            params.append(0.0)
    return params^


def dart_route() raises -> DeviceRoute:
    """The member's route over the host images: the x_trees DART entry, its glue entry and the rf image's forest
    entry the members fit in (`route.third`), with the host key."""
    var key = trees_key()
    var route = DeviceRoute(DEVICE_CPU)
    route.mode = key.mode
    route.vendor = key.vendor
    route.entry = dart_host_entry()
    route.second = xt_ref(key)
    route.has_second = True
    route.third = rf_host_entry()
    route.has_third = True
    return route^


struct DartModel(Movable):
    """A fitted DART member state (gbdt/dart_member.mojo, the public estimator's fitted state): its plan (the
    member reads the route through it), the state handle, the score width K (1 for a regressor and a binary
    classifier), the feature count, the kind and the fitted tree count. The state lives until the process ends
    (each check runs in its own process)."""
    var plan: MemberPlan
    var state: Int
    var k: Int
    var d: Int
    var classifier: Bool
    var count: Int

    def __init__(out self, var plan: MemberPlan, state: Int, k: Int, d: Int, classifier: Bool, count: Int):
        self.plan = plan^
        self.state = state
        self.k = k
        self.d = d
        self.classifier = classifier
        self.count = count

    def trees(self) -> Int:
        return self.count


def _block_extent(plan: MemberPlan, state: Int, block: Int, rows: Bool) raises -> Int:
    """The rows (or columns) of one EXPORT block of the state."""
    var call = MemberCall(plan.route, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    return call.dst.rows if rows else call.dst.cols


struct DartTrees(Movable):
    """The fitted DART members as the member EXPORTS them (gbdt/dart_member.mojo "Fitted-state blocks"): the
    members' arenas (offsets, colid, quesval, left_child, leaf values), each member's 11 words (DART_M_*), the tree
    coefficients and the class starts (`init_score_`, the scalars block from word 4). Copied out of the state, so
    they outlive its next fit or free. What a check that reads the trees themselves (the TreeExplainer staging of
    xtrees_shap_additive.mojo) reads, in place of the round loop's `DartRounds` the old hand fit returned."""
    var members: List[Int]
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var values: List[Float32]
    var coefs: List[Float64]
    var starts: List[Float64]

    def __init__(out self, var members: List[Int], var offsets: List[Int32], var colid: List[Int32],
                 var quesval: List[Float32], var left: List[Int32], var values: List[Float32],
                 var coefs: List[Float64], var starts: List[Float64]):
        self.members = members^
        self.offsets = offsets^
        self.colid = colid^
        self.quesval = quesval^
        self.left = left^
        self.values = values^
        self.coefs = coefs^
        self.starts = starts^

    def word(self, member: Int, field: Int) -> Int:
        """Member `member`'s word `field` (DART_M_*)."""
        return self.members[member * DART_M_WORDS + field]

    def size(self, t: Int) -> Int:
        """Tree t's node count (its one-tree offsets [0, size])."""
        var off = self.word(t, DART_M_OFF_START)
        return Int(self.offsets[off + 1]) - Int(self.offsets[off])


def _export_view(m: DartModel, block: Int) raises -> MemberMatrix:
    """A view of one fitted block of `m`'s state (valid until the state's next fit, import or free)."""
    var call = MemberCall(m.plan.route, m.state)
    call.block = block
    _ = member_call(m.plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _export_i32(m: DartModel, block: Int) raises -> List[Int32]:
    var view = _export_view(m, block)
    var count = view.rows * view.cols
    var words = List[Int32](length=count, fill=Int32(0))
    var src = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=view.data)
    for i in range(count):  # small-loop(oracle staging: one exported block, copied once)
        words[i] = src[i]
    return words^


def _export_f32(m: DartModel, block: Int) raises -> List[Float32]:
    var view = _export_view(m, block)
    var count = view.rows * view.cols
    var words = List[Float32](length=count, fill=Float32(0))
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=view.data)
    for i in range(count):  # small-loop(oracle staging: one exported block, copied once)
        words[i] = src[i]
    return words^


def _export_f64(m: DartModel, block: Int) raises -> List[Float64]:
    var view = _export_view(m, block)
    var count = view.rows * view.cols
    var words = List[Float64](length=count, fill=0.0)
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=view.data)
    for i in range(count):  # small-loop(oracle staging: one exported block, copied once)
        words[i] = src[i]
    return words^


def dart_trees(m: DartModel) raises -> DartTrees:
    """`m`'s members through MEMBER_OP_EXPORT (blocks 0..3, 5, 6, 7 and the scalars): what the public
    TreeExplainer reads of a DART model. The member words are exported as float64 (`_prepare`) and read back as
    Int; the scalars are [features, K, kind, classes, starts (K)]."""
    var words = _export_f64(m, MEMBER_BLOCK_FAMILY + 6)
    var members = List[Int](length=len(words), fill=0)
    for i in range(len(words)):  # small-loop(oracle staging: members x 11 words)
        members[i] = Int(words[i])
    var scalars = _export_f64(m, MEMBER_BLOCK_SCALARS)
    if len(scalars) < 4 + m.k:
        raise Error("DART scalars block: " + String(len(scalars)) + " words, expected " + String(4 + m.k))
    var starts = List[Float64](length=m.k, fill=0.0)
    for c in range(m.k):  # small-loop(K): the class starts
        starts[c] = scalars[4 + c]
    return DartTrees(members^, _export_i32(m, MEMBER_BLOCK_FAMILY), _export_i32(m, MEMBER_BLOCK_FAMILY + 1),
                     _export_f32(m, MEMBER_BLOCK_FAMILY + 2), _export_i32(m, MEMBER_BLOCK_FAMILY + 3),
                     _export_f32(m, MEMBER_BLOCK_FAMILY + 5), _export_f64(m, MEMBER_BLOCK_FAMILY + 7), starts^)


def dart_fit(s: DartSpec, x: List[Float32], n: Int, d: Int, y: List[Float32], k: Int, kind: Int) raises -> DartModel:
    """DARTRegressor / DARTClassifier `fit` through the DART member (`dart_member_v2`, what the public door calls):
    `y` the float32 targets (kind 0) or class codes (kind 1 binary with k 1, kind 2 multiclass with k classes),
    passed to the member as int32 codes; `x` row-major float32."""
    var plan = MemberPlan()
    plan.route = dart_route()
    plan.family = MEMBER_FAMILY_DART
    plan.kind = 1 if kind == 0 else 0
    plan.member = MemberRef(EntryRef(dart_member_v2, 0), 0)
    var probe = MemberCall(plan.route)
    plan.member.capabilities = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    plan.params = dart_params(s, kind)
    var classes = 0 if kind == 0 else (2 if k == 1 else k)
    plan.classes = classes
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var call = member_new(plan)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), n, d)
    if kind == 0:
        call.y = MemberMatrix(Int(y.unsafe_ptr()), n, 1)
    else:
        for i in range(n):  # small-loop(oracle side: the float32 class codes as the member's int32 codes)
            codes[i] = Int32(Int(y[i]))
        call.y = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
        call.classes = classes
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except e:
        member_free(plan, call)
        raise e^
    _ = len(x)  # the fit read X, y and the codes through their addresses
    _ = len(y)
    _ = len(codes)
    var state = call.state
    var count = min(_block_extent(plan, state, MEMBER_BLOCK_FAMILY + 6, True),
                    _block_extent(plan, state, MEMBER_BLOCK_FAMILY + 7, False))
    return DartModel(plan^, state, k, d, kind != 0, count)


def dart_raw(m: DartModel, x: List[Float32], n: Int) raises -> List[Float64]:
    """The class-major raw scores (k * n float64): the member's decision_function (a regressor's float64
    predict), whose rows x K output is put back class-major for K > 1."""
    var score = List[Float64](length=max(m.k * n, 1), fill=0.0)
    var call = MemberCall(m.plan.route, m.state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), n, m.d)
    if m.k == 1:
        call.dst = MemberMatrix(Int(score.unsafe_ptr()), n, 1, MEMBER_F64)
        _ = member_call(m.plan.member, MEMBER_OP_DECISION if m.classifier else MEMBER_OP_PREDICT, call)
        _ = len(x)
        return score^
    var rows = List[Float64](length=max(m.k * n, 1), fill=0.0)
    call.dst = MemberMatrix(Int(rows.unsafe_ptr()), n, m.k, MEMBER_F64)
    _ = member_call(m.plan.member, MEMBER_OP_DECISION, call)
    _ = len(x)
    for i in range(n):  # small-loop(oracle side: one prediction block back to class-major)
        for c in range(m.k):  # small-loop(the classes of one row)
            score[c * n + i] = rows[i * m.k + c]
    return score^


def dart_labels(m: DartModel, x: List[Float32], n: Int) raises -> List[Int]:
    """DARTClassifier's predicted class codes: the member's predict (positive raw scores for binary, the first
    maximum of each row's k class scores for multiclass)."""
    var codes = List[Int32](length=max(n, 1), fill=Int32(0))
    var call = MemberCall(m.plan.route, m.state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), n, m.d)
    call.dst = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
    _ = member_call(m.plan.member, MEMBER_OP_PREDICT, call)
    _ = len(x)
    var out = List[Int](length=n, fill=0)
    for i in range(n):  # small-loop(oracle side: one prediction block)
        out[i] = Int(codes[i])
    return out^


def dart_proba(m: DartModel, x: List[Float32], n: Int) raises -> List[Float64]:
    """`predict_proba` as (n, classes) float64 rows: the member's stack (binary) or transpose (multiclass), then
    the row softmax, as the public predict_proba."""
    var width = 2 if m.k == 1 else m.k
    var rows = List[Float64](length=max(n * width, 1), fill=0.0)
    var call = MemberCall(m.plan.route, m.state)
    call.x = MemberMatrix(Int(x.unsafe_ptr()), n, m.d)
    call.dst = MemberMatrix(Int(rows.unsafe_ptr()), n, width, MEMBER_F64)
    _ = member_call(m.plan.member, MEMBER_OP_PREDICT_PROBA, call)
    _ = len(x)
    return rows^


def r2_f64(pred: List[Float64], want: List[Float32]) -> Float64:
    """scikit-learn's r2_score in float64."""
    var n = len(want)
    var mean = 0.0
    for i in range(n):  # small-loop(oracle: one held-out block)
        mean += Float64(want[i])
    mean /= Float64(n)
    var ss_res = 0.0
    var ss_tot = 0.0
    for i in range(n):  # small-loop(oracle: one held-out block)
        var e = Float64(want[i]) - pred[i]
        var t = Float64(want[i]) - mean
        ss_res += e * e
        ss_tot += t * t
    return 1.0 - ss_res / ss_tot
