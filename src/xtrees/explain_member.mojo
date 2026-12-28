# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EXPLAINERS AS A MEMBER (family EXPLAIN 56, kinds 0 .. 2; lane misc-a2, 2026-12-07; misc-a-RESULT.md W-META-1):
TreeExplainer (kind 0), KernelExplainer (1) and PermutationExplainer (2) over a fitted nested Mojolearn estimator,
through the member ABI, with NO Python (ImportedTreeModel, kind 3, keeps its own member: xtrees/import_member.mojo).

ONE BODY. Every computation is the x_trees glue's, called with the words the Python doors pass
(bindings/trees_explainer_native_door.mojo for TreeExplainer, bindings/trees_agnostic_native_door.mojo with
xtrees/agnostic_values_run.mojo for the agnostic two): XT_TREE_SHAP_PREPARE / _VALUES / _INTERACTIONS / the retained
cache (`xt_tree_shap_*`, `xt_shap_handle_values`), XT_SPREAD_LEAVES, XT_IMPORT_LOAD / XT_IMPORT_SHAP_PREPARE, and the
agnostic RUNs `agn_expected_run`, `agn_kernel_values_run`, `agn_permutation_values_run` over `AgnMember` (THE NATIVE
MODEL HANDLE: the nested state's own member, called by the RUN chunk by chunk; parallel workers on the host column for a
GIL_FREE member, as the door runs them). The glue entry is the route's (core/member_route_rows_explain.mojo
`x_trees_glue_v1` on the library's column): the same image the door's table names on that column.

THE MODEL. The construction (core/member_host_params.mojo `member_host_named_state`, W-META-1) gave this state its own
FITTED copy of the caller's model (`meta_fitted_clone`; a model that cannot be copied is held: WIRING W-META-3, NEW word
EXPLAIN_W_HELD 1) and packed its C handle bits into NEW word EXPLAIN_W_MODEL. The forests' flat arrays are the model
member's own export blocks (FOREST, EXTRA_TREES and TREE families: offsets, colid, quesval, left_child, leaves and
SCALARS, core/forest_member_run.mojo's index walk), DART's its arenas and member words (gbdt/dart_member.mojo), a
GradientBoosting's its model text (GB_BLOCK_MODEL_TEXT), an ImportedTreeModel's its registry handle
(xtrees/import_member.mojo `import_member_model`). The background `data` is the construction's matrix words (float32,
the door's `_snapshot(data, "<f4")`), copied ONCE into the state at NEW.

THE METHODS are admit methods (C59; core/schema/explain.json): X (any numeric dtype, cast once to float32 as the door's
snapshot) in the call's array block, the method's FINALS in `call.values`; the values are a RESULT field of rank 2
((n, d)) for one output, else 3 ((n, d, k)) (interactions 3 / 4). Queries: 1 shap_values, 2 shap_interaction_values
(TreeExplainer), 3 close (TreeExplainer). Attributes (export blocks by name): expected_value (FAMILY: float32 for a
TreeExplainer, float64 for the agnostic two), SCALARS [n_outputs_, n_features_in_].

LIFETIME: the state owns its copies (the flat forest, the background, the expected value) and the glue handles it
prepared (released at close or FREE, by the door's release operation); the model copy is freed at FREE (a held model is
let go). SECOND BINARY: the C library only (it reads the C state table; the glue registry is the x_trees image's).

COST (AGENTS.md "Care"): per construction one copy of each exported block and of the background (the door's snapshot)
and the door's prepare; per call one cast of X to float32 (split across the host cores), the door's one finite scan of
X and the background, and the glue's values call or the RUN (whose chunks run across the cores or on the device). On a
GPU no chunk's synthetic rows cross to the host: a flat forest or a linear model explained by the agnostic two is
evaluated inside the RUN (`_device_route`; the background and the coefficients go up once an explainer, `_keep_slots`),
and every other model's member reads them from a slot of its device (`_reads_slots`) and, where it says so, leaves its
outputs in another (MEMBER_DEVICE_DST_PREDICT; `execution_` counts the batches of outputs that came home). No
per-row loop here: the loops run over the trees of a DART model (its members' spans, once per construction), the
output count or a call's values.
"""
from std.memory.alloc import unsafe_alloc
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef
from core.member_abi import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_from_spans, member_unsupported,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_EXPORT, MEMBER_OP_OUTPUTS, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT,
    MEMBER_GIL_FREE, MEMBER_FAMILY_QUERY, MEMBER_BLOCK_BY_INDEX, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_SCALARS,
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_I8, MEMBER_U32, MEMBER_DTYPE_MASK,
    MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_COEF, MEMBER_BLOCK_INTERCEPT, MEMBER_ROWS_TOGETHER,
    member_call_options,
)
from core.gbdt_names import gbdt_raw_call_words
from core.nested_start import nested_start_of  # lane w1072
from core.member_families import (
    MEMBER_FAMILY_TREE, MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_DART,
    MEMBER_FAMILY_EXPLAIN, MEMBER_FAMILY_LINEAR, MEMBER_FAMILY_XLINEAR, MEMBER_FAMILY_SGD, MEMBER_FAMILY_CD,
    MEMBER_FAMILY_LINEAR_EXT, MEMBER_FAMILY_LOGISTIC, MEMBER_FAMILY_LINEAR_SVM,
)
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_word
from core.member_device_io import (
    MemberHandoff, member_device_x, member_device_dst, member_handoff_free, member_handoff_input, member_handoff_route,
    member_handoff_routes_match,
)
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_ESTIMATOR_CLASSIFIER, SCHEMA_ESTIMATOR_FORECASTER,
)
from core.member_labels import MEMBER_LABELS_TEXT
from core.member_lent import member_matrix_take_f32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE
from core.member_state_table import member_state_find
from core.member_state_drop import member_state_free_made  # lane w776: the model copy freed by its owner
from core.result_store import ResultArray
from core.seed_u64 import seed_of_word
from core.host_finite_scan import host_all_finite_f32
from core.admitted_cast_elements import admitted_cast_elements
from core.member_convert import member_convert  # lane w22-core: a column-major X reordered once
from core.hotpath_impl import HP_F32, HP_F64, HP_I32, HP_I64, HP_U8, HP_I8, HP_U32
from core.member_hp_dtype import member_hp_dtype as _hp  # lane dedup-core: the one body
from xtrees.tree_import import (
    IMP_FORMAT_GBDT, IMP_META_WORDS, IMP_META_FEATURES, IMP_META_GROUPS, IMP_META_TREES, IMP_META_COVERS,
)
from xtrees.glue_abi import (
    XT_TREE_SHAP_CACHE_RELEASE, XT_TREE_SHAP_CACHE_VALUES, XT_TREE_SHAP_CACHE_INTERACTIONS, XT_IMPORT_SHAP_VALUES,
    XT_IMPORT_SHAP_INTERACTIONS, XT_IMPORT_SHAP_RELEASE, XT_IMPORT_SHAP_RELEASE_MODEL, XT_IMPORT_RELEASE,
    AGN_LINK_PINNED, AGN_LINK_QN, AGN_LINK_CONTRACT, AGN_HEAD_NONE, AGN_HEAD_SGD_PROBA, AGN_HEAD_LRCV_PROBA,
    AGN_HEAD_QN_PROBA, AGN_HEAD_CLASS, AGN_HEAD_SIDE,
)
from xtrees.glue_calls import (
    xt_spread_leaves, xt_tree_shap_prepare, xt_tree_shap_values, xt_shap_handle_values, xt_handle_release,
    xt_import_load_utf8, xt_import_shap_prepare, xt_fast_switches,
)
from xtrees.import_member import import_member_model
from xtrees.agnostic_values_run import (
    AgnMember, AgnRequest, agn_expected_run, agn_kernel_values_run, agn_permutation_values_run, AGN_SW_DEVICE_MODEL,
)
from gbdt.trees_dart_rounds_run import (
    DART_M_OFF_START, DART_M_OFF_N, DART_M_NODE_START, DART_M_NODES, DART_M_VAL_START, DART_M_VAL_N, DART_M_WORDS,
)
from ensemble.forest_member_flags import FM_BLOCK_NODE_COUNTS

comptime EXPLAIN_KIND_TREE = 0
comptime EXPLAIN_KIND_KERNEL = 1
comptime EXPLAIN_KIND_PERMUTATION = 2

#: The NEW words (core/schema/explain.json)
comptime EXPLAIN_W_KIND = 0
comptime EXPLAIN_W_MODEL = 1        # the model copy's C handle bits (WORD_BITS)
comptime EXPLAIN_W_DATA = 2         # matrix_words header: given (1, MEMBER_LENT_GIVEN 2 lent, 0 None), rows, cols
comptime EXPLAIN_W_PERTURB = 5      # TreeExplainer feature_perturbation: 0 tree_path_dependent, 1 auto
comptime EXPLAIN_W_APPROX = 7       # TreeExplainer approximate: 1 True
comptime EXPLAIN_W_LINK = 8         # KernelExplainer link: 0 identity, 1 logit
comptime EXPLAIN_W_SEED_GIVEN = 9   # random_state: 0 None (seed 0), 1 an int at word 10
comptime EXPLAIN_W_SEED = 10
comptime EXPLAIN_W_HELD = 12        # 1: the model is HELD, not this state's copy (WIRING W-META-3)
comptime EXPLAIN_HEAD = 16

#: the queries
comptime EXPLAIN_Q_VALUES = 1
comptime EXPLAIN_Q_INTERACTIONS = 2
comptime EXPLAIN_Q_CLOSE = 3

#: the attribute blocks
comptime EXPLAIN_BLOCK_EXPECTED = MEMBER_BLOCK_FAMILY
#: KernelExplainer's and PermutationExplainer's `execution_` (lane w1041): one int32 word, how many batches of the model's
#: outputs, and steps of its predictions, came to host memory from the device in the last shap_values before it read them
#: (`AgnMember.crossed`). By name only: a model file holds no call.
comptime EXPLAIN_BLOCK_EXECUTION = MEMBER_BLOCK_FAMILY + 1

#: the TreeExplainer forms
comptime _FORM_FLAT = 0       # the flat forest (forests, decision trees, DART): xt_tree_shap_*
comptime _FORM_IMPORTED = 1   # an imported forest (ImportedTreeModel, GradientBoosting): the import SHAP handle

#: the forest member's export blocks (core/forest_member_run.mojo "Fitted-state blocks")
comptime _FM_OFFSETS = MEMBER_BLOCK_FAMILY
comptime _FM_COLID = MEMBER_BLOCK_FAMILY + 1
comptime _FM_QUESVAL = MEMBER_BLOCK_FAMILY + 2
comptime _FM_LEFT = MEMBER_BLOCK_FAMILY + 3
comptime _FM_LEAVES = MEMBER_BLOCK_FAMILY + 4
#: the engine the forest predicts with, float64 1 x 1: 0 sequential, 1 parallel_groves (FM_BLOCK_ENGINE)
comptime _FM_ENGINE = MEMBER_BLOCK_FAMILY + 11

#: WHERE THE AGNOSTIC EXPLAINERS EVALUATE THE MODEL (`_device_route`, once per construction): through its member (on a
#: GPU over a slot of synthetic rows, `_reads_slots`), or on the device inside the explainer's own stream
comptime _MODEL_MEMBER = 0
comptime _MODEL_FOREST = 1    # a flat forest: xt_agn_model_load, then the glue's *_values_model / *_solve_model
comptime _MODEL_LINEAR = 2    # a linear model's scores and what its predict makes of them: the glue's *_linear operations
#: GradientBoosting's model text (gbdt/gbdt_member.mojo GB_BLOCK_MODEL_TEXT)
comptime _GB_MODEL_TEXT = MEMBER_BLOCK_FAMILY + 8
#: DART's arenas, member words and coefficients (gbdt/dart_member.mojo "Fitted-state blocks")
comptime _DART_COLID = MEMBER_BLOCK_FAMILY + 1
comptime _DART_QUESVAL = MEMBER_BLOCK_FAMILY + 2
comptime _DART_LEFT = MEMBER_BLOCK_FAMILY + 3
comptime _DART_VALUES = MEMBER_BLOCK_FAMILY + 5
comptime _DART_MEMBERS = MEMBER_BLOCK_FAMILY + 6
comptime _DART_COEFS = MEMBER_BLOCK_FAMILY + 7
#: DART's node counts arena (gbdt/dart_member.mojo DART_BLOCK_NODE_COUNTS), aligned with its colid arena
comptime _DART_COUNTS = MEMBER_BLOCK_FAMILY + 9

#: TreeExplainer made without background data (shap's feature_perturbation='tree_path_dependent' with data=None) reads
#: the model's training node counts as the covers; a model that holds none is refused in these words.
#: A fit with sample_weight or class_weight (and an AdaBoostClassifier's trees, fitted with the rounds' weights) keeps
#: its covers too: the counts of a fit over a weighted objective are each node's summed row weights in the fit's
#: fixed-point weight units (scikit-learn's weighted_n_node_samples times one constant; the values read only the
#: ratio of a child's cover to its parent's, so the constant falls out), and a forest whose weights only steer its
#: bootstrap draw keeps the draws' counts (ensemble/forest_member_run.mojo `_store_export`). Left without counts: a
#: model file saved before they were kept, and a forest made by <Class>.from_arrays without its `n_node_samples` argument.
comptime _NO_COUNTS = ("NotImplementedError: TreeExplainer: this model holds no training node counts (it was loaded"
    + " from a model file saved before they were kept, or it was made by from_arrays without the"
    + " n_node_samples argument), so its path-dependent SHAP values without background data cannot be computed: pass"
    + " background data, or give from_arrays its n_node_samples (each node's training sample count or summed weight)")

#: the refusals the agnostic door raises natively (bindings/trees_agnostic_native_door.mojo :123-135)
comptime _NONFINITE = "ValueError: Input X contains NaN or infinity."
comptime _MULTI_REFUSAL = ("ValueError: the explained model output must be 1-D or 2-D: "
    + "MultiOutputClassifier.predict_proba answers one array per output; explain each fitted output estimator "
    + "(estimators_) instead")
comptime _LABELS_REFUSAL = ("TypeError: the explained classifier's classes_ are not numeric, so its predict "
    + "output (its labels) cannot be explained; encode the labels as numbers, or explain a classifier with "
    + "predict_proba")
comptime _SEED_TEXT = ("random_state must be None or a nonnegative int (a RandomState object is refused:"
    + " draws come from the library's own counter-based generator)")

comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _F64Words = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _VP = MutPointer[SchemaValue, MutUntrackedOrigin]
comptime _RESULTS = MutPointer[List[ResultArray], MutUntrackedOrigin]


struct ExplainState(Movable):
    """One explainer state (module note)."""
    var kind: Int
    var model: Int            # the model's C handle
    var held: Bool            # the model is held (not this state's copy)
    var route: DeviceRoute
    var glue: EntryRef
    var d: Int
    var k: Int
    var nb: Int
    var bg: List[Float32]
    # TreeExplainer
    var form: Int
    var offsets: List[Int32]
    var colid: List[Int32]
    var quesval: List[Float32]
    var left: List[Int32]
    var leaves: List[Float32]
    var scales: List[Float32]
    var cover: List[Int32]
    var ev32: List[Float32]
    var nt: Int
    var nn: Int
    var slots: Int
    var width: Int
    var handle: Int
    var release_op: Int
    var closed: Bool
    # Kernel / Permutation
    var ev64: List[Float64]
    var seed: Int
    var logit: Bool
    var operation: Int
    var wide: Bool
    var ints: Bool
    var labels: List[Float32]
    var parallel: Bool
    var caps: Int             # what the model's state answers of its kind at the construction (`_capabilities_of`)
    var switches: Int         # the glue image's switch word (xt_fast_switches)
    var model_route: Int      # _MODEL_MEMBER / _MODEL_FOREST / _MODEL_LINEAR
    var rf_input: Bool        # _MODEL_FOREST: the forest's predict flushes the compared value (the RF layout's)
    var model_link: Int       # _MODEL_LINEAR: the cell its predict runs (xtrees/glue_abi.mojo AGN_LINK_*)
    var model_head: Int       # _MODEL_LINEAR: what makes the explained outputs of its scores (AGN_HEAD_*)
    var table: List[Float32]  # _MODEL_LINEAR, a label head: the float32 label of each class
    var bg_slot: MemberHandoff  # the device routes: the background on the device (`_keep_slots`)
    var wb_slot: MemberHandoff  # _MODEL_LINEAR over this state's own model copy: its [coef | intercept] rows there
    var scalars: List[Float64]
    var execution: List[Int32]  # EXPLAIN_BLOCK_EXECUTION: empty before the first shap_values

    def __init__(out self, kind: Int, route: DeviceRoute):
        self.kind = kind
        self.model = 0
        self.held = False
        self.route = route
        self.glue = route.entry
        self.d = 0
        self.k = 1
        self.nb = 0
        self.bg = List[Float32]()
        self.form = _FORM_FLAT
        self.offsets = List[Int32]()
        self.colid = List[Int32]()
        self.quesval = List[Float32]()
        self.left = List[Int32]()
        self.leaves = List[Float32]()
        self.scales = List[Float32]()
        self.cover = List[Int32]()
        self.ev32 = List[Float32]()
        self.nt = 0
        self.nn = 0
        self.slots = 0
        self.width = 8
        self.handle = 0
        self.release_op = 0
        self.closed = False
        self.ev64 = List[Float64]()
        self.seed = 0
        self.logit = False
        self.operation = MEMBER_OP_PREDICT
        self.wide = False
        self.ints = False
        self.labels = List[Float32]()
        self.parallel = False
        self.caps = 0
        self.switches = 0
        self.model_route = _MODEL_MEMBER
        self.rf_input = False
        self.model_link = 0
        self.model_head = AGN_HEAD_NONE
        self.table = List[Float32]()
        self.bg_slot = MemberHandoff()
        self.wb_slot = MemberHandoff()
        self.scalars =List[Float64](length=2, fill=0.0)
        self.execution = List[Int32]()

    def forest_words(self) -> List[Int]:
        var out: List[Int] = [Int(self.offsets.unsafe_ptr()), Int(self.colid.unsafe_ptr()),
                              Int(self.quesval.unsafe_ptr()), Int(self.left.unsafe_ptr()),
                              Int(self.leaves.unsafe_ptr())]
        return out^


comptime _StatePtr = MutPointer[ExplainState, MutUntrackedOrigin]


def _name(kind: Int) -> String:
    if kind == EXPLAIN_KIND_TREE:
        return String("TreeExplainer")
    if kind == EXPLAIN_KIND_KERNEL:
        return String("KernelExplainer")
    return String("PermutationExplainer")


# ---------------------------------------------------------------- the model's export blocks


struct _Block(Movable):
    """One export block of the model's member, copied out (the door's `_snapshot`: one copy)."""
    var bytes: List[UInt8]
    var rows: Int
    var cols: Int
    var dtype: Int

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.rows = 0
        self.cols = 0
        self.dtype = MEMBER_F32

    def count(self) -> Int:
        return self.rows * self.cols

    def address(self) -> Int:
        return Int(self.bytes.unsafe_ptr())


def _view(handle: Int, block: Int) raises -> MemberMatrix:
    """Block `block` of the model's fitted state (its member's EXPORT by name) where the model holds it: no copy. Valid
    until the model's next fit, import or free."""
    var entry = member_state_find(handle)
    var call = MemberCall(entry[].plan.route, entry[].state)
    call.block = block
    _ = member_call(entry[].plan.member, MEMBER_OP_EXPORT, call)
    return call.dst


def _export(handle: Int, block: Int) raises -> _Block:
    """Block `block` of the model's fitted state (`_view`), copied dense row-major."""
    var view = _view(handle, block)
    var out = _Block()
    out.rows = view.rows if view.rows > 0 else 0
    out.cols = view.cols if view.cols > 0 else 0
    out.dtype = view.dtype & MEMBER_DTYPE_MASK
    var element = view.element_bytes()
    var row_bytes = out.cols * element
    out.bytes = List[UInt8](length=max(out.rows * row_bytes, 8), fill=UInt8(0))
    var first = view.data + view.offset * view.stride * element
    for i in range(out.rows):  # small-loop(the rows of one exported block: one for the flat arrays)
        unsafe_memcpy(dest=_U8P(unsafe_from_address=out.address() + i * row_bytes),
                      src=_U8P(unsafe_from_address=first + i * view.stride * element), count=row_bytes)
    return out^


def _i32(b: _Block, name: String) raises -> List[Int32]:
    if b.dtype != MEMBER_I32:
        raise Error("ValueError: TreeExplainer: the model's " + name + " block is not int32")
    var out = List[Int32](length=max(b.count(), 1), fill=Int32(0))
    if b.count() > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_I32P(unsafe_from_address=b.address()), count=b.count())
    return out^


def _f32(b: _Block, name: String) raises -> List[Float32]:
    """A float32 block as is, a float64 one rounded (the door's `_snapshot(..., "<f4")` cast)."""
    var out = List[Float32](length=max(b.count(), 1), fill=Float32(0))
    if b.count() == 0:
        return out^
    if b.dtype == MEMBER_F32:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=b.address()), count=b.count())
    elif b.dtype == MEMBER_F64:
        _ = admitted_cast_elements(b.address(), HP_F64, Int(out.unsafe_ptr()), HP_F32, b.count())
    else:
        raise Error("ValueError: TreeExplainer: the model's " + name + " block is not floating point")
    return out^


def _f64_words(b: _Block) -> List[Float64]:
    var out = List[Float64](length=max(b.count(), 1), fill=0.0)
    if b.count() > 0 and b.dtype == MEMBER_F64:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F64Words(unsafe_from_address=b.address()), count=b.count())
    return out^


# ---------------------------------------------------------------- TreeExplainer's construction


def _path_width(mut s: ExplainState, meta: List[Int32]) raises:
    """The door's path width (:616-622): a power of two above min(slots, depth), at most 256."""
    s.slots = Int(meta[0])
    var depth = Int(meta[1])
    var width = 8
    while width < min(s.slots, depth) + 1:  # small-loop(path width power of two, at most 6 steps)
        width *= 2
    if width > 256:
        raise Error("NotImplementedError: TreeExplainer supports paths with at most 255 distinct split features")
    s.width = width


def _node_counts(model: Int, block: Int) raises -> List[Int32]:
    """The model's training node counts (block `block`: the forest member's FM_BLOCK_NODE_COUNTS or DART's counts
    arena), one int32 a node; a model that holds none (its member answers AttributeError) is refused in `_NO_COUNTS`'s
    words. Once per construction."""
    var held = True
    var b = _Block()
    try:
        b = _export(model, block)
    except error:
        if not String(error).startswith("AttributeError:"):
            raise error^
        held = False
    if not held:
        raise Error(_NO_COUNTS)
    return _i32(b, "node counts")


def _flat_forest(mut s: ExplainState, family: Int, data_given: Bool) raises:
    """The flat forest of a forest, a decision tree or an ExtraTrees model (the door's `_flat` :262-274): the
    member's five arrays, the output count, scales 1 / n_trees, initial values 0. Without data: the feature count
    is the model's and the covers are its training node counts (`_node_counts`)."""
    var scalars = _f64_words(_export(s.model, MEMBER_BLOCK_SCALARS))
    if len(scalars) >= 5 and Int(scalars[4]) >= 2 and Int(scalars[4]) != Int(scalars[3]):
        # lane trees-multioutput: a multi-output tree classifier (its class word, the stride, below its leaf width
        # n_outputs x stride: ensemble/forest_member_run.mojo `mo`); one compare per explainer construction
        raise Error("NotImplementedError: mojolearn: TreeExplainer explains a tree classifier of one label output; "
            + "this model was fit on several outputs: explain each output's model of MultiOutputClassifier instead")
    s.k = max(Int(scalars[3]), 1)
    s.offsets = _i32(_export(s.model, _FM_OFFSETS), "offsets")
    s.colid = _i32(_export(s.model, _FM_COLID), "colid")
    s.quesval = _f32(_export(s.model, _FM_QUESVAL), "quesval")
    s.left = _i32(_export(s.model, _FM_LEFT), "left_child")
    s.leaves = _f32(_export(s.model, _FM_LEAVES), "leaves")
    var count = len(s.offsets) - 1
    if count < 1 or count != Int(scalars[1]):
        raise Error("ValueError: inconsistent forest tree count")
    s.scales = List[Float32](length=count, fill=Float32(1.0 / Float64(count)))
    s.ev32 = List[Float32](length=s.k, fill=Float32(0))
    if not data_given:
        s.d = Int(scalars[0])
        s.cover = _node_counts(s.model, FM_BLOCK_NODE_COUNTS)


def _dart_forest(mut s: ExplainState, data_given: Bool) raises:
    """A DART model's flat forest (the door's `_flat` :275-351): each member one tree (offsets [0, size]), its colid,
    quesval and left_child spans and its tree values written once into the flat buffers; the coefficients as the
    scales, the starts as the initial values; with K > 1 outputs each tree's values spread over the K columns
    (XT_SPREAD_LEAVES). Without data: the feature count is the model's and the covers are each member's span of
    the training node counts arena (aligned with colid), copied as the colid span is."""
    var scalars = _f64_words(_export(s.model, MEMBER_BLOCK_SCALARS))
    var k = max(Int(scalars[1]), 1)
    var members = _f64_words(_export(s.model, _DART_MEMBERS))
    var colid = _i32(_export(s.model, _DART_COLID), "colid")
    var quesval = _f32(_export(s.model, _DART_QUESVAL), "quesval")
    var left = _i32(_export(s.model, _DART_LEFT), "left_child")
    var values = _f32(_export(s.model, _DART_VALUES), "tree values")
    var coefs = _export(s.model, _DART_COEFS)
    var count = len(members) // DART_M_WORDS
    if count < 1:
        raise Error("RuntimeError: the model is not fitted yet")
    var counts = List[Int32]()
    if not data_given:
        s.d = Int(scalars[0])
        counts = _node_counts(s.model, _DART_COUNTS)
    s.scales = _f32(coefs, "tree coefficients")
    if coefs.count() != count:
        raise Error("ValueError: DART tree coefficient count differs from tree count")
    s.offsets = List[Int32](length=count + 1, fill=Int32(0))
    var total = 0
    for i in range(count):  # driver-loop: over the fitted trees (their spans, once per construction)
        var w = i * DART_M_WORDS
        if Int(members[w + DART_M_OFF_N]) != 2:
            raise Error("ValueError: a DART tree must hold one tree")
        var size = Int(members[w + DART_M_NODES])
        if size < 1 or Int(members[w + DART_M_VAL_N]) != size or total > 2147483647 - size:
            raise Error("ValueError: invalid DART tree offsets")
        total += size
        s.offsets[i + 1] = Int32(total)
    s.colid = List[Int32](length=total, fill=Int32(0))
    s.quesval = List[Float32](length=total, fill=Float32(0))
    s.left = List[Int32](length=total, fill=Int32(0))
    var flat_values = List[Float32](length=total, fill=Float32(0))
    if not data_given:
        s.cover = List[Int32](length=total, fill=Int32(0))
    for i in range(count):  # driver-loop: over the fitted trees (one block copy of each span)
        var w = i * DART_M_WORDS
        var at = Int(s.offsets[i])
        var size = Int(members[w + DART_M_NODES])
        var ns = Int(members[w + DART_M_NODE_START])
        var vs = Int(members[w + DART_M_VAL_START])
        if not data_given:
            if ns + size > len(counts):
                raise Error("ValueError: DART node counts are shorter than its node arena")
            unsafe_memcpy(dest=s.cover.unsafe_ptr().unsafe_offset(at), src=counts.unsafe_ptr().unsafe_offset(ns), count=size)
        unsafe_memcpy(dest=s.colid.unsafe_ptr().unsafe_offset(at), src=colid.unsafe_ptr().unsafe_offset(ns), count=size)
        unsafe_memcpy(dest=s.quesval.unsafe_ptr().unsafe_offset(at), src=quesval.unsafe_ptr().unsafe_offset(ns), count=size)
        unsafe_memcpy(dest=s.left.unsafe_ptr().unsafe_offset(at), src=left.unsafe_ptr().unsafe_offset(ns), count=size)
        unsafe_memcpy(dest=flat_values.unsafe_ptr().unsafe_offset(at), src=values.unsafe_ptr().unsafe_offset(vs), count=size)
    s.k = k
    if k > 1:
        s.leaves = List[Float32](length=total * k, fill=Float32(0))
        _ = xt_spread_leaves(s.glue, Int(flat_values.unsafe_ptr()), Int(s.offsets.unsafe_ptr()),
                             Int(s.leaves.unsafe_ptr()), total, count, k)
        _ = len(flat_values)
    else:
        s.leaves = flat_values^
    s.ev32 = List[Float32](length=k, fill=Float32(0))
    for c in range(k):  # small-loop(the K starting scores)
        s.ev32[c] = Float32(scalars[4 + c]) if 4 + c < len(scalars) else Float32(0)


def _tree_prepare(mut s: ExplainState) raises:
    """XT_TREE_SHAP_PREPARE over the flat forest (the door's `_construct` :573-622): the covers counted from the
    background, the expected value, the path width; a GPU column keeps them under a retained handle. Without data
    (`s.nb` 0) the covers are the model's training node counts, already in `s.cover` (`_flat_forest`, `_dart_forest`):
    the prepare takes them as given (shap's path-dependent `node_sample_weight`) on every column, and the expected
    value is the cover-weighted mean of the leaves."""
    s.nt = len(s.offsets) - 1
    if s.nt < 1 or s.offsets[0] != 0:
        raise Error("ValueError: TreeExplainer: the model holds no trees")
    s.nn = Int(s.offsets[s.nt])
    var given = s.nb == 0
    if given and len(s.cover) < s.nn:
        raise Error("ValueError: TreeExplainer: the model's node counts differ from its node count")
    for i in range(s.nt):  # driver-loop: forest storage extent admission before kernels dereference it
        if s.offsets[i + 1] <= s.offsets[i]:
            raise Error("ValueError: TreeExplainer requires increasing tree offsets")
        if given and (Int(s.offsets[i]) >= len(s.cover) or s.cover[Int(s.offsets[i])] < 1):
            # a root no training row reached: no cover-weighted mean (shap divides by the root's cover)
            raise Error("ValueError: TreeExplainer: tree " + String(i) + " of the model holds no training rows")
    if (s.nn < 1 or len(s.colid) < s.nn or len(s.quesval) < s.nn or len(s.left) < s.nn
            or len(s.leaves) < s.nn * s.k):
        raise Error("ValueError: TreeExplainer node buffers differ from forest offsets")
    if not given:
        s.cover = List[Int32](length=s.nn, fill=Int32(0))
    var meta = List[Int32](length=3, fill=Int32(0))
    var prep: List[Int] = [s.nb, s.d, s.nt, s.k, s.nn]
    var handle = xt_tree_shap_prepare(s.glue, s.forest_words(), Int(s.scales.unsafe_ptr()), Int(s.bg.unsafe_ptr()),
                                      Int(s.cover.unsafe_ptr()), Int(s.ev32.unsafe_ptr()), Int(meta.unsafe_ptr()),
                                      prep)
    if handle < 0 or (handle == 0 and not MEMBER_ROUTE_COLUMN_HOST):
        raise Error("ValueError: TreeExplainer cache handle must be positive")
    s.handle = handle
    s.release_op = XT_TREE_SHAP_CACHE_RELEASE
    _path_width(s, meta)


def _imported_prepare(mut s: ExplainState, model_handle: Int, owns_model: Bool) raises:
    """XT_IMPORT_SHAP_PREPARE over an imported forest (the door's `_construct_imported` :698-713 and `_construct_gbdt`
    :834-851): covers from the background or (none) the model file's; the explainer handle (which, for a model this
    state loaded, owns it: XT_IMPORT_SHAP_RELEASE_MODEL)."""
    s.ev32 = List[Float32](length=s.k, fill=Float32(0))
    var meta = List[Int32](length=3, fill=Int32(0))
    var bg = Int(s.bg.unsafe_ptr()) if s.nb > 0 else 0
    var handle = xt_import_shap_prepare(s.glue, Int(s.ev32.unsafe_ptr()), Int(meta.unsafe_ptr()), model_handle, bg,
                                        s.nb, s.d)
    if handle < 1:
        if owns_model:
            xt_handle_release(s.glue, XT_IMPORT_RELEASE, model_handle)
        raise Error("ValueError: TreeExplainer cache handle must be positive")
    s.handle = handle
    s.release_op = XT_IMPORT_SHAP_RELEASE_MODEL if owns_model else XT_IMPORT_SHAP_RELEASE
    s.form = _FORM_IMPORTED
    _path_width(s, meta)


def _gbdt_forest(mut s: ExplainState, data_given: Bool) raises:
    """GradientBoosting (and its two adapters): its model text loaded once into an imported forest this state owns
    (the door's `_construct_gbdt` :763-851)."""
    var entry = member_state_find(s.model)
    for i in range(len(entry[].record.keys)):  # small-loop(the model's named values)
        if entry[].record.keys[i] == "cat_features" and entry[].record.values[i].kind != SCHEMA_VALUE_NONE:
            raise Error("NotImplementedError: TreeExplainer: this GradientBoosting model has categorical features"
                + " (cat_features): its splits test a category or a target statistic, not a threshold on a"
                + " column of X, so tree SHAP values over the input columns do not apply. Explain a model"
                + " fitted without cat_features (categories encoded as numbers)")
    var started = nested_start_of(entry[].plan, entry[].state)
    if started != 0:
        # lane w1072: the raw score is the init estimator's part and the trees'; the trees alone would explain another
        # model. shap refuses it too, in the first sentence's words (shap 0.54.1 explainers/_tree.py: a GradientBoosting
        # model's init_ is its DummyRegressor / DummyClassifier, or "Unsupported init model type: ...", InvalidModelError)
        raise Error("NotImplementedError: TreeExplainer: Unsupported init model type: "
            + member_state_find(started)[].record.name + ". Its part of this " + entry[].record.name + "'s prediction is "
            + "no tree of the model. Explain it with KernelExplainer, or explain a model fitted with init=None or "
            + "init='zero'")
    var text = _export(s.model, _GB_MODEL_TEXT)
    var nbytes = text.count()
    while nbytes > 0 and text.bytes[nbytes - 1] == 0:  # small-loop(the text block's NUL end: one byte)
        nbytes -= 1
    if nbytes == 0:
        raise Error("RuntimeError: the model is not fitted yet")
    var lmeta = List[Int32](length=IMP_META_WORDS, fill=Int32(0))
    var handle = xt_import_load_utf8(s.glue, text.address(), nbytes, False, Int(IMP_FORMAT_GBDT),
                                     Int(lmeta.unsafe_ptr()))
    _ = len(text.bytes)
    if handle < 1:
        raise Error("ValueError: TreeExplainer model handle must be positive")
    var d = Int(lmeta[IMP_META_FEATURES])
    s.k = Int(lmeta[IMP_META_GROUPS])
    s.nt = Int(lmeta[IMP_META_TREES])
    if data_given and s.d != d:
        xt_handle_release(s.glue, XT_IMPORT_RELEASE, handle)
        raise Error("ValueError: TreeExplainer: data has " + String(s.d) + " features; the model reads " + String(d))
    if not data_given and Int(lmeta[IMP_META_COVERS]) == 0:
        xt_handle_release(s.glue, XT_IMPORT_RELEASE, handle)
        raise Error("NotImplementedError: TreeExplainer: this GradientBoosting model stores no leaf weights for"
            + " node covers (SymmetricTree models do not store them); pass background data")
    s.d = d
    _imported_prepare(s, handle, True)


def _tree_new(mut s: ExplainState, w: _F64Words, data_given: Bool) raises:
    """TreeExplainer's construction (the door's `_construct` :520-641), in its order."""
    if w[unsafe_offset=EXPLAIN_W_APPROX] != 0.0:
        raise Error("NotImplementedError: TreeExplainer(approximate=True) (Saabas' approximation) is not supported")
    var auto = w[unsafe_offset=EXPLAIN_W_PERTURB] != 0.0
    if auto and data_given:
        raise Error("NotImplementedError: TreeExplainer: feature_perturbation='auto' with data is shap's"
            + " interventional algorithm, which is not available; pass"
            + " feature_perturbation='tree_path_dependent' (the node covers counted from data)")
    var entry = member_state_find(s.model)
    var family = entry[].family
    var imported = family == MEMBER_FAMILY_EXPLAIN and entry[].record.name == "ImportedTreeModel"
    var flat = (family == MEMBER_FAMILY_DART or family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES
                or family == MEMBER_FAMILY_TREE)
    if not imported and family != MEMBER_FAMILY_GBDT and not flat:
        # (w10-python, test_nested_estimators_are_state_handles[TreeExplainer-model]: a model of no tree family is
        # refused by its type first, in the door's words (csmoke_a cases2_misca2_tree_explainer_of_a_linear_model), with
        # or without data; without data it was refused "requires background data for node covers", which no data could
        # satisfy)
        raise Error("NotImplementedError: TreeExplainer requires a fitted built-in flat forest, decision tree or DART"
            + " model")
    # Without data (shap's tree_path_dependent with data=None, also feature_perturbation='auto' with no data): a flat
    # model's covers are its training node counts (`_flat_forest` / `_dart_forest`, refused in words when the model
    # holds none); an imported model's are its file's (XT_IMPORT_SHAP_PREPARE with no background, refused in words when
    # the file stores none). Was refused here for every flat model ("requires background data for node covers")
    if imported:
        var scalars = _f64_words(_export(s.model, MEMBER_BLOCK_SCALARS))
        var d = Int(scalars[0])
        s.k = max(Int(scalars[1]), 1)
        s.nt = Int(scalars[2])
        if data_given and s.d != d:
            raise Error("ValueError: TreeExplainer: data has " + String(s.d) + " features; the model reads " + String(d))
        if data_given and s.nb < 1:
            raise Error("ValueError: TreeExplainer: data must hold at least one row")
        s.d = d
        _imported_prepare(s, import_member_model(entry[].state), False)
        return
    if family == MEMBER_FAMILY_GBDT:
        _gbdt_forest(s, data_given)
        return
    if data_given and s.nb < 1:
        # (given data of no rows: no covers to count; `_tree_prepare` reads nb 0 as the training counts' form)
        raise Error("ValueError: TreeExplainer: data must hold at least one row")
    if family == MEMBER_FAMILY_DART:
        _dart_forest(s, data_given)
    else:
        _flat_forest(s, family, data_given)  # (a flat family: every other was refused by its type above)
    _tree_prepare(s)


# ---------------------------------------------------------------- the agnostic explainers' construction


def _device_route(mut s: ExplainState, family: Int, name: String, words: List[Float64]):
    """THE EXPLAINED MODEL ON THE DEVICE, decided ONCE, when the explainer is made (GPU images only: the call is not
    compiled into a CPU library). `words`: the model's NEW words (its record's). A model neither route serves keeps
    the member route, its member reading each chunk's synthetic rows on the device (`_reads_slots`).

    A FLAT FOREST (random forests, extra-trees, decision trees), when the image sets AGN_SW_DEVICE_MODEL: the unit
    (xtrees/agnostic.mojo `agn_model_unit`) is the strict increasing-tree predict of those members, word for word.
    A LINEAR MODEL, `identical` images: `_linear_route`."""
    if (s.switches & AGN_SW_DEVICE_MODEL) == 0 or s.d < 1:
        return
    if MEMBER_ROUTE_MODE == 1 and _linear_route(s, family, name, words):
        s.model_route = _MODEL_LINEAR
        return
    if len(s.labels) > 0 or s.ints:
        return
    if family == MEMBER_FAMILY_FOREST or family == MEMBER_FAMILY_EXTRA_TREES:
        s.rf_input = family == MEMBER_FAMILY_FOREST
        s.model_route = _MODEL_FOREST
    elif family == MEMBER_FAMILY_TREE:
        # a tree's layout is NEW word 1: 0 the RF layout, 1 the ExtraTrees one (splitter='random')
        if len(words) > 1:
            s.rf_input = words[1] == 0.0
            s.model_route = _MODEL_FOREST


def _linear_route(mut s: ExplainState, family: Int, name: String, words: List[Float64]) -> Bool:
    """Whether the explained method of the model is a linear one the device route answers, with its words written: the
    cell its own predict runs (`model_link`) and what that predict makes of the scores (`model_head`, `table`). Once per
    construction.

      LINEAR      LinearRegression, Ridge: AGN_LINK_PINNED (glm/linear_member.mojo).
      CD          Lasso, ElasticNet: AGN_LINK_CONTRACT (x_linear/cd_member.mojo).
      LINEAR_EXT  OrthogonalMatchingPursuit(CV), the MultiTask four, TheilSenRegressor, RANSACRegressor:
                  x_linear/linext_cells.mojo `lx_predict_cell`, the statements of x_linear's identity link. (A
                  RANSACRegressor over an estimator of its own has no coefficients: `_linear_block` answers none, and
                  its member runs.)
      XLINEAR     the generalized linear, Huber, Bayesian, ARD, LARS, quantile and CV regressors: x_linear's link, the
                  log link of the first three; RidgeClassifier(CV): the class's label; LogisticRegressionCV: its
                  probabilities. IsotonicRegression is no linear model.
      SGD         SGDRegressor, PassiveAggressiveRegressor; SGDClassifier's probabilities (one sigmoid a score, then the
                  row's link) or label, Perceptron's and PassiveAggressiveClassifier's label; SGDOneClassSVM's 1 / -1.
      LOGISTIC    LogisticRegression's probabilities, QNRegressor: AGN_LINK_QN (glm/qn_infer.mojo).
      LINEAR_SVM  LinearSVC's label, LinearSVR: AGN_LINK_QN (glm/linear_svm_member.mojo)."""
    var proba = s.operation == MEMBER_OP_PREDICT_PROBA
    if s.wide and not proba:
        return False
    var link = 0
    var head = AGN_HEAD_NONE
    if family == MEMBER_FAMILY_LINEAR:
        link = AGN_LINK_PINNED
    elif family == MEMBER_FAMILY_CD:
        link = AGN_LINK_CONTRACT
    elif family == MEMBER_FAMILY_LOGISTIC or family == MEMBER_FAMILY_LINEAR_SVM:
        link = AGN_LINK_QN
        if proba:
            head = AGN_HEAD_QN_PROBA
    elif family == MEMBER_FAMILY_SGD:
        if proba:
            link = 2  # x_linear LINK_SIGMOID
            head = AGN_HEAD_SGD_PROBA
        elif s.ints:
            head = AGN_HEAD_SIDE
            s.table = [Float32(-1.0), Float32(1.0)]
    elif family == MEMBER_FAMILY_XLINEAR and name != "IsotonicRegression":
        if proba:
            head = AGN_HEAD_LRCV_PROBA
        # PoissonRegressor, GammaRegressor, TweedieRegressor (kinds 0 .. 2): NEW word 3 is 1 for the log link
        elif len(words) > 3 and words[0] <= 2.0 and words[3] == 1.0:
            link = 1
    elif family != MEMBER_FAMILY_LINEAR_EXT:
        return False
    if len(s.labels) > 0:
        head = AGN_HEAD_CLASS
        s.table = s.labels.copy()
    elif s.ints and head != AGN_HEAD_SIDE:
        return False
    s.model_link = link
    s.model_head = head
    return True


def _keep_slots(mut s: ExplainState) raises:
    """What the device routes read of the explainer itself, put on its device ONCE, when it is made: the background and,
    for this state's own copy of a linear model, its [coef | intercept] rows (a HELD model may be fitted again: its rows
    are read at each call). Freed with the state (`_free`). Before, each chunk uploaded both."""
    if not member_handoff_route(s.route):
        return
    s.bg_slot = member_handoff_input(s.route, Int(s.bg.unsafe_ptr()), s.nb, s.d)
    if s.model_route == _MODEL_LINEAR and not s.held:
        try:
            var block = _linear_block(s)
            if len(block) > 0:
                s.wb_slot = member_handoff_input(s.route, Int(block.unsafe_ptr()), len(block) // (s.d + 1), s.d + 1)
            _ = len(block)  # read through its address above
        except error:
            member_handoff_free(s.bg_slot)
            raise error^


def _reads_slots(s: ExplainState, plan: MemberPlan, caps: Int) -> Bool:
    """Whether the explained model's member reads a chunk's synthetic rows from a slot of the explainer's device (THE
    DEVICE HAND-OFF, core/member_device_io.mojo). `caps`: what its state answers of itself (`_capabilities_of`)."""
    return (member_device_x(caps, s.operation) and member_handoff_route(plan.route)
            and member_handoff_routes_match(s.route, plan.route))


def _capabilities_of(s: ExplainState, plan: MemberPlan, state: Int) raises -> Int:
    """The explained state's own capability word: the construction's for the copy this explainer owns; asked again, once a
    values call, of a HELD model, which may have been fitted again since."""
    if not s.held:
        return s.caps
    var ask = MemberCall(plan.route, state)
    return member_call(plan.member, MEMBER_OP_CAPABILITIES, ask)


def _agnostic_new(mut s: ExplainState, w: _F64Words) raises:
    """KernelExplainer / PermutationExplainer's construction (the door's `_construct` :369-448): the explained
    method, the model on the background through the native model handle, its mean (and link) as expected_value."""
    var name = _name(s.kind)
    if w[unsafe_offset=EXPLAIN_W_SEED_GIVEN] != 0.0:
        # (parity-wiring, lane seeds W9: word 10 holds the int's int64 BITS, explain.json form word "bits"; its float64
        # value rounded every seed above 2**53)
        var seed = seed_of_word(w[unsafe_offset=EXPLAIN_W_SEED])
        if seed < 0:
            raise Error(_SEED_TEXT)
        s.seed = seed
    s.logit = s.kind == EXPLAIN_KIND_KERNEL and w[unsafe_offset=EXPLAIN_W_LINK] == 1.0
    var entry = member_state_find(s.model)
    ref record = entry[].record
    if record.role == SCHEMA_ESTIMATOR_FORECASTER:
        raise Error("TypeError: " + name + " explains a model of the feature rows X; " + record.name
            + " is a forecaster: its predict takes a forecast horizon, not rows of features, so it has no output "
            + "over X to explain (shap: Provided model function fails when applied to the provided data set.)")
    if record.name == "MultiOutputClassifier":
        raise Error(_MULTI_REFUSAL)
    if s.nb < 1:
        raise Error("ValueError: " + name + " requires at least one background row")
    var caps_call = MemberCall(entry[].plan.route, entry[].state)
    var caps = member_call(entry[].plan.member, MEMBER_OP_CAPABILITIES, caps_call)
    s.caps = caps
    # `_method_of` (:260): a classifier's predict_proba (a hard VotingClassifier has none), else predict
    var hard = False
    for i in range(len(record.keys)):  # small-loop(the model's named values)
        if record.keys[i] == "voting" and record.values[i].kind == SCHEMA_VALUE_TEXT and record.values[i].text == "hard":
            hard = True
    var classifier = record.role == SCHEMA_ESTIMATOR_CLASSIFIER
    if classifier and not hard and (caps & MEMBER_CAN_PREDICT_PROBA) != 0:
        s.operation = MEMBER_OP_PREDICT_PROBA
    elif (caps & MEMBER_CAN_PREDICT) != 0:
        s.operation = MEMBER_OP_PREDICT
    else:
        raise Error("TypeError: the explained mojolearn estimator has no native predict")
    # the output's width and dtype for this method (the member's OUTPUTS): float64 written wide and narrowed, int32 /
    # int64 codes (a classifier's predict: its labels) or values (an outlier detector's predict)
    var ask = MemberCall(entry[].plan.route, entry[].state)
    ask.flags = s.operation
    ask.x = MemberMatrix(Int(s.bg.unsafe_ptr()), s.nb, s.d, MEMBER_F32)
    var plan = entry[].plan.copy()
    # its own predict's option words (none for almost every class; GradientBoosting's: the raw scores)
    plan.call_options = gbdt_raw_call_words(record.name, record.call_words)
    if record.name == "GradientBoosting":  # (its answer is sized by what is asked: the raw scores)
        member_call_options(plan, ask)
    _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
    var dtype = ask.out_dtype & MEMBER_DTYPE_MASK
    s.k = max(ask.out_cols, 1)
    s.wide = dtype == MEMBER_F64 or dtype == MEMBER_I64
    var integral = dtype == MEMBER_I32 or dtype == MEMBER_I64
    if integral and classifier and s.operation == MEMBER_OP_PREDICT:
        if len(record.labels) == 0 or record.labels[0].dtype == MEMBER_LABELS_TEXT:
            raise Error(_LABELS_REFUSAL)
        ref labels = record.labels[0]
        for c in range(len(labels.words)):  # small-loop(the classes)
            if labels.dtype == MEMBER_I64:
                s.labels.append(Float32(Int(bitcast[DType.int64](labels.words[c]))))
            else:
                s.labels.append(Float32(bitcast[DType.float64](labels.words[c])))
        s.k = 1
    elif integral:
        s.ints = True
    s.parallel = MEMBER_ROUTE_COLUMN_HOST and (caps & MEMBER_GIL_FREE) != 0
    if not host_all_finite_f32(_F32P(unsafe_from_address=Int(s.bg.unsafe_ptr())), s.nb * s.d):
        raise Error(_NONFINITE)
    s.ev64 = List[Float64](length=s.k, fill=0.0)
    var handle = AgnMember(plan.member, Int(MutPointer(to=plan)), entry[].state, s.operation, Int(s.bg.unsafe_ptr()),
                           s.nb, s.d, s.k, s.parallel, s.wide, MEMBER_ROUTE_COLUMN_HOST, s.glue,
                           Int(s.labels.unsafe_ptr()) if len(s.labels) > 0 else 0, len(s.labels), s.ints)
    agn_expected_run(s.glue, handle.explained(), s.nb, s.k, s.logit, Int(s.ev64.unsafe_ptr()))
    _ = handle^
    _ = plan.family  # read by address through the RUN above
    s.switches = xt_fast_switches(s.glue)  # the image's constant word, asked once here (it was asked at every call)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        _device_route(s, entry[].family, record.name, record.words)
        _keep_slots(s)  # last: a construction that raises keeps no slot


# ---------------------------------------------------------------- the calls


def _value(call: _CallPtr, k: Int) -> SchemaValue:
    if call[].values == 0 or k >= call[].value_count:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    return _VP(unsafe_from_address=call[].values)[unsafe_offset=k].copy()


# _hp: deleted by lane dedup-core (2026-12-10); the one body is core/member_hp_dtype.mojo, imported as `_hp`.


def _rows(s: _StatePtr, call: _CallPtr, mut n: Int) raises -> List[Float32]:
    """X (array 0) as float32 C-order rows (the door's `_snapshot(X, "<f4", 2)`: one cast, split across the host
    cores), its feature count the explainer's."""
    var name = _name(s[].kind)
    if call[].array_count < 1 or call[].arrays == 0 or _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0] == 0:
        raise Error("TypeError: " + name + ".shap_values() missing required argument: 'X'")
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=0]) if call[].array_ranks != 0 else 2
    var word = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=0]) if call[].array_dtypes != 0 else MEMBER_F32
    if rank != 2 or call[].array_shapes == 0:
        raise Error("mojolearn: X must be 2-D, got " + String(rank) + "-D")
    # lane w22-core (JM2 of wave23-core-causes-w23-jm): a column-major X (MOJOLEARN_LAYOUT_COLUMN_MAJOR, 256: Julia's
    # and MATLAB's arrays) is converted once here, as the core converts every layout (AGENTS.md part 2), never refused
    var column_major = (word & 256) != 0
    var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=0])
    n = Int(extents[unsafe_offset=0])
    var d = Int(extents[unsafe_offset=1])
    if d != s[].d:
        if s[].kind == EXPLAIN_KIND_TREE and s[].nb == 0:
            raise Error("ValueError: X has " + String(d) + " features; the explained model reads " + String(s[].d))
        if s[].kind == EXPLAIN_KIND_TREE:
            raise Error("ValueError: X feature count differs from TreeExplainer background data")
        raise Error("ValueError: X has " + String(d) + " features, data has " + String(s[].d))
    var code = _hp(word & MEMBER_DTYPE_MASK)
    if code < 0:
        raise Error("TypeError: " + name + ": X must hold numbers")
    # every word is written by the cast (audit-misc: no zero fill first; an empty X keeps one zero word)
    var out = List[Float32](unsafe_uninit_length=n * d) if n * d > 0 else List[Float32](length=1, fill=Float32(0))
    if n * d > 0 and column_major:
        # cast in the caller's order, then the one reorder (core/member_convert.mojo, row tasks over the host cores):
        # a column-major n x d block is a row-major d x n one, written column-major it is X row-major
        var cast = List[Float32](unsafe_uninit_length=n * d)
        _ = admitted_cast_elements(_IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0], code, Int(cast.unsafe_ptr()), HP_F32,
                                   n * d)
        member_convert(Int(cast.unsafe_ptr()), MEMBER_I32, n, Int(out.unsafe_ptr()), MEMBER_I32, d, n, True)
        _ = len(cast)  # read through its address above
    elif n * d > 0:
        _ = admitted_cast_elements(_IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0], code, Int(out.unsafe_ptr()), HP_F32,
                                   n * d)
    return out^


def _put(call: _CallPtr, var name: String, var bytes: List[UInt8], dtype: Int, var shape: List[Int]):
    """A RESULT field of rank len(shape) (rows shape[0], cols the product of the rest)."""
    if call[].result_sink == 0:
        return
    var cols = 1
    for i in range(1, len(shape)):  # small-loop(the field's extents)
        cols *= shape[i]
    var rank = len(shape)
    var field = ResultArray(name^, dtype, rank, shape[0], cols if rank > 1 else 0, bytes^)
    if rank > 2:
        field.shape = shape^
    _RESULTS(unsafe_from_address=call[].result_sink)[].append(field^)


def _tree_call_words(call: _CallPtr, who: String, values_form: Bool) raises:
    """`_shap_call_words` (:501): y None, tree_limit None or -1, approximate False, check_additivity a bool."""
    if _value(call, 0).kind != SCHEMA_VALUE_NONE:
        raise Error("NotImplementedError: TreeExplainer." + who + "(y=...) explains a loss, which needs"
            + " model_output='log_loss' (not available); pass y=None")
    var limit = _value(call, 1)
    if limit.kind != SCHEMA_VALUE_NONE and not (limit.kind == SCHEMA_VALUE_INT and Int(limit.integer) == -1):
        raise Error("NotImplementedError: TreeExplainer." + who + " explains every tree; tree_limit must be None"
            + " or -1")
    if values_form:
        var approximate = _value(call, 2)
        if approximate.kind != SCHEMA_VALUE_BOOL or approximate.number != 0.0:
            raise Error("NotImplementedError: TreeExplainer.shap_values(approximate=True) is not supported")
        if _value(call, 3).kind != SCHEMA_VALUE_BOOL:
            raise Error("TypeError: TreeExplainer.shap_values check_additivity must be a bool")


def _tree_values(s: _StatePtr, call: _CallPtr, interactions: Bool) raises:
    """`trees_explainer_operation` values (:960-992) / `_interactions` (:870-914)."""
    if s[].closed:
        raise Error("RuntimeError: this TreeExplainer has been closed")
    var who = String("shap_interaction_values") if interactions else String("shap_values")
    _tree_call_words(call, who, not interactions)
    var n = 0
    var x = _rows(s, call, n)
    var d = s[].d
    var k = s[].k
    var count = n * d * (d if interactions else 1) * k
    # the values are written straight into the RESULT field's bytes (zeroed: the glue adds into them); audit-misc:
    # they were written into a float32 list, then copied once more into a second buffer per call (n d d k words for
    # the interactions)
    var bytes = List[UInt8](length=max(count, 1) * 4, fill=UInt8(0))
    var phi = _F32P(unsafe_from_address=Int(bytes.unsafe_ptr()))
    if n > 0:
        if s[].handle > 0:
            var op: Int
            if s[].form == _FORM_IMPORTED:
                op = XT_IMPORT_SHAP_INTERACTIONS if interactions else XT_IMPORT_SHAP_VALUES
            else:
                op = XT_TREE_SHAP_CACHE_INTERACTIONS if interactions else XT_TREE_SHAP_CACHE_VALUES
            _ = xt_shap_handle_values(s[].glue, op, s[].handle, Int(x.unsafe_ptr()), Int(phi), n,
                                      s[].slots, s[].width)
        else:
            var words: List[Int] = [n, d, s[].nt, k, s[].nn, s[].slots, s[].width]
            _ = xt_tree_shap_values(s[].glue, s[].forest_words(), Int(s[].scales.unsafe_ptr()),
                                    Int(s[].cover.unsafe_ptr()), Int(x.unsafe_ptr()), Int(phi), words,
                                    interactions)
    _ = len(x)
    var shape: List[Int] = [n, d]
    if interactions:
        shape.append(d)
    if k > 1:
        shape.append(k)
    _put(call, who^, bytes^, MEMBER_F32, shape^)


def _release(s: _StatePtr):
    """The prepared glue handle released by its operation (the door's TreeShapOwner.close); never raises."""
    var handle = s[].handle
    s[].handle = 0
    if handle > 0:
        try:
            xt_handle_release(s[].glue, s[].release_op, handle)
        except:
            pass


def _forest_request(s: _StatePtr, mut req: AgnRequest) raises:
    """THE FLAT FOREST'S WORDS of one values call (`_MODEL_FOREST`): the addresses of the model's own five arrays (no
    copy) and [trees, nodes, outputs, features, background rows, rf_input], for the RUN's one upload. Seven member
    questions a call, none a chunk. They are read at the call and not kept: a HELD model (EXPLAIN_W_HELD) may have been
    fitted again since. The request is left on the member route where the forest is not the unit's: a multi-output
    classifier (class word and leaf width differ, `_flat_forest`), another width than the explainer's (the member
    refuses it in its words), a count past the upload's Int32 range, and in an `identical` image a forest that
    predicts by groves (another fold order, so other bits)."""
    var scalars = _view(s[].model, MEMBER_BLOCK_SCALARS)
    if not scalars.dense_host(MEMBER_F64) or scalars.cols < 5:
        return
    var w = _F64Words(unsafe_from_address=scalars.data)
    var trees = Int(w[unsafe_offset=1])
    var nodes = Int(w[unsafe_offset=2])
    var outputs = Int(w[unsafe_offset=3])
    var classes = Int(w[unsafe_offset=4])
    if Int(w[unsafe_offset=0]) != s[].d or outputs != s[].k or (classes >= 2 and classes != outputs):
        return
    if trees < 1 or nodes < 1 or nodes > 2147483647 // outputs or s[].nb > 2147483647 // s[].d:
        return
    comptime if MEMBER_ROUTE_MODE == 1:
        if _F64Words(unsafe_from_address=_view(s[].model, _FM_ENGINE).data)[unsafe_offset=0] != 0.0:
            return
    var arrays = List[Int](capacity=5)
    for block in range(_FM_OFFSETS, _FM_LEAVES + 1):  # small-loop(the five model arrays)
        arrays.append(_view(s[].model, block).data)
    req.forest = arrays^
    req.forest_words = [trees, nodes, outputs, s[].d, s[].nb, 1 if s[].rf_input else 0]


def _linear_fits(s: ExplainState, scores: Int) -> Bool:
    """Whether a linear model of `scores` coefficient rows makes the explainer's k outputs (`model_head`)."""
    if s.model_head == AGN_HEAD_NONE:
        return scores == s.k
    if s.model_head == AGN_HEAD_CLASS or s.model_head == AGN_HEAD_SIDE:
        return scores >= 1 and len(s.table) == (2 if scores == 1 else scores)
    return s.k == (2 if scores == 1 else scores)


def _linear_block(s: ExplainState) raises -> List[Float32]:
    """THE LINEAR MODEL'S [coef | intercept] ROWS (`_MODEL_LINEAR`), one a score: the words its own predict reads. The
    coefficients are COEF; the intercepts are SCALARS' leading float64 words for LinearRegression, Ridge, Lasso,
    ElasticNet and the x_linear regressors (their own predicts narrow them the same way), else INTERCEPT, SGDOneClassSVM's
    offset_ with its sign changed, as its own decision block holds it. Two member questions and one copy: once an
    explainer that owns its model, once a values call for a HELD one, none a chunk. Empty where the model's extents are
    not the explainer's, or it has no coefficients (a RANSACRegressor over its own estimator): the member then answers, or
    refuses in the model's words."""
    var d = s.d
    var coef = MemberMatrix(0, 0, 0)
    try:
        coef = _view(s.model, MEMBER_BLOCK_COEF)
    except error:
        if not String(error).startswith("AttributeError:"):
            raise error^
    var fits = coef.rows
    if fits < 1 or not coef.dense_host(MEMBER_F32) or coef.cols != d or not _linear_fits(s, fits):
        return List[Float32]()
    var family = member_state_find(s.model)[].family
    var scalars = (family == MEMBER_FAMILY_LINEAR or family == MEMBER_FAMILY_CD
                   or (family == MEMBER_FAMILY_XLINEAR and s.model_head == AGN_HEAD_NONE))
    var bias = _view(s.model, MEMBER_BLOCK_SCALARS if scalars else MEMBER_BLOCK_INTERCEPT)
    if not bias.dense_host(MEMBER_F64 if scalars else MEMBER_F32) or bias.cols < fits:
        return List[Float32]()
    var block = List[Float32](unsafe_uninit_length=fits * (d + 1))
    var w = _F32P(unsafe_from_address=coef.data)
    for t in range(fits):  # small-loop(the model's scores: one row copied each)
        unsafe_memcpy(dest=block.unsafe_ptr().unsafe_offset(t * (d + 1)), src=w.unsafe_offset(t * d), count=d)
        block[t * (d + 1) + d] = (Float32(_F64Words(unsafe_from_address=bias.data)[unsafe_offset=t]) if scalars
                                  else _F32P(unsafe_from_address=bias.data)[unsafe_offset=t])
    if s.model_head == AGN_HEAD_SIDE:
        block[d] = -block[d]
    return block^


def _agnostic_values(s: _StatePtr, call: _CallPtr) raises:
    """`_kernel_values_over` (:1368) / `_permutation_values_over` (:1554): the settings, the rows, the RUN over the
    native model handle, the float64 values."""
    var name = _name(s[].kind)
    var ns = 0
    var npm = 0
    if s[].kind == EXPLAIN_KIND_KERNEL:
        var nsamples = _value(call, 0)
        var l1 = _value(call, 1)
        var l1_ok = ((l1.kind == SCHEMA_VALUE_TEXT and l1.text == "auto") or (l1.kind == SCHEMA_VALUE_BOOL
                     and l1.number == 0.0) or (l1.kind == SCHEMA_VALUE_INT and Int(l1.integer) == 0))
        if not l1_ok:
            raise Error("NotImplementedError: KernelExplainer carries no l1 feature selection; l1_reg must be 'auto',"
                + " False or 0")
        if nsamples.kind == SCHEMA_VALUE_TEXT and nsamples.text == "auto":
            ns = 2 * s[].d + 2048  # 'auto': 2 M + 2048 over the explainer's features
        elif nsamples.kind == SCHEMA_VALUE_INT:
            ns = Int(nsamples.integer)
        else:
            raise Error("TypeError: nsamples must be an int or 'auto'")
    else:
        var given = _value(call, 0)
        if given.kind != SCHEMA_VALUE_INT:
            raise Error("TypeError: npermutations must be an int")
        npm = Int(given.integer)
        if npm < 1:
            raise Error("ValueError: npermutations must be >= 1")
    var n = 0
    var x = _rows(s, call, n)
    var d = s[].d
    var k = s[].k
    var count = n * d * k
    # written straight into the RESULT field's bytes (zeroed as before); audit-misc: no second copy per call
    var bytes = List[UInt8](length=max(count, 1) * 8, fill=UInt8(0))
    var phi = _F64Words(unsafe_from_address=Int(bytes.unsafe_ptr()))
    if n > 0:
        var entry = member_state_find(s[].model)
        var plan = entry[].plan.copy()
        plan.call_options = gbdt_raw_call_words(entry[].record.name, entry[].record.call_words)  # as `_agnostic_new`'s
        if len(s[].labels) == 0:
            # the door's width test (bindings/trees_agnostic_native_door.mojo:775-777, :1156-1157, :1235-1236), in its
            # words and before its finite test: the explained model refitted since construction to another output
            # width (another class count) is refused, never explained with the construction's k. One OUTPUTS question
            # per values call (the construction's, `_agnostic_new`), no copy; the labels route's width is 1 by design
            var ask = MemberCall(entry[].plan.route, entry[].state)
            ask.flags = s[].operation
            ask.x = MemberMatrix(Int(s[].bg.unsafe_ptr()), s[].nb, d, MEMBER_F32)
            if entry[].record.name == "GradientBoosting":
                member_call_options(plan, ask)
            _ = member_call(plan.member, MEMBER_OP_OUTPUTS, ask)
            if max(ask.out_cols, 1) != k:
                raise Error("ValueError: the explained model output width changed after construction")
        if not host_all_finite_f32(_F32P(unsafe_from_address=Int(x.unsafe_ptr())), n * d):
            raise Error(_NONFINITE)
        var req = AgnRequest(Int(x.unsafe_ptr()), Int(s[].bg.unsafe_ptr()), Int(phi), n, s[].nb, d, k,
                             s[].seed, s[].switches, MEMBER_ROUTE_MODE != 1, MEMBER_ROUTE_COLUMN_HOST)
        var linear = List[Float32]()
        var linear_at = 0
        var handed = False
        var caps = _capabilities_of(s[], plan, entry[].state)
        # a model that reads its rows together is asked about the background's rows at a time (`AgnMember.together`)
        var together = s[].nb if (caps & MEMBER_ROWS_TOGETHER) != 0 else 0
        req.together = together > 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            # the model on the device (`_device_route`): its words once a call, so no chunk's synthetic rows come home
            if s[].bg_slot.given():
                req.bg = fold_x_word(s[].bg_slot.slot)
            if s[].model_route == _MODEL_FOREST:
                _forest_request(s, req)
            elif s[].model_route == _MODEL_LINEAR:
                if s[].wb_slot.given():
                    linear_at = fold_x_word(s[].wb_slot.slot)
                    req.fits = s[].wb_slot.rows
                else:
                    linear = _linear_block(s[])
                    if len(linear) > 0:
                        linear_at = Int(linear.unsafe_ptr())
                        req.fits = len(linear) // (d + 1)
                req.head = s[].model_head
                req.table_n = len(s[].table)
                req.table = Int(s[].table.unsafe_ptr()) if req.table_n > 0 else 0
            if linear_at == 0 and not req.device_forest():
                handed = _reads_slots(s[], plan, caps)
        # lane w1027: a model whose member leaves its outputs in a slot too (core/member_abi.mojo
        # MEMBER_DEVICE_DST_PREDICT) is read there by the stream (`AgnMember.out_handed`); one mask test a values call
        var out_handed = handed and member_device_dst(caps, s[].operation)
        var handle = AgnMember(plan.member, Int(MutPointer(to=plan)), entry[].state, s[].operation,
                               Int(x.unsafe_ptr()), n, d, k, s[].parallel, s[].wide, MEMBER_ROUTE_COLUMN_HOST,
                               s[].glue, Int(s[].labels.unsafe_ptr()) if len(s[].labels) > 0 else 0,
                               len(s[].labels), s[].ints, handed, together, out_handed)
        if s[].kind == EXPLAIN_KIND_KERNEL:
            agn_kernel_values_run(s[].glue, req, ns, Int(s[].ev64.unsafe_ptr()), s[].logit, linear_at,
                                  s[].model_link, handle)
        else:
            agn_permutation_values_run(s[].glue, req, npm, linear_at, s[].model_link, handle)
        s[].execution = List[Int32](length=1, fill=Int32(handle.crossed))
        _ = len(linear)  # read by address through the RUN above
        _ = handle^
        _ = req^
        _ = plan.family  # read by address through the RUN above
    _ = len(x)
    var shape: List[Int] = [n, d]
    if k > 1:
        shape.append(k)
    _put(call, String("shap_values"), bytes^, MEMBER_F64, shape^)


# ---------------------------------------------------------------- construction, free, export, the entry


def _new(call: _CallPtr) raises -> Int:
    if call[].param_count < EXPLAIN_HEAD or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an explainer member takes at least " + String(EXPLAIN_HEAD) + " words")
    var w = _F64Words(unsafe_from_address=call[].params)
    var kind = Int(w[unsafe_offset=EXPLAIN_W_KIND])
    if kind < EXPLAIN_KIND_TREE or kind > EXPLAIN_KIND_PERMUTATION:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Explain member kind " + String(kind) + " is not published by this entry")
    var s = ExplainState(kind, call[].route)
    s.model = Int(bitcast[DType.int64](w[unsafe_offset=EXPLAIN_W_MODEL]))
    s.held = w[unsafe_offset=EXPLAIN_W_HELD] != 0.0
    if s.model == 0:
        raise Error("TypeError: " + _name(kind) + " requires a fitted Mojolearn estimator (a state handle of this "
            + "library) as model")
    var given = w[unsafe_offset=EXPLAIN_W_DATA]
    var data_given = given != 0.0
    if data_given:
        s.nb = Int(w[unsafe_offset=EXPLAIN_W_DATA + 1])
        s.d = Int(w[unsafe_offset=EXPLAIN_W_DATA + 2])
        s.bg = member_matrix_take_f32(call[].params, given, EXPLAIN_HEAD, s.nb * s.d)
    if kind == EXPLAIN_KIND_TREE:
        _tree_new(s, w, data_given)
    else:
        if not data_given:
            raise Error("TypeError: " + _name(kind) + ".__init__() missing 1 required positional argument: 'data'")
        _agnostic_new(s, w)
    s.scalars[0] = Float64(s.k)
    s.scalars[1] = Float64(s.d)
    var made = unsafe_alloc[ExplainState](1)
    made.unsafe_write(s^)
    return Int(made)


def _free(state: Int):
    if state == 0:
        return
    var s = _StatePtr(unsafe_from_address=state)
    _release(s)
    try:
        member_handoff_free(s[].bg_slot)  # (nothing without one)
        member_handoff_free(s[].wb_slot)
    except:
        pass  # (FREE never raises; the store keeps the slot)
    var model = s[].model
    var held = s[].held
    s.unsafe_deinit_pointee()
    s.unsafe_free()
    if model > 0 and not held:
        # the model copy this state owns (W-META-1), whole: its member FREE, a META plan store entry, its table entry and
        # (lane w776) the nested states the copy owns, each freed the same way. A copy of a model that was LOADED owns the
        # nested estimators its values name (lane w773); a nested meta-estimator's plan store entry stayed for the
        # process's life
        member_state_free_made(model)


def _export_block(s: _StatePtr, call: _CallPtr) raises:
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        # THE WALK (leftovers2, 2026-12-07: the model file, core/member_meta_archive.mojo): one block, SCALARS. Every
        # other word of an explainer is made at its construction from its settings, its background and its FITTED
        # model copy, which the file holds as the model value's fitted NAMED node: the load makes the model, then the
        # explainer by name from it (the same prepare, the same expected value), and imports SCALARS as the check
        # that the explainer made back is the one saved
        if call[].block != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an explainer's walk has 1 block, asked block " + String(call[].block))
        call[].out_cols = 1
        call[].block = MEMBER_BLOCK_SCALARS
        call[].dst = MemberMatrix(Int(s[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        return
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(s[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        return
    if block == EXPLAIN_BLOCK_EXPECTED:
        if s[].kind == EXPLAIN_KIND_TREE:
            call[].dst = MemberMatrix(Int(s[].ev32.unsafe_ptr()), 1, s[].k, MEMBER_F32)
        else:
            call[].dst = MemberMatrix(Int(s[].ev64.unsafe_ptr()), 1, s[].k, MEMBER_F64)
        return
    if block == EXPLAIN_BLOCK_EXECUTION and s[].kind != EXPLAIN_KIND_TREE:
        if len(s[].execution) == 0:
            raise Error("AttributeError: '" + _name(s[].kind) + "' object has no attribute 'execution_'")
        call[].dst = MemberMatrix(Int(s[].execution.unsafe_ptr()), 1, 1, MEMBER_I32)
        return
    raise Error("ValueError: mojolearn core: " + _name(s[].kind) + " has no block " + String(block))


def _import_block(s: _StatePtr, call: _CallPtr) raises:
    """IMPORT of THE WALK's one block (`_export_block`): the saved [n_outputs_, n_features_in_] must be the ones the
    construction from the saved model and background made, else the file is refused in words. Once per load."""
    var x = call[].x
    if call[].block != MEMBER_BLOCK_SCALARS or x.rows * x.cols != 2 or (x.dtype & MEMBER_DTYPE_MASK) != MEMBER_F64:
        raise Error("ValueError: mojolearn: the model bytes hold block " + String(call[].block) + " (" + String(x.rows)
            + " x " + String(x.cols) + "), which a " + _name(s[].kind) + " does not take")
    var w = _F64Words(unsafe_from_address=x.data)
    if w[unsafe_offset=0] != s[].scalars[0] or w[unsafe_offset=1] != s[].scalars[1]:
        raise Error("ValueError: mojolearn: the model bytes hold a " + _name(s[].kind) + " of " + String(Int(w[unsafe_offset=0]))
            + " outputs and " + String(Int(w[unsafe_offset=1])) + " features; the one made from its saved model has "
            + String(s[].k) + " and " + String(s[].d))


def _explain_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        return MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
    if operation == MEMBER_OP_NEW:
        call[].state = _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    if call[].state == 0:
        raise Error("RuntimeError: mojolearn core: an explainer member call names no state")
    var s = _StatePtr(unsafe_from_address=call[].state)
    if operation == MEMBER_OP_EXPORT:
        _export_block(s, call)
        return 0
    if operation == MEMBER_OP_IMPORT:
        _import_block(s, call)  # THE WALK's check block (the model file's load, leftovers2)
        return 0
    if operation != MEMBER_OP_PREDICT or (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(_name(s[].kind), operation)
    var q = call[].block
    if s[].kind == EXPLAIN_KIND_TREE:
        if q == EXPLAIN_Q_VALUES:
            _tree_values(s, call, False)
        elif q == EXPLAIN_Q_INTERACTIONS:
            _tree_values(s, call, True)
        elif q == EXPLAIN_Q_CLOSE:
            _release(s)
            s[].closed = True
        else:
            member_unsupported(_name(s[].kind), operation)
    elif q == EXPLAIN_Q_VALUES:
        _agnostic_values(s, call)
    else:
        member_unsupported(_name(s[].kind), operation)
    return 0


def explain_member_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the explainers (EXPLAIN kinds 0 .. 2; schema `MEMBER_ABI`), LATE-BOUND
    (core/member_late_entry.mojo: it calls the model's member through the state table; the construction path
    publishes it)."""
    try:
        var word = _explain_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
