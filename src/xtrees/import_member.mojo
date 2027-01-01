# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ImportedTreeModel AS A MEMBER (lane misc-a, 2026-12-07; docs/plans/C_LIBRARY_PASS3_SPEC.md 1.6 TREEX, 5.1 'FOREST /
GBDT import constructors'): an XGBoost JSON, LightGBM text or CatBoost JSON model loaded into the x_trees glue entry's registry and
predicted by its kernels, Python-free: the EXPLAIN family's (56) kind 3 (the family of the TREEX group, whose tree
explainer reads this model too). The x_trees glue operations are the ones the Python door calls
(bindings/trees_import_door.mojo): XT_IMPORT_LOAD at NEW (`_construct` :79-176), XT_IMPORT_PREDICT
(`_predict` :312-381), XT_IMPORT_SHAP_PREPARE / _CONTRIBS / _RELEASE (`_contributions` :248-305), XT_IMPORT_RELEASE
at FREE; the checks and words are the door's, in its order. No kernel of its own.

The route (core/member_route_rows_explain.mojo): `route.entry` the column's x_trees glue entry
(xtrees/glue_runs.mojo `x_trees_glue_v1`), the image the model is loaded into and predicted on.

MEMBER_OP_NEW parameters (Float64 words; core/schema/explain.json, the source hook
xtrees/import_schema.mojo `import_source_hook`):
  [0] kind 3, [1] format (IMP_FORMAT_AUTO 0, _XGBOOST 1, _LIGHTGBM 2, _CATBOOST 4), [2] 1: the text is a path (model_file), 0: the
  model text (model_str), 2: the text a save carried of a model_file, [3] its UTF-8 byte count B, [4 ..] the bytes,
  eight per word (core/cluster_member_words.mojo `member_words_append_text`)
Options of PREDICT (MEMBER_FIT_OPTIONS on the call: the method's keywords, spec C22; absent: the defaults):
  [0] output_margin, [1] pred_leaf, [2] raw_score, [3] start_iteration, [4] num_iteration given, [5] num_iteration,
  [6] missing given, [7] missing, [8] pred_contribs, [9] pred_interactions, [10] approx_contribs, [11] pred_contrib,
  [12] validate_features (default 1), [13] strict_shape, [14] training
Views: X dense row-major host float32 (NaN a missing value). CatBoost also reads categorical
columns from the category keys and column indices in x_text and x_text_info. PREDICT writes, by the options, the outputs (float32,
n x (1 or k)), the leaf ids (int32, n x trees in range) or the contributions (float32, n x k (d + 1), or with
pred_interactions n x k (d + 1)^2: the C form flattens XGBoost's rank-3 / rank-4 layouts row-major per row).
EXPORT MEMBER_BLOCK_SCALARS: float64 [n_features_in_, n_outputs_, n_trees_, n_iterations_, n_classes_].
EXPORT by name only (lane parity-classic2: the door's `_construct` :140-186 fields, kept at NEW from the glue's
XT_IMPORT_TEXTS and the meta words): IMPORT_BLOCK_OBJECTIVE `objective_` (one NUL-ended UTF-8 value, MEMBER_U8),
IMPORT_BLOCK_FORMAT `format_` ('xgboost', 'lightgbm' or 'catboost', one value), IMPORT_BLOCK_FEATURE_NAMES `feature_names` (the
stored names, each NUL-ended; 0 x 0 when the file stores none: Python's None), IMPORT_BLOCK_CLASSES `classes_`
(the labels a CatBoost classifier stores: int64, float64 when one of them is not an integer, or strings, each
NUL-ended UTF-8 as MEMBER_U8; else 0 .. n_classes_ - 1; a regressor objective refuses it as Python's missing
attribute). SETTINGS_IMPORT_CONTENT_BLOCK
(core/settings_path_words.mojo, FAMILY + 7; w7-audit): a model_file's SHA-256, 64 hex bytes taken once at NEW, for
the fitted digest (0 x 0 for a model_str).

The state is owned here, in a process-wide store of fixed chunks (core/covariance_member.mojo's form); the model in
the glue entry's registry under its handle, released at FREE. Serial by nature: bookkeeping; the kernels split the
rows across the column's cores or the device.
"""
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_OP_IMPORT,
    MEMBER_GIL_FREE, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.abi.abi_residency import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_DST_PREDICT
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.io.io_enter import MemberHanded
from core.io.io_core import member_handoff_route
from core.admission_table import TABLE_INFO_WORDS, TABLE_WHY_NONE, table_family_refusal
from core.nan_canon import nan_f64  # the one float64 NaN word, a constant (never a run-time 0 / 0)
from core.entry_table import EntryRef, entry_ref_unresolved
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from xtrees.tree_import import (
    IMP_FORMAT_AUTO, IMP_FORMAT_CATBOOST, IMP_FORMAT_LIGHTGBM, IMP_FORMAT_XGBOOST, IMP_META_WORDS, IMP_META_FEATURES, IMP_META_GROUPS, IMP_META_TREES,
    IMP_META_PER_ITER, IMP_META_OBJECTIVE, IMP_META_FORMAT, IMP_OBJ_ARGMAX, IMP_META_CLASSES,
    IMP_META_LEAF_STEP, IMP_META_GBLINEAR, IMP_META_ROUNDS,
    IMP_OBJ_UNKNOWN,
)
from xtrees.tree_import_kinds import (
    IMP_KIND_MARGIN, IMP_KIND_OUTPUT, IMP_KIND_LEAF, IMP_KIND_CONTRIB,
)
from xtrees.glue_calls import (
    xt_import_load_utf8, xt_import_texts, xt_import_predict, xt_import_shap_prepare, xt_import_shap_contribs, xt_import_shap_release,
    xt_handle_release,
)
from xtrees.shap import SHAP_MAX_PATH
from xtrees.glue_abi import XT_IMPORT_RELEASE
from core.sha256 import sha256_hex_addr  # w7-audit: the model_file's content digest, once per load
from core.text_utf8 import text_of_file_replaced
from core.cluster_member_words import member_words_take_text
from core.settings_path_words import SETTINGS_IMPORT_CONTENT_BLOCK, SETTINGS_IMPORT_SOURCE_BLOCK

comptime IMPORT_KIND = 3
comptime IMPORT_HEAD = 4
comptime IMPORT_SCALARS = 5
comptime _NAME = "ImportedTreeModel"
#: the by-name text and label blocks (module note; lane parity-classic2)
comptime IMPORT_BLOCK_OBJECTIVE = MEMBER_BLOCK_FAMILY + 1
comptime IMPORT_BLOCK_FORMAT = MEMBER_BLOCK_FAMILY + 2
comptime IMPORT_BLOCK_FEATURE_NAMES = MEMBER_BLOCK_FAMILY + 3
comptime IMPORT_BLOCK_CLASSES = MEMBER_BLOCK_FAMILY + 4
#: n_classes_ by name (parity-main G12): SCALARS[4] as 1 x 1 float64, absent (AttributeError) for a regressor
#: objective, as origin/main's door popped it (bindings/trees_import_door.mojo:156-158)
comptime IMPORT_BLOCK_N_CLASSES = MEMBER_BLOCK_FAMILY + 5

comptime _O_MARGIN = 0
comptime _O_LEAF = 1
comptime _O_RAW = 2
comptime _O_START = 3
#: iteration_range (parity-main G12): option 4 the pair's count (the schema's count_tail), option 6 1 when it was
#: given (none_flag_word), its two values the first two words after the option words (IMPORT_OPTION_WORDS, +1)
comptime _O_RANGE_COUNT = 4
comptime _O_NUM = 5
#: num_iteration None (core/schema/explain.json "none": -3.0e38; lane parity-large-b): apart from num_iteration=0
comptime _NUM_NONE = Float64(-3.0e38)
comptime _O_RANGE_GIVEN = 6
comptime _O_MISSING = 7
comptime _O_CONTRIBS = 8
comptime _O_INTERACTIONS = 9
comptime _O_APPROX = 10
comptime _O_LGB_CONTRIB = 11
comptime _O_VALIDATE = 12
comptime _O_STRICT = 13
comptime _O_TRAINING = 14
comptime IMPORT_OPTION_WORDS = 15

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


struct ImportMemberSlot(Copyable, Movable, Defaultable):
    var glue: EntryRef
    var handle: Int
    var meta: List[Int32]
    var scalars: List[Float64]
    #: (lane parity-classic2) made once at NEW: the objective's and the format's names, each one NUL-ended UTF-8 value;
    #: the stored feature names, each NUL-ended (`names_count` of them; -1: the file stores none); the class labels
    #: (the stored number labels, else 0 .. n_classes_ - 1; empty: a regressor objective, or string labels when
    #: scalars[4] > 0)
    var objective: List[UInt8]
    var format_name: List[UInt8]
    var names: List[UInt8]
    var names_count: Int
    var classes: List[Int64]
    #: the words of `classes` are float64 bits (a CatBoost classifier's number labels of which one is not an integer)
    var classes_real: Bool
    #: lane cxc-catboost: a CatBoost classifier's string labels, each NUL-ended (classes empty then); empty otherwise
    var label_texts: List[UInt8]
    #: the text a model_file held when this state read it: kept beside the path in the state's record, so a load, a
    #: clone, a set_params or a state blob never reads the path again (core/settings_path_words.mojo
    #: SETTINGS_IMPORT_SOURCE_BLOCK). Empty for a model_str
    var source: String
    #: w7-audit: a model_file's content digest, the SHA-256 of that text as 64 lowercase hex digits, taken ONCE
    #: at NEW; the fitted digest's stand-in for the path it does not hash (core/
    #: settings_path_words.mojo SETTINGS_IMPORT_CONTENT_BLOCK). Empty for a model_str (its text is hashed as packed)
    var content: List[UInt8]

    def __init__(out self):
        self.glue = entry_ref_unresolved()
        self.handle = 0
        self.meta = List[Int32]()
        self.scalars = List[Float64](length=IMPORT_SCALARS, fill=0.0)
        self.objective = List[UInt8]()
        self.format_name = List[UInt8]()
        self.names = List[UInt8]()
        self.names_count = -1
        self.classes = List[Int64]()
        self.classes_real = False
        self.label_texts = List[UInt8]()
        self.source = String("")
        self.content = List[UInt8]()

    def features(self) -> Int:
        return Int(self.meta[IMP_META_FEATURES])

    def groups(self) -> Int:
        return Int(self.meta[IMP_META_GROUPS])

    def trees(self) -> Int:
        return Int(self.meta[IMP_META_TREES])

    def per_iter(self) -> Int:
        return max(Int(self.meta[IMP_META_PER_ITER]), 1)


#: a released, foreign or made-up handle's refusal, in this family's own public words ("this " + _NAME + " has been
#: closed"; pinned by core/schema/explain.json `closed_text`), the store's `gone` parameter
comptime _CLOSED = "RuntimeError: this ImportedTreeModel has been closed"

# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as ImportMemberStore /
# _slot_address / _mint / _lookup (same lock, same handle words, the same refusal words through the store's `gone`
# parameter, the same family word). NEW builds the whole state outside the lock and mints it (was: minted with glue,
# handle and meta, then the scalars, texts and labels written after the lookup that followed); FREE's state comes back
# from the release and its model handle is released from it after the unlock. V3 / 3: the slot moved (generation /
# live from the slot to the store's cell; the store became MemberStoreTable[ImportMemberSlot]); V2 / 2: lane
# concurrency.
# V5 (w7-audit): the slot holds the model_file's content digest (`content`); V6: and its text (`source`); V7:
# `classes_real`
comptime _STORE = MemberStore[ImportMemberSlot, "MojolearnImportedTreeMemberStoreV7", 7, "ImportedTreeModel", _CHUNK, _INDEX_SPAN, _CLOSED]
comptime _Slot = MutPointer[ImportMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]


from core.member_call_words import member_option as _option


def _flag(call: _Call, k: Int, default: Bool) -> Bool:
    return _option(call, k, 1.0 if default else 0.0) != 0.0


def _missing(call: _Call) -> Float64:
    """`missing` (default NaN: none set; the schema packs the keyword's default_number nan)."""
    return _option(call, _O_MISSING, nan_f64())  # the one float64 NaN word, a constant


struct _Ask(Copyable, Movable):
    """One predict's request, read once from the options (the door's `_predict` / `_contributions` checks, in their
    order and words): the prediction kind, the tree range and the output's width."""
    var contribs: Bool
    var interactions: Bool
    var lgb: Bool
    var kind: Int
    var t0: Int
    var t1: Int
    var missing_set: Bool
    var missing: Float64
    var width: Int
    var leaf: Bool
    var approx: Bool
    #: the answer's shape when a row is more than a vector: its last extent (0: a matrix) and the one before it (0: rank 3)
    var last: Int
    var before: Int

    def __init__(out self):
        self.approx = False
        self.last = 0
        self.before = 0
        self.contribs = False
        self.interactions = False
        self.lgb = False
        self.kind = IMP_KIND_OUTPUT
        self.t0 = 0
        self.t1 = 0
        self.missing_set = False
        self.missing = 0.0
        self.width = 1
        self.leaf = False


def _tree_range(slot: _Slot, call: _Call) raises -> Tuple[Int, Int]:
    """[t0, t1) from start_iteration and num_iteration, whole iterations (the door's `_tree_range`)."""
    var nt = slot[].trees()
    var per_iter = slot[].per_iter()
    var n_iter = nt // per_iter
    var begin = Int(_option(call, _O_START, 0.0))
    var end = n_iter
    # num_iteration's word: None packs _NUM_NONE (lane parity-large-b: was 0, the word of num_iteration=0 too), read as
    # a float before any Int conversion
    var num_word = _option(call, _O_NUM, _NUM_NONE)
    var num_given = num_word != _NUM_NONE
    if _flag(call, _O_RANGE_GIVEN, False):
        # iteration_range (origin/main bindings/trees_import_door.mojo:174-186, its words): the pair, not with
        # start_iteration / num_iteration (any num_iteration other than None, 0 included, as `num is not None`); the
        # pair's kind, length and int-ness were refused by the schema (int_list, length 2)
        if begin != 0 or num_given:
            raise Error("ValueError: " + _NAME + ".predict takes iteration_range or start_iteration/num_iteration,"
                        + " not both")
        if Int(_option(call, _O_RANGE_COUNT, 0.0)) != 2:
            raise Error("TypeError: " + _NAME + ".predict iteration_range must be a pair (begin, end)")
        begin = Int(_option(call, IMPORT_OPTION_WORDS, 0.0))
        end = Int(_option(call, IMPORT_OPTION_WORDS + 1, 0.0))
        if begin == 0 and end == 0:
            end = n_iter
        if begin < 0 or end > n_iter or begin >= end:
            raise Error("ValueError: " + _NAME + ".predict iteration_range must satisfy 0 <= begin < end <= "
                        + String(n_iter) + " (or be (0, 0))")
        return (begin * per_iter, end * per_iter)
    if begin < 0 or begin >= n_iter:
        raise Error("ValueError: " + _NAME + ".predict start_iteration must be in [0, " + String(n_iter) + ")")
    if num_given:  # num_iteration: None, or a value <= 0, uses every remaining iteration
        var count = Int(num_word)
        if count > 0:
            end = min(begin + count, n_iter)
    return (begin * per_iter, end * per_iter)


def _linear_range(slot: _Slot, call: _Call) raises:
    """A linear booster answers with every round's weights, so a range that leaves rounds out is refused, in XGBoost's
    words."""
    var rounds = Int(slot[].meta[IMP_META_ROUNDS])
    var begin = Int(_option(call, _O_START, 0.0))
    var count = _option(call, _O_NUM, _NUM_NONE)
    var end = Int(count) if count != _NUM_NONE and count > 0.0 else rounds
    if _flag(call, _O_RANGE_GIVEN, False):
        if begin != 0 or count != _NUM_NONE:
            raise Error("ValueError: " + _NAME + ".predict takes iteration_range or start_iteration/num_iteration,"
                        + " not both")
        begin = Int(_option(call, IMPORT_OPTION_WORDS, 0.0))
        end = Int(_option(call, IMPORT_OPTION_WORDS + 1, 0.0))
        if begin == 0 and end == 0:
            end = rounds
    if begin != 0 or end < rounds:
        raise Error("ValueError: " + _NAME + ".predict: Linear booster does not support prediction range.")


def _ask(slot: _Slot, call: _Call, d: Int) raises -> _Ask:
    var out = _Ask()
    var margin = _flag(call, _O_MARGIN, False) or _flag(call, _O_RAW, False)
    var leaf = _flag(call, _O_LEAF, False)
    out.contribs = _flag(call, _O_CONTRIBS, False)
    out.interactions = _flag(call, _O_INTERACTIONS, False)
    out.lgb = _flag(call, _O_LGB_CONTRIB, False)
    # (XGBoost reads approx_contribs with the contributions only)
    out.approx = _flag(call, _O_APPROX, False)
    var k = slot[].groups()
    var strict = _flag(call, _O_STRICT, False)
    var format = Int(slot[].meta[IMP_META_FORMAT])
    var catboost = format == IMP_FORMAT_CATBOOST
    var linear = Int(slot[].meta[IMP_META_GBLINEAR]) != 0
    # XGBoost's training=True is the prediction of a boosting round under way: a DART round drops trees at its rate_drop.
    # A saved model stores no dropout rate, so no tree is dropped and the answer is the plain one
    if _flag(call, _O_TRAINING, False) and format != IMP_FORMAT_XGBOOST:
        raise Error("ValueError: " + _NAME + ".predict training applies to XGBoost models only")
    var mv = _missing(call)
    out.missing_set = mv == mv
    out.missing = mv
    if out.missing_set and catboost:
        raise Error("ValueError: an imported CatBoost model stores its own missing-value rules")
    if out.missing_set and format == IMP_FORMAT_LIGHTGBM:
        raise Error("ValueError: " + _NAME + ".predict missing applies to XGBoost models only (a LightGBM model"
                    + " stores its own missing-value rule)")
    if out.contribs or out.interactions or out.lgb:
        if (Int(out.contribs) + Int(out.interactions) + Int(out.lgb) + Int(margin) + Int(leaf)) > 1:
            raise Error("ValueError: One type of prediction at a time.")
        if linear:
            if out.interactions:
                # (XGBoost 3.4.1 raises XGBoostError there: the shape its Booster.predict expects is not the answer's)
                raise Error("ValueError: " + _NAME + ".predict: a linear booster (gblinear) has no interaction values:"
                            + " XGBoost's own pred_interactions fails for it; pred_contribs=True gives each feature's"
                            + " share")
            _linear_range(slot, call)
            out.kind = IMP_KIND_CONTRIB
        else:
            var r = _tree_range(slot, call)
            out.t0 = r[0]
            out.t1 = r[1]
            if format == IMP_FORMAT_XGBOOST and r[0] != 0:
                raise Error("ValueError: " + _NAME + ".predict: " + ("Predict interaction contribution"
                            if out.interactions else "Predict contribution")
                            + " supports only iteration end: [0, n_iteration), using model slicing instead.")
            if catboost and (r[0] != 0 or r[1] != slot[].trees()):
                raise Error("ValueError: " + _NAME + ".predict: CatBoost's SHAP values explain every tree of the model;"
                            + " leave iteration_range, start_iteration and num_iteration out")
        if d != slot[].features():
            raise Error("ValueError: " + _NAME + ".predict: X has " + String(d) + " features; the model has "
                        + String(slot[].features()) + " (contributions need exactly the model's features)")
        out.width = k * (d + 1) * ((d + 1) if out.interactions else 1)
        # XGBoost's shapes: n x (d + 1), or n x k x (d + 1) for several outputs or strict_shape; the interaction values
        # with one more axis. LightGBM's pred_contrib is n x k (d + 1)
        if not out.lgb and (k > 1 or strict or out.interactions):
            out.last = d + 1
            if out.interactions and (k > 1 or strict):
                out.before = d + 1
        return out^
    if leaf and margin:
        raise Error("ValueError: " + _NAME + ".predict takes pred_leaf or a margin output, not both")
    var step = max(Int(slot[].meta[IMP_META_LEAF_STEP]), 1)
    if leaf and linear:
        raise Error("ValueError: " + _NAME + ".predict: gblinear does not support prediction of leaf index")
    if leaf and strict:
        if step > 1 and not catboost:
            raise Error("ValueError: " + _NAME + ".predict: `strict_shape` with predict leaf is not supported when"
                        + " vector leaf trees are used.")
        # n x iterations x outputs x parallel trees, the order the trees are stored in
        var trees = slot[].per_iter() // step
        var outputs = k if step == 1 else 1
        out.last = max(trees // outputs, 1)
        out.before = outputs
    if linear:
        _linear_range(slot, call)
    else:
        var r = _tree_range(slot, call)
        out.t0 = r[0]
        out.t1 = r[1]
    var nf = slot[].features()
    var validate = _flag(call, _O_VALIDATE, True)
    if (validate and d != nf) or d < nf:
        raise Error("ValueError: " + _NAME + ".predict: X has " + String(d) + " features; the model has "
                    + String(nf) + (" (validate_features=False allows more)" if validate else ""))
    out.leaf = leaf
    out.kind = IMP_KIND_LEAF if leaf else (IMP_KIND_MARGIN if margin else IMP_KIND_OUTPUT)
    var objective = Int(slot[].meta[IMP_META_OBJECTIVE])
    if out.kind == IMP_KIND_OUTPUT and objective == IMP_OBJ_UNKNOWN:
        # LightGBM's own words for a name it does not hold (4.7.0, Q13 of w1089/probes.txt: it refuses to load such a
        # model, as XGBoost does "Unknown objective function: `name`" and this reader with it); the raw scores are the
        # trees' alone, so they are answered here
        var given = String(StringSlice(unsafe_from_utf8=Span(slot[].objective)[0:max(len(slot[].objective) - 1, 0)]))
        raise Error("ValueError: " + _NAME + ".predict: Unknown objective type name: " + given
                    + "; output_margin=True (raw_score=True) answers its raw scores")
    var argmax = out.kind == IMP_KIND_OUTPUT and objective == IMP_OBJ_ARGMAX
    out.width = ((out.t1 - out.t0) // step) if leaf else (1 if argmax else k)
    return out^


def _predict(slot: _Slot, call: _Call) raises:
    if not call[].x.dense_host(MEMBER_F32):
        raise Error("ValueError: " + _NAME + ".predict reads X as a dense host float32 view")
    var n = call[].x.rows
    var d = call[].x.cols
    var a = _ask(slot, call, d)
    var keyed = call[].x_text.rows
    if keyed or call[].x_text_info.given():
        if (not call[].x_text.dense_host(MEMBER_I64) or call[].x_text.cols != n
                or not call[].x_text_info.dense_host(MEMBER_I64) or call[].x_text_info.rows != keyed
                or keyed <= 0 or keyed > d or call[].x_text_info.cols != TABLE_INFO_WORDS):
            raise Error("ValueError: ImportedTreeModel.predict received incompatible category key buffers")
        if Int(slot[].meta[IMP_META_FORMAT]) != IMP_FORMAT_CATBOOST:
            var info = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=call[].x_text_info.data)
            for i in range(keyed):
                if Int(info[unsafe_offset=i * TABLE_INFO_WORDS + 1]) != TABLE_WHY_NONE:
                    raise Error(table_family_refusal(Int(info[unsafe_offset=i * TABLE_INFO_WORDS])))
            keyed = 0
    var want = MEMBER_I32 if a.leaf else MEMBER_F32
    if a.leaf and call[].dst.data < 0:
        raise Error("TypeError: an " + _NAME + "'s leaf ids are integers, which a hand-off slot of float32 rows does not "
                    + "hold: predict them into host words")
    if (not call[].dst.given() or call[].dst.rows != n or call[].dst.cols != a.width or call[].dst.dtype != want
            or call[].dst.home != 0):
        raise Error("ValueError: the " + _NAME + ".predict buffer is a dense host " + ("int32" if a.leaf else "float32")
                    + " view of " + String(n) + " x " + String(a.width))
    var glue = slot[].glue
    if (a.contribs or a.interactions or a.lgb) and Int(slot[].meta[IMP_META_GBLINEAR]) == 0:
        var k = max(slot[].groups(), 1)
        var ev = List[Float32](length=k, fill=Float32(0.0))
        var meta = List[Int32](length=3, fill=Int32(0))
        var handle = xt_import_shap_prepare(glue, Int(ev.unsafe_ptr()), Int(meta.unsafe_ptr()), slot[].handle, 0, 0, d,
                                            a.t0, a.t1)
        try:
            var slots = Int(meta[0])
            var depth = Int(meta[1])
            var width = 8
            while width < min(slots, depth) + 1:  # small-loop(path width power of two)
                width *= 2
            if width > SHAP_MAX_PATH:
                raise Error("NotImplementedError: " + _NAME + ".predict(pred_contribs): a path of this model's trees"
                            + " splits on more than " + String(SHAP_MAX_PATH - 1) + " different features")
            # the category keys as predict passes them (lane cxc-catboost; keyed is 0 for every other format)
            _ = xt_import_shap_contribs(glue, handle, call[].x.data, call[].dst.data, n, slots, width, a.interactions,
                                        call[].x_text.data, call[].x_text_info.data, keyed, a.approx, a.missing_set,
                                        Float32(a.missing))
        except error:
            xt_import_shap_release(glue, handle)
            raise error^
        xt_import_shap_release(glue, handle)
        _ = len(ev)  # written by the prepare through its address
        _ = len(meta)
        return
    _ = xt_import_predict(glue, slot[].handle, call[].x.data, call[].dst.data, n, d, a.kind, a.t0, a.t1,
                          a.missing_set, a.missing, call[].x_text.data, call[].x_text_info.data, keyed)


def _outputs(call: _Call) raises:
    """OUTPUTS of PREDICT: the width and dtype of this call's options (its rows: X's, given back so the core takes a
    keyword-sized answer); without a state, one float32 column."""
    if call[].flags & 255 != MEMBER_OP_PREDICT:
        member_unsupported(_NAME, call[].flags & 255)
    if call[].state == 0:
        call[].out_cols = 1
        call[].out_dtype = MEMBER_F32
        return
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    var d = call[].x.cols if call[].x.cols > 0 else slot[].features()
    var a = _ask(slot, call, d)
    call[].out_cols = a.width
    call[].out_dtype = MEMBER_I32 if a.leaf else MEMBER_F32
    # The RESULT reader takes the public vector rank from this same sizing call.
    # A leaf matrix keeps its tree axis even when the file contains only one tree.
    if a.width == 1 and not (a.leaf or a.contribs or a.interactions or a.lgb or _flag(call, _O_STRICT, False)):
        call[].dst.steps = -1
    if a.last > 0:
        # a rank-3 answer, or (offset: the extent before the last) a rank-4 one: core/member_host_door.mojo
        call[].dst.steps = a.last
        call[].dst.offset = a.before
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].x.rows > 0:
        call[].dst.rows = call[].x.rows


def _export(slot: _Slot, call: _Call) raises:
    var by_name = (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0
    if by_name and (call[].block == IMPORT_BLOCK_OBJECTIVE or call[].block == IMPORT_BLOCK_FORMAT):
        # objective_ / format_ (lane parity-classic2): one NUL-ended value each, kept at NEW
        var held = Int(slot[].objective.unsafe_ptr()) if call[].block == IMPORT_BLOCK_OBJECTIVE else Int(
            slot[].format_name.unsafe_ptr())
        var nbytes = len(slot[].objective) if call[].block == IMPORT_BLOCK_OBJECTIVE else len(slot[].format_name)
        call[].dst = MemberMatrix(held, 1, nbytes, MEMBER_U8)
        call[].out_cols = 1
        return
    if by_name and call[].block == IMPORT_BLOCK_FEATURE_NAMES:
        # feature_names (lane parity-classic2): the stored names, each NUL-ended; 0 x 0 when the file stores none
        # (Python's None)
        var nbytes = len(slot[].names) if slot[].names_count >= 0 else 0
        call[].dst = MemberMatrix(Int(slot[].names.unsafe_ptr()), 1 if nbytes > 0 else 0, nbytes, MEMBER_U8)
        call[].out_cols = 1
        return
    if by_name and call[].block == IMPORT_BLOCK_CLASSES:
        # classes_ (lane parity-classic2): the labels 0 .. n_classes_ - 1 of a classifier objective; a regressor
        # objective has no such attribute (the door pops it), refused in Python's words
        call[].out_cols = 1
        if len(slot[].label_texts) > 0:
            # a CatBoost classifier's string labels, each NUL-ended (core/member_host_make.mojo `_imported_labels`)
            call[].dst = MemberMatrix(Int(slot[].label_texts.unsafe_ptr()), 1, len(slot[].label_texts), MEMBER_U8)
            return
        if len(slot[].classes) == 0:
            raise Error("AttributeError: '" + _NAME + "' object has no attribute 'classes_'")
        # number labels: int64 words, or float64 ones when one of them is not an integer
        call[].dst = MemberMatrix(Int(slot[].classes.unsafe_ptr()), 1, len(slot[].classes),
                                  MEMBER_F64 if slot[].classes_real else MEMBER_I64)
        return
    if by_name and call[].block == SETTINGS_IMPORT_CONTENT_BLOCK:
        # w7-audit: the model_file's content digest taken at NEW (64 hex bytes; 0 x 0 for a model_str), read by the
        # fitted digest (core/member_digest.mojo `_settings`); by name only
        call[].dst = MemberMatrix(Int(slot[].content.unsafe_ptr()), 1 if len(slot[].content) > 0 else 0,
                                  len(slot[].content), MEMBER_U8)
        call[].out_cols = 1
        return
    if by_name and call[].block == SETTINGS_IMPORT_SOURCE_BLOCK:
        # the model_file's text as this state read it (0 x 0 for a model_str); by name only, once per save
        var nbytes = slot[].source.byte_length()
        call[].dst = MemberMatrix(Int(slot[].source.unsafe_ptr()), 1 if nbytes > 0 else 0, nbytes, MEMBER_U8)
        call[].out_cols = 1
        return
    if by_name and call[].block == IMPORT_BLOCK_N_CLASSES:
        if slot[].scalars[4] <= 0:
            raise Error("AttributeError: '" + _NAME + "' object has no attribute 'n_classes_'")
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * 4, 1, 1, MEMBER_F64)
        call[].out_cols = 1
        return
    if call[].block != MEMBER_BLOCK_SCALARS and call[].block != 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member has no fitted block " + String(call[].block))
    call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, IMPORT_SCALARS, MEMBER_F64)
    call[].block = MEMBER_BLOCK_SCALARS
    call[].out_cols = 1


def import_member_model(state: Int) raises -> Int:
    """The glue registry handle of a live ImportedTreeModel member state (lane misc-a2: TreeExplainer over an imported
    model, core/explain_member.mojo, prepares its SHAP over this handle as the door's `_construct_imported` does);
    "this ImportedTreeModel has been closed" for a freed state. Once per explainer construction."""
    var slot = _Slot(unsafe_from_address=_STORE.lookup(state))
    # lane cxc-catboost: a CatBoost model with one-hot / CTR splits is explained (was refused here); the SHAP
    # runners refuse only its interaction values
    return slot[].handle


def _nul_ended(packed: List[UInt8], lens: List[Int], count: Int, total: Int) -> List[UInt8]:
    """`count` texts packed back to back in `packed` (byte lengths `lens`) as NUL-ended values (lane cxd-catboost:
    the one body of the feature names' and the text class labels' packing, which were two). Once per load."""
    var ended = List[UInt8](capacity=total + count)
    var at = 0
    for i in range(count):  # small-loop(a model's names or labels, once per load)
        for b in range(lens[i]):  # small-loop(one text's bytes)
            ended.append(packed[at + b])
        ended.append(UInt8(0))
        at += lens[i]
    return ended^


def _new(call: _Call) raises:
    """MEMBER_OP_NEW: the model loaded into the route's glue registry (XT_IMPORT_LOAD over the words' bytes, the
    door's `_construct`), its meta words kept."""
    if call[].param_count < IMPORT_HEAD or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member takes at least " + String(IMPORT_HEAD) + " parameter words")
    var w = _F64P(unsafe_from_address=call[].params)
    if Int(w[unsafe_offset=0]) != IMPORT_KIND:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: Explain member kind " + String(w[unsafe_offset=0]) + " is not published by this entry")
    var code = Int(w[unsafe_offset=1])
    # The schema's spellings; IMP_FORMAT_GBDT (3) is TreeExplainer's own text, never an ImportedTreeModel.
    if code != IMP_FORMAT_AUTO and code != IMP_FORMAT_XGBOOST and code != IMP_FORMAT_LIGHTGBM and code != IMP_FORMAT_CATBOOST:
        raise Error("ValueError: ImportedTreeModel format must be 'auto', 'xgboost', 'lightgbm' or 'catboost'")
    var is_path = w[unsafe_offset=2] == 1.0  # 2: the text of a saved model_file, in the path's place (xtrees/import_schema.mojo)
    var from_file = w[unsafe_offset=2] != 0.0
    var nbytes = Int(w[unsafe_offset=3])
    if nbytes < 0 or IMPORT_HEAD + (nbytes + 7) // 8 > call[].param_count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member's model text words are cut short")
    var glue = call[].route.entry
    var meta = List[Int32](length=IMP_META_WORDS, fill=Int32(0))
    # A model_file is read once, here: its text is what the glue parses, what the digest hashes and what a save writes.
    # A file holding a byte that is not UTF-8 goes to the glue as its path, whose reader refuses the texts it keeps
    # with such a byte in the file's own words (xtrees/tree_import.mojo `imported_forest_read`)
    var source = String("")
    var first_bad = -1
    if is_path:
        var raw = List[UInt8]()
        with open(member_words_take_text(call[].params, IMPORT_HEAD, nbytes), "r") as fh:
            raw = fh.read_bytes()
        source = text_of_file_replaced(raw^, first_bad)
    elif from_file:
        source = member_words_take_text(call[].params, IMPORT_HEAD, nbytes)
    var by_path = is_path and (first_bad >= 0 or source.byte_length() == 0)
    var text_at = Int(source.unsafe_ptr()) if from_file and not by_path else call[].params + 8 * IMPORT_HEAD
    var text_bytes = source.byte_length() if from_file and not by_path else nbytes
    var handle = xt_import_load_utf8(glue, text_at, text_bytes, by_path, code, Int(meta.unsafe_ptr()))
    var resolved = Int(meta[IMP_META_FORMAT])
    var scalars = List[Float64](length=IMPORT_SCALARS, fill=0.0)
    var per_iter = max(Int(meta[IMP_META_PER_ITER]), 1)
    scalars[0] = Float64(Int(meta[IMP_META_FEATURES]))
    scalars[1] = Float64(Int(meta[IMP_META_GROUPS]))
    # the file's trees (a tree of several outputs is held once an output) and boosting rounds
    scalars[2] = Float64(Int(meta[IMP_META_TREES]) // max(Int(meta[IMP_META_LEAF_STEP]), 1))
    scalars[3] = Float64(Int(meta[IMP_META_ROUNDS]) if meta[IMP_META_GBLINEAR] != 0 else Int(meta[IMP_META_TREES])
                         // per_iter)
    scalars[4] = Float64(Int(meta[IMP_META_CLASSES]))
    var n_classes = Int(meta[IMP_META_CLASSES])
    # (lane parity-classic2) the stored texts as the door reads them (`_construct` :140-149: XT_IMPORT_TEXTS, sizes
    # first, then the copies into exact buffers; once per load), kept as NUL-ended values for the by-name exports
    # sizes[3] (lane cxb-catboost): the stored class labels' count (0: none stored, the labels 0 .. n - 1; -1: strings;
    # -2: numbers of which one is not an integer, their float64 bits), read with the texts in the same two calls
    # sizes[4] (lane cxc-catboost): the bytes of the labels as text when sizes[3] is -1, copied in the same calls
    var sizes = List[Int](length=5, fill=0)
    var objective = List[UInt8]()
    var names = List[UInt8]()
    var names_count = -1
    var stored_labels = List[Int64](length=max(n_classes, 1), fill=0)
    var label_texts = List[UInt8]()
    try:
        xt_import_texts(glue, handle, Int(sizes.unsafe_ptr()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        var obj_bytes = List[UInt8](length=max(sizes[0], 1), fill=0)
        var name_bytes = List[UInt8](length=max(sizes[2], 1), fill=0)
        var name_lens = List[Int](length=max(sizes[1], 1), fill=0)
        var label_bytes = List[UInt8](length=max(sizes[4], 1), fill=0)
        var label_lens = List[Int](length=max(n_classes, 1), fill=0)
        xt_import_texts(glue, handle, Int(sizes.unsafe_ptr()), Int(obj_bytes.unsafe_ptr()), sizes[0],
                        Int(name_bytes.unsafe_ptr()), Int(name_lens.unsafe_ptr()), sizes[2], sizes[1],
                        Int(stored_labels.unsafe_ptr()), max(n_classes, 0), Int(label_bytes.unsafe_ptr()),
                        Int(label_lens.unsafe_ptr()), sizes[4])
        if sizes[3] > 0 and sizes[3] != n_classes:
            raise Error("ValueError: an imported model stores " + String(sizes[3]) + " class labels for "
                        + String(n_classes) + " classes")
        if sizes[3] == -1:
            # string labels, each NUL-ended (the form of feature_names)
            label_texts = _nul_ended(label_bytes, label_lens, n_classes, sizes[4])
        objective = List[UInt8](capacity=sizes[0] + 1)
        for b in range(sizes[0]):  # small-loop(the objective name's bytes, once per load)
            objective.append(obj_bytes[b])
        objective.append(UInt8(0))
        if sizes[1] > 0:
            names_count = sizes[1]
            names = _nul_ended(name_bytes, name_lens, sizes[1], sizes[2])
    except error:
        xt_handle_release(glue, XT_IMPORT_RELEASE, handle)
        raise error^
    var format_text = String("xgboost") if resolved == IMP_FORMAT_XGBOOST else String("lightgbm")
    if resolved == IMP_FORMAT_CATBOOST:
        format_text = String("catboost")
    var format_bytes = format_text.as_bytes()
    var format_name = List[UInt8](capacity=len(format_bytes) + 1)
    for b in range(len(format_bytes)):  # small-loop(the format's name, once per load)
        format_name.append(format_bytes[b])
    format_name.append(UInt8(0))
    _ = format_text.byte_length()  # the bytes above are a view of it: kept alive past the copy
    # classes_ (lane cxb-catboost): the labels the file stores (CatBoost's class_names), else 0 .. n - 1 as
    # XGBClassifier and LGBMClassifier set them; string labels leave the list empty (`label_texts` holds them), number
    # labels of which one is not an integer are their float64 bits (a regressor's empty list is the missing attribute)
    var classes = List[Int64](capacity=max(n_classes, 0))
    if sizes[3] > 0 or sizes[3] == -2:
        for c in range(n_classes):  # small-loop(the stored class labels, once per load)
            classes.append(stored_labels[c])
    elif sizes[3] == 0:
        for c in range(n_classes):  # small-loop(the class labels 0 .. n - 1, once per load)
            classes.append(Int64(c))
    _ = len(stored_labels)  # written by the texts call through its address
    # w7-audit: a model_file's content digest, once per load (the fitted digest reads it instead of reading the file
    # again at every digest)
    var content = List[UInt8]()
    if from_file:
        var hex = sha256_hex_addr(Int(source.unsafe_ptr()), source.byte_length())
        var digits = hex.as_bytes()
        content = List[UInt8](capacity=len(digits))
        for b in range(len(digits)):  # small-loop(64 hex digits, once per load)
            content.append(digits[b])
        _ = hex.byte_length()  # `digits` is a view of it: alive past the copy
    # the whole state, built here outside the store's lock, then minted (core/member_store.mojo)
    var state = ImportMemberSlot()
    state.glue = glue
    state.handle = handle
    state.meta = meta^
    state.scalars = scalars^
    state.objective = objective^
    state.format_name = format_name^
    state.names = names^
    state.names_count = names_count
    state.classes = classes^
    state.classes_real = sizes[3] == -2
    state.label_texts = label_texts^
    state.source = source^
    state.content = content^
    try:
        call[].state = _STORE.mint(state^)
    except error:
        xt_handle_release(glue, XT_IMPORT_RELEASE, handle)
        raise error^


def _import_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was MEMBER_GIL_DOOR):
        # every process-wide state its operations reach has its own lock: the store (lock word), the four glue
        # registries (xtrees/tree_import_{host,device,shap_host,shap_device}.mojo: RegistryLock + ArcPointer leases;
        # the slot versions are in those files), the import context (published once; used only under the device-work lock on a GPU route). So its C
        # calls take no process lock.
        var bits = MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
        if member_handoff_route(call[].route):
            # every device upload of X reads a hand-off slot's word too (lane w833), and every answer's one copy writes one
            # (lane w1041)
            bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
        return bits
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    if operation == MEMBER_OP_FREE:
        # lane concurrency's rule (nothing of this state is left in the cell when its index goes on the free list, so
        # a construction on another thread that mints the index never meets it), now the store's: the release swaps
        # the state out under the lock (lane stores-rest), and its model handle is released from the returned state
        # after the unlock (a stale handle is refused before anything is released, as the lookup refused it)
        var gone = _STORE.release(call[].state)
        if gone.handle > 0:
            xt_handle_release(gone.glue, XT_IMPORT_RELEASE, gone.handle)
        call[].state = 0
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        # lane w723: NEW read the whole model from its text, which the saved settings hold (a model_file's too: `source`);
        # the walk's one block (the scalars) restates it, so a saved ImportedTreeModel, or an explainer over one, loads
        # (it was refused here), and is refused when the two disagree
        if call[].block != MEMBER_BLOCK_SCALARS and call[].block != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an " + _NAME + " member imports no fitted block " + String(call[].block))
        if call[].block == MEMBER_BLOCK_SCALARS:
            var same = call[].x.dense_host(MEMBER_F64) and call[].x.rows * call[].x.cols == IMPORT_SCALARS
            for k in range(IMPORT_SCALARS):  # small-loop(the five scalars, once per load)
                same = same and _F64P(unsafe_from_address=call[].x.data)[unsafe_offset=k] == slot[].scalars[k]
            if not same:
                raise Error("ValueError: mojolearn: a saved " + _NAME + "'s model text and its counts disagree; the "
                    + "state is damaged")
    else:
        member_unsupported(_NAME, operation)
    return 0


def import_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of ImportedTreeModel (EXPLAIN kind 3; schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _NAME, True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            left.open_slot(call)
            word = _import_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
