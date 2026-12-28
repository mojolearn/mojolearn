# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GEE, MixedLM and MixedGLM as MEMBERS of family 48 MixedModels (core/member_abi.mojo; lane N-MIXBAYES, pass 3,
2026-12-06; C_LIBRARY_PASS3_SPEC.md 5.1: "families / covariance structures as enum or SPEC values; Results =
attributes").

One entry, `mixedmodels_member_v2`. The C path (core/member_route_rows_p3mixbayes.mojo) hands it the route of this
library's column: `route.entry` is the table "mojolearn.mixedmodels.v1" of the host image
(mixedmodels/host/native.mojo) on the CPU column or of the device image (mixedmodels/native.mojo) on a GPU column,
the SAME entries the Python doors call (bindings/mixedmodels_gee_door.mojo, mixedmodels_lmm_door.mojo,
mixedmodels_results_door.mojo through `neural_descriptor_execute`), on the same words: GEE_FIT, LMM_FIT, GLMM_FIT,
CONF_INT, PREDICT. So the bits are the doors' on each column; nothing in a fit body changes.

THE SHAPE OF THE CLASSES. Python's models take their data at construction (statsmodels' form: `GEE(endog, exog,
groups, ...)`) and `fit(...)` returns a Results object. Here the state IS the model and, once fitted, its result: the
data arrive as constructor values (float64, exact: the schema packs each array's words after the NEW words), `fit`
takes no X (its keywords are the fit's arguments), and every Results attribute and method (`params`, `bse`,
`conf_int`, `predict`, `cov_params`, ...) is the fitted state's (core/schema/mixedmodels.json).

Kinds: 0 GEE, 1 MixedLM, 2 MixedGLM; the specifications 3-8 (mixedmodels/mixedmodels_schema.mojo: Gaussian,
Binomial, Poisson, Independence, Exchangeable, Autoregressive): NEW keeps their words, nothing else.

MEMBER_OP_NEW parameters (float64 words) of a model, as core/schema/mixedmodels.json packs them:
  [0] kind  [1] family (MM_FAMILY_*: the hook `mm_family_hook`; MixedLM 0)  [2] cov_struct (MM_COV_*: GEE)
  [3] update_dep (GEE)  [4..7] reserved
  [8 + 3 a] array a given (0: None), [9 + 3 a] its element count, [10 + 3 a] its columns (0: a vector), for the
  arrays a = 0 endog, 1 exog, 2 groups, 3 time, 4 offset, 5 exposure, 6 exog_re (groups: the hook's FORM, count and
  columns or TEXT byte count, mixedmodels/mixedmodels_schema.mojo `mm_groups_hook`); then, from word 29, the given
  arrays' elements (row-major float64) in the kind's parameter order: GEE endog, exog, groups, time, offset,
  exposure; MixedLM / MixedGLM endog, exog, exog_re, groups.
FIT option words (MEMBER_FIT_OPTIONS, the fit's keywords; absent: the defaults below):
  GEE      [0] maxiter (60)  [1] ctol (1e-6)  [2] cov_type (0 robust, 1 naive)  [3] ddof_scale given  [4] ddof_scale
           [5] scaling_factor (1.0)  [6] start_params given  [7] its count  [8] its columns, its values from word 9
  MixedLM  [0] reml (1)  [1] maxiter (1000)  [2] xatol (1e-6)  [3] fatol (1e-8)
  MixedGLM [0] maxiter (1000)  [1] xatol (1e-6)  [2] fatol (1e-8)
PREDICT queries (MEMBER_FAMILY_QUERY, X-less; option words from the call's keywords; outputs are RESULT blocks):
  1 conf_int   [0] alpha (0.05)                                            -> FAMILY+13, p x 2
  2 cov_params (no keyword)                                                -> FAMILY+4 (cov_params_default)
  3 predict    [0..2] exog given / count / columns, [3..5] offset, [6..8] exposure, their values from word 9 in that
               order; exog None: the model's own exog, offset and exposure (the door's rule)       -> FAMILY+14, n

THE FIT'S ADMISSION is the doors' (word for word, in their order, after the reader's fit-stage checks of the
parameters; bindings/mixedmodels_gee_door.mojo:46-130, mixedmodels_lmm_door.mojo:53-90, :128-151, :230-246): the
arrays' rank, finiteness and row counts, the group labels (the one label encoder's prepare_targets, as the door's
`classical_encode_labels` runs it), start_params, ddof_scale against the rows, the response's range. The doors keep
their copy until the Python pass switches them to this body (owed, the lane's RESULT).

Fitted-state blocks (MEMBER_OP_EXPORT; MEMBER_BLOCK_BY_INDEX walks SCALARS then the fitted FAMILY blocks of the
kind, never the call blocks +13 / +14):
  MEMBER_BLOCK_SCALARS float64 1 x 20: [0] scale, [1] dep_params, [2] score_norm, [3] converged, [4] n_iter,
    [5] n_eval, [6] nobs, [7] n_groups, [8] k_fe (p), [9] k_re (q), [10] llf, [11] aic, [12] bic, [13] deviance,
    [14] reml, [15] cov_type, [16] family code, [17] objective, [18] sum log y!, [19] reserved
  FAMILY+0 params (1 x p)  +1 bse  +2 tvalues  +3 pvalues  +4 cov_params_default (p x p)  +5 cov_robust  +6 cov_naive
  (GEE)  +7 fittedvalues (1 x n)  +8 resid (1 x n)  +9 cov_re (q x q)  +10 random_effects (groups x q)  +11 theta_
  (1 x q (q + 1) / 2)  +12 groups_ (the sorted labels in their own dtype: 1 x groups float64 or int64, or the TEXT
  classes 1 x their byte count, U8)  +13 conf_int (p x 2, the last call)  +14 predict (1 x rows, the last call)
  +20 cov_type code (1 x 1, GEE)  +21 method code (1 x 1: 0 REML, 1 ML; MixedLM)  +23 model (1 x (1 + NEW words):
  the kind, then the NEW words; built at its read, not in the BY_INDEX walk).

LIFETIME: the state owns every word (its NEW words hold the data; the fit's outputs are its lists): nothing points
into a caller buffer after a call. THE GIL: MEMBER_GIL_FREE (the doors release the GIL around the same entry calls;
the store has its own lock). The store is one process slot by name (core/manifold_member.mojo's form), so the images
that compile this file share it. SERIAL BY NATURE here: the store's bookkeeping, the admission scans' task split
(the finite scans and the label encoder run across the host's cores inside), the coefficient table (p words); the
fits are the entries' own parallel work (groups in leaves over the cores, or the device).
"""
from std.memory import unsafe_memcpy, bitcast
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F64, MEMBER_I64, MEMBER_U8,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_EXPORT, MEMBER_GIL_FREE, MEMBER_IGNORES_Y,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS,
    member_publish, member_call_from_spans, member_unsupported,
)
# lane w19-core: THE STATE WALK read back (`_import`) through the walk's common part
from core.member_abi import MEMBER_OP_IMPORT, MEMBER_CAN_IMPORT, MEMBER_IMPORT_DONE, MEMBER_DTYPE_MASK
from core.member_walk import walk_take_scalars, walk_take_words
from core.member_abi import MEMBER_DEVICE_X_PREDICT, MEMBER_DEVICE_X_QUERY  # lane w833
from core.member_convert import member_convert
from core.member_device_io import MemberHanded, member_handoff_finite, member_handoff_route, member_word_view
from core.member_families import MEMBER_FAMILY_MIXEDMODELS
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.entry_table import entry_ref_call
from core.host_finite_scan import host_all_finite_f64
from core.labels_native_api import LabelsPrepareRequest
from core.labels_native_host import LabelsHostKernels
from core.labels_prepare import labels_prepare_targets
from core.member_labels import member_labels_encode_text, MEMBER_LABELS_TEXT
from core.cluster_member_words import member_words_byte_slots
from core.member_lent import member_tail_count, member_tail_slots, member_tail_lent, member_tail_address  # lane LENT
from mixedmodels.common import F64P, MM_FAMILY_GAUSSIAN, mm_endog_bad, mm_theta_count, mm_normal_quantile
from mixedmodels.gee import MM_COV_INDEPENDENCE, MM_COV_EXCHANGEABLE, MM_COV_AR1, MM_COV_ROBUST, MM_COV_NAIVE
from mixedmodels.plan import (
    MM_NATIVE_OP_GEE_FIT, MM_NATIVE_OP_LMM_FIT, MM_NATIVE_OP_GLMM_FIT, MM_NATIVE_OP_CONF_INT, MM_NATIVE_OP_PREDICT,
    GA_LEN, GW_LEN, GA_Y, GA_X, GA_OFF, GA_CODES, GA_TIME, GA_BETA0, GA_EXPOSURE, GA_PARAMS, GA_ROBUST, GA_NAIVE,
    GA_MU, GA_RESID, GA_SCALARS, GA_COUNTS, GW_N, GW_P, GW_GROUPS, GW_FAMILY, GW_COV, GW_UPDATE_DEP, GW_MAXITER,
    GW_DDOF, GW_HAS_TIME, GW_HAS_OFFSET, GW_HAS_EXPOSURE,
    LA_LEN, LW_LEN, LA_Y, LA_X, LA_Z, LA_CODES, LA_FE, LA_COV_FE, LA_COV_RE, LA_RE, LA_FITTED, LA_RESID, LA_THETA,
    LA_SCALARS, LA_COUNTS, LW_N, LW_P, LW_Q, LW_GROUPS, LW_REML, LW_MAXITER, GLW_FAMILY,
    CA_LEN, CA_PARAMS, CA_BSE, CA_OUT, PA_LEN, PA_X, PA_OFFSET, PA_EXPOSURE, PA_PARAMS, PA_OUT, PA_BAD, PW_LEN, PW_N,
    PW_P, PW_FAMILY, PW_HAS_OFFSET, PW_HAS_EXPOSURE,
)
from mixedmodels.results import mm_coef_table, mm_lmm_criteria, mm_glmm_criteria
from mixedmodels.mixedmodels_schema import (
    MM_KIND_GEE, MM_KIND_MIXEDLM, MM_KIND_MIXEDGLM, MM_SPEC_GAUSSIAN, MM_SPEC_AUTOREGRESSIVE, MM_KIND_COUNT,
    MM_SCHEMA_COV_INDEPENDENCE, MM_SCHEMA_COV_EXCHANGEABLE, MM_SCHEMA_COV_AR1, mm_is_spec,
    MM_GROUPS_NONE, MM_GROUPS_F64, MM_GROUPS_I64, MM_GROUPS_TEXT,
)

# ---- the NEW words (module note)
comptime MM_W_KIND = 0
comptime MM_W_FAMILY = 1
comptime MM_W_COV = 2
comptime MM_W_UPDATE_DEP = 3
comptime MM_ARRAY_BASE = 8
comptime MM_A_ENDOG = 0
comptime MM_A_EXOG = 1
comptime MM_A_GROUPS = 2
comptime MM_A_TIME = 3
comptime MM_A_OFFSET = 4
comptime MM_A_EXPOSURE = 5
comptime MM_A_EXOG_RE = 6
comptime MM_ARRAYS = 7
#: the model's NEW words before the arrays' values (core/schema/mixedmodels.json "words")
comptime MM_HEAD = 29
# ---- the fit's option words
comptime _GEE_MAXITER = 0
comptime _GEE_CTOL = 1
comptime _GEE_COV_TYPE = 2
comptime _GEE_DDOF_GIVEN = 3
comptime _GEE_DDOF = 4
comptime _GEE_SCALING = 5
comptime _GEE_START = 6       # given, count, columns
comptime _GEE_OPTIONS = 9
comptime _LMM_REML = 0
comptime _LMM_MAXITER = 1
comptime _LMM_XATOL = 2
comptime _LMM_FATOL = 3
comptime _GLMM_MAXITER = 0
comptime _GLMM_XATOL = 1
comptime _GLMM_FATOL = 2
# ---- the queries and their option words
comptime MM_QUERY_CONF_INT = 1
comptime MM_QUERY_COV_PARAMS = 2
comptime MM_QUERY_PREDICT = 3
comptime _PREDICT_OPTIONS = 9
# ---- the blocks
comptime MM_SCALAR_COUNT = 20
comptime MM_S_SCALE = 0
comptime MM_S_DEP = 1
comptime MM_S_SCORE_NORM = 2
comptime MM_S_CONVERGED = 3
comptime MM_S_N_ITER = 4
comptime MM_S_N_EVAL = 5
comptime MM_S_NOBS = 6
comptime MM_S_GROUPS = 7
comptime MM_S_K_FE = 8
comptime MM_S_K_RE = 9
comptime MM_S_LLF = 10
comptime MM_S_AIC = 11
comptime MM_S_BIC = 12
comptime MM_S_DEVIANCE = 13
comptime MM_S_REML = 14
comptime MM_S_COV_TYPE = 15
comptime MM_S_FAMILY = 16
comptime MM_S_OBJECTIVE = 17
comptime MM_S_LOG_FACT = 18
comptime MM_B_PARAMS = 0
comptime MM_B_BSE = 1
comptime MM_B_TVALUES = 2
comptime MM_B_PVALUES = 3
comptime MM_B_COV = 4
comptime MM_B_COV_ROBUST = 5
comptime MM_B_COV_NAIVE = 6
comptime MM_B_FITTED = 7
comptime MM_B_RESID = 8
comptime MM_B_COV_RE = 9
comptime MM_B_RE = 10
comptime MM_B_THETA = 11
comptime MM_B_GROUPS = 12
comptime MM_B_CONF_INT = 13
comptime MM_B_PREDICT = 14
comptime MM_B_COV_TYPE = 20
comptime MM_B_METHOD = 21
#: `model` (decision (d): a NEW state from [kind, the NEW words]; built at its read, never in the BY_INDEX walk)
comptime MM_B_MODEL = 23
comptime MM_BLOCKS = 24

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
# MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was the DOOR bit): the store has its lock; the entries
# (mixedmodels/native.mojo, host/native.mojo) are API tables published once; no other state is reached. So its C
# calls take no process lock.
# MEMBER_CAN_IMPORT (lane w19-core): the BY_INDEX walk read back (`_import`), so a fitted model is pickled, cloned
# fitted, nested and moved between columns through the core's state blob (the C smoke's restore check skipped all three)
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
    | MEMBER_IGNORES_Y)


def _kind_name(kind: Int) -> String:
    """The public class of a kind (the refusals' words)."""
    if kind == MM_KIND_GEE:
        return String("GEE")
    if kind == MM_KIND_MIXEDLM:
        return String("MixedLM")
    if kind == MM_KIND_MIXEDGLM:
        return String("MixedGLM")
    if kind == MM_SPEC_GAUSSIAN:
        return String("Gaussian")
    if kind == MM_SPEC_GAUSSIAN + 1:
        return String("Binomial")
    if kind == MM_SPEC_GAUSSIAN + 2:
        return String("Poisson")
    if kind == MM_SPEC_GAUSSIAN + 3:
        return String("Independence")
    if kind == MM_SPEC_GAUSSIAN + 4:
        return String("Exchangeable")
    return String("Autoregressive")


struct MixedMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var kind: Int
    var params: List[Float64]           # the NEW words (the data included)
    var scalars: List[Float64]          # MM_SCALAR_COUNT words once fitted
    var blocks: List[List[Float64]]     # FAMILY + k, k < MM_BLOCKS
    var rows: List[Int]
    var cols: List[Int]
    var dtypes: List[Int]               # each block's MEMBER_* dtype (MEMBER_F64 but groups_: its labels' own)

    def __init__(out self):
        self.fitted = False
        self.kind = 0
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.blocks = List[List[Float64]]()
        self.rows = List[Int]()
        self.cols = List[Int]()
        self.dtypes = List[Int]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# MixedMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's lists are freed after the unlock). V2: the store became MemberStoreTable[MixedMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
comptime _STORE = MemberStore[MixedMemberSlot, "MojolearnMixedModelsMemberStoreV2", 2, "mixed-models", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[MixedMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _empty_blocks(mut slot: MixedMemberSlot):
    # (audit store-rollout) by reference, so _mint fills its new state with this one body (as pls_member's
    # _empty_blocks), not a second copy of these lines
    slot.scalars = List[Float64]()
    slot.blocks = List[List[Float64]](length=MM_BLOCKS, fill=List[Float64]())
    slot.rows = List[Int](length=MM_BLOCKS, fill=0)
    slot.cols = List[Int](length=MM_BLOCKS, fill=0)
    slot.dtypes = List[Int](length=MM_BLOCKS, fill=MEMBER_F64)


def _mint(words: F64P, count: Int, kind: Int) raises -> Int:
    """A new state holding the NEW words and empty blocks (built here, outside the store's lock)."""
    var state = MixedMemberSlot()
    state.kind = kind
    var params = List[Float64](unsafe_uninit_length=count)
    if count > 0:
        # the NEW words, data included: one copy; a LENT array's data is not in them (one address word: lane LENT,
        # read in the caller's memory at every fit and predict, core/member_lent.mojo)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=count)
    state.params = params^
    _empty_blocks(state)
    return _STORE.mint(state^)


# ---------------------------------------------------------------- the data the construction packed


@fieldwise_init
struct _Arr(ImplicitlyCopyable, Movable):
    """One constructor array in the NEW words: given (not None), its first word, its rows and columns (a vector: n x
    1; `matrix` False), as the doors' `mm_vec` / `mm_mat` see it. `form`: the groups' MM_GROUPS_* (a numeric array:
    MM_GROUPS_F64); `bytes` the byte count of TEXT labels. `address` where its elements are (lane LENT): word `start`
    of the state's words, or the caller's memory of a LENT array (core/member_lent.mojo: read in place, no copy);
    resolved once per fit / predict by `_arrays`, read by `_ptr` (0 for a method keyword's array: `start` is read)."""
    var given: Bool
    var start: Int
    var rows: Int
    var cols: Int
    var matrix: Bool
    var form: Int
    var bytes: Int
    var address: Int


def _order(kind: Int) -> List[Int]:
    """The arrays in the kind's parameter order (the order of their values after the NEW words)."""
    if kind == MM_KIND_GEE:
        return [MM_A_ENDOG, MM_A_EXOG, MM_A_GROUPS, MM_A_TIME, MM_A_OFFSET, MM_A_EXPOSURE]
    return [MM_A_ENDOG, MM_A_EXOG, MM_A_EXOG_RE, MM_A_GROUPS]


def _arrays(w: List[Float64], kind: Int) raises -> List[_Arr]:
    """Every array of the state's NEW words (module note), once per fit or predict."""
    if len(w) < MM_HEAD:
        raise Error("member ABI: a " + _kind_name(kind) + " member takes " + String(MM_HEAD) + " NEW words and its "
            + "arrays' values")
    var found = List[_Arr](length=MM_ARRAYS, fill=_Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0))
    var at = MM_HEAD
    var order = _order(kind)
    var words = Int(w.unsafe_ptr())
    for i in range(len(order)):  # small-loop(the arrays of one model: at most six)
        var a = order[i]
        var base = MM_ARRAY_BASE + 3 * a
        if w[base] == 0.0:
            continue
        var form = Int(w[base]) if a == MM_A_GROUPS else MM_GROUPS_F64
        # lane LENT (core/member_lent.mojo): a negative count word is a LENT array, one tail word its address
        var count_word = w[base + 1]
        var count = member_tail_count(count_word)
        if form == MM_GROUPS_TEXT:
            # TEXT labels (the groups hook, mixedmodels/mixedmodels_schema.mojo): `count` labels in `bytes` bytes, each
            # NUL-ended, eight per word
            var nbytes = Int(w[base + 2])
            var slots = member_words_byte_slots(nbytes)
            if count < 0 or nbytes < count or at + slots > len(w):
                raise Error("member ABI: the " + _kind_name(kind) + " member's group labels overrun its NEW words")
            found[a] = _Arr(True, at, count, 1, False, form, nbytes, words + 8 * at)
            at += slots
            continue
        if form != MM_GROUPS_F64 and form != MM_GROUPS_I64:
            raise Error("member ABI: the " + _kind_name(kind) + " member's array " + String(a) + " has form "
                + String(form))
        var cols = Int(w[base + 2])
        var matrix = cols > 0
        var width = cols if matrix else 1
        var rows = count // width if width > 0 else 0
        var slots = member_tail_slots(count_word)  # its elements, or one address word (lane LENT)
        if count < 0 or at + slots > len(w) or rows * width != count:
            raise Error("member ABI: the " + _kind_name(kind) + " member's array " + String(a) + " overruns its NEW words")
        if member_tail_lent(count_word) and (form != MM_GROUPS_F64 or count == 0):
            raise Error("member ABI: the " + _kind_name(kind) + " member's lent array " + String(a) + " is not float64")
        found[a] = _Arr(True, at, rows, width, matrix, form, 0, member_tail_address(words, count_word, at))
        at += slots
    return found^


def _owned_words(w: List[Float64], kind: Int) raises -> List[Float64]:
    """The NEW words with every LENT array's elements in them (its count word positive, its elements as the tail a
    copied array has): the words of a model that owns its data. Audit fix-trees-meta I (smoke 193a89cbe1
    smoke_lent.h:133, "the lent and the copied MixedLM digests differ"): Results.model (MM_B_MODEL) handed out the
    state's words as they are, so a lent fit's model carried the caller's ADDRESS (and a negative count) where a copied
    fit's carried the data: two equal fits answered two digests, and the model state read the caller's memory past
    the call that lent it (the lent contract keeps that memory alive for THIS state, not for a state made from it).
    Once per read of `model`; a state with no lent array copies its words as before."""
    var found = _arrays(w, kind)
    var lent = False
    for a in range(len(found)):  # small-loop(the model's arrays: at most six)
        if found[a].given and found[a].form != MM_GROUPS_TEXT and found[a].address != Int(w.unsafe_ptr()) + 8 * found[a].start:
            lent = True
    if not lent:
        return w.copy()
    var dst = List[Float64](capacity=len(w))
    for k in range(MM_HEAD):  # small-loop(the head words, once per read)
        dst.append(w[k])
    var end = MM_HEAD
    var order = _order(kind)
    for i in range(len(order)):  # small-loop(the arrays of one model: at most six)
        var arr = found[order[i]]
        if not arr.given:
            continue
        var base = MM_ARRAY_BASE + 3 * order[i]
        var slots = member_words_byte_slots(arr.bytes) if arr.form == MM_GROUPS_TEXT else member_tail_slots(w[base + 1])
        if arr.form == MM_GROUPS_TEXT:
            for k in range(slots):  # data movement: the labels' words, once per read
                dst.append(w[arr.start + k])
        else:
            var count = arr.rows * arr.cols
            if member_tail_lent(w[base + 1]):
                dst[base + 1] = Float64(count)  # the copied form's count word
            var src = _ptr(w, arr)
            for k in range(count):  # data movement: the array's elements into the owned words, once per read
                dst.append(src[unsafe_offset=k])
        end = arr.start + slots
    for k in range(end, len(w)):  # small-loop(any words after the arrays)
        dst.append(w[k])
    return dst^


@always_inline
def _ptr(w: List[Float64], a: _Arr) -> F64P:
    """Where array `a`'s elements are (lane LENT: the state's words, or the caller's memory of a lent array)."""
    return F64P(unsafe_from_address=a.address)


def _vec(w: List[Float64], a: _Arr, who: String, name: String) raises:
    """The door's `mm_vec` (bindings/mixedmodels_unpack.mojo:40-52): one-dimensional (or an (n, 1) column), then
    finite."""
    if a.matrix and a.cols != 1:
        raise Error("ValueError: " + who + ": " + name + " must be one-dimensional")
    if not host_all_finite_f64(_ptr(w, a), a.rows):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _mat(w: List[Float64], a: _Arr, who: String, name: String) raises:
    """The door's `mm_mat` (:55-67): finite (a vector is one column)."""
    if not host_all_finite_f64(_ptr(w, a), a.rows * a.cols):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


#: the TEXT dtype code of an export block (core/member_schema_types.mojo SCHEMA_DTYPE_TEXT; core/member_abi.mojo "5 is
#: TEXT", one byte per element)
comptime _MM_DTYPE_TEXT = 5


@fieldwise_init
struct _Groups(Movable):
    """The encoded groups: one int32 code per row, the class count, and `classes` the groups_ block's words (float64
    values, int64 bit patterns, or the TEXT classes' bytes eight per word) in `dtype` (MEMBER_F64, MEMBER_I64,
    _MM_DTYPE_TEXT with `bytes` its byte count)."""
    var codes: List[Int32]
    var count: Int
    var classes: List[Float64]
    var dtype: Int
    var bytes: Int


def _groups(w: List[Float64], a: _Arr, n: Int, who: String) raises -> _Groups:
    """The door's `mm_groups` (bindings/mixedmodels_unpack.mojo:87-96): required, then the one label encoder
    (bindings/classical_labels_door.mojo `classical_encode_labels`: numbers by one prepare_targets call, float64 or
    the exact int64 of integer labels, sorted classes, int32 codes, a NaN label in its words; TEXT labels by the
    str-label encoder, core/member_labels.mojo `member_labels_encode_text`, classes in code-point order), then one
    label per row. groups_ keeps the labels' own type, as Python's `labels.classes` (audit-p3-n-mixbayes)."""
    if not a.given:
        raise Error("ValueError: " + who + ": groups is required")
    if a.form == MM_GROUPS_TEXT:
        var count = a.rows
        var first = Int(_ptr(w, a))
        # the hook packed exactly `count` NUL-ended labels in `bytes`; a state made from raw words is refused here
        # rather than read past its words (one scan of the bytes, once per fit)
        var nuls = 0
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first)
        for b in range(a.bytes):  # native input marshaling: the label bytes' NULs
            if src[unsafe_offset=b] == 0:
                nuls += 1
        if nuls != count or (a.bytes > 0 and src[unsafe_offset=a.bytes - 1] != 0):
            raise Error("member ABI: the " + who + " member's TEXT group labels are not " + String(count)
                + " NUL-ended values")
        if count != n:
            raise Error("ValueError: " + who + ": groups has " + String(count) + " labels for " + String(n) + " rows")
        var codes = List[Int32]()
        var labels = member_labels_encode_text(MemberMatrix(first, count, 1, MEMBER_LABELS_TEXT), who, codes)
        var k = labels.count()
        var text = labels.text_bytes()
        var block = List[Float64](length=member_words_byte_slots(len(text)) if len(text) > 0 else 1, fill=0.0)
        if len(text) > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(block.unsafe_ptr())),
                          src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(text.unsafe_ptr())),
                          count=len(text))
        _ = len(text)  # read through its address above
        # lane wiring-rows (parity-main G05 W5): the TEXT classes are marked TEXT (core/member_schema_types.mojo
        # SCHEMA_DTYPE_TEXT 5, as training/schedule_member.mojo:369 and core/cross_vendor_member.mojo:874 mark theirs),
        # so the reader tells them from a uint8 / bool block of numbers (a dtype_from_block attribute read U8 as text)
        return _Groups(codes^, k, block^, _MM_DTYPE_TEXT, len(text))
    var count = a.rows * a.cols
    var integers = a.form == MM_GROUPS_I64
    var codes = List[Int32](length=count if count > 0 else 1, fill=Int32(0))
    var wide = List[UInt64](length=count if count > 0 else 1, fill=UInt64(0))
    var k = 0
    if count > 0:
        # the encoder's dtype code: 1 float64, 3 int64 (core/member_labels.mojo `_label_code`)
        var request = LabelsPrepareRequest(Int(_ptr(w, a)), Int(wide.unsafe_ptr()), Int(codes.unsafe_ptr()), 0,
                                           3 if integers else 1, count, 0, 0)
        try:
            k = labels_prepare_targets[LabelsHostKernels](request)
        except error:
            var message = String(error)
            if "NaN label" in message and not message.startswith("ValueError: "):
                raise Error("ValueError: " + message)
            raise error^
    if count != n:
        raise Error("ValueError: " + who + ": groups has " + String(count) + " labels for " + String(n) + " rows")
    var classes = List[Float64](length=k if k > 0 else 1, fill=0.0)
    for c in range(k):  # small-loop(the distinct groups, once per fit)
        classes[c] = bitcast[DType.float64](wide[c])  # a float64 value, or an int64's bit pattern
    if k == 0:
        classes = List[Float64]()
    _ = len(wide)  # written through its address above
    return _Groups(codes^, k, classes^, MEMBER_I64 if integers else MEMBER_F64, 0)


@always_inline
def _option(call: _CallPtr, k: Int, default: Float64) -> Float64:
    """Option word k of this call (the method's keywords), else the parameter's default (no keyword was given)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or k >= call[].param_count or call[].params == 0:
        return default
    return F64P(unsafe_from_address=call[].params)[unsafe_offset=k]


def _option_tail(call: _CallPtr, head: Int, given_at: Int, order: List[Int]) -> _Arr:
    """The array keyword whose (given, count, columns) words start at `given_at`: its values follow the option words
    (`head` of them) after the earlier array keywords' values in `order` (their given words)."""
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].params == 0:
        return _Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0)
    var words = F64P(unsafe_from_address=call[].params)
    var at = head
    for i in range(len(order)):  # small-loop(the array keywords of one method: at most three)
        var g = order[i]
        if g + 2 >= call[].param_count or words[unsafe_offset=g] == 0.0:
            continue
        var count = Int(words[unsafe_offset=g + 1])
        var cols = Int(words[unsafe_offset=g + 2])
        var width = cols if cols > 0 else 1
        if g == given_at:
            return _Arr(True, at, count // width, width, cols > 0, MM_GROUPS_F64, 0, call[].params + 8 * at)
        at += count
    return _Arr(False, 0, 0, 0, False, MM_GROUPS_NONE, 0, 0)


def _set(slot: _SlotPtr, k: Int, var values: List[Float64], rows: Int, cols: Int):
    slot[].blocks[k] = values^
    slot[].rows[k] = rows
    slot[].cols[k] = cols
    slot[].dtypes[k] = MEMBER_F64


def _set_groups(slot: _SlotPtr, mut groups: _Groups):
    """groups_ in its labels' own dtype (float64 / int64 words, or the TEXT classes: 1 x their byte count, TEXT)."""
    var cols = groups.bytes if groups.dtype == _MM_DTYPE_TEXT else groups.count
    var words = List[Float64]()
    swap(words, groups.classes)  # moved out, not copied
    slot[].blocks[MM_B_GROUPS] = words^
    slot[].rows[MM_B_GROUPS] = 1
    slot[].cols[MM_B_GROUPS] = cols
    slot[].dtypes[MM_B_GROUPS] = groups.dtype


def _coefs(slot: _SlotPtr, var params: List[Float64], var cov: List[Float64], p: Int):
    """params, bse, tvalues, pvalues and cov_params_default (the doors' PACK: mixedmodels/results.mojo). The fit's
    own params and covariance are MOVED in (lane care-survival: both were copied; the callers read neither after)."""
    var table = mm_coef_table(params, cov, p)
    _set(slot, MM_B_PARAMS, params^, 1, p)
    var bse = List[Float64]()
    swap(bse, table.bse)  # moved out, not copied
    _set(slot, MM_B_BSE, bse^, 1, p)
    var tvalues = List[Float64]()
    swap(tvalues, table.tvalues)  # moved out, not copied
    _set(slot, MM_B_TVALUES, tvalues^, 1, p)
    var pvalues = List[Float64]()
    swap(pvalues, table.pvalues)  # moved out, not copied
    _set(slot, MM_B_PVALUES, pvalues^, 1, p)
    _set(slot, MM_B_COV, cov^, p, p)


# ---------------------------------------------------------------- GEE.fit


def _fit_gee(slot: _SlotPtr, call: _CallPtr) raises:
    """GEE.fit: the door's admission (bindings/mixedmodels_gee_door.mojo:46-130), then GEE_FIT on the route's table,
    then the result's words (its PACK :183-202)."""
    var who = String("GEE")
    ref w = slot[].params
    var arr = _arrays(w, MM_KIND_GEE)
    var ya = arr[MM_A_ENDOG]
    if not ya.given:
        raise Error("ValueError: GEE: endog must be one-dimensional")
    _vec(w, ya, who, "endog")
    var n = ya.rows
    var xa = arr[MM_A_EXOG]
    if not xa.given:
        raise Error("ValueError: GEE: exog must be one- or two-dimensional")
    _mat(w, xa, who, "exog")
    if xa.rows != n:
        raise Error("ValueError: GEE: exog has " + String(xa.rows) + " rows for " + String(n) + " endog values")
    var p = xa.cols
    if p < 1:
        raise Error("ValueError: GEE: exog must have at least one column")
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var family = Int(w[MM_W_FAMILY])
    var cov = Int(w[MM_W_COV])
    var update_dep = w[MM_W_UPDATE_DEP] != 0.0
    var none_word = List[Float64](length=1, fill=0.0)
    var dummy = Int(none_word.unsafe_ptr())
    var ta = arr[MM_A_TIME]
    if ta.given:
        _vec(w, ta, who, "time")
        if ta.rows != n:
            raise Error("ValueError: GEE: time has " + String(ta.rows) + " values for " + String(n) + " rows")
    var oa = arr[MM_A_OFFSET]
    if oa.given:
        _vec(w, oa, who, "offset")
        if oa.rows != n:
            raise Error("ValueError: GEE: offset has " + String(oa.rows) + " values for " + String(n) + " rows")
    var ea = arr[MM_A_EXPOSURE]
    if ea.given:
        _vec(w, ea, who, "exposure")
        if ea.rows != n:
            raise Error("ValueError: GEE: exposure has " + String(ea.rows) + " values for " + String(n) + " rows")
    # the fit's arguments (their kinds and ranges were checked by the reader at the fit stage)
    var maxiter = Int(_option(call, _GEE_MAXITER, 60.0))
    var ctol = _option(call, _GEE_CTOL, 1e-06)
    var cov_type = Int(_option(call, _GEE_COV_TYPE, Float64(MM_COV_ROBUST)))
    var beta0 = List[Float64](length=p, fill=0.0)
    var start_order: List[Int] = [_GEE_START]
    var sa = _option_tail(call, _GEE_OPTIONS, _GEE_START, start_order)
    if sa.given:
        var sp = F64P(unsafe_from_address=call[].params + 8 * sa.start)
        if sa.matrix and sa.cols != 1:
            raise Error("ValueError: GEE: start_params must be one-dimensional")
        if not host_all_finite_f64(sp, sa.rows):
            raise Error("ValueError: GEE: start_params must be finite (NaN or infinity found)")
        if sa.rows != p:
            raise Error("ValueError: GEE: start_params has " + String(sa.rows) + " values for " + String(p)
                + " coefficients")
        for k in range(p):  # small-loop(coefficients)
            beta0[k] = sp[unsafe_offset=k]
    var ddof = p
    if _option(call, _GEE_DDOF_GIVEN, 0.0) != 0.0:
        ddof = Int(_option(call, _GEE_DDOF, Float64(p)))
    if not (n > ddof):
        raise Error("ValueError: GEE: there must be more rows (" + String(n) + ") than ddof_scale (" + String(ddof)
            + ")")
    var scaling = _option(call, _GEE_SCALING, 1.0)
    if mm_endog_bad(_ptr(w, ya), n, family, False):
        raise Error("ValueError: GEE: endog must be in [0, 1] for the binomial family and non-negative for the "
            + "Poisson family")
    # RUN: GEE_FIT on the route's table (the door's words, :139-174)
    var g_count = groups.count
    var params = List[Float64](length=p, fill=0.0)
    var cov_robust = List[Float64](length=p * p, fill=0.0)
    var cov_naive = List[Float64](length=p * p, fill=0.0)
    var mu = List[Float64](length=n, fill=0.0)
    var resid = List[Float64](length=n, fill=0.0)
    var scalars = List[Float64](length=3, fill=0.0)
    var counts = List[Int](length=2, fill=0)
    var addresses = List[Int](length=GA_LEN, fill=0)
    addresses[GA_Y] = Int(_ptr(w, ya))
    addresses[GA_X] = Int(_ptr(w, xa))
    addresses[GA_OFF] = Int(_ptr(w, oa)) if oa.given else dummy
    addresses[GA_EXPOSURE] = Int(_ptr(w, ea)) if ea.given else dummy
    addresses[GA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[GA_TIME] = Int(_ptr(w, ta)) if ta.given else dummy
    addresses[GA_BETA0] = Int(beta0.unsafe_ptr())
    addresses[GA_PARAMS] = Int(params.unsafe_ptr())
    addresses[GA_ROBUST] = Int(cov_robust.unsafe_ptr())
    addresses[GA_NAIVE] = Int(cov_naive.unsafe_ptr())
    addresses[GA_MU] = Int(mu.unsafe_ptr())
    addresses[GA_RESID] = Int(resid.unsafe_ptr())
    addresses[GA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[GA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=GW_LEN, fill=0)
    words[GW_N] = n
    words[GW_P] = p
    words[GW_GROUPS] = g_count
    words[GW_FAMILY] = family
    words[GW_COV] = cov
    words[GW_UPDATE_DEP] = 1 if update_dep else 0
    words[GW_MAXITER] = maxiter
    words[GW_DDOF] = ddof
    words[GW_HAS_TIME] = 1 if ta.given else 0
    words[GW_HAS_OFFSET] = 1 if oa.given else 0
    words[GW_HAS_EXPOSURE] = 1 if ea.given else 0
    var floats: List[Float64] = [ctol, scaling]
    slot[].fitted = False
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GEE_FIT, addresses, words, floats)
    _ = len(none_word)  # the dummy word was read through its address above
    _ = len(beta0)
    _ = len(groups.codes)
    # PACK's words (:184-202): the covariance cov_type chose, both covariances, the scalars
    _empty_blocks(slot[])
    var chosen = cov_robust.copy() if cov_type == MM_COV_ROBUST else cov_naive.copy()
    _coefs(slot, params^, chosen^, p)
    _set(slot, MM_B_COV_ROBUST, cov_robust^, p, p)
    _set(slot, MM_B_COV_NAIVE, cov_naive^, p, p)
    _set(slot, MM_B_FITTED, mu^, 1, n)
    _set(slot, MM_B_RESID, resid^, 1, n)
    _set_groups(slot, groups)
    var code: List[Float64] = [Float64(cov_type)]
    _set(slot, MM_B_COV_TYPE, code^, 1, 1)
    var s = List[Float64](length=MM_SCALAR_COUNT, fill=0.0)
    s[MM_S_SCALE] = scalars[0]
    s[MM_S_DEP] = scalars[1]
    s[MM_S_SCORE_NORM] = scalars[2]
    s[MM_S_CONVERGED] = 1.0 if counts[1] != 0 else 0.0
    s[MM_S_N_ITER] = Float64(counts[0])
    s[MM_S_NOBS] = Float64(n)
    s[MM_S_GROUPS] = Float64(g_count)
    s[MM_S_K_FE] = Float64(p)
    s[MM_S_COV_TYPE] = Float64(cov_type)
    s[MM_S_FAMILY] = Float64(family)
    slot[].scalars = s^
    slot[].fitted = True


# ---------------------------------------------------------------- MixedLM.fit and MixedGLM.fit


def _fit_mixed(slot: _SlotPtr, call: _CallPtr, glmm: Bool) raises:
    """MixedLM.fit / MixedGLM.fit: the door's admission (bindings/mixedmodels_lmm_door.mojo `_design` :53-78, then
    groups, then the fit's checks), then LMM_FIT / GLMM_FIT on the route's table, then the result's words (its PACK
    :102-115, :193-214, :287-303)."""
    var kind = MM_KIND_MIXEDGLM if glmm else MM_KIND_MIXEDLM
    var who = _kind_name(kind)
    ref w = slot[].params
    var arr = _arrays(w, kind)
    var ya = arr[MM_A_ENDOG]
    if not ya.given:
        raise Error("ValueError: " + who + ": endog must be one-dimensional")
    _vec(w, ya, who, "endog")
    var n = ya.rows
    var xa = arr[MM_A_EXOG]
    if not xa.given:
        raise Error("ValueError: " + who + ": exog must be one- or two-dimensional")
    _mat(w, xa, who, "exog")
    if xa.rows != n:
        raise Error("ValueError: " + who + ": exog has " + String(xa.rows) + " rows for " + String(n)
            + " endog values")
    if xa.cols < 1:
        raise Error("ValueError: " + who + ": exog must have at least one column")
    # statsmodels: exog_re None is a random intercept (a column of ones)
    var ones = List[Float64](length=n if n > 0 else 1, fill=1.0)
    var za = arr[MM_A_EXOG_RE]
    var z_address = Int(ones.unsafe_ptr())
    var q = 1
    if za.given:
        _mat(w, za, who, "exog_re")
        if za.rows != n:
            raise Error("ValueError: " + who + ": exog_re has " + String(za.rows) + " rows for " + String(n)
                + " endog values")
        if za.cols < 1:
            raise Error("ValueError: " + who + ": exog_re must have at least one column")
        z_address = Int(_ptr(w, za))
        q = za.cols
    var p = xa.cols
    var groups = _groups(w, arr[MM_A_GROUPS], n, who)
    var family = MM_FAMILY_GAUSSIAN
    var reml = False
    var maxiter = 1000
    var xatol = 1e-06
    var fatol = 1e-08
    if glmm:
        family = Int(w[MM_W_FAMILY])
        maxiter = Int(_option(call, _GLMM_MAXITER, 1000.0))
        xatol = _option(call, _GLMM_XATOL, 1e-06)
        fatol = _option(call, _GLMM_FATOL, 1e-08)
        if mm_endog_bad(_ptr(w, ya), n, family, True):
            raise Error("ValueError: MixedGLM: endog must hold 0 and 1 for the binomial family and non-negative "
                + "integers for the Poisson family")
    else:
        reml = _option(call, _LMM_REML, 1.0) != 0.0
        maxiter = Int(_option(call, _LMM_MAXITER, 1000.0))
        xatol = _option(call, _LMM_XATOL, 1e-06)
        fatol = _option(call, _LMM_FATOL, 1e-08)
        var dof = n - p if reml else n
        if not (dof > 0):
            raise Error("ValueError: MixedLM: there must be more rows (" + String(n) + ") than fixed effects ("
                + String(p) + ")")
    # RUN (the door's words, :157-191 / :251-285)
    var g_count = groups.count
    var tq = mm_theta_count(q)
    var fe = List[Float64](length=p, fill=0.0)
    var cov_fe = List[Float64](length=p * p, fill=0.0)
    var cov_re = List[Float64](length=q * q, fill=0.0)
    var re = List[Float64](length=g_count * q if g_count * q > 0 else 1, fill=0.0)
    var fitted = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var resid = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var theta = List[Float64](length=tq, fill=0.0)
    var scalars = List[Float64](length=2, fill=0.0)
    var counts = List[Int](length=3, fill=0)
    var addresses = List[Int](length=LA_LEN, fill=0)
    addresses[LA_Y] = Int(_ptr(w, ya))
    addresses[LA_X] = Int(_ptr(w, xa))
    addresses[LA_Z] = z_address
    addresses[LA_CODES] = Int(groups.codes.unsafe_ptr())
    addresses[LA_FE] = Int(fe.unsafe_ptr())
    addresses[LA_COV_FE] = Int(cov_fe.unsafe_ptr())
    addresses[LA_COV_RE] = Int(cov_re.unsafe_ptr())
    addresses[LA_RE] = Int(re.unsafe_ptr())
    addresses[LA_FITTED] = Int(fitted.unsafe_ptr())
    addresses[LA_RESID] = Int(resid.unsafe_ptr())
    addresses[LA_THETA] = Int(theta.unsafe_ptr())
    addresses[LA_SCALARS] = Int(scalars.unsafe_ptr())
    addresses[LA_COUNTS] = Int(counts.unsafe_ptr())
    var words = List[Int](length=LW_LEN, fill=0)
    words[LW_N] = n
    words[LW_P] = p
    words[LW_Q] = q
    words[LW_GROUPS] = g_count
    if glmm:
        words[GLW_FAMILY] = family
    else:
        words[LW_REML] = 1 if reml else 0
    words[LW_MAXITER] = maxiter
    var floats: List[Float64] = [xatol, fatol]
    slot[].fitted = False
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_GLMM_FIT if glmm else MM_NATIVE_OP_LMM_FIT, addresses, words,
                       floats)
    _ = len(ones)  # read through its address above (exog_re None)
    _ = len(groups.codes)
    # PACK's words
    _empty_blocks(slot[])
    _coefs(slot, fe^, cov_fe^, p)
    _set(slot, MM_B_COV_RE, cov_re^, q, q)
    re.resize(g_count * q, 0.0)
    _set(slot, MM_B_RE, re^, g_count, q)
    fitted.resize(n, 0.0)
    resid.resize(n, 0.0)
    _set(slot, MM_B_FITTED, fitted^, 1, n)
    _set(slot, MM_B_RESID, resid^, 1, n)
    _set(slot, MM_B_THETA, theta^, 1, tq)
    _set_groups(slot, groups)
    var s = List[Float64](length=MM_SCALAR_COUNT, fill=0.0)
    s[MM_S_CONVERGED] = 1.0 if counts[2] != 0 else 0.0
    s[MM_S_N_ITER] = Float64(counts[0])
    s[MM_S_N_EVAL] = Float64(counts[1])
    s[MM_S_NOBS] = Float64(n)
    s[MM_S_GROUPS] = Float64(g_count)
    s[MM_S_K_FE] = Float64(p)
    s[MM_S_K_RE] = Float64(q)
    s[MM_S_FAMILY] = Float64(family)
    if glmm:
        var crit = mm_glmm_criteria(scalars[0], scalars[1], p, q, n)
        s[MM_S_LLF] = crit[0]
        s[MM_S_AIC] = crit[1]
        s[MM_S_BIC] = crit[2]
        s[MM_S_DEVIANCE] = scalars[0]
        s[MM_S_OBJECTIVE] = scalars[0]
        s[MM_S_LOG_FACT] = scalars[1]
    else:
        var crit = mm_lmm_criteria(scalars[1], reml, p, q, n)
        s[MM_S_SCALE] = scalars[0]
        s[MM_S_LLF] = crit[0]
        s[MM_S_AIC] = crit[1]
        s[MM_S_BIC] = crit[2]
        s[MM_S_REML] = 1.0 if reml else 0.0
        s[MM_S_OBJECTIVE] = scalars[1]
        var method: List[Float64] = [0.0 if reml else 1.0]
        _set(slot, MM_B_METHOD, method^, 1, 1)
    slot[].scalars = s^
    slot[].fitted = True


# ---------------------------------------------------------------- the result's methods


def _fitted_check(slot: _SlotPtr) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _kind_name(slot[].kind) + " is not fitted yet: call fit first")


def _conf_int(slot: _SlotPtr, call: _CallPtr) raises:
    """`conf_int(alpha)`: params -/+ z bse, z the normal quantile of 1 - alpha / 2 (bindings/
    mixedmodels_results_door.mojo `mm_conf_int`; alpha's kind and range were checked by the reader), CONF_INT on the
    route's table, into FAMILY+13."""
    _fitted_check(slot)
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < 1 or call[].params == 0:
        # the default lives in the schema only (core/schema/mixedmodels.json alpha 0.05): the host packs it for a
        # call given no keyword (audit-p3-m-gp SHARED NEED S1); the member restated it (audit-p3-n-mixbayes)
        raise Error("member ABI: conf_int reads its option word alpha (the host packs the schema's default)")
    var alpha = F64P(unsafe_from_address=call[].params)[unsafe_offset=0]
    var p = slot[].cols[MM_B_PARAMS]
    var z = mm_normal_quantile(1.0 - alpha / 2.0)
    var bounds = List[Float64](length=2 * p if p > 0 else 1, fill=0.0)
    var addresses = List[Int](length=CA_LEN, fill=0)
    addresses[CA_PARAMS] = Int(slot[].blocks[MM_B_PARAMS].unsafe_ptr())
    addresses[CA_BSE] = Int(slot[].blocks[MM_B_BSE].unsafe_ptr())
    addresses[CA_OUT] = Int(bounds.unsafe_ptr())
    var words: List[Int] = [p]
    var floats: List[Float64] = [z]
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_CONF_INT, addresses, words, floats)
    bounds.resize(2 * p, 0.0)
    _set(slot, MM_B_CONF_INT, bounds^, p, 2)


def _predict(slot: _SlotPtr, call: _CallPtr) raises:
    """`predict(exog, offset, exposure)`: the fixed effects' mean of each row, g^-1(exog params + offset + log
    exposure); exog None: the model's own exog, offset and exposure (bindings/mixedmodels_results_door.mojo
    `mm_predict` :67-132, its refusals in its words), PREDICT on the route's table, into FAMILY+14."""
    _fitted_check(slot)
    var who = String("predict")
    var kind = slot[].kind
    ref w = slot[].params
    var p = slot[].cols[MM_B_PARAMS]
    var family = Int(slot[].scalars[MM_S_FAMILY])
    var order: List[Int] = [0, 3, 6]
    var xg = _option_tail(call, _PREDICT_OPTIONS, 0, order)
    var x_address = 0
    var off_address = 0
    var exp_address = 0
    var n = 0
    var none_word = List[Float64](length=1, fill=0.0)
    var dummy = Int(none_word.unsafe_ptr())
    var has_offset = False
    var has_exposure = False
    var own = not xg.given and not call[].x.given()
    var wide = List[Float64]()
    if not xg.given and call[].x.given():
        # exog as the call's X (lane w833: the inspection functions and the scorers hand a prediction's rows so; they
        # were ignored, and the model's own rows answered), its offset and exposure absent
        var x = call[].x
        n = x.rows
        if x.cols != p:
            raise Error("ValueError: predict: exog has " + String(x.cols) + " columns for " + String(p)
                + " coefficients")
        if x.data < 0:
            # a hand-off slot: tested here, widened by the device read (mixedmodels/reads_device.mojo)
            if not member_handoff_finite(call[].route, member_word_view(x.data, n, p)):
                raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
            x_address = x.data
        else:
            wide = List[Float64](length=max(n * p, 1), fill=0.0)
            member_convert(x.data, x.dtype, x.stride, Int(wide.unsafe_ptr()), MEMBER_F64, n, p, False)
            x_address = Int(wide.unsafe_ptr())
            if not host_all_finite_f64(F64P(unsafe_from_address=x_address), n * p):
                raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
    elif own:
        var arr = _arrays(w, kind)
        var xa = arr[MM_A_EXOG]
        _mat(w, xa, who, "exog")
        if xa.cols != p:
            raise Error("ValueError: predict: exog has " + String(xa.cols) + " columns for " + String(p)
                + " coefficients")
        n = xa.rows
        x_address = Int(_ptr(w, xa))
        if kind == MM_KIND_GEE:
            var oa = arr[MM_A_OFFSET]
            if oa.given:
                _vec(w, oa, who, "offset")
                if oa.rows != n:
                    raise Error("ValueError: predict: offset has " + String(oa.rows) + " values for " + String(n)
                        + " rows")
                has_offset = True
                off_address = Int(_ptr(w, oa))
            var ea = arr[MM_A_EXPOSURE]
            if ea.given:
                _vec(w, ea, who, "exposure")
                if ea.rows != n:
                    raise Error("ValueError: predict: exposure has " + String(ea.rows) + " values for " + String(n)
                        + " rows")
                has_exposure = True
                exp_address = Int(_ptr(w, ea))
    else:
        var xp = F64P(unsafe_from_address=call[].params + 8 * xg.start)
        if not host_all_finite_f64(xp, xg.rows * xg.cols):
            raise Error("ValueError: predict: exog must be finite (NaN or infinity found)")
        if xg.cols != p:
            raise Error("ValueError: predict: exog has " + String(xg.cols) + " columns for " + String(p)
                + " coefficients")
        n = xg.rows
        x_address = Int(xp)
        var og = _option_tail(call, _PREDICT_OPTIONS, 3, order)
        if og.given:
            var op = F64P(unsafe_from_address=call[].params + 8 * og.start)
            if og.matrix and og.cols != 1:
                raise Error("ValueError: predict: offset must be one-dimensional")
            if not host_all_finite_f64(op, og.rows):
                raise Error("ValueError: predict: offset must be finite (NaN or infinity found)")
            if og.rows != n:
                raise Error("ValueError: predict: offset has " + String(og.rows) + " values for " + String(n)
                    + " rows")
            has_offset = True
            off_address = Int(op)
        var eg = _option_tail(call, _PREDICT_OPTIONS, 6, order)
        if eg.given:
            var ep = F64P(unsafe_from_address=call[].params + 8 * eg.start)
            if eg.matrix and eg.cols != 1:
                raise Error("ValueError: predict: exposure must be one-dimensional")
            if not host_all_finite_f64(ep, eg.rows):
                raise Error("ValueError: predict: exposure must be finite (NaN or infinity found)")
            if eg.rows != n:
                raise Error("ValueError: predict: exposure has " + String(eg.rows) + " values for " + String(n)
                    + " rows")
            has_exposure = True
            exp_address = Int(ep)
    var mu = List[Float64](length=n if n > 0 else 1, fill=0.0)
    var bad_word = List[Int](length=1, fill=0)
    var addresses = List[Int](length=PA_LEN, fill=0)
    addresses[PA_X] = x_address if x_address != 0 else dummy
    addresses[PA_OFFSET] = off_address if has_offset else dummy
    addresses[PA_EXPOSURE] = exp_address if has_exposure else dummy
    addresses[PA_PARAMS] = Int(slot[].blocks[MM_B_PARAMS].unsafe_ptr())
    addresses[PA_OUT] = Int(mu.unsafe_ptr())
    addresses[PA_BAD] = Int(bad_word.unsafe_ptr())
    var words = List[Int](length=PW_LEN, fill=0)
    words[PW_N] = n
    words[PW_P] = p
    words[PW_FAMILY] = family
    words[PW_HAS_OFFSET] = 1 if has_offset else 0
    words[PW_HAS_EXPOSURE] = 1 if has_exposure else 0
    var floats = List[Float64]()
    _ = entry_ref_call(call[].route.entry, MM_NATIVE_OP_PREDICT, addresses, words, floats)
    _ = len(none_word)  # read through its address above
    _ = len(wide)
    if bad_word[0] != 0:
        raise Error("ValueError: predict: exposure must be positive")
    mu.resize(n, 0.0)
    _set(slot, MM_B_PREDICT, mu^, 1, n)


def _query(slot: _SlotPtr, call: _CallPtr) raises:
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        raise Error("TypeError: a " + _kind_name(slot[].kind) + " member's predict is a query (conf_int 1, "
            + "cov_params 2, predict 3): Results.predict reads its rows from its keywords")
    var query = call[].block
    if query == MM_QUERY_CONF_INT:
        _conf_int(slot, call)
    elif query == MM_QUERY_COV_PARAMS:
        _fitted_check(slot)  # the RESULT is cov_params_default, read by its export right after this call
    elif query == MM_QUERY_PREDICT:
        _predict(slot, call)
    else:
        raise Error("member ABI: a " + _kind_name(slot[].kind) + " member has no query " + String(query))


# ---------------------------------------------------------------- the blocks


def _walk(kind: Int) -> List[Int]:
    """The fitted FAMILY blocks of a kind, in MEMBER_BLOCK_BY_INDEX order after SCALARS."""
    var common: List[Int] = [MM_B_PARAMS, MM_B_BSE, MM_B_TVALUES, MM_B_PVALUES, MM_B_COV, MM_B_FITTED, MM_B_RESID,
                             MM_B_GROUPS]
    if kind == MM_KIND_GEE:
        common.append(MM_B_COV_ROBUST)
        common.append(MM_B_COV_NAIVE)
        common.append(MM_B_COV_TYPE)
    else:
        common.append(MM_B_COV_RE)
        common.append(MM_B_RE)
        common.append(MM_B_THETA)
        if kind == MM_KIND_MIXEDLM:
            common.append(MM_B_METHOD)
    return common^


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one block; the slot owns the words until this state's next fit, call of the same query, or free."""
    _fitted_check(slot)
    var walk = _walk(slot[].kind)
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > len(walk):
            raise Error("member ABI: a " + _kind_name(slot[].kind) + " member has " + String(len(walk) + 1)
                + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + walk[block - 1]
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, MM_SCALAR_COUNT, MEMBER_F64)
    else:
        var k = block - MEMBER_BLOCK_FAMILY
        var known = False
        for i in range(len(walk)):  # small-loop(the kind's blocks)
            known = known or walk[i] == k
        if k == MM_B_CONF_INT or k == MM_B_PREDICT:
            known = True  # the last call's RESULT (an empty view before such a call)
        if k == MM_B_MODEL:
            # Results.model (decision (d), core/member_host_door.mojo `member_host_attribute_state`): word 0 the
            # member kind of the new state, then its NEW words (this model's own, the data included); one copy,
            # made only when read and kept until the state's next operation
            # (audit fix-trees-meta I) a lent array's elements put in the model's own words (`_owned_words`)
            var own = _owned_words(slot[].params, slot[].kind)
            var count = len(own)
            var made = List[Float64](length=count + 1, fill=Float64(slot[].kind))
            if count > 0:
                unsafe_memcpy(dest=F64P(unsafe_from_address=Int(made.unsafe_ptr()) + 8),
                              src=F64P(unsafe_from_address=Int(own.unsafe_ptr())), count=count)
            _ = len(own)  # read through its address above
            _set(slot, MM_B_MODEL, made^, 1, count + 1)
            known = True
        if not known or k < 0 or k >= MM_BLOCKS:
            raise Error("member ABI: a " + _kind_name(slot[].kind) + " member has no fitted block " + String(block))
        call[].dst = MemberMatrix(Int(slot[].blocks[k].unsafe_ptr()), slot[].rows[k], slot[].cols[k],
                                  slot[].dtypes[k])
    call[].block = block
    call[].out_cols = len(walk) + 1


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """THE STATE WALK read back (lane w19-core; core/member_walk.mojo): SCALARS first (a new fit: every block of the
    earlier one goes), then each FAMILY block of the kind's walk (`_walk`) by the name `_export` answered, in its own
    dtype (groups_: its labels' float64 / int64 words or TEXT bytes); MEMBER_IMPORT_DONE checks the coefficients'
    sizes against the scalars' k_fe and marks the state fitted. The model's data are its NEW words, which the load's
    construction gave it. A read only: no fit body runs. One copy per block."""
    var kind = slot[].kind
    var name = _kind_name(kind)
    var block = call[].block
    if block == MEMBER_BLOCK_SCALARS:
        var words = walk_take_scalars(call[].x, name, MM_SCALAR_COUNT)
        slot[].fitted = False
        _empty_blocks(slot[])
        slot[].scalars = words^
    else:
        if len(slot[].scalars) != MM_SCALAR_COUNT:
            raise Error("member ABI: the " + name + " state imports its scalars block first")
        var k = block - MEMBER_BLOCK_FAMILY
        var walk = _walk(kind)
        var known = False
        for i in range(len(walk)):  # small-loop(the kind's blocks)
            known = known or walk[i] == k
        if not known:
            raise Error("member ABI: a " + name + " member imports no fitted block " + String(block))
        slot[].blocks[k] = walk_take_words(call[].x, name, "fitted")
        slot[].rows[k] = call[].x.rows if call[].x.rows > 0 else 0
        slot[].cols[k] = call[].x.cols if call[].x.cols > 0 else 0
        slot[].dtypes[k] = call[].x.dtype & MEMBER_DTYPE_MASK
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var p = Int(slot[].scalars[MM_S_K_FE])
    if (p < 1 or slot[].rows[MM_B_PARAMS] * slot[].cols[MM_B_PARAMS] != p
            or slot[].rows[MM_B_COV] * slot[].cols[MM_B_COV] != p * p
            or slot[].rows[MM_B_BSE] * slot[].cols[MM_B_BSE] != p):
        raise Error("member ABI: a loaded " + name + " state needs its scalars and every fitted block of the walk "
            + "(params, bse and cov_params of k_fe = " + String(p) + ")")
    slot[].fitted = True


# ---------------------------------------------------------------- the entry


def _new(call: _CallPtr) raises:
    # the schema hooks' cov codes (mixedmodels/mixedmodels_schema.mojo) are gee.mojo's (AGENTS.md part 6: a comptime
    # assert lives in a function body)
    comptime assert MM_SCHEMA_COV_INDEPENDENCE == MM_COV_INDEPENDENCE, "the schema's cov codes are gee.mojo's"
    comptime assert MM_SCHEMA_COV_EXCHANGEABLE == MM_COV_EXCHANGEABLE, "the schema's cov codes are gee.mojo's"
    comptime assert MM_SCHEMA_COV_AR1 == MM_COV_AR1, "the schema's cov codes are gee.mojo's"
    if call[].param_count < 1 or not call[].params:
        raise Error("member ABI: a mixed-models member takes its NEW words (word 0 the kind)")
    var words = F64P(unsafe_from_address=call[].params)
    var kind = Int(words[unsafe_offset=MM_W_KIND])
    if kind < 0 or kind >= MM_KIND_COUNT or Float64(kind) != words[unsafe_offset=MM_W_KIND]:
        raise Error("member ABI: unknown mixed-models member kind " + String(words[unsafe_offset=MM_W_KIND]))
    if not mm_is_spec(kind) and call[].param_count < MM_HEAD:
        raise Error("member ABI: a " + _kind_name(kind) + " member takes at least " + String(MM_HEAD) + " NEW words")
    call[].state = _mint(words, call[].param_count, kind)


def _mixedmodels_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state == 0:
            return _CAPABILITIES
        var s = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
        if mm_is_spec(s[].kind):
            return 0
        if member_handoff_route(call[].route):
            return _CAPABILITIES | MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_X_QUERY  # (lane w833: `_predict`)
        return _CAPABILITIES
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # every output of this family is a RESULT (data-sized: the fit's p, n and groups), read by name after the call
        member_unsupported("a mixed-models member", operation)
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    var kind = slot[].kind
    if mm_is_spec(kind):
        # a specification is a value (passed as `family` / `cov_struct`), never fitted or called: Python's object
        # has no such method
        var what = String("fit") if operation == MEMBER_OP_FIT else String("this operation")
        raise Error("AttributeError: '" + _kind_name(kind) + "' object has no attribute '" + what + "'")
    if operation == MEMBER_OP_FIT:
        if call[].x.given() or call[].y.given() or call[].weights.given():
            raise Error("TypeError: " + _kind_name(kind) + ".fit() takes no data: the model's arrays are its "
                + "constructor's (endog, exog, groups, ...)")
        if call[].fit_output != 0:
            member_unsupported(_kind_name(kind), call[].fit_output)
        if kind == MM_KIND_GEE:
            _fit_gee(slot, call)
        else:
            _fit_mixed(slot, call, kind == MM_KIND_MIXEDGLM)
    elif operation == MEMBER_OP_PREDICT:
        _query(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_kind_name(kind), operation)
    return 0


def mixedmodels_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of family 48 MixedModels (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var handed = MemberHanded(_CallPtr(unsafe_from_address=address), operation, "MixedModels")
        var word = 0
        try:
            word = _mixedmodels_member(operation, address)
        finally:
            handed.close(_CallPtr(unsafe_from_address=address))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def mixedmodels_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's MixedModels member entry (one line in an image's module initialization, after its table:
    the Python images take it in the Python pass; the C library's route row names the entry at compile time)."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_MIXEDMODELS](mode, vendor, publisher, mixedmodels_member_v2)
