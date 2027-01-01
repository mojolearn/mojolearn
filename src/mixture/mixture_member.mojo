# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""GaussianMixture as a MEMBER (core/member_abi.mojo, MEMBER-ABI-V2.md).

One entry, `mixture_member_v2`, named by the member route rows of both
columns. It runs the
family's existing typed RUN (`GmmDriver`, core/mixture_native_api.mojo:
`gmm_fit`, the scoring entries) over the entry of the `DeviceRoute` it is
handed: `route.entry` is the image's `mixture_native_api_v1` entry,
`route.flags` that entry's capability word (`MIXTURE_CAP_*`, read once by the
caller's UNPACK). No other route slot is read, except by the option route
(`route.third` / `route.fourth`, below). No kernel is touched.

Kind 0 GaussianMixture, the default fit (covariance_type='full', n_init=1,
no warm start, no explicit weights/means/precisions starts). A
GaussianMixture whose options need the option-parity fit is admitted by
its Python UNPACK as the x_cluster family's kind 5 in plain mode
(x_cluster/xcluster_member.mojo, lane mf-clu6), the entry `_gmm_ext_fit` runs.
An init_params name other than 'kmeans' / 'random' travels as its bytes
and the entry refuses it by name, as for the class.
A clusterer, not a classifier: `y` is not read, `classes` is 0.

MEMBER_OP_NEW parameters, THE DOOR FORM (Float64 words, 6; the Python door,
bindings/member_xcluster_public_door.mojo `gmm_default_public_fit`): [0]
n_components, [1] max_iter, [2] tol, [3] reg_covar, [4] random_state as the
BITS of an int64 (`bitcast[DType.float64](Int64(seed))`, the estimator's own
integer reading), [5] init_params (0 'kmeans', 1 'random', -1 another name:
[6] its byte count, then its UTF-8 bytes packed from word 7). The entry
decodes the two option names by name; the state holds them as strings built
once at NEW.

THE SCHEMA FORM (lane P3-M-MIX, 2026-12-06; Float64 words, 18 + data: what
core/schema/mixture.json packs for a state made by name, the C library and
every adapter over it): [0]-[3] as above, [4] random_state's int64 bits (-1:
None, which the fit reads as seed 0, `_seed`'s rule, and `sample` reads as a
sampler's None, the same fixed seed: core/seed_none.mojo), [5] init_params (0 'kmeans', 1 'random',
2 'k-means++', 3 'random_from_data'), [6] covariance_type (0 'full', 1 'tied',
2 'diag', 3 'spherical'), [7] n_init, [8] warm_start (0/1), [9]-[11]
weights_init (given 0/1, rows, cols), [12]-[14] means_init, [15]-[17]
precisions_init, then the given starts' float32 values two per word in that
order (core/cluster_member_words.mojo, the schema's matrix_words pack). The
state keeps the starts end to end (`starts`), copied ONCE at NEW.

THE OPTION ROUTE (schema form only; `ext`): settings `_gmm_needs_ext` reads
(covariance_type != 'full', init_params 'k-means++' / 'random_from_data',
n_init != 1, warm_start, any start given) fit as the Python door fits them:
the x_cluster member's kind 5 in plain mode (ONE BODY:
`gmm_ext_public_fit` -> `_mixture_lent_fit`), a NEW kind-5 state per fit with
the 13 scalar words and the lent fit (MEMBER_SEEDS_LENT: the eight fit words,
the warm state or the starts as the auxiliary words), after the starts'
checks of `gmm_ext_fit_stage` in its order. The route then holds the BGMM
entry in `route.third` and the x_cluster member entry in `route.fourth` (the
C library's route row, core/member_route_rows_fam2d.mojo); a route without
them refuses the option route in words. The queries run on the held kind-5
state; bic / aic are `gmm_information` over its score (the Python door's
`_gmm_bic_aic`); the fitted blocks are views of its blocks (covariances_
and precisions_cholesky_ in the covariance type's shape); `sample` draws
from its blocks (weights, means and the fit's own full k x d x d precision
factors, the ones its predict and score read), through the same sample entry; an import is refused in words (the kind-5 blocks are not
the six of this member). warm_start: a refit of the same state starts from
the held state's warm words when X has its feature count (Python's key
(n_components, n_features, covariance_type); the other two cannot change on
a fitted state).

Views: X dense row-major host float32, BORROWED for the call (never copied:
the entry reads the caller's words, as the estimator's own door reads the
admitted array), admitted finite by the caller's UNPACK. No sample weights,
no column index, no device-home view: refused in words.

ROW INDEX AND SCOPE (lane vdf-scope-cluster2b, 2026-11-24): every op that
reads X takes a host int32 / int64 `row_index` over the whole X
(`MEMBER_CAN_ROW_INDEX`). On the GPU image (`MIXTURE_CAP_DEV_STORE`, its
store's transport entry in `route.second`) a call inside the caller's
resident scope with X's pin (`MEMBER_CAN_SCOPE`) keeps X in the scope's
cache on the image's store ONCE and takes the fold's rows on the device
(core/member_scope_rows.mojo); the fit and the scores then read that slot
(`GmmDriver.fit_store` / `score_store`). Without a scope or a pin, and on
the host images, the rows are gathered on the host cores. The same rows in
the same order either way: the same bits as a gathered block and as the
CPU column.

Outputs: predict writes component ids as int32 (rows x 1); predict_proba
float32 rows x n_components; score_samples float32 rows x 1 (the per-row
log-likelihood). `call.fit_output = MEMBER_OP_PREDICT` writes predict of the
fitted model for the training rows (fit_predict: in the fit's own crossing
where the image has `MIXTURE_CAP_FIT_PREDICT`, else a second entry call).
Score (lane mf-rows8c): `call.value` = the mean log-likelihood, the public
`score`'s own entry words (`_score_mean`). With `call.block` =
`MIXTURE_SCORE_WORDS` (lane typed-core-L4 wave 4h, family-local, default
off: no other caller sets it on a score) the entry's three words (score,
bic, aic) are also written into `call.dst`, a host float64 1 x 3 view: the
public `bic` / `aic` read words 1 and 2 of the same call. `call.block` =
`MIXTURE_BIC` / `MIXTURE_AIC` (lane P3-M-MIX: the schema's bic / aic queries,
one method each) sets `call.value` to word 1 / word 2 of the same entry call.
Sample (lane typed-core-L4 wave 5b): MEMBER_OP_PREDICT with `call.block` =
`MIXTURE_SAMPLE` (family-local, default off) draws n_samples rows into
`call.dst` and their components into `call.y` (`_sample`, the image's
MIXTURE_NATIVE_SAMPLE: the public GaussianMixture.sample). The door form
hands three words in `call.params` (n_samples, the seed's low and high 32
bits); the schema form (MEMBER_FIT_OPTIONS: the method's option word 0 is
n_samples; no words: n_samples 1) draws with the state's own random_state.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order:
0 `MEMBER_BLOCK_FAMILY` float32 1 x k, the weights;
1 `MEMBER_BLOCK_FAMILY + 1` float32 k x d, the means;
2 `MEMBER_BLOCK_FAMILY + 2` float32 k x (d*d), the covariances;
3 `MEMBER_BLOCK_FAMILY + 3` float32 k x (d*d), the precision Cholesky factors;
4 `MEMBER_BLOCK_FAMILY + 4` float32 1 x k, the log-determinants of the factors;
5 `MEMBER_BLOCK_SCALARS` float64 [n_iter, converged (0/1), lower_bound].
An import needs all six.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so an operation runs on its slot without the
store's lock (the lock covers mint, free and the handle lookup). Serial by
nature here: the store's bookkeeping.
"""
from core.abi.abi_reads import MEMBER_READS_FIT_LABELS
from std.memory import bitcast, unsafe_memcpy
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_HOME_DEVICE, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT,
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT,
    MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE_SAMPLES,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX,
    MEMBER_IMPORT_DONE, member_call_from_spans, member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import MEMBER_OP_SCORE, MEMBER_CAN_SCORE  # lane mf-rows8c: GaussianMixture.score
from core.cluster_member_words import member_words_byte_slots, member_words_take_text
from mixture.mixture_native_api import (
    GmmDriver, GmmFitRequest, GmmScoreRequest, MIXTURE_NATIVE_PREDICT, MIXTURE_NATIVE_PREDICT_PROBA,
    MIXTURE_NATIVE_SCORE_SAMPLES, MIXTURE_CAP_FIT_PREDICT, MIXTURE_NATIVE_SCORE_BIC_AIC,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from core.mixture_precisions import mixture_precisions  # w520-s2: precisions_
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT  # lane w1132: a fit's X in a slot
from core.abi.abi_residency import MEMBER_DEVICE_DST_CODES  # lane w1132b: a predict's components in one
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_slot
from core.prep_entry_table import xp_transport_call
from core.transport_abi import XP_DEV_ADOPT
from cluster.kmeans_variants_api import VARIANTS_CAP_FOLD_X, VARIANTS_CAP_RESIDENT  # (`_ext_route`)
from core.member_handed_dst import MemberHandedDst, MemberHandedSecond, member_second_there
from core.member_predict_dst import MemberLeft, member_call_at
from core.io.io_enter import MemberHanded
from core.io.io_core import MemberHandoff, member_handoff_input, member_handoff_route, member_word_view, member_x_word
from core.abi.abi_core import MEMBER_GIL_FREE
from mixture.mixture_native_api import MIXTURE_CAP_DEV_STORE
from core.member_scope_rows import MemberScopeRows, member_scope_rows, member_scope_rows_done
# lane P3-M-MIX: the schema form (bic / aic queries, sample's option word, the option route on the x_cluster member)
from core.abi.abi_core import MemberRef, member_call, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY
from core.abi.abi_nested import MEMBER_SEEDS_LENT
from core.cluster_member_words import member_words_f32_slots
from core.seed_none import seed_of_none, SEED_NONE_SAMPLER
from mixture.mixture_door_run import (
    MIX_GMM, mixture_rows_cover, mixture_weights_size, mixture_means_shape, mixture_precision_values,
    mixture_precisions_finite, mixture_values_finite, gmm_information,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _EST = "GaussianMixture"
comptime _BLOCKS = 6
# A score call's family-local word (`call.block`): write the entry's three words into call.dst (module docstring).
comptime MIXTURE_SCORE_WORDS = MEMBER_BLOCK_FAMILY + 5
# A predict call's family-local word (`call.block`, lane typed-core-L4 wave 5b; no export block takes it): draw
# samples instead (`_sample`; the public GaussianMixture.sample).
comptime MIXTURE_SAMPLE = MEMBER_BLOCK_FAMILY + 6
# A score call's family-local words (lane P3-M-MIX; core/schema/mixture.json queries 71 / 72): `call.value` is the
# bic / aic word of the same entry call (module docstring), one schema method each.
comptime MIXTURE_BIC = MEMBER_BLOCK_FAMILY + 7
comptime MIXTURE_AIC = MEMBER_BLOCK_FAMILY + 8
# w520-s2 (scikit-learn's precisions_): an export block by name only (never by index nor imported), the precision
# matrices made from the precision Cholesky factors (FAMILY + 3, either route) per covariance_type at each read
# (core/mixture_precisions.mojo `mixture_precisions`), in the factors' shape.
comptime MIXTURE_PRECISIONS = MEMBER_BLOCK_FAMILY + 9
# w520-s2-audit (scikit-learn's lower_bounds_): an export block by name only, float64 1 x n_iter_, each EM iteration's
# lower bound as the fit's loop computed it (the default route: `lower_bounds`, written by the entry through
# GmmFitRequest.bounds; the option route: its kind-5 state's block _XC_LOWER_BOUNDS). Lane w530-t11b: SAVED, the
# default route's walk index 6 (after the six blocks) when the fit kept it, and the option route's through the
# kind-5 state's own walk; a state loaded from a file saved before this lane holds none: AttributeError.
comptime MIXTURE_LOWER_BOUNDS = MEMBER_BLOCK_FAMILY + 10
# THE SCHEMA FORM's scalar words (module docstring); its starts' headers at 9, 12, 15.
comptime _SCHEMA_WORDS = 18
comptime _START_AT = 9
# The x_cluster member's kind 5 (x_cluster/xcluster_member.mojo module docstring: `_KIND_BGMM`, the 13 NEW words,
# the eight lent fit words, block `MEMBER_BLOCK_FAMILY + 8 + j` = the entry's f[j], the warm words FAMILY + 47, the
# scalars [lower_bound, n_iter, converged, ...]); the Python door names the same numbers
# (bindings/member_xcluster_public_door.mojo `_BGMM_BLOCK`, `_BGMM_WARM`).
comptime _XC_KIND_BGMM = 5
comptime _XC_BLOCK = MEMBER_BLOCK_FAMILY + 8
comptime _XC_WARM = MEMBER_BLOCK_FAMILY + 47
comptime _XC_LOWER_BOUNDS = MEMBER_BLOCK_FAMILY + 66  # x_cluster/xcluster_member.mojo _BLOCK_BGMM_LOWER_BOUNDS
comptime _SEED_LOW63 = 0x7FFFFFFFFFFFFFFF


struct MixtureMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var components: Int
    var max_iter: Int
    var tolerance: Float64
    var reg_covar: Float64
    var seed: Int
    var covariance_name: String
    var init_name: String
    var fitted: Bool
    var features: Int
    var weights: List[Float32]
    var means: List[Float32]
    var covariances: List[Float32]
    var precisions: List[Float32]
    var log_det: List[Float32]
    var scalars: List[Float64]
    # lane P3-M-MIX, THE SCHEMA FORM (module docstring); the door form leaves them at their defaults
    var seed_none: Bool          # random_state None (word 4 = -1): the fit's and `sample`'s fixed seed
    var init_code: Int           # 0 'kmeans', 1 'random', 2 'k-means++', 3 'random_from_data'
    var covariance_code: Int     # 0 'full', 1 'tied', 2 'diag', 3 'spherical'
    var n_init: Int
    var warm_start: Bool
    var ext: Bool                # THE OPTION ROUTE
    var starts: List[Float32]    # weights_init, means_init, precisions_init (the given ones) end to end
    var start_shape: List[Int]   # per start [given, rows, cols]
    var inner: Int               # the option route's fitted x_cluster kind-5 state (0: none)
    var precisions_full: List[Float32]  # w520-s2: precisions_ (MIXTURE_PRECISIONS), made per read
    var lower_bounds: List[Float64]  # w520-s2-audit: lower_bounds_ of the default route (MIXTURE_LOWER_BOUNDS)

    def __init__(out self):
        self.components = 0
        self.max_iter = 0
        self.tolerance = 0.0
        self.reg_covar = 0.0
        self.seed = 0
        self.covariance_name = String("full")
        self.init_name = String("kmeans")
        self.fitted = False
        self.features = 0
        self.weights = List[Float32]()
        self.means = List[Float32]()
        self.covariances = List[Float32]()
        self.precisions = List[Float32]()
        self.log_det = List[Float32]()
        self.scalars = List[Float64]()
        self.seed_none = False
        self.init_code = 0
        self.covariance_code = 0
        self.n_init = 1
        self.warm_start = False
        self.ext = False
        self.starts = List[Float32]()
        self.start_shape = List[Int]()
        self.inner = 0
        self.precisions_full = List[Float32]()
        self.lower_bounds = List[Float64]()

    def clear(mut self):
        self.fitted = False
        self.features = 0
        self.weights = List[Float32]()
        self.means = List[Float32]()
        self.covariances = List[Float32]()
        self.precisions = List[Float32]()
        self.log_det = List[Float32]()
        self.scalars = List[Float64]()
        self.lower_bounds = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# MixtureMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals; FREE's lists are freed after the unlock). V4: the store became MemberStoreTable[MixtureMemberSlot]
# (generation / live moved from the slot to the store's cell); name and version moved together.
# V3 (lane P3-M-MIX): the slot gained the schema form's fields (core/shared_slot.mojo: the name's V<n> and the
# version move together on any field change of the slot).
# V5 (w520-s2): the slot's `precisions_full` (precisions_) and `lower_bounds` (lower_bounds_).
comptime _STORE = MemberStore[MixtureMemberSlot, "MojolearnMixtureMemberStoreV5", 5, "GaussianMixture", _CHUNK, _INDEX_SPAN]
comptime _Slot = MutPointer[MixtureMemberSlot, MutUntrackedOrigin]
comptime _Call = MutPointer[MemberCall, MutUntrackedOrigin]
comptime _Words = MutPointer[Float64, MutUntrackedOrigin]


def _schema_form(words: _Words, count: Int) -> Bool:
    """THE SCHEMA FORM (module docstring): 18 or more words with an init_params code 0 .. 3 (the door form has six
    words, or a -1 code and a name's bytes)."""
    return count >= _SCHEMA_WORDS and words[unsafe_offset=5] >= 0.0


def _init_name(code: Int) -> String:
    """The init_params name of a schema-form code (core/schema/mixture.json spellings)."""
    if code == 1:
        return String("random")
    if code == 2:
        return String("k-means++")
    if code == 3:
        return String("random_from_data")
    return String("kmeans")


def _covariance_name(code: Int) -> String:
    """The covariance_type name of a code (core/schema/mixture.json spellings; the x_cluster member's word [2])."""
    if code == 1:
        return String("tied")
    if code == 2:
        return String("diag")
    if code == 3:
        return String("spherical")
    return String("full")


def _schema_words_count(words: _Words) -> Int:
    """The word count of a schema-form NEW: 18, plus each given start's float32 words two per word."""
    var want = _SCHEMA_WORDS
    for s in range(3):  # driver-loop: the three starts' headers
        var at = _START_AT + 3 * s
        if words[unsafe_offset=at] != 0.0:
            want += member_words_f32_slots(Int(words[unsafe_offset=at + 1]) * Int(words[unsafe_offset=at + 2]))
    return want


def _schema_starts(words: _Words, mut starts: List[Float32], mut shape: List[Int]):
    """The schema form's given starts end to end (one allocation, one copy each) and per start [given, rows, cols],
    read from the NEW words ONCE per NEW, BEFORE the store lock is taken (audit-p3-m-mix: the copy, k*d*d values for
    a full precisions_init, ran under the process-wide store lock that every other mixture state's lookup takes)."""
    var total = 0
    shape = List[Int](length=9, fill=0)
    for s in range(3):  # driver-loop: the three starts' headers
        var at = _START_AT + 3 * s
        if words[unsafe_offset=at] != 0.0:
            shape[3 * s] = 1
            shape[3 * s + 1] = Int(words[unsafe_offset=at + 1])
            shape[3 * s + 2] = Int(words[unsafe_offset=at + 2])
            total += Int(words[unsafe_offset=at + 1]) * Int(words[unsafe_offset=at + 2])
    starts = List[Float32](length=total, fill=0.0)
    var word = _SCHEMA_WORDS
    var put = 0
    for s in range(3):  # driver-loop: the given starts, in their order
        if shape[3 * s] == 0:
            continue
        var count = shape[3 * s + 1] * shape[3 * s + 2]
        if count > 0:
            # the float32 values two per word (core/cluster_member_words.mojo `member_words_append_f32`): their bytes
            unsafe_memcpy(dest=starts.unsafe_ptr().unsafe_offset(put),
                src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(words) + 8 * word), count=count)
        put += count
        word += member_words_f32_slots(count)


def _schema_settings(mut state: MixtureMemberSlot, words: _Words, mut starts: List[Float32], mut shape: List[Int]):
    """The schema form's settings into the new state (once per NEW, before it is minted): the codes, n_init,
    warm_start, the starts `_schema_starts` read (MOVED in by swap, no copy), and whether the option route fits it
    (the Python door's `_gmm_needs_ext`: covariance_type, init_params, n_init, warm_start, then any start)."""
    var code = Int(words[unsafe_offset=5])
    state.init_code = code
    state.init_name = _init_name(code)
    state.covariance_code = Int(words[unsafe_offset=6])
    state.covariance_name = _covariance_name(state.covariance_code)
    state.n_init = Int(words[unsafe_offset=7])
    state.warm_start = words[unsafe_offset=8] != 0.0
    var any_start = shape[0] != 0 or shape[3] != 0 or shape[6] != 0
    swap(state.starts, starts)
    swap(state.start_shape, shape)
    state.ext = (state.covariance_code != 0 or code == 2 or code == 3 or state.n_init != 1 or state.warm_start
                 or any_start)


def _mint(words: _Words, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock; a default state is clear, with no
    starts and no inner state)."""
    # THE SCHEMA FORM's starts are read before the lock (audit-p3-m-mix: `_schema_starts`); the door form: none
    var starts = List[Float32]()
    var start_shape = List[Int]()
    var schema_form = _schema_form(words, count)
    if schema_form:
        _schema_starts(words, starts, start_shape)
    var state = MixtureMemberSlot()
    state.components = Int(words[unsafe_offset=0])
    state.max_iter = Int(words[unsafe_offset=1])
    state.tolerance = words[unsafe_offset=2]
    state.reg_covar = words[unsafe_offset=3]
    state.seed = Int(bitcast[DType.int64](words[unsafe_offset=4]))
    if schema_form:
        # THE SCHEMA FORM (lane P3-M-MIX): random_state None is -1 (the fit's seed 0, `_seed`)
        if state.seed < 0:
            state.seed_none = True
            state.seed = 0
        _schema_settings(state, words, starts, start_shape)
    elif words[unsafe_offset=5] < 0.0:
        # A name outside the two the entry runs: its bytes (word 6 the
        # count), handed to the entry by name, which refuses it in its words.
        state.init_name = member_words_take_text(Int(words), 7, Int(words[unsafe_offset=6]))
    else:
        state.init_name = String("random") if words[unsafe_offset=5] != 0.0 else String("kmeans")
    return _STORE.mint(state^)


comptime _PREFIX = "mixture"


def _has_store(call: _Call) -> Bool:
    """The route is the GPU image's with its resident store (lane vdf-scope-cluster2b)."""
    return (call[].route.flags & MIXTURE_CAP_DEV_STORE) != 0 and call[].route.has_second


def _rows(call: _Call) raises -> MemberScopeRows:
    """The call's X (core/member_scope_rows.mojo): the whole host view, or the row index's rows (resident in the
    scope's store, or gathered on the host cores)."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: a GaussianMixture member reads no column index")
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a GaussianMixture member reads X as a dense host float32 view")
    return member_scope_rows(call[], _PREFIX, _has_store(call), _EST)


def _handed_rows(call: _Call) raises -> MemberScopeRows:
    """A FIT's rows in a caller's hand-off slot (`call.x` its word, `MemberHanded`; lane w1132): copied device to device into
    a slot of this family's store (XP_DEV_ADOPT), which the resident fit reads as a fold's and the fit's end frees
    (`member_scope_rows_done`). The entry tests the rows, as it tests a fold's. Before, they came home and went up again."""
    if call[].row_index.rows > 0 or call[].column_index.rows > 0 or not _has_store(call):
        raise Error("TypeError: a GaussianMixture member reads a hand-off X whole, on a GPU route with its store")
    var x = call[].x
    var taken = xp_transport_call(call[].route.second, XP_DEV_ADOPT, List[Int](), [fold_x_slot(x.data), x.rows * x.cols])
    return MemberScopeRows(taken, x.rows, x.cols, True, List[Float32]())


def _destination(call: _Call, rows: Int, cols: Int, dtype: Int, what: String) raises:
    if not call[].dst.dense_host(dtype):
        raise Error("TypeError: a GaussianMixture member writes " + what + " as a dense host "
            + (String("int32") if dtype == MEMBER_I32 else String("float32")) + " view")
    if call[].dst.rows != rows or call[].dst.cols != cols:
        raise Error("ValueError: " + what + " holds " + String(rows) + " x " + String(cols) + " values")


def _fit(slot: _Slot, call: _Call) raises:
    if call[].weights.rows > 0:
        raise Error("TypeError: GaussianMixture takes no sample_weight")
    if slot[].ext:
        _ext_fit(slot, call)  # THE OPTION ROUTE (lane P3-M-MIX; one bool read for every other state)
        return
    if call[].x.data < 0:
        _fit_taken(slot, call, _handed_rows(call))
    else:
        _fit_taken(slot, call, _rows(call))


def _fit_taken(slot: _Slot, call: _Call, x: MemberScopeRows) raises:
    """The fit on `x`, whose slot, where it is one, goes with the fit."""
    try:
        _fit_rows(slot, call, x)
    finally:
        member_scope_rows_done(call[], x)


def _fit_rows(slot: _Slot, call: _Call, x: MemberScopeRows) raises:
    var output = call[].fit_output
    var rows = x.rows
    var d = x.cols
    var k = slot[].components
    if output == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif output != 0:
        member_unsupported(_EST, output)
    slot[].clear()
    slot[].weights = List[Float32](length=k, fill=0.0)
    slot[].means = List[Float32](length=k * d, fill=0.0)
    slot[].covariances = List[Float32](length=k * d * d, fill=0.0)
    slot[].precisions = List[Float32](length=k * d * d, fill=0.0)
    slot[].log_det = List[Float32](length=k, fill=0.0)
    slot[].scalars = List[Float64](length=3, fill=0.0)
    # w520-s2-audit: lower_bounds_, max_iter words the entry fills for the iterations it runs (once per fit)
    slot[].lower_bounds = List[Float64](length=max(slot[].max_iter, 1), fill=0.0)
    var fused = output == MEMBER_OP_PREDICT and (call[].route.flags & MIXTURE_CAP_FIT_PREDICT) != 0
    var request = GmmFitRequest(x.source, Int(slot[].weights.unsafe_ptr()), Int(slot[].means.unsafe_ptr()),
        Int(slot[].covariances.unsafe_ptr()), Int(slot[].precisions.unsafe_ptr()),
        Int(slot[].log_det.unsafe_ptr()), Int(slot[].scalars.unsafe_ptr()), call[].dst.data if fused else 0,
        Int(slot[].covariance_name.as_c_string_span().ptr()),
        Int(slot[].init_name.as_c_string_span().ptr()), rows, d, k, slot[].max_iter, slot[].seed,
        slot[].tolerance, slot[].reg_covar, Int(slot[].lower_bounds.unsafe_ptr()))
    var driver = GmmDriver(call[].route.entry.call)
    var n_iter = driver.fit_store(request) if x.resident else driver.fit(request)
    # The entry's scalars word 0 is the caller's to fill: n_iter_ is its result.
    slot[].scalars[0] = Float64(n_iter)
    slot[].lower_bounds.resize(max(n_iter, 0), 0.0)  # the iterations run (w520-s2-audit)
    slot[].features = d
    slot[].fitted = True
    if output == MEMBER_OP_PREDICT and not fused:
        _score_rows(slot, call, x, MIXTURE_NATIVE_PREDICT)


def _score(slot: _Slot, call: _Call, operation: Int) raises:
    if not slot[].fitted:
        raise Error("RuntimeError: " + String(_EST) + ": call fit before predict")
    var x = _rows(call)
    try:
        _score_rows(slot, call, x, operation)
    finally:
        member_scope_rows_done(call[], x)


def _score_rows(slot: _Slot, call: _Call, x: MemberScopeRows, operation: Int) raises:
    var rows = x.rows
    var d = slot[].features
    if x.cols != d:
        raise Error(String(_EST) + ": X has " + String(x.cols) + " features, the fit had " + String(d))
    if operation == MIXTURE_NATIVE_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif operation == MIXTURE_NATIVE_PREDICT_PROBA:
        _destination(call, rows, slot[].components, MEMBER_F32, "the probability buffer")
    else:
        _destination(call, rows, 1, MEMBER_F32, "the log-likelihood buffer")
    var source = x.source
    var sent = MemberLeft(MemberHandoff())
    if call[].dst.data < 0 and not x.resident and source > 0:
        # host rows and a hand-off dst: the resident form writes the slot, so the rows go up into a slot of this call (the
        # one upload the host form makes); audit w1041a
        sent = MemberLeft(member_handoff_input(call[].route, source, rows, d))
        source = member_x_word(sent.slot.view())
    # ORDER MATCHES bindings/_mojolearn_mixture.mojo::_rebuild_model.
    var request = GmmScoreRequest(Int(slot[].weights.unsafe_ptr()), Int(slot[].means.unsafe_ptr()),
        Int(slot[].covariances.unsafe_ptr()), Int(slot[].precisions.unsafe_ptr()),
        Int(slot[].log_det.unsafe_ptr()), source, call[].dst.data, slot[].components, d,
        Int(slot[].scalars[0]), slot[].scalars[1] != 0.0, rows, slot[].scalars[2])
    if x.resident or source < 0:  # (a negative source: a hand-off slot's word, lane w833)
        GmmDriver(call[].route.entry.call).score_store(operation, request)
    else:
        GmmDriver(call[].route.entry.call).score(operation, request)
    _ = sent.slot.given()  # the rows are read up to here


def _sample_outputs(slot: _Slot, call: _Call):
    """OUTPUTS of THE SCHEMA FORM of sample(n_samples) (lane GENFIX3, AUDIT-W2-CORE "MEMBERS": core/member_host_door.mojo
    `member_host_call_result` asks it with the query and the option words): float32 `call.dst.rows` n_samples x
    out_cols features (the components, the method's second output, n_samples x 1 by its schema rank), n_samples read
    as `_sample` reads it (option word 0, else 1). A call `_sample` refuses (unfitted, n_samples < 1) is answered
    1 x 1: it refuses before it writes. One word read, once per sizing call."""
    call[].classes = 0
    call[].out_dtype = MEMBER_F32
    call[].dst.rows = 1
    call[].out_cols = 1
    if not slot[].fitted:
        return
    var n = 1
    if call[].param_count >= 1 and call[].params:
        n = Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
    if n >= 1:
        call[].dst.rows = n
        call[].out_cols = slot[].features
        if member_handoff_route(call[].route):
            member_second_there(call)  # (both outputs in slots of a caller that keeps them there)


def _sample(slot: _Slot, call: _Call) raises:
    """`GaussianMixture.sample(n_samples)` (lane typed-core-L4 wave 5b; MEMBER_OP_PREDICT with `call.block` =
    MIXTURE_SAMPLE, family-local, default off): the image's MIXTURE_NATIVE_SAMPLE over the state's fitted words
    (the body each binding's deleted Python `gmm_sample` entry ran, the same words: core/mixture_native_api.mojo).
    `call.params`: three words, n_samples and random_state's low and high 32 bits; `call.dst` X out (max(n, 1) x
    features float32) and `call.y` the components (max(n, 1) x 1 int32): never a zero-length buffer, as the
    public door allocated them. X is not read.
    THE SCHEMA FORM (lane P3-M-MIX; the C library's `sample`, core/schema/mixture.json query 70): `call.flags`
    MEMBER_FIT_OPTIONS with the method's option word 0 = n_samples, or no words (n_samples 1, its default); the seed
    is the state's random_state (None: the fixed seed, core/seed_none.mojo SEED_NONE_SAMPLER), after the
    fitted check and [n_samples' type: the schema's call stage]; `call.dst` n_samples x features and `call.y`
    n_samples x 1 (the caller sizes them from n_samples); n_samples < 1 meets the entry's own refusal (drawn into one
    held row, as the door draws into max(n, 1) rows). The Python door switches to this form in the Python pass."""
    var schema_form = (call[].flags & MEMBER_FIT_OPTIONS) != 0 or call[].param_count == 0
    if not slot[].fitted:
        if schema_form:
            raise Error(MIX_GMM + "call fit before sample")  # the door's words (gmm_default_public_sample)
        raise Error("RuntimeError: " + String(_EST) + ": call fit before sample")
    var n = 1
    var seed = UInt64(0)
    if schema_form:
        if call[].param_count >= 1 and call[].params:
            n = Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
        if slot[].seed_none:
            # a sampler's None (core/seed_none.mojo SEED_NONE_SAMPLER, as KernelDensity.sample): the fixed seed, the
            # same draws at every call (scikit-learn's global generator gives new ones)
            seed = seed_of_none(SEED_NONE_SAMPLER, "GaussianMixture.sample")
        else:
            seed = UInt64(slot[].seed)
    else:
        if call[].param_count != 3 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture sample takes three words (n_samples, random_state's low and"
                + " high 32 bits)")
        var words = _Words(unsafe_from_address=call[].params)
        n = Int(words[unsafe_offset=0])
        seed = (UInt64(Int(words[unsafe_offset=2])) << 32) | UInt64(Int(words[unsafe_offset=1]))
    var d = slot[].features
    var k = slot[].components
    # The model words the sample entry reads (weights, means, precision factors; covariances and log_det ride in its
    # word layout unread). THE OPTION ROUTE: views of the held kind-5 state's blocks, weights f[0], means f[1] and
    # the fit's own full k x d x d precision factors f[3], the factors its predict and score read (the covariance
    # type's shape f[14] is a view of them for precisions_cholesky_), so the draws are those of a full model with
    # the same parameters on every image, with no copy and no second layout.
    var weights_at = Int(slot[].weights.unsafe_ptr())
    var means_at = Int(slot[].means.unsafe_ptr())
    var precisions_at = Int(slot[].precisions.unsafe_ptr())
    var log_det_at = Int(slot[].log_det.unsafe_ptr())
    if slot[].ext:
        var member = _ext_member(call)
        var held = slot[].inner
        var w = _inner_export(member, call, held, _XC_BLOCK)
        var m = _inner_export(member, call, held, _XC_BLOCK + 1)
        var p = _inner_export(member, call, held, _XC_BLOCK + 3)
        var ld = _inner_export(member, call, held, _XC_BLOCK + 12)
        if (w.rows * w.cols != k or m.rows * m.cols != k * d or p.rows * p.cols != k * d * d
                or ld.rows * ld.cols != k):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GaussianMixture option route's fitted blocks do not hold " + String(k)
                + " components of " + String(d) + " features")
        weights_at = w.data
        means_at = m.data
        precisions_at = p.data
        log_det_at = ld.data
    if schema_form and n < 1:
        # the entry's refusal of n_samples (mixture/checks/sample.mojo `gmm_sample_components`), reached as the door
        # reaches it: a draw into one held row (never a zero-length buffer)
        var held_x = List[Float32](length=max(d, 1), fill=0.0)
        var held_y = List[Int32](length=1, fill=0)
        var refused = GmmScoreRequest(weights_at, means_at, Int(slot[].covariances.unsafe_ptr()), precisions_at,
            log_det_at, 0, Int(held_x.unsafe_ptr()), k, d,
            Int(slot[].scalars[0]), slot[].scalars[1] != 0.0, n, slot[].scalars[2])
        GmmDriver(call[].route.entry.call).sample(refused, Int(held_y.unsafe_ptr()), seed)
        _ = len(held_x)  # written through their addresses by the entry above
        _ = len(held_y)
        raise Error("RuntimeError: mojolearn core: the GaussianMixture sample entry accepted n_samples=" + String(n))
    var rows = max(n, 1)
    _destination(call, rows, d, MEMBER_F32, "the sample buffer")
    var second = MemberHandedSecond(call)  # (the components in an int32 slot, where the rows are in one; else nothing)
    try:
        if not call[].y.dense_host(MEMBER_I32) or call[].y.rows != rows or call[].y.cols != 1 or (
                (call[].y.data < 0) != (call[].dst.data < 0)):
            raise Error("ValueError: the component buffer holds " + String(rows) + " x 1 int32 values")
        # ORDER MATCHES bindings/_mojolearn_mixture.mojo::_rebuild_model (the sample entry's model prefix).
        var request = GmmScoreRequest(weights_at, means_at, Int(slot[].covariances.unsafe_ptr()), precisions_at,
            log_det_at, 0, call[].dst.data, k, d,
            Int(slot[].scalars[0]), slot[].scalars[1] != 0.0, n, slot[].scalars[2])
        GmmDriver(call[].route.entry.call).sample(request, call[].y.data, seed)
    finally:
        second.close(call)


def _score_mean(slot: _Slot, call: _Call) raises:
    """MEMBER_OP_SCORE (lane mf-rows8c, 2026-11-23): `GaussianMixture.score(X)`, the mean log-likelihood of
    the call's X, into `call.value`. ONE BODY with the public call: the scoring entry's
    MIXTURE_NATIVE_SCORE_BIC_AIC words (score, bic, aic) over the same fitted words, word 0, as
    bindings/mixture_public_native_pack.mojo `_gmm_bic_aic` reads them for `score`. `y` is not read
    (scikit-learn's `score(X, y=None)`); no sample weights (the class's score takes none). A search with
    scoring=None scores each unit by it (core/msel_search_run.mojo `_member_score`)."""
    if not slot[].fitted:
        raise Error("RuntimeError: " + String(_EST) + ": call fit before score")
    if call[].weights.rows > 0:
        raise Error("TypeError: GaussianMixture.score takes no sample_weight")
    var x = _rows(call)
    try:
        _score_mean_rows(slot, call, x)
    finally:
        member_scope_rows_done(call[], x)


def _score_mean_rows(slot: _Slot, call: _Call, x: MemberScopeRows) raises:
    var rows = x.rows
    var d = slot[].features
    if x.cols != d:
        raise Error(String(_EST) + ": X has " + String(x.cols) + " features, the fit had " + String(d))
    var all_words = call[].block == MIXTURE_SCORE_WORDS
    if all_words and (not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows * call[].dst.cols != 3):
        raise Error("TypeError: a GaussianMixture member writes the score words (score, bic, aic) as a dense"
            + " host float64 1 x 3 view")
    var words = List[Float64](length=3, fill=0.0)
    # ORDER MATCHES bindings/_mojolearn_mixture.mojo::_rebuild_model (as `_score`).
    var request = GmmScoreRequest(Int(slot[].weights.unsafe_ptr()), Int(slot[].means.unsafe_ptr()),
        Int(slot[].covariances.unsafe_ptr()), Int(slot[].precisions.unsafe_ptr()),
        Int(slot[].log_det.unsafe_ptr()), x.source, Int(words.unsafe_ptr()), slot[].components, d,
        Int(slot[].scalars[0]), slot[].scalars[1] != 0.0, rows, slot[].scalars[2])
    if x.resident or x.source < 0:  # (a negative source: a hand-off slot's word, lane w833)
        GmmDriver(call[].route.entry.call).score_store(MIXTURE_NATIVE_SCORE_BIC_AIC, request)
    else:
        GmmDriver(call[].route.entry.call).score(MIXTURE_NATIVE_SCORE_BIC_AIC, request)
    call[].value = words[0]
    # bic / aic as one method each (lane P3-M-MIX): word 1 / word 2 of the same entry call, as the Python door's
    # `_gmm_bic_aic` reads them
    if call[].block == MIXTURE_BIC:
        call[].value = words[1]
    elif call[].block == MIXTURE_AIC:
        call[].value = words[2]
    if all_words:
        var dst = _Words(unsafe_from_address=call[].dst.data)
        for i in range(3):  # driver-loop: the entry's three score words
            dst[unsafe_offset=i] = words[i]
    _ = len(words)  # written through its address by the entry above


# ------------------------------------------------------------------ THE OPTION ROUTE (lane P3-M-MIX)
def _ext_member(call: _Call) -> MemberRef:
    """The x_cluster member entry the option route runs (`route.fourth`; its BGMM entry is `route.third`): both columns'
    route rows fill both (cluster/member_route_rows_fam2x.mojo). Once per option-route operation."""
    return MemberRef(call[].route.fourth, 0)


def _ext_route(call: _Call) -> DeviceRoute:
    """The route of an inner call of the option route's kind-5 state. That member tells from its route's flags whether its
    entries read a slot (x_cluster/xcluster_member.mojo `_fold_ready`); this family's flags are the GMM entry's, which said
    no, so a hand-off X came home at every option-route query (lane w1132). The device BGMM entry reads THE FOLD X WORD in
    every mode, so a GPU route says so; a CPU route is handed on as it is. Once per inner fit or query."""
    var route = call[].route
    if member_handoff_route(route):
        route.flags |= VARIANTS_CAP_FOLD_X | VARIANTS_CAP_RESIDENT
    return route


def _host_rows(call: _Call) raises -> MemberScopeRows:
    """The call's X as host rows, or as the caller's hand-off slot's word (the option route's kind 5 reads the borrowed host X, as the Python door hands it):
    `_rows`'s refusals, a row index gathered on the host cores, never the resident store."""
    if call[].column_index.rows > 0:
        raise Error("TypeError: a GaussianMixture member reads no column index")
    if call[].x.home == MEMBER_HOME_DEVICE:
        raise Error("TypeError: a GaussianMixture member reads X as a dense host float32 view")
    return member_scope_rows(call[], _PREFIX, False, _EST)


def _inner_export(member: MemberRef, call: _Call, state: Int, block: Int) raises -> MemberMatrix:
    """A view of block `block` of the kind-5 `state` (its words, valid until its next fit or free)."""
    var export = MemberCall(call[].route, state)
    export.block = block
    _ = member_call(member, MEMBER_OP_EXPORT, export)
    return export.dst


def _inner_free(slot: _Slot, call: _Call) raises:
    """Free the slot's kind-5 state, if it holds one (a refit's previous state, FREE)."""
    var inner = slot[].inner
    if inner == 0:
        return
    slot[].inner = 0
    var free = MemberCall(call[].route, inner)
    _ = member_call(_ext_member(call), MEMBER_OP_FREE, free)


def _ext_fit(slot: _Slot, call: _Call) raises:
    """`GaussianMixture.fit` on THE OPTION ROUTE (module docstring): the Python door's `gmm_ext_public_fit` after
    its UNPACK's settings, on the x_cluster member's kind 5 (ONE BODY). The schema's stages ran covariance_type,
    init_params, X, n_components against the rows and the scalars; here, in `gmm_ext_fit_stage`'s order after X: the
    rows cover (again, as the door does), the warm state or the three starts against k and d, then NEW + the lent
    FIT. fit_predict: the fit, then predict over the same rows, as the door's `fit(X).predict(X)`."""
    var member = _ext_member(call)
    var output = call[].fit_output
    if output != 0 and output != MEMBER_OP_PREDICT:
        member_unsupported(_EST, output)
    var x = _host_rows(call)
    try:
        _ext_fit_rows(slot, call, member, x)
    finally:
        member_scope_rows_done(call[], x)


def _ext_new(slot: _Slot, call: _Call, member: MemberRef) raises -> Int:
    """A fresh kind-5 state of the x_cluster member with this slot's settings: the 13 scalar words of
    `_mixture_lent_fit` (bindings/member_xcluster_public_door.mojo): plain mode, the priors -1, random_state by
    `_seed` (None 0, the low 63 bits). Once per option-route fit or RESTORE (lane SFIX-RESTORE: moved out of
    `_ext_fit_rows` unchanged, so the restore makes the same state)."""
    var k = slot[].components
    var ct = slot[].covariance_code
    var new_words: List[Float64] = [Float64(_XC_KIND_BGMM), Float64(k), Float64(ct), Float64(slot[].init_code), 0.0,
        -1.0, -1.0, -1.0, slot[].reg_covar, slot[].tolerance, Float64(slot[].max_iter), Float64(slot[].n_init),
        bitcast[DType.float64](Int64(slot[].seed & _SEED_LOW63))]
    var made = MemberCall(call[].route)
    made.params = Int(new_words.unsafe_ptr())
    made.param_count = len(new_words)
    _ = member_call(member, MEMBER_OP_NEW, made)
    _ = len(new_words)  # read by NEW through the address above
    return made.state


def _ext_walk_export(slot: _Slot, call: _Call) raises:
    """THE OPTION ROUTE's SAVE walk (lane SFIX-RESTORE): the held kind-5 state's own walk by index (its mixture
    blocks, scalars and labels: the words its scoring reads), answered as this member's; `_ext_walk_import` gives
    them back to a fresh kind-5 state. Before, the walk exported the five public views and the import refused every
    block, so no option-route GaussianMixture could be saved, pickled or cloned through the walk."""
    var walk = MemberCall(call[].route, slot[].inner)
    walk.block = call[].block
    walk.flags = MEMBER_BLOCK_BY_INDEX
    _ = member_call(_ext_member(call), MEMBER_OP_EXPORT, walk)
    call[].dst = walk.dst
    call[].block = walk.block
    call[].out_cols = walk.out_cols


def _ext_walk_import(slot: _Slot, call: _Call) raises:
    """One block of `_ext_walk_export`'s walk into this slot's kind-5 state (a fresh one at the first block of a
    RESTORE); MEMBER_IMPORT_DONE completes it there, then this slot's [n_iter, converged, lower_bound] and feature
    count are read back from it as `_ext_fit_rows` reads them after a fit. Once per RESTORE block."""
    var member = _ext_member(call)
    if slot[].fitted or slot[].inner == 0:
        _inner_free(slot, call)
        slot[].clear()
        slot[].inner = _ext_new(slot, call, member)
    var given = MemberCall(call[].route, slot[].inner)
    given.block = call[].block
    given.flags = call[].flags & MEMBER_IMPORT_DONE
    given.classes = call[].classes
    given.x = call[].x
    _ = member_call(member, MEMBER_OP_IMPORT, given)
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var s = _Words(unsafe_from_address=_inner_export(member, call, slot[].inner, MEMBER_BLOCK_SCALARS).data)
    var scalars = List[Float64](length=3, fill=0.0)
    scalars[0] = Float64(Int(s[unsafe_offset=1]))
    scalars[1] = 1.0 if s[unsafe_offset=2] != 0.0 else 0.0
    scalars[2] = s[unsafe_offset=0]
    slot[].scalars = scalars^
    slot[].features = _inner_export(member, call, slot[].inner, _XC_BLOCK + 1).cols
    slot[].fitted = True


def _ext_fit_rows(slot: _Slot, call: _Call, member: MemberRef, x: MemberScopeRows) raises:
    var rows = x.rows
    var d = x.cols
    var k = slot[].components
    var ct = slot[].covariance_code
    if call[].fit_output == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    mixture_rows_cover(k, rows)
    # the warm state: warm_start with a previous option-route fit of the same key (n_components and covariance_type
    # are this state's own; n_features is X's), as the door compares `_ext`'s key
    var warm = slot[].warm_start and slot[].inner != 0 and slot[].fitted and slot[].features == d
    var aux = 0
    var aux_count = 0
    var lower = 0.0
    var flag_w = 0
    var flag_m = 0
    var flag_p = 0
    if warm:
        # the previous state's warm words, lent as they are (that state is freed only after this fit)
        var view = _inner_export(member, call, slot[].inner, _XC_WARM)
        aux = view.data
        aux_count = view.rows * view.cols
        lower = slot[].scalars[2]  # its lower_bound_, as the door reads `lower_bound_`
    else:
        # the starts in the door's order and words: weights (size), means (finite, then shape), precisions (size by
        # the covariance type, then finite)
        var base = Int(slot[].starts.unsafe_ptr())
        var at = 0
        if slot[].start_shape[0] != 0:
            var size = slot[].start_shape[1] * slot[].start_shape[2]
            mixture_weights_size(size, k)
            flag_w = 1
            at += size
        if slot[].start_shape[3] != 0:
            var m_rows = slot[].start_shape[4]
            var m_cols = slot[].start_shape[5]
            mixture_values_finite(base + 4 * at, m_rows * m_cols, "means_init")
            mixture_means_shape(m_rows, m_cols, k, d)
            flag_m = 1
            at += m_rows * m_cols
        if slot[].start_shape[6] != 0:
            var size = slot[].start_shape[7] * slot[].start_shape[8]
            var want = mixture_precision_values(ct, k, d)
            if size != want:
                raise Error("The parameter '" + _covariance_name(ct) + " precision' has " + String(size)
                    + " values, expected " + String(want))
            mixture_precisions_finite(base + 4 * at, size)
            flag_p = ct + 1
        if len(slot[].starts) > 0:
            aux = base
            aux_count = len(slot[].starts)
    var fresh = _ext_new(slot, call, member)
    var fit_words: List[Float64] = [0.0, 0.0, 1.0 if warm else 0.0, lower, 1.0, Float64(flag_w), Float64(flag_m),
        Float64(flag_p)]
    var scalars = List[Float64](length=3, fill=0.0)
    try:
        var fit = MemberCall(_ext_route(call), fresh)
        fit.x = member_word_view(x.source, rows, d)  # host rows, or the caller's hand-off slot (lane w1132)
        if aux_count > 0:
            fit.y = MemberMatrix(aux, 1, aux_count)
        fit.params = Int(fit_words.unsafe_ptr())
        fit.param_count = len(fit_words)
        fit.flags = MEMBER_SEEDS_LENT
        _ = member_call(member, MEMBER_OP_FIT, fit)
        # the kind-5 scalars [lower_bound, n_iter, converged, ...] as this member's [n_iter, converged, lower_bound]
        # (the door's n_iter_ = Int(s[1]), converged_ = s[2] != 0, lower_bound_ = s[0])
        var s = _Words(unsafe_from_address=_inner_export(member, call, fresh, MEMBER_BLOCK_SCALARS).data)
        scalars[0] = Float64(Int(s[unsafe_offset=1]))
        scalars[1] = 1.0 if s[unsafe_offset=2] != 0.0 else 0.0
        scalars[2] = s[unsafe_offset=0]
    except error:
        var free = MemberCall(call[].route, fresh)
        try:
            _ = member_call(member, MEMBER_OP_FREE, free)
        except:
            pass  # best effort: the fit's refusal is raised
        raise error^
    _ = len(fit_words)  # read by the fit through the address above
    # the previous state (whose warm words the fit read) goes now; a refused fit kept it, as the door keeps `_ext`
    _inner_free(slot, call)
    slot[].clear()
    slot[].inner = fresh
    slot[].scalars = scalars^
    slot[].features = d
    slot[].fitted = True
    if call[].fit_output == MEMBER_OP_PREDICT:
        _ = _ext_query(slot, call, member, x, MEMBER_OP_PREDICT)


def _ext_query(slot: _Slot, call: _Call, member: MemberRef, x: MemberScopeRows, operation: Int) raises -> Float64:
    """One query of the held kind-5 state over host rows `x` into the caller's dst (checked here in this member's
    words, as the default route checks it); returns the member's value (SCORE: the mean log-likelihood)."""
    var rows = x.rows
    var d = slot[].features
    if x.cols != d:
        raise Error(String(_EST) + ": X has " + String(x.cols) + " features, the fit had " + String(d))
    if operation == MEMBER_OP_PREDICT:
        _destination(call, rows, 1, MEMBER_I32, "the label buffer")
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _destination(call, rows, slot[].components, MEMBER_F32, "the probability buffer")
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        _destination(call, rows, 1, MEMBER_F32, "the log-likelihood buffer")
    var query = MemberCall(_ext_route(call), slot[].inner)
    query.x = member_word_view(x.source, rows, d)  # host rows, or the caller's hand-off slot (lane w833)
    if operation != MEMBER_OP_SCORE:
        query.dst = call[].dst  # host words, or a hand-off slot's word, which that member's entry writes
    _ = member_call(member, operation, query)
    call[].crossed += query.crossed
    return query.value


def _ext_call(slot: _Slot, call: _Call, operation: Int) raises:
    """predict, predict_proba, score_samples and score (with bic / aic: `call.block`) of an option-route state: the
    Python door's `gmm_ext_public_query` / `gmm_ext_public_score`, bic and aic as `_gmm_bic_aic` computes them
    (mixture/mixture_door_run.mojo `gmm_information` over the mean log-likelihood, X's rows, k, d and the covariance
    type)."""
    if not slot[].fitted:
        raise Error("RuntimeError: " + String(_EST) + ": call fit before " + _operation_name(operation))
    var member = _ext_member(call)
    if operation == MEMBER_OP_SCORE and call[].weights.rows > 0:
        raise Error("TypeError: GaussianMixture.score takes no sample_weight")
    var x = _host_rows(call)
    try:
        var value = _ext_query(slot, call, member, x, operation)
        if operation == MEMBER_OP_SCORE:
            var block = call[].block
            call[].value = value
            if block == MIXTURE_BIC or block == MIXTURE_AIC or block == MIXTURE_SCORE_WORDS:
                var words = gmm_information(value, x.rows, slot[].components, slot[].features,
                                            slot[].covariance_code)
                if block == MIXTURE_BIC:
                    call[].value = words[1]
                elif block == MIXTURE_AIC:
                    call[].value = words[2]
                else:
                    if not call[].dst.dense_host(MEMBER_F64) or call[].dst.rows * call[].dst.cols != 3:
                        raise Error("TypeError: a GaussianMixture member writes the score words (score, bic, aic) as"
                            + " a dense host float64 1 x 3 view")
                    var dst = _Words(unsafe_from_address=call[].dst.data)
                    for i in range(3):  # driver-loop: the three score words
                        dst[unsafe_offset=i] = words[i]
    finally:
        member_scope_rows_done(call[], x)


def _operation_name(operation: Int) -> String:
    """The public method of a query operation, for the not-fitted words."""
    if operation == MEMBER_OP_PREDICT_PROBA:
        return String("predict_proba")
    if operation == MEMBER_OP_SCORE_SAMPLES:
        return String("score_samples")
    if operation == MEMBER_OP_SCORE:
        return String("score")
    return String("predict")


def _ext_export(slot: _Slot, call: _Call, block: Int) raises:
    """A fitted block of an option-route state: a view of the kind-5 state's block (the Python door's attribute
    views, `_gmm_ext_pack_views`): weights f[0] 1 x k, means f[1] k x d, covariances f[13] and precision factors
    f[14] in the covariance type's shape (full k x d*d, tied d x d, diag k x d, spherical 1 x k), log_det_chol f[12]
    1 x k; the scalars are this slot's own [n_iter, converged, lower_bound]."""
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
        return
    var inner_block = -1
    if block == MEMBER_BLOCK_FAMILY:
        inner_block = _XC_BLOCK
    elif block == MEMBER_BLOCK_FAMILY + 1:
        inner_block = _XC_BLOCK + 1
    elif block == MEMBER_BLOCK_FAMILY + 2:
        inner_block = _XC_BLOCK + 13
    elif block == MEMBER_BLOCK_FAMILY + 3:
        inner_block = _XC_BLOCK + 14
    elif block == MEMBER_BLOCK_FAMILY + 4:
        inner_block = _XC_BLOCK + 12
    elif block == MEMBER_BLOCK_FAMILY + 5 and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # rt4r2-walk (2026-12-08): by name only, the kind-5 state's log constants f[8], which this route's queries
        # read (core/schema/mixture.json log_constants_, hashed by digest_)
        inner_block = _XC_BLOCK + 8
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member has no fitted block " + String(block))
    var view = _inner_export(_ext_member(call), call, slot[].inner, inner_block)
    if block == MEMBER_BLOCK_FAMILY + 2 or block == MEMBER_BLOCK_FAMILY + 3:
        var k = slot[].components
        var d = slot[].features
        var ct = slot[].covariance_code
        var rows = k if (ct == 0 or ct == 2) else (d if ct == 1 else 1)
        var cols = d * d if ct == 0 else (d if (ct == 1 or ct == 2) else k)
        if view.rows * view.cols != rows * cols:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GaussianMixture option route's block " + String(block) + " holds "
                + String(view.rows * view.cols) + " values, not " + String(rows * cols))
        call[].dst = MemberMatrix(view.data, rows, cols)
    else:
        call[].dst = view


def _block_list(slot: _Slot, block: Int) raises -> Int:
    """The address of block `block`'s list (f32), its rows and columns via
    `_block_shape`."""
    if block == MEMBER_BLOCK_FAMILY:
        return Int(slot[].weights.unsafe_ptr())
    if block == MEMBER_BLOCK_FAMILY + 1:
        return Int(slot[].means.unsafe_ptr())
    if block == MEMBER_BLOCK_FAMILY + 2:
        return Int(slot[].covariances.unsafe_ptr())
    if block == MEMBER_BLOCK_FAMILY + 3:
        return Int(slot[].precisions.unsafe_ptr())
    if block == MEMBER_BLOCK_FAMILY + 4:
        return Int(slot[].log_det.unsafe_ptr())
    raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member has no fitted block " + String(block))


def _block_rows(slot: _Slot, block: Int) -> Int:
    return 1 if (block == MEMBER_BLOCK_FAMILY or block == MEMBER_BLOCK_FAMILY + 4) else slot[].components


def _block_cols(slot: _Slot, block: Int) -> Int:
    var d = slot[].features
    if block == MEMBER_BLOCK_FAMILY or block == MEMBER_BLOCK_FAMILY + 4:
        return slot[].components
    return d if block == MEMBER_BLOCK_FAMILY + 1 else d * d


def _export(slot: _Slot, call: _Call) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This GaussianMixture instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if block == MIXTURE_PRECISIONS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2: precisions_ from the factor view of this route (the block precisions_cholesky_ reads)
        call[].block = MEMBER_BLOCK_FAMILY + 3
        _export(slot, call)
        var factors = call[].dst
        mixture_precisions(factors.data, factors.rows * factors.cols, slot[].components, slot[].features,
                           slot[].covariance_code, slot[].precisions_full)
        call[].dst = MemberMatrix(Int(slot[].precisions_full.unsafe_ptr()), factors.rows, factors.cols)
        call[].block = MIXTURE_PRECISIONS
        call[].out_cols = _BLOCKS
        return
    if block == MIXTURE_LOWER_BOUNDS and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # w520-s2-audit: lower_bounds_ as the fit's loop kept them (the option route: its kind-5 state's block)
        if slot[].ext:
            call[].dst = _inner_export(_ext_member(call), call, slot[].inner, _XC_LOWER_BOUNDS)
        else:
            if len(slot[].lower_bounds) == 0 and Int(slot[].scalars[0]) > 0:
                raise Error("AttributeError: 'GaussianMixture' object has no attribute 'lower_bounds_'")
            call[].dst = MemberMatrix(Int(slot[].lower_bounds.unsafe_ptr()), 1, len(slot[].lower_bounds), MEMBER_F64)
        call[].block = MIXTURE_LOWER_BOUNDS
        call[].out_cols = _BLOCKS
        return
    if slot[].ext and (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        _ext_walk_export(slot, call)  # THE OPTION ROUTE's SAVE walk: its kind-5 state's (lane SFIX-RESTORE)
        return
    # lane w530-t11b (task T11): lower_bounds_ is SAVED, the walk's seventh block (index 6) when the fit kept it, so a
    # loaded model answers it (the means block, index 1, clears it first on a load)
    var walk = _BLOCKS + (1 if len(slot[].lower_bounds) > 0 else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= walk:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member has " + String(walk) + " fitted blocks")
        if block == _BLOCKS:
            call[].dst = MemberMatrix(Int(slot[].lower_bounds.unsafe_ptr()), 1, len(slot[].lower_bounds), MEMBER_F64)
            call[].block = MIXTURE_LOWER_BOUNDS
            call[].out_cols = walk
            return
        block = MEMBER_BLOCK_SCALARS if block == 5 else MEMBER_BLOCK_FAMILY + block
    if slot[].ext:
        _ext_export(slot, call, block)  # THE OPTION ROUTE: views of the kind-5 state's blocks (lane P3-M-MIX)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
    elif block == MEMBER_BLOCK_FAMILY + 5:
        # rt4r2-walk: the option route's log constants (log_constants_) do not exist on this route, whose queries read
        # log_det_chol_ (hashed); Python's AttributeError, which the digest leaves out
        raise Error("AttributeError: 'GaussianMixture' object has no attribute 'log_constants_'")
    else:
        call[].dst = MemberMatrix(_block_list(slot, block), _block_rows(slot, block), _block_cols(slot, block))
    call[].block = block
    call[].out_cols = walk


def _take(call: _Call, count: Int, what: String) raises -> List[Float32]:
    if not call[].x.dense_host(MEMBER_F32) or call[].x.rows * call[].x.cols != count:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GaussianMixture " + what + " block is " + String(count)
            + " dense host float32 words")
    var values = List[Float32](length=count, fill=0.0)
    unsafe_memcpy(dest=values.unsafe_ptr(),
        src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=call[].x.data), count=count)
    return values^


def _import(slot: _Slot, call: _Call) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state. The
    means block comes first: it sets the feature count."""
    if slot[].ext:
        # THE OPTION ROUTE's state is the x_cluster member's kind 5, whose scoring blocks (the means, the FULL
        # precision factors, the log constants: bindings/member_xcluster_public_door.mojo `_gmm_ext_hold`) are not
        # among the six blocks of this member (lane P3-M-MIX): its SAVE walk is that state's own, and so is its
        # RESTORE (lane SFIX-RESTORE; before, refused here as owed)
        _ext_walk_import(slot, call)
        return
    var k = slot[].components
    var block = call[].block
    if block == MEMBER_BLOCK_FAMILY + 1:
        slot[].fitted = False
        if call[].x.rows != k:
            raise Error("ValueError: the fitted means have " + String(call[].x.rows) + " rows, n_components is "
                + String(k))
        slot[].features = call[].x.cols
        slot[].means = _take(call, k * call[].x.cols, "means")
        slot[].lower_bounds = List[Float64]()  # w520-s2-audit: a restored state holds no lower_bounds_
    elif block == MEMBER_BLOCK_FAMILY:
        slot[].weights = _take(call, k, "weights")
    elif block == MEMBER_BLOCK_FAMILY + 4:
        slot[].log_det = _take(call, k, "log-determinant")
    elif block == MEMBER_BLOCK_FAMILY + 2:
        slot[].covariances = _take(call, k * slot[].features * slot[].features, "covariances")
    elif block == MEMBER_BLOCK_FAMILY + 3:
        slot[].precisions = _take(call, k * slot[].features * slot[].features, "precisions")
    elif block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GaussianMixture scalars block is three host float64 words"
                + " (n_iter, converged, lower_bound)")
        var source = _Words(unsafe_from_address=call[].x.data)
        slot[].scalars = List[Float64](length=3, fill=0.0)
        for i in range(3):  # driver-loop: three scalar words
            slot[].scalars[i] = source[unsafe_offset=i]
    elif block == MIXTURE_LOWER_BOUNDS:
        # lane w530-t11b: the saved lower_bounds_ (float64 1 x n_iter_), the walk's last block
        if not call[].x.dense_host(MEMBER_F64):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the GaussianMixture lower_bounds_ block is dense host float64 words")
        var count = call[].x.rows * call[].x.cols
        slot[].lower_bounds = List[Float64](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=slot[].lower_bounds.unsafe_ptr(), src=_Words(unsafe_from_address=call[].x.data),
                          count=count)
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    var d = slot[].features
    if (d == 0 or len(slot[].weights) != k or len(slot[].means) != k * d or len(slot[].log_det) != k
            or len(slot[].covariances) != k * d * d or len(slot[].precisions) != k * d * d
            or len(slot[].scalars) != 3):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted GaussianMixture state needs its six blocks")
    slot[].fitted = True


def _mixture_member(operation: Int, address: Int) raises -> Int:
    var call = _Call(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_FIT_LABELS
        # No MEMBER_CAN_TEST_ROWS: X is admitted finite by the caller (the
        # GMM entry does not test it).
        # MEMBER_CAN_SCORE (lane mf-rows8c): `_score_mean`, the class's own score.
        # MEMBER_CAN_ROW_INDEX on every image (a host gather without the store);
        # MEMBER_CAN_SCOPE only on the GPU image's route with its resident store
        # (lane vdf-scope-cluster2b): the host images keep their host path.
        var mask = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_SCORE_SAMPLES
            | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_ROW_INDEX)
        if _has_store(call):
            mask |= MEMBER_CAN_SCOPE
            if member_handoff_route(call[].route):
                # a hand-off X (lane w833): the resident scoring form copies the slot, the option route hands it to its
                # BayesianGaussianMixture state (x_cluster/xcluster_member.mojo `_handoff_op`). And a hand-off dst for
                # predict_proba (lane w1041, `mixture_member_v2`)
                mask |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT | MEMBER_DEVICE_DST_CODES
                mask |= MEMBER_DEVICE_X_FIT  # (lane w1132: `_handed_rows`, `_ext_fit_rows`; no row of X is kept)
        return mask
    if operation == MEMBER_OP_NEW:
        if call[].param_count < 6 or not call[].params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member takes six parameters (n_components, max_iter,"
                + " tol, reg_covar, random_state, init_params)")
        var words = _Words(unsafe_from_address=call[].params)
        if words[unsafe_offset=0] < 1.0:
            raise Error("ValueError: n_components must be at least 1, got " + String(Int(words[unsafe_offset=0])))
        if _schema_form(words, call[].param_count):
            # THE SCHEMA FORM (lane P3-M-MIX; module docstring)
            if words[unsafe_offset=5] > 3.0 or words[unsafe_offset=6] < 0.0 or words[unsafe_offset=6] > 3.0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member's schema form has init_params 0 .. 3 (word 5) and"
                    + " covariance_type 0 .. 3 (word 6)")
            var count = _schema_words_count(words)
            if call[].param_count != count:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member's schema form takes " + String(count)
                    + " parameter words (18, then the given starts' float32 values), got "
                    + String(call[].param_count))
        else:
            if words[unsafe_offset=5] != 0.0 and words[unsafe_offset=5] != 1.0 and words[unsafe_offset=5] != -1.0:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member's init_params is 0 ('kmeans'), 1 ('random') or -1"
                    + " (a name's bytes follow)")
            var want = 6 if words[unsafe_offset=5] >= 0.0 else (7 + member_words_byte_slots(Int(words[unsafe_offset=6]))
                if call[].param_count >= 7 else 7)
            if call[].param_count != want:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a GaussianMixture member takes six parameters, then for init_params -1 the"
                    + " name's byte count and bytes")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        var held = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
        try:
            _inner_free(held, call)  # the option route's kind-5 state (lane P3-M-MIX); none: one compare
        finally:
            _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == MIXTURE_SAMPLE and call[].state != 0:
            _sample_outputs(_Slot(unsafe_from_address=_STORE.lookup(call[].state)), call)
            return 0
        var components = 0
        if call[].state != 0:
            components = _Slot(unsafe_from_address=_STORE.lookup(call[].state))[].components
        elif call[].params and call[].param_count >= 6:
            components = Int(_Words(unsafe_from_address=call[].params)[unsafe_offset=0])
        call[].out_cols = components if call[].flags == MEMBER_OP_PREDICT_PROBA else 1
        call[].classes = 0
        # predict: int32 component ids; predict_proba, score_samples: float32.
        if call[].flags == MEMBER_OP_PREDICT:
            call[].out_dtype = MEMBER_I32
        elif call[].flags == MEMBER_OP_PREDICT_PROBA or call[].flags == MEMBER_OP_SCORE_SAMPLES:
            call[].out_dtype = MEMBER_F32
        return 0
    var slot = _Slot(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT and call[].block == MIXTURE_SAMPLE:
        _sample(slot, call)
    elif slot[].ext and (operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_PREDICT_PROBA
            or operation == MEMBER_OP_SCORE_SAMPLES or operation == MEMBER_OP_SCORE):
        _ext_call(slot, call, operation)  # THE OPTION ROUTE (lane P3-M-MIX; one bool read for every other state)
    elif operation == MEMBER_OP_PREDICT:
        _score(slot, call, MIXTURE_NATIVE_PREDICT)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _score(slot, call, MIXTURE_NATIVE_PREDICT_PROBA)
    elif operation == MEMBER_OP_SCORE_SAMPLES:
        _score(slot, call, MIXTURE_NATIVE_SCORE_SAMPLES)
    elif operation == MEMBER_OP_SCORE:
        _score_mean(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def mixture_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of GaussianMixture (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var handed = MemberHanded(given, operation, "GaussianMixture", False, True)
        var left = MemberHandedDst(given, operation)
        var draws = operation == MEMBER_OP_PREDICT and given[].block == MIXTURE_SAMPLE and left.given
        var word = 0
        try:
            # the resident scoring form writes the slot (mixture/gmm_entries.mojo `_gmm_score_device_run`; host rows go up
            # into a slot of this call first, `_score_rows`), or the option route's own state does (`_ext_query`)
            if draws:  # (sample's rows, in a float32 slot: no classes)
                left.open_slot(given)
            elif not left.open_codes(given):  # (lane w1132b: predict's components in an int32 slot, by the same two)
                left.refuse(_EST, operation == MEMBER_OP_PREDICT)
                left.open_slot(given)
            word = _mixture_member(operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # (lock word), the GMM store (mixture/mixture_store.mojo: core DeviceStore, locked), the arena cache
            # (locked), the option route's x_cluster state (made and freed by this state's own call, an x_cluster kind:
            # MEMBER_GIL_FREE), the API tables and contexts (published once; used under the device-work lock). So its
            # C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
