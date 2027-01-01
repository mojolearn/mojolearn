# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TSNE as a MEMBER of family 42 Tsne (core/member_abi.mojo; lane typed-core-L5, wave 5).

One entry, `tsne_member_v2`, published by the two x_ann images beside their ANN operations table
(`_mojolearn_x_ann` for its GPU vendor, `_mojolearn_x_ann_host` vendor 0). Its FIT is the RUN of the estimator's
old door (bindings/mani_tsne_native_unpack.mojo `_tsne_fit` / `_tsne_pca_start`, recoverable at the parent of the
switch commit), moved unchanged: for init='pca' the start is `PCA(n_components=k).fit_transform(X)` by one
`pca_fit_owned_call` on `route.second` (the PCA owned-fit entry of the estimator's decomposition image) with the
same arguments, X's finite status word refused as before; then one `ann_tsne_fit_call` on `route.entry` (the ANN
operations entry of the estimator's x_ann image) with the words it always took. The same entries on the same words:
the bits are the door's.

Kinds: 0 TSNE (the only one).

MEMBER_OP_NEW parameters (13 Float64 words and the metric's values), every one the value the caller's UNPACK resolved in the old door's
words and order (its refusals, the 'auto' learning rate from n, the PCA start's n_components check, the seed's two
32-bit halves are all made there; the member refuses only its ABI words):
  [0] kind (0)  [1] n_components  [2] max_iter as its exact int64 bits (`bitcast`)
  [3] the exploration iterations as exact int64 bits  [4] perplexity  [5] early_exaggeration
  [6] learning_rate  [7] post_exaggeration_learning_rate_factor
  [8] init mode (x_ann/mani_tsne_run.mojo: TSNE_INIT_ARRAY 0, TSNE_INIT_RANDOM 1, TSNE_INIT_PCA 2)
  [9] the seed's low 32 bits  [10] its high 32 bits
  [11] the metric (0 'euclidean', else core/pairwise_ask.mojo PAIRWISE_METRIC_BASE + the PD_* code, 'precomputed'
  included)  [12] minkowski's power  [13 ..] with metric_params' values, their tail (THE NEW WORDS there). The
  affinities by another metric read its distances, squared, a block of rows at a time (x_ann/tsne_device.mojo
  `_asked_rows`, x_ann/host/tsne_host.mojo `_asked_rows_host`)
With TSNE_FIT_RESOLVE in a FIT's `call.flags` (a caller with no Python: the C library and the adapters over it), the
state's words are instead the SCHEMA'S (core/schema/tsne.json): [2] max_iter bits, [6] learning_rate, [9] random_state
as its exact int64 bits, [10] 1.0 when learning_rate was 'auto'; the fit resolves them into the door's words above for
its X (x_ann/mani_tsne_run.mojo `tsne_resolve_fit_words`), in a copy, and refuses perplexity >= n_samples and the
PCA start's n_components > n_features as the door does. Without the flag (the Python door) nothing changes.

Views (host, dense row-major float32; a device-home view, a row or column index and a sample weight are refused
in words): X rows x features. y: init 'array' (TSNE_INIT_ARRAY) only, the caller's admitted start, rows x
n_components (the door checked its shape in its words and keeps it alive through FIT); otherwise ignored
(MEMBER_IGNORES_Y). `call.fit_output = MEMBER_OP_TRANSFORM` (fit_transform) also copies the embedding to `dst`.
X's finite test is the entries' own, as before (the PCA fit's status word for init='pca', the t-SNE fit's for the
others): MEMBER_CAN_TEST_ROWS.

Fitted-state blocks (MEMBER_OP_EXPORT / MEMBER_OP_IMPORT), in index order: `MEMBER_BLOCK_SCALARS` float64 1 x 7
[n, n_features_in_, n_components, kl_divergence_ (the float32 word, widened), the gradient loop's nanoseconds
(`fit_loop_`), learning_rate_ (the rate the fit used: 'auto' resolved), n_iter_ (the steps run)]
(words [5] and [6] appended by audit lane afam1-e, 2026-12-06, so the schema's C path serves learning_rate_ and
n_iter_ as the Python door publishes them; the door reads [3] and [4] only); `MEMBER_BLOCK_FAMILY` (64) float32 n x n_components, embedding_. An import needs both.

LIFETIME: the state owns its embedding; nothing points into a fit buffer after FIT returns (no
MEMBER_BORROWS_FIT). THE GIL: MEMBER_GIL_FREE (lane lock-device, 2026-12-09; was MEMBER_GIL_DOOR: the old door
released the GIL around the same two entry calls): the store has its own lock; the two entries (x_ann's t-SNE fit,
x_decomp's owned PCA fit for init='pca') reach only locked registries (x_ann/resident.mojo and the x_decomp pools and
stages) and contexts used under the device-work lock. So its C calls take no process lock. The fitted state is OWNED here, in a process-wide store of fixed chunks (the
core/manifold_member.mojo form): a slot never moves once minted; the store's lock covers only mint, free and the
handle lookup. Both x_ann images compile this file: the store is one process slot by name, so the two copies
share it. SERIAL BY NATURE here: the store's bookkeeping and the block copies; the fit is the entries' own
parallel work.
"""
from std.memory import ArcPointer, unsafe_memcpy, bitcast
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_TEST_ROWS, MEMBER_GIL_FREE, MEMBER_IGNORES_Y, MEMBER_FIT_OPTIONS, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_BLOCK_HISTORY, member_call_from_spans,
    member_unsupported,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_HELD
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT  # lane w1132b: a fit's X in a slot
from core.abi.abi_residency import MEMBER_DEVICE_DST_TRANSFORM  # lane w1144: fit_transform's embedding left in a slot
from core.io.io_enter import MemberHanded
from core.io.io_columns import member_handoff_columns
from core.io.io_core import member_handoff_new, member_handoff_read
from core.io.io_core import member_handoff_route, member_word_view, member_x_word
from core.io.io_columns import member_identity_columns
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at
from x_ann.mani_tsne_run import tsne_first_components
from core.sparse_result import dense_f32_result  # a fit output asked with no dst (a leaf module)
from core.fit_history import FitHistory
from core.member_history import fit_option, history_asked, history_export, history_import, history_walk_count
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from x_ann.neighbors_entry_table_ann import ann_tsne_fit_call
from x_decomp.decomp_entry_table_pca import pca_fit_owned_call
from x_ann.mani_tsne_run import TSNE_INIT_ARRAY, TSNE_INIT_PCA, tsne_check_input_status, tsne_fit_tests_input
from x_ann.mani_tsne_run import tsne_resolve_fit_words, tsne_init_shape_matches, tsne_init_shape_refusal
from x_ann.mani_tsne_run import TS_ITER_CHECK, TSNE_NO_STOPS
# lane w1050: the metrics of pairwise_distances
from core.pairwise_ask import PAIRWISE_TAIL_HEAD, pairwise_ask_of_words, pairwise_tail_words
from neighbors.impl.distance.detail.distance_cells import PD_PRECOMPUTED
# store_history (lane w530-t11): the FIT option word 0 (core/schema/tsne.json "pack": {"fit_option": 0}), read once
# per fit; the KL every TS_ITER_CHECK steps
comptime _FIT_OPTION_HISTORY = 0
# scikit-learn's n_iter_without_progress, min_grad_norm and method ('exact' 1), lane w849: FIT option words 1 to 3
comptime _FIT_OPTION_PATIENCE = 1
comptime _FIT_OPTION_MIN_GRAD_NORM = 2
comptime _FIT_OPTION_EXACT = 3

comptime TSNE_KIND = 0
#: `call.flags` of MEMBER_OP_FIT (family-local; lane fam1-e, 2026-12-06): the state's NEW words are the SCHEMA'S
#: (core/schema/tsne.json, made from named values by a caller with no Python: the C library, the Mojo API): this
#: fit resolves them for its X (x_ann/mani_tsne_run.mojo `tsne_resolve_fit_words`: the 'auto' learning rate, the
#: exploration iterations, the seed's halves, the two data refusals). 0 (the default, the Python door): the words
#: are the door's, as before. Bit 2^56, the next family-local bit core/member_abi.mojo's note names as free.
comptime TSNE_FIT_RESOLVE = 72057594037927936
comptime TSNE_PARAM_COUNT = 13
#: the metric's words: its code (0 euclidean, else PAIRWISE_METRIC_BASE + PD_*), minkowski's power, and with values in
#: metric_params the tail (core/pairwise_ask.mojo THE NEW WORDS)
comptime TSNE_WORD_METRIC = 11
comptime TSNE_WORD_TAIL = 13
comptime TSNE_SCALAR_COUNT = 7
comptime TSNE_BLOCK_EMBEDDING = MEMBER_BLOCK_FAMILY
#: `fit_loop_` (pass 3, lane M-MANI; by name only, never in a block-by-index walk): float64 1 x 2 [the iterations the
#: last fit ran (n_iter_, scalars [6]), its gradient loop's milliseconds (scalars [4] / 1e6)], the Python door's
#: `FitLoop(iteration_words, loop_ns, True)` tuple (bindings/mani_tsne_native_unpack.mojo :265-267, core/
#: fit_loop_clock.mojo `milliseconds`), built from the live scalars at the read. Set by a fit only: an imported
#: state has no loop to report and is refused in Python's AttributeError words (a loaded model has no fit_loop_).
comptime TSNE_BLOCK_FIT_LOOP = MEMBER_BLOCK_FAMILY + 1

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _CAPABILITIES = (MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_TEST_ROWS
    | MEMBER_GIL_FREE | MEMBER_IGNORES_Y | MEMBER_FIT_OUTPUT_HELD)
comptime _EST = "TSNE"


struct TsneMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    var params: List[Float64]
    var scalars: List[Float64]      # TSNE_SCALAR_COUNT words once fitted (or imported)
    var embedding: List[Float32]    # n x n_components
    var embedding_rows: Int         # rows of an imported embedding block (checked at DONE)
    # THE SAVED SCALARS (lane cfix-e, 2026-12-06): the scalars as a save and the fitted digest read them
    # (MEMBER_BLOCK_BY_INDEX), word [4] (the gradient loop's nanoseconds) zeroed: how long the fit ran is not the
    # model, and in the block it made two equal fits two digests (capi_smoke 2026-12-05). Rebuilt at each by-index
    # export of the scalars; the by-name export (the Python door's reads) is the live `scalars`.
    var saved: List[Float64]
    # `fit_loop_` (pass 3, lane M-MANI): its two words, built at the read (TSNE_BLOCK_FIT_LOOP), and whether the
    # state's scalars come from a fit (an import's do not: no loop to report)
    var loop: List[Float64]
    var loop_kept: Bool
    var history: FitHistory  # store_history (lane w530-t11): [KL, steps run] every TS_ITER_CHECK steps
    # (lane w1144) the n x 2 embedding of a fit_transform that left its answer on the device, in a slot of the state's own:
    # none for every other fit. `embedding` is then empty until a host reader asks (`_embedding_host`)
    var there: List[ArcPointer[MemberLeft]]

    def __init__(out self):
        self.there = List[ArcPointer[MemberLeft]]()
        self.fitted = False
        self.params = List[Float64]()
        self.scalars = List[Float64]()
        self.embedding = List[Float32]()
        self.embedding_rows = 0
        self.saved = List[Float64]()
        self.loop = List[Float64]()
        self.loop_kept = False
        self.history = FitHistory()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# TsneMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE's lists are freed after the unlock). V5: the store became MemberStoreTable[TsneMemberSlot] (generation / live
# moved from the slot to the store's cell); name and version moved together.
# V2: slot saved (lane cfix-e); V3: slot loop, loop_kept (pass 3, lane M-MANI: `fit_loop_`)
# V4 (lane fix-slots, 2026-12-06): lane M-MANI (`loop`, `loop_kept`) moved the layout from the recorded V2 / 3; name and version both 4
# V6 (lane w530-t11): the slot gained `history` (store_history).
# V7 (lane w1144): the slot gained `there` (an embedding kept on the device).
comptime _STORE = MemberStore[TsneMemberSlot, "MojolearnTsneMemberStoreV7", 7, "TSNE", _CHUNK, _INDEX_SPAN]
comptime _SlotPtr = MutPointer[TsneMemberSlot, MutUntrackedOrigin]
comptime _CallPtr = MutPointer[MemberCall, MutUntrackedOrigin]


def _param_count_fits(call: _CallPtr) -> Bool:
    """Whether the NEW words are the thirteen, or those and the whole tail of the metric's values."""
    var count = call[].param_count
    if count < TSNE_WORD_TAIL + PAIRWISE_TAIL_HEAD:
        return count == TSNE_PARAM_COUNT
    var words = _F64P(unsafe_from_address=call[].params)
    return count == TSNE_WORD_TAIL + pairwise_tail_words(words[unsafe_offset=TSNE_WORD_TAIL],
                                                         words[unsafe_offset=TSNE_WORD_TAIL + 1])


def _mint(words: _F64P, count: Int) raises -> Int:
    """A new state holding the NEW words (built here, outside the store's lock)."""
    var state = TsneMemberSlot()
    var params = List[Float64](length=count, fill=0.0)
    for i in range(count):  # small-loop(params: the NEW words)
        params[i] = words[unsafe_offset=i]
    state.params = params^
    return _STORE.mint(state^)


def _dense(view: MemberMatrix, what: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a TSNE member reads " + what + " as a dense host float32 view")


def _pca_start(slot: _SlotPtr, call: _CallPtr, n: Int, d: Int, k: Int, mut start: List[Float32]) raises:
    """The old `_tsne_pca_start`'s RUN: `PCA(n_components=k).fit_transform(X)` (svd_solver='auto', the covariance
    arm, no whitening) into `start`, through the decomposition image's PCA owned-fit entry (`route.second`), with the
    door's arguments in `PCA._fit`'s order; X's finite status word over the fit's own upload is refused before the
    result is read. The caller checked n_components against d (`tsne_check_pca_components`, the door's order)."""
    var components = List[Float32](length=max(k * d, 1), fill=Float32(0.0))
    var mean = List[Float32](length=max(d, 1), fill=Float32(0.0))
    var variance = List[Float32](length=max(k, 1), fill=Float32(0.0))
    var ratio = List[Float32](length=max(k, 1), fill=Float32(0.0))
    var singular = List[Float32](length=max(k, 1), fill=Float32(0.0))
    var noise = List[Float64](length=1, fill=Float64(0.0))
    var status = List[Int32](length=1, fill=Int32(0))
    # ORDER MATCHES PCA._fit: x, components, mean, variance, ratio, singular, out; n, d, nc, dense 0, keep_mode 0,
    # whiten 0, frac 0.0. The status word asks the fit for X's finite status over its own upload.
    _ = pca_fit_owned_call(call[].route.second.call, call[].x.data, Int(components.unsafe_ptr()),
                           Int(mean.unsafe_ptr()), Int(variance.unsafe_ptr()), Int(ratio.unsafe_ptr()),
                           Int(singular.unsafe_ptr()), Int(start.unsafe_ptr()), Int(noise.unsafe_ptr()),
                           Int(status.unsafe_ptr()), n, d, k, False, 0, False, Float64(0.0))
    var x_status = Int(status[0])
    # written through their addresses: named again past the read
    _ = components^
    _ = mean^
    _ = variance^
    _ = ratio^
    _ = singular^
    _ = noise^
    _ = status^
    tsne_check_input_status(x_status)


def _asked(params: List[Float64], mode: Int, n: Int, d: Int) raises -> List[Int]:
    """The fit request's words of the state's metric (core/pairwise_ask.mojo THE INTS); none for the euclidean distance, one
    compare. 'precomputed' needs a square X and a start that does not read its columns, in scikit-learn's words. Once per
    fit."""
    var asked = List[Int]()
    var metric = Int(params[TSNE_WORD_METRIC])
    if metric == 0:
        return asked^
    var ask = pairwise_ask_of_words(params, metric, params[TSNE_WORD_METRIC + 1], TSNE_WORD_TAIL)
    if ask.code == PD_PRECOMPUTED:
        if mode == TSNE_INIT_PCA:
            raise Error('ValueError: The parameter init="pca" cannot be used with metric="precomputed".')
        if n != d:
            raise Error("ValueError: X should be a square distance matrix")
    ask.put_ints(asked)
    return asked^


def _fit(slot: _SlotPtr, call: _CallPtr) raises:
    """The old `_tsne_fit`'s RUN (module docstring): the start, then the t-SNE fit into the state's embedding."""
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a TSNE member reads whole host views (no row or column index)")
    if call[].weights.rows > 0:
        raise Error("TypeError: a TSNE member takes no sample_weight")
    if call[].fit_output != 0 and call[].fit_output != MEMBER_OP_TRANSFORM:
        member_unsupported(_EST, call[].fit_output)
    _dense(call[].x, "X")
    var n = call[].x.rows
    var d = call[].x.cols
    # THE SCHEMA'S WORDS (TSNE_FIT_RESOLVE, lane fam1-e): a caller with no Python made the NEW words from named values
    # before X's shape was known; they are resolved into the door's words for this fit in a copy (the state keeps
    # the schema's words, so every refit resolves them again for its own X). Without the flag (every existing
    # caller) `w` is the state's own words: one AND per fit, no copy.
    var resolved = List[Float64]()
    var w = _F64P(unsafe_from_address=Int(slot[].params.unsafe_ptr()))
    if (call[].flags & TSNE_FIT_RESOLVE) != 0:
        resolved = slot[].params.copy()
        tsne_resolve_fit_words(resolved, n, d)
        w = _F64P(unsafe_from_address=Int(resolved.unsafe_ptr()))
    var k = Int(w[unsafe_offset=1])
    var mode = Int(w[unsafe_offset=8])
    var asked = _asked(slot[].params, mode, n, d)  # lane w1050: another metric's words; none for the euclidean distance
    var rate = w[unsafe_offset=6]  # learning_rate_ and n_iter_ (scalars [5], [6]): read here, before `resolved` goes
    var iterations = Int(bitcast[DType.int64](w[unsafe_offset=2]))
    slot[].fitted = False
    # the old door's start buffer: a 2-word placeholder for the starts x_ann builds, the PCA projection, or the
    # caller's admitted array
    var start = List[Float32]()
    var start_address = 0
    if mode != TSNE_INIT_ARRAY:
        if tsne_fit_tests_input(mode):
            start = List[Float32](length=2, fill=Float32(0.0))
        else:
            start = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
            _pca_start(slot, call, n, d, k, start)
        start_address = Int(start.unsafe_ptr())
    else:
        if (call[].flags & TSNE_FIT_RESOLVE) != 0:
            # (pass 3, lane M-MANI) the C library's init array: the state's own float32 copy made at construction
            # and lent at every fit in `call.y` (core/member_host_door.mojo `_aux_lend`, the schema's {"aux": 0},
            # "aux_lent"); its shape refused in the door's words (bindings/mani_tsne_native_unpack.mojo `_tsne_fit`:
            # `tsne_init_shape_refusal`, after the data checks `tsne_resolve_fit_words` made above). A vector is lent
            # as 1 x n, shown as such (doubt in p3-m-mani-RESULT.md: Python shows "(n,)")
            if not call[].y.given():
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE with an init array is made by name (mojolearn_estimator_new_named), which keeps the array")
            var shape: List[Int] = [call[].y.rows, call[].y.cols]
            if not tsne_init_shape_matches(shape, n, k):
                var refusal = tsne_init_shape_refusal("(" + String(call[].y.rows) + ", " + String(call[].y.cols)
                    + ")", n, k)
                raise refusal^
        _dense(call[].y, "the init array")
        if call[].y.rows != n or call[].y.cols != k:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member's init array is n_samples x n_components")
        start_address = call[].y.data
    # (lane w1144) a hand-off dst, its word: the embedding goes into a slot of the state's own, and from there into the dst
    var there = List[ArcPointer[MemberLeft]]()
    var embedding = List[Float32]()
    var embedding_address = 0
    if call[].fit_output == MEMBER_OP_TRANSFORM and call[].dst.data < 0:
        _dst_shape(call, n, k)
        there.append(ArcPointer(MemberLeft(member_handoff_new(call[].route, n, 2))))
        embedding_address = member_x_word(there[0][].slot.view())
    else:
        embedding = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
        embedding_address = Int(embedding.unsafe_ptr())
    var kl = List[Float32](length=1, fill=Float32(0.0))
    var loop_ns = List[Int](length=1, fill=0)  # the gradient loop's nanoseconds (`fit_loop_`)
    var finite_flag = 1 if tsne_fit_tests_input(mode) else 0
    # store_history (lane w530-t11): one read of the option per fit; one row per TS_ITER_CHECK steps
    var history = 0
    slot[].history.clear()
    if history_asked(call, _FIT_OPTION_HISTORY):
        slot[].history.begin(2, iterations // TS_ITER_CHECK + 1)
        history = slot[].history.address()
    # the optimizer's stops (lane w849; x_ann/mani_tsne_run.mojo TsneRules): a caller that sends no option words asks
    # for none, a fixed step count
    var patience = TSNE_NO_STOPS
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].param_count > _FIT_OPTION_EXACT:
        patience = Int(fit_option(call, _FIT_OPTION_PATIENCE))
    var ran = List[Int](length=1, fill=iterations)  # the steps the optimizer ran (n_iter_)
    # x, y0, y_out, kl_out; n, d, max_iter, exploration_iters, init mode, random_state low, high, n_components,
    # finite flag; perplexity, early_exaggeration, learning_rate, post_exaggeration_learning_rate_factor
    var tested = ann_tsne_fit_call(call[].route.entry.call, call[].x.data, start_address, embedding_address,
                                   Int(kl.unsafe_ptr()), n, d, Int(bitcast[DType.int64](w[unsafe_offset=2])),
                                   Int(bitcast[DType.int64](w[unsafe_offset=3])), w[unsafe_offset=4], w[unsafe_offset=5], w[unsafe_offset=6], w[unsafe_offset=7], mode,
                                   Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10]), k, finite_flag,
                                   Int(loop_ns.unsafe_ptr()), history, fit_option(call, _FIT_OPTION_EXACT) != 0.0,
                                   patience, fit_option(call, _FIT_OPTION_MIN_GRAD_NORM), Int(ran.unsafe_ptr()), asked)
    _ = start^  # read through its address by the fit above
    _ = resolved^  # `w` read the resolved words through their address above (THE LAST-USE RULE)
    if tsne_fit_tests_input(mode):
        tsne_check_input_status(tested)
    var scalars = List[Float64](length=TSNE_SCALAR_COUNT, fill=0.0)
    scalars[0] = Float64(n)
    scalars[1] = Float64(d)
    scalars[2] = Float64(k)
    scalars[3] = Float64(kl[0])
    scalars[4] = Float64(loop_ns[0])
    scalars[5] = rate
    scalars[6] = Float64(ran[0])
    _ = ran^
    _ = kl^
    _ = loop_ns^
    if call[].fit_output == MEMBER_OP_TRANSFORM and not call[].dst.given() and call[].result_sink != 0:
        # MEMBER_FIT_OUTPUT_HELD: asked with no dst (the last step of a composition). No MEMBER_FIT_OUTPUT_SLOT: a slot is
        # asked for by a composition whose NEXT step reads it, and TSNE has no transform, so a Pipeline refuses it (or a
        # Pipeline that ends in it) before another step, and a FeatureUnion as an entry (ensemble/meta_admit_pipeline.mojo,
        # ensemble/meta_admit_union.mojo: scikit-learn's "should implement fit and transform")
        dense_f32_result(call[].result_sink, n, k, Int(embedding.unsafe_ptr()))
        call[].out_cols = k
    elif len(there) > 0:
        member_handoff_columns(call[].route, there[0][].slot.view(), member_identity_columns(k),
                               member_word_view(call[].dst.data, n, k), 0, 1.0)
    elif call[].fit_output == MEMBER_OP_TRANSFORM:
        _dst_shape(call, n, k)
        if n * k > 0:
            unsafe_memcpy(dest=_F32P(unsafe_from_address=call[].dst.data), src=embedding.unsafe_ptr(), count=n * k)
    slot[].scalars = scalars^
    slot[].embedding = embedding^
    slot[].there = there^
    slot[].embedding_rows = n
    slot[].loop_kept = True
    slot[].fitted = True


def _dst_shape(call: _CallPtr, n: Int, k: Int) raises:
    _dense(call[].dst, "the output buffer")
    if call[].dst.rows != n or call[].dst.cols != k:
        raise Error("ValueError: the output buffer holds " + String(k) + " values per row of X")


def _embedding_host(slot: _SlotPtr) raises -> Int:
    """The embedding's host words, for a reader on the host (embedding_, a saved model): those of a slot brought home at the
    first such read, once a fit, counted. One compare for a state whose fit left them on the host."""
    if len(slot[].there) > 0:
        var n = slot[].embedding_rows
        var both = List[Float32](length=2 * n, fill=Float32(0.0))
        member_handoff_read(slot[].there[0][].slot, Int(both.unsafe_ptr()))
        slot[].embedding = tsne_first_components(both, n, Int(slot[].scalars[2]))
        slot[].there = List[ArcPointer[MemberLeft]]()
    return Int(slot[].embedding.unsafe_ptr())


def _export(slot: _SlotPtr, call: _CallPtr) raises:
    """A view of one fitted block; the slot owns the words until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This TSNE instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    var by_index = (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0
    var count = 2 + history_walk_count(slot[].history)  # a kept history is the walk's last block (lane w530-t11)
    if by_index:
        if block < 0 or block >= count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (TSNE_BLOCK_EMBEDDING if block == 1 else MEMBER_BLOCK_HISTORY)
    if block == MEMBER_BLOCK_HISTORY:
        history_export(slot[].history, call)  # store_history's rows; rows 0 without it (history_ None)
        call[].out_cols = count
        return
    if block == MEMBER_BLOCK_SCALARS and by_index:
        # a save / the fitted digest: the seven words with the loop's nanoseconds [4] zeroed (THE SAVED SCALARS)
        slot[].saved = slot[].scalars.copy()
        slot[].saved[4] = 0.0
        call[].dst = MemberMatrix(Int(slot[].saved.unsafe_ptr()), 1, TSNE_SCALAR_COUNT, MEMBER_F64)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, TSNE_SCALAR_COUNT, MEMBER_F64)
    elif block == TSNE_BLOCK_EMBEDDING:
        call[].dst = MemberMatrix(_embedding_host(slot), slot[].embedding_rows,
                                  Int(slot[].scalars[2]))
    elif block == TSNE_BLOCK_FIT_LOOP and not by_index:
        # `fit_loop_` (pass 3, lane M-MANI): two words from the live scalars, once per read
        if not slot[].loop_kept:
            raise Error("AttributeError: 'TSNE' object has no attribute 'fit_loop_'")
        var loop: List[Float64] = [slot[].scalars[6], slot[].scalars[4] / 1.0e6]
        slot[].loop = loop^
        call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()), 1, 2, MEMBER_F64)
        return
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _SlotPtr, call: _CallPtr) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state. The
    walk's first block (the scalars) forgets a history; a saved one comes last."""
    if call[].block == MEMBER_BLOCK_HISTORY:
        history_import(slot[].history, call)
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != TSNE_SCALAR_COUNT:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the TSNE scalars block is " + String(TSNE_SCALAR_COUNT) + " host float64 words")
        var source = _F64P(unsafe_from_address=call[].x.data)
        var scalars = List[Float64](length=TSNE_SCALAR_COUNT, fill=0.0)
        for i in range(TSNE_SCALAR_COUNT):  # small-loop(the seven fitted scalars)
            scalars[i] = source[unsafe_offset=i]
        slot[].fitted = False
        slot[].loop_kept = False  # (lane M-MANI) an imported state reports no fit loop
        slot[].scalars = scalars^
        slot[].history.clear()  # the walk's first block: a model saved without a history keeps none
    elif call[].block == TSNE_BLOCK_EMBEDDING:
        _dense(call[].x, "a fitted block")
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].embedding = words^
        slot[].there = List[ArcPointer[MemberLeft]]()
        slot[].embedding_rows = call[].x.rows
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member has no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != TSNE_SCALAR_COUNT or slot[].embedding_rows == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted TSNE state needs its scalars and its embedding")
    if (slot[].embedding_rows != Int(slot[].scalars[0])
            or slot[].embedding_rows * Int(slot[].scalars[2]) != len(slot[].embedding)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the TSNE embedding block does not match its scalars")
    slot[].fitted = True


def _tsne_member(operation: Int, address: Int) raises -> Int:
    var call = _CallPtr(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # (lane w1132b) a fit's X in a hand-off slot: the PCA start (`_pca_start`) and the t-SNE entry (x_ann/tsne_device.mojo)
        # each copy the slot's words into a buffer of their own and test them there; the state keeps none of X. (lane w1144)
        # and fit_transform's embedding left in a slot (`_fit`)
        return _CAPABILITIES | (
            (MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_DST_TRANSFORM) if member_handoff_route(call[].route) else 0)
    if operation == MEMBER_OP_NEW:
        if not call[].params or not _param_count_fits(call):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member takes thirteen parameters and its metric's values (kind, n_components, max_iter, the "
                + "exploration iterations, perplexity, early_exaggeration, learning_rate, the post-exaggeration "
                + "factor, init mode, the seed's two halves)")
        var words = _F64P(unsafe_from_address=call[].params)
        if words[unsafe_offset=0] != Float64(TSNE_KIND):
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown Tsne member kind")
        call[].state = _mint(words, call[].param_count)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # fit_transform's dst: n_components float32 columns, with or without a state.
        var components = 0
        if call[].state != 0:
            components = Int(_SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))[].params[1])
        else:
            if not call[].params or not _param_count_fits(call):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a TSNE member takes thirteen parameters and its metric's values")
            components = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=1])
        if call[].flags != MEMBER_OP_TRANSFORM:
            member_unsupported(_EST, call[].flags)
        call[].classes = 0
        call[].out_cols = components
        call[].out_dtype = MEMBER_F32
        return 0
    var slot = _SlotPtr(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_TRANSFORM:
        # scikit-learn's own failure: TSNE has no transform
        raise Error("AttributeError: 'TSNE' object has no attribute 'transform'")
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_EST, operation)
    return 0


def tsne_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of TSNE (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _EST, True, True)  # (one compare for a host X)
        var word = 0
        try:
            var left = MemberHandedDst(call, operation, _EST)  # (lane w1144; one compare for a host dst)
            try:
                word = _tsne_member(operation, address)
            finally:
                left.close(call)
        finally:
            handed.close(call)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
