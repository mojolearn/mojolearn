# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CNNClassifier as a MEMBER (core/member_abi.mojo).

One entry, `cnn_member_v2`, published by each `_mojolearn_x_sequence` image
(`cnn_member_publish`, beside the MLP member): CNN_FIT, CNN_OPEN and
CNN_PREDICT run on the x_sequence model descriptor entry of the model's
tier and device, as the estimator's own door
(bindings/xcnn_classifier_native_door.mojo) runs them. It calls the
family's existing typed RUN (x_cnn/classifier_run.mojo: the layer layout,
the seeded Kaiming draws, the descriptor words) and no kernel is touched.

ROUTE SLOTS (filled by providers/python/member_cnn_boundary_door.mojo):
  * `entry`: the model descriptor entry of the route's x_sequence image
    (MODEL_UNIFORM, CNN_FIT, CNN_OPEN, CNN_PREDICT, SESSION_CLOSE); its
    `word` is the address of that provider's retained call workspace.
  No other slot is read; no score is published (the classifier's accuracy
  runs on the metrics owner: the caller predicts and runs its own metric).

MEMBER_OP_NEW parameters (Float64 words, `24 + B` of them):
  [0] kind (0 CNNClassifier); [1] C; [2] H; [3] W (input_shape);
  [4] kernel_size; [5] pool_size; [6] batch_size; [7] max_iter; [8] shuffle
  (0 / 1); [9] optimizer (0 sgd, 1 adam, 2 adamw); [10] nesterov (0 / 1);
  [11] learning_rate; [12] momentum; [13] beta1; [14] beta2; [15] eps;
  [16] weight_decay; [17] dampening; [18] layout seed, low 32 bits;
  [19] layout seed, high 32 bits (`random_state` as a 64-bit integer, 0 when
  None: the seed of the initial Kaiming draws, as the estimator's `_build`);
  [20] None seed (1: `random_state` is None, so the training stream takes the
  model group's fixed None seed 0, core/seed_none.mojo,
  and words 21 and 22 are not read); [21] fit seed, low 32 bits; [22] fit
  seed, high 32 bits (the estimator's seeded stream word); [23] B, the conv
  block count; [24 .. 24 + B) conv_channels.

VIEWS: X dense row-major host float32, rows x C*H*W (each row one image,
C-order); `x.steps` 0, 1 or C (rows x C x H*W reads the same bytes).
y host int32 class codes 0 .. classes-1 (rows x 1), `call.classes` >= 1 at
fit. Predict writes int32 codes (rows x 1); predict_proba float32
rows x classes. MULTILABEL (lane w1047): y a float32 matrix of 0 / 1, rows x L
with L > 1, and `call.classes` L (core/member_labels.mojo
`member_labels_indicator`): the head has one logistic output a label, trained
on the binary log loss summed over the labels; predict writes int32 0 / 1
rows x L, predict_proba the L probabilities. No sample weights; a device-home view, a column index and a
nonzero `fit_output` are refused in words. X and y are borrowed for the
call: nothing is copied. ROW INDEX and SCOPE (lane vdf-scope-neural2, as the
MLP member; answered only on a route holding the GPU image's member store,
core/seq_member_rows.mojo): `call.row_index` names rows of the WHOLE X and
y; with the caller's scope and pin the whole X stays resident in the scope's
"x_sequence" cache, the fold is taken on the device and CNN_FIT / CNN_PREDICT
read it in place; without a pin the fold is gathered on the host. The fold's
class codes are taken in host row tasks.

FITTED-STATE BLOCKS, in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [classes, features, blocks, arrays,
    multilabel (0 / 1)];
  1 `MEMBER_BLOCK_FAMILY` float32 1 x max_iter: the epoch loss curve;
  2 `MEMBER_BLOCK_FAMILY + 1` float32 1 x (max_iter * steps per epoch):
    every minibatch loss;
  3 + i `MEMBER_BLOCK_FAMILY + 2 + i` float32 1 x count: learned array i in
    descriptor order (per block weight (oc, c, k, k) then bias (oc), then
    the head's weight (classes, flat) and bias (classes)).
An import needs block 0 and every learned array; the two loss blocks are
optional. A curve is empty when max_iter is 0.
Under MEMBER_FIT_CHECKPOINT (FIT; lane typed-core-L7 wave 4d, the public
fit's record moved from bindings/xcnn_classifier_native_door.mojo
`cnnclf_fit`) the state also keeps the fit loop's record (`fit_loop_`), the
words Program.fit writes once after its epoch loop (FIT_LOOP_MARK), as the
EXPORT-only block `_BLOCK_LOOP` int64 1 x FIT_LOOP_WORDS (unwritten words
when max_iter is 0, as the door published them). Without the flag nothing
is kept and the block is refused, as before.

RESIDENT PREDICT: the first predict of a fitted state opens one resident
session (CNN_OPEN: every learned array uploaded once, the forward captured);
later predicts upload only the images (CNN_PREDICT), as the estimator's own
predict record does. A refit, an import and FREE close it (SESSION_CLOSE).
The session table is locked (autograd/ops_api.mojo), so members open,
predict and close in parallel workers with the GIL released.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted; the store's lock covers only mint, free and
the handle lookup. SERIAL BY NATURE: the store's bookkeeping and the
per-layer driver loops over model structure; the draws, the training and
the forward are the image's own parallel kernels.
"""
from std.memory import unsafe_memcpy
from core.device_route import DeviceRoute
from core.entry_table import EntryRef, entry_ref_unresolved
from core.member_abi import MEMBER_GIL_FREE
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_CAN_CLASSIFIER, MEMBER_CAN_STEPS, MEMBER_FIT_CHECKPOINT, MEMBER_I64,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_families import MEMBER_FAMILY_CNN
from training.mlp_member import _entropy_seed
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import shared_slot_unlock, shared_slot_try_lock
from core.member_store import MemberStore
from sequence.neural_model_ops import CNN_FIT, CNN_PREDICT, CNN_OPEN, SESSION_CLOSE  # the leaf (split-stack-nn)
from sequence.fit_loop_words import FIT_LOOP_MARK, fit_loop_words, fit_loop_ms_words
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from core.seq_member_rows import seq_rows_route, seq_rows_open, seq_rows_close, seq_rows_count
from core.member_abi import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT
from core.member_abi import MEMBER_DEVICE_X_FIT  # lane w1132: a fit's images in a slot
from core.member_abi import MEMBER_CODES_OF_PROBA  # lane w1132b
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import MemberHanded, member_handoff_route
from x_cnn.classifier_run import (
    CnnClfPlan, CnnClfFitSettings, CnnClfLayout, cnnclf_run_layout, cnnclf_run_init, cnnclf_run_check_input_dim,
    cnnclf_run_check_channels, cnnclf_run_check_setting, cnnclf_run_check_nesterov, cnnclf_run_features,
    cnnclf_run_fit_steps, cnnclf_run_fit_addresses, cnnclf_run_fit_ints, cnnclf_run_fit_floats,
    cnnclf_run_open_addresses, cnnclf_run_open_ints, cnnclf_run_check_session, cnnclf_run_predict_ints,
)

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _FIXED_WORDS = 24
comptime _SCALAR_WORDS = 5
comptime _BLOCK_CURVE = MEMBER_BLOCK_FAMILY
comptime _BLOCK_LOSSES = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_ARRAYS = MEMBER_BLOCK_FAMILY + 2
# Past every learned array's id (a model has 2 (blocks + 1) arrays).
comptime _BLOCK_LOOP = MEMBER_BLOCK_FAMILY + 4096
# `fit_loop_` itself, float64 (iterations, milliseconds) from the record above
# (EXPORT only; the C / Mojo / R attribute, core/schema/cnn.json; lane cfix-g).
comptime _BLOCK_LOOP_MS = MEMBER_BLOCK_FAMILY + 4097
# `out_activation_` (EXPORT only, by name; lane w1106i): SCALARS' word 4, 0 the softmax over the classes, 1 the logistic
# of each label
comptime _BLOCK_OUT_ACT = MEMBER_BLOCK_FAMILY + 4098
# lane wiring-rows (parity-main G17 W2; EXPORT only, as above): learned array i's shape, int64 1 x rank, at
# _BLOCK_SHAPES + i (x_cnn/classifier_run.mojo `cnnclf_run_layout(...).shapes[i]`: (oc, c, k, k), (oc,),
# (classes, features), (classes,)), made at the read into `shape_words`; never at a fit
comptime _BLOCK_SHAPES = MEMBER_BLOCK_FAMILY + 8192
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _NAME = "CNNClassifier"


struct CnnMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var fitted: Bool
    # The NEW words (hyperparameters), kept whole, and the conv widths.
    var words: List[Float64]
    var channels: List[Int]
    # The fitted state: classes, the block pool flags of the layout, every
    # learned array (descriptor order) and the loss records.
    var classes: Int
    var multilabel: Bool  # (module note, MULTILABEL) `classes` logistic outputs, one a label
    var pools: List[Int]
    var arrays: List[List[Float32]]
    var curve: List[Float32]
    var losses: List[Float32]
    var scalars: List[Float64]
    # The fit loop's record, kept under MEMBER_FIT_CHECKPOINT only.
    var loop: List[Int64]
    # `fit_loop_` as float64 (iterations, milliseconds), filled from `loop`
    # when `_BLOCK_LOOP_MS` is exported (never on a fit; V5).
    var loop_ms: List[Float64]
    # lane wiring-rows (G17 W2): the last exported learned array's shape (`_BLOCK_SHAPES`)
    var shape_words: List[Int64]
    # The resident predict session (0: none open): its id, the two scope
    # words CNN_OPEN wrote, and the entry it lives on.
    var sid: Int
    var scope0: Int
    var scope1: Int
    var session_entry: EntryRef
    # The predict claim (round 3 R3-NN; V4): one word, 0 free, 1 while a predict holds the session record above
    # (`_predict_into`). A heap word so its address stays put when the slot is copied into its chunk.
    var claim: List[Int64]

    def __init__(out self):
        self.fitted = False
        self.words = List[Float64]()
        self.channels = List[Int]()
        self.classes = 0
        self.multilabel = False
        self.pools = List[Int]()
        self.arrays = List[List[Float32]]()
        self.curve = List[Float32]()
        self.losses = List[Float32]()
        self.scalars = List[Float64]()
        self.loop = List[Int64]()
        self.loop_ms = List[Float64]()
        self.shape_words = List[Int64]()
        self.sid = 0
        self.scope0 = 0
        self.scope1 = 0
        self.session_entry = entry_ref_unresolved()
        self.claim = List[Int64](length=1, fill=Int64(0))


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as
# CnnMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals;
# FREE closes the session first, then the state's lists are freed after the unlock). V7: the store became
# MemberStoreTable[CnnMemberSlot] (generation / live moved from the slot to the store's cell); name and version moved
# together.
# V3 (audit XC, wave 6): CnnMemberSlot gained `loop` this wave (THE RULE, core/shared_slot.mojo).
# V4 (round 3 R3-NN): CnnMemberSlot gained `claim` (the predict claim word).
# V5 (lane cfix-g, 2026-12-06): CnnMemberSlot gained `loop_ms` (the exported `fit_loop_` pair).
# V8 (lane w1047, 2026-12-28): CnnMemberSlot gained `multilabel`.
comptime _STORE = MemberStore[CnnMemberSlot, "MojolearnCnnMemberStoreV8", 8,"CNN", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[CnnMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var words: List[Float64], var channels: List[Int]) raises -> Int:
    """A new state holding the NEW words and conv widths (built here, outside the store's lock)."""
    var state = CnnMemberSlot()
    state.words = words^
    state.channels = channels^
    return _STORE.mint(state^)


def _dense(view: MemberMatrix, dtype: Int, what: String) raises:
    if not view.dense_host(dtype):
        var kind = String("float32") if dtype == MEMBER_F32 else (
            String("int32") if dtype == MEMBER_I32 else String("float64"))
        raise Error("TypeError: a CNNClassifier member reads " + what + " as a dense host " + kind + " view")


def _word_int(w: _F64P, lo: Int) -> Int:
    # Two 32-bit words back to the 64-bit integer (two's complement kept).
    return Int(UInt64(Int(w[unsafe_offset=lo])) | (UInt64(Int(w[unsafe_offset=lo + 1])) << 32))


def _features(slot: _SlotP) -> Int:
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    return Int(w[unsafe_offset=1]) * Int(w[unsafe_offset=2]) * Int(w[unsafe_offset=3])


def _images(slot: _SlotP, view: MemberMatrix) raises:
    """X as images: dense host float32, one C*H*W row per image."""
    _dense(view, MEMBER_F32, "X")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var features = _features(slot)
    if view.cols != features:
        raise Error("ValueError: images do not match the model input_shape")
    if view.steps > 1 and view.steps != Int(w[unsafe_offset=1]):
        raise Error("ValueError: a CNNClassifier member reads a row as C x (H*W): x.steps is C")


def _layout(slot: _SlotP, classes: Int) -> CnnClfLayout:
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    return cnnclf_run_layout(Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]), slot[].channels,
                             classes, _word_int(w, 18))


def _plan(slot: _SlotP, n: Int) -> CnnClfPlan:
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    # (a multilabel model's class word is minus its label count: sequence/cnn_classifier_program.mojo, MULTILABEL)
    return CnnClfPlan(n, Int(w[unsafe_offset=1]), Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]),
                      -slot[].classes if slot[].multilabel else slot[].classes, Int(w[unsafe_offset=4]), Int(w[unsafe_offset=5]),
                      slot[].channels.copy(), slot[].pools.copy())


def _array_addresses(slot: _SlotP) -> List[Int]:
    var out = List[Int]()
    for i in range(len(slot[].arrays)):  # driver-loop: over the learned arrays (model structure)
        out.append(Int(slot[].arrays[i].unsafe_ptr()))
    return out^


def _close_session(slot: _SlotP) raises:
    """SESSION_CLOSE of the slot's resident predict session, if open."""
    if slot[].sid == 0:
        return
    var sid = slot[].sid
    var scope: List[Int] = [slot[].scope0, slot[].scope1]
    slot[].sid = 0
    slot[].scope0 = 0
    slot[].scope1 = 0
    var entry = XseqNeuralEntry(slot[].session_entry.call, slot[].session_entry.word)
    slot[].session_entry = entry_ref_unresolved()
    var addresses: List[Int] = [sid]
    _ = xseq_neural_run_call(entry, SESSION_CLOSE, addresses, scope, List[Float64]())


def _fit(slot: _SlotP, call: _CallP) raises:
    var route = call[].route
    if call[].fit_output != 0:
        member_unsupported(_NAME, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: a CNNClassifier member fits without sample weights")
    _images(slot, call[].x)
    var n = seq_rows_count(call)
    var multilabel = call[].y.cols > 1  # (module note, MULTILABEL)
    _dense(call[].y, MEMBER_F32 if multilabel else MEMBER_I32, "y (a label indicator)" if multilabel else "y (class codes)")
    if call[].y.rows != call[].x.rows:
        raise Error("ValueError: X and y must contain the same number of rows")
    var k = call[].classes
    if k < 1:
        raise Error("ValueError: a CNNClassifier member fit needs its class count")
    if multilabel and k != call[].y.cols:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a label indicator's class count is its column count")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    # A refit publishes new weights: the old resident session goes now.
    _close_session(slot)
    slot[].fitted = False
    var entry = XseqNeuralEntry(route.entry.call, route.entry.word)
    var layout = _layout(slot, k)
    slot[].classes = k
    slot[].multilabel = multilabel
    slot[].arrays = List[List[Float32]]()
    slot[].shape_words = List[Int64]()  # weight_shapes_ of this fit, made at its first read (`_export`)
    for i in range(len(layout.counts)):  # driver-loop: over the learned arrays (model structure)
        slot[].arrays.append(List[Float32](length=layout.counts[i], fill=0.0))
    var params = _array_addresses(slot)
    # The initial Kaiming draws (`_build`), on the model's image.
    cnnclf_run_init(entry, layout, params)
    slot[].pools = layout.pools.copy()
    var max_iter = Int(w[unsafe_offset=7])
    var batch = Int(w[unsafe_offset=6])
    var keep_loop = (call[].flags & MEMBER_FIT_CHECKPOINT) != 0
    slot[].loop = fit_loop_words() if keep_loop else List[Int64]()
    if max_iter > 0:
        var nsteps = cnnclf_run_fit_steps(n, batch)
        slot[].curve = List[Float32](length=max_iter, fill=0.0)
        slot[].losses = List[Float32](length=max_iter * nsteps, fill=0.0)
        var seed: UInt64
        if w[unsafe_offset=20] != 0.0:
            # random_state=None: the model group's fixed seed, the same
            # training stream at every fit (core/seed_none.mojo).
            seed = _entropy_seed()
        else:
            seed = UInt64(Int(w[unsafe_offset=21])) | (UInt64(Int(w[unsafe_offset=22])) << 32)
        var settings = CnnClfFitSettings(batch, max_iter, w[unsafe_offset=8] != 0.0, seed, Int(w[unsafe_offset=9]), w[unsafe_offset=10] != 0.0,
            w[unsafe_offset=11], w[unsafe_offset=12], w[unsafe_offset=13], w[unsafe_offset=14], w[unsafe_offset=15], w[unsafe_offset=16], w[unsafe_offset=17])
        # THE RESIDENT ROUTE (core/seq_member_rows.mojo): X in the scope's
        # store and the fold taken on the device (read in place by CNN_FIT),
        # or the fold gathered on the host; the fold's codes in host row tasks.
        var held = seq_rows_open(call, call[].y.cols, _NAME)
        try:
            var addresses = cnnclf_run_fit_addresses(held.x, held.y, Int(slot[].curve.unsafe_ptr()),
                Int(slot[].losses.unsafe_ptr()), params)
            var ints = cnnclf_run_fit_ints(_plan(slot, n), settings)
            if keep_loop:
                # The record's address ends the addresses and FIT_LOOP_MARK
                # the options, as the public fit passed them.
                addresses.append(Int(slot[].loop.unsafe_ptr()))
                ints.append(FIT_LOOP_MARK)
            _ = xseq_neural_run_call(entry, CNN_FIT, addresses, ints^, cnnclf_run_fit_floats(settings))
        finally:
            seq_rows_close(call, held)
        _ = held^  # the gathered words live past the run
    else:
        slot[].curve = List[Float32]()
        slot[].losses = List[Float32]()
    slot[].scalars = [Float64(k), Float64(_features(slot)), Float64(len(slot[].channels)),
        Float64(len(slot[].arrays)), 1.0 if multilabel else 0.0]
    slot[].fitted = True


def _predict_into(slot: _SlotP, call: _CallP, codes: Bool) raises:
    """One CNN_PREDICT on the slot's resident session (opened first)."""
    if not slot[].fitted:
        raise Error("NotFittedError: This CNNClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if call[].column_index.rows > 0:
        raise Error("TypeError: a CNNClassifier member reads every column of X (no column index)")
    if call[].x.rows == 0:
        # The door returns the empty result before any session (lane
        # fx-audit 17): no open, no CNN_PREDICT, nothing written.
        if call[].x.cols != _features(slot):
            raise Error("ValueError: images do not match the model input_shape")
        return
    _images(slot, call[].x)
    var n = seq_rows_count(call)
    if codes:
        _dense(call[].dst, MEMBER_I32, "the class-code buffer")
        if call[].dst.rows != n or call[].dst.cols != (slot[].classes if slot[].multilabel else 1):
            raise Error("ValueError: the class-code buffer holds one code per row of X, or one word per label of a "
                + "multilabel model")
    else:
        _dense(call[].dst, MEMBER_F32, "the probability buffer")
        if call[].dst.rows != n or call[].dst.cols != slot[].classes:
            raise Error("ValueError: the probability buffer holds one row of class probabilities per row of X")
    # THE CLAIM (round 3 R3-NN, orchestrator decision): the slot's resident session is used by ONE predict at a
    # time. One try-claim (a compare-exchange, never a wait): the winner opens the slot's session if none is open
    # and predicts on it; only a claim holder reads or writes the session record (sid, scope, entry), so no reader
    # sees it half written. A predict that loses the claim (another thread is inside this state's predict) opens a
    # PRIVATE session, predicts on it and closes it: the old door's rule for a concurrent predict (f2ed0dbf1e
    # bindings/xcnn_classifier_native_door.mojo `_run_predict`: the record was taken out of the registry, so a
    # second predict opened its own session and closed it). Before, two predicts could open two sessions (one
    # never closed) and replay on one session's scratch at once. The claim is released on every exit.
    var claim = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].claim.unsafe_ptr())
    var owned = shared_slot_try_lock(claim)
    try:
        if owned:
            if slot[].sid == 0:
                var scope = List[Int](length=2, fill=0)
                var sid = _open_session(slot, call[].route, scope)
                slot[].sid = sid
                slot[].scope0 = scope[0]
                slot[].scope1 = scope[1]
                slot[].session_entry = call[].route.entry
            _predict_on(slot, call, n, codes, slot[].sid, slot[].scope0, slot[].scope1, slot[].session_entry)
        else:
            var private_scope = List[Int](length=2, fill=0)
            var private_sid = _open_session(slot, call[].route, private_scope)
            try:
                _predict_on(slot, call, n, codes, private_sid, private_scope[0], private_scope[1],
                            call[].route.entry)
            except error:
                try:
                    _close_private(call[].route.entry, private_sid, private_scope)
                except:
                    pass  # the predict's own error is the one raised
                raise error^
            _close_private(call[].route.entry, private_sid, private_scope)
    finally:
        if owned:
            shared_slot_unlock(claim)


def _open_session(slot: _SlotP, route: DeviceRoute, mut scope: List[Int]) raises -> Int:
    """CNN_OPEN of the slot's learned arrays on `route`: the new session id; `scope` receives its two scope
    words."""
    var entry = XseqNeuralEntry(route.entry.call, route.entry.word)
    var addresses = cnnclf_run_open_addresses(Int(scope.unsafe_ptr()), _array_addresses(slot))
    return xseq_neural_run_call(entry, CNN_OPEN, addresses, cnnclf_run_open_ints(_plan(slot, 1)), List[Float64]())


def _close_private(session_entry: EntryRef, sid: Int, scope: List[Int]) raises:
    """SESSION_CLOSE of a private session `_predict_into` opened for one predict (its claim was taken)."""
    var entry = XseqNeuralEntry(session_entry.call, session_entry.word)
    var addresses: List[Int] = [sid]
    _ = xseq_neural_run_call(entry, SESSION_CLOSE, addresses, scope, List[Float64]())


def _predict_on(slot: _SlotP, call: _CallP, n: Int, codes: Bool, sid: Int, scope0: Int, scope1: Int,
                session_entry: EntryRef) raises:
    """One CNN_PREDICT of the call's rows on session `sid` (its scope words and entry)."""
    cnnclf_run_check_session(sid, 2)
    var entry = XseqNeuralEntry(session_entry.call, session_entry.word)
    # THE RESIDENT ROUTE: a store slot X carries its row width as the
    # descriptor's seventh word (sequence/cnn_classifier_program.mojo).
    var held = seq_rows_open(call, 0, _NAME)
    try:
        var addresses: List[Int] = [held.x, call[].dst.data]
        var ints = cnnclf_run_predict_ints(scope0, scope1, sid, n, codes)
        if codes and slot[].multilabel:
            ints[4] = 2  # a 0 / 1 word a label (sequence/cnn_classifier_program.mojo CNN_PREDICT_LABELS)
        if held.x < 0:
            ints.append(_features(slot))
        _ = xseq_neural_run_call(entry, CNN_PREDICT, addresses, ints, List[Float64]())
    finally:
        seq_rows_close(call, held)
    _ = held^  # the gathered words live past the run


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This CNNClassifier instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    var count = len(slot[].arrays)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= 3 + count:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member has " + String(3 + count) + " fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_CURVE:
        call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, len(slot[].curve))
    elif block == _BLOCK_LOSSES:
        call[].dst = MemberMatrix(Int(slot[].losses.unsafe_ptr()), 1, len(slot[].losses))
    elif block >= _BLOCK_ARRAYS and block < _BLOCK_ARRAYS + count:
        var i = block - _BLOCK_ARRAYS
        call[].dst = MemberMatrix(Int(slot[].arrays[i].unsafe_ptr()), 1, len(slot[].arrays[i]))
    elif block >= _BLOCK_SHAPES and block < _BLOCK_SHAPES + count:
        # lane wiring-rows (parity-main G17 W2): learned array i's shape, as origin/main's weights() shaped it
        # (bindings/xcnn_classifier_native_door.mojo:251 cnnclf_weights), from the model's own layout; once per read
        # lane rt3 (smoke a81d6963ca base / digest: "CNNClassifier: two equal fits gave digests ..." with equal
        # training digests): this read REPLACED `shape_words` with array i's shape, freeing the words the previous
        # read's view pointed at; the digest holds the views of every weight_shapes_[i] read together
        # (core/member_digest.mojo: "views of several exports are held together") and hashed freed words. Every
        # array's shape is now made once per fit or import (at the first read; `_fit` / `_import` empty it), one
        # list whose words never move, and each read is a view at array i's offset.
        var layout = _layout(slot, slot[].classes)
        var i = block - _BLOCK_SHAPES
        if len(slot[].shape_words) == 0:
            for j in range(count):  # driver-loop: over the learned arrays (model structure), once per fit
                if j < len(layout.shapes):
                    for r in range(len(layout.shapes[j])):  # small-loop(one array's extents: at most four)
                        slot[].shape_words.append(Int64(layout.shapes[j][r]))
                else:
                    slot[].shape_words.append(Int64(len(slot[].arrays[j])))
        var at = 0
        for j in range(i):  # small-loop(the arrays before i: at most 2 (blocks + 1))
            at += len(layout.shapes[j]) if j < len(layout.shapes) else 1
        var width = len(layout.shapes[i]) if i < len(layout.shapes) else 1
        call[].dst = MemberMatrix(Int(slot[].shape_words.unsafe_ptr()) + 8 * at, 1, width, MEMBER_I64)
    elif block == _BLOCK_LOOP and len(slot[].loop) > 0:
        call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()), 1, len(slot[].loop), MEMBER_I64)
    elif block == _BLOCK_LOOP_MS:
        # `fit_loop_` (lane cfix-g): the Python door's pair from the record words, owned until the next export.
        if len(slot[].loop) == 0:
            # a loaded state ran no fit loop: scikit-learn's words for an attribute it does not have
            raise Error("AttributeError: 'CNNClassifier' object has no attribute 'fit_loop_'")
        slot[].loop_ms = fit_loop_ms_words(slot[].loop)
        call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, len(slot[].loop_ms), MEMBER_F64)
    elif block == _BLOCK_OUT_ACT:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 8 * 4, 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 3 + count


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var block = call[].block
    if block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        # Any import edits the fitted words: the resident session goes.
        _close_session(slot)
        slot[].fitted = False
    if block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "a fitted block")
        if call[].x.rows * call[].x.cols != _SCALAR_WORDS:
            raise Error("ValueError: this CNNClassifier state was saved by another version of Mojolearn (it holds "
                + String(call[].x.rows * call[].x.cols) + " describing words, this version reads " + String(_SCALAR_WORDS)
                + "); fit the model again and save it with this version")
        var words = List[Float64](length=_SCALAR_WORDS, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=_SCALAR_WORDS)
        slot[].scalars = words^
        slot[].loop = List[Int64]()  # an imported state has no fit record
        var arrays = Int(slot[].scalars[3])
        if arrays != 2 * (len(slot[].channels) + 1):
            raise Error("ValueError: the CNNClassifier fitted state does not have this model's layers")
        slot[].arrays = List[List[Float32]](length=arrays, fill=List[Float32]())
    elif block == _BLOCK_LOOP or block == _BLOCK_LOOP_MS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the CNNClassifier fit loop record is not imported")
    elif block >= _BLOCK_CURVE:
        var count = call[].x.rows * call[].x.cols
        # an empty curve or loss record (a fit that kept none) exports 1 x 0: its SAVE walk carries it so (lane
        # SFIX-RESTORE); the learned arrays are checked against the layout at completion
        if count > 0 or block >= _BLOCK_ARRAYS:
            _dense(call[].x, MEMBER_F32, "a fitted block")
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        if block == _BLOCK_CURVE:
            slot[].curve = words^
        elif block == _BLOCK_LOSSES:
            slot[].losses = words^
        else:
            var i = block - _BLOCK_ARRAYS
            if i >= len(slot[].arrays):
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: import the CNNClassifier scalars block before its learned arrays")
            slot[].arrays[i] = words^
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted CNNClassifier state needs its scalars block")
    var k = Int(slot[].scalars[0])
    if call[].classes != 0:
        k = call[].classes
    if k < 1 or Int(slot[].scalars[1]) != _features(slot):
        raise Error("ValueError: the CNNClassifier fitted state does not have this model's layers")
    var layout = _layout(slot, k)
    if len(layout.counts) != len(slot[].arrays):
        raise Error("ValueError: the CNNClassifier fitted state does not have this model's layers")
    for i in range(len(layout.counts)):  # driver-loop: over the learned arrays (model structure)
        if len(slot[].arrays[i]) != layout.counts[i]:
            raise Error("ValueError: the CNNClassifier fitted state does not have this model's layers")
    slot[].classes = k
    slot[].multilabel = slot[].scalars[4] != 0.0
    slot[].scalars[0] = Float64(k)
    slot[].pools = layout.pools.copy()
    slot[].shape_words = List[Int64]()  # weight_shapes_ of the imported state, made at its first read (`_export`)
    slot[].fitted = True


def _outputs(call: _CallP, classes: Int, labels: Int = 1) raises:
    """OUTPUTS with or without a state: predict one int32 code column (`labels` of them for a fitted multilabel
    model), predict_proba float32 x classes; another operation is refused."""
    call[].classes = classes
    if call[].flags == MEMBER_OP_PREDICT:
        call[].out_cols = labels
        call[].out_dtype = MEMBER_I32
    elif call[].flags == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = classes
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported("CNNClassifier", call[].flags)


def _capabilities() -> Int:
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT
        | MEMBER_CAN_IMPORT | MEMBER_CAN_CLASSIFIER | MEMBER_CAN_STEPS)


def _new(call: _CallP) raises:
    if call[].param_count < _FIXED_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member takes at least twenty-four parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    var blocks = Int(w[unsafe_offset=23])
    if blocks < 0 or call[].param_count != _FIXED_WORDS + blocks:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member takes 24 + (conv block count) parameters")
    if w[unsafe_offset=0] != 0.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown CNN member kind")
    for i in range(1, 4):  # small-loop(the three declared image dimensions)
        cnnclf_run_check_input_dim(Int(w[unsafe_offset=i]))
    cnnclf_run_check_setting(0, Int(w[unsafe_offset=4]))
    cnnclf_run_check_setting(1, Int(w[unsafe_offset=5]))
    cnnclf_run_check_setting(2, Int(w[unsafe_offset=6]))
    cnnclf_run_check_setting(3, Int(w[unsafe_offset=7]))
    if w[unsafe_offset=9] < 0.0 or w[unsafe_offset=9] > 2.0:
        raise Error("ValueError: optimizer must be sgd, adam or adamw")
    if w[unsafe_offset=10] != 0.0:
        cnnclf_run_check_nesterov(True, w[unsafe_offset=12], w[unsafe_offset=17])
    if w[unsafe_offset=20] != 0.0 and w[unsafe_offset=20] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a CNNClassifier member's fresh-seed word is 0 or 1")
    var words = List[Float64](length=call[].param_count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=call[].param_count)
    var channels = List[Int]()
    for i in range(blocks):  # driver-loop: over the conv blocks (model structure)
        var width = Int(w[unsafe_offset=_FIXED_WORDS + i])
        cnnclf_run_check_channels(width)
        channels.append(width)
    call[].state = _mint(words^, channels^)


def _cnn_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        var rows_bits = 0
        if call[].state != 0:
            var kept = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
            if not kept[].multilabel:
                # (lane w1132b) predict is the first largest of the probabilities it would answer
                # (sequence/cnn_classifier_program.mojo `_codes_of`, over the same words)
                rows_bits = MEMBER_CODES_OF_PROBA
        # THE RESIDENT ROUTE (core/seq_member_rows.mojo): a route holding the
        # image's member store reads a fold's rows of the whole X.
        if seq_rows_route(call[].route):
            rows_bits |= MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            if member_handoff_route(call[].route):
                # a hand-off X (lane w833; core/seq_member_rows.mojo adopts its slot) and dst (lane w1041;
                # sequence/cnn_classifier_program.mojo `_resident_predict`)
                rows_bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
                # (lane w1132) and a fit's images: the store takes the slot's words device to device and CNN_FIT reads them
                # there, as a fold's (`_fit`; sequence/seq_x_slot.mojo). It keeps none; y is a host array
                rows_bits |= MEMBER_DEVICE_X_FIT
        return _capabilities() | rows_bits
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS and call[].state == 0:
        # No state: answer from the words, as a state fitted on them would.
        _outputs(call, call[].classes)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FREE:
        try:
            _close_session(slot)
        except:
            pass  # FREE never raises; the session table drops it with the image
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict_into(slot, call, True)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _predict_into(slot, call, False)
    elif operation == MEMBER_OP_OUTPUTS:
        _outputs(call, slot[].classes if slot[].fitted else call[].classes,
                 slot[].classes if (slot[].fitted and slot[].multilabel) else 1)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_NAME, operation)
    return 0


def cnn_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of CNNClassifier (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var call = member_call_at(address)
        var handed = MemberHanded(call, operation, _NAME, False, True)
        var left = MemberHandedDst(call, operation)
        var word = 0
        try:
            left.refuse(_NAME, operation == MEMBER_OP_PREDICT)
            left.open_slot(call)
            word = _cnn_member(operation, address)
        finally:
            left.close(call)
            handed.close(call)
        if operation == MEMBER_OP_CAPABILITIES and word != 0:
            # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device, 2026-12-09; was none): the store
            # has its lock; a state's sequence session is its own (`session_entry`), the sequence image's registries
            # are locked (as mlp's) and the x_cnn context (x_cnn/device.mojo X_CNN_CONTEXT) is published once and used
            # under the device-work lock; the old door's "GIL held" steps copied the caller's arrays. No other state is
            # reached. So its C calls take no process lock.
            word |= MEMBER_GIL_FREE
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def cnn_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's CNN member entry. One line in each
    `_mojolearn_x_sequence` image's module initialization, after its glue
    entry is published. A build with no GPU vendor (`vendor` < 0) publishes
    nothing."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_CNN](mode, vendor, publisher, cnn_member_v2)
