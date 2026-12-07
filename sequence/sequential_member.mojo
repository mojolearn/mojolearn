# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""SEQUENTIAL AS A MEMBER OF THE C LIBRARY (family 63 NN_SEQUENTIAL, kind 0; lane NN2a, 2026-12-07;
docs/plans/C_LIBRARY_NN_SURFACE.md 1, 4.2, 5, 8, 12 row C7). `mojolearn.Sequential` made by name
(core/schema/nn_sequential.json), built by its layer methods, compiled, fitted and predicted through the generic
member calls, with no Python object and no table a Python image publishes.

ONE BODY. The fit and the predict are the model entry's own requests (autograd/model_descriptor.mojo
`model_request_execute`, reached through the entry `model_native_v1` of the library's column:
sequence/model_host_dispatch.mojo on the CPU column, sequence/model_device_dispatch.mojo on a GPU column), built from
the same words the Python door builds (bindings/sequential_execution_pack.mojo `sequential_fit` :125-370,
`sequential_forward` :808-883, `sequential_predict` :891-926): the program and layer scalars of the description
(autograd/sequential_describe.mojo `seq_program`), the fit's integer options and float words, the CastIn records of
X and y as the caller gave them. So a C fit and a Python fit of the same model on the same column give the same bits.

ROUTE SLOTS (core/member_route_rows_nn2a.mojo): `entry` the model entry of the column; its `word` 0 (a private call
workspace per descriptor call, as the CNN member's route).

NEW WORDS (core/schema/nn_sequential.json packs them): [0] kind 0; [1] the input_shape's dimension count (0: None);
[2 ..] its dimensions (autograd/sequential_admit.mojo `sequential_shape_hook`).

METHODS (op TRANSFORM with the query in `call.block` and MEMBER_FAMILY_QUERY; X-less; their option words at
`call.params` with MEMBER_FIT_OPTIONS):
  queries 0 .. 106 the layer methods (autograd/sequential_admit.mojo THE QUERIES): the words the layer hook packed
    (autograd/sequential_admit.mojo FORMS), or none for a layer without arguments (its code by query); appended
    to the description (`seq_add_form`). The containers (29, 30, 83, 88, 89) are c_pending in the schema.
  query 108 compile: the compile words (autograd/sequential_compile_admit.mojo), kept whole; a later fit reads them.
Each answers nothing (Python returns the model; the adapter returns its own object).

FIT (MEMBER_FIT_OPTIONS words, core/schema/nn_sequential.json fit): [0] epochs; [1] batch_size given; [2] batch_size;
[3] shuffle given; [4] shuffle; [5] [6] seed (split32); [7] resume; [8] restore_best_weights. X as the caller gave it
(MEMBER_X_AS_GIVEN: a CastIn of its dtype, as the door's x snapshot; `x.steps` > 1 a rank-3 X); y as given
(MEMBER_Y_AS_GIVEN): a classification loss (cross_entropy, nll, bce_with_logits, multi_margin) takes its labels as
they are and the model entry sorts them (MODEL_FIT_LABELS: `classes_` in y's dtype), any other loss its targets.
validation_data, lengths, target_lengths, source, steps and graph are c_pending keywords (refused when given).

PREDICT / PREDICT_PROBA (MEMBER_FIT_OPTIONS words: [0] 1: dtype='float16' (the fp16 autocast plan; the output stays
float32, as the door's)): the door's forward, transform 0 (regression: n x n_outputs float32), 4 / 5 (the labels of a
classifier, in `classes_`' dtype, MODEL_PREDICT_LABELS), 1 (softmax) / 3 (two-column sigmoid) for probabilities. The
predict names the state's resident weight block (owner = the slot's address, token = a new number at each fit:
autograd/model_descriptor.mojo MODEL_RESIDENT_F32_MARK / MODEL_RESIDENT_MARK), so a GPU column uploads the parameters
once and the CPU column reads them in place, as the door's predict record does (Care row C7); FREE posts the
owner's death (sequence/perf3_seq_resident_words.mojo).

EXPORT BLOCKS: `MEMBER_BLOCK_SCALARS` float64 [n_iter_, n_features_in_, n_outputs_, classes, epochs run];
FAMILY params_ (float32); FAMILY+1 loss_curve_ (float32, n_iter_ values); FAMILY+2 optimizer_m_; FAMILY+3
optimizer_v_; FAMILY+4 classes_ (the labels' dtype); FAMILY+5 optimizer_w_ (float32; empty for every optimizer
but centered rmsprop); FAMILY+6 fit_loop_ (float64 (epochs, ms)); FAMILY+7 the description's records (float64
n_layers x 10: code, a0, a1, f, args) for `layers`' C form.

THE STORE: a process slot by name, `MojolearnSequentialMemberStoreV1` (fixed chunks; a slot never moves; the lock
covers mint, free and lookup only). SECOND BINARY: compiled into the C library only; it publishes nothing to a Python
image and reads no slot a Python image writes except the resident store of the column's model entry (keyed by this
slot's address, a word no Python model shares: a Python model's owner word is its identity key). SERIAL BY NATURE:
the store's bookkeeping and the description's driver loops; the training and the forward are the entry's own parallel
kernels.

Care: per fit and per predict, the words the door builds once a call (a program of a few words per layer, the
option lists): the door rebuilds the program when the layers change and caches it; here it is rebuilt from the
records once a call (a pass over the layers: model structure, never data). Nothing per row, batch or epoch here.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
    MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_TRANSFORM,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_EXPORT, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_STEPS, MEMBER_CAN_MULTI_OUTPUT, MEMBER_X_AS_GIVEN, MEMBER_Y_AS_GIVEN,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_FIT_OPTIONS, MEMBER_FAMILY_QUERY,
    MEMBER_HOME_HOST, member_call_from_spans, member_unsupported, member_dtype_bytes,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from autograd.model import FIT_STATE_WORDS
from autograd.model_execution import model_counts_native
from autograd.model_descriptor import (
    MODEL_FIT, MODEL_FIT_LABELS, MODEL_PREDICT, MODEL_PREDICT_LABELS, FIT_STATE3_MARK, MODEL_RESIDENT_MARK,
    MODEL_RESIDENT_F32_MARK, model_descriptor_words,
)
from autograd.model import OUT_AUTOCAST_F16
from autograd.nn_optim import NN_SCHED_ARGS, NN_TRAIN_MARK, NN_TRAIN_WORDS, nn_opt_keeps_third
from autograd.nn_losses3_ops import NN_LOSS_MARK, NN_LOSS_WORDS
from sequence.fit_loop_words import FIT_LOOP_MARK, fit_loop_words, fit_loop_ms_words
from sequence.xseq_neural_run import XseqNeuralEntry, xseq_neural_run_call
from sequence.perf3_seq_resident_words import seq_resident_token, seq_resident_owner_died
from autograd.sequential_describe import (
    SeqDesc, seq_add_form, seq_append, seq_program, seq_sample_shape, seq_unet, seq_language_model,
    SEQ_UNET_OUTPUT_MARK,
)
from autograd.sequential_admit import (
    SEQ_QUERY_LAYERS_END, SEQ_QUERY_LAYERS, SEQ_QUERY_COMPILE, SEQ_QUERY_ADD, SEQ_SPEC_CONV3D, SEQ_SPEC_AFNO2D,
    SEQ_SPEC_WORDS, SEQ_UNET_FORM, SEQ_UNET_WORDS, seq_query_bare_code,
)
from autograd.sequential_compile_admit import (
    SEQ_COMPILE_WORDS, SEQ_C_LOSS, SEQ_C_REDUCTION, SEQ_C_OPT, SEQ_C_FLAGS, SEQ_C_SCHED, SEQ_C_STEP_SIZE,
    SEQ_C_NO_CHANGE, SEQ_C_LR, SEQ_C_F1, SEQ_C_F2, SEQ_C_EPS, SEQ_C_WD, SEQ_C_F7, SEQ_C_TOL, SEQ_C_GAMMA, SEQ_C_SCALAR,
    SEQ_C_SCHED_ARGS, SEQ_C_TRAIN, SEQ_C_LOSS_WORDS, SEQ_LOSS_CROSS_ENTROPY, SEQ_LOSS_NLL, SEQ_LOSS_BCE_WITH_LOGITS,
    SEQ_LOSS_MULTI_MARGIN, SEQ_LOSS_TOKEN_CROSS_ENTROPY, SEQ_LOSS_CTC, SEQ_LOSS_DICE, SEQ_LOSS_DICE_CE, SEQ_LM_FORM,
    SEQ_LM_DIMS, SEQ_LM_WORDS,
)

comptime _NAME = "Sequential"
comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _NEW_FIXED = 2
# ---- the fit's option words (module note)
comptime _FW_EPOCHS = 0
comptime _FW_BATCH_GIVEN = 1
comptime _FW_BATCH = 2
comptime _FW_SHUFFLE_GIVEN = 3
comptime _FW_SHUFFLE = 4
comptime _FW_SEED = 5
comptime _FW_RESUME = 7
comptime _FW_RESTORE_BEST = 8
comptime _FIT_WORDS = 9
# ---- the export blocks (module note)
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_CURVE = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_M = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_V = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_CLASSES = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_W = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_LOOP_MS = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_LAYERS = MEMBER_BLOCK_FAMILY + 7
comptime _BLOCKS = 9
comptime _MEMBER_F16 = 6  # THE ONE DTYPE TABLE's float16 code (core/member_abi.mojo, capi MOJOLEARN_DTYPE_F16)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


struct SeqMemberSlot(Copyable, Movable, Defaultable):
    var generation: Int
    var live: Bool
    var fitted: Bool
    # a layer specification's state (family NN_LAYER kinds 17 .. 21): its words are the core record's (Sequential.add
    # reads them through the handle); the slot keeps nothing else
    var spec: Bool
    # the model: its description and its compile words (empty: not compiled)
    var desc: SeqDesc
    var compiled: List[Float64]
    # the fitted state (the door's fields of the same names)
    var params: List[Float32]
    var moment: List[Float32]
    var variance: List[Float32]
    var third: List[Float32]
    var fit_state: List[Int64]
    var curve: List[Float32]
    var n_iter: Int
    var epochs_run: Int
    var n_features: Int
    var n_outputs: Int
    var sample: List[Int]
    var ranked: Bool
    var fit_loss: Int
    var target: Int
    var batch: Int
    var shuffle: Bool
    # classes_: the labels' bytes in their dtype (`class_dtype` a MEMBER code), `class_count` of them
    var classes: List[UInt8]
    var class_dtype: Int
    var class_count: Int
    var loop: List[Int64]
    var loop_ms: List[Float64]
    var scalars: List[Float64]
    var layer_words: List[Float64]
    # the resident weight block (module note): `token` names the current params; `named` a predict named it
    var token: Int
    var named: Bool

    def __init__(out self):
        self.generation = 0
        self.live = False
        self.fitted = False
        self.spec = False
        self.desc = SeqDesc()
        self.compiled = List[Float64]()
        self.params = List[Float32]()
        self.moment = List[Float32]()
        self.variance = List[Float32]()
        self.third = List[Float32]()
        self.fit_state = List[Int64]()
        self.curve = List[Float32]()
        self.n_iter = 0
        self.epochs_run = 0
        self.n_features = 0
        self.n_outputs = 0
        self.sample = List[Int]()
        self.ranked = False
        self.fit_loss = -1
        self.target = 0
        self.batch = 32
        self.shuffle = True
        self.classes = List[UInt8]()
        self.class_dtype = MEMBER_I64
        self.class_count = 0
        self.loop = List[Int64]()
        self.loop_ms = List[Float64]()
        self.scalars = List[Float64]()
        self.layer_words = List[Float64]()
        self.token = 0
        self.named = False


struct SeqMemberStore(Defaultable, Movable):
    var synchronization: List[Int64]
    var chunks: List[List[SeqMemberSlot]]
    var free: List[Int]
    var count: Int

    def __init__(out self):
        self.synchronization = List[Int64](length=2, fill=0)
        self.chunks = List[List[SeqMemberSlot]]()
        self.free = List[Int]()
        self.count = 0


comptime _STORE = SharedSlot[SeqMemberStore, "MojolearnSequentialMemberStoreV1", 1]
comptime _SlotP = MutPointer[SeqMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _slot_address(index: Int) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    return Int(store[].chunks[index // _CHUNK].unsafe_ptr()) + (index % _CHUNK) * size_of[SeqMemberSlot]()


def _mint(var desc: SeqDesc, spec: Bool = False) raises -> Int:
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
        else:
            if store[].count >= _INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn: too many live Sequential member states")
            if store[].count == len(store[].chunks) * _CHUNK:
                store[].chunks.append(List[SeqMemberSlot](length=_CHUNK, fill=SeqMemberSlot()))
            index = store[].count
            store[].count += 1
        var slot = _SlotP(unsafe_from_address=_slot_address(index))
        slot[].generation += 1
        slot[].live = True
        slot[].fitted = False
        slot[].spec = spec
        slot[].desc = desc^
        slot[].compiled = List[Float64]()
        slot[].token = 0
        slot[].named = False
        return slot[].generation * _INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def _lookup(handle: Int, release: Bool) raises -> Int:
    """The slot address of a live handle; a released, foreign or made-up handle is refused, never read stale."""
    var store = _STORE.get_or_create_ptr()
    var lock = rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].synchronization.unsafe_ptr())
    shared_slot_lock(lock)
    try:
        var index = handle % _INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= store[].count:
            raise Error("NotFittedError: this member state was released or never created")
        var address = _slot_address(index)
        var slot = _SlotP(unsafe_from_address=address)
        if not slot[].live or slot[].generation != handle // _INDEX_SPAN:
            raise Error("NotFittedError: this member state was released or never created")
        if release:
            slot[].live = False
            slot[].fitted = False
            slot[].desc = SeqDesc()
            slot[].compiled = List[Float64]()
            slot[].params = List[Float32]()
            slot[].moment = List[Float32]()
            slot[].variance = List[Float32]()
            slot[].third = List[Float32]()
            slot[].fit_state = List[Int64]()
            slot[].curve = List[Float32]()
            slot[].classes = List[UInt8]()
            slot[].loop = List[Int64]()
            slot[].layer_words = List[Float64]()
            slot[].token = 0
            if slot[].named:
                slot[].named = False
                seq_resident_owner_died(address)
            store[].free.append(index)
        return address
    finally:
        shared_slot_unlock(lock)


# ---------------------------------------------------------------------------------------------------------------
# the inputs (the door's x snapshot / sequential_descriptor: a CastIn of the caller's array as it is)


def _cast_kind(dtype: Int) raises -> Tuple[Int, Int]:
    """(CAST_KIND_*, item size) of a MEMBER dtype code (core/cast_in.mojo's accepted element types)."""
    if dtype == MEMBER_F32:
        return (CAST_KIND_FLOAT, 4)
    if dtype == MEMBER_F64:
        return (CAST_KIND_FLOAT, 8)
    if dtype == _MEMBER_F16:
        return (CAST_KIND_FLOAT, 2)
    if dtype == MEMBER_I32:
        return (CAST_KIND_SIGNED, 4)
    if dtype == MEMBER_I64:
        return (CAST_KIND_SIGNED, 8)
    if dtype == MEMBER_I8:
        return (CAST_KIND_SIGNED, 1)
    if dtype == MEMBER_U8:
        return (CAST_KIND_UNSIGNED, 1)
    if dtype == MEMBER_U32:
        return (CAST_KIND_UNSIGNED, 4)
    raise Error("TypeError: Sequential reads bool, integer, float16, float32 or float64 arrays; got dtype code "
        + String(dtype))


def _cast_in(view: MemberMatrix, what: String) raises -> CastIn:
    """The caller's row-major host view as a CastIn (no copy: the model entry reads it in place)."""
    if view.home != MEMBER_HOME_HOST:
        raise Error("TypeError: a Sequential member reads " + what + " as a host array")
    var kind_size = _cast_kind(view.dtype & 255)
    var item = kind_size[1]
    var first = view.data + view.offset * view.stride * item
    return CastIn(first, kind_size[0], item, view.rows, view.cols, view.stride * item, item)


def _dims(view: MemberMatrix) -> List[Int]:
    """X's shape (n first): a rank-3 X (x.steps > 1) is n x steps x (cols / steps)."""
    var dims: List[Int] = [view.rows]
    if view.steps > 1:
        dims.append(view.steps)
        dims.append(view.cols // view.steps)
    else:
        dims.append(view.cols)
    return dims^


def _classifying(loss: Int) -> Bool:
    """The door's classification losses (labels in, classes_ out)."""
    return (loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_BCE_WITH_LOGITS or loss == SEQ_LOSS_NLL
            or loss == SEQ_LOSS_MULTI_MARGIN)


def _seg(slot: _SlotP) -> Bool:
    """The door's `_segmentation_admitted`: compiled with dice / dice_ce, or (not compiled) a UNet builder's final
    convolution mark."""
    if len(slot[].compiled) == 0:
        var n = len(slot[].desc.layers)
        return n > 0 and slot[].desc.layers[n - 1].f == SEQ_UNET_OUTPUT_MARK
    var loss = Int(slot[].compiled[SEQ_C_LOSS])
    return loss == SEQ_LOSS_DICE or loss == SEQ_LOSS_DICE_CE


def _program(slot: _SlotP, width: Int, mut program: List[Int], mut scalars: List[Float64]):
    seq_program(slot[].desc, width, slot[].sample, slot[].ranked, _seg(slot), program, scalars)


def _options(call: _CallP) -> Tuple[Int, Int]:
    """The call's option words (address, count): MEMBER_FIT_OPTIONS's, or none."""
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].params != 0:
        return (call[].params, call[].param_count)
    return (0, 0)


# ---------------------------------------------------------------------------------------------------------------
# the methods


def _transform(slot: _SlotP, call: _CallP) raises:
    """A layer method or compile (module note)."""
    if (call[].flags & MEMBER_FAMILY_QUERY) == 0:
        member_unsupported(_NAME, MEMBER_OP_TRANSFORM)
    var query = call[].block
    var o = _options(call)
    var words = List[Float64](capacity=o[1])
    if o[1] > 0:
        var src = _F64P(unsafe_from_address=o[0])
        for k in range(o[1]):  # small-loop(the method's option words)
            words.append(src[k])
    if slot[].spec:
        raise Error("AttributeError: a layer specification has no Sequential methods (add it to a Sequential)")
    if (query >= 0 and query < SEQ_QUERY_LAYERS_END) or query == SEQ_QUERY_ADD:
        if len(words) == 0:
            var code = seq_query_bare_code(query)
            if code < 0:
                raise Error("RuntimeError: mojolearn core: Sequential layer method " + String(query)
                    + " packed no words")
            _ = seq_append(slot[].desc, code, 0, 0, 0.0, List[Int](length=6, fill=0))
        else:
            seq_add_form(slot[].desc, words)
        slot[].layer_words = List[Float64]()  # `layers`' export is rebuilt at its next read
        return
    if query == SEQ_QUERY_LAYERS:
        # `layers`: its RESULT is the export block _BLOCK_LAYERS, read right after this call
        _layers_words(slot)
        return
    if query == SEQ_QUERY_COMPILE:
        if len(words) < SEQ_COMPILE_WORDS:
            raise Error("RuntimeError: mojolearn core: Sequential.compile packed " + String(len(words))
                + " words, not " + String(SEQ_COMPILE_WORDS))
        slot[].compiled = words^
        return
    raise Error("member ABI: Sequential has no method query " + String(query))


def _fit_scalars(slot: _SlotP, layer_scalars: List[Float64]) -> List[Float64]:
    """The fit's float words (the door's `_sequential_fit_scalars`, :402-458, without parameter groups): the nine
    option floats, one per layer, then the schedule's words, the training words and the loss words behind their
    marks when compile stored them."""
    ref c = slot[].compiled
    var out: List[Float64] = [c[SEQ_C_LR], c[SEQ_C_F1], c[SEQ_C_F2], c[SEQ_C_EPS], c[SEQ_C_WD], c[SEQ_C_F7],
                              c[SEQ_C_TOL], c[SEQ_C_GAMMA], c[SEQ_C_SCALAR]]
    for k in range(len(layer_scalars)):  # driver-loop: over the layers' scalars (model structure)
        out.append(layer_scalars[k])
    # the schedule's argument words are always kept by compile (the door's `sched_args` tuple, never None after a
    # compile of this door): they follow the layers'
    for k in range(NN_SCHED_ARGS):  # small-loop(8: the schedule's argument words)
        out.append(c[SEQ_C_SCHED_ARGS + k])
    if c[SEQ_C_TRAIN] != 0.0:
        out.append(Float64(NN_TRAIN_MARK))
        for k in range(NN_TRAIN_WORDS - 1):  # small-loop(3: the training words)
            out.append(c[SEQ_C_TRAIN + 1 + k])
    if c[SEQ_C_LOSS_WORDS] != 0.0:
        out.append(Float64(NN_LOSS_MARK))
        for k in range(NN_LOSS_WORDS - 1):  # small-loop(3: the loss words)
            out.append(c[SEQ_C_LOSS_WORDS + 1 + k])
    return out^


def _fit(slot: _SlotP, call: _CallP) raises:
    """The door's `sequential_fit` (array form; module note)."""
    if len(slot[].desc.layers) == 0:
        raise Error("ValueError: add at least one layer before fit")
    if len(slot[].compiled) == 0:
        raise Error("ValueError: call compile before fit")
    var o = _options(call)
    if o[1] < _FIT_WORDS:
        raise Error("RuntimeError: mojolearn core: Sequential.fit packed " + String(o[1]) + " option words, not "
            + String(_FIT_WORDS))
    var w = _F64P(unsafe_from_address=o[0])
    if w[_FW_RESTORE_BEST] != 0.0:
        raise Error("ValueError: restore_best_weights requires validation_data")
    var resume = w[_FW_RESUME] != 0.0
    if resume and len(slot[].fit_state) == 0:
        raise Error("ValueError: resume=True continues an earlier fit: call fit (or from_checkpoint) first")
    var batch = Int(w[_FW_BATCH]) if w[_FW_BATCH_GIVEN] != 0.0 else (slot[].batch if resume else 32)
    var shuffle = (w[_FW_SHUFFLE] != 0.0) if w[_FW_SHUFFLE_GIVEN] != 0.0 else (slot[].shuffle if resume else True)
    var epochs = Int(w[_FW_EPOCHS])
    if epochs < 1 or batch < 1:
        raise Error("ValueError: epochs and batch_size must be >= 1")
    var seed_lo = Int(w[_FW_SEED])
    var seed_hi = Int(w[_FW_SEED + 1])
    ref x = call[].x
    var xd = _cast_in(x, "X")
    var n = x.rows
    var d = x.cols
    if resume and d != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    var sample = List[Int]()
    var ranked = seq_sample_shape(slot[].desc, _dims(x), sample)
    if resume and (ranked != slot[].ranked or sample != slot[].sample):
        raise Error("ValueError: resume=True takes inputs of the shape the model was fitted on")
    var program = List[Int]()
    var layer_scalars = List[Float64]()
    seq_program(slot[].desc, 0 if ranked else d, sample, ranked, _seg(slot), program, layer_scalars)
    var counts = model_counts_native(program, layer_scalars)
    var n_params = counts[0]
    var n_out = counts[1]
    ref c = slot[].compiled
    var loss = Int(c[SEQ_C_LOSS])
    # the targets (the door's `sequential_targets`, :84-122)
    ref y = call[].y
    if not y.given():
        raise Error("TypeError: Sequential.fit() missing 1 required positional argument: 'y'")
    var classification = _classifying(loss)
    var yd = _cast_in(y, "y")
    if y.rows != n or (classification and y.cols != 1):
        raise Error("ValueError: y must hold one target row per input sample")
    var target = 0
    var classes = List[UInt8]()
    var class_dtype = y.dtype & 255
    if loss != SEQ_LOSS_TOKEN_CROSS_ENTROPY and loss != SEQ_LOSS_CTC:
        if classification:
            target = 2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 1
            classes = List[UInt8](length=n * yd.itemsize, fill=0)
        elif y.cols != n_out:
            raise Error("ValueError: y has " + String(y.cols) + " outputs but the model has " + String(n_out))
    # the fit's buffers (the door's `_sequential_fit_buffers`, :373-399)
    var keeps = nn_opt_keeps_third(Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]))
    var params = List[Float32]()
    var moment = List[Float32]()
    var variance = List[Float32]()
    var fit_state = List[Int64]()
    var third = List[Float32]()
    var curve: List[Float32]
    var previous = 0
    if resume:
        # the fitted buffers are continued in place, as the door's resume reads and writes params_ and the optimizer
        # state of the model: taken out of the slot (no copy) and put back on a refusal
        swap(params, slot[].params)
        swap(moment, slot[].moment)
        swap(variance, slot[].variance)
        swap(fit_state, slot[].fit_state)
        if keeps:
            swap(third, slot[].third)
            if len(third) != n_params:
                third = List[Float32](length=n_params, fill=0.0)
        curve = List[Float32](length=slot[].n_iter + epochs, fill=0.0)
        if len(slot[].curve) > 0:
            previous = Int(slot[].curve.unsafe_ptr())
    else:
        params = List[Float32](length=n_params, fill=0.0)
        moment = List[Float32](length=n_params, fill=0.0)
        variance = List[Float32](length=n_params, fill=0.0)
        fit_state = List[Int64](length=FIT_STATE_WORDS, fill=0)
        if keeps:
            third = List[Float32](length=n_params, fill=0.0)
        curve = List[Float32](length=epochs, fill=0.0)
    var ip: List[Int] = [n, loss + 256 * Int(c[SEQ_C_REDUCTION]), target, Int(c[SEQ_C_OPT]), Int(c[SEQ_C_FLAGS]),
                         Int(c[SEQ_C_SCHED]), Int(c[SEQ_C_STEP_SIZE]), batch, epochs, 1 if shuffle else 0, seed_lo,
                         seed_hi, Int(c[SEQ_C_NO_CHANGE]), 0 if resume else 1, 1 if resume else 0]
    var addresses: List[Int] = [0, 0, Int(params.unsafe_ptr()), Int(curve.unsafe_ptr()), Int(moment.unsafe_ptr()),
                                Int(variance.unsafe_ptr()), Int(fit_state.unsafe_ptr()), previous]
    var sources: List[CastIn] = [xd, yd]
    var scalars = _fit_scalars(slot, layer_scalars)
    var loop = fit_loop_words()
    if keeps:
        addresses.append(Int(third.unsafe_ptr()))
        ip.append(FIT_STATE3_MARK)
    addresses.append(Int(loop.unsafe_ptr()))
    ip.append(FIT_LOOP_MARK)
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    var n_iter = 0
    var class_count = List[Int](length=1, fill=0)
    var words = List[Int]()
    try:
        if target != 0:
            words = model_descriptor_words(program, ip, sources, Int(classes.unsafe_ptr()), n_out, target,
                                           Int(class_count.unsafe_ptr()))
            n_iter = xseq_neural_run_call(entry, MODEL_FIT_LABELS, addresses, words, scalars)
        else:
            words = model_descriptor_words(program, ip, sources)
            n_iter = xseq_neural_run_call(entry, MODEL_FIT, addresses, words, scalars)
    except error:
        if resume:
            # the continued buffers go back to the state (the door's model keeps its arrays on a refusal)
            swap(params, slot[].params)
            swap(moment, slot[].moment)
            swap(variance, slot[].variance)
            swap(fit_state, slot[].fit_state)
            if keeps:
                swap(third, slot[].third)
        raise error^
    # every buffer the entry read or wrote is named after the call (AGENTS.md part 6: a local is freed at its last
    # named use)
    _ = previous
    _ = third.unsafe_ptr()
    _ = loop.unsafe_ptr()
    _ = classes.unsafe_ptr()
    _ = class_count.unsafe_ptr()
    _ = curve.unsafe_ptr()
    _ = params.unsafe_ptr()
    _ = moment.unsafe_ptr()
    _ = variance.unsafe_ptr()
    _ = fit_state.unsafe_ptr()
    # the fitted fields (the door :342-370)
    if target != 0:
        var count = class_count[0]
        classes.resize(count * yd.itemsize, 0)
        slot[].class_count = count
        slot[].class_dtype = class_dtype
    else:
        slot[].class_count = 0
    slot[].classes = classes^
    slot[].params = params^
    slot[].moment = moment^
    slot[].variance = variance^
    slot[].third = third^
    slot[].fit_state = fit_state^
    slot[].curve = curve^
    slot[].n_iter = n_iter
    slot[].epochs_run = n_iter
    slot[].loop = loop^
    slot[].sample = sample^
    slot[].ranked = ranked
    slot[].n_features = d
    slot[].n_outputs = n_out
    slot[].fit_loss = loss
    slot[].target = target
    slot[].batch = batch
    slot[].shuffle = shuffle
    slot[].scalars = [Float64(n_iter), Float64(d), Float64(n_out), Float64(slot[].class_count), Float64(n_iter)]
    # the resident block of the old weights is never read again: a new token names the new ones (the door's
    # sequential_resident_drop)
    slot[].token = seq_resident_token()
    slot[].fitted = True


def _predict(slot: _SlotP, call: _CallP, proba: Bool) raises:
    """The door's `sequential_predict` / `sequential_forward` (:808-926; module note), its refusals in its order: the
    loss's (a model never fitted has none), then the fitted check, then X's."""
    var half = False
    var o = _options(call)
    if o[1] > 0:
        half = _F64P(unsafe_from_address=o[0])[0] != 0.0
    var loss = slot[].fit_loss if slot[].fitted else -1
    var classifier = _classifying(loss)
    var transform = 0
    var width = slot[].n_outputs
    var labels = False
    if proba:
        if loss == SEQ_LOSS_CROSS_ENTROPY or loss == SEQ_LOSS_NLL:
            transform = 1
        elif loss == SEQ_LOSS_BCE_WITH_LOGITS:
            transform = 3
            width = 2
        else:
            raise Error("ValueError: predict_proba needs a model fitted with cross_entropy, nll or bce_with_logits")
    elif classifier:
        transform = 5 if loss == SEQ_LOSS_BCE_WITH_LOGITS else 4
        width = 1
        labels = True
    if not slot[].fitted:
        raise Error("ValueError: call fit before predict")
    ref x = call[].x
    var dims = _dims(x)
    if not slot[].ranked and len(dims) != 2:
        raise Error("ValueError: X must be a 2-D array of shape (n_samples, n_features)")
    if slot[].ranked and len(dims) > 2:
        var same = len(dims) - 1 == len(slot[].sample)
        if same:
            for k in range(1, len(dims)):  # small-loop(the sample's rank)
                if dims[k] != slot[].sample[k - 1]:
                    same = False
        if not same:
            raise Error("ValueError: X samples have a different shape from the fitted model")
    if x.cols != slot[].n_features:
        raise Error("ValueError: X has a different feature count from the fitted model")
    var n = x.rows
    ref dst = call[].dst
    if dst.rows != n or (dst.cols != width and not (labels and dst.cols == 1)):
        raise Error("ValueError: the Sequential output buffer holds " + String(width) + " values per row of X")
    var program = List[Int]()
    var layer_scalars = List[Float64]()
    _program(slot, 0 if slot[].ranked else slot[].n_features, program, layer_scalars)
    var sources: List[CastIn] = [_cast_in(x, "X")]
    var flag = OUT_AUTOCAST_F16 if half else 0
    var options: List[Int] = [n, 4096, transform + flag]
    var addresses: List[Int]
    if labels:
        if (dst.dtype & 255) != slot[].class_dtype:
            raise Error("TypeError: a Sequential classifier writes its labels in the dtype of classes_ (code "
                + String(slot[].class_dtype) + ")")
        addresses = [0, Int(slot[].params.unsafe_ptr()), Int(slot[].classes.unsafe_ptr()), dst.data]
        options.append(slot[].class_count)
        options.append(member_dtype_bytes(slot[].class_dtype))
    else:
        if (dst.dtype & 255) != MEMBER_F32:
            raise Error("TypeError: a Sequential member writes float32 outputs")
        addresses = [0, Int(slot[].params.unsafe_ptr()), dst.data]
    # the resident weight block of the current parameters (module note)
    options.append(_slot_word(slot))
    options.append(slot[].token)
    options.append(len(slot[].params))
    options.append(MODEL_RESIDENT_MARK if half else MODEL_RESIDENT_F32_MARK)
    slot[].named = True
    var words = model_descriptor_words(program, options, sources)
    var entry = XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)
    _ = xseq_neural_run_call(entry, MODEL_PREDICT_LABELS if labels else MODEL_PREDICT, addresses, words,
                             layer_scalars)
    _ = slot[].params.unsafe_ptr()


def _slot_word(slot: _SlotP) -> Int:
    """The resident block's owner word: this slot's address (never reused while the block lives: FREE posts its
    death)."""
    return Int(slot)


def _layers_words(slot: _SlotP):
    """The description's records as float64 rows of ten (code, a0, a1, f, args), for `layers`' C form."""
    ref layers = slot[].desc.layers
    var out = List[Float64](capacity=10 * len(layers))
    for k in range(len(layers)):  # driver-loop: over the layers (model structure)
        ref l = layers[k]
        out.append(Float64(l.code))
        out.append(Float64(l.a0))
        out.append(Float64(l.a1))
        out.append(l.f)
        for j in range(6):  # small-loop(the six argument words)
            out.append(Float64(l.args[j]))
    slot[].layer_words = out^


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one block (module note); the slot owns the words until its next fit, method or free."""
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= _BLOCKS:
            raise Error("member ABI: a Sequential member has " + String(_BLOCKS) + " blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else MEMBER_BLOCK_FAMILY + block - 1
    if block == _BLOCK_LAYERS:
        if len(slot[].layer_words) == 0:
            _layers_words(slot)
        call[].dst = MemberMatrix(Int(slot[].layer_words.unsafe_ptr()), len(slot[].desc.layers), 10, MEMBER_F64)
        call[].block = block
        call[].out_cols = _BLOCKS
        return
    if not slot[].fitted:
        raise Error("NotFittedError: This Sequential instance is not fitted yet. Call 'fit' with appropriate "
            + "arguments before using this estimator.")
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()), 1, len(slot[].params))
    elif block == _BLOCK_CURVE:
        call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, slot[].n_iter)
    elif block == _BLOCK_M:
        call[].dst = MemberMatrix(Int(slot[].moment.unsafe_ptr()), 1, len(slot[].moment))
    elif block == _BLOCK_V:
        call[].dst = MemberMatrix(Int(slot[].variance.unsafe_ptr()), 1, len(slot[].variance))
    elif block == _BLOCK_W:
        call[].dst = MemberMatrix(Int(slot[].third.unsafe_ptr()), 1, len(slot[].third))
    elif block == _BLOCK_CLASSES:
        if slot[].class_count == 0:
            raise Error("AttributeError: 'Sequential' object has no attribute 'classes_'")
        call[].dst = MemberMatrix(Int(slot[].classes.unsafe_ptr()), 1, slot[].class_count, slot[].class_dtype)
    elif block == _BLOCK_LOOP_MS:
        slot[].loop_ms = fit_loop_ms_words(slot[].loop)
        call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, len(slot[].loop_ms), MEMBER_F64)
    else:
        raise Error("member ABI: a Sequential member has no block " + String(block))
    call[].block = block
    call[].out_cols = _BLOCKS


def _outputs(slot: _SlotP, call: _CallP) raises:
    """OUTPUTS of a fitted state: predict n_outputs float32 values a row (a classifier one label in classes_'
    dtype), predict_proba the class probabilities."""
    if not slot[].fitted:
        raise Error("ValueError: call fit before predict")
    var loss = slot[].fit_loss
    var asked = call[].flags & 255
    if asked == MEMBER_OP_PREDICT:
        if _classifying(loss):
            call[].out_cols = 1
            call[].out_dtype = slot[].class_dtype
        else:
            call[].out_cols = slot[].n_outputs
            call[].out_dtype = MEMBER_F32
    elif asked == MEMBER_OP_PREDICT_PROBA:
        call[].out_cols = 2 if loss == SEQ_LOSS_BCE_WITH_LOGITS else slot[].n_outputs
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported(_NAME, asked)
    call[].classes = slot[].class_count


def _capabilities() -> Int:
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_EXPORT | MEMBER_CAN_TRANSFORM
            | MEMBER_CAN_STEPS | MEMBER_CAN_MULTI_OUTPUT | MEMBER_X_AS_GIVEN | MEMBER_Y_AS_GIVEN)


def _new(call: _CallP) raises:
    if call[].param_count < _NEW_FIXED or not call[].params:
        raise Error("member ABI: a Sequential member takes at least two parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    var kind = Int(w[0])
    if kind >= SEQ_SPEC_CONV3D and kind <= SEQ_SPEC_AFNO2D:
        # a layer specification (Conv3d .. AFNO2D): admitted and worded by its schema hook
        # (autograd/sequential_admit.mojo `sequential_spec_hook`); the core's record keeps its words
        if call[].param_count != SEQ_SPEC_WORDS:
            raise Error("member ABI: a layer specification takes " + String(SEQ_SPEC_WORDS) + " parameters")
        call[].state = _mint(SeqDesc(), True)
        return
    if kind == SEQ_UNET_FORM:
        # UNet(...) (core/schema/nn_sequential.json UNet, a named constructor of Sequential): THE UNET WORDS of
        # autograd/sequential_admit.mojo, the layers appended by the method forms' bodies (`seq_unet`)
        if call[].param_count != SEQ_UNET_WORDS:
            raise Error("member ABI: the UNet form takes " + String(SEQ_UNET_WORDS) + " parameters")
        var words = List[Float64](capacity=SEQ_UNET_WORDS)
        for k in range(SEQ_UNET_WORDS):  # small-loop(the UNet words)
            words.append(w[k])
        call[].state = _mint(seq_unet(words))
        return
    if kind == SEQ_LM_FORM:
        # LanguageModel(...) (core/schema/nn_sequential.json LanguageModel, a named constructor of Sequential): THE
        # LANGUAGE MODEL WORDS of autograd/sequential_compile_admit.mojo, the decoder's layers (`seq_language_model`)
        # and its compile words, kept as compile keeps them
        if call[].param_count != SEQ_LM_WORDS:
            raise Error("member ABI: the LanguageModel form takes " + String(SEQ_LM_WORDS) + " parameters")
        var dims = List[Int](capacity=SEQ_LM_DIMS)
        for k in range(SEQ_LM_DIMS):  # small-loop(9 config dimensions)
            dims.append(Int(w[1 + k]))
        var compiled = List[Float64](capacity=SEQ_COMPILE_WORDS)
        for k in range(SEQ_COMPILE_WORDS):  # small-loop(the compile words)
            compiled.append(w[1 + SEQ_LM_DIMS + k])
        call[].state = _mint(seq_language_model(dims))
        var slot = _SlotP(unsafe_from_address=_lookup(call[].state, False))
        slot[].compiled = compiled^
        return
    if w[0] != 0.0:
        raise Error("member ABI: unknown Sequential member kind")
    var rank = Int(w[1])
    if rank < 0 or rank > 6 or call[].param_count != _NEW_FIXED + rank:
        raise Error("member ABI: a Sequential member takes 2 + (input_shape rank) parameters")
    var desc = SeqDesc()
    if rank > 0:
        desc.has_shape = True
        for k in range(rank):  # small-loop(the input_shape's dimensions)
            desc.shape.append(Int(w[_NEW_FIXED + k]))
    call[].state = _mint(desc^)


def _sequential_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state != 0:
            var probe = _SlotP(unsafe_from_address=_lookup(call[].state, False))
            if probe[].spec:
                return 0  # a specification is never fitted nor called: it is read through its handle
        return _capabilities()
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    var slot = _SlotP(unsafe_from_address=_lookup(call[].state, False))
    if operation == MEMBER_OP_FREE:
        _ = _lookup(call[].state, True)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_TRANSFORM:
        _transform(slot, call)
    elif operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call, False)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _predict(slot, call, True)
    elif operation == MEMBER_OP_OUTPUTS:
        _outputs(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    else:
        member_unsupported(_NAME, operation)
    return 0


def sequential_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of Sequential (family 63, schema `MEMBER_ABI`)."""
    try:
        var word = _sequential_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
