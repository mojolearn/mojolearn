# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The recurrent models (LSTM, GRU and RNN regressors and classifiers) as
MEMBERS (core/member_abi.mojo).

One entry, `sequence_member_v2`, named by the member route rows of both
columns. It runs the
family's existing typed RUN (sequence/xseq_neural_run.mojo: the uniform
draws, RNN_FIT, RNN_PREDICT, the row argmax) over the entries of the
`DeviceRoute` it is handed, the same entries the estimator's own door
(bindings/xseq_neural_native_door.mojo `xseq_rnn`) calls. No kernel is
touched.

ROUTE SLOTS (filled by providers/python/member_sequence_boundary_door.mojo):
  * `entry`: the model descriptor entry of the route's image (RNN_FIT,
    RNN_PREDICT); `word` = the address of its provider's retained call
    workspace.
  * `second`: the output-helper entry (the initial uniform draws, the row
    argmax); `word` = its workspace address.
A regressor's score is the library's one R^2 body (core/seam_metrics.mojo).

MEMBER_OP_NEW parameters (Float64 words, 30 of them):
  [0] kind = task (0 regressor, 1 classifier); [1] cell (0 RNN tanh, 1 RNN
  relu, 2 LSTM, 3 GRU); [2] hidden_size; [3] num_layers; [4] batch_size;
  [5] max_epochs; [6] shuffle (0 / 1); [7] learning_rate (the constant rate
  of every step without an `lr_schedule`); [8]
  predict_chunk; [9] optimizer kind; [10] optimizer flag word; [11 .. 16]
  the optimizer's six float slots (the estimator's own `_rnn_optimizer`
  words, PyTorch's defaults merged with `optimizer_options`); [17] seed,
  low 32 bits; [18] seed, high 32 bits (the estimator's seeded stream of an
  integer `random_state`); [19] None seed (1: `random_state` is None, so the
  fit takes the model group's fixed None seed 0, core/seed_none.mojo);
  [20] 1: a built-in `lr_schedule` (lane mf-ens6); [21] its class index
  (0 ConstantLR .. 5 OneCycleLR, `schedule_kind`); [22] LrSpec.kind; [23 ..
  25] LrSpec.a, b, c; [26 .. 29] LrSpec.f0 .. f3 (the schedule's admitted
  spec, `schedule_spec_admitted`). With [20] = 1 every FIT fills the rate of
  each of its steps with the schedule's own native series
  (`optimizer_schedule_evaluation(...).fill`, the body `schedule_run`'s
  schedule_values runs for the estimator's own fit), so the fold's step
  count picks the series as the estimator's fit on those rows does.

VIEWS: X dense row-major host float32, rows x (T * F) with `x.steps` = T
>= 1 (MEMBER_CAN_STEPS; `steps` 0, a plain matrix, is refused: the models
read 3-D X). Regressor y host float32 rows x outputs; classifier y host
int32 codes 0 .. classes-1 (rows x 1), `call.classes` >= 2. Predict writes
float32 rows x outputs (regressor) or int32 codes (classifier);
predict_proba float32 rows x classes. Score: the regressor's R^2 of one
output column, weighted when `call.weights` (host float32) is given. No
sample weights at fit; a device-home view, a column index and a nonzero
`fit_output` are refused in words. A row index (a model-selection fold of
the WHOLE X, answered only on a route holding the GPU image's member store,
core/seq_member_rows.mojo) is read by every fit form but the streamed one:
the plain FIT, the twenty option words and THE C FORM (lane w90-rnn-fold). X and a regressor's y are
borrowed; a classifier's codes become the float32 target the recurrent loss
reads (one word per row, as the estimator's own fit converts them).
ON A GPU ROUTE (lanes w1108a, w1121, w1152; core/member_abi.mojo THE DEVICE HAND-OFF) X and a fit's y may be slots of
the hand-off store, which the member store takes device to device and the kernels read there; a prediction's dst may be
one too: float32 rows, which the forward leaves in it, or a classifier's int32 codes (`_codes_there`), one a sequence,
one a step or one a label; hidden_sequence's and step's answers to such an X are slots the state keeps for its export
(`_query_c`). No word of any visits the host. `lengths`, h_0 and c_0 of a fit, a step, a prediction and a query, and a
score's lengths, may lie in slots too (lane w1183; core/member_keyword_slot.mojo): the kernels copy them device to device.
MULTILABEL (lane w1065; scikit-learn's MLPClassifier rule on this head): a
classifier's y host float32 0 / 1, rows x L with L > 1, and `call.classes` L
(core/member_labels.mojo `member_labels_indicator`; never with
output="sequence", whose columns are steps): the head has one logistic output
a label, trained on the binary log losses summed over the labels and averaged
over the rows; predict writes int32 0 / 1 rows x L, predict_proba the L
probabilities.

FITTED-STATE BLOCKS, in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_iter, n_timesteps, features, outputs,
    classes];
  1 `MEMBER_BLOCK_FAMILY` float32 1 x P: `params_` (layout order);
  2 `MEMBER_BLOCK_FAMILY + 1` float32 1 x n_iter: the minibatch loss curve.
An import needs blocks 0 and 1; the curve is optional.

THE ESTIMATOR'S OPTIONS (MEMBER_FIT_OPTIONS, lane typed-core-L7 wave 4e;
the public door providers/python/member_rnn_boundary_door.mojo). The door's
own fit and predict (bindings/xseq_neural_native_door.mojo `_rnn_fit_full`,
`_rnn_run`, `_rnn_run_options`, as they were) moved here, same RUN calls,
same words, same order. FIT / PARTIAL_FIT read twenty float64 option words
at `call.params`, then seven addresses, each two words or 0 (`_AT_*`;
core/member_fit_handed.mojo AN ADDRESS IN WORDS): lengths (n float32), class
weights (k float32), h_0, c_0, X_val, y_val, lengths_val. The options: [0]
directions (1 or 2); [1] output="sequence"; [2] no bias; [3 .. 6] 0; [7]
validation sequences; [8] patience (0: no early stop); [9] restore the best
epoch; [10 .. 12] 0; [13] dropout; [14] clip_grad_norm (0: none); [15] tol; [16] 1: the plain RNN_FIT call (every option at its
default); [17] per-step sample weights; [18] 1: start from the imported
parameter block (warm_start, partial_fit), else the seeded draw; [19] 1:
PARTIAL_FIT continues the imported optimizer block. y is the float32 target
(one row per sequence, one per step with output="sequence"; a classifier's
codes, `call.classes` its output count); sample weights in `call.weights`.
PARTIAL_FIT is one epoch and keeps the optimizer block (3 P + 6 words, sequence/rnn_state_words.mojo).
PREDICT (regressor) / PREDICT_PROBA (classifier scores) read eleven words: [0]
directions; [1] output="sequence"; [2] 1: the options form of RNN_PREDICT;
[3 .. 8] 0; [9] 1: fill the hidden-sequence
buffer; [10] the caller's predict_chunk, read by the public predict per call
as the old door read it (lane L7c, wave 6): the kernel refuses one below 1 in
its own words, and NEW word [8] is not read on this form (the public fit does not read
predict_chunk, as the old fit did not). `dst` is (n, or n T) x
outputs. The words this member makes for itself (`_c_predict_words`) are
twenty-three: after the eleven, the addresses of h_n and c_n (the
final-state buffers), of the hidden-sequence buffer, of the lengths, h_0 and
c_0, each two words or 0. IMPORT_DONE reads one word,
the directions, for the layout check.
Option blocks, EXPORT: `MEMBER_BLOCK_FAMILY + 2` float32 the validation
curve (epochs + 2 words: losses, epochs run, best epoch; empty without
validation); `+ 3` float32 the optimizer block (IMPORT too); `+ 4096` int64
the fit loop's record (EXPORT only).
THE STREAMED FIT (wave 4f; the door's `_rnn_fit_source` RUN, moved): FIT /
PARTIAL_FIT with thirty-two option words read the twenty above ([16] 0;
[20], [29] 0) and nine addresses after them: the seven, then the source the
door's BatchSource hold keeps open (autograd/batch_source.mojo, read in
place by the training image, never through Python) and the carried monitor
(RNN_STREAM_MONITOR_WORDS float32) or 0. [21] is the source's max_steps
word (batch_source_fit_words); [22] the steps of this call; [23] records,
[24] max_length, [25] features; [26] batch, [27] shuffle; [28] the stream
flags (RNN_STREAM_BALANCED); [30] the validation curve's passes; [31] the outputs. X and y
are empty views; sample weights in `call.weights`. `+ 4` int64 (EXPORT
only): the saved source part (SOURCE_PART_WORDS) then the position words
(consumed epoch, consumed batch, steps run); the validation curve then also
holds the monitor words after its two result words.
THE C FORM (lane fam2-g, spec C21; the C library and the Mojo API through
core/member_host_door.mojo): FIT / PARTIAL_FIT with twenty-three words are
the constructor's raw settings as core/schema/sequence.json packs them
(`fit_option`): [0] bidirectional (0 / 1); [1] output="sequence" (lane P3
M-MLPSEQ: y one row per step, the state keeps `seq_out` for its C-form
predict, OUTPUTS sizes n x (T width)); [2] bias (1 / 0); [13] dropout; [14]
clip_grad_norm (0: None); [15] tol; [18] warm_start (0 / 1); [20]
early_stopping (0 / 1); [21] validation_fraction; [22] n_iter_no_change;
the others 0. A CLASSIFIER's words are twenty-four: [23] class_weight (1:
'balanced', computed here over the training codes as the door's
`_rnn_class_weights`, lane P3 M-MLPSEQ; MEMBER_CW_DICT: a dict, lane mlpseq
2026-12-07, followed by the table the core's fit matched to THIS fit's
classes, core/member_host_door.mojo `_class_weight_table`: [24] k, [25]
all-one, [26 ..] k weights in class order, so 26 + k words; the word is the
last of the layout so that table never lands on another option word).
`_c_form` tells these from the door's forms. `sequence_c_fit_words` derives the twenty words above from
them exactly as the public door does (directions, no bias, the plain flag,
patience only with a hold-out, the last validation_fraction of the
sequences held out in their order, the warm parameters and the kept
optimizer block when their sizes fit this layout); a classifier's int32
codes become the float32 target the options form reads. The hold-out is two
views into the caller's X and target (no copy). PREDICT / PREDICT_PROBA
with eleven words whose [0] is 0 (the schema's call words carry only
predict_chunk, word [10]) take the directions of the fitted state; a
classifier's PREDICT under the option words writes int32 codes (the scores'
row argmax, as `_predict`). A state keeps the directions it was fitted or
imported with (`dirs`), so every predict form reads a bidirectional state.

RESIDENT WEIGHTS: every predict names the fitted block (owner = the
state's slot address, token = a new number at each fit or import), so a GPU
route uploads it once and keeps it resident (sequence/perf3_seq_resident.mojo),
as the estimator's own predict record does; FREE posts the owner's death.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted; the store's lock covers only mint, free and
the handle lookup. SERIAL BY NATURE: the store's bookkeeping. The
narrowing of int64 codes to int32 is split across the host pool
(`host_narrow_codes_i32`). The draws, the training and the forward are the
image's own parallel kernels.
"""
from core.abi.abi_reads import MEMBER_READS_RESULT_THERE
from std.memory import unsafe_memcpy
from core.seam_metrics import seam_score_r2_weighted  # the library's one R^2 body
from core.seq_member_rows import SeqRows, seq_rows_route, seq_rows_open, seq_rows_close, seq_rows_count, seq_rows_target
from core.abi.abi_core import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE
from core.abi.abi_residency import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_STEP  # audit w1108a: a fit's sequences in a hand-off slot
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1121: and its targets beside them
from core.io.io_enter import MemberHanded
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_core import member_handoff_route, member_word_view
# lane w1121: a fit's y READ IN PLACE in a hand-off slot (MEMBER_DEVICE_Y_FIT): the device cast of its class codes,
# and the free of the slot that cast made
# (lane w1121a: the balanced class weights are counted on the device, and the hold-out's rows gathered there)
from core.io.io_words import member_y_floats
from core.io.io_core import member_handoff_free, MemberHandoff
from core.io.io_columns import member_handoff_rows_at
from core.io.io_core import member_handoffs_free, member_slot_of
from core.io.io_words import member_handoff_class_counts
from core.prep_entry_table import xp_transport_call
from core.store_entry_table import xp_store_ref
from core.xp_dev_fit_words import XP_DEV_CLASS_COUNTS  # `_valid_steps_counted`
# lane w1152: a prediction's sequences read in their slot, its answer left in the caller's (`_forward_options`, `_codes_there`)
from core.xp_dev_codes import XP_DEV_LABELS
from core.abi.abi_residency import MEMBER_CODES_OF_PROBA, MEMBER_DEVICE_DST_CODES, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT
from core.io.io_core import member_handoff_new, member_handoff_read
from core.io.io_columns import member_identity_columns
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import MemberLeft, member_call_at
from core.fold_x_word import fold_x_slot, fold_x_word
# audit w1152a: `_query_c`, `_answer_view`
from core.abi.abi_residency import MEMBER_DEVICE_X_QUERY
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from sequence.stored_answer import StoredAnswer
# lane w1183: lengths, h_0 and c_0 of a call in slots (`_c_arrays`, `_fit_arrays`)
from core.io.io_core import member_handoff_home
from core.member_lengths_there import member_lengths_check
from core.member_lent import member_given_slot
from core.abi.abi_core import MEMBER_GIL_FREE, MEMBER_STATE_LOCKED  # lane core11 (item 6): off the process lock
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE, MEMBER_CAN_WEIGHTED_SCORE, MEMBER_CAN_EXPORT,
    MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_STEPS, MEMBER_BLOCK_SCALARS,
    MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_FIT_OPTIONS, MEMBER_OP_PARTIAL_FIT,
    member_call_from_spans, member_unsupported, MEMBER_FAMILY_QUERY,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.cluster_member_words import member_words_take_f32, member_words_f32_slots
from core.member_fit_handed import address_words, address_of_words  # AN ADDRESS IN WORDS: the one form
from core.host_parallel import host_narrow_codes_i32
from training.mlp_member import _entropy_seed
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from sequence.xseq_marshal import xseq_codes_f32
from sequence.perf3_seq_resident_words import seq_resident_owner_died
from core.stream_child_seed import xseq_stream_child_seed
from sequence.xseq_neural_run import (
    XseqNeuralEntry, XseqOptimizer, XseqRnnFitRequest, XseqRnnPredictRequest, xseq_run_uniform, xseq_run_argmax,
    xseq_run_threshold, xseq_run_rnn_gates, xseq_run_rnn_dims_check, xseq_run_rnn_param_count, xseq_run_rnn_bound, xseq_run_rnn_schedule,
    xseq_run_rnn_fit, xseq_run_rnn_layout, xseq_run_rnn_predict,
    XseqRnnFitOptions, XseqRnnPredictOptions, xseq_run_rnn_fit_options, xseq_run_rnn_predict_options,
    xseq_run_rnn_layout_dirs, xseq_run_rnn_param_count_dirs, xseq_run_rnn_fit_stream,
    xseq_run_balanced_class_weights, xseq_run_lengths_check,
)
from sequence.xseq_steps import xseq_run_step_weights  # lane split-build round 2: moved there unchanged
from core.class_weight_plan import class_weight_plan, class_weight_dict_refused, class_weight_absent_values
from std.math import nan
from core.member_class_weight import MEMBER_CW_DICT
from autograd.batch_source import SOURCE_PART_WORDS, RNN_STREAM_MONITOR_WORDS, RNN_STREAM_POSITION_WORDS
from autograd.batch_source import (
    BatchSourcePtr, BS_FIELD_STEPS, BS_FIELD_TARGETS, RNN_STREAM_BALANCED, batch_source_fit_words,
    batch_source_class_scan, batch_source_part_of, source_part_load, program_training_source_refuse,
)
# the BatchSource state through the nn stack's seam (sub-lane split-stack-nn: once per streamed fit; the single library
# inlines the same session_member calls, a split build asks the stack unit)
from autograd.seam_nnrt_source import (
    seam_batch_source_spec as session_batch_source_spec, seam_batch_source_open_at as session_batch_source_open_at,
    seam_batch_source_position_out as session_batch_source_position_out,
)
from std.memory import bitcast
from sequence.fit_loop_words import fit_loop_words, fit_loop_ms_words
from sequence.xseq_score_run import xseq_run_vector_finite, xseq_run_weights_check
from sequence.lr_table import LrSpec
from sequence.rnn_state_words import RNN_STATE_TAIL, rnn_state_steps, rnn_state_widened
from sequence.sequence_admit import sequence_admit_x, sequence_admit_target
from training.optimizer_schedule_plan import optimizer_schedule_evaluation

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _WORDS = 30
comptime _SCALAR_WORDS = 5
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_CURVE = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_VCURVE = MEMBER_BLOCK_FAMILY + 2
comptime _BLOCK_OPT = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_LOOP = MEMBER_BLOCK_FAMILY + 4096
# `fit_loop_` itself, float64 (iterations, milliseconds) from the record above
# (EXPORT only; the C / Mojo / R attribute, core/schema/sequence.json; lane cfix-g).
comptime _BLOCK_LOOP_MS = MEMBER_BLOCK_FAMILY + 4097
# AN ADDRESS IN WORDS (core/member_fit_handed.mojo): a fit's option words, then its addresses as pairs, in this order
comptime _FIT_OPTIONS = 20
comptime _FIT_STREAM_OPTIONS = 32
comptime _AT_LENGTHS = 0
comptime _AT_CLASS_WEIGHTS = 1
comptime _AT_H0 = 2
comptime _AT_C0 = 3
comptime _AT_X_VAL = 4
comptime _AT_Y_VAL = 5
comptime _AT_LENGTHS_VAL = 6
comptime _AT_SOURCE = 7  # the streamed fit's two more
comptime _AT_MONITOR = 8
comptime _FIT_WORDS = _FIT_OPTIONS + 14
comptime _FIT_STREAM_WORDS = _FIT_STREAM_OPTIONS + 18
comptime _C_FIT_WORDS = 23
#: a classifier's class_weight word in THE C FORM (module note): the last word of its 24; a dict's table follows it
comptime _CW_WORD = 23
comptime _BLOCK_STREAM = MEMBER_BLOCK_FAMILY + 4
# THE PYTHON ATTRIBUTES' VIEWS (lane P3 M-MLPSEQ; EXPORT only, views of the slot's words): `loss_curve_` the losses
# the last fit ran, `validation_loss_` the validation epochs it ran, `best_epoch_` (1 x 1 float64), as the door's
# PACK publishes them (the curve blocks +1 / +2 hold the whole allocated spans and the two result words).
comptime _BLOCK_CURVE_RUN = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_VLOSS = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_BEST = MEMBER_BLOCK_FAMILY + 7
#: THE FORM (lane SFIX-RESTORE): float64 1 x 2 [directions (1 / 2), output="sequence" (0 / 1)], block 3 of the SAVE
#: walk. The C form fits with them as option words (`fit_option` [0] / [1]) that a RESTORE does not carry, so the
#: walk carries them and IMPORT_DONE without option words takes them from this block: before, a bidirectional or
#: per-step state restored through the walk as one direction, one row a sequence.
comptime _BLOCK_FORM = MEMBER_BLOCK_FAMILY + 8
comptime _PREDICT_WORDS = 11
#: the member's own predict words (`_c_predict_words`): the eleven, then six addresses of two words each, in this order
comptime _TO_H_N = 0
comptime _TO_C_N = 1
comptime _TO_SEQUENCE = 2
comptime _FROM_LENGTHS = 3
comptime _FROM_H0 = 4
comptime _FROM_C0 = 5
comptime _OWN_PREDICT_WORDS = _PREDICT_WORDS + 12
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
# Resident-block tokens above every token the class doors mint (as
# training/mlp_member.mojo; a member's (owner, token) never names a door's block).
comptime _TOKEN_BASE = 1 << 41


struct SequenceMemberSlot(Copyable, Movable, Defaultable):
    var classifier: Bool
    var fitted: Bool
    var words: List[Float64]
    var params: List[Float32]
    var curve: List[Float32]
    var scalars: List[Float64]
    # MEMBER_FIT_OPTIONS: the validation curve, the optimizer block and the
    # fit loop's record of the last public fit.
    var vcurve: List[Float32]
    var opt: List[Float32]
    var loop: List[Int64]
    # `fit_loop_` as float64 (iterations, milliseconds), filled from `loop`
    # when `_BLOCK_LOOP_MS` is exported (never on a fit; V5).
    var loop_ms: List[Float64]
    # The streamed fit's saved source part then its position words.
    var stream: List[Int64]
    # The device-resident fitted block: owner word = this slot's address,
    # `token` names the current `params`; `stamp` counts every params change
    # from the state's seed (`_mint`: the handle's generation << 32, so a
    # later occupant of this address never repeats an earlier one's token);
    # `named`: a predict named the block, so FREE posts the owner's death.
    var stamp: Int
    var token: Int
    var named: Bool
    # The directions of the fitted (or imported) layout: 1, or 2 for a
    # bidirectional fit (lane fam2-g: every predict form reads it).
    var dirs: Int
    # THE PYTHON ATTRIBUTES' SPANS (lane P3 M-MLPSEQ, the door's PACK): the
    # losses of the curve the last fit ran (`curve_used`; -1: the whole
    # block, a plain or imported fit) and the epochs of the validation curve
    # (`v_epochs`; -1: no validation), whose words [v_epochs] and
    # [v_epochs + 1] are the epochs run and the best epoch; `best` holds that
    # best epoch as a float64 word for its export.
    var curve_used: Int
    var v_epochs: Int
    var best: List[Float64]
    # The fitted head is per step (output="sequence"; lane P3 M-MLPSEQ): the
    # C form's predict reads it, as the door passes its own word [1].
    var seq_out: Bool
    # (module note, MULTILABEL) `classes` logistic outputs, one a label (lane w1065)
    var multilabel: Bool
    # `out_activation_`'s one code (`_BLOCK_OUT_ACT`, lane w1106i), written in place at its export: its word never moves
    var out_act: List[Float64]
    # THE FORM block's two words (`_BLOCK_FORM`, lane SFIX-RESTORE): written at its export, read through the view
    # until the next export, fit, import or free.
    var form: List[Float64]
    # Lane lack-b2: the last C-form query's answers (hidden_sequence, step: `_query_c`), read through their export
    # blocks (_BLOCK_HIDDEN .. _BLOCK_STEP_C, by name only) until the state's next query; `answer_c` is empty unless
    # the last step wrote the LSTM's cell state. `answer_rows` / `answer_steps` / `answer_slots`: n, T, the state slots.
    # (sequence/stored_answer.mojo: host words, or, of a query on an X in a hand-off slot, slots of the state's own)
    var answer_seq: StoredAnswer
    var answer_out: StoredAnswer
    var answer_h: StoredAnswer
    var answer_c: StoredAnswer
    var answer_rows: Int
    var answer_steps: Int
    var answer_slots: Int

    def __init__(out self):
        self.classifier = False
        self.fitted = False
        self.words = List[Float64]()
        self.params = List[Float32]()
        self.curve = List[Float32]()
        self.scalars = List[Float64]()
        self.vcurve = List[Float32]()
        self.opt = List[Float32]()
        self.loop = List[Int64]()
        self.loop_ms = List[Float64]()
        self.stream = List[Int64]()
        self.stamp = 0
        self.token = 0
        self.named = False
        self.dirs = 1
        self.curve_used = -1
        self.v_epochs = -1
        self.best = List[Float64]()
        self.seq_out = False
        self.multilabel = False
        self.out_act = [0.0]
        self.form = List[Float64]()
        self.answer_seq = StoredAnswer()
        self.answer_out = StoredAnswer()
        self.answer_h = StoredAnswer()
        self.answer_c = StoredAnswer()
        self.answer_rows = 0
        self.answer_steps = 0
        self.answer_slots = 0


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as
# SequenceMemberStore / _slot_address / _lookup and the store half of _mint (same lock, same handle words, same
# refusals, same family word). FREE posts a named owner's death BEFORE the release (sequence/sequential_member.mojo's
# order: posting after it could kill a new occupant's blocks at the reused address), then the state is freed after
# the unlock. `stamp` no longer runs on across occupants of one cell (each state starts from a default one): `_mint`
# seeds it from the handle's generation, so tokens stay unique per owner address. V9 / 9: the slot moved (generation
# / live from the slot to the store's cell; the store became MemberStoreTable[SequenceMemberSlot]).
# V3 (audit XC, wave 6): SequenceMemberSlot gained `loop`, `opt`, `stream`, `vcurve` this wave (THE RULE,
# core/shared_slot.mojo). V4 (lane fam2-g): it gained `dirs`. V5 (lane cfix-g, 2026-12-06): `loop_ms`.
# V6 (lane P3 M-MLPSEQ, 2026-12-06): `curve_used`, `v_epochs`, `best`, `seq_out`. V7 (lane SFIX-RESTORE,
# 2026-12-06): `form`. V8 (hand-numbers, 2026-12-08): lane lack-b2's `answer_seq` .. `answer_slots` (the query
# answers), which moved neither. V10 / 10 (lane w1065): `multilabel`. V11 / 11 (lane w1106i): `out_act`.
# V12 / 12 (audit w1152a): `answer_seq` .. `answer_c` became StoredAnswer.
# V13 / 13 (lane w1159): `opt`'s step count has three words (sequence/rnn_state_words.mojo); the fields are the same.
comptime _STORE = MemberStore[SequenceMemberSlot, "MojolearnSequenceMemberStoreV13", 13, "recurrent", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[SequenceMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
#: a state's first resident-block stamp is its handle's generation shifted here (`_mint`): below 2^32 params changes
#: per state, a later occupant of the same cell (a higher generation) never repeats an earlier occupant's token
comptime _STAMP_SHIFT = 32


def _mint(var words: List[Float64]) raises -> Int:
    """A new state of these NEW words, built outside the store's lock, then minted; its resident-block stamp seeded
    from the handle's generation (THE STORE note). Once per construction: one more lookup than before, at NEW only."""
    var state = SequenceMemberSlot()
    state.classifier = words[0] == 1.0
    state.words = words^
    var handle = _STORE.mint(state^)
    var made = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    made[].stamp = (handle // _INDEX_SPAN) << _STAMP_SHIFT
    return handle


def _free(handle: Int) raises:
    """FREE: a named owner's death posted first (the device store drops its block at its next call), then the state
    swapped out under the store's lock and freed after the unlock (THE STORE note)."""
    var dying = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    if dying[].named:
        dying[].named = False
        seq_resident_owner_died(Int(dying))
    _ = _STORE.release(handle)


def _name(slot: _SlotP) -> String:
    var cell = Int(slot[].words[1])
    var base = String("RNN") if cell < 2 else (String("LSTM") if cell == 2 else String("GRU"))
    return base + (String("Classifier") if slot[].classifier else String("Regressor"))


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        var kind = String("float32") if dtype == MEMBER_F32 else (
            String("int32") if dtype == MEMBER_I32 else String("float64"))
        raise Error("TypeError: an " + estimator + " member reads " + what + " as a dense host " + kind + " view")


def _whole(call: _CallP, estimator: String) raises:
    # A row index is read by core/seq_member_rows.mojo (THE RESIDENT ROUTE);
    # a column index is refused.
    if call[].column_index.rows > 0:
        raise Error("TypeError: an " + estimator + " member reads whole host views (no row or column index)")


def _sequences(view: MemberMatrix, estimator: String) raises -> Int:
    """X as (rows, T, F): returns T."""
    _dense(view, MEMBER_F32, "X", estimator)
    # the door's words (lane fam1-g; was the same sentence without "ValueError: "): every fit and predict form
    sequence_admit_x(view.cols, view.steps)
    return view.steps


def _model_entry(call: _CallP) -> XseqNeuralEntry:
    return XseqNeuralEntry(call[].route.entry.call, call[].route.entry.word)


def _output_entry(call: _CallP) -> XseqNeuralEntry:
    return XseqNeuralEntry(call[].route.second.call, call[].route.second.word)


def _labels(slot: _SlotP, call: _CallP, estimator: String, there: Bool = False) raises -> Bool:
    """Whether a classifier's y is a LABEL INDICATOR (module note, MULTILABEL): several columns, one a label, as the core
    lays it out (core/member_labels.mojo `member_labels_indicator`: float32 0 / 1, `call.classes` its columns).
    `there` (lane w1121): y is a hand-off slot's word, whose words no host view describes."""
    if not slot[].classifier or call[].y.cols < 2:
        return False
    if not there:
        _dense(call[].y, MEMBER_F32, "y (a label indicator)", estimator)
    if call[].classes != call[].y.cols:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a label indicator's class count is its column count")
    return True


@always_inline
def _task(classifier: Bool, labels: Bool, less_half: Bool = False) -> Int:
    """The recurrent kernels' task (sequence/recurrent.mojo TASK_MSE 0, TASK_CE 1, TASK_LABELS 2; `less_half`, a
    prediction's TASK_LABELS_LESS_HALF 3)."""
    return (3 if less_half else 2) if labels else (1 if classifier else 0)


def _codes_of(slot: _SlotP, call: _CallP, scores: Int, rows: Int, classes: Int) raises:
    """A classifier's int32 answer from its `rows` x `classes` probabilities: each row's argmax, or one word a label, 1
    where it is above 0.5 (a NaN is not)."""
    var count = rows * classes if slot[].multilabel else rows
    var codes = List[Int64](length=count, fill=0)
    if slot[].multilabel:
        xseq_run_threshold(_output_entry(call), scores, Int(codes.unsafe_ptr()), count)
    else:
        xseq_run_argmax(_output_entry(call), scores, Int(codes.unsafe_ptr()), rows, classes)
    # Narrowed across the host pool (lane fx-audit, audit-neural finding 1).
    host_narrow_codes_i32(Int(codes.unsafe_ptr()), call[].dst.data, count)
    _ = codes^


def _scores_there(call: _CallP, rows: Int, classes: Int) raises -> MemberLeft:
    """A slot of this call's own for the `rows` x `classes` scores a classifier's codes are read off (`_codes_there`)."""
    return MemberLeft(member_handoff_new(call[].route, rows, max(classes, 1)))


def _codes_answered(slot: _SlotP, call: _CallP, rows: Int, classes: Int, options: Bool) raises -> Bool:
    """A classifier's `rows` codes, or a word a label, made where its scores lie (lane w1152), by the forward of the option
    words or the plain one, and left in the caller's int32 slot; or, for an X in a slot and host words asked (a fit on
    texts, whose labels are host values; audit w1152a), read home as codes, where every class's score came. False: neither
    lies there, and the host's body answers. Two compares for host rows."""
    if call[].dst.data >= 0 and call[].x.data >= 0:
        return False
    var there = _scores_there(call, rows, classes)
    var word = fold_x_word(there.slot.slot)
    if options:
        _forward_options(slot, call, word, slot[].multilabel)
    else:
        _forward(slot, call, word, slot[].multilabel)
    if call[].dst.data < 0:
        _codes_there(slot, there.slot, rows, classes, call[].dst.data)
    else:
        var codes = MemberLeft(member_handoff_new(call[].route, call[].dst.rows, call[].dst.cols, MEMBER_I32))
        _codes_there(slot, there.slot, rows, classes, fold_x_word(codes.slot.slot))
        member_handoff_read(codes.slot, call[].dst.data)
        _ = codes.slot.given()  # (freed here, after the read)
    _ = there.slot.given()  # (freed here, after the launch that read it)
    return True


def _codes_there(slot: _SlotP, scores: MemberHandoff, rows: Int, classes: Int, into: Int) raises:
    """`_codes_of` where the scores lie (lane w1152): the codes left in the int32 slot of the address word `into`, made on
    the device by the library's one reader of scores (XP_DEV_LABELS over the code numbers;
    core/largest_code.mojo): the first largest probability of a row, or, for a multilabel model, whose `scores` are each
    label's probability less 1/2 (sequence/recurrent.mojo TASK_LABELS_LESS_HALF), 1 where it is above 0. The rules of
    `xseq_run_argmax` and `xseq_run_threshold`, a NaN as there. One launch, one wait; the numbers 0 .. classes - 1 go up."""
    var numbers = member_identity_columns(2 if slot[].multilabel else classes)
    var at: List[Int] = [Int(numbers.unsafe_ptr())]
    var said = xp_transport_call(scores.store, XP_DEV_LABELS, at,
                                 [scores.slot, rows * classes if slot[].multilabel else rows, 1,
                                  1 if slot[].multilabel else classes, len(numbers), 1, fold_x_slot(into)])
    _ = len(numbers)  # read through its address above
    if said != 0:
        raise Error("mojolearn: internal error (please report it): a recurrent classifier named a class its fit did not see")


def _ints(slot: _SlotP) -> List[Int]:
    """`_RecurrentBase._ints()`: cell, D, H, L, O."""
    var out: List[Int] = [Int(slot[].words[1]), Int(slot[].scalars[2]), Int(slot[].words[2]),
        Int(slot[].words[3]), Int(slot[].scalars[3])]
    return out^


def _fit(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].weights.rows > 0:
        raise Error("TypeError: an " + estimator + " member fits without sample weights")
    var steps_t = _sequences(call[].x, estimator)
    var n = seq_rows_count(call)
    var d = call[].x.cols // steps_t
    xseq_run_rnn_dims_check(n, steps_t)
    # THE DOOR'S ADMISSION IN CORE (lane fam1-g): y against X's sequences in the public door's words (was "X and y
    # have different numbers of rows"); the same comparison of the whole views.
    sequence_admit_target(slot[].classifier, call[].x.rows, call[].y.rows)
    # THE RESIDENT ROUTE (core/seq_member_rows.mojo): X in the scope's store
    # and the fold taken on the device (or gathered on the host); the fold's
    # targets taken in host row tasks.
    var held = seq_rows_open(call, call[].y.cols, estimator)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var outputs: Int
    var classes = 0
    var target = held.y
    var codes = List[Float32]()
    var labels = _labels(slot, call, estimator)
    if labels:
        classes = call[].classes
        outputs = classes
    elif slot[].classifier:
        _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
        classes = call[].classes
        if classes < 2:
            raise Error("classification needs at least two classes")
        outputs = classes
        # The int32 codes as the float32 target the recurrent loss reads.
        codes = List[Float32](length=n, fill=0.0)
        xseq_codes_f32(_I32P(unsafe_from_address=held.y), _F32P(unsafe_from_address=Int(codes.unsafe_ptr())), n)
        target = Int(codes.unsafe_ptr())
    else:
        _dense(call[].y, MEMBER_F32, "y", estimator)
        outputs = call[].y.cols
    var cell = Int(w[unsafe_offset=1])
    var hidden = Int(w[unsafe_offset=2])
    var layers = Int(w[unsafe_offset=3])
    var total = xseq_run_rnn_param_count(xseq_run_rnn_gates(cell), d, hidden, layers, outputs)
    var schedule = xseq_run_rnn_schedule(Int(w[unsafe_offset=4]), n, Int(w[unsafe_offset=5]))
    slot[].fitted = False
    slot[].token = 0
    slot[].params = List[Float32](length=total, fill=0.0)
    slot[].curve = List[Float32](length=schedule.steps, fill=0.0)
    var seed: UInt64
    if w[unsafe_offset=19] != 0.0:
        seed = _entropy_seed()  # random_state=None: the model group's fixed None seed (core/seed_none.mojo)
    else:
        seed = UInt64(Int(w[unsafe_offset=17])) | (UInt64(Int(w[unsafe_offset=18])) << 32)
    # The parameters in layout order, U(-1/sqrt(H), 1/sqrt(H)), one block;
    # then the derived training seed (`XseqStream.child_seed`).
    var bound = xseq_run_rnn_bound(Float64(hidden))
    var offset = xseq_run_uniform(_output_entry(call), Int(slot[].params.unsafe_ptr()), total, seed, 0, -bound, bound)
    var child = xseq_stream_child_seed(seed, offset)
    var rates = List[Float32](length=schedule.steps, fill=Float32(w[unsafe_offset=7]))
    if w[unsafe_offset=20] != 0.0:
        # The schedule's series over this fit's steps (`_rnn_rates`).
        var spec = LrSpec(Int(w[unsafe_offset=22]), Int(w[unsafe_offset=23]), Int(w[unsafe_offset=24]), Int(w[unsafe_offset=25]), w[unsafe_offset=26], w[unsafe_offset=27], w[unsafe_offset=28], w[unsafe_offset=29])
        optimizer_schedule_evaluation(Int(w[unsafe_offset=21]), spec, schedule.steps, True).fill(
            _F32P(unsafe_from_address=Int(rates.unsafe_ptr())))
    var optimizer = XseqOptimizer(Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10]), [w[unsafe_offset=11], w[unsafe_offset=12], w[unsafe_offset=13], w[unsafe_offset=14], w[unsafe_offset=15], w[unsafe_offset=16]])
    var request = XseqRnnFitRequest(cell, d, hidden, layers, outputs, _task(slot[].classifier, labels), n, steps_t,
        Int(w[unsafe_offset=5]), schedule.batch, w[unsafe_offset=6] != 0.0, child)
    try:
        xseq_run_rnn_fit(_model_entry(call), request, optimizer, held.x, target, Int(slot[].params.unsafe_ptr()),
            Int(slot[].curve.unsafe_ptr()), Int(rates.unsafe_ptr()))
    finally:
        seq_rows_close(call, held)
    _ = held^  # the fold's words live past the run
    _ = codes^
    _ = rates^
    slot[].scalars = [Float64(schedule.steps), Float64(steps_t), Float64(d), Float64(outputs), Float64(classes)]
    slot[].dirs = 1
    slot[].curve_used = -1  # the whole curve; no validation curve on this form
    slot[].v_epochs = -1
    slot[].seq_out = False
    slot[].multilabel = labels
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp
    slot[].fitted = True


def _at(o: _F64P, first: Int, which: Int) -> Int:
    """Address `which` (`_AT_*`) of the pairs that start at word `first`; 0 for none."""
    return address_of_words(o[unsafe_offset=first + 2 * which], o[unsafe_offset=first + 2 * which + 1])


def _fold_index(call: _CallP, estimator: String) raises:
    """A row index as core/seq_member_rows.mojo `seq_rows_open` reads it (one dense host int32 / int64 column), in
    its words; checked before the target's fold is taken by it."""
    var index = call[].row_index
    if not ((index.dtype == MEMBER_I32 or index.dtype == MEMBER_I64) and index.cols == 1
            and index.dense_host(index.dtype)):
        raise Error("TypeError: an " + estimator + " member reads its row index as one host int32 or int64 column")


def _fold_view(call: _CallP, view: MemberMatrix, mut keep: List[Int32], what: String) raises -> MemberMatrix:
    """THE RESIDENT ROUTE under a row index (lane w90-rnn-fold): the fold's words of a per-row view of the WHOLE X
    (the target or the sample weights: 4-byte words, a whole number of them per sequence of X) taken in host row tasks
    by core/seq_member_rows.mojo `seq_rows_target` (as `_fit` takes its target), into `keep`, as a view with the
    view's own row grouping (one row a sequence, or one a step). An absent view stays absent. The caller checked the
    view's dtype (`_dense`). Once per fit; nothing per row here."""
    if view.rows == 0:
        return view
    var base = call[].x.rows
    var count = view.rows * view.cols
    if base <= 0 or count % base != 0:
        raise Error("ValueError: X and " + what + " have different numbers of rows")
    var per = count // base
    keep = seq_rows_target(call, MemberMatrix(view.data, base, per), per)
    var n = call[].row_index.rows
    if view.rows >= base and view.rows % base == 0:
        return MemberMatrix(Int(keep.unsafe_ptr()), n * (view.rows // base), view.cols, view.dtype)
    return MemberMatrix(Int(keep.unsafe_ptr()), n, per, view.dtype)


def _fit_options(slot: _SlotP, call: _CallP, partial: Bool, folded: Bool) raises:
    """MEMBER_FIT_OPTIONS (`_fit_options_run`). THE RESIDENT ROUTE under a row index (lane w90-rnn-fold, 2026-12-14):
    a model-selection fold of a GPU column's search (core/member_set_run.mojo hands an index to a kind answering
    MEMBER_CAN_ROW_INDEX, which this family answers on a route holding the member store, lane w75-seq-rows). Was
    refused here ("public fit reads whole host views": the fourth L40S run's parity_a members row 11, an RNNRegressor
    search) while the kind advertised the bit. Now the fold's target and sample weights are taken in host row tasks
    (`folded`: the caller, `_fit_c`, already took them) and X's fold is taken by `_fit_options_run` ON THE DEVICE out
    of the scope's store (or gathered on the host without a pin), the words `_fit` reads. Restores the call's views."""
    if call[].row_index.rows == 0 or folded:
        _fit_options_run(slot, call, partial)
        return
    var estimator = _name(slot)
    _fold_index(call, estimator)
    var whole_y = call[].y
    var whole_w = call[].weights
    _dense(whole_y, MEMBER_F32, "y", estimator)
    if whole_w.rows > 0:
        _dense(whole_w, MEMBER_F32, "sample_weight", estimator)
    var y_keep = List[Int32]()
    var w_keep = List[Int32]()
    var y_fold = _fold_view(call, whole_y, y_keep, "y")
    var w_fold = _fold_view(call, whole_w, w_keep, "sample_weight")
    call[].y = y_fold
    call[].weights = w_fold
    try:
        _fit_options_run(slot, call, partial)
    finally:
        call[].y = whole_y
        call[].weights = whole_w
    _ = len(y_keep)  # the fold's words are read through the views above: alive past the fit
    _ = len(w_keep)


def _fit_options_run(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """MEMBER_FIT_OPTIONS: the estimator's own fit (the door's `_rnn_fit_full`
    RUN, moved): the parameters (the imported block, or the seeded draw),
    the rates, the optimizer block of PARTIAL_FIT, then RNN_FIT in its plain
    or options form, in place on this state's blocks. Under a row index
    (`_fit_options`) y and the weights are the fold's and X is the whole X,
    its fold taken by `seq_rows_open` below."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].param_count != _FIT_WORDS or not call[].params:
        raise Error("mojolearn: internal error (please report it): a recurrent member's public fit takes twenty option words"
                    + " and seven addresses")
    var o = _F64P(unsafe_from_address=call[].params)
    var steps_t = _sequences(call[].x, estimator)
    # (under a row index lengths, h_0 and c_0 are the fold's sequences', in the index's order: core/member_fit_handed.mojo)
    var indexed = call[].row_index.rows > 0
    var n = seq_rows_count(call)
    var d = call[].x.cols // steps_t
    xseq_run_rnn_dims_check(n, steps_t)
    var dirs = Int(o[unsafe_offset=0])
    var seq_out = o[unsafe_offset=1] != 0.0
    # (lane w1121) A TARGET IN A HAND-OFF SLOT (MEMBER_DEVICE_Y_FIT): its word, whose words the store takes device to
    # device below (`seq_rows_open`) and RNN_FIT reads in place; a host y is the dense view it always was
    var y_there = call[].y.data < 0
    if not y_there:
        _dense(call[].y, MEMBER_F32, "y", estimator)
    if call[].y.rows != n * (steps_t if seq_out else 1):
        raise Error("ValueError: X and y have different numbers of rows")
    var outputs = call[].classes if slot[].classifier else call[].y.cols
    var labels = _labels(slot, call, estimator)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var cell = Int(w[unsafe_offset=1])
    var hidden = Int(w[unsafe_offset=2])
    var layers = Int(w[unsafe_offset=3])
    var total = xseq_run_rnn_param_count_dirs(cell, d, hidden, layers, outputs, dirs)
    var epochs = 1 if partial else Int(w[unsafe_offset=5])
    var schedule = xseq_run_rnn_schedule(Int(w[unsafe_offset=4]), n, epochs)
    var steps = schedule.steps
    slot[].fitted = False
    slot[].token = 0
    var seed: UInt64
    if w[unsafe_offset=19] != 0.0:
        seed = _entropy_seed()  # random_state=None: the model group's fixed None seed (core/seed_none.mojo)
    else:
        seed = UInt64(Int(w[unsafe_offset=17])) | (UInt64(Int(w[unsafe_offset=18])) << 32)
    var offset = 0
    if o[unsafe_offset=18] != 0.0:
        # warm_start / partial_fit: the imported parameters (the door checked their count).
        if len(slot[].params) != total:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the imported recurrent parameters do not fit this layout")
        # lane seeds round 2: the child stream fit's own (past the `total` init draws), so a warm / partial call's
        # epoch k is fit's epoch k (was child(seed, 0): another stream than the cold fit's)
        offset = total
    else:
        slot[].params = List[Float32](length=total, fill=0.0)
        var bound = xseq_run_rnn_bound(Float64(hidden))
        offset = xseq_run_uniform(_output_entry(call), Int(slot[].params.unsafe_ptr()), total, seed, 0, -bound, bound)
    var child = xseq_stream_child_seed(seed, offset)
    # partial_fit's optimizer state (sequence/rnn_state_words.mojo), kept between calls.
    var t0 = 0
    var state = 0
    if partial:
        if o[unsafe_offset=19] != 0.0:
            if len(slot[].opt) != 3 * total + RNN_STATE_TAIL:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the imported recurrent optimizer block does not fit this layout")
            t0 = rnn_state_steps(slot[].opt[3 * total + 3], slot[].opt[3 * total + 4], slot[].opt[3 * total + 5])
        else:
            slot[].opt = List[Float32](length=3 * total + RNN_STATE_TAIL, fill=0.0)
            slot[].opt[3 * total] = 1.0
            slot[].opt[3 * total + 1] = 1.0
            slot[].opt[3 * total + 2] = 1.0
        state = Int(slot[].opt.unsafe_ptr())
    else:
        slot[].opt = List[Float32]()
    # The rates of the steps t0 .. t0 + steps - 1 (`_rnn_rates_from`). LOOP-NEURAL (2026-12-06): a constant rate
    # fills this call's `steps` words only; the schedule's series is evaluated from step 0 (its exact values), so
    # only it pays for the t0 earlier steps. Was t0 + steps words at every partial_fit (a cost growing with the
    # stream's length, as the old door's `_rnn_rates_from` paid it); the same rates.
    var scheduled = w[unsafe_offset=20] != 0.0
    var skip = t0 if scheduled else 0
    var rates = List[Float32](length=skip + steps, fill=Float32(w[unsafe_offset=7]))
    if scheduled:
        var spec = LrSpec(Int(w[unsafe_offset=22]), Int(w[unsafe_offset=23]), Int(w[unsafe_offset=24]), Int(w[unsafe_offset=25]), w[unsafe_offset=26], w[unsafe_offset=27], w[unsafe_offset=28], w[unsafe_offset=29])
        optimizer_schedule_evaluation(Int(w[unsafe_offset=21]), spec, t0 + steps, True).fill(
            _F32P(unsafe_from_address=Int(rates.unsafe_ptr())))
    slot[].curve = List[Float32](length=steps, fill=0.0)
    var nv = Int(o[unsafe_offset=7])
    slot[].vcurve = List[Float32](length=epochs + 2, fill=0.0) if nv > 0 else List[Float32]()
    slot[].loop = fit_loop_words()
    slot[].stream = List[Int64]()
    var optimizer = XseqOptimizer(Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10]), [w[unsafe_offset=11], w[unsafe_offset=12], w[unsafe_offset=13], w[unsafe_offset=14], w[unsafe_offset=15], w[unsafe_offset=16]])
    var request = XseqRnnFitRequest(cell, d, hidden, layers, outputs, _task(slot[].classifier, labels), n, steps_t,
        epochs, schedule.batch, w[unsafe_offset=6] != 0.0, child)
    var rates_at = Int(rates.unsafe_ptr()) + 4 * skip
    # THE RESIDENT ROUTE (core/seq_member_rows.mojo; lane w90-rnn-fold): under a row index X's fold is taken on the
    # device out of the scope's store (X word `-(slot + 1)`, resolved by the device dispatch for RNN_FIT in either
    # form, sequence/model_device_dispatch.mojo `seq_x_slot_resolve`) or gathered on the host without a pin, as
    # `_fit`. Without an index X is the caller's view as before (a hold-out's training prefix from `_fit_c` is a view,
    # never put in the scope under the whole X's pin). One branch per fit. (audit w1108a) An X in a hand-off slot, or its
    # training prefix, is taken into the member store device to device, as an MLP's.
    # (lane w1121) with a target in a slot the store takes its words too (`member_rows_open`'s hand-off y, one
    # device-to-device take a fit), and the fit reads `held.y`; otherwise nothing of y is asked of it
    var y_cols = call[].y.cols if y_there else 0
    var held = SeqRows(n, call[].x.cols, call[].x.data, 0)
    if indexed or call[].x.data < 0:
        held = seq_rows_open(call, y_cols, estimator)
    var y_at = held.y if y_there else call[].y.data
    try:
        if o[unsafe_offset=16] != 0.0:
            xseq_run_rnn_fit(_model_entry(call), request, optimizer, held.x, y_at,
                Int(slot[].params.unsafe_ptr()), Int(slot[].curve.unsafe_ptr()), rates_at, _at(o, _FIT_OPTIONS, _AT_LENGTHS),
                Int(slot[].loop.unsafe_ptr()))
        else:
            var sw = call[].weights.data if call[].weights.rows > 0 else 0
            var options = XseqRnnFitOptions(dirs, seq_out, o[unsafe_offset=2] != 0.0, sw, o[unsafe_offset=17] != 0.0,
                _at(o, _FIT_OPTIONS, _AT_CLASS_WEIGHTS), _at(o, _FIT_OPTIONS, _AT_H0), _at(o, _FIT_OPTIONS, _AT_C0), nv,
                Int(o[unsafe_offset=8]), o[unsafe_offset=9] != 0.0, _at(o, _FIT_OPTIONS, _AT_X_VAL),
                _at(o, _FIT_OPTIONS, _AT_Y_VAL), _at(o, _FIT_OPTIONS, _AT_LENGTHS_VAL),
                Int(slot[].vcurve.unsafe_ptr()) if nv > 0 else 0, state, o[unsafe_offset=13], o[unsafe_offset=14], o[unsafe_offset=15])
            xseq_run_rnn_fit_options(_model_entry(call), request, optimizer, held.x, y_at,
                Int(slot[].params.unsafe_ptr()), Int(slot[].curve.unsafe_ptr()), rates_at, _at(o, _FIT_OPTIONS, _AT_LENGTHS),
                Int(slot[].loop.unsafe_ptr()), options)
    finally:
        seq_rows_close(call, held)
    _ = held^  # the fold's words live past the run
    _ = rates^
    var per = (n + schedule.batch - 1) // schedule.batch
    var run = epochs
    if nv > 0:
        run = Int(slot[].vcurve[epochs])
    var classes = outputs if slot[].classifier else 0
    slot[].scalars = [Float64(t0 + run * per), Float64(steps_t), Float64(d), Float64(outputs), Float64(classes)]
    slot[].dirs = dirs
    # the door's PACK spans (bindings/member_rnn_boundary_door.mojo:422-436): loss_curve_ is the run's
    # n_iter - t0 = run * per losses, validation_loss_ the `run` epochs, best_epoch_ the word after them
    slot[].curve_used = run * per
    slot[].v_epochs = epochs if nv > 0 else -1
    slot[].seq_out = seq_out
    slot[].multilabel = labels
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp
    slot[].fitted = True


@fieldwise_init
struct SequenceCHoldout(ImplicitlyCopyable, Movable):
    """The public fit's split of X (THE C FORM): `cut` training sequences, then `held` validation sequences (0:
    none)."""
    var cut: Int
    var held: Int


def sequence_c_holdout(early: Bool, fraction: Float64, n_all: Int, partial: Bool) raises -> SequenceCHoldout:
    """The public door's hold-out (bindings/member_rnn_boundary_door.mojo `_rnn_public_fit`, early_stopping
    without validation_data): the last validation_fraction of the sequences, at least one, in their order; never
    on partial_fit. Its refusal in the door's words."""
    if not early or partial:
        return SequenceCHoldout(n_all, 0)
    var nv = max(1, Int(fraction * Float64(n_all)))
    if nv >= n_all:
        raise Error("ValueError: early_stopping needs more sequences than validation_fraction holds out")
    return SequenceCHoldout(n_all - nv, nv)


def sequence_c_fit_words(raw: _F64P, held: Int, x_val: Int, y_val: Int, warm: Bool, resume: Bool,
                         partial: Bool, class_weights: Int, weighted: Bool, sw_steps: Bool,
                         arrays: SequenceFitArrays) -> List[Float64]:
    """The twenty option words of the public fit (module note, THE C FORM) from the schema's raw words `raw`, as
    the public door builds them (bindings/member_rnn_boundary_door.mojo `_rnn_public_fit` over
    bindings/xseq_neural_native_door.mojo `rnn_field_options` and `RnnFieldOptions.plain`): `arrays` the fit's
    lengths, h_0, c_0 and validation lengths (lane lack-b3: their addresses, 0 when not given);
    `class_weights` the address of the k float32 class weights (0: none); `weighted` sample weights in `call.weights`,
    `sw_steps` one per step (word [17]); the door's `plain` is False with either (lane P3 M-MLPSEQ),
    and with h_0 (the door's `h0 is None`); `held` validation sequences at `x_val` / `y_val`, restored to the best
    epoch unless `restore_best=False` (raw word [9] 1: the fit method's keyword, packed as its `fresh_word` so that
    a call without keywords keeps the door's default True); `warm` / `resume` decided by the caller against the
    state's own blocks."""
    var dirs = 2 if raw[unsafe_offset=0] != 0.0 else 1
    var seq_out = raw[unsafe_offset=1] != 0.0
    var no_bias = raw[unsafe_offset=2] == 0.0
    var early = raw[unsafe_offset=20] != 0.0
    var restore = raw[unsafe_offset=9] == 0.0
    var plain = (not seq_out and dirs == 1 and raw[unsafe_offset=13] == 0.0 and not no_bias and raw[unsafe_offset=14] == 0.0 and not early
                 and raw[unsafe_offset=18] == 0.0 and held == 0 and not partial and class_weights == 0 and not weighted
                 and arrays.h0 == 0)
    var patience = Float64(Int(raw[unsafe_offset=22])) if (early and held > 0) else 0.0
    var words: List[Float64] = [
        Float64(dirs), 1.0 if seq_out else 0.0, 1.0 if no_bias else 0.0, 0.0, 0.0, 0.0, 0.0, Float64(held),
        patience, 1.0 if (held > 0 and restore) else 0.0, 0.0, 0.0, 0.0,
        raw[unsafe_offset=13], raw[unsafe_offset=14], raw[unsafe_offset=15],
        1.0 if plain else 0.0, 1.0 if sw_steps else 0.0, 1.0 if warm else 0.0, 1.0 if resume else 0.0,
    ]
    _told(words, arrays.lengths, class_weights, arrays.h0, arrays.c0, x_val, y_val, arrays.lengths_val)
    return words^


def _told(mut words: List[Float64], lengths: Int, class_weights: Int, h0: Int, c0: Int, x_val: Int, y_val: Int,
          lengths_val: Int):
    """A fit's seven addresses after its option words, in the order of `_AT_*`, 0 for none."""
    address_words(words, lengths)
    address_words(words, class_weights)
    address_words(words, h0)
    address_words(words, c0)
    address_words(words, x_val)
    address_words(words, y_val)
    address_words(words, lengths_val)


# ---------------------------------------------------------------- THE C FORM's fit arrays (lane lack-b3)
# Python's fit / partial_fit(X, y, lengths, sample_weight, h_0, c_0, validation_data, restore_best) through the C
# library: the fit method declares its arrays (core/schema/sequence.json "arrays", grammar C54), which the core lends
# the member as the caller's own words, no copy (docs/plans/WIRE_WAVE1_CONTRACT.md A2 / A3.1: `call.arrays`,
# `call.array_count`, `call.array_ranks`, `call.array_shapes`, `call.array_dtypes`), in the declared order: [0]
# lengths, [1] h_0, [2] c_0, then validation_data's items (X_val, y_val[, lengths_val]), a NULL pointer for an array
# not given. Each is float32 row-major (the core casts any other dtype it takes once, before the call); a
# classifier's y_val is the int32 class codes of THIS fit's classes (the core codes it as it codes y: WIRING). The
# door's checks and words (bindings/member_rnn_boundary_door.mojo `_rnn_fit_op` :747-787, `_rnn_public_fit`
# :240-357; bindings/xseq_neural_native_door.mojo `_rnn_fit_lengths`, `_rnn_state_arg`, `_rnn_c0_check`).

comptime _FA_LENGTHS = 0
comptime _FA_H0 = 1
comptime _FA_C0 = 2
comptime _FA_VALIDATION = 3
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


@fieldwise_init
struct SequenceFitArrays(ImplicitlyCopyable, Movable):
    """The fit's array keywords as addresses into the caller's words (0: not given) and validation_data's views."""
    var lengths: Int
    var h0: Int
    var c0: Int
    var lengths_val: Int
    var x_val: MemberMatrix
    var y_val: MemberMatrix
    var given: Bool


def _no_fit_arrays() -> SequenceFitArrays:
    return SequenceFitArrays(0, 0, 0, 0, MemberMatrix(), MemberMatrix(), False)


def _fa_count(call: _CallP, i: Int) -> Int:
    """Array i's element count (the product of its extents; a rank-0 array is one value)."""
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i])
    var extents = _I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])
    var count = 1
    for k in range(rank):  # small-loop(the extents of one array, rank <= 8)
        count *= Int(extents[unsafe_offset=k])
    return count


def _fa_extent(call: _CallP, i: Int, k: Int) -> Int:
    var rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=i])
    if k >= rank:
        return 1
    return Int(_I64P(unsafe_from_address=_IntP(unsafe_from_address=call[].array_shapes)[unsafe_offset=i])[unsafe_offset=k])


def _held_numbers(first: Int, count: Int) -> List[Int64]:
    """The row numbers `first` .. `first + count` (lane w1121a): the index a device gather of the early-stopping
    hold-out's rows reads (core/member_device_io.mojo `member_handoff_rows_at`). Once per fit; no row is read."""
    var numbers = List[Int64](length=max(count, 1), fill=Int64(0))
    for i in range(count):  # small-loop(the held-out rows' numbers: an index, no row of the data is read)
        numbers[i] = Int64(first + i)
    return numbers^


def _valid_steps_counted(call: _CallP, codes: MemberMatrix, k: Int, lengths: Int, steps: Int, mut counts: List[Int64]) raises -> Bool:
    """`member_handoff_class_counts` of the codes of sequences of `steps` steps, each sequence's first ones alone, as many as
    its length (`lengths`, the fit's admitted float32 lengths, which go up, or the word of their slot): XP_DEV_CLASS_COUNTS
    with their address."""
    var home = List[Int32](length=k, fill=Int32(0))
    var at: List[Int] = [Int(home.unsafe_ptr()), lengths]
    var said = xp_transport_call(xp_store_ref(call[].route.mode, call[].route.vendor), XP_DEV_CLASS_COUNTS, at,
                                 [member_slot_of(codes), codes.rows * codes.cols, k, 0, steps])
    counts = List[Int64](capacity=k)
    for c in range(k):  # small-loop(the fit's classes, once per fit)
        counts.append(Int64(home[c]))  # (written through its address above)
    return said == 0


def _balanced_there(call: _CallP, codes: MemberMatrix, k: Int, lengths: Int = 0, steps: Int = 0) raises -> List[Float64]:
    """class_weight='balanced' over class codes IN A SLOT (lane w1121a): the rows of each of the `k` classes counted
    ON THE DEVICE (one reduction, k integers home, no row of the target), then scikit-learn's n / (k count_c) in the
    host pass's own arithmetic (`xseq_run_balanced_class_weights`: the same integers and the same divisions, so the
    weights are the same words). With `lengths` (not 0) each sequence's valid steps alone count, as there."""
    var counts = List[Int64]()
    if not (_valid_steps_counted(call, codes, k, lengths, steps, counts) if lengths != 0 else member_handoff_class_counts(
            call[].route, codes, k, counts)):
        raise Error("ValueError: a label is not one of the fitted classes")
    var total = 0
    for c in range(k):  # small-loop(the fit's classes, once per fit)
        total += Int(counts[c])
    var out = List[Float64]()
    for c in range(k):  # small-loop(the fit's classes, once per fit)
        if counts[c] == 0:
            raise Error("ValueError: class_weight='balanced' needs every class in y")
        out.append(Float64(total) / (Float64(k) * Float64(counts[c])))
    return out^


def _fa_address(call: _CallP, i: Int, want: Int, what: String, estimator: String) raises -> Int:
    """Array i's address (0: not given, or past the given count), refused unless dense row-major of dtype `want`."""
    if i >= call[].array_count:
        return 0
    var address = _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=i]
    if address == 0:
        return 0
    var dtype = Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=i])
    if (dtype & 255) != want or (dtype & 256) != 0:
        raise Error("TypeError: mojolearn core C API: " + estimator + ".fit's " + what + " reaches the member as "
            + (String("float32") if want == MEMBER_F32 else String("int32 class codes")) + " row-major (the core "
            + "casts it once), got dtype word " + String(dtype))
    return address


def _fit_arrays(slot: _SlotP, call: _CallP, n: Int, steps_t: Int, d: Int, dirs: Int,
                source: Bool) raises -> SequenceFitArrays:
    """The fit's arrays (section note), checked in the door's order and words: lengths (one per sequence, each a
    whole number from 1 to n_timesteps), validation_data (two or three items: X_val with the training sequences'
    steps and features, y_val, lengths_val), h_0 / c_0 of shape (num_layers * num_directions, n_samples,
    hidden_size), c_0 the LSTM's and only with h_0. Views of the caller's words, no copy. Once per fit: a few word
    reads, and the lengths' admission (one pass over n words, the door's). An address below 0 is the word of the slot a
    session lent lengths, h_0 or c_0 in (lane w1183; core/member_keyword_slot.mojo): the lengths are checked there."""
    if call[].array_count <= 0 or call[].arrays == 0:
        return _no_fit_arrays()
    var estimator = _name(slot)
    var got = _no_fit_arrays()
    got.given = True
    got.lengths = _fa_address(call, _FA_LENGTHS, MEMBER_F32, "lengths", estimator)
    if got.lengths != 0:
        if _fa_count(call, _FA_LENGTHS) != n:
            raise Error("ValueError: lengths must hold one length per sequence (" + String(n) + ")")
        if got.lengths < 0:
            member_lengths_check(call[].route, got.lengths, n, steps_t, "fit")
        else:
            xseq_run_lengths_check(got.lengths, n, steps_t, "fit")
    var items = call[].array_count - _FA_VALIDATION
    if items > 0:
        if items != 2 and items != 3:
            raise Error("ValueError: validation_data must be (X_val, y_val) or (X_val, y_val, lengths_val)")
        var vx = _fa_address(call, _FA_VALIDATION, MEMBER_F32, "validation_data's X_val", estimator)
        # class codes, int32; or (lane w1198) a label indicator's float32 truth in a slot (core/member_handed_y.mojo
        # `handed_indicator`), whose word lies below 0
        var y_word = MEMBER_I32 if slot[].classifier else MEMBER_F32
        if (slot[].multilabel and _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=_FA_VALIDATION + 1] < 0
                and (Int(_I64P(unsafe_from_address=call[].array_dtypes)[unsafe_offset=_FA_VALIDATION + 1]) & 255) == MEMBER_F32):
            y_word = MEMBER_F32
        var vy = _fa_address(call, _FA_VALIDATION + 1, y_word, "validation_data's y_val", estimator)
        if vx == 0 or vy == 0:
            raise Error("ValueError: validation_data must be (X_val, y_val) or (X_val, y_val, lengths_val)")
        var x_rank = Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=_FA_VALIDATION])
        var nv = _fa_extent(call, _FA_VALIDATION, 0)
        var vsteps = _fa_extent(call, _FA_VALIDATION, 1) if x_rank == 3 else steps_t
        if x_rank != 3 and x_rank != 2:
            raise Error("ValueError: validation_data's X_val must be 3-D (n_samples, n_timesteps, n_features)")
        if vsteps != steps_t:
            if source:
                raise Error("ValueError: fit(source=): the validation sequences must be padded to the source's "
                            + "max_length (" + String(steps_t) + " steps)")
            raise Error("ValueError: the validation sequences must have the training sequences' n_timesteps")
        var view = MemberMatrix(vx, nv, _fa_count(call, _FA_VALIDATION) // max(nv, 1))
        view.steps = steps_t
        if view.cols != steps_t * d:
            raise Error("ValueError: validation_data's X_val must have the training X's n_timesteps and n_features")
        got.x_val = view
        var y_count = _fa_count(call, _FA_VALIDATION + 1)
        got.y_val = MemberMatrix(vy, nv, y_count // max(nv, 1), y_word)
        if items == 3:
            got.lengths_val = _fa_address(call, _FA_VALIDATION + 2, MEMBER_F32, "validation_data's lengths_val",
                                          estimator)
            if got.lengths_val != 0:
                if _fa_count(call, _FA_VALIDATION + 2) != nv:
                    raise Error("ValueError: lengths must hold one length per sequence (" + String(nv) + ")")
                if got.lengths_val < 0:  # (lane w1198: in a slot, as the lengths above)
                    member_lengths_check(call[].route, got.lengths_val, nv, vsteps, "validation")
                else:
                    xseq_run_lengths_check(got.lengths_val, nv, vsteps, "validation")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var hidden = Int(w[unsafe_offset=2])
    var slots = Int(w[unsafe_offset=3]) * dirs  # this fit's directions (bidirectional), as the door's `fo.dirs`
    var shape = "(" + String(slots) + ", " + String(n) + ", " + String(hidden) + ")"
    got.h0 = _fa_address(call, _FA_H0, MEMBER_F32, "h_0", estimator)
    got.c0 = _fa_address(call, _FA_C0, MEMBER_F32, "c_0", estimator)
    if got.h0 != 0 and (Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=_FA_H0]) != 3
                        or _fa_extent(call, _FA_H0, 0) != slots or _fa_extent(call, _FA_H0, 1) != n
                        or _fa_extent(call, _FA_H0, 2) != hidden):
        raise Error("ValueError: h_0 must have shape (num_layers * num_directions, n_samples, hidden_size) = "
            + shape)
    if got.c0 != 0 and (Int(_I64P(unsafe_from_address=call[].array_ranks)[unsafe_offset=_FA_C0]) != 3
                        or _fa_extent(call, _FA_C0, 0) != slots or _fa_extent(call, _FA_C0, 1) != n
                        or _fa_extent(call, _FA_C0, 2) != hidden):
        raise Error("ValueError: c_0 must have shape (num_layers * num_directions, n_samples, hidden_size) = "
            + shape)
    if got.c0 != 0 and got.h0 == 0:
        raise Error("ValueError: c_0 needs h_0")
    if got.c0 != 0 and Int(w[unsafe_offset=1]) != _CELL_LSTM:
        raise Error("ValueError: c_0 is the LSTM's cell state; GRU and RNN take h_0 only")
    return got


def _c_form(call: _CallP) -> Bool:
    """A FIT / PARTIAL_FIT under option words in THE C FORM (module note): twenty-three words (a regressor's),
    twenty-four (a classifier's: class_weight at [23]), or a classifier's 26 + k with a dict class_weight's table
    (lane mlpseq). The last can have the door's streamed form's count (fifty, k = 24): the streamed form hands X as
    an empty view (it reads its source) and its [23] / [24] are records / max_length, so the table form also needs
    the C form's lent X and its own count. Once per fit: a few compares, no lookup."""
    if call[].params == 0:
        return False
    var count = call[].param_count
    if count == _C_FIT_WORDS or count == _C_FIT_WORDS + 1:
        return True
    if count < _CW_WORD + 3:
        return False
    var raw = _F64P(unsafe_from_address=call[].params)
    # lane lack-b3: a C-form fit(source=) lends no X either; its source word [16] (the BatchSource state's handle
    # bits) is never 0, where the door's streamed form writes 0 at [16]
    if call[].x.rows <= 0 and raw[unsafe_offset=_C_SOURCE_WORD] == 0.0:
        return False
    return raw[unsafe_offset=_CW_WORD] == Float64(MEMBER_CW_DICT) and count == _CW_WORD + 3 + Int(raw[unsafe_offset=_CW_WORD + 1])


#: lane lack-b3: THE C FORM's fit(source=) words (core/schema/sequence.json fit / partial_fit `source` and `steps`):
#: raw word [16] the BatchSource state's C handle as int64 bits (0: none), [17] partial_fit's steps (0: None)
comptime _C_SOURCE_WORD = 16
comptime _C_STEPS_WORD = 17


def _fit_c(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """THE C FORM (module note): the twenty words of the public fit from the schema's raw settings, the hold-out
    as two views into the caller's X and target, a classifier's codes as the float32 target, then `_fit_options`
    over those views (one RUN for both adapters). The caller's views and words are restored before returning.
    Once per fit: a few word reads and, for a classifier, one pass over the codes (`xseq_codes_f32`, as `_fit`).

    THE RESIDENT ROUTE under a row index (lane w90-rnn-fold, 2026-12-14; `_fit_options` says why): the fold's target
    and sample weights are taken here in host row tasks (`_fold_view`), then `_fit_c_views` reads the fold as the
    sequences of this fit: its early-stopping hold-out is the fold's last sequences (their X taken in host row tasks as
    the validation X the fit reads on the host, as validation_data is), the training rows the index's first `cut`
    entries, whose X `_fit_options_run` takes on the device out of the scope's store. The fit's arrays (lengths, h_0,
    c_0) are the fold's own, which whoever fits the fold cut (lane w1087; core/member_fit_handed.mojo `FoldHanded`: one
    value a sequence of the whole X is the fold's in the index's order, any other is whole). The call's views are
    restored."""
    var estimator = _name(slot)
    var raw = _F64P(unsafe_from_address=call[].params)
    if raw[unsafe_offset=_C_SOURCE_WORD] != 0.0:
        _fit_c_source(slot, call, partial)  # lane lack-b3: fit(source=) / partial_fit(source=, steps=)
        return
    if call[].row_index.rows == 0:
        _fit_c_views(slot, call, partial)
        return
    _whole(call, estimator)
    _fold_index(call, estimator)
    var whole_y = call[].y
    var whole_w = call[].weights
    if slot[].classifier and not (whole_y.cols > 1 and whole_y.dtype == MEMBER_F32):  # (a label indicator is float32)
        _dense(whole_y, MEMBER_I32, "y (class codes)", estimator)
    else:
        _dense(whole_y, MEMBER_F32, "y", estimator)
    if whole_w.rows > 0:
        _dense(whole_w, MEMBER_F32, "sample_weight", estimator)
    var y_keep = List[Int32]()
    var w_keep = List[Int32]()
    var y_fold = _fold_view(call, whole_y, y_keep, "y")
    var w_fold = _fold_view(call, whole_w, w_keep, "sample_weight")
    call[].y = y_fold
    call[].weights = w_fold
    try:
        _fit_c_views(slot, call, partial)
    finally:
        call[].y = whole_y
        call[].weights = whole_w
    _ = len(y_keep)  # the fold's words are read through the views above: alive past the fit
    _ = len(w_keep)


def _fit_c_views(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """`_fit_c` over the call's views: X the whole X, with a row index (then y and the weights are the fold's)
    or without one."""
    var estimator = _name(slot)
    var raw = _F64P(unsafe_from_address=call[].params)
    _whole(call, estimator)
    var whole_index = call[].row_index
    var indexed = whole_index.rows > 0
    # output="sequence" (lane P3 M-MLPSEQ, C_LIBRARY_PASS3_SPEC.md 2.4): one target row per STEP, n T rows in sequence
    # order (the door's target, bindings/xseq_neural_native_door.mojo `_rnn_target`): a regressor's y as (n T) x O
    # or n x (T O) (the same row-major words as Python's (n, T, O)), a classifier's codes as n T codes ((n T) x 1 or
    # n x T; labels go through the core's encoder as one vector of n T labels). With lengths (lane lack-b3: the fit's
    # arrays) the padded steps' targets are not read by the loss (the kernel masks them); a classifier's padded-step
    # labels are still coded by the core with the rest (the door codes valid steps only: WIRING lack-b3 W-SEQ-LABELS).
    var seq_out = raw[unsafe_offset=1] != 0.0
    var steps_t = _sequences(call[].x, estimator)
    var n_all = seq_rows_count(call)  # the fold's sequences under a row index, else X's
    var d = call[].x.cols // steps_t
    xseq_run_rnn_dims_check(n_all, steps_t)
    var rows_per = steps_t if seq_out else 1
    if not seq_out:
        sequence_admit_target(slot[].classifier, n_all, call[].y.rows)
    var outputs: Int
    var ycols: Int
    # (lane w1121) A TARGET IN A HAND-OFF SLOT (MEMBER_DEVICE_Y_FIT; `_fit_options_run` hands its word to RNN_FIT,
    # which reads it in place; the word is negative once the hand-off door has been opened, core/member_device_io.mojo
    # `member_handoff_enter`, so this is the same test `member_y_home` makes). A classifier's codes are cast to float32
    # ON THE DEVICE (the host pass `xseq_codes_f32` is for a host y), into a slot this fit frees after the run.
    # (lane w1121a) THE TWO FORMS THAT READ THE TARGET'S VALUES are served where it lies: early stopping's hold-out
    # by a device gather of its rows (below), class_weight='balanced' by a device count of the codes, of each
    # sequence's valid steps alone where output="sequence" is given lengths (`_balanced_there`).
    var y_there = call[].y.data < 0
    var y_made = MemberHandoff()
    var v_blocks = List[MemberHandoff]()  # (lane w1121a) the hold-out's slots, this fit's own
    var target = call[].y.data
    var codes = List[Float32]()
    var labels = not seq_out and _labels(slot, call, estimator, y_there)
    if partial and slot[].fitted and labels != slot[].multilabel and slot[].classifier:
        # a step of a fitted network keeps its kind of target (MLPClassifier's words, training/mlp_member.mojo)
        if labels:
            raise Error("ValueError: The object was not fitted with multilabel input.")
        raise Error("ValueError: this " + estimator + " was fitted on a label indicator: y must be of shape (n_samples, "
            + String(Int(slot[].scalars[4])) + ")")
    if labels:
        # (module note, MULTILABEL) the indicator is the target the loss reads, one word a label
        outputs = call[].classes
        ycols = outputs
    elif slot[].classifier:
        if not y_there:
            _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
        if seq_out and (call[].y.rows * call[].y.cols != n_all * steps_t
                        or (call[].y.cols != 1 and call[].y.cols != steps_t)):
            raise Error("ValueError: y must have shape (n_samples, n_timesteps): one label per step")
        if call[].classes < 2:
            raise Error("classification needs at least two classes")
        outputs = call[].classes
        ycols = 1
        # The int32 codes as the float32 target the options form reads (the door hands its encoded float32).
        if y_there:
            # (lane w1121) the codes lie in a hand-off slot: cast there, in one device call (XP_DEV_INTS_F32), into a
            # slot this fit frees after its run; no row of them comes home
            y_made = member_y_floats(call[].route,
                                     member_word_view(call[].y.data, n_all * rows_per, 1))
            target = fold_x_word(y_made.slot)
        else:
            codes = List[Float32](length=n_all * rows_per, fill=0.0)
            xseq_codes_f32(_I32P(unsafe_from_address=call[].y.data), _F32P(unsafe_from_address=Int(codes.unsafe_ptr())),
                n_all * rows_per)
            target = Int(codes.unsafe_ptr())
    else:
        if not y_there:
            _dense(call[].y, MEMBER_F32, "y", estimator)
        if not seq_out:
            outputs = call[].y.cols
        elif call[].y.rows == n_all * steps_t:
            outputs = call[].y.cols
        elif call[].y.rows == n_all and call[].y.cols % steps_t == 0 and call[].y.cols > 0:
            outputs = call[].y.cols // steps_t
        else:
            raise Error("ValueError: y must have shape (n_samples, n_timesteps[, n_outputs])")
        ycols = outputs
        if partial and slot[].fitted and len(slot[].scalars) > 3 and Int(slot[].scalars[3]) != outputs:
            # the deleted door's refusal (old bindings/xseq_neural_native_door.mojo:561-562 `_rnn_target`, lane
            # deleted-doors-audit): a partial_fit of another target width silently restarted from fresh weights
            raise Error("ValueError: y must have the fitted n_outputs_")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var dirs = 2 if raw[unsafe_offset=0] != 0.0 else 1
    var total = xseq_run_rnn_param_count_dirs(Int(w[unsafe_offset=1]), d, Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), outputs, dirs)
    # The door's warm start: the fitted parameters when they fit this layout; partial_fit's kept optimizer block
    # when it fits too (`_rnn_public_fit` :325-341, over the estimator's params_ / _optimizer_state_).
    var warm = ((raw[unsafe_offset=18] != 0.0 or partial) and slot[].fitted and len(slot[].params) == total
                and labels == slot[].multilabel)
    var resume = partial and warm and len(slot[].opt) == 3 * total + RNN_STATE_TAIL
    # lane lack-b3: the fit's arrays (lengths, h_0, c_0, validation_data), views of the caller's words; a fit
    # given none pays one count test
    var arrays = _fit_arrays(slot, call, n_all, steps_t, d, dirs, False)
    var x_val = 0
    var y_val = 0
    var v_codes = List[Float32]()
    var v_rows = List[Int32]()  # a fold's held-out X (row index only)
    # (lane w1121a) the held-out rows' numbers, read by the device gathers of the hold-out (X and the target), and
    # whether this fit's hold-out lies in slots at all
    var v_numbers = List[Int64]()
    var vy_numbers = List[Int64]()
    var v_gather = False
    var v_cast = 0  # validation_data's class codes that lie in a slot: how many (lane w1198)
    var hold: SequenceCHoldout
    var whole_eval_x = call[].eval_x
    var whole_eval_y = call[].eval_y
    if arrays.x_val.rows > 0:
        # validation_data through the fit's arrays (lane lack-b3): lent as eval_x / eval_y for the reading below,
        # restored after the fit
        call[].eval_x = arrays.x_val
        call[].eval_y = arrays.y_val
    if call[].eval_x.rows > 0:
        # validation_data (Python's fit / partial_fit(validation_data=(X_val, y_val)); lane AUDIT-P3-M-MLPSEQ): the
        # fit's held-out set as the member ABI lends it (core/member_abi.mojo MemberCall `eval_x` / `eval_y`): X_val
        # dense float32 with X's columns (the same n_timesteps and features), y_val float32 targets (one row per
        # sequence, or per step with output="sequence") for a regressor, int32 class codes of THIS fit's classes for a
        # classifier (coded by the caller as a labelled score codes its y). It replaces early_stopping's hold-out, as
        # the door's (`_rnn_public_fit` :262-264: validation given, no hold-out). A Pipeline or a search lends it so (lane
        # w1087: core/member_fit_arrays.mojo `_validation_data`), its lengths_val as the held-out rows' weights.
        var nv = call[].eval_x.rows
        _dense(call[].eval_x, MEMBER_F32, "X_val", estimator)
        if call[].eval_x.steps > 0 and call[].eval_x.steps != steps_t:
            raise Error("ValueError: the validation sequences must have the training sequences' n_timesteps")
        if arrays.x_val.rows == 0 and call[].eval_weights.rows > 0:
            _dense(call[].eval_weights, MEMBER_F32, "lengths_val", estimator)
            if call[].eval_weights.rows * call[].eval_weights.cols != nv:
                raise Error("ValueError: lengths must hold one length per sequence (" + String(nv) + ")")
            xseq_run_lengths_check(call[].eval_weights.data, nv, steps_t, "validation")
            arrays.lengths_val = call[].eval_weights.data
        if call[].eval_x.cols != call[].x.cols:
            raise Error("ValueError: validation_data's X_val must have the training X's n_timesteps and n_features")
        if slot[].classifier:
            # (lane w1198) a label indicator's truth in a slot is float32 already (core/member_handed_y.mojo `handed_indicator`)
            var v_floats = ycols > 1 and call[].eval_y.data < 0 and (call[].eval_y.dtype & 255) == MEMBER_F32
            _dense(call[].eval_y, MEMBER_F32 if v_floats else MEMBER_I32, "y_val (class codes)", estimator)
            var v_count = nv * rows_per * ycols  # (ycols 1, or a label indicator's columns: its 0 / 1 words)
            if call[].eval_y.rows * call[].eval_y.cols != v_count:
                raise Error("ValueError: validation_data's y_val must hold one label per sequence (per step with "
                    + "output='sequence'; every label of a label indicator)")
            if v_floats:
                y_val = call[].eval_y.data
            elif call[].eval_y.data < 0:
                v_cast = v_count  # (lane w1198: codes in a slot, cast there below, beside the hold-out's gathers)
            else:
                v_codes = List[Float32](length=v_count, fill=0.0)
                xseq_codes_f32(_I32P(unsafe_from_address=call[].eval_y.data),
                    _F32P(unsafe_from_address=Int(v_codes.unsafe_ptr())), v_count)
                y_val = Int(v_codes.unsafe_ptr())
        else:
            _dense(call[].eval_y, MEMBER_F32, "y_val", estimator)
            if call[].eval_y.rows * call[].eval_y.cols != nv * rows_per * ycols:
                raise Error("ValueError: validation_data's y_val must hold the training y's outputs for every "
                    + "sequence (every step with output='sequence')")
            y_val = call[].eval_y.data
        x_val = call[].eval_x.data
        hold = SequenceCHoldout(n_all, nv)
    else:
        hold = sequence_c_holdout(raw[unsafe_offset=20] != 0.0, raw[unsafe_offset=21], n_all, partial)
        if hold.held > 0:
            if indexed:
                # the fold's last `held` sequences (the index's last entries), taken in host row tasks as the
                # validation X the fit reads on the host (option word 10, as validation_data is); lane w90-rnn-fold
                call[].row_index = whole_index.rows_from(hold.cut, hold.held)
                try:
                    v_rows = seq_rows_target(call, MemberMatrix(call[].x.data, call[].x.rows, call[].x.cols),
                                             call[].x.cols)
                finally:
                    call[].row_index = whole_index
                x_val = Int(v_rows.unsafe_ptr())
            elif call[].x.data < 0:
                # (lane w1121a) X IN A HAND-OFF SLOT: the held-out sequences are GATHERED ON THE DEVICE, below, where
                # nothing between the gather and the fit can raise. Audit w1108a brought those rows home.
                v_gather = True
            else:
                x_val = call[].x.data + 4 * hold.cut * call[].x.cols
            if y_there:
                v_gather = True  # (lane w1121a) the target's held-out rows beside them, gathered there too
            else:
                y_val = target + 4 * hold.cut * rows_per * ycols
            if arrays.lengths < 0:
                v_gather = True  # (lane w1183) lengths in a slot: the held-out sequences' are gathered there too
            elif arrays.lengths != 0:
                # the door's cut of the admitted lengths (`_rnn_public_fit` :285-288): the held-out sequences'
                # lengths are the validation lengths, a view (the training fit reads the first `cut`)
                arrays.lengths_val = arrays.lengths + 4 * hold.cut
    # sample_weight (lane P3 M-MLPSEQ; the door's `_rnn_public_fit` :300-309): one weight per sequence, or with
    # output="sequence" one per step (n x T, given as n x T or as the C API's one vector of n T words, row-major as
    # Python's (n, T)); the held-out sequences' weights leave with them (validation is unweighted), so the training
    # view is the first `cut` rows. Read BEFORE class_weight, the door's order (lane AUDIT-P3-M-MLPSEQ: a bad weight
    # shape and a regressor's class_weight gave the class_weight words first; the C API's n T weight vector was
    # refused as a bad shape, so per-step weights were unreachable from C).
    var whole_w = call[].weights
    var weighted = call[].weights.rows > 0
    var sw_steps = False
    var train_w = MemberMatrix()
    if weighted:
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        var w_rows = call[].weights.rows
        var w_cols = call[].weights.cols
        var w_count = w_rows * w_cols
        if seq_out and steps_t > 1 and w_count == n_all * steps_t and (w_cols == steps_t or w_cols == 1
                                                                        or w_rows == 1):
            sw_steps = True
            train_w = MemberMatrix(call[].weights.data, hold.cut, steps_t)
        elif (w_rows == n_all and w_cols == 1) or (w_rows == 1 and w_cols == n_all):
            train_w = MemberMatrix(call[].weights.data, hold.cut, 1)
        else:
            raise Error("ValueError: sample_weight must have shape (n_samples,)"
                + (String(" or (n_samples, n_timesteps)") if seq_out else String("")))
    # class_weight (raw word 23 of a classifier's words, core/schema/sequence.json; a regressor's twenty-three words
    # have none: the schema refuses its class_weight). The door's `_rnn_class_weights` (bindings/
    # xseq_neural_native_door.mojo:417-450): 'balanced' over the training sequences' codes (after the hold-out cut),
    # scikit-learn's n / (k count_c); a dict as the core's fit matched its keys to THIS fit's classes (word 23
    # MEMBER_CW_DICT, then [k, all-one, k weights]: core/member_host_door.mojo `_class_weight_table`, the door's
    # `class_weight_dictionary_values` rule: a class no key names weighs 1, a key naming no class refused only when some
    # class is left unweighted); either narrowed by core/class_weight_plan.mojo `class_weight_plan` as the door narrows
    # it (all-one: no weights, the door's None). Once per fit: the class counts ('balanced', split over the host's
    # workers by xseq_run_class_counts) or k word reads (a dict), and k float32 words; nothing per epoch or row.
    var cw_mode = raw[unsafe_offset=_CW_WORD] if call[].param_count > _C_FIT_WORDS else 0.0
    var cw_words = List[Float32]()
    if cw_mode != 0.0 and not slot[].classifier:
        raise Error("ValueError: class_weight is for classifiers")
    if cw_mode != 0.0 and labels:
        raise Error("ValueError: class_weight weighs one class a sequence; y is a label indicator, whose sequences have "
            + "several labels: give sample_weight")
    if cw_mode == Float64(MEMBER_CW_DICT):
        # lane mlpseq (2026-12-07; was refused here: the table landed on dropout's word for k >= 7 while the word was
        # 4): the matched table after word 23
        var k = Int(raw[unsafe_offset=_CW_WORD + 1]) if call[].param_count > _CW_WORD + 2 else -1
        if k != outputs or call[].param_count != _CW_WORD + 3 + k:
            raise Error("RuntimeError: mojolearn core: " + estimator + "'s class_weight table holds " + String(k)
                + " classes for a fit of " + String(outputs))
        var values = List[Float64](length=k, fill=1.0)
        for c in range(k):  # small-loop(the fit's classes, once per fit)
            values[c] = raw[unsafe_offset=_CW_WORD + 3 + c]
        var plan = class_weight_plan(values, raw[unsafe_offset=_CW_WORD + 2] != 0.0)
        if not plan.all_one:
            swap(cw_words, plan.words)  # taken whole, the plan left destructible (AGENTS.md part 6)
    elif cw_mode == 1.0:
        # with output="sequence" and lengths only each sequence's valid steps count (the door's `_rnn_class_weights`
        # given `lengths if fo.seq_out`; lane lack-b3)
        # (lane w1121a) CODES IN A SLOT: counted ON THE DEVICE over the training sequences' codes, the same integers
        # the host pass counts, so the weights are the same words
        var ratios: List[Float64]
        if y_there:
            ratios = _balanced_there(call, member_word_view(call[].y.data, hold.cut * rows_per, 1), outputs,
                                     arrays.lengths if seq_out else 0, rows_per)
        else:
            var counted = arrays.lengths if seq_out else 0
            var home = List[Float32]()
            if counted < 0:  # (lane w1183: lengths in a slot beside codes on the host: home, once, counted)
                home = member_handoff_home(call[].route, member_word_view(counted, n_all, 1))
                counted = Int(home.unsafe_ptr())
            ratios = xseq_run_balanced_class_weights(target, hold.cut, rows_per, counted, outputs)
            _ = len(home)  # read through its address above
        var plan = class_weight_plan(ratios, False)
        if not plan.all_one:
            swap(cw_words, plan.words)  # taken whole, the plan left destructible (AGENTS.md part 6)
    var cw_at = Int(cw_words.unsafe_ptr()) if len(cw_words) > 0 else 0
    if v_gather:
        # (lane w1121a) THE EARLY-STOPPING HOLD-OUT ON THE DEVICE: its rows are an INDEX GATHER out of the slots the
        # fit already reads (one launch each, once per fit; the index is built here without reading a row), into slots
        # of the hand-off store that the fit copies device to device (sequence/recurrent.mojo `RnnFitSetup`, `Exec.take`; lane
        # w1183: they were looked up among the member store's slots, whose numbers are its own, so such a fit was refused
        # or read another's rows) and that this fit frees after its run. It is done HERE, with
        # only the packing of the option words between it and the fit, so no refusal above can leave a slot behind.
        if call[].x.data < 0:
            var lent = member_handoff_adopt(call[].route, member_word_view(call[].x.data, n_all, call[].x.cols))
            v_numbers = _held_numbers(hold.cut, hold.held)
            var vx_block = member_handoff_rows_at(lent, Int(v_numbers.unsafe_ptr()), hold.held)
            lent.slot = -1  # the caller's, not this fit's to free
            x_val = fold_x_word(vx_block.slot)
            v_blocks.append(vx_block^)
            _ = len(v_numbers)  # read through its address by the gather above
        if y_there:
            # `rows_per` rows of the target belong to one sequence with output="sequence"; a classifier's are the
            # float32 codes cast on the device above
            var y_lent = member_handoff_adopt(call[].route, member_word_view(target, n_all * rows_per, ycols))
            vy_numbers = _held_numbers(hold.cut * rows_per, hold.held * rows_per)
            var vy_block = member_handoff_rows_at(y_lent, Int(vy_numbers.unsafe_ptr()), hold.held * rows_per)
            y_lent.slot = -1  # the caller's (or `y_made`'s), not this gather's to free
            y_val = fold_x_word(vy_block.slot)
            v_blocks.append(vy_block^)
            _ = len(vy_numbers)  # read through its address by the gather above
        if arrays.lengths < 0:  # (lane w1183) and the held-out sequences' lengths; the fit reads the first `cut` of the rest
            var l_lent = member_handoff_adopt(call[].route, member_word_view(arrays.lengths, n_all, 1))
            var vl_numbers = _held_numbers(hold.cut, hold.held)
            var vl_block = member_handoff_rows_at(l_lent, Int(vl_numbers.unsafe_ptr()), hold.held)
            l_lent.slot = -1  # the caller's, not this fit's to free
            arrays.lengths_val = fold_x_word(vl_block.slot)
            v_blocks.append(vl_block^)
            _ = len(vl_numbers)  # read through its address by the gather above
    if v_cast > 0:
        # (lane w1198) as the training codes above: float32 in a slot of this fit's own, which it frees after its run
        var vc_block = member_y_floats(call[].route, member_word_view(call[].eval_y.data, v_cast, 1))
        y_val = fold_x_word(vc_block.slot)
        v_blocks.append(vc_block^)
    var words = sequence_c_fit_words(raw, hold.held, x_val, y_val, warm, resume, partial, cw_at, weighted, sw_steps,
                                     arrays)
    var whole_x = call[].x
    var whole_y = call[].y
    var whole_params = call[].params
    var whole_count = call[].param_count
    if indexed:
        # the training sequences: the index's first `cut` entries over the whole X (a view of the index, no copy),
        # taken on the device by `_fit_options_run` (lane w90-rnn-fold)
        call[].row_index = whole_index.rows_from(0, hold.cut)
    else:
        var train_x = MemberMatrix(call[].x.data, hold.cut, call[].x.cols)
        train_x.steps = steps_t
        call[].x = train_x
    call[].y = MemberMatrix(target, hold.cut * rows_per, ycols)
    call[].weights = train_w
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = len(words)
    try:
        _fit_options(slot, call, partial, True)
    finally:
        if y_made.slot >= 0:
            member_handoff_free(y_made)  # (lane w1121) the cast codes' slot, this fit's own
        if len(v_blocks) > 0:
            # (lane w1121a) the hold-out's gathered slots, this fit's own; freed after the fit read them. Each is
            # attempted even when one fails, and no failure here replaces the fit's own refusal
            _ = member_handoffs_free(v_blocks)
        call[].x = whole_x
        call[].y = whole_y
        call[].weights = whole_w
        call[].params = whole_params
        call[].param_count = whole_count
        call[].eval_x = whole_eval_x
        call[].eval_y = whole_eval_y
        call[].row_index = whole_index
    _ = len(codes)  # the float32 target and the words are read through the views above: alive past the fit
    _ = len(words)
    _ = len(cw_words)  # the class weights, the validation codes and a fold's held-out X: read through their addresses in
    _ = len(v_codes)  # the words
    _ = len(v_rows)


def _fit_stream(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """MEMBER_FIT_OPTIONS with thirty-two words: fit(source=) /
    partial_fit(source=) (the door's `_rnn_fit_source` RUN, moved, same
    words, same order): the parameters (the imported block, or the seeded
    draw), the optimizer block of PARTIAL_FIT, the rates t0 .. t0 + steps,
    the validation curve with the carried monitor, then RNN_FIT in its
    streamed form on the source the door keeps open (its native address in
    the words; the training image reads it in place, no Python). Fills the
    curve, the validation curve, the loop record and the stream block (the
    saved source part, then the position words)."""
    var estimator = _name(slot)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if call[].x.rows != 0 or call[].y.rows != 0 or call[].row_index.rows > 0:
        raise Error("TypeError: an " + estimator + " member's streamed fit reads its source, not X or y")
    if not call[].params:
        raise Error("mojolearn: internal error (please report it): a recurrent member's streamed fit takes thirty-two option"
                    + " words and nine addresses")
    var o = _F64P(unsafe_from_address=call[].params)
    var dirs = Int(o[unsafe_offset=0])
    var total = Int(o[unsafe_offset=22])
    var n = Int(o[unsafe_offset=23])
    var longest = Int(o[unsafe_offset=24])
    var d = Int(o[unsafe_offset=25])
    var outputs = Int(o[unsafe_offset=31])
    var v_epochs = Int(o[unsafe_offset=30])
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var cell = Int(w[unsafe_offset=1])
    var hidden = Int(w[unsafe_offset=2])
    var layers = Int(w[unsafe_offset=3])
    var n_params = xseq_run_rnn_param_count_dirs(cell, d, hidden, layers, outputs, dirs)
    slot[].fitted = False
    slot[].token = 0
    # The parameter draw's seed, and the dropout masks' seed from the
    # random_state alone (a fresh stream: the door's second XseqStream; with
    # random_state=None the model group's fixed None seed, core/seed_none.mojo).
    var explicit = UInt64(Int(w[unsafe_offset=17])) | (UInt64(Int(w[unsafe_offset=18])) << 32)
    if o[unsafe_offset=18] != 0.0:
        if len(slot[].params) != n_params:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the imported recurrent parameters do not fit this layout")
    else:
        var seed = _entropy_seed() if w[unsafe_offset=19] != 0.0 else explicit
        slot[].params = List[Float32](length=n_params, fill=0.0)
        var bound = xseq_run_rnn_bound(Float64(hidden))
        _ = xseq_run_uniform(_output_entry(call), Int(slot[].params.unsafe_ptr()), n_params, seed, 0, -bound, bound)
    var mask = xseq_stream_child_seed(_entropy_seed() if w[unsafe_offset=19] != 0.0 else explicit, 0)
    var t0 = 0
    var state = 0
    if partial:
        if o[unsafe_offset=19] != 0.0:
            if len(slot[].opt) != 3 * n_params + RNN_STATE_TAIL:
                raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the imported recurrent optimizer block does not fit this layout")
            t0 = rnn_state_steps(slot[].opt[3 * n_params + 3], slot[].opt[3 * n_params + 4],
                                 slot[].opt[3 * n_params + 5])
        else:
            slot[].opt = List[Float32](length=3 * n_params + RNN_STATE_TAIL, fill=0.0)
            slot[].opt[3 * n_params] = 1.0
            slot[].opt[3 * n_params + 1] = 1.0
            slot[].opt[3 * n_params + 2] = 1.0
        state = Int(slot[].opt.unsafe_ptr())
    else:
        slot[].opt = List[Float32]()
    # LOOP-NEURAL (2026-12-06): a constant rate fills this call's `total` words only (as `_fit_options`); only a
    # schedule's series, evaluated from step 0, pays for the t0 earlier steps.
    var scheduled = w[unsafe_offset=20] != 0.0
    var skip = t0 if scheduled else 0
    var rates = List[Float32](length=skip + total, fill=Float32(w[unsafe_offset=7]))
    if scheduled:
        var spec = LrSpec(Int(w[unsafe_offset=22]), Int(w[unsafe_offset=23]), Int(w[unsafe_offset=24]), Int(w[unsafe_offset=25]), w[unsafe_offset=26], w[unsafe_offset=27], w[unsafe_offset=28], w[unsafe_offset=29])
        optimizer_schedule_evaluation(Int(w[unsafe_offset=21]), spec, t0 + total, True).fill(
            _F32P(unsafe_from_address=Int(rates.unsafe_ptr())))
    slot[].curve = List[Float32](length=total, fill=0.0)
    var nv = Int(o[unsafe_offset=7])
    if nv > 0:
        # the passes' losses, the two result words, then the monitor words a
        # partial_fit continues (the door's carried `_stream_monitor_`)
        slot[].vcurve = List[Float32](length=v_epochs + 2 + RNN_STREAM_MONITOR_WORDS, fill=0.0)
        var monitor = _at(o, _FIT_STREAM_OPTIONS, _AT_MONITOR)
        if monitor != 0:
            unsafe_memcpy(dest=slot[].vcurve.unsafe_ptr().unsafe_offset(v_epochs).unsafe_offset(2),
                src=_F32P(unsafe_from_address=monitor), count=RNN_STREAM_MONITOR_WORDS)
    else:
        slot[].vcurve = List[Float32]()
    slot[].loop = fit_loop_words()
    slot[].stream = List[Int64](length=SOURCE_PART_WORDS + RNN_STREAM_POSITION_WORDS, fill=Int64(0))
    var optimizer = XseqOptimizer(Int(w[unsafe_offset=9]), Int(w[unsafe_offset=10]), [w[unsafe_offset=11], w[unsafe_offset=12], w[unsafe_offset=13], w[unsafe_offset=14], w[unsafe_offset=15], w[unsafe_offset=16]])
    var request = XseqRnnFitRequest(cell, d, hidden, layers, outputs, 1 if slot[].classifier else 0, n, longest,
        v_epochs, Int(o[unsafe_offset=26]), o[unsafe_offset=27] != 0.0, mask)
    var sw = call[].weights.data if call[].weights.rows > 0 else 0
    comptime told = _FIT_STREAM_OPTIONS
    var options = XseqRnnFitOptions(dirs, o[unsafe_offset=1] != 0.0, o[unsafe_offset=2] != 0.0, sw, o[unsafe_offset=17] != 0.0,
        _at(o, told, _AT_CLASS_WEIGHTS), _at(o, told, _AT_H0), _at(o, told, _AT_C0), nv, Int(o[unsafe_offset=8]),
        o[unsafe_offset=9] != 0.0, _at(o, told, _AT_X_VAL), _at(o, told, _AT_Y_VAL), _at(o, told, _AT_LENGTHS_VAL),
        Int(slot[].vcurve.unsafe_ptr()) if nv > 0 else 0, state, o[unsafe_offset=13], o[unsafe_offset=14], o[unsafe_offset=15])
    var source_words: List[Int] = [_at(o, told, _AT_SOURCE), Int(o[unsafe_offset=21])]
    var saved = Int(slot[].stream.unsafe_ptr())
    xseq_run_rnn_fit_stream(_model_entry(call), request, optimizer, Int(slot[].params.unsafe_ptr()),
        Int(slot[].curve.unsafe_ptr()), Int(rates.unsafe_ptr()) + 4 * skip, Int(slot[].loop.unsafe_ptr()), options,
        source_words, saved, saved + 8 * SOURCE_PART_WORDS, Int(o[unsafe_offset=28]))
    _ = rates^
    var ran = Int(slot[].stream[SOURCE_PART_WORDS + 2])
    var classes = outputs if slot[].classifier else 0
    slot[].scalars = [Float64(t0 + ran), Float64(longest), Float64(d), Float64(outputs), Float64(classes)]
    slot[].dirs = dirs
    # the door's PACK spans (bindings/member_rnn_boundary_door.mojo:705-728): loss_curve_ the `ran` steps,
    # validation_loss_ the passes run, best_epoch_ the word after the v_epochs passes
    slot[].curve_used = ran
    slot[].v_epochs = v_epochs if nv > 0 else -1
    slot[].seq_out = o[unsafe_offset=1] != 0.0
    slot[].multilabel = False
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp
    slot[].fitted = True


def _fit_c_source(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """THE C FORM's fit(source=) / partial_fit(source=, steps=) (lane lack-b3): the door's `_rnn_public_fit_source`
    UNPACK (bindings/member_rnn_boundary_door.mojo :449-649, word for word: its checks, words and order) over a
    BatchSource STATE (raw word [16] its C handle's bits, autograd/session_member.mojo `session_batch_source_*`:
    the slot's words, its kept opened source, the position written back), then `_fit_stream` over the thirty-two
    words (one RUN for both adapters). The resume position is this state's own saved part (`slot.stream`, Python's
    `_source_state_`), the carried monitor its validation curve's tail (`_stream_monitor_`). Once per fit: a few word
    reads, one class scan of a first classifier fit (the door's, kept by the opened source), no copy of a record."""
    var estimator = _name(slot)
    var raw = _F64P(unsafe_from_address=call[].params)
    if call[].x.rows != 0 or call[].y.rows != 0:
        raise Error("TypeError: fit(source=) takes no X or y: the source holds the sequences and their targets")
    if call[].array_count > _FA_LENGTHS and call[].arrays != 0 and _IntP(unsafe_from_address=call[].arrays)[unsafe_offset=0] != 0:
        raise Error("TypeError: fit(source=) takes no lengths: they are the source's record lengths")
    var handle = Int(bitcast[DType.int64](raw[unsafe_offset=_C_SOURCE_WORD]))
    var spec = session_batch_source_spec(handle, "fit(source=)")
    if len(spec.inputs) != 1 or spec.inputs[0] != BS_FIELD_STEPS or spec.target != BS_FIELD_TARGETS:
        raise Error("ValueError: fit(source=) reads a BatchSource opened with inputs=('steps',) and target='targets'")
    var max_steps = Int(raw[unsafe_offset=_C_STEPS_WORD])  # the schema refused a steps below 1 ("steps must be a positive ...")
    var seq_out = raw[unsafe_offset=1] != 0.0
    var dirs = 2 if raw[unsafe_offset=0] != 0.0 else 1
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    # the source's figures (the kept source at the slot's position; a resume moves it below)
    var src = BatchSourcePtr(unsafe_from_address=session_batch_source_open_at(handle, "fit(source=)", spec.epoch,
                                                                          spec.consumed))
    var width = src[].width
    var longest = src[].max_len
    var n = src[].n
    var nb = src[].n_batches
    var tw = src[].twidth
    var rows_per = longest if seq_out else 1
    xseq_run_rnn_dims_check(n, longest)
    var fitted = partial and slot[].fitted
    if fitted and width != Int(slot[].scalars[2]):
        raise Error("ValueError: the source's records have " + String(width) + " features; the model was fitted on "
                    + String(Int(slot[].scalars[2])))
    if fitted and slot[].multilabel:
        # (audit w1065a: the softmax loss trained on from a multilabel network's logistic outputs) a source's targets are
        # one class a sequence, and a step of a fitted network keeps its kind of target (`_fit_c_views`)
        raise Error("ValueError: this " + estimator + " was fitted on a label indicator: partial_fit(source=) trains one "
            + "class a sequence; give partial_fit y of shape (n_samples, " + String(Int(slot[].scalars[4])) + ")")
    # partial_fit continues at the position its state saved, on the same sealed data, plan and fields
    if fitted and len(slot[].stream) >= SOURCE_PART_WORDS:
        var part = source_part_load(_I64P(unsafe_from_address=Int(slot[].stream.unsafe_ptr())))
        if part.present:
            if not spec.sealed:
                raise Error("ValueError: partial_fit(source=): the shard index under " + spec.path + " records no "
                            + "content digest, so a resume could not tell these shards from other data of the "
                            + "same shape; call BatchSource.seal(path) once after writing the shards")
            program_training_source_refuse(batch_source_part_of(spec), part, "partial_fit(source=)")
            spec.epoch = part.epoch
            spec.consumed = part.consumed
            src[].seek(spec.epoch, spec.consumed)
    var first = spec.consumed if spec.consumed < nb else 0
    var total = max_steps
    if total == 0:
        total = nb - first
        if not partial:
            total += (Int(w[unsafe_offset=5]) - 1) * nb
    var outputs = 0
    if not slot[].classifier:
        if tw < 1 or tw % rows_per != 0:
            raise Error("ValueError: fit(source=): each record's target row must hold n_outputs words"
                        + (String(" a step, padded to the longest record") if seq_out else String(""))
                        + "; the source's targets have width " + String(tw))
        outputs = tw // rows_per
        if fitted and outputs != Int(slot[].scalars[3]):
            raise Error("ValueError: the source's targets have another n_outputs_ than the fitted model")
    else:
        if tw != rows_per:
            raise Error("ValueError: fit(source=): a classifier reads one class index a record"
                        + (String(" a step, padded to the longest record") if seq_out else String(""))
                        + "; the source's targets have width " + String(tw))
        if fitted:
            outputs = Int(slot[].scalars[3])
        else:
            outputs = batch_source_class_scan(src[], 0, "fit(source=)")
            if outputs < 2:
                raise Error("classification needs at least two classes")
    # class weights: 'balanced' counted by the training image (RNN_STREAM_BALANCED); a dict's table as the core
    # matched it to the classes 0 .. k-1 (word [23] MEMBER_CW_DICT, then [k, all-one, k weights])
    var stream_flags = 0
    var cw_words = List[Float32]()
    var cw_mode = raw[unsafe_offset=_CW_WORD] if call[].param_count > _C_FIT_WORDS else 0.0
    if cw_mode != 0.0 and not slot[].classifier:
        raise Error("ValueError: class_weight is for classifiers")
    if cw_mode == 1.0:
        stream_flags = RNN_STREAM_BALANCED
    elif cw_mode == Float64(MEMBER_CW_DICT):
        # the core laid the dict over the indices 0 .. k-1 its keys reach (core/member_host_door.mojo `_cw_stream_table`:
        # it cannot count the source's classes): NaN where no key names an index, and in the all-one word the count of
        # keys indexing no class. scikit-learn's absent-key rule over the source's classes (compute_class_weight): a
        # class no key names weighs 1; a key naming no class (past the source's classes, or no index) is ignored when
        # every class is weighted, refused in scikit-learn's words when some class is left unweighted
        var k = Int(raw[unsafe_offset=_CW_WORD + 1]) if call[].param_count > _CW_WORD + 2 else -1
        if k < 0 or call[].param_count != _CW_WORD + 3 + k:
            raise Error("RuntimeError: mojolearn core: " + estimator + "'s class_weight table holds " + String(k)
                + " classes for a fit of " + String(outputs))
        var stray = Int(raw[unsafe_offset=_CW_WORD + 2])
        var values = List[Float64](length=outputs, fill=1.0)
        var unweighted = List[Float64]()
        var all_one = True
        for c in range(max(k, outputs)):  # small-loop(the fit's classes and the keys' indices, once per fit)
            var w = raw[unsafe_offset=_CW_WORD + 3 + c] if c < k else nan[DType.float64]()
            if c >= outputs:
                stray += Int(w == w)
            elif w == w:
                values[c] = w
                all_one = all_one and w == 1.0
            else:
                unweighted.append(Float64(c))
        if class_weight_dict_refused(stray, len(unweighted)):
            raise Error("ValueError: " + class_weight_absent_values(unweighted))
        var plan = class_weight_plan(values, all_one)
        if not plan.all_one:
            swap(cw_words, plan.words)
    # sample weights: one per RECORD (or per step with output="sequence")
    var sw_steps = False
    if call[].weights.rows > 0:
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        var count = call[].weights.rows * call[].weights.cols
        if seq_out and count == n * longest and (call[].weights.cols == longest or call[].weights.rows == 1
                                                 or call[].weights.cols == 1) and longest > 1:
            sw_steps = True
        elif count != n:
            raise Error("ValueError: fit(source=): sample_weight must have shape (n_records,) = (" + String(n) + ",)"
                        + (String(" or (n_records, max_length) = (" + String(n) + ", " + String(longest) + ")")
                           if seq_out else String("")) + ": one weight a record of the source")
    # validation per pass: (X_val, y_val, lengths_val) padded to the source's max_length; h_0 / c_0 one per record
    var arrays = _fit_arrays(slot, call, n, longest, width, dirs, True)
    var nv = arrays.x_val.rows
    var v_codes = List[Float32]()
    var y_val = 0
    if nv > 0:
        if arrays.lengths_val == 0:
            raise Error("ValueError: fit(source=): validation_data needs the validation sequences' lengths, "
                        + "(X_val, y_val, lengths_val): the source's records are masked by theirs")
        var y_count = arrays.y_val.rows * arrays.y_val.cols
        if y_count != nv * rows_per * (1 if slot[].classifier else outputs):
            raise Error("ValueError: validation_data's y_val must hold the targets of every sequence (every step "
                        + "with output='sequence')")
        if slot[].classifier:
            v_codes = List[Float32](length=y_count, fill=0.0)
            xseq_codes_f32(_I32P(unsafe_from_address=arrays.y_val.data),
                _F32P(unsafe_from_address=Int(v_codes.unsafe_ptr())), y_count)
            y_val = Int(v_codes.unsafe_ptr())
        else:
            y_val = arrays.y_val.data
    var early = raw[unsafe_offset=20] != 0.0
    if early and nv == 0:
        raise Error("ValueError: fit(source=) with early_stopping needs validation_data=(X_val, y_val, lengths_val): "
                    + "no part of a stream is held out (validation_fraction holds out the end of an array)")
    var restore = (not partial) and nv > 0 and raw[unsafe_offset=9] == 0.0
    var n_params = xseq_run_rnn_param_count_dirs(Int(w[unsafe_offset=1]), width, Int(w[unsafe_offset=2]), Int(w[unsafe_offset=3]), outputs, dirs)
    var warm = ((raw[unsafe_offset=18] != 0.0 or partial) and slot[].fitted and len(slot[].params) == n_params
                and not slot[].multilabel)
    var resume = partial and warm and len(slot[].opt) == 3 * n_params + RNN_STATE_TAIL
    var v_epochs = max(1, (first + total) // nb)
    # the carried monitor (Python's `_stream_monitor_`): copied out of the curve `_fit_stream` replaces
    var monitor = List[Float32]()
    if nv > 0 and fitted and slot[].v_epochs >= 0 and len(slot[].vcurve) == (
            slot[].v_epochs + 2 + RNN_STREAM_MONITOR_WORDS):
        monitor = List[Float32](length=RNN_STREAM_MONITOR_WORDS, fill=0.0)
        unsafe_memcpy(dest=monitor.unsafe_ptr(), src=slot[].vcurve.unsafe_ptr().unsafe_offset(slot[].v_epochs).unsafe_offset(2),
                      count=RNN_STREAM_MONITOR_WORDS)
    var source_words = batch_source_fit_words(src, total)
    var patience = Float64(Int(raw[unsafe_offset=22])) if (early and nv > 0) else 0.0
    var words: List[Float64] = [
        Float64(dirs), 1.0 if seq_out else 0.0, 1.0 if raw[unsafe_offset=2] == 0.0 else 0.0, 0.0, 0.0, 0.0, 0.0,
        Float64(nv), patience, 1.0 if restore else 0.0, 0.0, 0.0, 0.0, raw[unsafe_offset=13], raw[unsafe_offset=14],
        raw[unsafe_offset=15], 0.0, 1.0 if sw_steps else 0.0, 1.0 if warm else 0.0, 1.0 if resume else 0.0,
        0.0, Float64(source_words[1]), Float64(total), Float64(n), Float64(longest),
        Float64(width), Float64(spec.batch), 1.0 if spec.shuffle else 0.0, Float64(stream_flags), 0.0, Float64(v_epochs),
        Float64(outputs),
    ]
    _told(words, 0, Int(cw_words.unsafe_ptr()) if len(cw_words) > 0 else 0, arrays.h0, arrays.c0,
          arrays.x_val.data if nv > 0 else 0, y_val, arrays.lengths_val)
    address_words(words, source_words[0])
    address_words(words, Int(monitor.unsafe_ptr()) if len(monitor) > 0 else 0)
    var whole_params = call[].params
    var whole_count = call[].param_count
    var whole_w = call[].weights
    if sw_steps:
        call[].weights = MemberMatrix(call[].weights.data, n, longest)
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = len(words)
    try:
        _fit_stream(slot, call, partial)
    finally:
        call[].params = whole_params
        call[].param_count = whole_count
        call[].weights = whole_w
    _ = len(words)  # read through call.params above
    _ = len(cw_words)  # read through their addresses in the words
    _ = len(v_codes)
    _ = len(monitor)
    # the consumed position back on the BatchSource state (Python's `batch_source_position_out`)
    var at = SOURCE_PART_WORDS
    session_batch_source_position_out(handle, Int(slot[].stream[at]), Int(slot[].stream[at + 1]))


def _forward_options(slot: _SlotP, call: _CallP, dst: Int, less_half: Bool = False) raises:
    """MEMBER_FIT_OPTIONS: the door's `_rnn_run` (plain form: the resident
    block named by this state's token) or `_rnn_run_options` (directions,
    per-step head, initial and final states; no resident record, as
    before) into `dst`: a host address, or (lane w1152) the word of a hand-off slot, where the forward leaves its
    answer. X in a hand-off slot is taken into the member store device to device and read there, as a fit's
    (core/seq_member_rows.mojo); a host X is the caller's view, as before, at one compare a call. `less_half`: a
    multilabel model's scores for `_codes_there`."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _whole(call, estimator)
    if call[].row_index.rows > 0:
        raise Error("TypeError: an " + estimator + " member's public predict reads whole host views")
    var own = call[].param_count == _OWN_PREDICT_WORDS  # (made here: a caller's longer words go to `_c_arrays` first)
    if (not own and call[].param_count != _PREDICT_WORDS) or not call[].params:
        raise Error("mojolearn: internal error (please report it): a recurrent member's public predict takes eleven option words")
    var o = _F64P(unsafe_from_address=call[].params)
    var hn_at = _at(o, _PREDICT_WORDS, _TO_H_N) if own else 0
    var cn_at = _at(o, _PREDICT_WORDS, _TO_C_N) if own else 0
    var seq_at = _at(o, _PREDICT_WORDS, _TO_SEQUENCE) if own else 0
    var lengths_at = _at(o, _PREDICT_WORDS, _FROM_LENGTHS) if own else 0
    var h0_at = _at(o, _PREDICT_WORDS, _FROM_H0) if own else 0
    var c0_at = _at(o, _PREDICT_WORDS, _FROM_C0) if own else 0
    var steps_t = _sequences(call[].x, estimator)
    var features = Int(slot[].scalars[2])
    if call[].x.cols // steps_t != features:
        raise Error("X has " + String(call[].x.cols // steps_t) + " features, the model was fitted on "
            + String(features))
    var ints = _ints(slot)
    var task = _task(slot[].classifier, slot[].multilabel, less_half)
    var chunk = Int(o[unsafe_offset=10])  # the caller's predict_chunk of this call (word [10]); NEW word [8] is not read here
    var want_seq = o[unsafe_offset=9] != 0.0
    # THE C FORM (module note): word [0] 0 names no directions, so the fitted state's are read; the door always
    # names them (1 or 2) and asks the options form ([2] 1) whenever they are 2, so its calls are unchanged.
    var dirs = Int(o[unsafe_offset=0]) if o[unsafe_offset=0] != 0.0 else slot[].dirs
    var plain = o[unsafe_offset=2] == 0.0 and dirs == 1
    var n_params: Int
    if plain:
        n_params = xseq_run_rnn_layout(ints, len(slot[].params))
        slot[].named = True
    else:
        n_params = xseq_run_rnn_layout_dirs(ints, dirs, len(slot[].params))
    var request = XseqRnnPredictRequest(ints^, n_params, task, call[].x.rows, steps_t, chunk, want_seq, Int(slot),
        slot[].token if plain else 0)
    var held = SeqRows(call[].x.rows, call[].x.cols, call[].x.data, 0)
    if call[].x.data < 0:
        held = seq_rows_open(call, 0, estimator)
    try:
        if plain:
            xseq_run_rnn_predict(_model_entry(call), request, held.x, Int(slot[].params.unsafe_ptr()), dst, seq_at,
                lengths_at)
        else:
            var options = XseqRnnPredictOptions(dirs, o[unsafe_offset=1] != 0.0, h0_at, c0_at, hn_at, cn_at)
            xseq_run_rnn_predict_options(_model_entry(call), request, held.x, Int(slot[].params.unsafe_ptr()), dst,
                seq_at, lengths_at, options)
    finally:
        seq_rows_close(call, held)
    _ = held^  # the store's slot of X lives past the run


def _predict_options(slot: _SlotP, call: _CallP, scores: Bool) raises:
    """MEMBER_FIT_OPTIONS PREDICT (a regressor's outputs) or PREDICT_PROBA
    (a classifier's scores, the door argmaxes them): float32 (n, or n T) x
    outputs into `dst`. THE C FORM (word [0] 0) of a state fitted with
    output="sequence" (lane P3 M-MLPSEQ): the C library's call words name
    only predict_chunk, so the state's per-step head is named here ([1] 1, and
    [2] 1: the options form, the one that writes per step), on a copy of the
    eleven words for this call; the door names [1] itself, unchanged."""
    if call[].param_count > _PREDICT_WORDS and call[].params:
        # lane lack-b2: THE C FORM given lengths / h_0 / c_0 (its array keywords after the eleven words)
        _predict_c_arrays(slot, call, scores)
        return
    if call[].param_count != _PREDICT_WORDS or not call[].params:
        raise Error("mojolearn: internal error (please report it): a recurrent member's public predict takes eleven option words")
    var given = _F64P(unsafe_from_address=call[].params)
    if given[unsafe_offset=0] != 0.0 or given[unsafe_offset=1] != 0.0 or not slot[].seq_out:
        _predict_options_body(slot, call, scores)
        return
    var words = List[Float64](length=_PREDICT_WORDS, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=given, count=_PREDICT_WORDS)
    words[1] = 1.0
    words[2] = 1.0
    var whole_params = call[].params
    call[].params = Int(words.unsafe_ptr())
    try:
        _predict_options_body(slot, call, scores)
    finally:
        call[].params = whole_params
    _ = len(words)  # read through call.params above


def _predict_options_body(slot: _SlotP, call: _CallP, scores: Bool) raises:
    """`_predict_options` over its eleven words, or the member's own (`_c_predict_words`). A per-step output ([1] 1) is
    n T rows, in `dst` as (n T) x outputs or n x (T outputs) (the same row-major words: Python's
    (n, T, outputs)); a classifier's codes (n T) x 1 or n x T."""
    var estimator = _name(slot)
    if scores and not slot[].classifier:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    var steps_t = _sequences(call[].x, estimator)
    var seq_out = _F64P(unsafe_from_address=call[].params)[unsafe_offset=1] != 0.0
    var per = steps_t if seq_out else 1
    if slot[].classifier and not scores:
        # A classifier's PREDICT under the option words (THE C FORM: the C library's predict hands its call
        # words; the door asks PREDICT_PROBA and argmaxes itself): the scores, then their row argmax into int32
        # codes, as `_predict` (one code per step with output="sequence").
        _dense(call[].dst, MEMBER_I32, "the class-code buffer", estimator)
        var rows = call[].x.rows * per
        var classes = Int(slot[].scalars[4]) if slot[].fitted else 0
        var wide = classes if slot[].multilabel else 1  # (a multilabel model answers a word a label)
        if call[].dst.rows * call[].dst.cols != rows * wide or (call[].dst.cols != wide and call[].dst.cols != per):
            raise Error("ValueError: the class-code buffer holds one code per row of X (per step with "
                + "output='sequence'; per label of a multilabel model)")
        if _codes_answered(slot, call, rows, classes, True):
            return
        var buffer = List[Float32](length=rows * max(classes, 1), fill=0.0)
        _forward_options(slot, call, Int(buffer.unsafe_ptr()))
        _codes_of(slot, call, Int(buffer.unsafe_ptr()), rows, classes)
        _ = buffer^
        return
    _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
    var outputs = Int(slot[].scalars[3]) if slot[].fitted else 0
    var rows = call[].x.rows * per
    var as_rows = call[].dst.rows == rows and call[].dst.cols == outputs
    var as_steps = seq_out and call[].dst.rows == call[].x.rows and call[].dst.cols == per * outputs
    if not as_rows and not as_steps:
        raise Error("ValueError: the prediction buffer holds one row of outputs per sequence (per step with "
            + "output='sequence')")
    _forward_options(slot, call, call[].dst.data)


# ---------------------------------------------------------------- THE C FORM's array keywords and queries
# Lane lack-b2 (core/schema/sequence.json): predict / predict_proba / hidden_sequence / step take Python's `lengths`,
# `h_0` and `c_0` (step's `state` is the (h_0, c_0) pair) as array keywords the core packs after the eleven predict
# words (core/member_schema.mojo SCHEMA_PACK_MATRIX_WORDS): lengths' header at [11 .. 13], h_0's at [14 .. 16], c_0's
# at [17 .. 19] (given 1.0, rows, cols; 0: absent), their elements as float32 two per word from word 20, in that
# order; or, of one a session lent where it lies, given the slot's word, below 0, and no elements. The member reads them
# as the door's `_rnn_public_run` read its arguments (the same checks and words) and builds its own words of the options
# form (`_c_predict_words`); hidden_sequence (PREDICT query 1) and step (query 2) keep their answers as export blocks the core's door copies into a RESULT (core/member_host_door.mojo `_result_exports`).
comptime _C_PREDICT_HEADS = 20
comptime _QUERY_HIDDEN = 1
comptime _QUERY_STEP = 2
comptime _BLOCK_HIDDEN = MEMBER_BLOCK_FAMILY + 9
comptime _BLOCK_STEP_OUT = MEMBER_BLOCK_FAMILY + 10
comptime _BLOCK_STEP_H = MEMBER_BLOCK_FAMILY + 11
comptime _BLOCK_STEP_C = MEMBER_BLOCK_FAMILY + 12
#: `out_activation_` of a classifier (by name only; lane w1106i): 0 the softmax over the classes, 1 the logistic of each label
comptime _BLOCK_OUT_ACT = MEMBER_BLOCK_FAMILY + 13
comptime _CELL_LSTM = 2


struct SequenceCArrays(Movable):
    """One C-form call's lengths / h_0 / c_0 (owned float32 copies of the packed words; empty: not given), or the words of the
    slots a session lent them in (`*_slot`, below 0; 0: none; lane w1183), which the call's owner holds."""
    var lengths: List[Float32]
    var h0: List[Float32]
    var c0: List[Float32]
    var has_lengths: Bool
    var has_h0: Bool
    var has_c0: Bool
    var lengths_slot: Int
    var h0_slot: Int
    var c0_slot: Int

    def __init__(out self):
        self.lengths = List[Float32]()
        self.h0 = List[Float32]()
        self.c0 = List[Float32]()
        self.has_lengths = False
        self.has_h0 = False
        self.has_c0 = False
        self.lengths_slot = 0
        self.h0_slot = 0
        self.c0_slot = 0


def _array_word_of(given: Bool, slot: Int, words: List[Float32]) -> Int:
    """The address word the kernel reads one array keyword by: its slot's, else its host words' (named by the caller past the
    run); 0: not given."""
    if slot != 0:
        return slot
    return Int(words.unsafe_ptr()) if given else 0


def _c_arrays(slot: _SlotP, call: _CallP, n: Int, heads: Int) raises -> SequenceCArrays:
    """The call's lengths / h_0 / c_0 (module section note), checked in the door's order and words
    (bindings/member_rnn_boundary_door.mojo `xseq_rnn` / `_rnn_public_run`, bindings/xseq_neural_native_door.mojo
    `_rnn_lengths`, `_rnn_state_arg`, `_rnn_c0_check`): c_0 needs h_0, lengths one per sequence, h_0 / c_0 of shape
    (num_layers * num_directions, n_samples, hidden_size), c_0 the LSTM's only. The lengths' values are the kernel's
    to check (rnn_lengths_of), or, of lengths in a slot, checked here where they lie (core/member_lent.mojo THE SLOT FORM: a
    header whose given word is the slot's, with no data words). Once per call: one copy of each array given as numbers (the
    door converted each to float32 too), none of one in a slot."""
    # `heads`: the array headers the method packs (3: lengths, h_0, c_0 of predict / hidden_sequence / step; 1:
    # score's lengths alone, lane lack-b3), the data words after them
    var got = SequenceCArrays()
    if call[].param_count <= _PREDICT_WORDS:
        return got^
    var first_data = _PREDICT_WORDS + 3 * heads
    if call[].param_count < first_data or not call[].params:
        raise Error("mojolearn: internal error (please report it): a recurrent member's C-form call words end before its array headers")
    var o = _F64P(unsafe_from_address=call[].params)
    var cursor = first_data
    var counts = List[Int](length=3, fill=0)
    var given = List[Bool](length=3, fill=False)
    var there = List[Int](length=3, fill=0)  # the slots' words (lane w1183)
    for k in range(heads):  # small-loop(the array keywords: three or one)
        var at = _PREDICT_WORDS + 3 * k
        if o[unsafe_offset=at] == 0.0:
            continue
        there[k] = member_given_slot(o[unsafe_offset=at])
        if o[unsafe_offset=at] != 1.0 and there[k] == 0:
            raise Error("mojolearn: internal error (please report it): a recurrent member reads its array keywords as packed words, not lent")
        given[k] = True
        counts[k] = Int(o[unsafe_offset=at + 1]) * max(Int(o[unsafe_offset=at + 2]), 1)
    var total = 0
    for k in range(3):  # small-loop(the three array keywords)
        total += member_words_f32_slots(counts[k]) if given[k] and there[k] == 0 else 0
    if cursor + total > call[].param_count:
        raise Error("mojolearn: internal error (please report it): a recurrent member's C-form call words end before its arrays' data")
    if given[2] and not given[1]:
        raise Error("ValueError: c_0 needs h_0")
    if given[0]:
        got.lengths_slot = there[0]
        if there[0] == 0:
            got.lengths = member_words_take_f32(call[].params, cursor, counts[0])
            cursor += member_words_f32_slots(counts[0])
        got.has_lengths = True
        if counts[0] != n:
            raise Error("ValueError: lengths must hold one length per sequence (" + String(n) + ")")
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var hidden = Int(w[unsafe_offset=2])
    var slots = Int(w[unsafe_offset=3]) * slot[].dirs
    var shape = "(" + String(slots) + ", " + String(n) + ", " + String(hidden) + ")"
    if given[1]:
        got.h0_slot = there[1]
        if there[1] == 0:
            got.h0 = member_words_take_f32(call[].params, cursor, counts[1])
            cursor += member_words_f32_slots(counts[1])
        got.has_h0 = True
        if counts[1] != slots * n * hidden:
            raise Error("ValueError: h_0 must have shape (num_layers * num_directions, n_samples, hidden_size) = "
                + shape)
    if given[2]:
        got.c0_slot = there[2]
        if there[2] == 0:
            got.c0 = member_words_take_f32(call[].params, cursor, counts[2])
        got.has_c0 = True
        if counts[2] != slots * n * hidden:
            raise Error("ValueError: c_0 must have shape (num_layers * num_directions, n_samples, hidden_size) = "
                + shape)
        if Int(w[unsafe_offset=1]) != _CELL_LSTM:
            raise Error("ValueError: c_0 is the LSTM's cell state; GRU and RNN take h_0 only")
    if got.lengths_slot != 0:  # (last, as the kernel's own check of host lengths comes after these)
        member_lengths_check(call[].route, got.lengths_slot, n, _sequences(call[].x, _name(slot)), "predict")
    return got^


def _c_predict_words(slot: _SlotP, call: _CallP, arrays: SequenceCArrays, want_state: Bool, seq_at: Int,
                     want_seq: Bool, hn_at: Int, cn_at: Int) -> List[Float64]:
    """The member's own predict words of the options form (module note) for one C-form call: the state's directions and
    per-step head, the plain form only where the door took it (one direction, a final head, no initial state, no
    final state: `xseq_rnn`'s `options`), the arrays' and buffers' addresses, the caller's predict_chunk ([10])."""
    var given = _F64P(unsafe_from_address=call[].params)
    var options = slot[].dirs != 1 or slot[].seq_out or arrays.has_h0 or want_state
    var words: List[Float64] = [
        Float64(slot[].dirs), 1.0 if slot[].seq_out else 0.0, 1.0 if options else 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if want_seq else 0.0, given[unsafe_offset=10],
    ]
    address_words(words, hn_at)
    address_words(words, cn_at)
    address_words(words, seq_at)
    address_words(words, _array_word_of(arrays.has_lengths, arrays.lengths_slot, arrays.lengths))
    address_words(words, _array_word_of(arrays.has_h0, arrays.h0_slot, arrays.h0))
    address_words(words, _array_word_of(arrays.has_c0, arrays.c0_slot, arrays.c0))
    return words^


def _predict_c_arrays(slot: _SlotP, call: _CallP, scores: Bool) raises:
    """predict / predict_proba of THE C FORM given array keywords (module section note): the words built here
    (`_c_predict_words`), then `_predict_options_body` over them; the caller's words restored after."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var arrays = _c_arrays(slot, call, call[].x.rows, 3)
    var seq = List[Float32](length=1, fill=0.0)  # the unread hidden-sequence word the kernel names (the door's)
    var words = _c_predict_words(slot, call, arrays, False, Int(seq.unsafe_ptr()), False, 0, 0)
    var whole_params = call[].params
    var whole_count = call[].param_count
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = _OWN_PREDICT_WORDS
    try:
        _predict_options_body(slot, call, scores)
    finally:
        call[].params = whole_params
        call[].param_count = whole_count
    _ = len(words)  # read through call.params above
    _ = len(seq)
    _ = arrays^  # the arrays are read through the words' addresses above


def _query_c(slot: _SlotP, call: _CallP) raises:
    """hidden_sequence (PREDICT query 1) and step (query 2) of THE C FORM (module section note), as the door's
    `xseq_rnn` runs them over `_rnn_public_run`: hidden_sequence the top layer's hidden states (n, T, dirs hidden),
    step the head's outputs of these steps (a classifier's probabilities, a regressor's outputs; per step with
    output='sequence') and the final states (h_n, and the LSTM's c_n) of shape (num_layers * dirs, n, hidden). A
    bidirectional state cannot step (its reverse direction reads later steps): the kernel's refusal. The answers are
    kept for the core's door to copy (export blocks _BLOCK_HIDDEN .. _BLOCK_STEP_C)."""
    var estimator = _name(slot)
    var query = call[].block if (call[].flags & MEMBER_FAMILY_QUERY) != 0 else 0
    if query != _QUERY_HIDDEN and query != _QUERY_STEP:
        member_unsupported(estimator, MEMBER_OP_PREDICT)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    if (call[].flags & MEMBER_FIT_OPTIONS) == 0 or call[].param_count < _PREDICT_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member's " + (String("hidden_sequence") if query == _QUERY_HIDDEN
            else String("step")) + " takes its call words")
    var steps_t = _sequences(call[].x, estimator)
    var n = call[].x.rows
    var arrays = _c_arrays(slot, call, n, 3)
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var hidden = Int(w[unsafe_offset=2])
    var slots = Int(w[unsafe_offset=3]) * slot[].dirs
    var lstm = Int(w[unsafe_offset=1]) == _CELL_LSTM
    var per = steps_t if slot[].seq_out else 1
    var width = Int(slot[].scalars[4]) if slot[].classifier else Int(slot[].scalars[3])
    var hidden_seq = query == _QUERY_HIDDEN
    var state = query == _QUERY_STEP
    # (audit w1152a) of an X in a hand-off slot (its word is below 0) each answer is made in a slot too, and no word of it
    # visits the host unless a host reader asks (`_export`). The head's outputs are the kernel's to write in either query
    var there = call[].x.data < 0
    var heads = StoredAnswer(call[].route, there, n, per * max(width, 1))
    var seq = StoredAnswer(call[].route, there and hidden_seq, n if hidden_seq else 1,
                           steps_t * slot[].dirs * hidden if hidden_seq else 1)
    var hn = StoredAnswer(call[].route, there, slots if state else 0, n * hidden)
    var cn = StoredAnswer(call[].route, there, slots if (state and lstm) else 0, n * hidden)
    var words = _c_predict_words(slot, call, arrays, state, seq.address(), hidden_seq, hn.address() if state else 0,
                                 cn.address() if (state and lstm) else 0)
    var whole_params = call[].params
    var whole_count = call[].param_count
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = _OWN_PREDICT_WORDS
    try:
        _forward_options(slot, call, heads.address())
    finally:
        call[].params = whole_params
        call[].param_count = whole_count
    _ = len(words)  # read through call.params above
    _ = arrays^  # read through the words' addresses above
    slot[].answer_rows = n
    slot[].answer_steps = steps_t
    slot[].answer_slots = slots
    # the state keeps what the query answers; the other query's answers go. (The four are written through their addresses
    # above: named here, past the run, on both ways)
    if hidden_seq:
        swap(slot[].answer_seq, seq)
        slot[].answer_out = StoredAnswer()
    else:
        swap(slot[].answer_out, heads)
        slot[].answer_seq = StoredAnswer()
    swap(slot[].answer_h, hn)
    swap(slot[].answer_c, cn)
    _ = heads^
    _ = seq^


#: Lane lack-b2: load_state_dict's member side (sequence/sequence_state_dict.mojo `sequence_load_state_dict` packs the
#: named arrays in layout order): PREDICT with MEMBER_FAMILY_QUERY and call.block 4, `call.x` the 1 x P float32 words;
#: they replace params_ of the fitted state in place (the old door set params_ alone), a new resident token.
comptime _QUERY_LOAD_PARAMS = 4


def _load_params(slot: _SlotP, call: _CallP) raises:
    """load_state_dict's commit (`_QUERY_LOAD_PARAMS`): every parameter word at once, after the caller checked every
    named array (the door's rule: a malformed tensor never partially replaces the model). Once per call: one copy of
    the P words."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _dense(call[].x, MEMBER_F32, "the parameter words", estimator)
    if call[].x.data < 0:  # (a slot's word: these are the host words the state keeps)
        raise Error("TypeError: an " + estimator + " member's parameters are read as host words")
    var count = call[].x.rows * call[].x.cols
    if count != len(slot[].params):
        raise Error("params_ size differs from the recurrent parameter layout")
    if count > 0:
        unsafe_memcpy(dest=slot[].params.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp  # the resident copy of the old words is never served again


def _answer_view(slot: _SlotP, block: Int, stays: Bool) raises -> MemberMatrix:
    """Export of a C-form query's answer (by name; `_query_c`): the hidden states n x (T dirs hidden) with steps T
    (rank 3: (n, T, dirs hidden)); step's outputs n x (per width) (steps T with output='sequence'); h_n / c_n
    slots x (n hidden) with steps n (rank 3: (slots, n, hidden)). An answer this state does not hold: block -1.
    `stays` (audit w1152a): the caller keeps answers on the device and is given a slot's view of one that lies there;
    any other reader's host words are brought home once, counted (sequence/stored_answer.mojo)."""
    var n = slot[].answer_rows
    var view: MemberMatrix
    if block == _BLOCK_HIDDEN:
        view = slot[].answer_seq.view(stays, n)
        view.steps = slot[].answer_steps
    elif block == _BLOCK_STEP_OUT:
        view = slot[].answer_out.view(stays, n)
        view.steps = slot[].answer_steps if slot[].seq_out else 0
    else:
        view = slot[].answer_h.view(stays, slot[].answer_slots) if block == _BLOCK_STEP_H else (
            slot[].answer_c.view(stays, slot[].answer_slots))
        view.steps = n
    return view


def _forward(slot: _SlotP, call: _CallP, dst: Int, less_half: Bool = False) raises:
    """RNN_PREDICT of x into `dst` (rows x outputs float32), a host address or a slot's word (`_forward_options`)."""
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    _whole(call, estimator)
    var steps_t = _sequences(call[].x, estimator)
    var features = Int(slot[].scalars[2])
    if call[].x.cols // steps_t != features:
        raise Error("X has " + String(call[].x.cols // steps_t) + " features, the model was fitted on "
            + String(features))
    var ints = _ints(slot)
    var seq = List[Float32](length=1, fill=0.0)
    if slot[].dirs != 1:
        # A bidirectional state (fitted through THE C FORM, or imported with two directions): the options form of
        # RNN_PREDICT with its directions, as the door's own predict of that state (`_rnn_public_run`, options
        # True: no resident record, no initial or final states, one head per sequence).
        var n_dirs = xseq_run_rnn_layout_dirs(ints, slot[].dirs, len(slot[].params))
        var both = seq_rows_open(call, 0, estimator)
        var asked = XseqRnnPredictRequest(ints.copy(), n_dirs, _task(slot[].classifier, slot[].multilabel, less_half), both.n, steps_t,
            Int(slot[].words[8]), False, Int(slot), 0)
        try:
            xseq_run_rnn_predict_options(_model_entry(call), asked, both.x, Int(slot[].params.unsafe_ptr()), dst,
                Int(seq.unsafe_ptr()), 0, XseqRnnPredictOptions(slot[].dirs, False, 0, 0, 0, 0))
        finally:
            seq_rows_close(call, both)
        _ = both^  # the fold's words live past the run
        _ = seq^
        return
    var n_params = xseq_run_rnn_layout(ints, len(slot[].params))
    slot[].named = True
    var held = seq_rows_open(call, 0, estimator)
    var request = XseqRnnPredictRequest(ints^, n_params, _task(slot[].classifier, slot[].multilabel, less_half), held.n, steps_t,
        Int(slot[].words[8]), False, Int(slot), slot[].token)
    try:
        xseq_run_rnn_predict(_model_entry(call), request, held.x, Int(slot[].params.unsafe_ptr()), dst,
            Int(seq.unsafe_ptr()))
    finally:
        seq_rows_close(call, held)
    _ = held^  # the fold's words live past the run
    _ = seq^


def _predict(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    var rows = seq_rows_count(call)
    var outputs = Int(slot[].scalars[3]) if slot[].fitted else 0
    if not slot[].classifier:
        _dense(call[].dst, MEMBER_F32, "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one row of outputs per row of X")
        _forward(slot, call, call[].dst.data)
        return
    _dense(call[].dst, MEMBER_I32, "the class-code buffer", estimator)
    if call[].dst.rows != rows or call[].dst.cols != (outputs if slot[].multilabel else 1):
        raise Error("ValueError: the class-code buffer holds one code per row of X, or one word per label of a "
            + "multilabel model")
    if _codes_answered(slot, call, rows, outputs, False):
        return
    var scores = List[Float32](length=rows * max(outputs, 1), fill=0.0)
    _forward(slot, call, Int(scores.unsafe_ptr()))
    _codes_of(slot, call, Int(scores.unsafe_ptr()), rows, outputs)
    _ = scores^


def _proba(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if not slot[].classifier:
        member_unsupported(estimator, MEMBER_OP_PREDICT_PROBA)
    var classes = Int(slot[].scalars[4]) if slot[].fitted else 0
    _dense(call[].dst, MEMBER_F32, "the probability buffer", estimator)
    if call[].dst.rows != seq_rows_count(call) or call[].dst.cols != classes:
        raise Error("ValueError: the probability buffer holds one row of class probabilities per row of X")
    _forward(slot, call, call[].dst.data)


def _score_steps(slot: _SlotP, call: _CallP) raises:
    """SCORE of a regressor fitted with output="sequence" (lane AUDIT-P3-M-MLPSEQ; was refused in words): R^2 over
    every step, as Python scores it (bindings/xseq_neural_native_door.mojo `xseq_rnn_sequence_score` :624-654): the
    per-step prediction (n, T) and y flattened to n T rows, and with sample_weight (one per sequence, or one per step)
    the steps' weights from the door's RUN (`xseq_run_step_weights`) as the score's weights; then the member's own
    R^2 entry, as `_score`. With score's lengths (lane lack-b3) only each sequence's valid steps weigh. Once per
    score call: one per-step predict
    (the options form, `_forward_options`, on a copy of the eleven call words naming the per-step head) and the step
    weights (split over the host's workers by the RUN); nothing per row in a serial loop."""
    var estimator = _name(slot)
    if call[].row_index.rows > 0:
        raise Error("TypeError: an " + estimator + " member's per-step score reads whole host views")
    _dense(call[].y, MEMBER_F32, "y", estimator)
    var steps_t = _sequences(call[].x, estimator)
    var n = call[].x.rows
    var rows = n * steps_t
    var outputs = Int(slot[].scalars[3]) if slot[].fitted else 0
    if outputs != 1:
        raise Error("NotImplementedError: mojolearn: the " + estimator + " member scores one output column; the "
            + "caller predicts and runs its own multi-output R^2")
    var y_count = call[].y.rows * call[].y.cols
    if y_count != rows:
        # the door's reshape of y to one row per step (`xseq_reshape(y, (n T,))`), NumPy's words
        raise Error("ValueError: cannot reshape array of size " + String(y_count) + " into shape (" + String(rows)
            + ",)")
    # the eleven call words with the per-step head named ([1] 1, [2] 1: the options form), as `_predict_options`
    # names it for a per-step state; the caller's words when given (its predict_chunk), else the state's chunk
    var prediction = List[Float32](length=rows, fill=0.0)
    # lane lack-b3: score's lengths (packed after the eleven words): the prediction with them, and only each
    # sequence's valid steps weigh in the score (the door's `xseq_rnn_sequence_score`: weights 1 at a valid step, 0
    # at a padded one, times sample_weight)
    var with_lengths = call[].param_count > _PREDICT_WORDS and call[].params != 0
    var lengths = SequenceCArrays()
    if with_lengths:
        lengths = _c_arrays(slot, call, n, 1)
        _forward_c_lengths(slot, call, Int(prediction.unsafe_ptr()), True)
    else:
        var words = List[Float64](length=_PREDICT_WORDS, fill=0.0)
        if call[].param_count == _PREDICT_WORDS and call[].params:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].params),
                          count=_PREDICT_WORDS)
        else:
            words[10] = slot[].words[8]
        words[1] = 1.0
        words[2] = 1.0
        var whole_params = call[].params
        var whole_count = call[].param_count
        call[].params = Int(words.unsafe_ptr())
        call[].param_count = _PREDICT_WORDS
        try:
            _forward_options(slot, call, Int(prediction.unsafe_ptr()))
        finally:
            call[].params = whole_params
            call[].param_count = whole_count
        _ = len(words)  # read through call.params above
    var lengths_at = Int(lengths.lengths.unsafe_ptr()) if lengths.has_lengths else 0
    xseq_run_vector_finite(call[].y.data, rows, "y_true")
    xseq_run_vector_finite(Int(prediction.unsafe_ptr()), rows, "y_pred")
    var step_w = List[Float32]()
    if call[].weights.rows > 0 or lengths_at != 0:
        var sw_steps = False
        var sw_at = 0
        if call[].weights.rows > 0:
            _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
            var w_count = call[].weights.rows * call[].weights.cols
            sw_steps = steps_t > 1 and w_count == rows
            if w_count != n and not sw_steps:
                raise Error("ValueError: sample_weight must have shape (n_samples,) or (n_samples, n_timesteps)")
            sw_at = call[].weights.data
        step_w = List[Float32](length=rows, fill=0.0)
        xseq_run_step_weights(n, steps_t, lengths_at, sw_at, sw_steps, Int(step_w.unsafe_ptr()))
        _ = len(lengths.lengths)  # read through `lengths_at` above (a local is freed at its last named use)
        var shape: List[Int] = [rows]
        xseq_run_weights_check(shape, rows, Int(step_w.unsafe_ptr()))
    # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
    call[].value = seam_score_r2_weighted(call[].y.data, Int(prediction.unsafe_ptr()), rows, 1,
                                          Int(step_w.unsafe_ptr()) if len(step_w) > 0 else 0)
    _ = len(step_w)  # the step weights and the prediction are read through the addresses above
    _ = prediction^


def _forward_c_lengths(slot: _SlotP, call: _CallP, dst: Int, per_step: Bool) raises:
    """A score's prediction given its `lengths` keyword (lane lack-b3; core/schema/sequence.json score's lengths,
    packed as predict packs it: its header at word 11, its float32 data after the header): the member's own words of the
    options form with the lengths (`_c_predict_words`; [1] / [2] 1 for a per-step state), then `_forward_options`
    into `dst`; the caller's words restored after. Once per score call: one copy of the lengths (the door converted
    them to float32 too) and seventeen words."""
    var arrays = _c_arrays(slot, call, call[].x.rows, 1)
    var seq = List[Float32](length=1, fill=0.0)  # the unread hidden-sequence word the kernel names (the door's)
    var words = _c_predict_words(slot, call, arrays, False, Int(seq.unsafe_ptr()), False, 0, 0)
    if per_step:
        words[1] = 1.0
        words[2] = 1.0
    var whole_params = call[].params
    var whole_count = call[].param_count
    call[].params = Int(words.unsafe_ptr())
    call[].param_count = _OWN_PREDICT_WORDS
    try:
        _forward_options(slot, call, dst)
    finally:
        call[].params = whole_params
        call[].param_count = whole_count
    _ = len(words)  # read through call.params above
    _ = len(seq)
    _ = arrays^  # the lengths are read through the words' address above


def _score(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    if slot[].classifier:
        raise Error("NotImplementedError: mojolearn: the " + estimator + " member publishes no score; the caller "
            + "predicts and runs its own accuracy")
    if slot[].seq_out:
        _score_steps(slot, call)
        return
    _dense(call[].y, MEMBER_F32, "y", estimator)
    var rows = seq_rows_count(call)
    var outputs = Int(slot[].scalars[3]) if slot[].fitted else 0
    if call[].y.cols != 1 or outputs != 1:
        raise Error("NotImplementedError: mojolearn: the " + estimator + " member scores one output column; the "
            + "caller predicts and runs its own multi-output R^2")
    if call[].y.rows != call[].x.rows:
        raise Error("ValueError: mojolearn metrics: y_true has " + String(call[].y.rows) + " entries and y_pred has "
            + String(call[].x.rows) + "; they must be the same length")
    var indexed = call[].row_index.rows > 0
    var y_fold = seq_rows_target(call, call[].y, 1)
    var y_at = Int(y_fold.unsafe_ptr()) if indexed else call[].y.data
    var prediction = List[Float32](length=rows, fill=0.0)
    if call[].param_count > _PREDICT_WORDS and call[].params:
        # lane lack-b3: score(X, y, sample_weight, lengths) (the door's score predicts with the lengths, then scores
        # every sequence: `_xseq_execute` :116-129): the predict words of the options form with the lengths
        _forward_c_lengths(slot, call, Int(prediction.unsafe_ptr()), False)
    else:
        _forward(slot, call, Int(prediction.unsafe_ptr()))
    xseq_run_vector_finite(y_at, rows, "y_true")
    xseq_run_vector_finite(Int(prediction.unsafe_ptr()), rows, "y_pred")
    # the library's one R^2 body, float64 (metricsfn/member_score.mojo)
    if call[].weights.rows > 0:
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        var w_fold = seq_rows_target(call, call[].weights, 1)
        var w_at = Int(w_fold.unsafe_ptr()) if indexed else call[].weights.data
        var shape: List[Int] = [rows if indexed else call[].weights.rows * call[].weights.cols]
        xseq_run_weights_check(shape, rows, w_at)
        call[].value = seam_score_r2_weighted(y_at, Int(prediction.unsafe_ptr()), rows, 1, w_at)
        _ = len(w_fold)  # the fold's weights live past the call
    else:
        call[].value = seam_score_r2_weighted(y_at, Int(prediction.unsafe_ptr()), rows, 1, 0)
    _ = len(y_fold)  # the fold's targets live past the calls
    _ = prediction^


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block, valid until this state's next fit,
    import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block > 3:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member has four fitted blocks")
        block = MEMBER_BLOCK_SCALARS if block == 0 else (_BLOCK_PARAMS if block == 1 else (
            _BLOCK_CURVE if block == 2 else _BLOCK_FORM))
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_FORM:
        slot[].form = [Float64(slot[].dirs), 2.0 if slot[].multilabel else (1.0 if slot[].seq_out else 0.0)]
        call[].dst = MemberMatrix(Int(slot[].form.unsafe_ptr()), 1, 2, MEMBER_F64)
        call[].block = block
        call[].out_cols = 4
        return
    elif block == _BLOCK_PARAMS:
        call[].dst = MemberMatrix(Int(slot[].params.unsafe_ptr()), 1, len(slot[].params))
    elif block == _BLOCK_CURVE:
        call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, len(slot[].curve))
    elif block == _BLOCK_VCURVE:
        call[].dst = MemberMatrix(Int(slot[].vcurve.unsafe_ptr()), 1, len(slot[].vcurve))
    elif block == _BLOCK_OPT:
        call[].dst = MemberMatrix(Int(slot[].opt.unsafe_ptr()), 1, len(slot[].opt))
    elif block == _BLOCK_LOOP:
        call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()), 1, len(slot[].loop), MEMBER_I64)
    elif block == _BLOCK_LOOP_MS:
        # `fit_loop_` (lane cfix-g): the Python door's pair from the record words, owned until the next export.
        slot[].loop_ms = fit_loop_ms_words(slot[].loop)
        if len(slot[].loop_ms) == 0:
            raise Error("AttributeError: this " + _name(slot)
                + " state has no fit loop record (an imported state; fit it to record one)")
        call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, len(slot[].loop_ms), MEMBER_F64)
    elif block == _BLOCK_STREAM:
        call[].dst = MemberMatrix(Int(slot[].stream.unsafe_ptr()), 1, len(slot[].stream), MEMBER_I64)
    elif block == _BLOCK_CURVE_RUN:
        # `loss_curve_` as the door publishes it: the losses the last fit ran (views, no copy)
        var used = slot[].curve_used
        if used < 0 or used > len(slot[].curve):
            used = len(slot[].curve)
        call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, used)
    elif block == _BLOCK_VLOSS or block == _BLOCK_BEST:
        # `validation_loss_` (the epochs run) and `best_epoch_`: set only by a fit with validation, as Python sets them
        var at = slot[].v_epochs
        if at < 0 or at + 2 > len(slot[].vcurve):
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute '"
                + ("validation_loss_" if block == _BLOCK_VLOSS else "best_epoch_") + "'")
        if block == _BLOCK_VLOSS:
            var run = Int(slot[].vcurve[at])
            call[].dst = MemberMatrix(Int(slot[].vcurve.unsafe_ptr()), 1, max(0, min(run, at)))
        else:
            slot[].best = [Float64(Int(slot[].vcurve[at + 1]))]
            call[].dst = MemberMatrix(Int(slot[].best.unsafe_ptr()), 1, 1, MEMBER_F64)
    elif block >= _BLOCK_HIDDEN and block <= _BLOCK_STEP_C and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # lane lack-b2: the last C-form query's answer (`_query_c`); one this state does not hold is absent (-1)
        var empty = ((block == _BLOCK_HIDDEN and not slot[].answer_seq.given())
                     or (block == _BLOCK_STEP_OUT and not slot[].answer_out.given())
                     or (block == _BLOCK_STEP_H and not slot[].answer_h.given())
                     or (block == _BLOCK_STEP_C and not slot[].answer_c.given()))
        if empty:
            call[].block = -1
            return
        call[].dst = _answer_view(slot, block, call[].dst.home == MEMBER_HOME_HANDOFF)
    elif block == _BLOCK_OUT_ACT and slot[].classifier and (call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        slot[].out_act[0] = 1.0 if slot[].multilabel else 0.0
        call[].dst = MemberMatrix(Int(slot[].out_act.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = 4  # lane SFIX-RESTORE: the form block joined the walk (was 3)


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot)
    var block = call[].block
    if block == _BLOCK_PARAMS or block == _BLOCK_CURVE or block == _BLOCK_OPT:
        var count = call[].x.rows * call[].x.cols
        # an empty curve (a state holding none) exports 1 x 0: its SAVE walk carries it so (lane SFIX-RESTORE)
        if count > 0 or block == _BLOCK_PARAMS:
            _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        var words = List[Float32](length=count, fill=0.0)
        if count > 0:
            unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if block == _BLOCK_PARAMS:
            slot[].token = 0
            slot[].params = words^
            slot[].curve_used = -1  # an imported state: its curve block whole, no validation curve
            slot[].v_epochs = -1
            slot[].seq_out = False  # a per-step head is named again by IMPORT_DONE's option word [1], when given
        elif block == _BLOCK_OPT:
            rnn_state_widened(words)  # (a state saved with a count of one word)
            slot[].opt = words^
        else:
            slot[].curve = words^
    elif block == MEMBER_BLOCK_SCALARS:
        _dense(call[].x, MEMBER_F64, "a fitted block", estimator)
        if call[].x.rows * call[].x.cols != _SCALAR_WORDS:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the recurrent scalars block is five host float64 words")
        var words = List[Float64](length=_SCALAR_WORDS, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=_SCALAR_WORDS)
        slot[].fitted = False
        slot[].scalars = words^
    elif block == _BLOCK_FORM:
        # THE FORM (lane SFIX-RESTORE): read by the completion below when it carries no option words
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the recurrent form block is two host float64 words (directions, output)")
        var source = _F64P(unsafe_from_address=call[].x.data)
        slot[].fitted = False
        slot[].form = [source[unsafe_offset=0], source[unsafe_offset=1]]
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS or len(slot[].params) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted recurrent state needs its scalars and parameter blocks")
    if slot[].classifier:
        if call[].classes != 0:
            slot[].scalars[4] = Float64(call[].classes)
        if Int(slot[].scalars[4]) < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted recurrent classifier state needs its class count")
    if (call[].flags & MEMBER_FIT_OPTIONS) != 0 and call[].param_count >= 1 and call[].params:
        var dirs = Int(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0])
        _ = xseq_run_rnn_layout_dirs(_ints(slot), dirs, len(slot[].params))
        slot[].dirs = 2 if dirs == 2 else 1
        if call[].param_count >= 2:
            # word [1], output="sequence", when the caller names it (lane P3 M-MLPSEQ: the C form's predict reads it)
            slot[].seq_out = _F64P(unsafe_from_address=call[].params)[unsafe_offset=1] != 0.0
    elif len(slot[].form) == 2:
        # a RESTORE of the SAVE walk: the form it carried (lane SFIX-RESTORE)
        var dirs = 2 if Int(slot[].form[0]) == 2 else 1
        _ = xseq_run_rnn_layout_dirs(_ints(slot), dirs, len(slot[].params))
        slot[].dirs = dirs
        slot[].seq_out = slot[].form[1] == 1.0
    else:
        _ = xseq_run_rnn_layout(_ints(slot), len(slot[].params))
        slot[].dirs = 1
    slot[].multilabel = slot[].classifier and len(slot[].form) == 2 and slot[].form[1] == 2.0  # (whatever the words say)
    slot[].form = List[Float64]()  # used once
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp
    slot[].fitted = True


def _outputs(call: _CallP) raises:
    """OUTPUTS with or without a state (item 10): the classifier's predict
    one int32 code column, predict_proba float32 x classes; the regressor's
    predict float32 x outputs (the fitted state's, else the caller's
    `y.cols`) and score one value. Another operation is refused."""
    var asked = call[].flags
    var classifier: Bool
    var outputs = max(1, call[].y.cols)
    var classes = call[].classes
    var per = 1
    var labels = False  # a fitted multilabel classifier: one word a label
    if call[].state != 0:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        classifier = slot[].classifier
        if slot[].fitted:
            outputs = Int(slot[].scalars[3])
            classes = Int(slot[].scalars[4])
            labels = slot[].multilabel
            if slot[].seq_out:
                # output="sequence" (lane P3 M-MLPSEQ; C_LIBRARY_PASS3_SPEC.md 2.6 "rank-3 output as (rows, steps *
                # cols)"): the steps of the coming X (its flat columns over the fitted features) times each step's
                # width, so the two-call sizing allocates n x (T width)
                var f = Int(slot[].scalars[2])
                if f > 0 and call[].x.cols >= f and call[].x.cols % f == 0:
                    per = call[].x.cols // f
    elif call[].param_count == _WORDS and call[].params:
        classifier = _F64P(unsafe_from_address=call[].params)[unsafe_offset=0] == 1.0
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member's OUTPUTS without a state needs its NEW words")
    call[].classes = classes if classifier else 0
    if classifier:
        if asked == MEMBER_OP_PREDICT:
            call[].out_cols = classes if labels else per
            call[].out_dtype = MEMBER_I32
        elif asked == MEMBER_OP_PREDICT_PROBA:
            call[].out_cols = classes * per
            call[].out_dtype = MEMBER_F32
        else:
            member_unsupported("a recurrent classifier member", asked)
        return
    if asked == MEMBER_OP_SCORE:
        call[].out_cols = 1
    elif asked == MEMBER_OP_PREDICT:
        call[].out_cols = outputs * per
        call[].out_dtype = MEMBER_F32
    else:
        member_unsupported("a recurrent regressor member", asked)


def _capabilities(classifier: Bool) -> Int:
    # lane core11 (wave 6 item 6, TWO-STATE CALLS; core/process_lock.mojo): GIL_FREE | STATE_LOCKED. Traced: the slot
    # keeps no other state's handle or address (SequenceMemberSlot: its own words, params, curves and the stream's
    # SAVED words, a copy); the one other state it touches is the BatchSource of fit(source=) / partial_fit(source=),
    # an ESTIMATOR value NAMED at the call (core/schema/sequence.json `source`), so capi `_call_locks` takes the process
    # lock, which the session family's own calls take, before this state's lock. The 32-word streamed form whose word
    # [20] is a source ADDRESS (`_fit_stream` called directly) is built only by `_fit_c_source` from that named handle:
    # option words reach a member from the schema's packing only (core/member_host_door.mojo). Its store is locked and
    # its slots never move (`_mint` / `_lookup`); its training and resident pieces are the sequence image's, which mlp
    # and forecast_seq already run GIL_FREE (lock-device-TABLE.md rows 16, 18). No other state keeps a recurrent
    # model's handle (a meta-estimator fits its own clone)
    var common = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_CAN_STEPS
                  | MEMBER_GIL_FREE | MEMBER_STATE_LOCKED)
    if classifier:
        return common | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
    return common | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_MULTI_OUTPUT


def _new(call: _CallP) raises:
    if call[].param_count != _WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member takes thirty parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    if w[unsafe_offset=0] != 0.0 and w[unsafe_offset=0] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown recurrent member kind")
    if w[unsafe_offset=1] < 0.0 or w[unsafe_offset=1] > 3.0 or w[unsafe_offset=2] < 1.0 or w[unsafe_offset=3] < 1.0 or w[unsafe_offset=4] < 1.0 or w[unsafe_offset=5] < 0.0 or w[unsafe_offset=8] < 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member's cell, size, epoch or chunk word is out of range")
    if w[unsafe_offset=19] != 0.0 and w[unsafe_offset=19] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member's fresh-seed word is 0 or 1")
    if (w[unsafe_offset=20] != 0.0 and w[unsafe_offset=20] != 1.0) or (w[unsafe_offset=20] == 1.0 and (w[unsafe_offset=21] < 0.0 or w[unsafe_offset=21] > 5.0)):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a recurrent member's schedule words are out of range")
    var words = List[Float64](length=_WORDS, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=_WORDS)
    call[].state = _mint(words^)


def _sequence_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        call[].reads = MEMBER_READS_RESULT_THERE
        # THE RESIDENT ROUTE (core/seq_member_rows.mojo): only on a route
        # holding the GPU image's member store.
        var rows_bits = (MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE) if seq_rows_route(call[].route) else 0
        if rows_bits != 0 and member_handoff_route(call[].route):
            # (audit w1108a: `_fit_options_run`; nothing of it is kept) and (lane w1121) the fit's TARGET in a slot
            # beside its sequences, read in place by RNN_FIT (`_fit_c_views`, `_fit_options_run`)
            rows_bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_STEP | MEMBER_DEVICE_Y_FIT
            # (lane w1152) and a prediction's X, its float32 answer left in the caller's slot (`_forward_options`)
            rows_bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
            # (audit w1152a) and hidden_sequence's and step's, whose answers are slots of the state's own (`_query_c`)
            rows_bits |= MEMBER_DEVICE_X_QUERY
        if call[].state == 0:
            # Kind-exact from the NEW words when given (item 17).
            if call[].param_count == _WORDS and call[].params:
                return _capabilities(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0] == 1.0) | rows_bits
            return _capabilities(False) | _capabilities(True) | rows_bits
        var probe = _STORE.state(call[].state)
        if probe[].classifier and (rows_bits & MEMBER_DEVICE_DST_PREDICT) != 0:
            # (lane w1152) a classifier's codes in an int32 slot (`_codes_there`); of one class a sequence, they are the first
            # largest of its probabilities too, for a caller that reads them off those
            rows_bits |= MEMBER_DEVICE_DST_CODES
            if not probe[].multilabel and not probe[].seq_out:
                rows_bits |= MEMBER_CODES_OF_PROBA
        return _capabilities(probe[].classifier) | rows_bits
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    var options = (call[].flags & MEMBER_FIT_OPTIONS) != 0
    if operation == MEMBER_OP_FIT:
        if options and _c_form(call):
            _fit_c(slot, call, False)
        elif options and call[].param_count == _FIT_STREAM_WORDS:
            _fit_stream(slot, call, False)
        elif options:
            _fit_options(slot, call, False, False)
        else:
            _fit(slot, call)
    elif operation == MEMBER_OP_PARTIAL_FIT and options:
        if _c_form(call):
            _fit_c(slot, call, True)
        elif call[].param_count == _FIT_STREAM_WORDS:
            _fit_stream(slot, call, True)
        else:
            _fit_options(slot, call, True, False)
    elif operation == MEMBER_OP_PREDICT:
        if (call[].flags & MEMBER_FAMILY_QUERY) != 0 and call[].block == _QUERY_LOAD_PARAMS:
            _load_params(slot, call)  # lane lack-b2: load_state_dict's packed parameters
        elif (call[].flags & MEMBER_FAMILY_QUERY) != 0:
            _query_c(slot, call)  # lane lack-b2: hidden_sequence / step
        elif options:
            _predict_options(slot, call, False)
        else:
            _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        if options:
            _predict_options(slot, call, True)
        else:
            _proba(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)
    return 0


def sequence_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the LSTM, GRU and RNN estimators (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var handed = MemberHanded(given, operation, "recurrent", False, True)
        # (lane w1152) and a prediction's answer in the caller's slot: float32 rows, or a classifier's int32 codes. One
        # compare for a host dst
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var slot = _STORE.state(given[].state)
                var codes = slot[].classifier and operation == MEMBER_OP_PREDICT
                if not codes or not left.open_codes(given):
                    left.refuse(_name(slot), codes, (given[].flags & MEMBER_FAMILY_QUERY) != 0)
                    left.open_slot(given)
            word = _sequence_member(operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
