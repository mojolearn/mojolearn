# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MLPRegressor and MLPClassifier as MEMBERS (core/member_abi.mojo).

One entry, `mlp_member_v2`, published by each `_mojolearn_x_sequence` image
(`mlp_member_publish`, beside its glue entry). It runs the family's existing
typed RUN (sequence/xseq_neural_run.mojo: the Glorot draws, MLP_FIT,
MLP_PREDICT, the threshold / argmax / curve-minimum helpers;
sequence/xseq_score_run.mojo: the R^2 refusals) over the entries of the
`DeviceRoute` it is handed, the same entries the estimator's own door
(bindings/xseq_neural_native_door.mojo) calls. No kernel is touched.

ROUTE SLOTS (filled by providers/python/member_mlp_boundary_door.mojo):
  * `entry`: the model descriptor entry of the route's image (MLP_FIT,
    MLP_PREDICT); its `word` is the address of that provider's retained call
    workspace (the lease the door's calls take; a busy one gives a private
    workspace), not a layout word.
  * `second`: the output-helper entry (the Glorot draws, the p > 0.5
    threshold, the row argmax, the curve minimum), the image the door's
    helpers run on; `word` = its workspace address, as above.
  (a regressor's score is core/seam_metrics.mojo's one R^2 body, no entry of
  the route.)

MEMBER_OP_NEW parameters (Float64 words, `21 + H` of them):
  [0] kind (0 MLPRegressor, 1 MLPClassifier); [1] activation (0 identity,
  1 logistic, 2 tanh, 3 relu); [2] solver (0 adam, 1 sgd, 2 lbfgs); [3] learning_rate
  (0 constant, 1 invscaling, 2 adaptive); [4] learning_rate_init; [5] beta_1;
  [6] beta_2; [7] epsilon; [8] momentum; [9] power_t; [10] alpha; [11] tol;
  [12] nesterovs_momentum (0 / 1); [13] shuffle (0 / 1); [14] batch_size
  (0 = "auto", else the integer); [15] max_iter; [16] n_iter_no_change;
  [17] seed, low 32 bits; [18] seed, high 32 bits (the 64-bit word of the
  estimator's seeded stream for an integer `random_state`); [19] H, the
  hidden layer count; [20] None seed (1: `random_state` is None, so the fit
  takes core/seed_none.mojo `seed_of_none(SEED_NONE_MODEL)`, the fixed seed 0
  (Andrew, 2026-12-08), and words 17 and 18 are not read; 0: the seed words);
  [21 .. 21 + H) the hidden layer widths.
THE OPERAND FORMAT'S WORD (lane w951, 2026-12-26; core/schema/mlp.json `operand_format`, pack word 21): the schema
packs `22 + H` words: [21] the operand format, a word of core/operand_formats.mojo's one table (lane w972, 2026-12-27:
this file names no format; today 0 'float32', 1 'fp8', 2 'bfloat16', 3 'float16', 4 'fp4', 5 'int8', 6 'int15',
7 'float64'), then the widths at [22 .. 22 + H). The `21 + H`
form above (a caller that packs the words itself and has no such word) is still taken, and is float32. The word says
how the layer products of every later fit, partial_fit, predict, predict_proba and score of the state are computed:
a word from 1 calls that format's model table (sequence/seam_operand_model.mojo, by the word: a reduced format's
operands rounded to the format with float32 or exact integer accumulation, sequence/operand_mlp_step.mojo; or the
binary64 form, sequence/mlp_f64_step.mojo) where 0 calls the route's float32 table, with the same request.
Read once a public call (`_model_entry_of`: two compares; the float32 table's entry is the route's, as before).
For every format but a WIDE one nothing else of the member depends on it: the fitted blocks, the checkpoint and the
resident weights are the float32 master weights.

A WIDE STATE (lane w972: `operand_format_wide` of the word, 'float64' today; `MlpMemberSlot.wide`, set at NEW). The
fit is binary64 throughout, and so is what the state holds and answers:
  held as float64 words     the parameter block, the optimizer moments, the loss curve and history (blocks FAMILY,
                            FAMILY + 2, + 3, + 9, and the views + 16 + 2 l `coefs_[l]`, + 17 + 2 l `intercepts_[l]`:
                            each exported and imported as MEMBER_F64, as scikit-learn's attributes of a float64 fit are)
  answered as float64       the regressor's predict, predict_proba and predict_log_proba (OUTPUTS says MEMBER_F64)
  read as float32, exactly  X and a float y (the C interface's views; a float32 is a binary64 exactly), and the Glorot
                            start (the family's one stream draws float32 numbers; widened once, here)
  decided on float64 words  the classifier's codes (p > 0.5, or the first largest probability), by the host bodies the
                            float32 path reaches through its output-helper entry, with their float64 code
  the regressor's score     the R^2 metric of the route, whose views are float32: the float64 predictions rounded once
                            (IEEE, ties to even); it is the same metric every other estimator's score is
A partial_fit continues a state in the width it was fitted in: changing `operand_format` between 'float64' and another
format on a fitted state is refused in words. The saved shuffle order (a fast route's) is not kept: a WIDE fit orders
its epochs by the device permutation in every build.

VIEWS: X dense row-major host float32. Regressor: y host float32, rows x
outputs (multi-output allowed). Classifier: y host int32 class codes
0 .. classes-1 (rows x 1) and `call.classes` >= 2 at fit; predict writes int32
codes (rows x 1), predict_proba float32 rows x classes. MULTILABEL (lane w1047; scikit-learn's MLPClassifier of a
multilabel indicator): y a float32 matrix of 0 / 1, rows x L with L > 1, and `call.classes` L (core/member_labels.mojo
`member_labels_indicator` makes it of the caller's y). The network ends in one logistic output a label (SCALARS[4]
logistic, [5] and [6] L) and its loss is the binary log loss summed over the labels, a mean over the rows; predict writes
int32 0 / 1 rows x L (p > 0.5), predict_proba the L probabilities, the held-out score is the subset accuracy and its
split is not stratified. Every solver, operand format, sample weight and checkpoint as any other fit.
SAMPLE WEIGHTS (lane w987): `call.weights` of a FIT or a PARTIAL_FIT, one finite float32 a row, by scikit-learn's rules (sequence/mlp.mojo, the section of that name), in every
operand format and solver. LOSS: FIT option word 3 (the regressor's 'poisson': an exponential output, SCALARS[4] 5).
WARM START (FIT option word 2; a fitted state): scikit-learn's, the fit starts from the fitted weights, and t_,
loss_curve_, best_loss_, validation_scores_ and the count of epochs without improvement go on, with a NEW optimizer
(no moments, the first rate); n_iter_ is this fit's own. Ours: the shuffle goes on too (the epochs' orders are those of
one longer fit; scikit-learn starts an integer random_state's stream again at every fit, so its warm fits after the first
repeat one another's orders). So with solver='sgd', momentum 0 and a constant rate two fits of k epochs are one of 2 k,
bit for bit, in every operand format. Another network shape is refused; other classes are refused by the core
(core/member_partial_classes.mojo `member_warm_same_classes`). SOLVER 2, 'lbfgs' (sequence/mlp_lbfgs.mojo), in every
operand format whose gradient can carry it (training/mlp_lbfgs_formats.mojo): option word 4 is max_fun; no checkpoint, so a
partial_fit is refused and a warm start takes the weights only; the curve is the loss after each iteration; early_stopping has no effect, as in scikit-learn. Score: the
regressor's R^2 of one output column, weighted when `call.weights` is given
(host float32, one per row); the classifier publishes no score (its accuracy
runs on the metrics owner, not split from Python): the caller predicts and
runs its own metric. EARLY STOPPING (lane w698): the FIT option words 0 (early_stopping, 0 / 1) and 1
(validation_fraction, read with word 0 only): the held-out rows of model_selection/holdout_split.mojo (stratified by class for the
classifier), scored by the fit at each epoch's end (sequence/mlp_fit.mojo). Such a fit keeps the best epoch's parameters
and, under MEMBER_FIT_CHECKPOINT, the last epoch's optimizer checkpoint, from which a later partial_fit continues
(scikit-learn refuses partial_fit only while early_stopping is still True). A device-home view, a column index and a nonzero
`fit_output` are refused in words. ROW INDEX and SCOPE (lane
vdf-scope-neural; answered only on a route holding the GPU image's member
store, core/seq_member_rows.mojo): `call.row_index` names rows of the WHOLE
X (and of the whole y / weights); with the caller's scope and pin the whole
X stays resident in the scope's "x_sequence" cache and the fold is taken on
the device, read in place by MLP_FIT / MLP_PREDICT; without a pin the fold
is gathered on the host. The targets and weights of a fold are taken in
host row tasks.

FITTED-STATE BLOCKS, in index order:
  0 `MEMBER_BLOCK_SCALARS` float64 [n_iter, loss, best_loss, t, output
    activation code (0 identity, 1 logistic, 4 softmax), outputs, classes,
    features, weight-layer count (lane P3 M-MLPSEQ; an IMPORT takes the
    first eight and the member writes [8] from the widths)];
  1 `MEMBER_BLOCK_FAMILY` float32 1 x P: the flat parameter block, w then b
    of each layer (coefs_[l] row-major, then intercepts_[l]);
  2 `MEMBER_BLOCK_FAMILY + 1` float64 1 x L: the layer widths (input,
    hidden..., output);
  3 `MEMBER_BLOCK_FAMILY + 2` float32 1 x n_iter: the loss curve;
  the last one (an early-stopped fit only) `MEMBER_BLOCK_FAMILY + 10`: its validation scores, below.
An import needs blocks 0 .. 2; the curve is optional. An exported block is
read-only: the parameter block may be resident on the device (below).

THE CHECKPOINT (MEMBER_FIT_CHECKPOINT, lane typed-core-L7 wave 4c; the
public class's fit and partial_fit, moved here from
bindings/xseq_neural_native_door.mojo). With the flag, FIT and PARTIAL_FIT
pass MLP_FIT the fit loop's record, the progress words, the previous and next
moments and the previous and next shuffle order, as the door did, and keep
them, by id only:
  `MEMBER_BLOCK_FAMILY + 3` float32 1 x M: the optimizer moments (M = 2P
    for adam, P for sgd);
  `MEMBER_BLOCK_FAMILY + 4` int64 1 x 9: the progress words (`MLPProgress`);
  `MEMBER_BLOCK_FAMILY + 5` float32 1 x rows: the saved shuffle order (rows
    0: none; a fast route with shuffling saves one);
  `MEMBER_BLOCK_FAMILY + 6` int64 1 x 3: the fit loop's record (the words
    the Python door packs as `fit_loop_`);
  `MEMBER_BLOCK_FAMILY + 7` float64 1 x 2, EXPORT only: `fit_loop_` itself,
    (iterations, milliseconds) from that record (sequence/fit_loop_words.mojo
    `fit_loop_ms_words`; the C / Mojo / R attribute, core/schema/mlp.json).
THE C ATTRIBUTE BLOCKS (lane P3 M-MLPSEQ; EXPORT, views, no copy):
  `MEMBER_BLOCK_FAMILY + 8` float64 1 x 1: `out_activation_`'s code;
  `MEMBER_BLOCK_FAMILY + 9` float32 1 x h: `loss_curve_` as Python keeps
    it (the fit's curve, then one loss per continued PARTIAL_FIT of this
    state; IMPORT too, after the parameter block);
  `MEMBER_BLOCK_FAMILY + 10` float64 1 x n_iter: `validation_scores_` (rows 0: the fit held out no rows);
  `MEMBER_BLOCK_FAMILY + 11` float64 1 x 1: `best_validation_score_` (rows 0 as above);
  `MEMBER_BLOCK_FAMILY + 12` float64 1 x 1: `best_loss_` (rows 0 for an early-stopped fit, whose SCALARS[2] is the
    best validation score);
  `MEMBER_BLOCK_FAMILY + 16 + 2 l` float32 n_in x n_out: `coefs_[l]`;
  `MEMBER_BLOCK_FAMILY + 17 + 2 l` float32 1 x n_out: `intercepts_[l]`.
A continued PARTIAL_FIT of a state that holds its own history (the C path:
one state across calls) checks the counters against it; a state imported
per call (the door) against `call.block`, as below.
Then the scalars' n_iter and t are the checkpoint's counters (epochs and
samples over every call) and the curve block holds THIS call's losses.
PARTIAL_FIT (answered under the flag only; not a capability bit, so no
caller without the flag sees it): an unfitted state starts fresh with one
epoch; a fitted one checks the door's continuation rules (tags, layout,
vector length, counters) and trains one more epoch in place. IMPORT under
the flag: block +4 is copied and stamps the tags from the NEW words and the
route; blocks +3 and +5 are LENT (read in place by the next PARTIAL_FIT
only; the caller pins them through it). `call.params` at PARTIAL_FIT: the
estimator's current settings; those of the optimizer (block +13, float64 1 x 9,
copied) stay the fit's that made it. `call.block` at a continued PARTIAL_FIT (a
family-local word, audit A7 wave 5): the length of the caller's loss history,
which the counters check compares with the epochs, where the old door's
`check_resume` compared `len(loss_curve_)`. A classifier PREDICT into an
int64 `dst` writes the codes without the int32 narrowing.

RESIDENT WEIGHTS: every predict, predict_proba and score names the fitted
block (owner = the state's slot address, token = a new number at each fit or
import), so a GPU route uploads it on the first call only and keeps it
resident across calls (sequence/perf3_seq_resident.mojo), as the estimator's
own predict door keeps its packed block; a refit or an import names a new
block, and FREE posts the owner's death so the device copy is freed.

The fitted state is OWNED here, in a process-wide store of fixed chunks: a
slot never moves once minted, so a fit or predict runs on its slot without
the store's lock; the lock covers only mint, free and the handle lookup.
SERIAL BY NATURE: the store's bookkeeping and the per-layer driver loops.
The narrowing of the predicted int64 codes to int32 is split across the
host pool (`host_narrow_codes_i32`). The training and the forward pass are
the image's own parallel kernels.
"""
from std.sys.info import size_of
from std.memory import unsafe_memcpy
from core.seed_none import seed_of_none, SEED_NONE_MODEL
from core.device_route import DeviceRoute
from core.host_finite_scan import host_all_finite_f64
from core.seam_metrics import seam_score_r2_weighted  # the library's one R^2 body, float64
from core.member_abi import (
    MEMBER_GIL_FREE,
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_SCORE, MEMBER_CAN_WEIGHTED_SCORE,
    MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_CLASSIFIER, MEMBER_CAN_MULTI_OUTPUT,
    MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE,
    member_publish, member_call_from_spans, member_unsupported,
    MEMBER_OP_PARTIAL_FIT, MEMBER_FIT_CHECKPOINT, MEMBER_I64,
)
from sequence.mlp_progress import MLPProgress, MLP_PROGRESS_WORDS
from sequence.fit_loop_words import fit_loop_words, fit_loop_ms_words, FIT_LOOP_WORDS
from core.member_families import MEMBER_FAMILY_MLP
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.host_parallel import host_narrow_codes_i32
from core.member_store import MemberStore
from sequence.perf3_seq_resident_words import seq_resident_owner_died
from core.stream_child_seed import xseq_stream_child_seed
from sequence.xseq_neural_run import (
    XseqNeuralEntry, XseqMlpFitRequest, XseqMlpPredictRequest, xseq_run_mlp_sizes, xseq_run_mlp_param_count,
    xseq_run_mlp_glorot, xseq_run_mlp_fit, xseq_run_mlp_predict, xseq_run_threshold, xseq_run_argmax,
    xseq_run_curve_min, xseq_run_mlp_hidden_check, xseq_run_mlp_scalars_check,
    xseq_run_mlp_check_order, xseq_run_mlp_layer_check,
)
from sequence.xseq_score_run import xseq_run_vector_finite, xseq_run_weights_check
from core.seq_member_rows import SeqRows, seq_rows_route, seq_rows_open, seq_rows_close, seq_rows_count, seq_rows_target
from core.member_abi import MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_X_PREDICT
from core.member_abi import MEMBER_CODES_OF_PROBA  # lane w1132b
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_X_STEP
from model_selection.holdout_there import holdout_mask_there
from core.member_handed_dst import MemberHandedDst
from core.member_predict_dst import member_call_at
from core.member_device_io import MemberHanded, member_handoff_route
from training.mlp_admit import mlp_admit_fit, mlp_admit_classes
from training.mlp_lbfgs_formats import lbfgs_format_refusal, lbfgs_takes_format
# w520-s2 (scikit-learn's MLPClassifier.predict_log_proba): the schema's query MLP_QUERY_LOG_PROBA on PREDICT_PROBA
from core.member_abi import MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS
from core.member_history import fit_option, history_asked
from model_selection.holdout_split import holdout_count, holdout_mask, holdout_order
from std.math import inf
from core.log_words import log_words32_wide, log_words64  # the log of a probability block (lane w904)
# lanes w951, w970, w972: an operand format's model table entry (the direct name in the single library; in a split build
# its unit's answer: this file compiles no operand-format module there)
from sequence.seam_operand_model import operand_format_entry_mlp_model
# lane w972: the formats' one table (a leaf of the shared floor: the last word, the refusal's text, which formats are
# binary64 throughout), and a WIDE state's host words: the two conversions, and the float64 forms of the host bodies the
# float32 path reaches through its output-helper entry (the same functions, their float64 code)
from core.operand_formats import OPERAND_FORMAT_LAST, operand_format_refusal, operand_format_wide
from sequence.mlp_f64_words import f64_words_widen
from core.host_helpers_impl import argmax_rows_f64
from core.hotpath_impl import HP_F32, HP_F64, HP_MAX, HP_MIN, reduce_stat
from core.hotpath_impl_rows import threshold_labels_i64

#: The schema query of MLPClassifier.predict_log_proba (core/schema/mlp.json "query": 1): PREDICT_PROBA with
#: MEMBER_FAMILY_QUERY and call.block 1 writes log(predict_proba) (core/log_words.mojo `log_words32_wide`).
comptime MLP_QUERY_LOG_PROBA = 1

# early_stopping and validation_fraction (lane w698): the FIT option words (core/schema/mlp.json "pack":
# {"fit_option": 0 / 1}), read once per fit
comptime MLP_FIT_OPTION_EARLY = 0
comptime MLP_FIT_OPTION_VAL_FRACTION = 1
# lane w987: warm_start (0 / 1), the regressor's loss (0 'squared_error', 1 'poisson') and max_fun, solver='lbfgs''s cap
# on loss evaluations (0, a caller that sends no options: scikit-learn's default)
comptime MLP_FIT_OPTION_WARM = 2
comptime MLP_FIT_OPTION_LOSS = 3
comptime MLP_FIT_OPTION_MAX_FUN = 4
comptime MLP_MAX_FUN_DEFAULT = 15000
#: the solver word of 'lbfgs' (sequence/mlp_fit.mojo SOLVER_LBFGS), whose fit has no epoch, no optimizer state and no
#: checkpoint (sequence/mlp_lbfgs.mojo)
comptime MLP_SOLVER_LBFGS = 2

#: The operand format's word (core/schema/mlp.json `operand_format` "spellings"; module note): the number format of the
#: operands of the layer products, a word of core/operand_formats.mojo's table (0 .. OPERAND_FORMAT_LAST; lane w972: the
#: last word and the refusal's text come from that table, MLP_OPERAND_LAST and MLP_OPERAND_TEXT are gone). Read once a
#: public call; a format's table entry comes through the seam, by its word.
comptime MLP_OPERAND_F32 = 0

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime _FIXED_WORDS = 21
# Nine scalar words (lane P3 M-MLPSEQ): the eight the doors read and write, then [8] the weight-layer count
# (len(widths) - 1), the item count of the coefs_ / intercepts_ lists (core/schema/mlp.json "list" count_at 8). An
# IMPORT takes eight or nine words and the member writes [8] itself from the widths (never trusted from a caller).
comptime _SCALAR_WORDS = 9
comptime _SCALAR_WORDS_DOOR = 8
comptime _BLOCK_PARAMS = MEMBER_BLOCK_FAMILY
comptime _BLOCK_SIZES = MEMBER_BLOCK_FAMILY + 1
comptime _BLOCK_CURVE = MEMBER_BLOCK_FAMILY + 2
# THE CHECKPOINT blocks (MEMBER_FIT_CHECKPOINT, lane typed-core-L7 wave 4c),
# by id only (MEMBER_BLOCK_BY_INDEX still names the four blocks above).
comptime _BLOCK_MOMENTS = MEMBER_BLOCK_FAMILY + 3
comptime _BLOCK_PROGRESS = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_ORDER = MEMBER_BLOCK_FAMILY + 5
comptime _BLOCK_LOOP = MEMBER_BLOCK_FAMILY + 6
comptime _BLOCK_LOOP_MS = MEMBER_BLOCK_FAMILY + 7
# THE C ATTRIBUTE BLOCKS (lane P3 M-MLPSEQ, C_LIBRARY_PASS3_SPEC.md 2.3; EXPORT only, views of the slot's own words,
# no copy): `out_activation_`'s code (1 x 1 float64, SCALARS[4]); `loss_curve_` as Python keeps it (the whole loss
# history: a fit's curve, then one more loss per continued PARTIAL_FIT; the door appends to its own list and keeps
# reading block +2, this call's losses); and per weight layer l the views `coefs_[l]` (n_in x n_out float32) at
# `_BLOCK_LAYERS + 2 l` and `intercepts_[l]` (1 x n_out) at `_BLOCK_LAYERS + 2 l + 1`, into the flat parameter
# block (the layout the door's `_mlp_state_views` walks: w then b of each layer). The history is IMPORTed too (a
# save keeps it, so a loaded state continues partial_fit with its counters check).
comptime _BLOCK_OUT_ACT = MEMBER_BLOCK_FAMILY + 8
comptime _BLOCK_HISTORY = MEMBER_BLOCK_FAMILY + 9
# early stopping's attributes (lane w698): validation_scores_ (in the save walk of an early-stopped state), and the
# None-able best_validation_score_ / best_loss_, views of SCALARS[2] (one of the two is rows 0: None)
comptime _BLOCK_VAL_SCORES = MEMBER_BLOCK_FAMILY + 10
comptime _BLOCK_BEST_SCORE = MEMBER_BLOCK_FAMILY + 11
comptime _BLOCK_BEST_LOSS = MEMBER_BLOCK_FAMILY + 12
# THE OPTIMIZER'S SETTINGS (follow-up w1073b), a block of the checkpoint like the moments, in the save walk behind them:
# the NEW words that belong to the optimizer (`_optimizer_words`), as the fit that made it read them. scikit-learn's
# partial_fit makes no new optimizer (`_fit_stochastic`: `if not incremental or not hasattr(self, "_optimizer")`), so a
# learning_rate_init, a momentum or a beta set since then waits for the next fit; every other setting is read at the call
comptime _BLOCK_OPTIMIZER = MEMBER_BLOCK_FAMILY + 13
comptime _OPTIMIZER_WORDS = 9
comptime _BLOCK_LAYERS = MEMBER_BLOCK_FAMILY + 16
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
# Resident-block tokens of member states sit above every token the class
# doors mint (`seq_resident_token`, a counter from 1), so a member's (owner,
# token) never names a door's block even if an owner word were reused.
comptime _TOKEN_BASE = 1 << 40


struct MlpMemberSlot(Copyable, Movable, Defaultable):
    var classifier: Bool
    var fitted: Bool
    # The NEW words (hyperparameters), kept whole.
    var words: List[Float64]
    var hidden: List[Int]
    # The fitted state.
    var sizes: List[Int]
    var params: List[Float32]
    var curve: List[Float32]
    var scalars: List[Float64]
    var widths: List[Float64]
    # The device-resident fitted block (sequence/perf3_seq_resident.mojo):
    # the owner word is this slot's address, `token` names the current
    # `params` (0: none yet). `stamp` counts every params change of this
    # state from its seed (`_mint`: the handle's generation << 32), so a
    # refit, an import or a later occupant of the slot names a new block.
    # `named`: a predict named the block, so FREE posts the owner's death to
    # drop its device copy.
    var stamp: Int
    var token: Int
    var named: Bool
    # THE CHECKPOINT (MEMBER_FIT_CHECKPOINT): the optimizer moments, the
    # progress words (`MLPProgress`), the saved shuffle order (empty: none)
    # and the fit loop's record words of the last FIT / PARTIAL_FIT, with
    # the (solver, numeric mode) they were made under. `prior_*`:
    # the previous moments / order an IMPORT lent (address, word count; 0:
    # none), read in place by the next PARTIAL_FIT only.
    var checkpoint: Bool
    var moments: List[Float32]
    var progress: List[Int64]
    var order: List[Float32]
    var loop: List[Int64]
    # `fit_loop_` as float64 (iterations, milliseconds), filled from `loop`
    # when block +7 is exported (never on a fit).
    var loop_ms: List[Float64]
    # `loss_curve_` as Python keeps it (block `_BLOCK_HISTORY`): the fit's curve, then one more word per continued
    # PARTIAL_FIT of THIS state (lane P3 M-MLPSEQ); empty on a state the door imports each call (its own list is the
    # history there, handed as `call.block`).
    var history: List[Float32]
    var tags: List[Int]
    # the settings of the optimizer the checkpoint is of (`_optimizer_words`); empty without a checkpoint
    var optimizer: List[Float64]
    # `validation_scores_` (lane w698): an early-stopped fit's score of each epoch; empty for every other fit
    var val_scores: List[Float64]
    var prior_moments: Int
    var prior_moments_count: Int
    var prior_order: Int
    var prior_order_count: Int
    # A WIDE STATE (module note; lane w972): whether the state's operand format is binary64 throughout
    # (`operand_format_wide` of its NEW word, set at NEW and at a renewal of an unfitted state). Then the parameter
    # block, the curve, the moments and the history are the four float64 lists below, and `params`, `curve`, `moments`
    # and `history` above stay empty; for every other state these four stay empty.
    var wide: Bool
    var wide_params: List[Float64]
    var wide_curve: List[Float64]
    var wide_moments: List[Float64]
    var wide_history: List[Float64]

    def __init__(out self):
        self.wide = False
        self.wide_params = List[Float64]()
        self.wide_curve = List[Float64]()
        self.wide_moments = List[Float64]()
        self.wide_history = List[Float64]()
        self.classifier = False
        self.fitted = False
        self.words = List[Float64]()
        self.hidden = List[Int]()
        self.sizes = List[Int]()
        self.params = List[Float32]()
        self.curve = List[Float32]()
        self.scalars = List[Float64]()
        self.widths = List[Float64]()
        self.stamp = 0
        self.token = 0
        self.named = False
        self.checkpoint = False
        self.moments = List[Float32]()
        self.progress = List[Int64]()
        self.order = List[Float32]()
        self.loop = List[Int64]()
        self.loop_ms = List[Float64]()
        self.history = List[Float32]()
        self.tags = List[Int]()
        self.optimizer = List[Float64]()
        self.val_scores = List[Float64]()
        self.prior_moments = 0
        self.prior_moments_count = 0
        self.prior_order = 0
        self.prior_order_count = 0


# THE STORE (lane stores-rest, 2026-12-11): core/member_store.mojo, the process this file carried as MlpMemberStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals, same family
# word). FREE posts a named owner's death BEFORE the release (sequence/sequential_member.mojo's order), then the
# state is freed after the unlock. `stamp` no longer runs on across occupants of one cell (each state starts from a
# default one): `_mint` seeds it from the handle's generation, so tokens stay unique per owner address. V6 / 6: the
# slot moved (generation / live from the slot to the store's cell; the store became MemberStoreTable[MlpMemberSlot]).
# V3 (audit XC, wave 6): MlpMemberSlot gained the checkpoint fields (`checkpoint`, `loop`, `moments`, `order`,
# `prior_*`, `progress`, ...) this wave (THE RULE, core/shared_slot.mojo).
# V4 (lane cfix-g, 2026-12-06): `loop_ms`, the exported `fit_loop_` pair.
# V5 (lane P3 M-MLPSEQ, 2026-12-06): `history`, the C path's `loss_curve_`.
# V7 (lane w698, 2026-12-22): `val_scores`, early stopping's scores.
# V8 (lane w972, 2026-12-27): `wide` and the four float64 lists of a binary64 state.
# V9 (follow-up w1073b): `optimizer`.
comptime _STORE = MemberStore[MlpMemberSlot, "MojolearnMlpMemberStoreV9", 9, "MLP", _CHUNK, _INDEX_SPAN]

comptime _SlotP = MutPointer[MlpMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]
#: a state's first resident-block stamp is its handle's generation shifted here (`_mint`): below 2^32 params changes
#: per state, a later occupant of the same cell (a higher generation) never repeats an earlier occupant's token
comptime _STAMP_SHIFT = 32


def _mint(var words: List[Float64], var hidden: List[Int]) raises -> Int:
    """A new state of these NEW words, built outside the store's lock, then minted; its resident-block stamp seeded
    from the handle's generation (THE STORE note). Once per construction: one more lookup than before, at NEW only."""
    var state = MlpMemberSlot()
    state.classifier = words[0] == 1.0
    state.wide = _words_wide(words, len(hidden))  # (once, at NEW: the state's blocks are float64 words from here on)
    state.words = words^
    state.hidden = hidden^
    var handle = _STORE.mint(state^)
    var made = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    made[].stamp = (handle // _INDEX_SPAN) << _STAMP_SHIFT
    return handle


def _free(handle: Int) raises:
    """FREE: a named owner's death posted first (the device store frees its resident block at its next call, before
    any lookup; non-raising), then the state swapped out under the store's lock and freed after the unlock."""
    var dying = _SlotP(unsafe_from_address=_STORE.lookup(handle))
    if dying[].named:
        dying[].named = False
        seq_resident_owner_died(Int(dying))
    _ = _STORE.release(handle)


def _name(classifier: Bool) -> String:
    return String("MLPClassifier") if classifier else String("MLPRegressor")


def _dense(view: MemberMatrix, dtype: Int, what: String, estimator: String) raises:
    if not view.dense_host(dtype):
        var kind = String("float32") if dtype == MEMBER_F32 else (
            String("int32") if dtype == MEMBER_I32 else (String("int64") if dtype == MEMBER_I64 else String("float64")))
        raise Error("TypeError: an " + estimator + " member reads " + what + " as a dense host " + kind + " view")


def _f32_words(view: MemberMatrix) -> List[Float32]:
    """A dense float32 view's values copied into an owned list (one copy, no zero fill first): the one body of every
    float32 block import (parameters, curve, history, a saved checkpoint's moments / order; lane w3-audit fold)."""
    var count = view.rows * view.cols
    var words = List[Float32](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=view.data), count=count)
    return words^


def _width_text(estimator: String) -> String:
    """The refusal of a fitted state's change of width (module note, A WIDE STATE): one sentence for the two places a
    change can arrive (a PARTIAL_FIT's renewed words; a fitted block carried into a state of the other width, which is
    what set_params on a fitted model does)."""
    return ("ValueError: a fitted " + estimator + " keeps the operand_format it was fitted with when that or the new "
        + "one is 'float64' (its weights are float64 words, or float32 words); fit again to change it")


def _width_check(slot: _SlotP, view: MemberMatrix, estimator: String) raises:
    """Refuse, in words, a real fitted block of the OTHER width than the state's (float32 words into a WIDE state,
    float64 words into any other): never widened or narrowed in silence. One compare an imported block."""
    if view.rows * view.cols > 0 and view.dtype == (MEMBER_F32 if slot[].wide else MEMBER_F64):
        raise Error(_width_text(estimator))


def _f64_words(view: MemberMatrix) -> List[Float64]:
    """`_f32_words` for a dense float64 view: a WIDE state's block imports (lane w972)."""
    var count = view.rows * view.cols
    var words = List[Float64](unsafe_uninit_length=count)
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=view.data), count=count)
    return words^


def _model_entry(route: DeviceRoute) -> XseqNeuralEntry:
    return XseqNeuralEntry(route.entry.call, route.entry.word)


def _operand_word(slot: _SlotP) -> Int:
    """The operand format's word of the state's NEW words (module note, THE OPERAND FORMAT'S WORD): word 21 of the
    `22 + H` form, 0 (float32) for the `21 + H` form. Two length reads, one compare and, in the new form, one word read
    (`_checked_words` held it to a whole number 0 .. OPERAND_FORMAT_LAST)."""
    if len(slot[].words) != _FIXED_WORDS + 1 + len(slot[].hidden):
        return MLP_OPERAND_F32
    return Int(slot[].words[_FIXED_WORDS])


def _words_wide(words: List[Float64], hidden_count: Int) -> Bool:
    """Whether checked NEW words name a format that is binary64 throughout (module note, A WIDE STATE): the table's
    `operand_format_wide` of word 21 of the `22 + H` form. Once a NEW, a renewal or a stateless OUTPUTS."""
    if len(words) != _FIXED_WORDS + 1 + hidden_count:
        return False
    return operand_format_wide(Int(words[_FIXED_WORDS]))


def _params_at(slot: _SlotP) -> Int:
    """The address of the state's parameter block: float32 words, or a WIDE state's float64 words."""
    if slot[].wide:
        return Int(slot[].wide_params.unsafe_ptr())
    return Int(slot[].params.unsafe_ptr())


def _params_count(slot: _SlotP) -> Int:
    """The parameters the state holds (elements, in either width)."""
    return len(slot[].wide_params) if slot[].wide else len(slot[].params)


def _real_dtype(slot: _SlotP) -> Int:
    """The dtype of the state's real blocks and float answers: MEMBER_F64 for a WIDE state, else MEMBER_F32."""
    return MEMBER_F64 if slot[].wide else MEMBER_F32


def _answer_dtype(slot: _SlotP, call: _CallP) -> Int:
    """The dtype a predicting call's float dst has: `_real_dtype`, or float32 in a hand-off slot (lane w1041)."""
    return MEMBER_F32 if call[].dst.data < 0 else _real_dtype(slot)


def _curve_min(slot: _SlotP, route: DeviceRoute, words_at: Int, count: Int) raises -> Float64:
    """The first-wins minimum of `count` curve words of the state's width: the output-helper entry's reduction for
    float32 words (as before), the same host reduction with its float64 code for a WIDE state's."""
    if slot[].wide:
        return reduce_stat(words_at, HP_F64, count, HP_MIN).f
    return xseq_run_curve_min(_output_entry(route), words_at, count)


def _model_entry_of(slot: _SlotP, route: DeviceRoute) raises -> XseqNeuralEntry:
    """The model table of a fit or a predict of this state, chosen once a public call, outside every loop: the
    route's float32 table (`_model_entry`, as before), or, for a state built with another operand format, that
    format's model table of this library's column (sequence/seam_operand_model.mojo, by the format's word; a private
    workspace per descriptor call, word 0, as the C library's float32 route gives). The request and its result words are
    the same for every form (a WIDE state's real blocks are float64 words: module note). THE FORMAT IS CHOSEN HERE AND
    NOWHERE ELSE: the entry is that format's own compiled fit, and no step, batch or element branches on it."""
    var word = _operand_word(slot)
    if word != MLP_OPERAND_F32:
        return XseqNeuralEntry(operand_format_entry_mlp_model(word), 0)
    return _model_entry(route)


def _output_entry(route: DeviceRoute) -> XseqNeuralEntry:
    return XseqNeuralEntry(route.second.call, route.second.word)


def _entropy_seed() raises -> UInt64:
    """random_state=None's seed: core/seed_none.mojo `seed_of_none`, the one meaning of a None seed (lane seeds:
    this file's own getentropy body is gone; x_cnn/cnn_member.mojo and sequence/sequence_member.mojo import this
    name)."""
    return seed_of_none(SEED_NONE_MODEL, String(""))


def _name_params(slot: _SlotP):
    """A new resident-block token for the slot's current `params`."""
    slot[].stamp += 1
    slot[].token = _TOKEN_BASE + slot[].stamp


def _drop_checkpoint(slot: _SlotP):
    """No checkpoint (FIT without MEMBER_FIT_CHECKPOINT, a release)."""
    slot[].checkpoint = False
    slot[].moments = List[Float32]()
    slot[].wide_moments = List[Float64]()
    slot[].progress = List[Int64]()
    slot[].order = List[Float32]()
    slot[].loop = List[Int64]()
    slot[].tags = List[Int]()
    slot[].optimizer = List[Float64]()
    slot[].prior_moments = 0
    slot[].prior_moments_count = 0
    slot[].prior_order = 0
    slot[].prior_order_count = 0


def _optimizer_words(words: List[Float64]) -> List[Float64]:
    """The NEW words an optimizer is made of: solver, learning_rate, learning_rate_init, beta_1, beta_2, epsilon, momentum,
    power_t, nesterovs_momentum. Once a fit."""
    return [words[2], words[3], words[4], words[5], words[6], words[7], words[8], words[9], words[12]]


def _held_out_order(route: DeviceRoute, rows: Int, n_val: Int, codes: Int, classes: Int, seed: Int) raises -> List[Float32]:
    """early_stopping's split (model_selection/holdout_split.mojo; `codes` 0: a regressor's plain draw) as the fit's float32 order
    words [training rows | held-out rows] (sequence/mlp_fit.mojo; exact below 2^24 rows, the fit's own bound).
    scikit-learn's refusals. One integer pass a fit. `codes` below 0 (lane w1108): the word of the hand-off slot they lie
    in, read there (model_selection/holdout_there.mojo: the same rows)."""
    var held = List[UInt8]()
    if codes < 0:
        held = holdout_mask_there(route, codes, rows, n_val, classes, UInt64(seed))
    else:
        held = holdout_mask(rows, n_val, codes, classes, UInt64(seed))
    if n_val < 2:
        raise Error("ValueError: The validation set is too small. Increase 'validation_fraction' or the size of your "
            + "dataset.")
    var order = List[Int32](length=rows, fill=Int32(0))
    holdout_order(held, n_val, Int(order.unsafe_ptr()))
    var words = List[Float32](length=rows, fill=Float32(0))
    for i in range(rows):  # native data loop (one cast per row, once per fit)
        words[i] = Float32(Int(order[i]))
    return words^


def _lowest_loss(slot: _SlotP, route: DeviceRoute) raises -> Float64:
    """The lowest loss of a fitted state so far (best_loss_), once a continued fit: SCALARS[2], or, for an early-stopped
    state, whose SCALARS[2] is its best validation SCORE, the minimum of its history ("the minimum loss reached by the
    solver throughout fitting"), of its last curve when it holds no history."""
    if len(slot[].val_scores) == 0:
        return slot[].scalars[2]
    if slot[].wide:
        if len(slot[].wide_history) > 0:
            return _curve_min(slot, route, Int(slot[].wide_history.unsafe_ptr()), len(slot[].wide_history))
        return _curve_min(slot, route, Int(slot[].wide_curve.unsafe_ptr()), len(slot[].wide_curve))
    if len(slot[].history) > 0:
        return _curve_min(slot, route, Int(slot[].history.unsafe_ptr()), len(slot[].history))
    return _curve_min(slot, route, Int(slot[].curve.unsafe_ptr()), len(slot[].curve))


def _warm_text(estimator: String, what: String, fitted: List[Int], given: List[Int]) -> String:
    """The refusal of a warm start whose network is not the fitted one's (refusal text only)."""
    var before = String("")
    for l in range(len(fitted)):  # small-loop(the layers, once per refusal)
        before += (", " if l > 0 else "") + String(fitted[l])
    var after = String("")
    for l in range(len(given)):  # small-loop(the layers, once per refusal)
        after += (", " if l > 0 else "") + String(given[l])
    return ("ValueError: " + estimator + " warm_start=True goes on from the fitted weights, so the features, the hidden "
        + "layers and the outputs must be the previous fit's: its " + what + " is (" + before + "), this fit's is ("
        + after + "); fit with warm_start=False to start anew")


def _train(slot: _SlotP, call: _CallP, partial: Bool) raises:
    """FIT (`partial` False) and PARTIAL_FIT (True). PARTIAL_FIT is answered
    under MEMBER_FIT_CHECKPOINT only (the public class's partial_fit, the
    door's code moved here in lane typed-core-L7 wave 4c, the same RUN calls
    in the same order): on a fitted state with a checkpoint it trains one
    more epoch from that state's parameters, moments, progress words and
    shuffle order (an IMPORT may have lent the previous moments and order);
    on an unfitted state it starts fresh with one epoch. `call.params`, when
    given at PARTIAL_FIT, are the estimator's current NEW words (its
    settings at this call, as the door read them per call)."""
    var estimator = _name(slot[].classifier)
    var route = call[].route
    var keep = (call[].flags & MEMBER_FIT_CHECKPOINT) != 0
    if partial and not keep:
        member_unsupported(estimator, MEMBER_OP_PARTIAL_FIT)
    # EARLY STOPPING (lane w698): the option words, read once per fit. The refusal is scikit-learn's own
    # (_multilayer_perceptron.py `_fit_stochastic`: "early_stopping in partial_fit doesn't make sense"); a state FITTED
    # with it keeps its checkpoint like any other, so a partial_fit after set_params(early_stopping=False) is served
    var early = history_asked(call, MLP_FIT_OPTION_EARLY)
    if early and partial:
        raise Error("ValueError: partial_fit does not support early_stopping=True")
    # WARM START (module note; lane w987): this fit goes on from the state's weights and counters
    var warm = not partial and slot[].fitted and history_asked(call, MLP_FIT_OPTION_WARM)
    var poisson = not slot[].classifier and fit_option(call, MLP_FIT_OPTION_LOSS) != 0.0
    if partial and call[].params and (call[].flags & MEMBER_FIT_OPTIONS) == 0:
        var renewed = List[Float64]()
        var hidden_now = List[Int]()
        _checked_words(call, renewed, hidden_now)
        if (renewed[0] == 1.0) != slot[].classifier:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: PARTIAL_FIT's NEW words name another MLP member kind")
        # A WIDE STATE (module note; lane w972): a fitted state continues in the width it was fitted in; an unfitted one
        # takes the renewed format's. One table read a renewal.
        var wide_now = _words_wide(renewed, len(hidden_now))
        if wide_now != slot[].wide:
            if slot[].fitted:
                raise Error(_width_text(estimator))
            slot[].wide = wide_now
        slot[].words = renewed^
        slot[].hidden = hidden_now^
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    if slot[].words[2] == Float64(MLP_SOLVER_LBFGS):
        if partial:
            # scikit-learn's `_check_solver`, its words
            raise Error("AttributeError: partial_fit is only available for stochastic optimizers. lbfgs is not stochastic.")
        var word = _operand_word(slot)
        if not lbfgs_takes_format(word):
            raise Error(lbfgs_format_refusal(estimator, word))
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var rows = seq_rows_count(call)
    var d = call[].x.cols
    # THE DOOR'S ADMISSION IN CORE (lane fam1-g): the public door's shape sentence
    # (bindings/member_mlp_boundary_door.mojo:639-640), so a C / R / Mojo caller gets the door's words; the
    # Python door checks first (same text). Was "X and y have different numbers of rows" (rows only).
    mlp_admit_fit(call[].x.rows, d, call[].y.rows, call[].y.cols)
    # SAMPLE WEIGHTS (module note): one finite float32 a row of X, checked once a fit; under a row index the fold's, taken
    # beside its targets
    var weighted = call[].weights.rows > 0
    var w_fold = List[Int32]()
    var weights_at = 0
    if weighted:
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        var given = call[].weights.rows * call[].weights.cols
        if given != call[].x.rows:
            raise Error("ValueError: sample_weight.shape == (" + String(given) + ",), expected ("
                + String(call[].x.rows) + ",)!")
        xseq_run_vector_finite(call[].weights.data, given, "sample_weight")
        if (reduce_stat(call[].weights.data, HP_F32, given, HP_MIN).f == 0.0
                and reduce_stat(call[].weights.data, HP_F32, given, HP_MAX).f == 0.0):
            # scikit-learn's `_check_sample_weight`, its words (the second pass runs for a least weight of 0 only)
            raise Error("ValueError: Sample weights must contain at least one non-zero number.")
        weights_at = call[].weights.data
        if call[].row_index.rows > 0:
            w_fold = seq_rows_target(call, MemberMatrix(call[].weights.data, given, 1), 1)
            weights_at = Int(w_fold.unsafe_ptr())
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    var o: Int
    var n_out: Int
    var out_act: Int
    var loss_code: Int
    # A LABEL INDICATOR (module note, MULTILABEL): y is the 0 / 1 float32 matrix of the labels, one logistic output each
    var multilabel = slot[].classifier and call[].y.cols > 1
    if (partial or warm) and slot[].fitted and slot[].classifier and multilabel != _multilabel(slot):
        # a fit that goes on from a fitted network keeps its kind of target. The first is scikit-learn's LabelBinarizer's
        # refusal of an indicator after labels
        if multilabel:
            raise Error("ValueError: The object was not fitted with multilabel input.")
        raise Error("ValueError: this " + estimator + " was fitted on a label indicator: y must be of shape (n_samples, "
            + String(Int(slot[].scalars[5])) + ")")
    if multilabel:
        _dense(call[].y, MEMBER_F32, "y (a label indicator)", estimator)
        o = call[].y.cols
        if call[].classes != o:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a label indicator's class count is its column count")
        n_out = 0  # the target is the matrix itself, not codes
        out_act = 1
        loss_code = 1
    elif slot[].classifier:
        _dense(call[].y, MEMBER_I32, "y (class codes)", estimator)
        var k = call[].classes
        mlp_admit_classes(k)  # the door's words (lane fam1-g; was the same sentence without "ValueError: ")
        if k == 2:
            o = 1
            n_out = 1
            out_act = 1
            loss_code = 1
        else:
            o = k
            n_out = k
            out_act = 4
            loss_code = 2
    else:
        _dense(call[].y, MEMBER_F32, "y", estimator)
        o = call[].y.cols
        n_out = 0
        # loss='poisson': the output's exponential and the Poisson loss (sequence/mlp.mojo ACT_EXP, LOSS_POISSON)
        out_act = 5 if poisson else 0
        loss_code = 3 if poisson else 0
    var sizes = xseq_run_mlp_sizes(d, slot[].hidden, o)
    var total = xseq_run_mlp_param_count(sizes)
    var activation = Int(w[unsafe_offset=1])
    var continuing = partial and slot[].fitted
    # a partial_fit goes on with the optimizer the fit made, whatever `solver` was set since, and with the activation set
    # now (scikit-learn's `_fit_stochastic`: `if not incremental or not hasattr(self, "_optimizer")`; audit w1073a: both
    # were refused)
    var solver = slot[].tags[0] if continuing and slot[].checkpoint else Int(w[unsafe_offset=2])
    var max_iter = 1 if partial else Int(w[unsafe_offset=15])
    var lbfgs = solver == MLP_SOLVER_LBFGS
    var optimizer = _optimizer_words(slot[].words)
    if continuing and len(slot[].optimizer) == _OPTIMIZER_WORDS:
        optimizer = slot[].optimizer.copy()  # the fit's own, whatever was set since (_BLOCK_OPTIMIZER's note)
    # an 'lbfgs' fit has no epochs to stop early (scikit-learn: "only effective when solver='sgd' or 'adam'") and keeps
    # no optimizer checkpoint: its fit loop's record only
    if lbfgs:
        early = False
    var asked_keep = keep
    if lbfgs:
        keep = False
    # the counters, the losses and the shuffle a warm start goes on from: the state's own checkpoint, when it holds one
    var resumed_warm = (warm and keep and slot[].checkpoint and len(slot[].progress) == MLP_PROGRESS_WORDS
                        and len(slot[].history) + len(slot[].wide_history) > 0)
    var moments_count = total * (2 if solver == 0 else 1)
    # A WIDE STATE (module note): read once a fit; every real block below is then float64 words
    var wide = slot[].wide
    # The saved shuffle order exists on a fast route with shuffling only,
    # as the door allocated it (`route.mode == 0 and shuffle`); never for a WIDE state, whose fit orders its epochs by
    # the device permutation in every build and writes no order.
    var want_order = keep and route.mode == 0 and w[unsafe_offset=13] != 0.0 and not wide
    var progress = List[Int64](length=MLP_PROGRESS_WORDS if keep else 0, fill=Int64(0))
    var progress_at = Int(progress.unsafe_ptr()) if keep else 0
    # the record in those words, one view a fit (read and written with `keep` only)
    var resumed = MutPointer[MLPProgress, MutUntrackedOrigin](unsafe_from_address=progress_at)
    var previous_moments = 0
    var previous_order = 0
    var prior_best = 0.0
    var shuffle_seed: Int
    if continuing:
        # The door's checks of a continued fit, in its order: the saved
        # state, its tags, the layer layout against X, the vector length,
        # then the counters (`check_resume`).
        if not slot[].checkpoint:
            raise Error("ValueError: this fitted MLP has no saved optimizer state; fit it again before partial_fit")
        if slot[].tags[1] != route.mode:
            raise Error("ValueError: partial_fit requires the same numerical mode")
        var held_sizes = slot[].sizes.copy()
        var first_weights: List[Int] = [held_sizes[0], held_sizes[1]]
        var first_bias: List[Int] = [held_sizes[1]]
        xseq_run_mlp_layer_check(first_weights, first_bias, d)
        if len(held_sizes) != len(sizes) or held_sizes[len(held_sizes) - 1] != o:
            raise Error("ValueError: partial_fit requires the same layer sizes and output width")
        for l in range(1, len(sizes) - 1):  # driver-loop: over hidden layer widths
            if held_sizes[l] != sizes[l]:
                raise Error("ValueError: partial_fit requires the same hidden layer sizes")
        var lent = slot[].prior_moments != 0
        var own_count = len(slot[].wide_moments) if wide else len(slot[].moments)
        var kept_count = slot[].prior_moments_count if lent else own_count
        if kept_count != moments_count or len(slot[].progress) != MLP_PROGRESS_WORDS:
            raise Error("ValueError: invalid MLP optimizer checkpoint vector length")
        var own_at = Int(slot[].wide_moments.unsafe_ptr()) if wide else Int(slot[].moments.unsafe_ptr())
        previous_moments = slot[].prior_moments if lent else own_at
        unsafe_memcpy(dest=progress.unsafe_ptr(), src=slot[].progress.unsafe_ptr(), count=MLP_PROGRESS_WORDS)
        # The counters the public fit wrote from this same checkpoint, and the
        # caller's loss history length (`call.block`), checked here, after the
        # layout and vector checks, the old door's order (audit A7, wave 5).
        # A state continued IN PLACE (the C path: the same state across partial_fit calls) holds its own history,
        # so its length is the caller's; a state the door imports per call holds none and the door hands its
        # list's length in `call.block`, as before (lane P3 M-MLPSEQ: the C path passed 0 and every continued
        # partial_fit was refused as "invalid MLP optimizer checkpoint counters"). One length read per call.
        # (lane w3-core: a state loaded from its saved checkpoint holds the fit's curve and no history: its length)
        var history_len = len(slot[].wide_history) if wide else len(slot[].history)
        var curve_len = len(slot[].wide_curve) if wide else len(slot[].curve)
        var losses = history_len if history_len > 0 else (call[].block if call[].block > 0 else curve_len)
        # (after a warm fit n_iter_ is that fit's own epochs, fewer than the checkpoint's: it is held to be one of them)
        var reported = Int(slot[].scalars[0])
        if reported >= 1 and reported < Int(resumed[].epochs):
            reported = Int(resumed[].epochs)
        resumed[].check_resume(rows, reported, Int(slot[].scalars[3]), losses)
        shuffle_seed = Int(resumed[].seed)
        if want_order:
            var lent_order = slot[].prior_order != 0
            var order_count = slot[].prior_order_count if lent_order else len(slot[].order)
            var order_at = slot[].prior_order if lent_order else Int(slot[].order.unsafe_ptr())
            if order_count == rows and order_at != 0:
                xseq_run_mlp_check_order(order_at, rows)
                previous_order = order_at
        prior_best = _lowest_loss(slot, route)
    elif warm:
        # WARM START (module note; scikit-learn's `_fit` with warm_start: its weights, t_, loss_curve_, best_loss_ and the
        # epochs without improvement go on; the optimizer is a new one). The layout is the fitted one's or the refusal.
        if len(slot[].sizes) != len(sizes) or slot[].sizes[0] != d:
            raise Error(_warm_text(estimator, "network shape", slot[].sizes, sizes))
        for l in range(1, len(sizes)):  # driver-loop: over layer widths
            if slot[].sizes[l] != sizes[l]:
                raise Error(_warm_text(estimator, "network shape", slot[].sizes, sizes))
        if resumed_warm:
            unsafe_memcpy(dest=progress.unsafe_ptr(), src=slot[].progress.unsafe_ptr(), count=MLP_PROGRESS_WORDS)
            resumed[].rate = w[unsafe_offset=4]
            resumed[].updates = 0.0
            shuffle_seed = Int(resumed[].seed)
            if want_order and len(slot[].order) == rows and not early:
                previous_order = Int(slot[].order.unsafe_ptr())
            prior_best = _lowest_loss(slot, route)
        else:
            # after an 'lbfgs' fit, or a fit that kept no checkpoint: the weights alone go on, the counters start anew
            var seed = _entropy_seed() if w[unsafe_offset=20] != 0.0 else (
                UInt64(Int(w[unsafe_offset=17])) | (UInt64(Int(w[unsafe_offset=18])) << 32))
            shuffle_seed = Int(xseq_stream_child_seed(seed, total) % UInt64(2147483647))
            if keep:
                resumed[] = MLPProgress(
                    0, 0, 0, Int64(shuffle_seed), UInt64(shuffle_seed), 0, 0, 0, 0)
    else:
        slot[].params = List[Float32](length=total, fill=0.0)
        # The estimator's seeded stream: Glorot-uniform per layer straight
        # into the flat block the fit trains, then one derived seed for the
        # shuffle.
        var seed: UInt64
        if w[unsafe_offset=20] != 0.0:
            # random_state=None: the model group's fixed None seed
            # (core/seed_none.mojo; Andrew, 2026-12-08), the same every fit.
            seed = _entropy_seed()
        else:
            seed = UInt64(Int(w[unsafe_offset=17])) | (UInt64(Int(w[unsafe_offset=18])) << 32)
        var offset = xseq_run_mlp_glorot(_output_entry(route), Int(slot[].params.unsafe_ptr()), sizes, w[unsafe_offset=1] == 1.0,
            seed, 0)
        if wide:
            # A WIDE STATE starts from the same float32 draws, each widened exactly, once (module note), and holds
            # no float32 block
            slot[].wide_params = List[Float64](length=total, fill=0.0)
            f64_words_widen(Int(slot[].wide_params.unsafe_ptr()), Int(slot[].params.unsafe_ptr()), total)
            slot[].params = List[Float32]()
        shuffle_seed = Int(xseq_stream_child_seed(seed, offset) % UInt64(2147483647))
        if keep:
            resumed[] = MLPProgress(
                0, 0, 0, Int64(shuffle_seed), UInt64(shuffle_seed), 0, 0, 0, 0)
    slot[].fitted = False
    slot[].token = 0
    var base = _params_at(slot)
    # this call's curve and next moments: float32 words, or a WIDE state's float64 words (the other pair stays empty);
    # the fit is handed their addresses and writes words of the state's width
    var curve = List[Float32](length=0 if wide else max_iter, fill=0.0)
    var moments = List[Float32](length=moments_count if (keep and not wide) else 0, fill=0.0)
    var wide_curve = List[Float64](length=max_iter if wide else 0, fill=0.0)
    var wide_moments = List[Float64](length=moments_count if (keep and wide) else 0, fill=0.0)
    var curve_at = Int(wide_curve.unsafe_ptr()) if wide else Int(curve.unsafe_ptr())
    var moments_at = Int(wide_moments.unsafe_ptr()) if wide else Int(moments.unsafe_ptr())
    var loop = fit_loop_words() if asked_keep else List[Int64]()
    var n_val = holdout_count(fit_option(call, MLP_FIT_OPTION_VAL_FRACTION), rows) if early else 0
    var trained = max(rows - n_val, 1)  # the rows an epoch visits (an empty training part is refused below)
    var order = List[Float32](length=trained if want_order else 0, fill=0.0)
    var scores = List[Float64](length=max_iter if early else 0, fill=0.0)
    # an early-stopping warm start goes on from the scores so far: the best of them is handed in the first score's word
    # (sequence/mlp_fit.mojo `mlp_fit_step`, A CONTINUED FIT), and validation_scores_ is all of them
    var scores_before = List[Float64]()
    var best_before = -inf[DType.float64]()
    if early and resumed_warm and len(slot[].val_scores) > 0:
        best_before = slot[].scalars[2]
        scores_before = slot[].val_scores.copy()
    if early:
        scores[0] = best_before
    var samples_before = slot[].scalars[3] if warm else 0.0  # t_ goes on in a warm start
    var batch = min(200, trained) if w[unsafe_offset=14] == 0.0 else max(1, min(Int(w[unsafe_offset=14]), trained))
    var request = XseqMlpFitRequest(rows, d, o, activation, out_act, loss_code, solver, Int(optimizer[1]),
        optimizer[8] != 0.0, batch, max_iter, w[unsafe_offset=13] != 0.0, shuffle_seed, Int(w[unsafe_offset=16]), slot[].hidden.copy(), n_out)
    var floats: List[Float64] = [optimizer[2], optimizer[3], optimizer[4], optimizer[5], optimizer[6], optimizer[7], w[unsafe_offset=10], w[unsafe_offset=11]]
    # THE RESIDENT ROUTE (core/seq_member_rows.mojo): X in the scope's store
    # and the fold taken on the device, or the fold gathered on the host.
    # the model table of this fit (lanes w951, w970): the route's float32 one, or the state's operand format's; chosen
    # here, once, before the rows are opened (a refusal of the choice leaves nothing to close)
    var model = _model_entry_of(slot, route)
    var held = seq_rows_open(call, call[].y.cols, estimator)
    var n_iter = 0
    try:
        if early:
            # (stratified by class; a label indicator's rows are drawn plainly, as scikit-learn's)
            # (codes in a hand-off slot: by its own word, `held.y` is the model table's copy)
            var codes_at = call[].y.data if held.y_taken >= 0 else held.y
            var words = _held_out_order(route, rows, n_val, codes_at if (slot[].classifier and not multilabel) else 0,
                call[].classes, shuffle_seed)
            n_iter = xseq_run_mlp_fit(model, request, floats, held.x, held.y, base,
                curve_at, Int(loop.unsafe_ptr()) if keep else 0, progress_at, 0,
                moments_at if keep else 0, 0, Int(order.unsafe_ptr()) if want_order else 0,
                n_val=n_val, val_order=Int(words.unsafe_ptr()), val_scores=Int(scores.unsafe_ptr()), weights=weights_at)
            _ = len(words)  # the order words live past the run
        elif lbfgs:
            var cap = Int(fit_option(call, MLP_FIT_OPTION_MAX_FUN))
            n_iter = xseq_run_mlp_fit(model, request, floats, held.x, held.y, base,
                curve_at, Int(loop.unsafe_ptr()) if asked_keep else 0, weights=weights_at,
                max_fun=cap if cap > 0 else MLP_MAX_FUN_DEFAULT)
        elif keep:
            n_iter = xseq_run_mlp_fit(model, request, floats, held.x, held.y, base,
                curve_at, Int(loop.unsafe_ptr()), progress_at, previous_moments,
                moments_at, previous_order, Int(order.unsafe_ptr()) if want_order else 0, weights=weights_at)
        else:
            n_iter = xseq_run_mlp_fit(model, request, floats, held.x, held.y, base,
                curve_at, weights=weights_at)
    finally:
        seq_rows_close(call, held)
    _ = held^  # the gathered words live past the run
    _ = len(w_fold)  # and the fold's weights
    if n_iter == 0 and not lbfgs:
        raise Error("IndexError: list index out of range")
    # the losses this call wrote: one an epoch or iteration; the start's own when 'lbfgs' took no step from it
    var written = max(n_iter, 1)
    var best: Float64
    if early:
        # SCALARS[2] of an early-stopped state is its best validation score (best_loss_ is None, as scikit-learn's)
        best = best_before
        scores.resize(n_iter, 0.0)
        for i in range(n_iter):  # small-loop(the epochs run, once per fit)
            if scores[i] > best:
                best = scores[i]
        if len(scores_before) > 0:
            scores_before.extend(scores.copy())
            swap(scores, scores_before)
    else:
        best = _curve_min(slot, route, curve_at, written)
    slot[].val_scores = scores^
    if continuing or (resumed_warm and not early):
        best = best if best < prior_best else prior_best
    slot[].scalars = List[Float64](length=_SCALAR_WORDS, fill=0.0)
    if wide:
        wide_curve.resize(written, 0.0)
        slot[].scalars[1] = wide_curve[written - 1]
    else:
        curve.resize(written, 0.0)
        slot[].scalars[1] = Float64(curve[written - 1])
    slot[].scalars[2] = best
    slot[].scalars[4] = Float64(out_act)
    slot[].scalars[5] = Float64(o)
    slot[].scalars[6] = Float64(call[].classes if slot[].classifier else 0)
    slot[].scalars[7] = Float64(d)
    slot[].scalars[8] = Float64(len(sizes) - 1)
    # `loss_curve_` (block `_BLOCK_HISTORY`): a continued call appends its loss to the state's own history, any other
    # fit starts it from this call's curve (one copy of n_iter words per fit; one word per continued call). A state
    # continued WITHOUT its own history (the door's per-call import, whose list is the history: `call.block`) keeps
    # none (lane AUDIT-P3-M-MLPSEQ: it started a one-word history beside counters of n epochs, which the next
    # continued call's counters check would refuse; the export of block +9 falls back to this call's curve).
    # A warm start that goes on from the state's counters appends its epochs' losses the same way (scikit-learn's
    # loss_curve_ does).
    var appending = continuing or resumed_warm
    if wide:
        if appending and len(slot[].wide_history) > 0:
            for i in range(written):  # small-loop(this call's epochs: one for a partial_fit)
                slot[].wide_history.append(wide_curve[i])
        elif not continuing:
            slot[].wide_history = wide_curve.copy()
    elif appending and len(slot[].history) > 0:
        for i in range(written):  # small-loop(this call's epochs: one for a partial_fit)
            slot[].history.append(curve[i])
    elif not continuing:
        slot[].history = curve.copy()
    if keep:
        # n_iter_ and t_ are the checkpoint's counters, as the door wrote
        # them; the curve block holds this call's losses (the caller appends
        # a continued call's loss to its history).
        # (a warm start's n_iter_ is this fit's own epochs, scikit-learn's rule; t_ and the losses are every fit's)
        slot[].scalars[0] = Float64(n_iter) if warm else Float64(Int(resumed[].epochs))
        slot[].scalars[3] = Float64(Int(resumed[].samples))
        slot[].moments = moments^
        slot[].wide_moments = wide_moments^
        slot[].progress = progress^
        slot[].order = order^
        slot[].loop = loop^
        slot[].tags = [solver, route.mode]
        slot[].optimizer = optimizer^
        slot[].prior_moments = 0
        slot[].prior_moments_count = 0
        slot[].prior_order = 0
        slot[].prior_order_count = 0
        slot[].checkpoint = True
    else:
        slot[].scalars[0] = Float64(n_iter)
        # (an 'lbfgs' fit visits no epoch's samples: scikit-learn's t_ stays where it was)
        slot[].scalars[3] = samples_before + (0.0 if lbfgs else Float64(n_iter * (rows - n_val)))
        _drop_checkpoint(slot)
        if asked_keep:
            slot[].loop = loop.copy()  # fit_loop_ of an 'lbfgs' fit
    slot[].curve = curve^
    slot[].wide_curve = wide_curve^
    slot[].widths = List[Float64](length=len(sizes), fill=0.0)
    for l in range(len(sizes)):  # driver-loop: over network layers
        slot[].widths[l] = Float64(sizes[l])
    slot[].sizes = sizes^
    _name_params(slot)
    slot[].fitted = True


def _multilabel(slot: _SlotP) -> Bool:
    """Whether a fitted classifier's network ends in one logistic output a label (module note, MULTILABEL): SCALARS[4]
    logistic with SCALARS[5] > 1, which no fit on class codes makes. Three reads a public call."""
    return (slot[].classifier and len(slot[].scalars) == _SCALAR_WORDS and slot[].scalars[4] == 1.0
            and slot[].scalars[5] > 1.0)


def _require_fitted(slot: _SlotP, estimator: String) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: This " + estimator + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")


def _forward(slot: _SlotP, call: _CallP, proba2: Bool, width: Int, dst: Int, estimator: String) raises:
    """MLP_PREDICT of x into `dst` (rows x width words of the state's width: float32, or a WIDE state's float64), after
    checking the fitted state. A negative `dst` names a slot of the hand-off store (lane w1041): float32 words, a
    WIDE state's rounded once on the device (sequence/mlp_fit.mojo `mlp_predict_step`)."""
    _dense(call[].x, MEMBER_F32, "X", estimator)
    var features = Int(slot[].scalars[7])
    if call[].x.cols != features:
        raise Error("X has " + String(call[].x.cols) + " features, the model was fitted on " + String(features))
    var hidden = List[Int]()
    for l in range(1, len(slot[].sizes) - 1):  # driver-loop: over hidden layer widths
        hidden.append(slot[].sizes[l])
    var w = _F64P(unsafe_from_address=Int(slot[].words.unsafe_ptr()))
    # The fitted block is named (owner = this slot, token = its params): a
    # GPU route keeps it resident across calls, uploading it on the first
    # predict only, as the estimator's own predict door does; a host
    # executor ignores the three words.
    slot[].named = True
    # the model table of this predict (lanes w951, w970): the route's float32 one, or the state's operand format's
    var model = _model_entry_of(slot, call[].route)
    var held = seq_rows_open(call, 0, estimator)
    # the fitted block's size in float32 words, the resident store's unit: twice the parameters for a WIDE state's
    # 64-bit words (its device copy is then the 64-bit block, read in place by the binary64 form)
    var block_words = len(slot[].wide_params) * 2 if slot[].wide else len(slot[].params)
    var request = XseqMlpPredictRequest(held.n, features, Int(slot[].scalars[5]), Int(w[unsafe_offset=1]),
        Int(slot[].scalars[4]), hidden^, proba2, width, block_words, Int(slot), slot[].token)
    try:
        xseq_run_mlp_predict(model, request, held.x, _params_at(slot), dst)
    finally:
        seq_rows_close(call, held)
    _ = held^  # the gathered words live past the run


def _predict(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot[].classifier)
    _require_fitted(slot, estimator)
    var rows = seq_rows_count(call)
    var outputs = Int(slot[].scalars[5])
    if not slot[].classifier:
        # (a WIDE state answers float64 rows: module note; OUTPUTS said so)
        _dense(call[].dst, _answer_dtype(slot, call), "the prediction buffer", estimator)
        if call[].dst.rows != rows or call[].dst.cols != outputs:
            raise Error("ValueError: the prediction buffer holds one row of outputs per row of X")
        _forward(slot, call, False, outputs, call[].dst.data, estimator)
        return
    # An int64 code buffer (the public door's, wave 4c) takes the codes
    # straight from the threshold / argmax, as the door's own predict did;
    # an int32 one gets them narrowed.
    var wide = call[].dst.dtype == MEMBER_I64
    _dense(call[].dst, MEMBER_I64 if wide else MEMBER_I32, "the class-code buffer", estimator)
    # MULTILABEL (module note): a 0 / 1 word a label, each by the one-output network's own threshold p > 0.5
    var multilabel = _multilabel(slot)
    var cells = rows * outputs if multilabel else rows
    if call[].dst.rows != rows or call[].dst.cols != (outputs if multilabel else 1):
        raise Error("ValueError: the class-code buffer holds one code per row of X, or one word per label of a "
            + "multilabel model")
    var codes = List[Int64](length=0 if wide else cells, fill=0)
    var codes_at = call[].dst.data if wide else Int(codes.unsafe_ptr())
    # the probabilities in the state's width: float32 words, or a WIDE state's float64 words (the other list empty)
    var scores = List[Float32](length=0 if slot[].wide else rows * max(outputs, 1), fill=0.0)
    var wide_scores = List[Float64](length=rows * max(outputs, 1) if slot[].wide else 0, fill=0.0)
    if slot[].wide:
        # A WIDE STATE (module note): the class is decided on the float64 probabilities, by the host bodies the
        # float32 path's output-helper entry runs (core/hotpath_impl_rows.mojo `threshold_labels_i64`: p > 0.5, a NaN
        # takes class 0; core/host_helpers_impl.mojo `argmax_rows_f64`: the first largest), with their float64 code
        _forward(slot, call, False, outputs, Int(wide_scores.unsafe_ptr()), estimator)
        if outputs == 1 or multilabel:
            _ = threshold_labels_i64(Int(wide_scores.unsafe_ptr()), HP_F64, cells, 0.5, True, 0, 1, codes_at)
        else:
            argmax_rows_f64(_F64P(unsafe_from_address=Int(wide_scores.unsafe_ptr())), rows, outputs,
                _I64P(unsafe_from_address=codes_at))
    else:
        _forward(slot, call, False, outputs, Int(scores.unsafe_ptr()), estimator)
        if outputs == 1 or multilabel:
            # p > 0.5 per row, or per label (NaN takes class 0), as the estimator's own predict
            xseq_run_threshold(_output_entry(call[].route), Int(scores.unsafe_ptr()), codes_at, cells)
        else:
            xseq_run_argmax(_output_entry(call[].route), Int(scores.unsafe_ptr()), codes_at, rows, outputs)
    if not wide:
        # Narrowed across the host pool (lane fx-audit, audit-neural finding 1).
        host_narrow_codes_i32(Int(codes.unsafe_ptr()), call[].dst.data, cells)
    _ = scores^
    _ = wide_scores^
    _ = codes^


def _proba(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot[].classifier)
    _require_fitted(slot, estimator)
    if not slot[].classifier:
        # The regressor's raw forward, as the old public door's
        # `mlp_predict_proba` op computed it for any MLP (the class itself
        # publishes no predict_proba): two columns [1 - p, p] for one
        # output, else one column per output.
        var n_outputs = Int(slot[].scalars[5])
        var width = 2 if n_outputs == 1 else n_outputs
        _dense(call[].dst, _answer_dtype(slot, call), "the probability buffer", estimator)
        if call[].dst.rows != seq_rows_count(call) or call[].dst.cols != width:
            raise Error("ValueError: the probability buffer holds one row of outputs per row of X")
        _forward(slot, call, n_outputs == 1, width, call[].dst.data, estimator)
        return
    var classes = Int(slot[].scalars[6])
    # (a WIDE state answers float64 probabilities: module note; OUTPUTS said so)
    _dense(call[].dst, _answer_dtype(slot, call), "the probability buffer", estimator)
    if call[].dst.rows != seq_rows_count(call) or call[].dst.cols != classes:
        raise Error("ValueError: the probability buffer holds one row of class probabilities per row of X")
    # A one-output net writes the two-column probability [1 - p, p].
    var outputs = Int(slot[].scalars[5])
    _forward(slot, call, outputs == 1, classes, call[].dst.data, estimator)
    var is_query = (call[].flags & MEMBER_FAMILY_QUERY) != 0
    if is_query and call[].block == MLP_QUERY_LOG_PROBA:
        if slot[].wide:
            # the log of the float64 probabilities, in float64 (core/log_words.mojo: the one body of every log block)
            log_words64(call[].dst.data, call[].dst.rows * classes)
        else:
            log_words32_wide(call[].dst.data, call[].dst.rows * classes)


def _score(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot[].classifier)
    if slot[].classifier:
        raise Error("NotImplementedError: mojolearn: the MLPClassifier member publishes no score; the caller "
            + "predicts and runs its own accuracy")
    _require_fitted(slot, estimator)
    _dense(call[].y, MEMBER_F32, "y", estimator)
    var rows = seq_rows_count(call)
    var outputs = Int(slot[].scalars[5])  # (fitted: `_require_fitted` above)
    if call[].y.cols != 1 or outputs != 1:
        raise Error("NotImplementedError: mojolearn: the MLPRegressor member scores one output column; the caller "
            + "predicts and runs its own multi-output R^2")
    if call[].y.rows != call[].x.rows:
        raise Error("ValueError: mojolearn metrics: y_true has " + String(call[].y.rows) + " entries and y_pred has "
            + String(call[].x.rows) + "; they must be the same length")
    # Under a row index the fold's targets (host row tasks), else y itself.
    var indexed = call[].row_index.rows > 0
    var y_fold = seq_rows_target(call, call[].y, 1)
    var y_at = Int(y_fold.unsafe_ptr()) if indexed else call[].y.data
    # A WIDE STATE (module note) hands its float64 predictions as they are, another its float32 ones
    var wide = slot[].wide
    var prediction = List[Float32](length=0 if wide else rows, fill=0.0)
    var exact = List[Float64](length=rows if wide else 0, fill=0.0)
    var pred_at = Int(exact.unsafe_ptr()) if wide else Int(prediction.unsafe_ptr())
    _forward(slot, call, False, 1, pred_at, estimator)
    xseq_run_vector_finite(y_at, rows, "y_true")
    if wide:
        if not host_all_finite_f64(exact.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), rows):
            raise Error("ValueError: mojolearn metrics: y_pred contains NaN or infinity; remove or replace the "
                + "non-finite values first")
    else:
        xseq_run_vector_finite(pred_at, rows, "y_pred")
    if call[].weights.rows > 0:
        _dense(call[].weights, MEMBER_F32, "sample_weight", estimator)
        var w_fold = seq_rows_target(call, call[].weights, 1)
        var w_at = Int(w_fold.unsafe_ptr()) if indexed else call[].weights.data
        var shape: List[Int] = [rows if indexed else call[].weights.rows * call[].weights.cols]
        xseq_run_weights_check(shape, rows, w_at)
        call[].value = seam_score_r2_weighted(y_at, pred_at, rows, 1, w_at, wide)
        _ = len(w_fold)  # the fold's weights live past the call
    else:
        call[].value = seam_score_r2_weighted(y_at, pred_at, rows, 1, 0, wide)
    _ = prediction^
    _ = exact^
    _ = len(y_fold)  # the fold's targets live past the calls


def _export(slot: _SlotP, call: _CallP) raises:
    """A view of one fitted block. The slot owns the words; they stay valid
    until this state's next fit, import or free."""
    if not slot[].fitted:
        raise Error("NotFittedError: This " + _name(slot[].classifier) + " instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    var block = call[].block
    # lane w3-core (Python test_a_pickled_one_epoch_mlp_resumes_to_the_two_epoch_fit): a state holding its own
    # optimizer checkpoint (not one lent for the next PARTIAL_FIT) saves it too: by index 4 the progress words, 5 the
    # moments, 6 the shuffle order, 7 the optimizer's settings (progress first: its import resets the others), so a saved MLP resumes
    # partial_fit as the original does (it was refused 'no saved optimizer state' after a load)
    var owns_checkpoint = slot[].checkpoint and slot[].prior_moments == 0 and slot[].prior_order == 0
    # an early-stopped state (lane w698) saves its validation scores as the walk's last block
    var early = len(slot[].val_scores) > 0
    var by_index = (8 if owns_checkpoint else 4) + (1 if early else 0)
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= by_index:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member has " + String(by_index) + " fitted blocks")
        if early and block == by_index - 1:
            block = _BLOCK_VAL_SCORES
        elif block >= 4:
            block = _BLOCK_PROGRESS if block == 4 else (_BLOCK_MOMENTS if block == 5 else (
                _BLOCK_ORDER if block == 6 else _BLOCK_OPTIMIZER))
        else:
            # (lane w3-audit: with its checkpoint, index 3 is `loss_curve_`'s whole history, which the checkpoint's
            # counters count; the curve holds only the LAST call's losses after a continued partial_fit, so a state
            # saved after two partial_fits and loaded was refused 'invalid MLP optimizer checkpoint counters')
            block = MEMBER_BLOCK_SCALARS if block == 0 else (
                _BLOCK_PARAMS if block == 1 else (_BLOCK_SIZES if block == 2 else (
                    _BLOCK_HISTORY if owns_checkpoint else _BLOCK_CURVE)))
    if block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, len(slot[].scalars), MEMBER_F64)
    elif block == _BLOCK_PARAMS:
        # (a WIDE state's real blocks are float64 words, exported as MEMBER_F64: module note, A WIDE STATE)
        call[].dst = MemberMatrix(_params_at(slot), 1, _params_count(slot), _real_dtype(slot))
    elif block == _BLOCK_SIZES:
        call[].dst = MemberMatrix(Int(slot[].widths.unsafe_ptr()), 1, len(slot[].widths), MEMBER_F64)
    elif block == _BLOCK_CURVE:
        if slot[].wide:
            call[].dst = MemberMatrix(Int(slot[].wide_curve.unsafe_ptr()), 1, len(slot[].wide_curve), MEMBER_F64)
        else:
            call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, len(slot[].curve))
    elif block == _BLOCK_LOOP_MS:
        # `fit_loop_` (lane cfix-g): the pair the Python door packs from the
        # record words, as float64 words the state owns until its next export.
        slot[].loop_ms = fit_loop_ms_words(slot[].loop)
        if len(slot[].loop_ms) == 0:
            raise Error("AttributeError: this " + _name(slot[].classifier)
                + " state has no fit loop record (an imported state; fit it to record one)")
        call[].dst = MemberMatrix(Int(slot[].loop_ms.unsafe_ptr()), 1, len(slot[].loop_ms), MEMBER_F64)
    elif block == _BLOCK_OUT_ACT:
        # `out_activation_`'s code (SCALARS[4]), a 1 x 1 view (the schema's text_codes print its name)
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 4 * size_of[Float64](), 1, 1, MEMBER_F64)
    elif block == _BLOCK_HISTORY:
        # `loss_curve_`: the state's own history, or this fit's curve for a state imported without one
        if slot[].wide:
            if len(slot[].wide_history) > 0:
                call[].dst = MemberMatrix(Int(slot[].wide_history.unsafe_ptr()), 1, len(slot[].wide_history),
                    MEMBER_F64)
            else:
                call[].dst = MemberMatrix(Int(slot[].wide_curve.unsafe_ptr()), 1, len(slot[].wide_curve), MEMBER_F64)
        elif len(slot[].history) > 0:
            call[].dst = MemberMatrix(Int(slot[].history.unsafe_ptr()), 1, len(slot[].history))
        else:
            call[].dst = MemberMatrix(Int(slot[].curve.unsafe_ptr()), 1, len(slot[].curve))
    elif block == _BLOCK_VAL_SCORES:
        # rows 0 (None) for a fit that held out no rows
        call[].dst = MemberMatrix(Int(slot[].val_scores.unsafe_ptr()), 1 if early else 0, max(len(slot[].val_scores), 1),
            MEMBER_F64)
    elif block == _BLOCK_BEST_SCORE or block == _BLOCK_BEST_LOSS:
        # SCALARS[2]: an early-stopped fit's best validation score, any other fit's best loss; the other one is None
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()) + 2 * size_of[Float64](),
            1 if (block == _BLOCK_BEST_SCORE) == early else 0, 1, MEMBER_F64)
    elif block >= _BLOCK_LAYERS and block < _BLOCK_LAYERS + 2 * (len(slot[].sizes) - 1):
        # `coefs_[l]` / `intercepts_[l]`: views into the flat parameter block (w then b of each layer)
        var item = block - _BLOCK_LAYERS
        var layer = item // 2
        var offset = 0
        for l in range(layer):  # driver-loop: over network layers before this one
            offset += slot[].sizes[l] * slot[].sizes[l + 1] + slot[].sizes[l + 1]
        var n_in = slot[].sizes[layer]
        var n_out = slot[].sizes[layer + 1]
        var base = _params_at(slot)
        # the bytes of a parameter and the views' dtype: 4 and float32, or a WIDE state's 8 and float64
        var width = 8 if slot[].wide else 4
        if item % 2 == 0:
            call[].dst = MemberMatrix(base + width * offset, n_in, n_out, _real_dtype(slot))
        else:
            call[].dst = MemberMatrix(base + width * (offset + n_in * n_out), 1, n_out, _real_dtype(slot))
    elif block == _BLOCK_OPTIMIZER:
        # rows 0: a state with no checkpoint, or one lent for the next PARTIAL_FIT
        call[].dst = MemberMatrix(Int(slot[].optimizer.unsafe_ptr()), 1 if len(slot[].optimizer) > 0 else 0,
            max(len(slot[].optimizer), 1), MEMBER_F64)
    elif block == _BLOCK_MOMENTS or block == _BLOCK_PROGRESS or block == _BLOCK_ORDER or block == _BLOCK_LOOP:
        if not slot[].checkpoint:
            raise Error("ValueError: this fitted MLP has no saved optimizer state; fit it again before partial_fit")
        if slot[].prior_moments != 0 or slot[].prior_order != 0:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an imported MLP checkpoint is lent until the next PARTIAL_FIT")
        if block == _BLOCK_MOMENTS:
            if slot[].wide:
                call[].dst = MemberMatrix(Int(slot[].wide_moments.unsafe_ptr()), 1, len(slot[].wide_moments),
                    MEMBER_F64)
            else:
                call[].dst = MemberMatrix(Int(slot[].moments.unsafe_ptr()), 1, len(slot[].moments))
        elif block == _BLOCK_PROGRESS:
            call[].dst = MemberMatrix(Int(slot[].progress.unsafe_ptr()), 1, len(slot[].progress), MEMBER_I64)
        elif block == _BLOCK_ORDER:
            # rows 0: the fit saved no shuffle order
            call[].dst = MemberMatrix(Int(slot[].order.unsafe_ptr()), 1 if len(slot[].order) > 0 else 0,
                len(slot[].order))
        else:
            call[].dst = MemberMatrix(Int(slot[].loop.unsafe_ptr()), 1, len(slot[].loop), MEMBER_I64)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member has no fitted block " + String(block))
    call[].block = block
    call[].out_cols = by_index


def _import(slot: _SlotP, call: _CallP) raises:
    """Copy one fitted block in; MEMBER_IMPORT_DONE completes the state."""
    var estimator = _name(slot[].classifier)
    var block = call[].block
    if block == _BLOCK_PARAMS or block == _BLOCK_CURVE or block == _BLOCK_HISTORY or block == _BLOCK_MOMENTS:
        # a real block of the other width than the state's (a fit carried into another operand_format's state by
        # set_params, a float32 file's block into a 'float64' model) is refused in words, never converted in silence
        _width_check(slot, call[].x, estimator)
    if slot[].wide and (block == _BLOCK_PARAMS or block == _BLOCK_CURVE or block == _BLOCK_HISTORY):
        # A WIDE STATE (module note): its real blocks are float64 words, as it exports them
        var count = call[].x.rows * call[].x.cols
        if count > 0 or block == _BLOCK_PARAMS:
            _dense(call[].x, MEMBER_F64, "a fitted block of a float64 model", estimator)
        var words = _f64_words(call[].x)
        if block == _BLOCK_PARAMS:
            slot[].fitted = False
            slot[].token = 0
            slot[].wide_params = words^
            slot[].wide_history = List[Float64]()
            slot[].val_scores = List[Float64]()
        elif block == _BLOCK_CURVE:
            slot[].fitted = False
            slot[].wide_curve = words^
        else:
            slot[].wide_history = words^
    elif block == _BLOCK_PARAMS or block == _BLOCK_CURVE:
        var count = call[].x.rows * call[].x.cols
        # an empty curve (a state holding none) exports 1 x 0: its SAVE walk carries it so (lane SFIX-RESTORE)
        if count > 0 or block == _BLOCK_PARAMS:
            _dense(call[].x, MEMBER_F32, "a fitted block", estimator)
        var words = _f32_words(call[].x)
        slot[].fitted = False
        if block == _BLOCK_PARAMS:
            slot[].token = 0
            slot[].params = words^
            slot[].history = List[Float32]()  # a new parameter block: its history is the caller's (block +9) or none
            slot[].val_scores = List[Float64]()  # and its validation scores (block +10)
        else:
            slot[].curve = words^
    elif block == _BLOCK_HISTORY:
        # `loss_curve_` saved with the state (lane P3 M-MLPSEQ): a loaded state continues partial_fit with its
        # counters check against this history (import it after the parameter block, which clears it)
        if call[].x.rows * call[].x.cols > 0:
            _dense(call[].x, MEMBER_F32, "the loss history block", estimator)
        slot[].history = _f32_words(call[].x)
    elif block == _BLOCK_VAL_SCORES:
        # an early-stopped state's scores (lane w698), after its parameter block, which clears them
        var count = call[].x.rows * call[].x.cols
        slot[].val_scores = List[Float64](length=count, fill=0.0)
        if count > 0:
            _dense(call[].x, MEMBER_F64, "the validation scores block", estimator)
            unsafe_memcpy(dest=slot[].val_scores.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
    elif block == MEMBER_BLOCK_SCALARS or block == _BLOCK_SIZES:
        _dense(call[].x, MEMBER_F64, "a fitted block", estimator)
        var count = call[].x.rows * call[].x.cols
        if block == MEMBER_BLOCK_SCALARS and count != _SCALAR_WORDS and count != _SCALAR_WORDS_DOOR:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: the MLP scalars block is eight (or nine) host float64 words")
        var words = List[Float64](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        if block == MEMBER_BLOCK_SCALARS:
            if count == _SCALAR_WORDS_DOOR:
                words.append(0.0)  # [8], the weight-layer count: written from the widths at MEMBER_IMPORT_DONE
            slot[].scalars = words^
        else:
            slot[].widths = words^
    elif (block == _BLOCK_MOMENTS or block == _BLOCK_ORDER) and (call[].flags & MEMBER_FIT_CHECKPOINT) == 0:
        # lane w3-core: a SAVED checkpoint (the state's own, written by the save walk after its progress block) is
        # copied into the slot, so a loaded state resumes partial_fit from it; its progress block came first
        if not slot[].checkpoint:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP checkpoint's moments / order are imported after its progress block")
        # (a WIDE state's moments are float64 words; a shuffle order is float32 row numbers in every state)
        var moments_wide = slot[].wide and block == _BLOCK_MOMENTS
        if call[].x.rows * call[].x.cols > 0:
            _dense(call[].x, MEMBER_F64 if moments_wide else MEMBER_F32, "a checkpoint block", estimator)
        if moments_wide:
            slot[].wide_moments = _f64_words(call[].x)
        elif block == _BLOCK_MOMENTS:
            slot[].moments = _f32_words(call[].x)
        else:
            slot[].order = _f32_words(call[].x)
    elif block == _BLOCK_MOMENTS or block == _BLOCK_ORDER:
        # LENT, not copied (MEMBER_FIT_CHECKPOINT): the previous moments or
        # shuffle order, read in place by the next PARTIAL_FIT only (the
        # caller pins them through it), as the door read the checkpoint.
        _dense(call[].x, MEMBER_F64 if (slot[].wide and block == _BLOCK_MOMENTS) else MEMBER_F32, "a checkpoint block",
            estimator)
        if block == _BLOCK_MOMENTS:
            slot[].prior_moments = call[].x.data
            slot[].prior_moments_count = call[].x.rows * call[].x.cols
        else:
            slot[].prior_order = call[].x.data
            slot[].prior_order_count = call[].x.rows * call[].x.cols
    elif block == _BLOCK_PROGRESS:
        # Copied (nine words). The caller checked the checkpoint's tags
        # against the estimator's settings and this route, as the door did; a saved state's own progress block
        # (lane w3-core: the save walk's index 4) is imported the same way, without the flag
        _dense(call[].x, MEMBER_I64, "the progress block", estimator)
        if call[].x.rows * call[].x.cols != MLP_PROGRESS_WORDS:
            raise Error("ValueError: invalid MLP optimizer checkpoint vector length")
        slot[].progress = List[Int64](length=MLP_PROGRESS_WORDS, fill=Int64(0))
        unsafe_memcpy(dest=slot[].progress.unsafe_ptr(), src=_I64P(unsafe_from_address=call[].x.data),
            count=MLP_PROGRESS_WORDS)
        slot[].moments = List[Float32]()
        slot[].wide_moments = List[Float64]()
        slot[].order = List[Float32]()
        slot[].loop = List[Int64]()
        slot[].tags = [Int(slot[].words[2]), call[].route.mode]
        slot[].optimizer = List[Float64]()
        slot[].checkpoint = True
    elif block == _BLOCK_OPTIMIZER:
        # after the progress block. A set_params carries the fit into a state whose words name the settings of now: the
        # optimizer, its solver included, stays the fit's
        if not slot[].checkpoint:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP checkpoint's optimizer settings are imported after its progress block")
        if call[].x.rows * call[].x.cols > 0:
            _dense(call[].x, MEMBER_F64, "a checkpoint block", estimator)
            slot[].optimizer = _f64_words(call[].x)
            if len(slot[].optimizer) != _OPTIMIZER_WORDS:
                raise Error("ValueError: invalid MLP optimizer checkpoint vector length")
            slot[].tags[0] = Int(slot[].optimizer[0])
    elif block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member has no fitted block " + String(block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].scalars) != _SCALAR_WORDS or len(slot[].widths) < 2 or _params_count(slot) == 0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MLP state needs its scalars, parameter and layer-width blocks")
    var sizes = List[Int]()
    for l in range(len(slot[].widths)):  # driver-loop: over network layers
        var width = Int(slot[].widths[l])
        if width < 1:
            raise Error("ValueError: MLP fitted parameter shapes do not match the layer layout")
        sizes.append(width)
    if (xseq_run_mlp_param_count(sizes) != _params_count(slot) or sizes[0] != Int(slot[].scalars[7])
            or sizes[len(sizes) - 1] != Int(slot[].scalars[5])):
        raise Error("ValueError: MLP fitted parameter shapes do not match the layer layout")
    if slot[].classifier:
        if call[].classes != 0:
            slot[].scalars[6] = Float64(call[].classes)
        if Int(slot[].scalars[6]) < 2:
            raise Error("ValueError: mojolearn core C API: mojolearn_member_*: a fitted MLPClassifier state needs its class count")
    slot[].scalars[8] = Float64(len(sizes) - 1)
    slot[].sizes = sizes^
    _name_params(slot)
    slot[].fitted = True


def _outputs(call: _CallP) raises:
    """OUTPUTS with or without a state (item 10): the classifier's predict
    one int32 code column (a fitted multilabel model's: one a label), predict_proba float32 x classes; the regressor's
    predict float32 x targets (the fitted net's outputs, else the caller's
    `y.cols`). Another operation is refused, never sized."""
    var asked = call[].flags
    var classifier: Bool
    var outputs = max(1, call[].y.cols)
    var classes = call[].classes
    # A WIDE STATE (module note; lane w972): its float answers are float64 rows. With a state, its own word; without
    # one, the NEW words' operand format when they carry it (the `22 + H` form).
    var wide = False
    var labels = 1  # predict's int32 columns: a fitted multilabel model's labels, else one code
    if call[].state != 0:
        var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        classifier = slot[].classifier
        wide = slot[].wide
        if slot[].fitted:
            labels = Int(slot[].scalars[5]) if _multilabel(slot) else 1
            outputs = Int(slot[].scalars[5])
            classes = Int(slot[].scalars[6])
    elif call[].params and call[].param_count >= 1:
        var given = _F64P(unsafe_from_address=call[].params)
        classifier = given[unsafe_offset=0] == 1.0
        if call[].param_count > _FIXED_WORDS and call[].param_count == _FIXED_WORDS + 1 + Int(given[unsafe_offset=19]):
            var word = Int(given[unsafe_offset=_FIXED_WORDS])
            wide = word >= 0 and word <= OPERAND_FORMAT_LAST and operand_format_wide(word)
    else:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member's OUTPUTS without a state needs its NEW words")
    var real = MEMBER_F64 if wide else MEMBER_F32
    call[].classes = classes if classifier else 0
    if classifier:
        if asked == MEMBER_OP_PREDICT:
            call[].out_cols = labels
            call[].out_dtype = MEMBER_I32
        elif asked == MEMBER_OP_PREDICT_PROBA:
            call[].out_cols = classes
            call[].out_dtype = real
        else:
            member_unsupported(_name(True), asked)
        return
    if asked != MEMBER_OP_PREDICT:
        member_unsupported(_name(False), asked)
    call[].out_cols = outputs
    call[].out_dtype = real


def _capabilities(classifier: Bool) -> Int:
    # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; lane lock-device,
    # 2026-12-09; was MEMBER_GIL_DOOR, fx-gil round 4): the RUN functions
    # (`xseq_run_mlp_glorot`, `xseq_run_mlp_fit`, `xseq_run_mlp_predict`, `xseq_run_threshold`,
    # `xseq_run_argmax`, `xseq_run_curve_min`; the R^2 entry is host arithmetic) are the ones
    # the old door ran with the GIL released; the helpers read the call's own words; the
    # store has its own lock; the sequence image's registries have theirs (resident words
    # sequence/perf3_seq_resident_words.mojo, resident store perf3_seq_resident.mojo, pools
    # exec_device.mojo / seq_tensor.mojo, context core/session_context.mojo published once) and its
    # contexts are used only under the device-work lock. So its C calls take no process lock.
    var common = (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_GIL_FREE
        | MEMBER_CAN_SAMPLE_WEIGHT)
    if classifier:
        return common | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_CLASSIFIER
    return common | MEMBER_CAN_SCORE | MEMBER_CAN_WEIGHTED_SCORE | MEMBER_CAN_MULTI_OUTPUT


def _checked_words(call: _CallP, mut words: List[Float64], mut hidden: List[Int]) raises:
    """The NEW words of `call`, checked and copied (NEW; PARTIAL_FIT's
    current settings)."""
    if call[].param_count < _FIXED_WORDS or not call[].params:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member takes at least twenty-one parameters")
    var w = _F64P(unsafe_from_address=call[].params)
    var layers = Int(w[unsafe_offset=19])
    # THE OPERAND FORMAT'S WORD (module note; lane w951): the schema's `22 + H` words carry it at [21], before the
    # widths; the `21 + H` form has none and is float32. One compare more a NEW or a PARTIAL_FIT's renewal.
    var formed = layers >= 0 and call[].param_count == _FIXED_WORDS + 1 + layers
    if layers < 0 or (not formed and call[].param_count != _FIXED_WORDS + layers):
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member takes 21 + (hidden layer count) parameters, or 22 + (hidden layer "
            + "count) with the operand format's word")
    if formed and (w[unsafe_offset=_FIXED_WORDS] < Float64(MLP_OPERAND_F32) or w[unsafe_offset=_FIXED_WORDS] > Float64(OPERAND_FORMAT_LAST)
                   or w[unsafe_offset=_FIXED_WORDS] != Float64(Int(w[unsafe_offset=_FIXED_WORDS]))):
        # the schema's own text for a spelling it does not know, every spelling of the formats' one table
        # (core/operand_formats.mojo: 'float32', 'fp8', 'bfloat16', 'float16', 'fp4', 'int8', 'int15', 'float64' today)
        raise Error(operand_format_refusal())
    var tail = _FIXED_WORDS + (1 if formed else 0)
    if w[unsafe_offset=0] != 0.0 and w[unsafe_offset=0] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: unknown MLP member kind")
    if w[unsafe_offset=1] < 0.0 or w[unsafe_offset=1] > 3.0 or w[unsafe_offset=2] < 0.0 or w[unsafe_offset=2] > Float64(MLP_SOLVER_LBFGS) or w[unsafe_offset=3] < 0.0 or w[unsafe_offset=3] > 2.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member's activation, solver or learning-rate code is out of range")
    if w[unsafe_offset=20] != 0.0 and w[unsafe_offset=20] != 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member's fresh-seed word is 0 or 1")
    if w[unsafe_offset=14] < 0.0 or w[unsafe_offset=16] < 1.0:
        raise Error("ValueError: mojolearn core C API: mojolearn_member_*: an MLP member's batch_size or n_iter_no_change word is out of range")
    xseq_run_mlp_scalars_check(w[unsafe_offset=4], w[unsafe_offset=15], w[unsafe_offset=10])
    words = List[Float64](length=call[].param_count, fill=0.0)
    unsafe_memcpy(dest=words.unsafe_ptr(), src=w, count=call[].param_count)
    hidden = List[Int]()
    for l in range(layers):  # driver-loop: over hidden layer size words
        hidden.append(Int(w[unsafe_offset=tail + l]))
    xseq_run_mlp_hidden_check(hidden)


def _new(call: _CallP) raises:
    var words = List[Float64]()
    var hidden = List[Int]()
    _checked_words(call, words, hidden)
    call[].state = _mint(words^, hidden^)


def _mlp_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        # THE RESIDENT ROUTE (core/seq_member_rows.mojo): a route holding the
        # image's member store reads a fold's rows of the whole X and keeps a
        # pinned X in the caller's scope.
        var rows_bits = 0
        if seq_rows_route(call[].route):
            rows_bits = MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE
            if member_handoff_route(call[].route):
                # a hand-off X (lane w833; core/seq_member_rows.mojo adopts its slot) and dst (lane w1041; `_forward`)
                rows_bits |= MEMBER_DEVICE_X_PREDICT | MEMBER_DEVICE_DST_PREDICT
                # (lane w1108) and a fit's and a partial_fit's X and y: the store takes both slots' words device to device
                # and the fit reads them there (`_train`; sequence/seq_x_slot.mojo). It keeps nothing of either
                rows_bits |= MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_Y_FIT | MEMBER_DEVICE_X_STEP
        if call[].state == 0:
            # Kind-exact from the NEW words when given (item 17).
            if call[].params and call[].param_count >= 1:
                return _capabilities(_F64P(unsafe_from_address=call[].params)[unsafe_offset=0] == 1.0) | rows_bits
            return _capabilities(False) | _capabilities(True) | rows_bits
        var probe = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
        if probe[].classifier and not probe[].wide and not _multilabel(probe):
            # (lane w1132b) predict is the first largest of predict_proba's float32 words (`_predict`): with one output p, the
            # rows are [1 - p, p], and p > 0.5 is where the second is the larger. Not a WIDE state's, decided on float64 ones
            rows_bits |= MEMBER_CODES_OF_PROBA
        return _capabilities(probe[].classifier) | rows_bits
    if operation == MEMBER_OP_NEW:
        _new(call)
        return 0
    if operation == MEMBER_OP_FREE:
        _free(call[].state)
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        _outputs(call)
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if operation == MEMBER_OP_FIT:
        _train(slot, call, False)
    elif operation == MEMBER_OP_PARTIAL_FIT:
        _train(slot, call, True)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_PREDICT_PROBA:
        _proba(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot[].classifier), operation)
    return 0


def mlp_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of MLPRegressor and MLPClassifier (schema `MEMBER_ABI`)."""
    try:
        var address = member_call_from_spans(operation, aa, na, np, nf)
        var given = member_call_at(address)
        var handed = MemberHanded(given, operation, "MLP", False, True)
        var left = MemberHandedDst(given, operation)
        var word = 0
        try:
            if left.given:
                var classifier = _STORE.state(given[].state)[].classifier
                left.refuse(_name(classifier), classifier and operation == MEMBER_OP_PREDICT,
                            (given[].flags & MEMBER_FAMILY_QUERY) != 0)
                left.open_slot(given)
            word = _mlp_member(operation, address)
        finally:
            left.close(given)
            handed.close(given)
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def mlp_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's MLP member entry. One line in each
    `_mojolearn_x_sequence` image's module initialization, after its glue
    entry is published. A build with no GPU vendor (`vendor` < 0) publishes
    nothing."""
    if vendor < 0:
        return
    member_publish[MEMBER_FAMILY_MLP](mode, vendor, publisher, mlp_member_v2)
