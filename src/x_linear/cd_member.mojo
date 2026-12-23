# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Cd family as MEMBERS (core/member_abi.mojo, schema v2): the
coordinate-descent pair ElasticNet and Lasso.

One entry, `cd_member_v2`, published by each solver image
(`cd_member_publish`, beside its operations table). It runs the family's
existing typed RUN (x_linear/door_run.mojo `xl_cd_fit_run`,
`xl_cd_predict_run`, `member_r2_score`) over the entries of the `DeviceRoute` the
estimators' own doors resolve (`xl_route(..., cd=True)`): `entry` the solver
operations entry (cd_fit, cd_predict), `fifth` the x_metrics program entry (the estimator's own score program, core/linear_score_run.mojo `member_r2_score`)
of the route's tier and device (filled by the caller's admission when that
image is loaded; without it score is refused in words and the caller
predicts and runs its own metric). No kernel is touched.

Kinds (the second word of each class's `_mojolearn_member`): 0 ElasticNet,
1 Lasso (ElasticNet with l1_ratio 1).

MEMBER_OP_NEW parameters, 10 Float64 words: [0] kind, [1] fit_intercept
(0 / 1), [2] max_iter (epochs), [3] alpha, [4] l1_ratio, [5] tol,
[6] shuffle (the selection word's code; 'cyclic': 0, 'random': 1, lane w689), [7] positive (0 / 1;
lane w643: scikit-learn's positive=True, read once per fit), [8] precompute (lane w643b; lane w643a: 0 False,
never a Gram route; 1 True, the Gram sweeps, refused above their 256 columns; 2 'auto', the default, the work
rule; lane w732: 3, the Gram matrix itself, lent in `call.eval_x` under MEMBER_SEEDS_LENT, solver/impl/cd_gram_rule.mojo
CD_PRECOMPUTE_GIVEN; read once per fit), [9] random_state (lane w689: the seed of selection='random''s coordinate draws, low 32
bits; None packs 0; read once per fit and unread by a cyclic fit). The estimator's own
checks (`_xl_cd_validate`: alpha, selection, l1_ratio, solver, positive,
warm_start, precompute, copy_X, random_state) run at the caller's
admission.

FIT option word 0 (MEMBER_FIT_OPTIONS; lane w659): warm_start. When it is set and the state is fitted, the fit
starts from the state's own coef_ (scikit-learn's coef_init; the solver uploads it once and sets the residual up
from it, solver/impl/cd.mojo `cd_warm_residual`); an unfitted state starts from zero; a fitted state of another
feature count is refused before anything changes. Without the word every fit starts from zero, as before.

Views: X dense row-major host float32, BORROWED at fit (cd_fit reads a
C-order design as it is, `row_major`; a one-column design is the same words
in either order); y and sample weights host float32 rows x 1 (read in
place). A fit needs at least two rows (cuML's floor, in its words).
PREDICT writes float32 rows x 1, X @ coef + intercept. cd_predict reads an
F-order design: a C-order X of more than one row and column is transposed
once into a scratch buffer on the host's workers (the own predict door's
admission makes the same F-order copy of a C-order input); otherwise X is
read in place. SCORE is R^2 of that prediction (unweighted). A device-home
view, a column index and a nonzero `fit_output` are refused in words.

MEMBER_X_F_ORDER (`call.flags` of FIT / PREDICT, lane typed-core-L1 wave 4):
X's words are column-major, as the estimators' public door admits them
(providers/python/member_cd_boundary_door.mojo `xl_cd_public_fit`): FIT
passes `row_major` False to cd_fit (the old door's request for an F-order
design) and PREDICT reads the words in place (no transpose). Without the
flag nothing changes for any caller.

FOLDS (lane vdf-scope-linear2): on a GPU route whose image ships the x_prep
store the kind answers MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE; a row index
selects the fold's rows of the whole X on the device (`_fold_op`,
core/member_fold_x.mojo) and `cd_fit` / `cd_predict` read THE FOLD X WORD
(solver/estimator.mojo; `cd_predict` transposes the C-order slot on the
device). For a fit, y and the weights are taken on the device through the same index (lane
vdf-scope-linear3); a score's y too, read in place by the R^2 program (lane
vdf-scope-linear4, core/linear_score_run.mojo `member_r2_score_slot`).

Fitted-state blocks (EXPORT / IMPORT), in index order: 0
`MEMBER_BLOCK_COEF` float32 1 x features; 1 `MEMBER_BLOCK_SCALARS` float64
[intercept, n_iter]; 2 `CD_BLOCK_DUAL_GAP` (`MEMBER_BLOCK_FAMILY`) float64 1 x 1, `dual_gap_` (lane w520-s1a:
scikit-learn's stopping rule, solver/impl/cd.mojo `cd_sweep_candidate`). An import needs the first two; a state
saved without the third answers AttributeError for dual_gap_.

The fitted state is OWNED here, in a process-wide store of fixed chunks (the
linear member's form); the lock covers only mint, free and the handle lookup.
Serial by nature here: the store's bookkeeping.
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.member_abi import (
    MemberCall, MemberMatrix, MEMBER_F32, MEMBER_F64,
    MEMBER_OP_CAPABILITIES, MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_SCORE, MEMBER_OP_OUTPUTS, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_CAN_FIT, MEMBER_CAN_PREDICT, MEMBER_CAN_SCORE, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT,
    MEMBER_GIL_FREE,
    MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_CAN_COEF, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE,
    MEMBER_BLOCK_COEF, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_X_F_ORDER,
    MEMBER_BLOCK_FAMILY,
    member_publish, member_call_from_spans, member_unsupported,
)
from core.member_history import history_asked  # lane w659: the FIT option word read (warm_start)
from core.member_families import MEMBER_FAMILY_CD
from core.fold_x_word import fold_x_slot
from core.device_route import DEVICE_GPU
from core.member_abi import MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT
from core.member_device_io import member_is_handoff, member_handoff_enter
from core.member_fold_x import (
    MemberFoldX, member_fold_x_open, member_fold_x_close, member_fold_store_ready,
    MemberFoldColumn, member_fold_column_open, member_fold_column_close,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_store import MemberStore
from x_linear.door_run import XlCdFitRequest, XlCdPredictRequest, xl_cd_fit_run, xl_cd_predict_run
from solver.impl.cd_gram_rule import cd_precompute_refusal, CD_PRECOMPUTE_GIVEN
from core.member_abi import MEMBER_SEEDS_LENT, MEMBER_CAN_NOTICES, MEMBER_BLOCK_NOTICES  # lane w732: a given Gram matrix
from core.member_notices import member_notice_add, MEMBER_NOTICE_WORDS
from core.member_notice_code_gram_recomputed import MEMBER_NOTICE_GRAM_RECOMPUTED
from glm.linear_score_run import member_r2_score, member_r2_score_slot

comptime _CHUNK = 256
comptime _INDEX_SPAN = 16777216
comptime CD_MEMBER_PARAMS = 10  # lane w643: [7] positive (core/schema/cd.json word 7); lane w643b: [8] precompute; lane w689: [9] random_state
comptime CD_MEMBER_ELASTIC_NET = 0
comptime CD_MEMBER_LASSO = 1
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


struct CdMemberSlot(Copyable, Movable, Defaultable):
    # the store's words (generation, live) are the cell's (core/member_store.mojo, lane store-rollout 2026-12-10)
    var params: List[Float64]
    var fitted: Bool
    var features: Int
    var coef: List[Float32]
    # [intercept (the float32 info word), n_iter]
    var scalars: List[Float64]
    # dual_gap_ (lane w520-s1a): the fit's last duality gap over the rows (the second info word), one word after a
    # fit or an import that brought it; empty for a state saved before it existed
    var gap: List[Float64]
    # the last fit's notice words (core/member_notices.mojo; lane w732: a given Gram matrix put aside)
    var notices: List[Float64]

    def __init__(out self):
        self.notices = List[Float64]()
        self.params = List[Float64]()
        self.fitted = False
        self.features = 0
        self.coef = List[Float32]()
        self.scalars = List[Float64]()
        self.gap = List[Float64]()

    def forget(mut self):
        self.notices = List[Float64]()
        self.fitted = False
        self.features = 0
        self.coef = List[Float32]()
        self.scalars = List[Float64]()
        self.gap = List[Float64]()


# THE STORE (lane store-rollout, 2026-12-10): core/member_store.mojo, the process this file carried as CdMemberStore /
# _slot_address / _lookup and the store half of _mint (same lock, same handle words, same refusals; FREE's state is
# freed after the unlock). V3: the store became MemberStoreTable[CdMemberSlot] (generation / live moved from the slot
# to the store's cell); name and version moved together.
# V4 (lane w520-s1a): CdMemberSlot gained `gap`; name and version moved together.
# V5 (lane w732): CdMemberSlot gained `notices`; name and version moved together.
comptime _STORE = MemberStore[CdMemberSlot, "MojolearnCdMemberStoreV5", 5,"coordinate-descent", _CHUNK, _INDEX_SPAN]
#: dual_gap_ (lane w520-s1a; core/schema/cd.json "block": "FAMILY"): float64 1 x 1, a training record the SAVE walk
#: carries after COEF and SCALARS; a state saved before it holds none and reading dual_gap_ raises AttributeError
comptime CD_BLOCK_DUAL_GAP = MEMBER_BLOCK_FAMILY
comptime _SlotP = MutPointer[CdMemberSlot, MutUntrackedOrigin]
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _mint(var params: List[Float64]) raises -> Int:
    """A new state holding the parameter words (built here, outside the store's lock; a default state is forgotten)."""
    var state = CdMemberSlot()
    state.params = params^
    return _STORE.mint(state^)


def _name(slot: _SlotP) -> String:
    return String("Lasso") if Int(slot[].params[0]) == CD_MEMBER_LASSO else String("ElasticNet")


def _capabilities() -> Int:
    # MEMBER_GIL_FREE (THE GIL RULE, core/member_abi.mojo; the trace is in
    # fx-gil-RESULT.md, round 4): the store has its own lock; FIT and PREDICT
    # are one call of the solver operations entry (`cd_fit`, `cd_predict`) on
    # per-call buffers and the solver's process context (its own lock at
    # first creation); SCORE is that prediction and the metrics R^2 entry,
    # host arithmetic over the two vectors. No entry touches CPython or the
    # GIL and none reaches a process-wide table. On a GPU route the callers
    # run one worker.
    return (MEMBER_CAN_FIT | MEMBER_CAN_PREDICT | MEMBER_CAN_SCORE | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT
        | MEMBER_CAN_SAMPLE_WEIGHT | MEMBER_CAN_COEF | MEMBER_CAN_NOTICES | MEMBER_GIL_FREE)


def _dense(view: MemberMatrix, what: String, estimator: String) raises:
    if not view.dense_host(MEMBER_F32):
        raise Error("TypeError: a " + estimator + " member reads " + what + " as a dense host float32 view")


def _whole(call: _CallP, estimator: String) raises:
    if call[].row_index.rows > 0 or call[].column_index.rows > 0:
        raise Error("TypeError: a " + estimator + " member reads whole host views (no row or column index)")


#: warm_start (lane w659): the FIT option word 0 (core/schema/cd.json "pack": {"fit_option": 0}), read once per fit by
#: core/member_history.mojo `history_asked`, the one reader of a FIT option word (MEMBER_FIT_OPTIONS; False when the
#: caller sends none; named for its first user, store_history)
comptime _FIT_OPTION_WARM = 0


def _fit(slot: _SlotP, call: _CallP) raises:
    """`xl_cd_fit_unpack`'s request over the borrowed C-order design."""
    var estimator = _name(slot)
    _whole(call, estimator)
    if call[].fit_output != 0:
        member_unsupported(estimator, call[].fit_output)
    _dense(call[].x, "X", estimator)
    _dense(call[].y, "y", estimator)
    var n = call[].x.rows
    var d = call[].x.cols
    if n < 2:
        raise Error("Found array with " + String(n) + " sample(s) (shape=(" + String(n) + ", "
            + String(d) + ")) while a minimum of 2 is required.")
    if call[].y.cols != 1:
        raise Error("mojolearn ElasticNet currently requires one target")
    if call[].y.rows != n:
        raise Error("mojolearn ElasticNet X and y lengths differ")
    var sw = 0
    if call[].weights.rows > 0:
        _dense(call[].weights, "sample_weight", estimator)
        if call[].weights.rows != n or call[].weights.cols != 1:
            raise Error("ValueError: sample_weight and X have different numbers of rows")
        sw = call[].weights.data
    var p = slot[].params.copy()
    # warm_start (lane w659; scikit-learn 1.9.1 ElasticNet.fit: "reuse the solution of the previous call to fit as
    # initialization", `coef_init=self.coef_` when the estimator has a coef_): the FIT option word, read once per
    # fit. A fitted state's own coefficients are the starting vector (they are the member's state: taken, not kept
    # twice); an unfitted state starts from zero as scikit-learn does without coef_; a fitted state of another
    # feature count is refused before anything changes (scikit-learn's path cannot take that coef_init either: it
    # fails broadcasting the result into the new shape). A default fit reads one word and takes the zero start.
    var warm = history_asked(call, _FIT_OPTION_WARM) and slot[].fitted
    if warm and slot[].features != d:
        raise Error("ValueError: " + estimator + " warm_start=True: the fitted coef_ has " + String(slot[].features)
            + " features but X has " + String(d) + "; fit with warm_start=False to start from zero")
    var coef = slot[].coef.copy() if warm else List[Float32](length=d, fill=0.0)
    slot[].forget()
    # [intercept, dual_gap_, a given Gram matrix was put aside (lane w732)] (solver/estimator.mojo `cd_fit_host`)
    var info = List[Float32](length=3, fill=0.0)
    # A C-order design of more than one column is read as it is (the device
    # transposes it); one column is the same words in F order; an F-order
    # design (MEMBER_X_F_ORDER, the public door's copy) is read as F order.
    var row_major = d > 1 and (call[].flags & MEMBER_X_F_ORDER) == 0
    # lane w643a: word 8 is the route word (0 False, 1 True, 2 'auto'); True on a design wider than the Gram sweeps'
    # kernel is refused here, once per fit, before the request, so the device and the host column refuse alike
    var precompute = Int(p[8])
    var too_wide = cd_precompute_refusal(d, precompute)
    if too_wide.byte_length() > 0:
        raise Error(too_wide)
    # lane w732: word 8 = 3, the Gram matrix itself, the state's own float32 copy the core lends at every fit
    # (core/member_host_door.mojo `_aux_lend`: a supervised fit's `call.eval_x`), read in place
    var gram = 0
    if precompute == CD_PRECOMPUTE_GIVEN:
        if (call[].flags & MEMBER_SEEDS_LENT) == 0 or not call[].eval_x.given():
            raise Error("NotImplementedError: mojolearn " + estimator + ": a Gram matrix given as precompute is read by "
                + "the estimator's own fit; inside another estimator, whose fits see other rows, pass precompute="
                + "'auto', True or False")
        _dense(call[].eval_x, "precompute", estimator)
        if call[].eval_x.rows != d or call[].eval_x.cols != d:
            raise Error("ValueError: precompute must be of shape (n_features, n_features) = (" + String(d) + ", "
                + String(d) + "), got (" + String(call[].eval_x.rows) + ", " + String(call[].eval_x.cols) + ")")
        gram = call[].eval_x.data
    var request = XlCdFitRequest(call[].route.entry.call, call[].x.data, call[].y.data, Int(coef.unsafe_ptr()),
        Int(info.unsafe_ptr()), sw, n, d, p[1] != 0.0, Int(p[2]), p[6] != 0.0, row_major, p[3], p[4], p[5],
        p[7] != 0.0, precompute, warm, Int(p[9]), gram)  # lane w689: word 9, the seed of selection='random'
    var n_iter = xl_cd_fit_run(request)
    slot[].scalars = [Float64(info[0]), Float64(n_iter)]
    slot[].gap = [Float64(info[1])]  # dual_gap_ (lane w520-s1a)
    if info[2] != 0.0:
        member_notice_add(slot[].notices, MEMBER_NOTICE_GRAM_RECOMPUTED)
    _ = info^
    slot[].coef = coef^
    slot[].features = d
    slot[].fitted = True


def _f_order(src: Int, dst: Int, rows: Int, cols: Int):
    """The F-order words of a C-order rows x cols float32 design, rows split
    across the host's workers (the own predict admission's one transpose)."""
    var tasks = host_predict_task_count_work(rows, rows * cols)
    var chunk = host_predict_chunk(rows, tasks)
    var source = _F32P(unsafe_from_address=src)
    var target = _F32P(unsafe_from_address=dst)

    def task(worker: Int) {imm chunk, imm source, imm target, imm rows, imm cols}:
        var begin = worker * chunk
        var end = min(begin + chunk, rows)
        for r in range(begin, end):
            for c in range(cols):
                target[c * rows + r] = source[r * cols + c]

    host_parallelize(task, tasks)


def _predict_into(slot: _SlotP, call: _CallP, dst: Int) raises:
    var estimator = _name(slot)
    if not slot[].fitted:
        raise Error("NotFittedError: this " + estimator + " member is not fitted yet")
    _whole(call, estimator)
    _dense(call[].x, "X", estimator)
    var rows = call[].x.rows
    var cols = call[].x.cols
    if cols != slot[].features:
        raise Error("mojolearn ElasticNet feature count differs from fit")
    if rows == 0:
        return
    var design = call[].x.data
    var scratch = List[Float32]()
    # A fold X word (negative, `_fold_op`) names C-order rows in a device
    # slot: `cd_predict_host` transposes them on the device (solver/estimator.mojo).
    if design > 0 and rows > 1 and cols > 1 and (call[].flags & MEMBER_X_F_ORDER) == 0:
        scratch = List[Float32](length=rows * cols, fill=0.0)
        _f_order(call[].x.data, Int(scratch.unsafe_ptr()), rows, cols)
        design = Int(scratch.unsafe_ptr())
    xl_cd_predict_run(XlCdPredictRequest(call[].route.entry.call, design, Int(slot[].coef.unsafe_ptr()), dst, rows,
        cols, slot[].scalars[0]))
    _ = scratch^


def _predict(slot: _SlotP, call: _CallP) raises:
    _dense(call[].dst, "the prediction buffer", _name(slot))
    if call[].dst.rows != call[].x.rows or call[].dst.cols != 1:
        raise Error("ValueError: the prediction buffer holds one value per row of X")
    _predict_into(slot, call, call[].dst.data)


def _score(slot: _SlotP, call: _CallP) raises:
    var estimator = _name(slot)
    var route = call[].route
    _dense(call[].y, "y", estimator)
    if call[].y.cols != 1 or call[].y.rows != call[].x.rows:
        raise Error("ValueError: y must be 1-D with one entry per row of X")
    if call[].weights.rows > 0:
        raise Error("NotImplementedError: mojolearn: a weighted score of a " + estimator
            + " member is not published; the caller predicts and runs its own weighted metric")
    if not route.has_fifth:
        raise Error("ImportError: mojolearn: the " + estimator + " member's score needs the metrics program entry on its route")
    var prediction = List[Float32](length=call[].x.rows, fill=0.0)
    _predict_into(slot, call, Int(prediction.unsafe_ptr()))
    if call[].y.data < 0:
        # A fold's y in a device slot (`_fold_op`, THE FOLD X WORD numbering).
        call[].value = member_r2_score_slot(route.fifth, fold_x_slot(call[].y.data), Int(prediction.unsafe_ptr()),
            call[].x.rows)
    else:
        call[].value = member_r2_score(route.fifth, call[].y.data, Int(prediction.unsafe_ptr()), call[].x.rows)
    _ = prediction^


def _export(slot: _SlotP, call: _CallP) raises:
    if not slot[].fitted:
        raise Error("NotFittedError: this " + _name(slot) + " member is not fitted yet")
    var block = call[].block
    var count = 3 if len(slot[].gap) == 1 else 2
    if (call[].flags & MEMBER_BLOCK_BY_INDEX) != 0:
        if block < 0 or block >= count:
            raise Error("member ABI: a " + _name(slot) + " member state has " + String(count) + " fitted blocks")
        block = MEMBER_BLOCK_COEF if block == 0 else (MEMBER_BLOCK_SCALARS if block == 1 else CD_BLOCK_DUAL_GAP)
    if block == MEMBER_BLOCK_COEF:
        call[].dst = MemberMatrix(Int(slot[].coef.unsafe_ptr()), 1, slot[].features)
    elif block == MEMBER_BLOCK_SCALARS:
        call[].dst = MemberMatrix(Int(slot[].scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
    elif block == CD_BLOCK_DUAL_GAP:
        if len(slot[].gap) != 1:
            # a state saved before dual_gap_ existed (scikit-learn's words for an attribute a model does not have)
            raise Error("AttributeError: '" + _name(slot) + "' object has no attribute 'dual_gap_'")
        call[].dst = MemberMatrix(Int(slot[].gap.unsafe_ptr()), 1, 1, MEMBER_F64)
    else:
        raise Error("member ABI: a " + _name(slot) + " member state holds no fitted block " + String(block))
    call[].block = block
    call[].out_cols = count


def _import(slot: _SlotP, call: _CallP) raises:
    """COEF (1 x features) and SCALARS [intercept, n_iter], then DONE."""
    var estimator = _name(slot)
    if call[].block == MEMBER_BLOCK_COEF:
        _dense(call[].x, "a fitted block", estimator)
        var count = call[].x.rows * call[].x.cols
        var words = List[Float32](length=count, fill=0.0)
        unsafe_memcpy(dest=words.unsafe_ptr(), src=_F32P(unsafe_from_address=call[].x.data), count=count)
        slot[].fitted = False
        slot[].features = count
        slot[].coef = words^
    elif call[].block == MEMBER_BLOCK_SCALARS:
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 2:
            raise Error("member ABI: the " + estimator + " scalars block is 2 host float64 words [intercept, n_iter]")
        slot[].fitted = False
        slot[].scalars = List[Float64](length=2, fill=0.0)
        unsafe_memcpy(dest=slot[].scalars.unsafe_ptr(), src=_F64P(unsafe_from_address=call[].x.data), count=2)
    elif call[].block == CD_BLOCK_DUAL_GAP:
        # dual_gap_ (lane w520-s1a): optional, one host float64 word as `_export` gives it
        if not call[].x.dense_host(MEMBER_F64) or call[].x.rows * call[].x.cols != 1:
            raise Error("member ABI: the " + estimator + " dual_gap_ block is 1 host float64 word")
        slot[].gap = [_F64P(unsafe_from_address=call[].x.data)[0]]
    elif call[].block != 0 or (call[].flags & MEMBER_IMPORT_DONE) == 0:
        raise Error("member ABI: a " + estimator + " member imports no fitted block " + String(call[].block))
    if (call[].flags & MEMBER_IMPORT_DONE) == 0:
        return
    if len(slot[].coef) == 0 or len(slot[].scalars) != 2:
        raise Error("member ABI: a fitted " + estimator + " state needs its coefficient and scalars blocks")
    slot[].fitted = True


def _cd_member(operation: Int, address: Int) raises -> Int:
    var call = _CallP(unsafe_from_address=address)
    if operation == MEMBER_OP_CAPABILITIES:
        if call[].state != 0:
            _ = _STORE.lookup(call[].state)
            if not call[].route.has_fifth:
                # score is the metrics image's R^2 entry: refused at RUN
                # without it on the route, so not advertised.
                return _with_fold(call, _capabilities() & ~MEMBER_CAN_SCORE)
        return _with_fold(call, _capabilities())
    if operation == MEMBER_OP_NEW:
        if not call[].params or call[].param_count < 1:
            raise Error("member ABI: a coordinate-descent member takes its kind as parameter word 0")
        var words = _F64P(unsafe_from_address=call[].params)
        var kind = Int(words[0])
        if Float64(kind) != words[0] or kind < 0 or kind > CD_MEMBER_LASSO:
            raise Error("member ABI: unknown coordinate-descent member kind")
        if call[].param_count != CD_MEMBER_PARAMS:
            raise Error("member ABI: a coordinate-descent member takes " + String(CD_MEMBER_PARAMS) + " parameters")
        var params = List[Float64](length=CD_MEMBER_PARAMS, fill=0.0)
        unsafe_memcpy(dest=params.unsafe_ptr(), src=words, count=CD_MEMBER_PARAMS)
        call[].state = _mint(params^)
        return 0
    if operation == MEMBER_OP_FREE:
        _ = _STORE.release(call[].state)  # the state's lists are freed here, after the store's unlock
        call[].state = 0
        return 0
    if operation == MEMBER_OP_OUTPUTS:
        # One target column for every kind, with or without a state.
        if call[].state != 0:
            _ = _STORE.lookup(call[].state)
        if call[].flags != MEMBER_OP_PREDICT:
            member_unsupported("Lasso / ElasticNet", call[].flags)
        call[].out_cols = 1
        call[].out_dtype = MEMBER_F32
        call[].classes = 0
        return 0
    var slot = _SlotP(unsafe_from_address=_STORE.lookup(call[].state))
    if member_is_handoff(call[].x) and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT
                                        or operation == MEMBER_OP_SCORE):
        # THE DEVICE HAND-OFF (lane w29-device-io): the slot's fold word, read by `cd_fit` / `cd_predict`
        var saved = member_handoff_enter(call, "Lasso / ElasticNet")
        try:
            _op(slot, call, operation)
        finally:
            saved.restore(call)
        return 0
    if (call[].row_index.rows > 0 and call[].column_index.rows == 0 and call[].route.device == DEVICE_GPU
            and (operation == MEMBER_OP_FIT or operation == MEMBER_OP_PREDICT or operation == MEMBER_OP_SCORE)):
        _fold_op(slot, call, operation)
        return 0
    _op(slot, call, operation)
    return 0


def _with_fold(call: _CallP, bits: Int) -> Int:
    """MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE (lane vdf-scope-linear2): on a
    GPU route whose image ships the x_prep store, `cd_fit` and `cd_predict`
    read THE FOLD X WORD (solver/estimator.mojo `fold_x_fill`); `_fold_op`."""
    if call[].route.device == DEVICE_GPU and member_fold_store_ready(call):
        # THE DEVICE HAND-OFF (lane w29-device-io): the same entries read a hand-off X at FIT, PREDICT and SCORE
        return bits | MEMBER_CAN_ROW_INDEX | MEMBER_CAN_SCOPE | MEMBER_DEVICE_X_FIT | MEMBER_DEVICE_X_PREDICT
    return bits


def _fold_op(slot: _SlotP, call: _CallP, operation: Int) raises:
    """FIT / PREDICT / SCORE over the rows `call.row_index` of the WHOLE
    host X (core/member_fold_x.mojo): X resident in the caller's scope, the
    fold's rows taken on the device and read by `cd_fit` / `cd_predict`
    (THE FOLD X WORD). FIT (lane vdf-scope-pins, THE PER-INPUT PINS): y and
    the weights are taken ON THE DEVICE from their scope-resident columns
    (`member_fold_column_open`, their own tokens `call.y_pin` /
    `call.weights_pin`; without one, put for this call) and read by
    `cd_fit_host`'s uploads as fold words (`fold_x_fill`): no host gather of
    y or the weights. SCORE takes y the same way and the metrics program's
    R^2 reads the slot in place. Views restored before this returns or
    raises."""
    var estimator = _name(slot)
    var x = call[].x
    var y = call[].y
    var weights = call[].weights
    var index = call[].row_index
    var fold = MemberFoldX()
    var dev_y = MemberFoldColumn()
    var dev_w = MemberFoldColumn()
    var failure = String("")
    try:
        member_fold_x_open(call, fold, estimator)
        call[].x = MemberMatrix(fold.word(), fold.rows, fold.cols)
        # lane vdf-scope-linear3: y and the weights are taken ON THE DEVICE
        # through the same index (`member_fold_column_open`); `cd_fit_host`
        # reads their fold words with `fold_x_fill` (solver/estimator.mojo).
        # Neither is read on the host by `_fit` (only its shape), so no host
        # gather is left. Same words in the same order: no bit moves.
        if operation != MEMBER_OP_PREDICT and y.rows > 0:
            _dense(y, "y", estimator)
            if y.rows != x.rows:
                raise Error("mojolearn ElasticNet X and y lengths differ")
            # FIT and SCORE (lanes vdf-scope-linear4, vdf-scope-pins): the
            # fold's y rows are taken on the device from the scope-resident
            # column (its own token `call.y_pin`); `cd_fit_host` reads the word
            # through `fold_x_fill`, the R^2 program reads the slot in place
            # (`member_r2_score_slot`). No host gather is left.
            member_fold_column_open(call, fold, y, call[].y_pin, call[].y_pin_kept, dev_y, "y", estimator)
            call[].y = MemberMatrix(dev_y.word(), fold.rows, y.cols)
        if weights.rows > 0 and operation == MEMBER_OP_FIT:
            _dense(weights, "sample_weight", estimator)
            if weights.rows != x.rows or weights.cols != 1:
                raise Error("ValueError: sample_weight and X have different numbers of rows")
            member_fold_column_open(call, fold, weights, call[].weights_pin, call[].weights_pin_kept, dev_w,
                                    "sample_weight", estimator)
            call[].weights = MemberMatrix(dev_w.word(), fold.rows, 1)
        call[].row_index = MemberMatrix()
        _op(slot, call, operation)
    except error:
        failure = String(error)
    call[].x = x
    call[].y = y
    call[].weights = weights
    call[].row_index = index
    try:
        member_fold_column_close(fold, dev_y)
        member_fold_column_close(fold, dev_w)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    try:
        member_fold_x_close(fold)
    except close_error:
        if failure.byte_length() == 0:
            failure = "RuntimeError: a " + estimator + " member's fold slot was not freed: " + String(close_error)
    if failure.byte_length() > 0:
        raise Error(failure)


def _op(slot: _SlotP, call: _CallP, operation: Int) raises:
    if operation == MEMBER_OP_FIT:
        _fit(slot, call)
    elif operation == MEMBER_OP_PREDICT:
        _predict(slot, call)
    elif operation == MEMBER_OP_SCORE:
        _score(slot, call)
    elif operation == MEMBER_OP_EXPORT and call[].block == MEMBER_BLOCK_NOTICES and (
            call[].flags & MEMBER_BLOCK_BY_INDEX) == 0:
        # the last fit's notices (core/member_notices.mojo; lane w732), rows 0: none
        call[].dst = MemberMatrix(Int(slot[].notices.unsafe_ptr()), len(slot[].notices) // MEMBER_NOTICE_WORDS,
                                  MEMBER_NOTICE_WORDS, MEMBER_F64)
    elif operation == MEMBER_OP_EXPORT:
        _export(slot, call)
    elif operation == MEMBER_OP_IMPORT:
        _import(slot, call)
    else:
        member_unsupported(_name(slot), operation)


def cd_member_v2(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The member entry of the coordinate-descent pair (schema `MEMBER_ABI`)."""
    try:
        var word = _cd_member(operation, member_call_from_spans(operation, aa, na, np, nf))
        if result:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1


def cd_member_publish(mode: Int, vendor: Int, publisher: Int) raises:
    """Publish this image's coordinate-descent member entry. One line in the
    image's module initialization, after its operations table is published."""
    member_publish[MEMBER_FAMILY_CD](mode, vendor, publisher, cd_member_v2)
