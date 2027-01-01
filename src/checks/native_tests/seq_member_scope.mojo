# SPDX-License-Identifier: Apache-2.0
# native-check: gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESIDENT ROUTE of the MLP, Sequence and CNN members in the C library (lane w75-seq-rows, 2026-12-14;
sequence/member_route_rows_fam2g.mojo `seq_route_store_row`, core/seq_member_rows.mojo `member_rows_open`).

Deleting bindings/ (e8b04101e1) lost the step that put the x_sequence member device store into these members' routes
(the Python doors' `seq_rows_admit`), and no check failed: the members answered no row index on a GPU column, so a
model-selection fold was gathered ON THE HOST by the caller and a resident scope kept nothing. This check takes the
plans the C library builds (core/member_route_resolve.mojo `member_route`, the column's own words) and fails if a
fold under a resident scope is not taken on the device. Device column only (the store lives on the device; the CPU
column's rows carry no store and its members answer no row index, as before).

    case 0..2  MLP (19), Sequence (20), CNN (21): the route holds the store (`seq_rows_route`), the member answers
               MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE, and the fold of a row index inside a resident scope with X
               pinned (`seq_rows_open`, the first step of every fit / predict of the three members) is a slot of the
               store (X word < 0, a taken slot), the pin is kept, only the scope's X stays in the store after the
               fold slot is freed, and the scope's close frees it
    case 3..9  EVERY KIND the three families serve fitted on that fold (a repeat and out-of-order rows), in every fit
               form a model-selection fold reaches (lane w90-rnn-fold, 2026-12-14: an RNNRegressor search on the
               fourth L40S run failed "public fit reads whole host views": the kinds advertised the row index while
               their option-word fits refused it): scoped (device take) == host row index without a scope (the
               member's host gather) == the fold's rows handed as plain host words, the fitted blocks bit for bit;
               the scoped fit keeps the pin and leaves only the scope's X in the store.
                 3 MLPRegressor, 4 MLPClassifier (FIT); 5 RNN(tanh) regressor, plain FIT; 6 RNN(tanh) regressor,
                 THE C FORM with early stopping (the fold's hold-out: the index's last entries as the validation X,
                 its training entries taken on the device; the validation curve compared too); 7 GRU regressor,
                 the twenty option words (the options form of RNN_FIT); 8 LSTM classifier, THE C FORM; 9
                 CNNClassifier (FIT)

Fail-proof edits (each must fail its case): drop the `seq_route_store_row` call of the MLP row in
sequence/member_route_rows_fam2g.mojo (cases 0, 3..8), of the CNN row (cases 2, 9); in core/seq_member_rows.mojo
`member_rows_open` take the host-gather branch under a scope (cases 0..9: X word >= 0, no pin kept); restore the
row-index refusal of sequence/sequence_member.mojo `_fit_options_run` (cases 6..8).
"""
from std.testing import TestSuite
from std.memory import bitcast
from checks.native_tests.testsuite_cases import check_cases_serial, require
from core.abi.abi_core import (
    MemberCall, MemberMatrix, MemberPlan, member_call, member_call_of, member_new, member_free, MEMBER_OP_CAPABILITIES,
    MEMBER_OP_FIT, MEMBER_OP_EXPORT, MEMBER_CAN_ROW_INDEX, MEMBER_CAN_SCOPE, MEMBER_BLOCK_FAMILY, MEMBER_SCOPE_NONE,
    MEMBER_FIT_OPTIONS,
)
from core.member_dtypes import MEMBER_I32, MEMBER_F32
from core.member_families import MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN
from core.member_route_resolve import member_route, MEMBER_ROUTE_KIND_NONE
from core.member_route_rule import MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT
from core.seq_member_rows import seq_rows_route, seq_rows_open, seq_rows_close
from core.arena_cache_run import arena_scope_new, arena_scope_close, arena_cache_live

comptime CASES = 10
comptime _ROWS = 64
comptime _D = 4
#: The recurrent kinds read X as 2 steps of 2 features (`x.steps`); the CNN as one 1 x 2 x 2 image a row.
comptime _STEPS = 2
#: The fold: rows 38 .. 0 (out of order), then row 5 again (a repeat).
comptime _FOLD = 40
comptime _CallP = MutPointer[MemberCall, MutUntrackedOrigin]


def _next(mut state: UInt64) -> UInt64:
    state += 0x9E3779B97F4A7C15
    var z = state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _uniform(seed: Int, count: Int) -> List[Float32]:
    var state = UInt64(seed)
    var out = List[Float32](capacity=count)
    for _ in range(count):  # driver-loop: over the fixture's words (small)
        out.append(Float32(Float64(_next(state) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0))
    return out^


def _fold() -> List[Int32]:
    var index = List[Int32](capacity=_FOLD)
    for i in range(_FOLD - 1):  # driver-loop: over the fixture's fold rows (small)
        index.append(Int32(_FOLD - 2 - i))
    index.append(Int32(5))
    return index^


def _plan(family: Int) raises -> MemberPlan:
    """The C library's plan of `family` on this column (the words a C caller's state is built from)."""
    return member_route(family, MEMBER_ROUTE_KIND_NONE, MEMBER_ROUTE_DEVICE_DEFAULT, MEMBER_ROUTE_MODE_DEFAULT, -1)


def _name(family: Int) -> String:
    return String("MLP") if family == MEMBER_FAMILY_MLP else (
        String("Sequence") if family == MEMBER_FAMILY_SEQUENCE else String("CNN"))


def _route_case(family: Int) raises:
    """Cases 0..2 (module note)."""
    var plan = _plan(family)
    var name = _name(family)
    require(seq_rows_route(plan.route), name + ": the GPU column's route holds the x_sequence member store")
    var probe = member_call_of(plan)
    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)
    require((mask & MEMBER_CAN_ROW_INDEX) != 0 and (mask & MEMBER_CAN_SCOPE) != 0,
        name + ": the member answers MEMBER_CAN_ROW_INDEX and MEMBER_CAN_SCOPE on the GPU column")
    var x = _uniform(20261214 + family, _ROWS * _D)
    var index = _fold()
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var call = member_call_of(plan)
        call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
        call.row_index = MemberMatrix(Int(index.unsafe_ptr()), _FOLD, 1, MEMBER_I32)
        call.scope = scope
        call.pin = 1
        var at = _CallP(unsafe_from_address=Int(Pointer(to=call)))
        var rows = seq_rows_open(at, 0, name)
        var device_x = rows.x < 0 and rows.taken >= 0
        var live_open = arena_cache_live(store)
        seq_rows_close(at, rows)
        require(device_x, name + ": a fold under a resident scope is taken on the device (a store slot), not gathered "
            + "on the host")
        require(rows.n == _FOLD and rows.d == _D, name + ": the fold's shape")
        require(call.pin_kept == 1, name + ": the scope's cache keeps X with the caller's pin")
        require(live_open == live_before + 2, name + ": the scope's X and the fold's slot are in the store")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays after the fold's free")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x) + len(index)


def _mlp_words(classifier: Bool) -> List[Float64]:
    """MLPRegressor / MLPClassifier NEW words (training/mlp_member.mojo): relu, adam, constant rate 1e-3, betas
    0.9 / 0.999, epsilon 1e-8, momentum 0.9, power_t 0.5, alpha 1e-4, tol 1e-4, nesterov, no shuffle, batch auto
    (the whole fold), 5 iterations, n_iter_no_change 10, seed 7, one hidden layer of 8."""
    var words: List[Float64] = [
        0.0, 3.0, 0.0, 0.0, 1e-3, 0.9, 0.999, 1e-8, 0.9, 0.5, 1e-4, 1e-4, 1.0, 0.0, 0.0, 5.0, 10.0, 7.0, 0.0, 1.0,
        0.0, 8.0,
    ]
    if classifier:
        words[0] = 1.0
    return words^


def _rnn_words(classifier: Bool, cell: Int) -> List[Float64]:
    """Recurrent NEW words (sequence/sequence_member.mojo module note, thirty): `cell` (0 RNN tanh, 2 LSTM, 3 GRU),
    hidden 4, one layer, batch 8, 2 epochs, no shuffle, rate 0.01, predict_chunk 256, Adam (kind 1, flags 0,
    betas 0.9 / 0.999, eps 1e-8, no weight decay), seed 7, no schedule."""
    var words: List[Float64] = [
        0.0, Float64(cell), 4.0, 1.0, 8.0, 2.0, 0.0, 0.01, 256.0, 1.0, 0.0,
        0.9, 0.999, 1e-8, 0.0, 0.0, 0.0,
        7.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    if classifier:
        words[0] = 1.0
    return words^


def _rnn_c_words(classifier: Bool, early: Bool) -> List[Float64]:
    """THE C FORM's fit words (sequence/sequence_member.mojo module note): one direction, one row a sequence, bias;
    `early`: early_stopping with validation_fraction 0.25 and n_iter_no_change 2. A classifier's twenty-four (class
    weight [23] none), a regressor's twenty-three."""
    var words = List[Float64](length=24 if classifier else 23, fill=0.0)
    words[2] = 1.0
    if early:
        words[20] = 1.0
        words[21] = 0.25
        words[22] = 2.0
    return words^


def _rnn_option_words() -> List[Float64]:
    """The twenty option words of the public fit and its seven addresses of two words each, none given (module note): one
    direction, the options form of RNN_FIT ([16] 0), every option at its default."""
    var words = List[Float64](length=34, fill=0.0)
    words[0] = 1.0
    return words^


def _cnn_words() -> List[Float64]:
    """CNNClassifier NEW words (x_cnn/cnn_member.mojo module note): one 1 x 2 x 2 image a row, kernel 3, pool 2,
    batch 8, 2 iterations, no shuffle, adam (rate 0.01, momentum 0.9, betas 0.9 / 0.999, eps 1e-8), seeds 7, one
    conv block of 2 channels."""
    var words: List[Float64] = [
        0.0, 1.0, 2.0, 2.0, 3.0, 2.0, 8.0, 2.0, 0.0, 1.0, 0.0, 0.01, 0.9, 0.9, 0.999, 1e-8, 0.0, 0.0,
        7.0, 0.0, 0.0, 7.0, 0.0, 1.0, 2.0,
    ]
    return words^


def _f32_words(values: List[Float32]) -> List[UInt32]:
    var out = List[UInt32](capacity=len(values))
    for i in range(len(values)):  # driver-loop: over the fixture's words (small)
        out.append(bitcast[DType.uint32](values[i]))
    return out^


def _codes() -> List[UInt32]:
    """Two classes, alternating by row (both in every fold and hold-out of the fixture)."""
    var out = List[UInt32](capacity=_ROWS)
    for i in range(_ROWS):  # driver-loop: over the fixture's rows (small)
        out.append(UInt32(i % 2))
    return out^


struct _Arm(Movable):
    var blocks: List[List[UInt32]]
    var pin_kept: Int

    def __init__(out self):
        self.blocks = List[List[UInt32]]()
        self.pin_kept = 0


def _export(plan: MemberPlan, state: Int, block: Int) raises -> List[UInt32]:
    var call = member_call_of(plan, state)
    call.block = block
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var words = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var out = List[UInt32](capacity=call.dst.rows * call.dst.cols)
    for i in range(call.dst.rows * call.dst.cols):  # driver-loop: over the exported block's words (small)
        out.append(words[i])
    return out^


struct _Kind(Movable):
    """One kind's fit of the fold (cases 3..9): its family's plan words, X's steps, the target's dtype and class
    count (0: a regressor), the fit's option words (empty: the plain FIT) and the fitted blocks compared."""
    var name: String
    var family: Int
    var words: List[Float64]
    var steps: Int
    var classes: Int
    var options: List[Float64]
    var blocks: List[Int]

    def __init__(out self, name: String, family: Int, var words: List[Float64], steps: Int, classes: Int,
                 var options: List[Float64], var blocks: List[Int]):
        self.name = name
        self.family = family
        self.words = words^
        self.steps = steps
        self.classes = classes
        self.options = options^
        self.blocks = blocks^


def _fit_arm(plan: MemberPlan, kind: _Kind, x: List[Float32], y: List[UInt32], indexed: Bool, scope: Int,
             pin: Int) raises -> _Arm:
    """One fit of the fold: `indexed` the whole X and y plus the fold's int32 row numbers, else the fold's rows as
    plain host words (gathered here)."""
    var index = _fold()
    var x_plain = List[Float32](capacity=_FOLD * _D)
    var y_plain = List[UInt32](capacity=_FOLD)
    for r in range(_FOLD):  # driver-loop: over the fixture's fold rows (small)
        var row = Int(index[r])
        for c in range(_D):  # driver-loop: over one row's words (small)
            x_plain.append(x[row * _D + c])
        y_plain.append(y[row])
    var y_dtype = MEMBER_I32 if kind.classes > 0 else MEMBER_F32
    var arm = _Arm()
    var call = member_new(plan)
    try:
        if indexed:
            call.x = MemberMatrix(Int(x.unsafe_ptr()), _ROWS, _D)
            call.y = MemberMatrix(Int(y.unsafe_ptr()), _ROWS, 1, y_dtype)
            call.row_index = MemberMatrix(Int(index.unsafe_ptr()), _FOLD, 1, MEMBER_I32)
        else:
            call.x = MemberMatrix(Int(x_plain.unsafe_ptr()), _FOLD, _D)
            call.y = MemberMatrix(Int(y_plain.unsafe_ptr()), _FOLD, 1, y_dtype)
        call.x.steps = kind.steps
        if kind.classes > 0:
            call.classes = kind.classes
        if len(kind.options) > 0:
            call.flags |= MEMBER_FIT_OPTIONS
            call.params = Int(kind.options.unsafe_ptr())
            call.param_count = len(kind.options)
        call.scope = scope
        call.pin = pin
        _ = member_call(plan.member, MEMBER_OP_FIT, call)
        arm.pin_kept = call.pin_kept
        for b in range(len(kind.blocks)):  # driver-loop: over the compared blocks (small)
            arm.blocks.append(_export(plan, call.state, kind.blocks[b]))
    finally:
        member_free(plan, call)
    _ = len(index) + len(x_plain) + len(y_plain) + len(x) + len(y) + len(kind.options)
    return arm^


def _same(a: _Arm, b: _Arm, what: String) raises:
    require(len(a.blocks) == len(b.blocks), what + ": the compared blocks")
    for k in range(len(a.blocks)):  # driver-loop: over the compared blocks (small)
        var label = what + ": fitted block " + String(k)
        require(len(a.blocks[k]) == len(b.blocks[k]) and len(a.blocks[k]) > 0, label + " size")
        for i in range(len(a.blocks[k])):  # driver-loop: over the block's words (small)
            require(a.blocks[k][i] == b.blocks[k][i], label + " bits")


def _kind_case(kind: _Kind) raises:
    """Cases 3..9 (module note)."""
    var plan = _plan(kind.family)
    plan.params = kind.words.copy()
    if kind.classes > 0:
        plan.classes = kind.classes
    var name = kind.name
    var x = _uniform(20261214, _ROWS * _D)
    var y: List[UInt32]
    if kind.classes > 0:
        y = _codes()
    else:
        y = _f32_words(_uniform(20261215, _ROWS))
    var plain = _fit_arm(plan, kind, x, y, False, MEMBER_SCOPE_NONE, 0)
    var host_index = _fit_arm(plan, kind, x, y, True, MEMBER_SCOPE_NONE, 0)
    _same(host_index, plain, name + ": host row index vs plain fold rows")
    var store = plan.route.fifth
    var live_before = arena_cache_live(store)
    var scope = arena_scope_new(0)
    try:
        var scoped = _fit_arm(plan, kind, x, y, True, scope, 1)
        _same(scoped, host_index, name + ": device fold under a resident scope vs host row index")
        require(scoped.pin_kept == 1, name + ": the scoped fit keeps X with the caller's pin")
        require(arena_cache_live(store) == live_before + 1, name + ": only the scope's X stays in the store")
    finally:
        _ = arena_scope_close(scope)
    require(arena_cache_live(store) == live_before, name + ": the scope's close frees X from the store")
    _ = len(x) + len(y)


def _kind(which: Int) -> _Kind:
    """The kind of case `which` (3..9, module note). Blocks: MLP params and loss curve (MEMBER_BLOCK_FAMILY, + 2);
    recurrent params and loss curve (+ 0, + 1), with the validation curve (+ 2) under early stopping; CNN epoch
    curve, minibatch losses and the first conv weights (+ 0, + 1, + 2)."""
    if which == 3:
        return _Kind("MLPRegressor", MEMBER_FAMILY_MLP, _mlp_words(False), 0, 0, List[Float64](), _blocks(0, 2, 0))
    if which == 4:
        return _Kind("MLPClassifier", MEMBER_FAMILY_MLP, _mlp_words(True), 0, 2, List[Float64](), _blocks(0, 2, 0))
    if which == 5:
        return _Kind("RNNRegressor plain FIT", MEMBER_FAMILY_SEQUENCE, _rnn_words(False, 0), _STEPS, 0,
            List[Float64](), _blocks(0, 1, 0))
    if which == 6:
        return _Kind("RNNRegressor C form, early stopping", MEMBER_FAMILY_SEQUENCE, _rnn_words(False, 0), _STEPS, 0,
            _rnn_c_words(False, True), _blocks(0, 1, 2))
    if which == 7:
        return _Kind("GRURegressor option words", MEMBER_FAMILY_SEQUENCE, _rnn_words(False, 3), _STEPS, 0,
            _rnn_option_words(), _blocks(0, 1, 0))
    if which == 8:
        return _Kind("LSTMClassifier C form", MEMBER_FAMILY_SEQUENCE, _rnn_words(True, 2), _STEPS, 2,
            _rnn_c_words(True, False), _blocks(0, 1, 0))
    return _Kind("CNNClassifier", MEMBER_FAMILY_CNN, _cnn_words(), 0, 2, List[Float64](), _blocks(0, 1, 2))


def _blocks(first: Int, second: Int, third: Int) -> List[Int]:
    """The compared block ids MEMBER_BLOCK_FAMILY + `first`, + `second` and, when `third` > 0, + `third`."""
    var out = List[Int](capacity=3)
    out.append(MEMBER_BLOCK_FAMILY + first)
    out.append(MEMBER_BLOCK_FAMILY + second)
    if third > 0:
        out.append(MEMBER_BLOCK_FAMILY + third)
    return out^


def _case(which: Int) raises:
    if which == 0:
        _route_case(MEMBER_FAMILY_MLP)
    elif which == 1:
        _route_case(MEMBER_FAMILY_SEQUENCE)
    elif which == 2:
        _route_case(MEMBER_FAMILY_CNN)
    else:
        _kind_case(_kind(which))


def test_seq_member_scope() raises:
    check_cases_serial("seq_member_scope", CASES, _case)


def main() raises:
    var suite = TestSuite()
    suite.test[test_seq_member_scope]()
    suite^.run()
