# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ITERATIVEIMPUTER META KIND's RUN (lane ENS2, wave 6: step 2 of the IterativeImputer conversion; the
resume point is in pyout-w4-L7-RESULT.md `# wave 6d`). The kind is core/ensemble_member.mojo `META_ITERIMP`;
this file holds its request boxes and its FIT / TRANSFORM bodies, which run the door's typed RUN
(x_prep/iterimp_run.mojo: the same functions, programs, stages and order the door runs) over the Python-free
runner x_prep/iterimp_native_runner.mojo instead of the door's `_DoorRunner`
(bindings/prep_iterimp_native_door.mojo). No Python (tools/python_free_dirs.sh); it imports no member store, so
core/ensemble_member.mojo imports it without a cycle.

WHAT MOVED, door file:line (bindings/prep_iterimp_native_door.mojo at ececfa32c1) beside this file:
  * the built-in ridge fit: door `_fit_transform` :688-711 (`iterimp_fit`, then PACK reads the rounds arena
    and the result) = `meta_iterimp_fit` (not `has_member`): `iterimp_fit`, the rounds and result words handed
    to the caller (`MetaIterImpOut`), who copies or wraps them as the door's `_take1` / `_take2` did;
  * a supplied estimator: door :714-753 = `meta_iterimp_fit` (`has_member`): `iterimp_prepare`; fewer than two
    kept features `iterimp_initial_only` (door :718-727, the estimator never admitted nor fitted); else the
    door's `_member` admission (door :729), which the adapter makes BEFORE this FIT and whose refusal it keeps
    (`admitted` False): the FIT then stops after the prologue (`stopped`), and the adapter raises the words
    after the initial PACK, where the door raised them; else the classifier's code type asked once (door
    `_member` :582-587, the same query over the same kept count) and `iterimp_member_rounds`; the step states
    stay in the box's `fit.states`, the CALLER's (audit lane AIMP, wave 6: as the door's rounds left them to
    its PACK): the adapter's PACK hands each to its step estimator (`member_held_adopt`, door :642, :662) and
    frees the rest (`iterimp_member_free`, door :749), so a step estimator owns its fitted state and a refit
    of it is seen by the next transform, as before;
  * transform: door `_transform` :1031-1044 (`iterimp_transform` over the fitted vectors' addresses the adapter
    reads per call, door `_steps` :757) and :1006-1030 (`iterimp_member_transform` over the steps the adapter
    read this call, the door's `_held_steps` :875, BORROWED by a per-call META state:
    core/ensemble_member.mojo `meta_iterimp_adopt`) = `meta_iterimp_transform`.
Per site: loop = one public fit / transform (its programs one after the other, serial by nature: each reads
what the one before wrote, x_prep/iterimp_run.mojo module note); per round, feature and row: the RUN's own work,
nothing added (the same RUN functions).

THE RESULT: the door returned `_take2` of the result's arena (a copy of the rows in the common case; the whole
storage itself, or a view of a large mapped one, without a copy). Here the result's arena and output store are
handed to the caller (`MetaIterImpOut`, from `IterImpNativeRunner.keep`), who copies where the door copied and
keeps them in a per-call result state where the door did not (core/ensemble_member.mojo
`meta_iterimp_keep_result`). A handed `MetaIterImpOut` is the caller's to free (`free`).
"""
from core.abi.abi_core import MemberPlan, MemberCall, member_output_dtype, MEMBER_OP_PREDICT
from core.member_dtypes import MEMBER_I32
from x_prep.prep_encode_prog_run import OUT_MARK
from x_prep.iterimp_run import (
    IterImpFit, IterImpFitted, IterImpApply, IterImpApplied, IterImpMember, IterImpMemberFit,
    iterimp_fit, iterimp_prepare, iterimp_initial_only, iterimp_member_rounds,
    iterimp_member_transform, iterimp_transform, II_NONE,
)
from core.meta_iterimp_words import IterImpHeldStep  # audit layer-ens: moved from x_prep/iterimp_run.mojo
from x_prep.iterimp_native_runner import IterImpNativeRunner, iterimp_words_free
from core.io.io_core import MemberHandoff  # audit w1027a: the slot a FIT's run leaves its result in (`kept`)

# (lane seams, 2026-12-10: META_ITERIMP_BOX, the request box's `MemberCall.param_count`, moved unchanged to
# core/meta_iterimp_words.mojo, where the META member and the owner name it.)

comptime _MetaCall = MutPointer[MemberCall, MutUntrackedOrigin]


struct MetaIterImpOut(Copyable, Movable):
    """Run words handed to the caller: a kept arena (`arena`, `arena_words` float32 words) and its output store
    (`store`, `store_words`; 0: none), both from libc `calloc` (x_prep/iterimp_native_runner.mojo
    `iterimp_words`), and the result inside them: (`rows`, `cols`) float32 words at word `offset` of the arena,
    or the store when `offset` is OUT_MARK (the door's `_take1` / `_take2` rule). Empty: `arena` 0."""
    var arena: Int
    var arena_words: Int
    var store: Int
    var store_words: Int
    var offset: Int
    var rows: Int
    var cols: Int

    def __init__(out self):
        self.arena = 0
        self.arena_words = 0
        self.store = 0
        self.store_words = 0
        self.offset = 0
        self.rows = 0
        self.cols = 0

    def address(self) -> Int:
        """The result's first word (the store's for an output-region result)."""
        if self.offset == OUT_MARK:
            return self.store
        return self.arena + 4 * self.offset

    def storage_words(self) -> Int:
        """The word count of the storage the result sits in (the door's `len(storage)`)."""
        if self.offset == OUT_MARK:
            return self.store_words
        return self.arena_words

    def free(mut self):
        """Free both words (never raises); the value is empty after."""
        iterimp_words_free(self.arena)
        iterimp_words_free(self.store)
        self.arena = 0
        self.store = 0


def _hand(mut runner: IterImpNativeRunner, handle: Int, offset: Int, rows: Int, cols: Int) -> MetaIterImpOut:
    """The words of run `handle` taken out of the runner (it no longer frees them), with the result's place."""
    var out = MetaIterImpOut()
    if handle == II_NONE or handle < 0 or handle >= len(runner.arenas):
        return out^
    out.arena_words = runner.arena_words[handle]
    out.store_words = runner.store_words[handle]
    var kept = runner.keep(handle)
    out.arena = kept[0]
    out.store = kept[1]
    out.offset = offset
    out.rows = rows
    out.cols = cols
    return out^


struct MetaIterImpFitBox(Movable):
    """One IterativeImputer FIT (`MemberCall.params`, `param_count` META_ITERIMP_BOX). The caller's UNPACK
    fills `request` (the door's `_fit_request` / `_initial_request`, door :340-398) and, for a supplied estimator
    (`has_member`), `member` (the door's `_member` words, door :493-600, `code_dtype` asked here) or, when that
    admission refused (`admitted` False), nothing: the caller keeps its words. The FIT answers `fitted` (the
    prologue's words, and the ridge's rounds offsets), `fit` (the member rounds' words; its `states` are the
    CALLER's after the FIT: handed to the step estimators or freed with `iterimp_member_free(member, fit)`),
    `out` (the result), `rounds` (the ridge's rounds arena when it is not the
    result's: `rounds_is_out`), `stopped` (two or more kept features with a refused admission: the prologue
    only, no result)."""
    var request: IterImpFit
    var member: IterImpMember
    var has_member: Bool
    var admitted: Bool
    # The GIL bits the state answers (CAPABILITIES) for its transforms: MEMBER_GIL_DOOR when every call may run
    # with the GIL released (the ridge; a supplied kind with MEMBER_GIL_FREE or MEMBER_GIL_DOOR), else 0.
    var gil: Int
    var fitted: IterImpFitted
    var fit: IterImpMemberFit
    var out: MetaIterImpOut
    var rounds: MetaIterImpOut
    var rounds_is_out: Bool
    var stopped: Bool
    # A member FIT that raised after its prologue: `fitted` holds the prologue's words (the caller writes the
    # initial imputer's attributes before it raises, as the door did).
    var prologue_done: Bool
    # THE FIT'S OWN OUTPUT IN A SLOT (audit w1027a; core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT). `want_slot` (in): the
    # caller's next step reads the result on the device. `kept` (out): the slot of `out.rows` x `out.cols` words the
    # run made and left the result in (x_prep/iterimp_native_runner.mojo), the CALLER's from the FIT's return (freed
    # with `member_handoff_free`); not given when the run made none (the result is `out`'s host words alone)
    var want_slot: Bool
    var kept: MemberHandoff
    # (lane w1132c) `into`: the id of the slot the caller handed for the fit's own output (-1: none); `unread`: a plain fit,
    # whose imputation nobody asks for: it does not come home (`IterImpNativeRunner.unread`)
    var into: Int
    var unread: Bool

    def __init__(out self, var request: IterImpFit, var member: IterImpMember, has_member: Bool, admitted: Bool,
                 gil: Int):
        self.prologue_done = False
        self.want_slot = False
        self.kept = MemberHandoff()
        self.into = -1
        self.unread = False
        self.request = request^
        self.member = member^
        self.has_member = has_member
        self.admitted = admitted
        self.gil = gil
        self.fitted = IterImpFitted()
        self.fit = IterImpMemberFit()
        self.out = MetaIterImpOut()
        self.rounds = MetaIterImpOut()
        self.rounds_is_out = False
        self.stopped = False


struct MetaIterImpApplyBox(Movable):
    """One IterativeImputer TRANSFORM (`MemberCall.params`, `param_count` META_ITERIMP_BOX): `request` (the
    door's `_apply_request` :958, with the ridge's fitted vectors' addresses read per call, door `_steps` :757),
    `rng` the fitted `_rng` word (in; out: as the member draws advanced it, door :1021), and the answers `out`
    (the result) and `post_step` (the ridge's posterior step count to store, door :1043)."""
    var request: IterImpApply
    var rng: UInt64
    var out: MetaIterImpOut
    var post_step: Int
    # (lane w1132c) THE ANSWER IN THE CALLER'S SLOT: `into` its id (-1: `out`'s host words); `there`: `IterImpMember.there`
    var into: Int
    var there: Bool

    def __init__(out self, var request: IterImpApply, rng: UInt64):
        self.into = -1
        self.there = False
        self.request = request^
        self.rng = rng
        self.out = MetaIterImpOut()
        self.post_step = 0


def _runner_call(call: _MetaCall) -> MemberCall:
    """The runner's own call words (MemberCall is not copyable): the META call's route (the x_prep route of the
    operation's image: `route.flags`, `route.second`), X, its fold's row index, the caller's scope and X's pin
    token, the words x_prep/iterimp_native_runner.mojo reads."""
    var c = MemberCall(call[].route, call[].state)
    c.x = call[].x
    c.row_index = call[].row_index
    c.scope = call[].scope
    c.pin = call[].pin
    c.pin_kept = call[].pin_kept
    return c^


comptime _FitBoxPtr = MutPointer[MetaIterImpFitBox, MutUntrackedOrigin]
comptime _ApplyBoxPtr = MutPointer[MetaIterImpApplyBox, MutUntrackedOrigin]


# (audit lane AIMP, wave 6: `_keep_steps`, which made the META state own the member rounds' step states, is
# deleted: the states stay the caller's in `box.fit.states`, as the door's rounds left them to its PACK.)


def meta_iterimp_fit(call: _MetaCall, box: _FitBoxPtr) raises:
    """FIT (module note). The member rounds' step states are left in `box.fit.states`, the caller's. Every run
    word the FIT does not hand out is freed on every path; a failure frees the step states made so far
    (`iterimp_member_rounds`). The answers are built in locals and moved into the box (one reference to each
    of the box's fields per call)."""
    var runner = IterImpNativeRunner(_runner_call(call))
    try:
        var n = box[].request.n
        if box[].want_slot:
            runner.want_rows = n  # audit w1027a: the run that writes the result leaves it in a slot it makes
        runner.into_slot = box[].into
        runner.unread = box[].unread
        if not box[].has_member:
            # door `_fit_transform` :688-711
            var fitted = iterimp_fit(runner, box[].request)
            var rounds = fitted.rounds
            var out_handle = fitted.out_handle
            box[].out = _hand(runner, out_handle, fitted.out_offset, n, fitted.cols)
            swap(box[].kept, runner.kept)  # (the caller's from here; nothing when the run made no slot)
            if rounds != II_NONE:
                if rounds == out_handle:
                    box[].rounds_is_out = True
                else:
                    box[].rounds = _hand(runner, rounds, 0, 0, 0)
            box[].fitted = fitted^
            return
        # door :714-753
        var fitted = IterImpFitted()
        var plan = iterimp_prepare(runner, box[].request, fitted)
        var dk = len(fitted.keep)
        if dk < 2:
            iterimp_initial_only(runner, box[].request, plan, fitted)
            box[].out = _hand(runner, fitted.out_handle, fitted.out_offset, n, fitted.cols)
            swap(box[].kept, runner.kept)  # (audit w1027a, as the ridge's above)
            box[].fitted = fitted^
            return
        if not box[].admitted:
            box[].stopped = True
            box[].fitted = fitted^
            return
        var member = box[].member.copy()
        var fit = IterImpMemberFit()
        try:
            if member.classifier:
                # door `_member` :582-587: the element type of the predicted codes, asked once (two classes
                # stand in for the steps' counts: the type is the kind's)
                var two = member.plan.copy()
                two.classes = 2
                member.code_dtype = member_output_dtype(two, MEMBER_OP_PREDICT, max(dk - 1, 1), 1, MEMBER_I32)
            iterimp_member_rounds(runner, box[].request, plan, fitted, member, fit)
        except error:
            # The door wrote the initial imputer's attributes BEFORE its rounds (`_pack_initial` :716): the
            # prologue's words go to the caller, which writes them before it raises this error.
            box[].fitted = fitted^
            box[].prologue_done = True
            swap(box[].fit.notices, fit.notices)  # the warnings of the steps up to the refusal
            raise error^
        box[].out = _hand(runner, fit.out_handle, fit.out_offset, n, fit.cols)
        swap(box[].kept, runner.kept)  # (audit w1027a, as the ridge's above)
        box[].member = member^
        box[].fit = fit^
        box[].fitted = fitted^
    finally:
        # THE PIN RULE: the caller returns X's reference unless a scope cache kept it during a run.
        if runner.call.pin_kept != 0:
            call[].pin_kept = runner.call.pin_kept
        runner.free_all()


def meta_iterimp_transform(call: _MetaCall, box: _ApplyBoxPtr, steps: List[IterImpHeldStep],
                           has_member: Bool) raises:
    """TRANSFORM (module note): the ridge's steps are `box.request.steps` (the fitted vectors' addresses the
    caller read this call); a supplied estimator's are the META state's `steps` (borrowed: the states the
    caller read this call). The result is handed out."""
    var runner = IterImpNativeRunner(_runner_call(call))
    try:
        var applied = IterImpApplied(II_NONE, 0, 0, 0)
        runner.into_slot = box[].into
        if has_member:
            # door :1018-1030
            var rng = box[].rng
            applied = iterimp_member_transform(runner, box[].request, steps, rng, box[].there)
            box[].rng = rng
        else:
            # door :1031-1044
            applied = iterimp_transform(runner, box[].request)
        box[].post_step = applied.post_step
        box[].out = _hand(runner, applied.out_handle, applied.out_offset, box[].request.n, applied.cols)
    finally:
        if runner.call.pin_kept != 0:
            call[].pin_kept = runner.call.pin_kept
        runner.free_all()
