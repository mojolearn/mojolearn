# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE CHAIN OF WHOLE STEPS (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f), C9: "existing
classical ml uses the composition parts so we don't have duplicate code"): how an estimator that runs other estimators in
order (Pipeline first) hands a step's answer to the next step. A Session's estimator node (autograd/member_node.mojo)
calls a member through the library's C functions, because it may lie in another unit; a meta-estimator holds its nested
members' plans, whose `member` is the resolved entry itself (core/member_abi.mojo `member_call`: one indirect call). Both
are the same node, a target resolved once and called once a step; this module is the part between two such calls.

  ChainStep, MemberChain       the fitted steps in order, RESOLVED ONCE when the carrier's state is made: each step's
                               plan and mask, whether every step runs on one device image, and whether the block a step
                               hands on may stay on the device (THE DEVICE HAND-OFF, core/member_device_io.mojo)
  member_chain_on_device       whether this fit or call hands blocks on the device: the image's store is published (one
                               question a fit or call; the rest is resolved)
  member_step_through          a block through one fitted step's TRANSFORM or INVERSE_TRANSFORM, as a hand-off slot or a
                               host block
  member_step_width            the columns a fitted member's answer has, a step that kept none counted 0
  member_step_dtype            the element type of a fitted member's answer
  member_step_into             a fitted member's answer as float32 rows at the caller's words
  member_step_block            a fitted member's answer as a new float32 host block
  member_step_writes_csr       whether a fitted step hands its block on as a CSR; member_chain_settle, of a loaded chain
  member_step_csr              a step's TRANSFORM that is a sparse matrix, as the CSR the next step reads
  member_step_entries          the last step's, as the carrier's own asker takes it
  member_fit_csr               a step's FIT and that CSR of the training rows, in one pass over them
  member_fit_sparse            a composition's FIT and its own training output, as that CSR where its fit made it one
  member_step_texts            the first step's TRANSFORM of a table with columns of texts
  member_step_answer           the last step's TRANSFORM as the carrier's fit_transform answers it
  member_fit_answered          a member's FIT and its own training output, where that is not its TRANSFORM
  member_fit_slotted           the same, left in a slot the fit makes for a next step that reads it on the device
  member_step_no_column        scikit-learn's refusal of a block of no column by the step that reads it
  member_steps_free            the states of a failed fit freed
  member_step_notices          one step's fit warnings, kept with the step's plan index
  member_steps_refused         the warnings of the step whose fit refused

A step's float32 answer is the next step's X as it is; another dtype is rounded once to float32 (core/member_convert.mojo),
the rounding the next estimator's own admission makes when the steps are run by hand, so a chain's bits are the single
calls'.

CARE: everything here runs once per step of a fit or of a call, never per row, element or iteration (the one pass over
rows is `member_convert`'s, for an answer that is not float32). State: none (a carrier's state keeps its `MemberChain`)."""
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_free, member_outputs_of,
    MEMBER_DTYPE_UNSAID, MEMBER_OP_FIT, MEMBER_OP_TRANSFORM,
)
from core.abi.abi_nested import member_call_staged
from core.member_dtypes import MEMBER_F32
# lane w1196: `member_step_through`
from core.member_dtypes import MEMBER_F64
from core.abi.abi_core import MEMBER_HOME_HANDOFF
from core.abi.abi_fit_output import MEMBER_SLOT_UNMADE  # lane w1027: `member_fit_slotted`
from core.abi.abi_finite import member_x_told  # `member_step_answer`
from core.device_route import DEVICE_CPU  # audit w1042a: `_host_block`
from core.member_convert import member_convert
from core.resident_upload_count import handoff_counts, handoff_host_block_note_at
from core.io.io_core import (
    MemberHandoff, member_device_x, member_device_dst, member_is_handoff, member_handoff_new, member_handoff_route,
    member_handoff_routes_match, member_handoff_read_view,
)
from core.io.io_fit_output import member_slot_unmade, member_handoff_adopt  # lane w1027: `member_fit_slotted`
from core.member_families import MEMBER_FAMILY_ENSEMBLE  # (a composition: its fit decides what it answers)
from core.member_dtypes import member_dtype_bytes
from core.member_predict_dst import MemberLeft, member_handoff_floats  # lane w1196: `member_step_through`
from core.member_notices import member_notices_take
from core.abi.abi_chain import MEMBER_WRITES_CSR, MEMBER_FIT_WRITES_CSR, MEMBER_TAKES_NO_COLUMN  # lane w1131: a kind's words
from core.abi.abi_sparse import MEMBER_CAN_X_CSR, MEMBER_DEVICE_DST_CSR
from core.abi.abi_sparse import MEMBER_OUTPUTS_ENTRIES, MEMBER_OUTPUTS_ENTRIES_F32  # lane w1108: a composition's own word for a CSR it writes
from core.member_csr_x import (
    CsrSlots, CsrStep, member_csr_mark, csr_in_slots, csr_own_dst, csr_slots_asked, csr_step_dst,
)
from core.result_array import ResultArray
from core.sparse_result import dense_result_take


@fieldwise_init
struct ChainStep(ImplicitlyCopyable, Movable):
    """One fitted step of a chain."""
    #: its number among the carrier's steps (what a refusal or a notice says) and its plan among the carrier's plans
    var step: Int
    var plan: Int
    var mask: Int
    #: the next step reads this one's block on the device at a FIT (its own FIT and, when it hands on too, its TRANSFORM),
    #: and at a call that transforms it on (its TRANSFORM)
    var fit_slot: Bool
    var call_slot: Bool
    #: this step's transform is a sparse matrix (`MemberPlan.answers_sparse`) that its member writes as a CSR when it is
    #: given no dst, and the next step reads one (MEMBER_CAN_X_CSR): the block may be handed on as a CSR, at a fit and at a
    #: call (a composition's where its fit decided so: `writes`)
    var csr: Bool
    #: that block may stay on the device: this step leaves it in slots (MEMBER_DEVICE_DST_CSR) and the next one reads it
    #: there, at a FIT and at a call that transforms it on (`fit_slot`, `call_slot` say the same of a dense block); the last
    #: step's reading at a call is the carrier's to add (`member_step_csr`'s `there`)
    var csr_there: Bool
    #: its FIT answers that CSR of the training rows too, from the one pass over them (a text vectorizer: `member_fit_csr`)
    var csr_fit: Bool
    #: the fitted step hands its block on as a CSR: asked once, when its fit or its load is done (`member_step_writes_csr`,
    #: `member_chain_settle`), and read by every call after it
    var writes: Bool


struct MemberChain(Copyable, Movable, Defaultable):
    """The fitted steps of a carrier, in order, and whether every one runs on one GPU image."""
    var steps: List[ChainStep]
    var linked: Bool
    #: where a chain with a step on a GPU route counts the blocks it hands on in host memory, and where its carrier reads
    #: them (core/resident_upload_count.mojo `handoff_counts`): resolved once with the chain (lane w1086a2; before, every
    #: such block and every read looked the process's table up by its name). 0: no step on a GPU, nothing is counted.
    var counts: Int

    def __init__(out self):
        self.steps = List[ChainStep]()
        self.linked = False
        self.counts = 0

    @always_inline
    def last(self) -> Int:
        """The place of the last fitted step (-1: none)."""
        return len(self.steps) - 1


@always_inline
def member_writes_csr(plan: MemberPlan, mask: Int) -> Bool:
    """A step made to answer a sparse matrix (`MemberPlan.answers_sparse`) whose kind DECLARES that its member writes that
    matrix as a CSR (`mask`, the step's kind-exact mask: core/member_abi.mojo MEMBER_WRITES_CSR; lane w1131: the chain
    named the classes that do, so a class more was an edit of the chain). Two tests. (A composition that answers one says so
    once it is fitted: `member_step_writes_csr`.)"""
    return plan.answers_sparse and (mask & MEMBER_WRITES_CSR) != 0


#: a composition's word that it writes its sparse answer's entries, for a step that reads them as float32
comptime STEP_ENTRIES = MEMBER_OUTPUTS_ENTRIES | MEMBER_OUTPUTS_ENTRIES_F32


@always_inline
def member_entries_said(plan: MemberPlan, mask: Int, asked: MemberCall, bits: Int = MEMBER_OUTPUTS_ENTRIES) -> Bool:
    """After an OUTPUTS ask of TRANSFORM (`asked`) of a fitted member (of the kind-exact `mask`) whose answer is a sparse
    matrix: it writes that matrix's entries itself, given no dst. A class that always does, or a composition that said so of
    this fit (a Pipeline by its last step, a FeatureUnion or a ColumnTransformer by its entries); with `bits` STEP_ENTRIES,
    for a reader of float32 too. Two tests."""
    return member_writes_csr(plan, mask) or (plan.answers_sparse and (asked.dst.dtype & bits) != 0)


def member_step_writes_csr(at: ChainStep, plan: MemberPlan, state: Int) raises -> Bool:
    """The step `at`, just fitted or loaded, hands its block on as a CSR: it may (`ChainStep.csr`), and a composition's fit
    decided so (lane w1108: a ColumnTransformer's answer is sparse or dense by its fit's rows). One test for a step that
    hands on dense rows, two for a class of one step, one OUTPUTS question for a composition. The carrier keeps the answer
    (`ChainStep.writes`): once a fit or a load, never a call."""
    if not at.csr:
        return False
    if plan.family != MEMBER_FAMILY_ENSEMBLE:
        return True
    var asked = member_call_of(plan, state)
    _ = member_outputs_of(plan, asked, MEMBER_OP_TRANSFORM)
    return (asked.dst.dtype & STEP_ENTRIES) != 0


def member_chain_settle(mut chain: MemberChain, plans: List[MemberPlan], states: List[Int]) raises:
    """`ChainStep.writes` of every step that hands a block on, asked of the fitted states a load gave the carrier. Once a
    load (a fit's are asked as each step is fitted)."""
    for i in range(chain.last()):  # small-loop(the steps before the last, once per load)
        chain.steps[i].writes = member_step_writes_csr(chain.steps[i], plans[chain.steps[i].plan],
                                                       states[chain.steps[i].plan])


def member_chain_resolve(plans: List[MemberPlan], masks: List[Int], numbers: List[Int],
                         indices: List[Int]) -> MemberChain:
    """The chain whose fitted steps are the carrier's steps `numbers`, on its plans `indices`. Once, when the carrier's
    state is made."""
    var chain = MemberChain()
    var n = len(numbers)
    chain.linked = n > 1
    var counted = False
    for k in range(n):  # small-loop(the steps, once per state made)
        var u = indices[k]
        counted = counted or plans[u].route.device != DEVICE_CPU
        var one = ChainStep(numbers[k], u, masks[u], False, False, False, False, False, False)
        if k + 1 < n:
            var after = masks[indices[k + 1]]
            # (a composition that may answer a sparse matrix says at each fit whether it does: `member_step_writes_csr`)
            one.csr = (member_writes_csr(plans[u], masks[u]) or (plans[u].answers_sparse and plans[u].family == MEMBER_FAMILY_ENSEMBLE)
                       ) and (after & MEMBER_CAN_X_CSR) != 0
            one.csr_there = one.csr and (masks[u] & MEMBER_DEVICE_DST_CSR) != 0
            one.csr_fit = one.csr and (masks[u] & MEMBER_FIT_WRITES_CSR) != 0
            one.call_slot = member_device_x(after, MEMBER_OP_TRANSFORM)
            one.fit_slot = member_device_x(after, MEMBER_OP_FIT) and (k + 2 == n or one.call_slot)
        if k > 0 and not member_handoff_routes_match(plans[indices[0]].route, plans[u].route):
            chain.linked = False
        chain.steps.append(one)
    if counted:
        chain.counts = handoff_counts()  # one named-slot read a state made, for every block and read after it
    return chain^


def member_chain_on_device(chain: MemberChain, plans: List[MemberPlan]) -> Bool:
    """Whether this fit or call hands blocks between its steps on the device. One store question for a chain on one GPU
    image, one test for every other."""
    return chain.linked and member_handoff_route(plans[chain.steps[0].plan].route)


@always_inline
def member_step_width(plan: MemberPlan, mut asked: MemberCall, operation: Int) raises -> Int:
    """The columns a fitted member's `operation` answers (one OUTPUTS question; `asked` then says the dtype too). Lane
    w696b: a member whose fit kept NO column (a feature selector's n x 0) says the word MEMBER_COLS_ZERO_WIDTH = -2,
    which is 0 columns here: summed or sized as it is, a union was two columns narrower than its blocks and a block had
    a negative width. ONE BODY: a chain's steps, a union's entries (ensemble/meta_union_run.mojo) and
    TransformedTargetRegressor's targets."""
    return max(member_outputs_of(plan, asked, operation), 0)


@always_inline
def member_step_dtype(asked: MemberCall) -> Int:
    """The element type of the operation an OUTPUTS call `asked`, float32 for a member that says none. ONE BODY for
    every carrier that writes a nested member's answer. One compare."""
    return asked.out_dtype if asked.out_dtype != MEMBER_DTYPE_UNSAID else MEMBER_F32


@always_inline
def member_step_into(plan: MemberPlan, mut t: MemberCall, operation: Int, n: Int, k: Int, dtype: Int, dst: Int) raises:
    """The staged call `t` (its x set) of a fitted member's `operation` written as float32 rows (n x k) at `dst`, the
    caller's words: a float32 output there itself, another dtype in its own type, rounded once (`member_convert`), as the
    next estimator's C admission rounds it. ONE BODY: a chain's blocks (`member_step_block`) and a nested regressor's
    predictions (ensemble/nested_regressor_entry.mojo)."""
    if dtype == MEMBER_F32:
        t.dst = MemberMatrix(dst, n, k, MEMBER_F32)
        _ = member_call(plan.member, operation, t)
        return
    var wide = List[Int64](length=max(n * k, 1), fill=Int64(0))  # 8 bytes per element: any member dtype fits
    t.dst = MemberMatrix(Int(wide.unsafe_ptr()), n, k, dtype)
    _ = member_call(plan.member, operation, t)
    member_convert(Int(wide.unsafe_ptr()), dtype, k, dst, MEMBER_F32, n, k, False)
    _ = len(wide)  # written by the member and read by the rounding above


@always_inline
def member_step_block(plan: MemberPlan, mut t: MemberCall, operation: Int, n: Int, k: Int, dtype: Int,
                      mut block: List[Float32]) raises:
    """The staged call `t` (its x set) of a fitted member's `operation` (TRANSFORM / INVERSE_TRANSFORM / PREDICT)
    written as a new float32 block of n x k (`member_step_into`). ONE BODY: a chain's host blocks
    (`member_step_through`), TransformedTargetRegressor's targets and its regressor's predictions
    (ensemble/meta_ttr_run.mojo `_through`, `ttr_predict`). Inlined, so a carrier's step is the member's call alone."""
    block = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
    member_step_into(plan, t, operation, n, k, dtype, Int(block.unsafe_ptr()))


@always_inline
def _host_block(plan: MemberPlan, counts: Int) raises:
    """The estimator of `plan` has just answered a block in host memory that the next one reads: on a GPU route it came
    down and goes up again, one count (core/resident_upload_count.mojo RUC_HANDOFF_BLOCKS) at the address its chain keeps
    (`MemberChain.counts`: one load and one atomic add; a caller with no chain hands 0 and the table is looked up, as
    every block's count was before lane w1086a2). Once a block; one compare on a CPU route."""
    if plan.route.device != DEVICE_CPU:
        handoff_host_block_note_at(counts)


def member_step_through(plan: MemberPlan, state: Int, mask: Int, operation: Int, x: MemberMatrix, device_out: Bool,
                        mut blocks: List[List[Float32]], mut slots: List[MemberHandoff],
                        counts: Int = 0, told: Int = 0) raises -> MemberMatrix:
    """`x` (a host float32 block, or a hand-off slot the step reads on the device) through the fitted step's
    TRANSFORM or INVERSE_TRANSFORM; answers the output as a view. With `device_out` (the caller planned the next step
    to read it on the device) and a step that writes this operation's float32 dst there, a hand-off slot appended to
    `slots` (the carrier's until it returns). Otherwise a new float32 block appended to `blocks`: a float32 output is
    written into the block itself; another dtype is written in its own type and rounded once (`member_convert`), as
    the next estimator's C admission rounds it. `mask` is the step's kind-exact mask. `counts`: the chain's
    (`MemberChain.counts`), for a block handed on in host memory on a GPU route. `told`: what a call that is no fit was told
    of `x` (core/member_abi.mojo `member_x_told`), which a step that asks trees of its own reads."""
    var asked = member_call_of(plan, state)  # OUTPUTS reads NEW-word params (never the call-stage words)
    # (a step that kept no column: its block is n x 0, which the carrier refuses for the next step in scikit-learn's
    # words, `member_step_no_column`)
    var k = member_step_width(plan, asked, operation)
    var dtype = member_step_dtype(asked)
    var n = x.rows
    var t = member_call_staged(plan, state)
    t.x = x
    t.flags |= told
    member_csr_mark(t)  # (a composition's own sparse X, to its first step: one bit test)
    var back = List[Float32]()
    if member_is_handoff(x) and not member_device_x(mask, operation):
        # THE FALLBACK (no chain makes it: a slot is handed only to a step that reads it on the device), counted
        back = List[Float32](length=max(n * x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(plan.route, x, Int(back.unsafe_ptr()))
        t.x = MemberMatrix(Int(back.unsafe_ptr()), n, x.cols)
    if device_out and dtype == MEMBER_F32 and member_device_dst(mask, operation):
        slots.append(member_handoff_new(plan.route, n, k))  # owned by the carrier before the call: freed on a raise
        t.dst = slots[len(slots) - 1].view()
        _ = member_call(plan.member, operation, t)
        _ = len(back)  # read by the call above
        return slots[len(slots) - 1].view()
    if device_out and dtype == MEMBER_F64 and asked.y.home == MEMBER_HOME_HANDOFF and n * k > 0:
        # (lane w1196) a step whose float64 rows stay in a slot of them, as its OUTPUTS says (core/member_handed_dst.mojo
        # `member_second_there`: a vote's and a stack's transform): each rounded there once, as the host's block is
        var wide = MemberLeft(member_handoff_new(plan.route, n, k, MEMBER_F64))
        t.dst = wide.slot.view()
        _ = member_call(plan.member, operation, t)
        _ = len(back)  # read by the call above
        slots.append(member_handoff_floats(plan.route, wide.slot))
        _ = wide.slot.given()  # read by the launch above
        return slots[len(slots) - 1].view()
    var block = List[Float32]()
    member_step_block(plan, t, operation, n, k, dtype, block)
    _host_block(plan, counts)
    _ = len(back)  # read by the call above
    var view = MemberMatrix(Int(block.unsafe_ptr()), n, k)
    blocks.append(block^)  # the List's words do not move with it
    return view


def _csr_asked(plan: MemberPlan, mut t: MemberCall, operation: Int, state: Int, n: Int, there: Bool,
               mut rows: List[CsrStep], counts: Int) raises -> MemberMatrix:
    """The staged call `t` of a step that answers a CSR of `n` rows, run with no dst: its entries in three hand-off slots
    with `there`, else in host memory, where a GPU route's block came down and goes up again (`_host_block`)."""
    var fields = List[ResultArray]()
    t.result_sink = Int(MutPointer(to=fields))  # (the member ABI's one form of a result list; read after the call)
    if there:
        var slots = CsrSlots(plan.route)
        t.dst = slots.dst()
        _ = member_call(plan.member, operation, t)
        var asked = member_call_of(plan, state)
        var k = member_step_width(plan, asked, MEMBER_OP_TRANSFORM)
        if len(fields) == 0:
            rows.append(CsrStep(slots^, n, k))
            return rows[len(rows) - 1].view()  # (its words do not move with the list)
        rows.append(CsrStep(fields^, n, k))  # (an answer with no entry, or no column: nothing was run on the device)
        return rows[len(rows) - 1].view()
    _ = member_call(plan.member, operation, t)
    var asked = member_call_of(plan, state)
    rows.append(CsrStep(fields^, n, member_step_width(plan, asked, MEMBER_OP_TRANSFORM)))
    _host_block(plan, counts)
    return rows[len(rows) - 1].view()


def member_fit_csr(plan: MemberPlan, mut fit: MemberCall, there: Bool, mut rows: List[CsrStep],
                   counts: Int = 0) raises -> MemberMatrix:
    """The FIT `fit` (its state, X and own words set) of a step whose fit answers its CSR of the training rows too
    (`ChainStep.csr_fit`), and that answer as `member_step_csr` hands it on: the rows are read once, not once more by a
    transform after the fit."""
    fit.fit_output = MEMBER_OP_TRANSFORM
    var state = fit.state
    var n = fit.x.rows
    try:
        return _csr_asked(plan, fit, MEMBER_OP_FIT, state, n, there, rows, counts)
    finally:
        fit.fit_output = 0
        fit.result_sink = 0
        fit.dst = MemberMatrix()


def member_fit_sparse(plan: MemberPlan, mut fit: MemberCall, there: Bool, mut rows: List[CsrStep],
                      mut slots: List[MemberHandoff], mut held: List[ResultArray], counts: Int = 0) raises -> MemberMatrix:
    """`member_fit_answered` of a composition whose answer may be a sparse matrix, before a step that reads a CSR (audit
    w1108a: a FeatureUnion or a ColumnTransformer that holds a TargetEncoder, a Pipeline with one before its encoder; their
    training rows were handed on as rows x columns words). The FIT decides, so it says what it answered: its CSR, which
    `rows` holds, in slots with `there` (the next step reads them on the device); or a dense answer, in a slot appended to
    `slots`, or moved to `held` (the view is then not given). One fit."""
    var fields = List[ResultArray]()
    var asked = List[CsrSlots]()
    fit.fit_output = MEMBER_OP_TRANSFORM
    fit.result_sink = Int(MutPointer(to=fields))  # (the member ABI's one form of a result list; read after the call)
    if there:
        asked.append(CsrSlots(plan.route))
        fit.dst = asked[0].dst()
    else:
        fit.dst = csr_step_dst()
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    finally:
        fit.result_sink = 0
    var answered = fit.dst
    fit.dst = MemberMatrix()
    var n = fit.x.rows
    if there and csr_in_slots(asked[0].address()):
        rows.append(CsrStep(asked.pop(), n, fit.out_cols))
        return rows[len(rows) - 1].view()  # (its words do not move with the list)
    if len(fields) == 4:  # (with `there`: an answer with no entry, for which nothing was run on the device)
        if not there:
            _host_block(plan, counts)
        rows.append(CsrStep(fields^, n, fit.out_cols))
        return rows[len(rows) - 1].view()
    if len(fields) == 1:
        _host_block(plan, counts)
        held.append(fields.pop())
        return MemberMatrix()
    if not there or not member_is_handoff(answered) or answered.rows < 1:
        raise Error("RuntimeError: mojolearn: a nested estimator kept no output of its fit")
    if answered.data == MEMBER_SLOT_UNMADE:
        return MemberMatrix(0, answered.rows, answered.cols)
    slots.append(member_handoff_adopt(plan.route, answered))
    return slots[len(slots) - 1].view()


def member_step_entries(plan: MemberPlan, state: Int, mask: Int, x: MemberCall, dst: MemberMatrix, sink: Int) raises -> Int:
    """`member_step_answer` for a carrier whose own asker takes a CSR (`dst`: core/member_csr_x.mojo `csr_answer_asked`):
    the fitted member's TRANSFORM of the rows `x.x` answered as `dst` and `sink` ask it, by the member itself; its columns.
    -1, and nothing run, for a member that writes dense rows. One OUTPUTS question."""
    var asked = member_call_of(plan, state)
    var k = member_step_width(plan, asked, MEMBER_OP_TRANSFORM)
    if not member_entries_said(plan, mask, asked, STEP_ENTRIES):
        return -1
    var t = member_call_staged(plan, state)
    t.x = x.x
    t.x_text = x.x_text
    t.x_text_info = x.x_text_info
    var back = List[Float32]()
    if member_is_handoff(x.x) and not member_device_x(mask, MEMBER_OP_TRANSFORM):
        back = List[Float32](length=max(x.x.rows * x.x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(plan.route, x.x, Int(back.unsafe_ptr()))
        t.x = MemberMatrix(Int(back.unsafe_ptr()), x.x.rows, x.x.cols)
    member_csr_mark(t)
    # (slots are asked of a member that leaves its answer in them; any other gives the fields, and its asker counts them)
    t.dst = MemberMatrix() if csr_slots_asked(dst) and (mask & MEMBER_DEVICE_DST_CSR) == 0 else dst
    t.result_sink = sink
    _ = member_call(plan.member, MEMBER_OP_TRANSFORM, t)
    _ = len(back)  # read by the call above
    return k


def member_step_csr(plan: MemberPlan, state: Int, mask: Int, x: MemberCall, there: Bool, mut rows: List[CsrStep],
                    counts: Int = 0, own: Bool = False) raises -> MemberMatrix:
    """The TRANSFORM of the rows `x.x` (and their category keys, `x.x_text`) by a fitted step whose answer is a sparse
    matrix (`ChainStep.csr`), as the CSR the next step reads: the member is given no dst and writes the entries alone
    (core/member_host_door.mojo `member_host_csr_asked`, the same answer a caller is given), which `rows` holds until the
    carrier returns. Before: rows x columns words, most of them zeros. `there` (the carrier planned the next step to read
    them on the device, `ChainStep.csr_there`): they stay there. Rows left in a hand-off slot for a step that
    transforms no such rows come home once, as in `member_step_through`. `own` (a union's entry in a caller's answer): a
    composition's values in its answer's own type, which `rows` keeps as its first field."""
    var t = member_call_staged(plan, state)
    if own:
        t.dst = csr_own_dst()
    t.x = x.x
    t.x_text = x.x_text
    t.x_text_info = x.x_text_info
    var back = List[Float32]()
    if member_is_handoff(x.x) and not member_device_x(mask, MEMBER_OP_TRANSFORM):
        back = List[Float32](length=max(x.x.rows * x.x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(plan.route, x.x, Int(back.unsafe_ptr()))
        t.x = MemberMatrix(Int(back.unsafe_ptr()), x.x.rows, x.x.cols)
    member_csr_mark(t)
    var view = _csr_asked(plan, t, MEMBER_OP_TRANSFORM, state, x.x.rows, there, rows, counts)
    _ = len(back)  # read by the call above
    return view


def member_step_texts(plan: MemberPlan, state: Int, x: MemberCall, mut blocks: List[List[Float32]],
                      counts: Int = 0) raises -> MemberMatrix:
    """`member_step_through`'s TRANSFORM for a carrier's FIRST fitted step when the carrier's X is a table with columns of
    texts (lane w938a): the step reads `x`'s rows and their category keys (`MemberCall.x_text`, on the host), and its
    answer is a new float32 host block appended to `blocks`, rounded as there. (No hand-off slot: a composition reads such
    a table, and gathers its columns, on the host.) A step after the first reads numbers and never comes here."""
    var asked = member_call_of(plan, state)
    var k = member_step_width(plan, asked, MEMBER_OP_TRANSFORM)
    var dtype = member_step_dtype(asked)
    var t = member_call_staged(plan, state)
    t.x = x.x
    t.x_text = x.x_text
    t.x_text_info = x.x_text_info
    var block = List[Float32]()
    member_step_block(plan, t, MEMBER_OP_TRANSFORM, x.x.rows, k, dtype, block)
    _host_block(plan, counts)
    var view = MemberMatrix(Int(block.unsafe_ptr()), x.x.rows, k)
    blocks.append(block^)  # the List's words do not move with it
    return view


def member_step_answer(plan: MemberPlan, state: Int, mask: Int, x: MemberCall, sink: Int) raises -> Int:
    """A fitted member's TRANSFORM of the rows `x.x` (and their category keys, `x.x_text`) in its own type, moved into the
    result list at `sink` as its one field (core/sparse_result.mojo `dense_result_take`); answers its columns. The end of a
    carrier's fit_transform asked with no dst when the last step's own fit answers nothing else. Rows left in a hand-off
    slot for a step that transforms no such rows come home once, as in `member_step_through`."""
    var asked = member_call_of(plan, state)
    var k = member_step_width(plan, asked, MEMBER_OP_TRANSFORM)
    var dtype = member_step_dtype(asked)
    var n = x.x.rows
    var t = member_call_staged(plan, state)
    t.flags |= member_x_told(x.flags)
    t.x = x.x
    t.x_text = x.x_text
    t.x_text_info = x.x_text_info
    var back = List[Float32]()
    if member_is_handoff(x.x) and not member_device_x(mask, MEMBER_OP_TRANSFORM):
        back = List[Float32](length=max(n * x.x.cols, 1), fill=Float32(0.0))
        member_handoff_read_view(plan.route, x.x, Int(back.unsafe_ptr()))
        t.x = MemberMatrix(Int(back.unsafe_ptr()), n, x.x.cols)
    member_csr_mark(t)
    var bytes = List[UInt8](length=max(n * k * member_dtype_bytes(dtype), 8), fill=UInt8(0))
    t.dst = MemberMatrix(Int(bytes.unsafe_ptr()), n, k, dtype)
    _ = member_call(plan.member, MEMBER_OP_TRANSFORM, t)
    _ = len(back)  # read by the call above
    dense_result_take(sink, dtype, n, k, bytes^)
    return k


def member_fit_answered(plan: MemberPlan, mut fit: MemberCall, counts: Int = 0) raises -> ResultArray:
    """The FIT `fit` (its state, X, y and own words set) of a member that holds its own training output
    (core/member_abi.mojo MEMBER_FIT_OUTPUT_HELD), and that output: what its fit_transform answers of the training rows
    where that is not its transform of them. ONE BODY: a Pipeline's step (`counts`: its chain's) and a union's entry (which
    has no chain: one table lookup for an entry that holds its output, beside that entry's whole fit). One fit; the words
    are moved, not copied."""
    var held = List[ResultArray]()
    fit.fit_output = MEMBER_OP_TRANSFORM
    fit.result_sink = Int(MutPointer(to=held))  # (the member ABI's one form of a result list; read after the call)
    try:
        _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    finally:
        fit.result_sink = 0
    if len(held) != 1:
        raise Error("RuntimeError: mojolearn: a nested estimator kept no output of its fit")
    _host_block(plan, counts)
    return held.pop()


def member_fit_slotted(plan: MemberPlan, mut fit: MemberCall, mut slots: List[MemberHandoff]) raises -> MemberMatrix:
    """`member_fit_answered` for a member whose fit makes its output's slot (core/member_abi.mojo
    MEMBER_FIT_OUTPUT_SLOT, lane w1027), asked by a carrier whose NEXT step reads that block on the device: the FIT
    `fit` with a hand-off dst of no slot; the slot the member answers is the carrier's from here (appended to `slots`,
    freed with its other hand-off blocks) and its view is the next step's X. Before: the member's own training output
    came to the host as a result (`member_fit_answered`) and the next step's fit, and its transform, uploaded it. One
    fit; no word of the output crosses. A fit that answers no slot (an output of no word) answers its host view of
    rows x cols with no data, which `member_step_no_column` then refuses for the next step as it does a host block."""
    fit.fit_output = MEMBER_OP_TRANSFORM
    fit.dst = member_slot_unmade(fit.x.rows)
    _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    var answered = fit.dst
    if not member_is_handoff(answered):
        raise Error("RuntimeError: mojolearn: a nested estimator left no output of its fit on the device")
    if answered.data == MEMBER_SLOT_UNMADE:
        return MemberMatrix(0, answered.rows, answered.cols)
    slots.append(member_handoff_adopt(plan.route, answered))
    return slots[len(slots) - 1].view()


def member_step_no_column(block: MemberMatrix, reader: Int) raises:
    """scikit-learn's refusal of a block of NO column by the step that reads it (check_array, utils/validation.py:
    ensure_min_features=1): a step before kept none (a feature selector, a MissingIndicator), and the member of the next
    one is never handed an n x 0 X (lane w696c: nothing refused it, whatever that member did with no column). A
    FunctionTransformer checks nothing (validate=False, preprocessing/_function_transformer.py) and reads it, as the
    count-data transforms of its member kind do: `reader`, the reading step's kind-exact mask, declares it
    (core/member_abi.mojo MEMBER_TAKES_NO_COLUMN). Two compares per step hand-over, outside every row loop."""
    if block.cols != 0 or block.rows <= 0:
        return
    if (reader & MEMBER_TAKES_NO_COLUMN) != 0:
        return
    raise Error("ValueError: Found array with 0 feature(s) (shape=(" + String(block.rows) + ", 0)) while a minimum of 1 "
                + "is required.")


def member_steps_free(plans: List[MemberPlan], mut states: List[Int]):
    """Every nested state of `states` freed (a failed fit's cleanup). Never raises."""
    for u in range(min(len(states), len(plans))):  # driver-loop: over the fitted steps (one release each)
        if states[u] != 0:
            var call = MemberCall(plans[u].route, states[u])
            member_free(plans[u], call)
        states[u] = 0


def member_steps_refused(plans: List[MemberPlan], states: List[Int], mut owner: List[Int],
                         mut notices: List[List[Float64]]):
    """The warnings of a chain's fit that refused, before its states go (`member_steps_free`): those of the steps fitted
    before are in `notices` already, so what is added is the step's that refused (a composition whose own members had
    warned). The refusal path only. Never raises."""
    for u in range(min(len(states), len(plans))):  # driver-loop: over the steps made (at most one export each)
        if states[u] == 0:
            continue
        var seen = False
        for i in range(len(owner)):  # small-loop(the steps that warned)
            seen = seen or owner[i] == u
        if not seen:
            member_step_notices(plans[u], states[u], u, owner, notices)


def member_step_notices(plan: MemberPlan, state: Int, u: Int, mut owner: List[Int], mut notices: List[List[Float64]]):
    """The fit notices of the nested member `u`, kept in fit order (raised by the PACK in that member's context). Never
    raises."""
    try:
        var words = List[Float64]()
        member_notices_take(plan, state, words)
        if len(words) > 0:
            owner.append(u)
            notices.append(words^)
    except:
        pass
