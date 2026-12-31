# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF A SOLVE WHOSE PROGRAM CALLS THE LIBRARY (lane w1245, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): the host side of usermodel/asked.mojo for optimize.minimize.

  asked_objective_of   which evaluator a UserObjective takes, decided ONCE when the solve is planned: a program the
                       objective's construction lowered keeps the point evaluator (one length word read: the test
                       optimize/fn_shared.mojo `opt_objective_plan` makes of the same words); one that packed no plan
                       has its record read, and takes the rounds when a node of it is a function of the library
  AskedObjective.begin the first tape of a problem (no row), which the entry handles as it does a plan
  asked_minimize       the rounds: the family table's operation 4 run with the tapes as A and the ask states as b; each
                       pending problem's program replayed at its point (usermodel/replay.mojo); its answer one more
                       row; again, until no problem is pending. The last run's outputs are the solve's, written where
                       the single call writes them.

WHAT A ROUND COSTS. One run of the operation (its upload of the tapes, its launch, its download of x, jac and the info
rows: the operation as it is) and one replay a pending problem. A run begins at the method's LAST SAVED ITERATION
(usermodel/asked.mojo), whose arrays stand in the problem's state, kept from round to round (device words on a GPU
library). So a round reads again the answers of one iteration at most: L-BFGS's line search trials before the pending
one (at most maxls - 1), Nelder-Mead's points of one iteration (at most n, a shrink; n for the first simplex), and a
tape holds the rows of one iteration. N evaluations cost N rounds and O(N) rows read, not O(N^2). The problems of a
batch that have ended are run again with the others from their last iteration; they write the words they wrote.

HOST WORDS: the pending point comes home in jac, the ask's kind and row in the info row, and the tape goes up as A
(usermodel/replay.mojo HOST WORDS says why). No arithmetic of the solve or of the program runs on the host.

CARE: once per public call but for the rounds. State: none (the session and its program are the call's own, closed on
every path). UNSAFE MEMORY OPERATIONS: the addresses of the tapes' and the states' lists handed to the table, as every
request's arrays are; the lists are named again after each call."""
from core.fn_f5_shared import f5_lent
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.cluster_member_words import member_words_f32_slots
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from bayes.bayes_schema import BAYES_USER_HEAD
from optimize.usermodel_objective import MIN_STATUS_ASKED, MIN_STATUS_DIVERGED, OBJ_ASKED
from max.gpu.host import DeviceBuffer
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import _opt_ctx, _up_f32
from optimize.lent_parts import LentParts, opt_bound_words
from optimize.words import (
    MI_ITER, MI_LEN, MI_NFEV, MI_STATUS, MIN_LBFGS, MW_MAXCOR, MW_METHOD, MW_OBJECTIVE, MW_SA, MW_SB, OPT_OP_MINIMIZE,
)
from usermodel.arith import int_word
from usermodel.asked import (
    ASK_VALUE, ASK_VALUE_GRAD, ask_state_words, ask_tape_begin, ask_tape_row,
)
from usermodel.lower import um_record_asked, um_record_file
from usermodel.replay import ProgramReplay
from usermodel.words import UH_NCONST, UH_WORDS

#: the most rounds of one call: a solve ends by its own limits (maxiter, maxfun) long before; a call that passes this
#: is refused in words, never left running
comptime ASKED_MOST_ROUNDS = 1 << 22


struct AskedObjective(Movable):
    """What `asked_objective_of` answers: `on` when the objective's program calls the library; then the path it was saved
    to, the words of each of its inputs and of its output, and (after `begin`) the caller's args."""

    var on: Bool
    var path: String
    var inputs: List[Int]
    var outputs: Int
    var args: List[Float32]

    def __init__(out self):
        self.on = False
        self.path = String("")
        self.inputs = List[Int]()
        self.outputs = 0
        self.args = List[Float32]()

    def begin(mut self, n: Int, var args: List[Float32], gradient: Bool, where: String) raises -> List[Float32]:
        """The first tape of a problem of n variables whose program takes `args` behind them, for a method that asks
        the gradient (`gradient`) or the value alone. Refuses a program whose inputs do not hold n + len(args) words."""
        var total = 0
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            total += self.inputs[k]
        if total != n + len(args):
            raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables and args " + String(len(args))
                        + " numbers; the objective's program takes " + String(total) + " (the words of its inputs)")
        self.args = args^
        return ask_tape_begin(n, self.outputs, (1 + n) if gradient else 1)


def asked_objective_of(handle: Int) raises -> AskedObjective:
    """Which evaluator the UserObjective state `handle` takes (module note). A state of another class, a program given
    as its record or as a derived form, and a program without a function node answer `on` False: the entry goes on as
    it did, and whatever refuses them refuses them in its own words."""
    var found = AskedObjective()
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        return found^
    ref w = record.words
    var count = Int(w[1]) if len(w) > 1 else 0
    if count >= 1 and len(w) >= BAYES_USER_HEAD + member_words_f32_slots(count):
        return found^  # its plan is packed: the point evaluator's, as before
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
            continue
        var read = um_record_file(record.values[k].text)
        var asked = um_record_asked(read.ints, read.what)
        if asked.asks:
            found.on = True
            found.path = record.values[k].text.copy()
            found.outputs = asked.outputs
            swap(found.inputs, asked.inputs)
        break
    return found^


def asked_minimize(table: NativeDescriptorCall, x0: Int, x_addr: Int, g_addr: Int, mut info: List[Float32], block: Int,
                   mut ints: List[Int], floats: List[Float64], asked: AskedObjective, first: List[Float32], n: Int,
                   B: Int, where: String) raises:
    """THE ROUNDS of minimize's operation 4 for the B problems of n variables that `ints` and `floats` describe (the
    request the single call makes): x at `x_addr`, jac at `g_addr` and the info rows in `info` are the solve's when it
    returns. `first`: a problem's first tape (`AskedObjective.begin`); `block`: the bounds' block's address."""
    var replay = ProgramReplay(asked.path, where)
    try:
        _rounds(table, x0, x_addr, g_addr, info, block, ints, floats, asked, first, n, B, where, replay)
    except problem:
        replay.close()
        raise problem^
    replay.close()


def _rounds(table: NativeDescriptorCall, x0: Int, x_addr: Int, g_addr: Int, mut info: List[Float32], block: Int,
            mut ints: List[Int], floats: List[Float64], asked: AskedObjective, first: List[Float32], n: Int, B: Int,
            where: String, replay: ProgramReplay) raises:
    var tapes = List[List[Float32]]()
    for _ in range(B):  # small-loop(the problems of the batch: their first tapes)
        tapes.append(first.copy())
    # THE STATES: one a problem, zero before the first run, KEPT from round to round (usermodel/asked.mojo THE SAVED
    # ITERATION): the method's saved arrays stand in them. L-BFGS saves x, g, the pairs and their curvatures; Nelder-
    # Mead its simplex and its values. On a GPU library they are device words of this call's own, which the operation
    # reads and writes where they lie (words.mojo OW_LENT, address 2); on the CPU library a host list.
    var saved = (n + 1) * (n + 1)
    if ints[MW_METHOD] == MIN_LBFGS:
        saved = 2 * n + 2 * ints[MW_MAXCOR] * n + ints[MW_MAXCOR]
    var state_words = ask_state_words(n, saved)
    ints[MW_OBJECTIVE] = OBJ_ASKED
    ints[MW_SB] = state_words
    var states = List[Float32](length=B * state_words, fill=Float32(0.0))
    var states_at = Int(states.unsafe_ptr())
    var there = List[DeviceBuffer[DType.float32]]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        there.append(_up_f32(_opt_ctx(), states))
        states_at = Int(there[0].unsafe_ptr())
        ints.append(1 << 2)  # address 2, the states, is device memory; x, jac and the info rows come home
        opt_bound_words(ints, LentParts())
    var inputs = List[Float32](length=n + len(asked.args), fill=Float32(0.0))
    for e in range(len(asked.args)):  # small-loop(the caller's args: the program's inputs behind the variables)
        inputs[n + e] = asked.args[e]
    var rounds = 0
    while True:  # driver-loop: over the rounds of one solve (one an evaluation the method asks)
        rounds += 1
        if rounds > ASKED_MOST_ROUNDS:
            raise Error("RuntimeError: " + where + ": the solve asked more than " + String(ASKED_MOST_ROUNDS)
                        + " evaluations of the objective's program")
        # the tapes side by side, each as long as the longest (a tape counts its own rows: those of ONE iteration)
        var stride = 0
        for t in range(B):  # small-loop(the problems of the batch)
            stride = max(stride, len(tapes[t]))
        var held = List[Float32](length=B * stride, fill=Float32(0.0))
        for t in range(B):  # driver-loop: over the problems (their tapes' words, once a round)
            for e in range(len(tapes[t])):  # admission: a tape's words
                held[t * stride + e] = tapes[t][e]
            held[t * stride + UH_NCONST] = int_word(stride - UH_WORDS)  # (the operation sizes A by the first header)
        ints[MW_SA] = stride
        _ = native_descriptor_call(table, OPT_OP_MINIMIZE,
                                   [x0, Int(held.unsafe_ptr()), states_at, x_addr, g_addr, Int(info.unsafe_ptr()),
                                    block], ints, floats)
        _ = len(held)  # read, and the states written, through their addresses during the call
        _ = len(states)
        _ = len(there)
        var pending = 0
        for t in range(B):  # driver-loop: over the problems (their info rows; a replay where one is pending)
            var status = Int(info[t * MI_LEN + MI_STATUS])
            if status == MIN_STATUS_DIVERGED:
                raise Error("RuntimeError: " + where + ": problem " + String(t) + " asked another point than the one "
                            + "its earlier run asked at the same evaluation; the answers kept for it are another "
                            + "point's, so the solve is not continued")
            if status != MIN_STATUS_ASKED:
                continue
            pending += 1
            var kind = Int(info[t * MI_LEN + MI_ITER])
            if kind != ASK_VALUE and kind != ASK_VALUE_GRAD:
                raise Error("RuntimeError: " + where + ": problem " + String(t) + " asked a kind of evaluation ("
                            + String(kind) + ") that the rounds do not answer")
            # (a pending run wrote no gradient: its jac words carry the point; its info row the ask's row)
            var point = f5_lent[DType.float32](g_addr + 4 * t * n, n)
            for e in range(n):  # small-loop(the point's words)
                inputs[e] = point[e]
            var answer = List[Float32]()
            replay.evaluate(inputs, 0, kind == ASK_VALUE_GRAD, n, answer)
            ask_tape_row(tapes[t], Int(info[t * MI_LEN + MI_NFEV]), kind, inputs, 0, answer)
        if pending == 0:
            break
