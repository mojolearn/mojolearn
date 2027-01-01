# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF A SOLVE WHOSE PROGRAM CALLS THE LIBRARY (lanes w1245 and w1252, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the host side of usermodel/asked.mojo for optimize.minimize.

  asked_objective_of   which evaluator a UserObjective takes, decided ONCE when the solve is planned: a program the
                       objective's construction lowered keeps the point evaluator (one length word read: the test
                       optimize/fn_shared.mojo `opt_objective_plan` makes of the same words); one that packed no plan
                       has its record read, and takes the rounds when a node of it is a function of the library
  AskedObjective.begin the words of a tape with no row, which the entry handles as it does a plan, and the caller's args
  asked_minimize       the rounds: the family table's operation 4 run with the tapes as A and the ask states as b; each
                       pending problem's program replayed at its point (usermodel/replay.mojo); again, until no problem
                       is pending. The last run's outputs are the solve's, where the single call writes them.

WHERE EVERYTHING LIES (lane w1252). What a round reads and writes stays where the operation runs from the first round
to the last: the starts, the tapes, the states, x, jac, the bounds' block, the program's args and the seed of its
gradient. On a GPU library those are device words of this call's own (or the caller's, where it lent x0 and takes x and
jac there), each lent to the operation by its bit (words.mojo OW_LENT); on the CPU library host lists, by the same
statements. A pending point is read by the replay IN ITS TAPE'S ROW, where the cell that asked wrote it, and the answer
is written into the same row (usermodel/asked.mojo THE TAPE KEEPS ITSELF). So:

WHAT CROSSES THE HOST. A round: the info rows down, MI_LEN words a problem: the flag a solver's caller reads, with the
pending ask's kind and row; nothing up (audit w1252a: the operation's own request, its ints and its settings, went up
every round; it goes up once and is read where it lies, words.mojo OW_PLAN_BIT). Once a solve: that request, the host
arrays the caller gave (x0, args, bounds) and the tapes' first words up, and x and jac down where the caller's are
host arrays. No point, no answer, no row, no state.

WHAT A ROUND COSTS. One run of the operation and one replay a pending problem (one call of the library). A run begins
at the method's LAST SAVED ITERATION (usermodel/asked.mojo), so it reads again the answers of one iteration at most:
L-BFGS's line search trials before the pending one (at most maxls - 1), Nelder-Mead's points of one iteration (at most
n + 1, a shrink; n for the first simplex). N evaluations cost N rounds and O(N) rows read. A problem of a batch that
has ended is not run again (usermodel/asked.mojo `ask_ended`): its words stand where its last run wrote them.

THE COUNT. What the program's own function nodes move between the host and the device in the replays of the WHOLE
solve (a function that reads its arrays on the host) is asked of the replay once a solve (usermodel/replay.mojo
`crossed`: every replay's, not the last one's) and noted on the process's hand-off counter (core/device_lent.mojo
`lent_home_counted`), so a session that runs the solve as a node reports it.

CARE: once per public call but for the rounds; a round allocates nothing here. State: none (the session and its program
are the call's own, closed on every path). UNSAFE MEMORY OPERATIONS: the addresses of the buffers and lists handed to
the table and to the replay, as every request's arrays are; each is named again after the last round."""
from core.device_lent import lent_home_counted
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.cluster_member_words import member_words_f32_slots
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_call import native_descriptor_call
from bayes.bayes_schema import BAYES_USER_HEAD
from optimize.usermodel_objective import MIN_STATUS_ASKED, MIN_STATUS_DIVERGED, OBJ_ASKED
from max.gpu.host import DeviceBuffer
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.device import (
    _download, _opt_ctx, _up, _up_bound, _up_f32, _up_i32, opt_floats32, opt_input_count, opt_words32,
)
from optimize.lent_parts import LentParts, opt_bound_words
from optimize.words import (
    BOUNDED_EACH, MI_ITER, MI_LEN, MI_NFEV, MI_STATUS, MIN_LBFGS, MIN_SLSQP, MW_BOUNDED, MW_LEN, MW_MAXCOR, MW_MAXLS, MW_MEQ, MW_METHOD,
    MW_MINEQ, MW_OBJECTIVE, MW_SA, MW_SB, MW_SX0, OPT_LENT_WORDS, OPT_OP_MINIMIZE, OW_BOUND, OW_LENT, OW_PLAN_BIT,
    OW_PLAN_FLOATS, OW_PLAN_INFO, OW_PLAN_INTS, OW_PLAN_WS, opt_lent_at, opt_range,
)
from usermodel.asked import (
    ASK_VALUE, ASK_VALUE_GRAD, ask_row_at, ask_state_words, ask_tape_begin, ask_tape_words,
)
from usermodel.lower import um_record_asked, um_record_file
from usermodel.replay import (
    FORM_ADJOINT, FORM_COSTATE, FORM_DOT, FORM_ROT, FORM_STATE_FIRST, Lent, ProgramReplay, replay_form, replay_place,
)

#: the most rounds of one call: a solve ends by its own limits (maxiter, maxfun) long before; a call that passes this
#: is refused in words, never left running
comptime ASKED_MOST_ROUNDS = 1 << 22


struct AskedObjective(Movable):
    """What `asked_objective_of` answers: `on` when the objective's program calls the library; then the path it was saved
    to, the words of each of its inputs and of its output, and (after `begin`) the caller's args: the host's words, and
    the places of the ones a session lent on the device."""

    var on: Bool
    var path: String
    var inputs: List[Int]
    var outputs: Int
    var args: List[Float32]
    var bound: LentParts
    #: minimize's hessp beside it (audit w1408; "": none): where the program q(x, p, args) was saved, which the rounds run
    #: for the Hessian's products in the place of the objective's own second derivative (optimize/asked_search.mojo)
    var product: String
    #: the caller of the rounds answers its evaluations itself (lane w1432: a sum over scenarios, optimize/robust_rounds.mojo): it has no
    #: program, and no replay is opened for it
    var own: Bool
    #: `product` is the program of the whole Hessian (lane w1432: minimize's hess), whose products the rounds form
    var matrix: Bool

    def __init__(out self):
        self.on = False
        self.own = False
        self.matrix = False
        self.product = String("")
        self.path = String("")
        self.inputs = List[Int]()
        self.outputs = 0
        self.args = List[Float32]()
        self.bound = LentParts()

    def begin(mut self, n: Int, var args: List[Float32], bound: LentParts, gradient: Bool,
              where: String) raises -> List[Float32]:
        """The words of a tape of a problem of n variables with no row (what the entry reads of a plan: its variables,
        its one output, its scratch), for a method that asks the gradient (`gradient`) or the value alone; and the
        program's args kept: `args` the host's words, `bound` the arrays among them that lie on the device, each at its
        place in the args' words (optimize/lent_parts.mojo). Refuses a program whose inputs do not hold n and the args."""
        var total = 0
        for k in range(len(self.inputs)):  # small-loop(the program's inputs)
            total += self.inputs[k]
        if total != n + len(args) + bound.room:
            raise Error("ValueError: " + where + ": x0 holds " + String(n) + " variables and args "
                        + String(len(args) + bound.room) + " numbers; the objective's program takes " + String(total)
                        + " (the words of its inputs)")
        self.args = args^
        self.bound = bound.copy()
        return ask_tape_begin(n, self.outputs, (1 + n) if gradient else 1, 0)


def asked_calls(handle: Int) raises -> Bool:
    """Whether the program of the UserObjective state `handle`, saved at a path, calls the library (a function node):
    asked of minimize's hessp beside an objective that does not (lane w1418). False for a state of another class and
    for a program given any other way. One reading of the saved record, once a call that gives a hessp."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        return False
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
            continue
        var loaded = um_record_file(record.values[k].text)
        return um_record_asked(loaded.ints, loaded.what).asks
    return False


def asked_objective_of(handle: Int, beside: Bool = False) raises -> AskedObjective:
    """Which evaluator the UserObjective state `handle` takes (module note). A state of another class, a program given
    as its record or as a derived form, and a program without a function node answer `on` False: the entry goes on as
    it did, and whatever refuses them refuses them in its own words.
    `beside` (lane w1418; audit w1408's task T4): the objective stands beside a hessp whose OWN program calls the
    library. The rounds replay hessp's program, and they answer every program of a solve, so the objective is
    replayed by them too, though it calls nothing and its plan is packed: `on` for a program saved at a path with one
    output, whatever it holds."""
    var found = AskedObjective()
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        return found^
    ref w = record.words
    var count = Int(w[1]) if len(w) > 1 else 0
    if not beside and count >= 1 and len(w) >= BAYES_USER_HEAD + member_words_f32_slots(count):
        return found^  # its plan is packed: the point evaluator's, as before
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT:
            continue
        if len(record.values[k].texts) == 2:
            # lane w1261, GRADIENTS THROUGH A SOLVE: a DERIVED FORM [form, path] of a saved program (what a solver's
            # derivative rule asks the library about: optimize/rules_solvers.mojo). Where the saved program calls the
            # library the form cannot be lowered; the replay door answers it from the program's own replay and pulls
            # (usermodel/replay.mojo THE DERIVED FORMS). Its inputs and outputs are the lowering's form's
            asked_form(record.values[k].texts[0], record.values[k].texts[1], found)
            break
        if len(record.values[k].texts) != 0:
            continue
        var loaded = um_record_file(record.values[k].text)
        var asked = um_record_asked(loaded.ints, loaded.what)
        if asked.asks or (beside and asked.outputs >= 1):
            found.on = True
            found.path = record.values[k].text.copy()
            found.outputs = asked.outputs
            swap(found.inputs, asked.inputs)
        break
    return found^


def asked_matrix_of(handle: Int, n: Int, more: Int, name: String, where: String) raises -> String:
    """`asked_product_of` of the program of the whole Hessian (lane w1432; `name`: the argument that gave it): of x, then args, n x n numbers by
    rows."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name == "UserObjective":
        for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
            if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
                continue
            var loaded = um_record_file(record.values[k].text)
            var read_as = um_record_asked(loaded.ints, loaded.what)
            var total = 0
            for i in range(len(read_as.inputs)):  # small-loop(the program's inputs)
                total += read_as.inputs[i]
            if len(read_as.inputs) < 1 or read_as.inputs[0] != n or total != n + more or read_as.outputs != n * n:
                raise Error("ValueError: " + where + ": the program of " + name + " takes x, " + String(n) + " numbers, then args' " + String(more)
                            + ", and answers the " + String(n * n) + " of the Hessian, by rows")
            return record.values[k].text.copy()
    raise Error("TypeError: " + where + ": " + name + " must be a mojolearn.optimize.UserObjective over a program saved at a path, where it or the "
                + "objective calls functions of the library")


def asked_product_of(handle: Int, n: Int, more: Int, where: String) raises -> String:
    """Where the program of minimize's hessp was saved, for an objective whose program calls the library (audit w1408): the
    UserObjective state `handle`, a program of x and p, n numbers each, then the `more` numbers of args, that answers n
    numbers. It is replayed as the objective's is, whether or not it calls the library itself. Once a call that gives a
    hessp beside such an objective."""
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name == "UserObjective":
        for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
            if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
                continue
            var loaded = um_record_file(record.values[k].text)
            var read_as = um_record_asked(loaded.ints, loaded.what)
            var total = 0
            for i in range(len(read_as.inputs)):  # small-loop(the program's inputs)
                total += read_as.inputs[i]
            if (len(read_as.inputs) < 2 or read_as.inputs[0] != n or read_as.inputs[1] != n or total != 2 * n + more
                    or read_as.outputs != n):
                raise Error("ValueError: " + where + ": the program of hessp takes x and p, " + String(n)
                            + " numbers each, then args, and answers the " + String(n) + " of the Hessian's product with p")
            return record.values[k].text.copy()
    raise Error("TypeError: " + where + ": hessp must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")


def asked_form(form: String, path: String, mut found: AskedObjective) raises:
    """`asked_objective_of` of the derived form `form` of the program saved at `path`: `on` where the saved program
    calls the library, with the FORM's inputs and outputs (usermodel/lower.mojo `_derive_record`, `_adjoint_record`)
    and, for `path`, the form's place (usermodel/replay.mojo `replay_place`). A word that names no form, and a program
    the lowering can write the form of, answer `on` False: the entry goes on as it did. Once a planned solve."""
    var bits = replay_form(form)
    if bits < 0:
        return
    var loaded = um_record_file(path)
    var asked = um_record_asked(loaded.ints, loaded.what)
    if not asked.asks:
        return
    var count = len(asked.inputs)
    if (bits & FORM_ADJOINT) != 0:
        if count < 2:
            return  # (the lowering's words refuse it)
        var time = 1 if (bits & FORM_STATE_FIRST) != 0 else 0
        var n = asked.inputs[1 - time]
        var carried = 0
        if (bits & FORM_COSTATE) == 0:
            for k in range(2, count):  # small-loop(args' inputs)
                carried += asked.inputs[k]
        found.inputs.append(asked.inputs[time])
        found.inputs.append(2 * n + carried)
        for k in range(2, count):  # small-loop(args' inputs)
            found.inputs.append(asked.inputs[k])
        found.outputs = 2 * n + carried
    else:
        var turned = (bits & FORM_ROT) != 0
        if turned and count < 2:
            return
        for j in range(count):  # small-loop(the program's inputs, in the form's order)
            found.inputs.append(asked.inputs[(j + 1) % count if turned else j])
        found.outputs = asked.outputs
        if (bits & FORM_DOT) != 0:
            found.inputs.append(asked.outputs)
            found.outputs = 1
    found.on = True
    found.path = replay_place(form, path)


def asked_minimize(table: NativeDescriptorCall, x0: Int, x_addr: Int, g_addr: Int, mut info: List[Float32], block: Int,
                   mut ints: List[Int], floats: List[Float64], asked: AskedObjective, n: Int, B: Int,
                   per: Int, where: String) raises:
    """THE ROUNDS of minimize's operation 4 for the B problems of n variables that `ints` and `floats` describe (the
    request the single call makes): x at `x_addr`, jac at `g_addr` and the info rows in `info` are the solve's when it
    returns. `block`: the bounds' block's address. Where the caller lent x0 on the device, `ints` already holds its
    lent word (bit 0, and bits 3 and 4 for the answers that stay there). `per`: the operation's scratch words a problem
    (optimize/table_device.mojo `opt_min_per` of `ints`), handed in so that this file compiles no method."""
    var replay = ProgramReplay(asked.path, where)
    try:
        replay.variables_are(n)
        _rounds(table, x0, x_addr, g_addr, info, block, ints, floats, asked, n, B, per, where, replay)
    except problem:
        replay.close()
        raise problem^
    replay.close()


def _rounds(table: NativeDescriptorCall, x0: Int, x_addr: Int, g_addr: Int, mut info: List[Float32], block: Int,
            mut ints: List[Int], floats: List[Float64], asked: AskedObjective, n: Int, B: Int, per: Int, where: String,
            mut replay: ProgramReplay) raises:
    # THE TAPES: one a problem, with room for the rows of one iteration (usermodel/asked.mojo AT_ROOM): L-BFGS's line
    # search asks at most maxls trials between two saved iterations (its start is one row before the first); Nelder-Mead
    # a reflection, an expansion or a contraction and, shrinking, n more (its first simplex: n + 1).
    var gradient = ints[MW_METHOD] == MIN_LBFGS
    var answer = (1 + n) if gradient else 1
    var rows = max(ints[MW_MAXLS], 1) if gradient else n + 2
    var tape_words = ask_tape_words(n, answer, rows)
    var first = ask_tape_begin(n, asked.outputs, answer, rows)
    var tapes = List[Float32](capacity=B * tape_words)
    for _ in range(B):  # small-loop(the problems of the batch: their tapes' first words, once a solve)
        tapes.extend(first.copy())
    # THE STATES: one a problem, zero before the first run, KEPT from round to round (usermodel/asked.mojo THE SAVED
    # ITERATION): the method's saved arrays stand in them. L-BFGS saves x, g, the pairs and their curvatures; Nelder-
    # Mead its simplex and its values.
    var saved = (n + 1) * (n + 1)
    if gradient:
        saved = 2 * n + 2 * ints[MW_MAXCOR] * n + ints[MW_MAXCOR]
    var state_words = ask_state_words(n, saved)
    ints[MW_OBJECTIVE] = OBJ_ASKED
    ints[MW_SA] = tape_words
    ints[MW_SB] = state_words
    var states = List[Float32](length=B * state_words, fill=Float32(0.0))
    var seed: List[Float32] = [1.0]
    # WHERE THEY LIE: host lists on the CPU library; on a GPU library device words, made once here (module note)
    var x0_at = x0
    var tapes_at = Int(tapes.unsafe_ptr())
    var states_at = Int(states.unsafe_ptr())
    var x_at = x_addr
    var g_at = g_addr
    var block_at = block
    var args_at = Int(asked.args.unsafe_ptr())
    var seed_at = Int(seed.unsafe_ptr())
    var x_buf = -1  # where in `there` x, then jac, are this call's own device words, which come home once at the end
    var g_buf = -1
    var there = List[DeviceBuffer[DType.float32]]()
    # (audit w1252a) the request itself as the kernel reads it, sent up ONCE (below) and kept with the other buffers
    var request_ints = List[Int32]()
    var request_floats = List[Float32]()
    var there_ints = List[DeviceBuffer[DType.int32]]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = _opt_ctx()
        if len(ints) == MW_LEN:
            ints.append(0)  # the lent word (words.mojo OW_LENT), then the plan's bound args: none
            opt_bound_words(ints, LentParts())
        else:
            # (the caller lent x0: the entry's bound args are the PROGRAM's, which a tape does not hold)
            for k in range(OW_BOUND, OPT_LENT_WORDS):  # small-loop(the plan's bound args: six words)
                ints[MW_LEN + k] = 0
        # (regen105, PTRLIFE: `there` is filled WHOLE before one address is read from it, and no host list's address is
        # kept in a GPU library: an address read from an element while the list still grew was read beside a list whose
        # storage moves. The device words themselves never moved; the order now says so.) At most eleven buffers
        there.reserve(11)
        there.append(_up_f32(ctx, tapes))   # 0
        there.append(_up_f32(ctx, states))  # 1
        there.append(_up_f32(ctx, seed))    # 2
        # the args, one behind another as the program's inputs take them: the host's words go up once and an array a
        # session lent on the device is copied into its place there (optimize/device.mojo `_up_bound`, the plan's rule)
        var places: List[Int] = [0, 0, 0, 0, 0, 0, 0]
        for k in range(min(len(asked.bound.at), 2)):  # small-loop(args_0 and args_1)
            places[OW_BOUND + 3 * k] = asked.bound.at[k]
            places[OW_BOUND + 3 * k + 1] = asked.bound.address[k]
            places[OW_BOUND + 3 * k + 2] = asked.bound.count[k]
        there.append(_up_bound(ctx, Int(asked.args.unsafe_ptr()), len(asked.args) + asked.bound.room, False, places, 0))  # 3
        # the bounds' block, as many words as the operation reads of it (optimize/table_device.mojo `optimize_min_device`)
        var block_words = 1
        if ints[MW_METHOD] == MIN_SLSQP or ints[MW_BOUNDED] != 0:
            block_words = (ints[MW_MEQ] + ints[MW_MINEQ]) * (n + 1) + 2 * n * (B if ints[MW_BOUNDED] == BOUNDED_EACH else 1)
        there.append(_up(ctx, block, block_words))  # 4
        var lent = (1 << 1) | (1 << 2) | (1 << 6)
        var x0_buf = -1
        if not opt_lent_at(ints, MW_LEN, 0):
            x0_buf = len(there)
            there.append(_up(ctx, x0, opt_input_count(ints[MW_SX0], n, B)))
            lent |= 1
        if not opt_lent_at(ints, MW_LEN, 3):
            x_buf = len(there)
            there.append(ctx.enqueue_create_buffer[DType.float32](B * n))
            lent |= 1 << 3
        if not opt_lent_at(ints, MW_LEN, 4):
            g_buf = len(there)
            there.append(ctx.enqueue_create_buffer[DType.float32](B * n))
            lent |= 1 << 4
        ints[MW_LEN + OW_LENT] |= lent
        # THE INFO ROWS AND THE WORKSPACE, ONCE A SOLVE (words.mojo OW_PLAN_INFO, OW_PLAN_WS): every round's run made both
        # buffers anew and freed them. No body reads what an earlier run left in either
        var info_buf = len(there)
        there.append(ctx.enqueue_create_buffer[DType.float32](B * MI_LEN))
        there.append(ctx.enqueue_create_buffer[DType.float32](opt_range(per, B) * per))
        # THE REQUEST, ONCE A SOLVE (audit w1252a): every round runs the operation with these same ints and settings, and
        # each run sent them up again (optimize/table_device.mojo `optimize_min_device`): the one thing that still went up a
        # round. They go up here and the operation reads them where they lie (words.mojo OW_PLAN_BIT). The five words
        # written after the upload are lent words, which no body reads
        request_ints = opt_words32(ints)
        request_floats = opt_floats32(floats)
        there_ints.append(_up_i32(ctx, request_ints))
        there.append(_up_f32(ctx, request_floats))
        # THE LAST GROWTH OF `there` IS ABOVE: every address is read from here on
        ints[MW_LEN + OW_PLAN_INTS] = Int(there_ints[0].unsafe_ptr())
        ints[MW_LEN + OW_PLAN_FLOATS] = Int(there[len(there) - 1].unsafe_ptr())
        ints[MW_LEN + OW_PLAN_INFO] = Int(there[info_buf].unsafe_ptr())
        ints[MW_LEN + OW_PLAN_WS] = Int(there[info_buf + 1].unsafe_ptr())
        ints[MW_LEN + OW_LENT] |= 1 << OW_PLAN_BIT
        tapes_at = Int(there[0].unsafe_ptr())
        states_at = Int(there[1].unsafe_ptr())
        seed_at = Int(there[2].unsafe_ptr())
        args_at = Int(there[3].unsafe_ptr())
        block_at = Int(there[4].unsafe_ptr())
        if x0_buf >= 0:
            x0_at = Int(there[x0_buf].unsafe_ptr())
        if x_buf >= 0:
            x_at = Int(there[x_buf].unsafe_ptr())
        if g_buf >= 0:
            g_at = Int(there[g_buf].unsafe_ptr())
    var args = Lent(args_at, 0)
    var ones = Lent(seed_at, 0)
    # the operation's addresses, the same every round (a list a round was made before)
    var addresses: List[Int] = [x0_at, tapes_at, states_at, x_at, g_at, Int(info.unsafe_ptr()), block_at]
    var rounds = 0
    while True:  # driver-loop: over the rounds of one solve (one an evaluation the method asks)
        rounds += 1
        if rounds > ASKED_MOST_ROUNDS:
            raise Error("RuntimeError: " + where + ": the solve asked more than " + String(ASKED_MOST_ROUNDS)
                        + " evaluations of the objective's program")
        _ = native_descriptor_call(table, OPT_OP_MINIMIZE, addresses, ints, floats)
        var pending = 0
        for t in range(B):  # driver-loop: over the problems (their info rows; a replay where one is pending)
            var status = Int(info[t * MI_LEN + MI_STATUS])
            if status == MIN_STATUS_DIVERGED:
                raise Error("RuntimeError: " + where + ": problem " + String(t) + " asked another point than the one "
                            + "its earlier run asked at the same evaluation, or more evaluations in one iteration than "
                            + "its tape holds (" + String(rows) + "); the answers kept for it are another point's, so "
                            + "the solve is not continued")
            if status != MIN_STATUS_ASKED:
                continue
            pending += 1
            var kind = Int(info[t * MI_LEN + MI_ITER])
            if kind != ASK_VALUE and kind != ASK_VALUE_GRAD:
                raise Error("RuntimeError: " + where + ": problem " + String(t) + " asked a kind of evaluation ("
                            + String(kind) + ") that the rounds do not answer")
            # the row the cell made for this ask, where its tape lies: its point is the program's variables, and its
            # answer's words (the value, then the gradient) are where the replay writes. Nothing of it comes home
            var row = t * tape_words + ask_row_at(n, answer, Int(info[t * MI_LEN + MI_NFEV]))
            replay.evaluate_slots(Lent(tapes_at, row + 1), args, Lent(tapes_at, row + 1 + 2 * n),
                                  Lent(tapes_at, row + 2 + 2 * n), ones, kind == ASK_VALUE_GRAD)
        if pending == 0:
            break
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        # THE COUNT (module note): what the program's own function nodes moved in EVERY replay of the solve, once a solve
        var moved = replay.crossed()
        for _ in range(moved):  # small-loop(the transfers of the solve's replays: none where each function reads on the device)
            lent_home_counted()
        # the solve's x and jac come home once, where the caller's are host arrays (a method that forms no gradient
        # answers none: the entry's jac is then a field nobody reads)
        var back = _opt_ctx()
        if x_buf >= 0:
            _download(back, there[x_buf], B * n, x_addr)
        if g_buf >= 0 and gradient:
            _download(back, there[g_buf], B * n, g_addr)
    # THE OWNERS ARE NAMED LAST (AGENTS.md part 6; regen105): first whatever holds an address (`addresses`, the two `Lent`
    # and the eight words), then every list and buffer an address was read from, each after the last use of its address
    _ = len(addresses) + args.at + ones.at + tapes_at + states_at + seed_at + args_at + block_at + x0_at + x_at + g_at
    _ = len(request_ints) + len(request_floats) + len(first)
    _ = len(asked.args)
    _ = len(seed)
    _ = len(states)
    _ = len(tapes)       # read, and written, through their addresses up to here
    _ = len(there_ints)  # (the request's device words, read by every round's kernel)
    _ = len(there)
