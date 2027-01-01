# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SAVED PROGRAM REPLAYED AT A POINT, WHERE THE POINT LIES (lanes w1245 and w1252, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): what answers an ask of usermodel/asked.mojo between two runs of a solver.
The program is run by a Session of its own, as any caller runs it, so every node of it is the library's own call: an
operation of the session, or a function of the library with its own kernels (autograd/function_node.mojo), on this
library's column. The gradient is the program's own backward, so a function it calls is differentiated by that
function's rule, and one that has no rule is refused in the session's words, which name it.

THE CONTRACT (the one interface every solver family calls; lane w1252)

  WHAT A FAMILY PASSES
    ProgramReplay(path, where)     once a solve: the program's file and the public function's name for a refusal
    variables_are(n, data=0)       once a solve: its n variables are the program's inputs behind the first `data`
                                   inputs, whole; every other input is an arg (`data` 1: curve_fit's f(xdata, *params))
    evaluate_slots(point, args, value, gradient, seed, want_grad)     once an evaluation; each a `Lent`: words `at` on of
                                   the buffer that begins at `base`, in 4-byte words
        point      the variables' words, one input behind another (`variables_are`'s n)
        args       the words of the inputs that are no variable, one behind another in the program's order (the `data`
                   inputs first; not read where the program has none)
        value      where the program's output goes (`outputs` words)
        gradient   where J^T seed goes, in the variables (n words); read with `want_grad` alone
        seed       `outputs` words, the gradient flowing into the output (1.0 for a scalar program's gradient; any
                   cotangent u for the pull J^T u of a vector program); read with `want_grad` alone
    pull_slots(point, args, value, cotangent, gradient, step, stride, pulls)     `pulls` products with J^T in ONE call:
                                   pull p reads its `outputs` words at cotangent.at + p * step (the cotangents may
                                   overlap; `step` may be negative or 0) and writes its n words at gradient.at + p *
                                   stride; the value is written once. One recorded replay and `pulls` backwards on it
    push_slots(point, args, value, direction, answer, step, stride, pushes)     lane w1261: `pushes` products with J in
                                   ONE call: push p reads its direction (the variables' n words) at direction.at + p *
                                   step and writes its `outputs` words at answer.at + p * stride. A pull of the pull
                                   (autograd/program_slots_push.mojo), served where the program's nodes and the rules of
                                   the functions it calls can be differentiated a second time, refused in words elsewhere
    second_slots(point, args, value, direction, answer, step, stride, products)     lane w1401: `products` products with
                                   the SECOND derivative H of a program of ONE number in ONE call: product p reads its
                                   direction (the variables' n words) at direction.at + p * step and writes H of it, n
                                   words, at answer.at + p * stride. The gradient of the recorded pull, whose rules are
                                   bound to the graph (autograd/program_slots_second.mojo): exact but for rounding,
                                   where two gradient asks apart keep about four digits. Refused in words, naming the
                                   function, where a rule cannot be differentiated in its inputs
    crossed()                      once a solve, after its last evaluation: what the function nodes of EVERY replay of
                                   the solve moved between the host and the device (0 where every one read its arrays
                                   where they lay)
    close()                        on every way out
  WHAT IT GETS: the output's words at `value`, and with `want_grad` the gradient's words at `gradient` (zeros for an
    input the output does not depend on), WRITTEN WHEN THE CALL RETURNS (the session waits once inside it). Nothing
    else: no RESULT, no host array. No gradient of an arg is computed, so a function that has no rule in an arg is no
    refusal. H v of a program of one number is `second_slots` (lane w1401); where that is refused (a rule that
    cannot be differentiated in its inputs) a family forms it from two gradient asks (optimize/difference_body.mojo).
  MANY POINTS (lane w1261): one call a point, or `ProgramReplay(path, where, points)` with points above 0: ONE replay
    of all points. That replay is right only for a program every node of which is elementwise in its arrays, which the
    session says of the program (its `io_layout`'s word `elementwise`: autograd/program_calls.mojo
    `program_elementwise`: the session's own maps and pairs, and a call whose function's schema row declares
    "elementwise": true); nothing is inferred for a function whose row says nothing. Such a replay takes a program
    whose inputs and answer are ONE number a point: input i is then lent the points' i-th numbers (`points` words, one
    input behind another), the value takes `points` words, and a gradient asked with a seed of `points` ones takes
    `points` words an input (d value_t / d input_i,t: a point's answer depends on its own numbers alone). THE SAME BITS
    FOR A POINT WHATEVER THE OTHERS ARE (autograd/program_slots.mojo MANY POINTS has the proof from the declaration's
    meaning), so a family may fill a launch up with any numbers. Refused in words otherwise; the caller then replays a
    point a call.
  MANY UNITS (lane w1301c): `ProgramReplay(path, where)` then `over_units(units, mapped)`: ONE replay of all units of a
    program that is NOT elementwise (it sums over its data, multiplies matrices, calls a solver) and whose inputs hold
    any count of numbers, by the session's own transform Program.vmap: each mapped input carries the units' axis first
    (unit b's numbers behind unit b - 1's), the others are shared, the answer holds a unit's answer behind another.
    Which operations are batched in one launch and which are written once a unit is the transform's to say
    (Program.vmap_report); the bits a unit against the unmapped program are autograd/program_vmap.mojo's BITS (the
    same for elementwise operations, sums, means and pools; a product of matrices and a convolution by the GEMM's
    split rule). A gradient in a shared input is the sum over the units. Refused in the session's words where the
    program draws or writes an operand; the caller then replays a unit a call (src/vi does: vi/solve.mojo `opened`).
  THE DERIVED FORMS (lane w1261: GRADIENTS THROUGH A SOLVE). A solver's derivative rule asks the library about the SAME
    saved program in another role, by a derived form of it (usermodel/lower.mojo `um_derived_record`: [form, path]):
    the implicit-function rules ask the gradient and the Hessian of 'dot' (sum(u * output)) and the Jacobian of 'rot'
    (the first input last); the continuous adjoint integrates 'adjoint' / 'costate' ((t, [y | a | q], args) ->
    [f | -(df/dy)^T a | -(df/dargs)^T a]). The lowering writes those forms node by node, which a function node has no
    form for. Here a form is NOT a second program: `ProgramReplay(replay_place(form, path), where)` loads the saved
    program itself and answers the form from the program's own replay and pulls, which is all the mathematics needs:
      'rot'              the program with its inputs named in the form's order: every entry above
      'dot', 'rot+dot'   `evaluate_slots`: the value sum(u * output), ONE word, and with `want_grad` its gradient
                         J^T u in the variables: one recorded replay, the contraction two recorded operations of the
                         session, one backward. u is the form's last input, given in args.
                         Lane w1418, its products, each ONE call on one recorded replay (`_dot_product`): `pull_slots`
                         (a cotangent of the one number a pull: c J^T u), `push_slots` (u J v, one word a direction)
                         and `second_slots` (sum_i u_i H_i v, exact: the second derivative of the function the program
                         calls, through its rule; before, two gradient asks apart, or an error where a solve asked the
                         product itself). The session weighs the output with u, which the seed's record names beside
                         the cotangent or the direction (autograd/session_op_admit.mojo OWN_WEIGHTS)
      'adjoint' (':y'), 'costate' (':y')   `evaluate_slots` without `want_grad`: f at (t, y, args) and ONE pull with
                         the cotangent a, the gradients written negated behind f in the value's words
    REFUSED in words: a pull or a product of the adjoint forms and the adjoint form's own gradient (a second derivative
    of the function with the costate as its weights, beside a pull and a product of the right-hand side; no solver asks
    it: an implicit method of the backward integration takes the matrix of its Newton iteration from the right-hand
    side's own pulls, optimize/asked_stepper.mojo `adjoint_rows`), and their second derivative (a third derivative of
    the function); a product J v or H v of 'rot' alone. A family passes the place it
    was handed and names the form's inputs and outputs as the lowering's form has them; it changes nothing else.
  THE WIDTH: FLOAT32, always. A session's tensors are float32 words, so a replay reads float32 points and answers
    float32 values and gradients; the door cannot answer in float64 (there is no float64 run of a program; the point
    evaluator's 64-bit form, usermodel/lower.mojo `um_widen_plan`, is of a plan, which such a program has not). A
    family that computes in float64 words (quadrature, differentiate, odr) rounds each point to float32 when it lends
    it and widens the answer, exactly; what it then holds is the float32 function's value, about 7 digits, and a step
    or a tolerance below float32's spacing at the point decides nothing: such a family says so in its result or
    refuses the settings that need more.
  WHERE THE WORDS ARE: on a GPU library, device memory of the session's context (core/session_context.mojo: the
    context every family's kernels run on), on NVIDIA, AMD and Apple alike; on the CPU library, host memory. The body
    is one (autograd/program_slots.mojo). A family never passes a host address to a GPU library's replay.
  WHAT A FAMILY KEEPS ALIVE: every buffer it named, from the call to its return; this value until `close`. The session
    names a lender's buffer for the call and forgets it before the call returns, so a buffer may be freed or made again
    between two evaluations.
  WHAT IT MUST NOT ASSUME: that the inputs are read in place. A program one of whose operations may write an operand
    in place is given a device copy of its inputs (autograd/program_slots.mojo `slots_lend`); the words a family lent
    are never written either way.

THROUGH THE C FUNCTIONS (core/verify_c.mojo, the entries a Session's function node and the verify use): a
`Session(record=False)`, its `load_program(path)`, the Program's `io_layout`, `run` and `vjp_if`, and the session's
`function_report`. No module of the session is imported: in a split library the calls reach the session's unit through
the front, as a caller's do. Every array of a call is THE LIBRARY'S OWN LEND (core/device_array_rule.mojo
DEVICE_ARRAY_OWN: the record `device_lend_record` makes, word 4 the words of the lender's buffer before the array), the
destinations marked as arrays the core writes.
  value       Program.run(inputs, [value])
  gradient    Program.vjp_if(condition=the program, otherwise=the program, inputs, [seed], [value], [gradients]): the
              choice is between the program and itself, so the session runs no decision: one recorded replay
  pulls       the same call, the seed's record saying how often it is taken (autograd/session_op_admit.mojo
              `SessionArrays.own_repeat`: bit _OWN_REPEATS of its word 5, then the gradients' stride, the count and the
              cotangents' step in its words 19 to 21, which a record of rank 5 or less does not use)

THE COUNT (`crossed`; audit w1252a). A replay's session lists the function nodes of its LAST run alone, so a count read
once at the end said what one replay moved. A replay of one kind (a run; a VJP) runs the same nodes by the same routes
every time (where a function reads an array is decided by the function and the array's form, never by its numbers),
so the first replay of each kind is asked what it moved and the answer is multiplied by the replays of that kind.

CARE: once a solve: the session, the program, its layout, the records of every array of both calls, one report a kind
of replay. Once an evaluation: two words written a record, one call of the library; nothing allocated here. State: none beyond the two states this
value owns and frees. UNSAFE MEMORY OPERATIONS: the addresses of the lists a call lends (the C functions take
addresses), each list named again after the call (AGENTS.md part 6); the addresses a family passes are words, never
made pointers here."""
from core.device_array_rule import device_lend_record, device_lend_word
from core.device_route import DEVICE_ARRAY_WORDS
from core.fn_f5_shared import f5_lent
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.abi.abi_core import MEMBER_OP_PREDICT
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_TEXT
# lane w1301c (`ProgramReplay.over_units`): the count of units as a whole number, and the one typed "None inside
# numbers" (capi MOJOLEARN_NONE_NAN_BITS), which says of an input that it is not mapped
from core.member_schema_types import SCHEMA_VALUE_INT
from core.schedule_words import SCHEMA_NONE_NAN_BITS
from std.memory import bitcast
from core.native_json_value import JsonDoc, json_count, json_item, json_member, json_number_int, json_parse
from core.result_store import result_at
from core.verify_c import verify_c_call, verify_c_free, verify_c_new, verify_c_result_free
from core.verify_c import VerifyCPacked, verify_c_packed, verify_c_call_packed  # lane w1382: an evaluation's calls

#: the methods' queries (core/schema/nn_session.json; autograd/session_parts.mojo SESSION_Q_*, restated: no module of
#: the session is imported here)
comptime _Q_LOAD_PROGRAM = 28
comptime _Q_VMAP = 2024  # (Program.vmap: autograd/program_transforms.mojo SESSION_Q_PROGRAM_VMAP; lane w1301c)
comptime _Q_FUNCTION_REPORT = 1265
comptime _Q_RUN = 2000
comptime _Q_VJP_IF = 2005
comptime _Q_IO_LAYOUT = 2022
#: the words of one row of `io_layout`: the rank, eight extents, the element type, an element's bytes, the byte count
comptime _LAYOUT_WORDS = 12
#: capi MOJOLEARN_ARRAY_INOUT (capi/capi_abi.mojo CAPI_ARRAY_INOUT), restated: in an array's dtype word, "the core
#: writes this array"
comptime _ARRAY_INOUT = 512
#: autograd/session_op_admit.mojo OWN_REPEATS and the three words it reads, restated: in the seed's record, "this slot
#: is taken `pulls` times" (module note, pulls)
comptime _OWN_REPEATS = 64
#: autograd/session_op_admit.mojo OWN_PUSHES, restated: in the seed's record, "products with J, not with J^T" (lane w1261)
comptime _OWN_PUSHES = 128
#: autograd/session_op_admit.mojo OWN_CONTRACT and OWN_NEGATED, restated (lane w1261, THE DERIVED FORMS): in the seed's
#: record, "the value is ONE word, sum(seed * output), and the gradients are that number's" and "the gradients are written
#: negated"
comptime _OWN_CONTRACT = 256
comptime _OWN_NEGATED = 512
#: autograd/session_op_admit.mojo OWN_SECOND, restated (lane w1401): in the seed's record, "products with the second
#: derivative of the program's one number": the slot is the first direction, each gradient's destination takes H v
comptime _OWN_SECOND = 1024
#: autograd/session_op_admit.mojo OWN_WEIGHTS and OWN_WEIGHTS_AT, restated (lane w1418, what is served of 'dot'): in the
#: seed's record, "the program's output is weighed by another lent array", and the first of the three words that name it
#: (its address, the words of its lender's buffer before it, its count): the extents of axes 5 to 7, unused where the
#: output has 5 axes or fewer, as words 19 to 21 are
comptime _OWN_WEIGHTS = 2048
comptime _OWN_WEIGHTS_AT = 11
comptime _OWN_FLAGS = 5
#: autograd/no_second.mojo NO_SECOND, restated (audit w1408): what the session puts in front of the ONE refusal that says a
#: program has no second derivative it can give, and in front of no other error
comptime NO_SECOND_HERE = "no second derivative here: "
#: what every refusal of one replay over many points says, and no other error of the loading (`_over_points`, `__init__`)
comptime REPLAYED_A_POINT = "replayed one point a call"

#: THE DERIVED FORMS of a saved program (usermodel/lower.mojo `um_derived_record`'s words), as bits
comptime FORM_ROT = 1          # the first input is the last
comptime FORM_DOT = 2          # one more input u behind the others; the answer is sum(u * output)
comptime FORM_ADJOINT = 4      # (t, z = [y | a | q], args) -> [f | -(df/dy)^T a | -(df/dargs)^T a]
comptime FORM_COSTATE = 8      # the adjoint form without q: z = [y | a]
comptime FORM_STATE_FIRST = 16  # the saved program takes the state first and the time second ('adjoint:y', 'costate:y')
#: what stands between a form's word and the path in a program's PLACE (`replay_place`): a character no form's word holds
comptime _PLACE_MARK = "\t"


def replay_no_second(text: String) -> Bool:
    """Whether the error `text` of `ProgramReplay.second_slots` is the refusal that says the program has no second derivative
    there: a family may then take the product by two gradients. ANY OTHER ERROR IS RAISED AGAIN: a device that is out of memory,
    a shape, a failure of the program itself is no reason to answer by another method. On the way out of a refused call alone."""
    return text.find(NO_SECOND_HERE) >= 0


def _adjoint_no_jacobian() -> String:
    """What the adjoint forms say of a pull or a product of theirs (lane w1418: the refusal that stays, by its name). On
    the way out of a refused call alone."""
    return (String("the Jacobian of the adjoint equations of a right-hand side that calls a function of the library is a ")
            + "second derivative of that function in the state, taken with the costate as its weights, beside a pull and "
            + "a product of the right-hand side itself. The door answers the equations' values (the right-hand side's "
            + "own pulls); a solver's matrix of them is made of the right-hand side's pulls")


def replay_form(word: String) -> Int:
    """The bits of the derived form `word`; -1 for a word that names none."""
    if word == "rot":
        return FORM_ROT
    if word == "dot":
        return FORM_DOT
    if word == "rot+dot":
        return FORM_ROT | FORM_DOT
    if word == "adjoint":
        return FORM_ADJOINT
    if word == "adjoint:y":
        return FORM_ADJOINT | FORM_STATE_FIRST
    if word == "costate":
        return FORM_ADJOINT | FORM_COSTATE
    if word == "costate:y":
        return FORM_ADJOINT | FORM_COSTATE | FORM_STATE_FIRST
    return -1


def replay_place(form: String, path: String) -> String:
    """The PLACE of a derived form of the program saved at `path`: what a family hands `ProgramReplay` where it handed a
    path (optimize/asked_run.mojo `asked_objective_of` makes it). A path stands for itself."""
    return form + String(_PLACE_MARK) + path
comptime _OWN_STRIDE = 19
comptime _OWN_PULLS = 20
comptime _OWN_STEP = 21


struct Lent(ImplicitlyCopyable, Movable):
    """Words of a buffer a family keeps where the session runs: from word `at` (4-byte words) of the buffer that
    begins at address `base`."""

    var base: Int
    var at: Int

    def __init__(out self, base: Int, at: Int):
        self.base = base
        self.at = at


def _call(family: Int, state: Int, query: Int, keys: List[String], values: List[SchemaValue], datas: List[Int],
          ranks: List[Int64], shapes: List[Int], dtypes: List[Int64]) raises -> Int:
    """One method of a state by its query, its arrays by position; the RESULT's handle (the caller frees it)."""
    return verify_c_call(family, state, MEMBER_OP_PREDICT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, keys, values, List[String](),
                         datas, ranks, shapes, dtypes, 0, 0, 0, 0, query + 1)


def _call_packed(family: Int, state: Int, query: Int, mut packed: VerifyCPacked, datas: List[Int], ranks: List[Int64],
                 shapes: List[Int], dtypes: List[Int64]) raises -> Int:
    """`_call` for the calls an EVALUATION makes (lane w1382; lane w1351's T2): the named values were packed once
    (`ProgramReplay.vjp_packed`, made where `vjp_values` are; `run_packed`, no value) and the entry's address is read
    from its slot at the first call. Before, every evaluation of a program inside a solver's loop packed "condition"
    and "otherwise" again (two buffers) and looked the slot up by its name. The same entry and the same words."""
    return verify_c_call_packed(family, state, MEMBER_OP_PREDICT, packed, List[String](), datas, ranks, shapes, dtypes,
                                query + 1)


def _field(handle: Int, name: String) raises -> Int:
    """The index of field `name` of a RESULT, -1 where it has none."""
    var kept = result_at(handle)
    for i in range(len(kept[].arrays)):  # small-loop(a RESULT's fields: a handful)
        if kept[].arrays[i].name == name:
            return i
    return -1


def _record(mut records: List[Int64], rank: Int, extents: List[Int64], first: Int):
    """One more record behind `records`: a float32 array of `rank` axes whose extents stand in `extents` from `first`
    on. Its address and the words before it are written at each evaluation. Once an array of a solve."""
    var dims = List[Int](capacity=rank)
    for axis in range(rank):  # small-loop(one array's axes: at most 8)
        dims.append(Int(extents[first + axis]))
    var made = device_lend_record(0, MEMBER_F32, dims)
    for w in range(DEVICE_ARRAY_WORDS):  # small-loop(a record's words)
        records.append(made[w])


struct ProgramReplay(Movable):
    """A saved program in a session of its own, replayed on lent slots (module note, THE CONTRACT). `close` frees
    both."""

    var family: Int
    var session: Int
    var program_family: Int
    var program: Int
    #: each input's extents as the program was captured, one behind another, and where each input's begin
    var extents: List[Int64]
    var extents_at: List[Int]
    var ranks: List[Int64]
    #: each input's words, and those of the one output
    var sizes: List[Int]
    var outputs: Int
    var output_rank: Int
    var output_extents: List[Int64]
    var where: String
    #: the first input behind the variables, and the variables' words together (`variables_are`); the inputs before
    #: the variables (`data`): the variables are inputs data .. held - 1
    var held: Int
    var variables: Int
    var data: Int
    #: THE COUNT (module note): the replays made of each kind, and what one of each moved (-1: not asked yet)
    var runs: Int
    var pulled: Int
    var run_moves: Int
    var pull_moves: Int
    #: THE RECORDS of the arrays of both calls (DEVICE_ARRAY_WORDS words each): the inputs, the seed, the value, the
    #: gradients; and the two calls' blocks, made once (`variables_are`). An evaluation writes two words a record
    var records: List[Int64]
    var none_asked: List[Int64]
    var run_datas: List[Int]
    var run_ranks: List[Int64]
    var run_shapes: List[Int]
    var run_dtypes: List[Int64]
    var vjp_datas: List[Int]
    var vjp_ranks: List[Int64]
    var vjp_shapes: List[Int]
    var vjp_dtypes: List[Int64]
    var vjp_keys: List[String]
    var vjp_values: List[SchemaValue]
    #: lane w1382: `vjp_keys` and `vjp_values` in the C form, packed where they are made (`variables_are`: they are
    #: written nowhere else), and the run's, which has no value; each also keeps its entry's address (`_call_packed`)
    var vjp_packed: VerifyCPacked
    var run_packed: VerifyCPacked
    #: lane w1261, MANY POINTS: the points of one replay (0: the program as it was captured), and whether the session
    #: says that every node of the program is elementwise in its arrays
    var points: Int
    var elementwise: Bool
    #: lane w1261, THE DERIVED FORMS (module note): the form's bits (0: the program itself); the words of the saved
    #: program's own output (`outputs` is the form's); the form's inputs in ITS order: each one's words and the saved
    #: program's input it is (-1: the contraction's u; -2: the adjoint's z, whose first words are the state); the state's
    #: input and its words; where the last call's u and z were lent; and for the contraction the call that asks no
    #: gradient (its gradients' records are one record of no element)
    var form: Int
    var own_outputs: Int
    var d_sizes: List[Int]
    var d_from: List[Int]
    var state: Int
    var state_words: Int
    var at_u: Lent
    var at_z: Lent
    var one_word: List[Int64]
    #: by input of the saved program: whether its gradient is asked of the session (`variables_are`)
    var asks: List[Bool]
    var val_datas: List[Int]
    var val_ranks: List[Int64]
    var val_shapes: List[Int]
    var val_dtypes: List[Int64]

    def __init__(out self, place: String, where: String, points: Int = 0) raises:
        """The program saved at the path `place`, or the derived form `place` names (`replay_place`), loaded once.
        `where` names the public function in a refusal. `points` 0: the
        program as it was captured, one point a call. `points` above 0: the program over that many points in ONE
        replay, served where the session says the program is elementwise and its inputs and its answer are one number
        a point, refused in words otherwise (module note, MANY POINTS): the caller then replays a point a call."""
        self.form = 0
        self.own_outputs = 0
        self.d_sizes = List[Int]()
        self.d_from = List[Int]()
        self.state = -1
        self.state_words = 0
        self.at_u = Lent(0, 0)
        self.at_z = Lent(0, 0)
        self.one_word = List[Int64](length=1, fill=Int64(1))
        self.asks = List[Bool]()
        self.val_datas = List[Int]()
        self.val_ranks = List[Int64]()
        self.val_shapes = List[Int]()
        self.val_dtypes = List[Int64]()
        var path = place.copy()
        var mark = place.find(String(_PLACE_MARK))
        if mark >= 0:
            # (a form's word, the mark, the path: `replay_place`; once a solve)
            self.form = replay_form(String(place[byte=0:mark]))
            path = String(place[byte=mark + 1:])
        self.family = 0
        self.session = 0
        self.program_family = 0
        self.program = 0
        self.extents = List[Int64]()
        self.extents_at = List[Int]()
        self.ranks = List[Int64]()
        self.sizes = List[Int]()
        self.outputs = 0
        self.output_rank = 0
        self.output_extents = List[Int64](length=8, fill=Int64(1))
        self.where = where.copy()
        self.held = 0
        self.variables = -1
        self.data = 0
        self.runs = 0
        self.pulled = 0
        self.run_moves = -1
        self.pull_moves = -1
        self.records = List[Int64]()
        self.none_asked = List[Int64](length=1, fill=Int64(0))
        self.run_datas = List[Int]()
        self.run_ranks = List[Int64]()
        self.run_shapes = List[Int]()
        self.run_dtypes = List[Int64]()
        self.vjp_datas = List[Int]()
        self.vjp_ranks = List[Int64]()
        self.vjp_shapes = List[Int]()
        self.vjp_dtypes = List[Int64]()
        self.vjp_keys = List[String]()
        self.vjp_values = List[SchemaValue]()
        self.vjp_packed = VerifyCPacked()  # (no allocation)
        self.run_packed = VerifyCPacked()
        self.points = points
        self.elementwise = False
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var keys = List[String]()
        keys.append(String("record"))
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))
        var family = 0
        self.session = verify_c_new(String("Session"), keys, values, family)
        self.family = family
        var path_keys = List[String]()
        path_keys.append(String("path"))
        var path_values = List[SchemaValue]()
        path_values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, path.copy()))
        var loaded = 0
        try:
            loaded = _call(self.family, self.session, _Q_LOAD_PROGRAM, path_keys, path_values, none, no_ranks, none,
                           no_ranks)
            var at = _field(loaded, String("program"))
            if at >= 0:
                var kept = result_at(loaded)
                ref field = kept[].arrays[at]
                if field.dtype == MEMBER_I64 and field.count() >= 2:
                    var words = f5_lent[DType.int64](Int(field.data.unsafe_ptr()), 2)
                    self.program_family = Int(words[0])
                    self.program = Int(words[1])
            verify_c_result_free(loaded)
            loaded = 0
            if self.program == 0:
                raise Error("RuntimeError: " + where + ": the session answered no program for '" + path + "'")
            self._layout()
            if points > 0:
                if self.form != 0:
                    raise Error("ValueError: " + where + ": a derived form of a program is replayed one point a call")
                self._over_points(path)
            self._derive(path)
        except problem:
            verify_c_result_free(loaded)
            self.close()
            raise problem^

    def _layout(mut self) raises:
        """The inputs' captured shapes and the output's words, asked once."""
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var handle = _call(self.program_family, self.program, _Q_IO_LAYOUT, List[String](), List[SchemaValue](), none,
                           no_ranks, none, no_ranks)
        try:
            var kept = result_at(handle)
            var ins = _field(handle, String("inputs"))
            var outs = _field(handle, String("outputs"))
            if ins < 0 or outs < 0:
                raise Error("RuntimeError: " + self.where + ": the program's layout holds no inputs or no outputs")
            ref rows = kept[].arrays[ins]
            var n_in = rows.count() // _LAYOUT_WORDS
            var words = f5_lent[DType.int64](Int(rows.data.unsafe_ptr()), n_in * _LAYOUT_WORDS)
            for k in range(n_in):  # small-loop(the program's inputs)
                var rank = Int(words[k * _LAYOUT_WORDS])
                if Int(words[k * _LAYOUT_WORDS + 9]) != 0:
                    raise Error("ValueError: " + self.where + ": input " + String(k) + " of the program holds integer "
                                + "ids; an objective's inputs are float32 values")
                self.ranks.append(Int64(rank))
                self.extents_at.append(len(self.extents))
                var count = 1
                for axis in range(rank):  # small-loop(one input's axes: at most 8)
                    self.extents.append(words[k * _LAYOUT_WORDS + 1 + axis])
                    count *= Int(words[k * _LAYOUT_WORDS + 1 + axis])
                if rank == 0:
                    self.extents.append(Int64(1))  # (a word to point at: a rank of 0 reads none)
                self.sizes.append(count)
            ref answer = kept[].arrays[outs]
            if answer.count() != _LAYOUT_WORDS:
                raise Error("ValueError: " + self.where + ": the program has " + String(answer.count() // _LAYOUT_WORDS)
                            + " outputs; a function a solver evaluates has one")
            var out_words = f5_lent[DType.int64](Int(answer.data.unsafe_ptr()), _LAYOUT_WORDS)
            if Int(out_words[9]) != 0:
                raise Error("ValueError: " + self.where + ": the program's output holds integer words; a function a "
                            + "solver evaluates answers float32 values")
            self.outputs = 1
            self.output_rank = Int(out_words[0])
            for axis in range(Int(out_words[0])):  # small-loop(the output's axes: at most 8)
                self.output_extents[axis] = out_words[1 + axis]
                self.outputs *= Int(out_words[1 + axis])
            # lane w1261 (audit w1251a's part B): whether every node of the program is elementwise in its arrays, as the
            # session says it of the program (one int64 word; a session that answers no such field says nothing: False)
            var each = _field(handle, String("elementwise"))
            if each >= 0:
                ref word = kept[].arrays[each]
                self.elementwise = (word.dtype == MEMBER_I64 and word.count() >= 1
                                    and Int(f5_lent[DType.int64](Int(word.data.unsafe_ptr()), 1)[0]) == 1)
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)

    def over_units(mut self, units: Int, mapped: List[Bool]) raises:
        """THE PROGRAM OVER `units` UNITS IN ONE REPLAY, BY Program.vmap (lane w1301c; module note, MANY UNITS). Called
        once, behind the constructor and before `variables_are`, for a program that is no derived form and was not
        opened over points. `mapped`: one flag an input of the saved program: that input carries the units' axis, FIRST:
        it then holds `units` times its captured words, unit b's behind unit b - 1's; an input that is not mapped is
        lent as it was captured and shared by the units. The answer holds `units` times the captured answer's words,
        unit b's the program's answer on unit b. The session maps the loaded program (autograd/program_vmap.mojo: an
        elementwise operation takes the units as one more axis, an operation with an axis of its own has it shifted,
        a call of the library is one call where its function has a body of many problems and is written once a unit
        otherwise), frees the program as it was saved and replays the mapped one; nothing else of this value changes:
        `evaluate_slots`, `pull_slots` and the counts read the mapped program's own layout. A gradient asked with a
        seed of `units` ones answers, in a mapped input, d value_b / d input_b (a unit's answer depends on its own
        numbers alone), and in an input that is not mapped the SUM over the units. Refused in the session's words for
        a program that draws or writes an operand (its units are not known to be independent); the caller then replays
        a unit a call. A mapped program may hold the count of units: one value of this kind a count."""
        if units < 1:
            raise Error("ValueError: " + self.where + ": a program is mapped over at least one unit, got " + String(units))
        if self.form != 0 or self.points > 0 or self.variables >= 0:
            raise Error("ValueError: " + self.where + ": a program is mapped over units as it was saved, before its "
                        + "variables are named; a derived form and a replay over points are not mapped")
        var count = len(self.sizes)
        if len(mapped) != count:
            raise Error("ValueError: " + self.where + ": the program has " + String(count) + " inputs; "
                        + String(len(mapped)) + " were said to be mapped or not")
        var keys = List[String]()
        keys.append(String("in_axes"))
        keys.append(String("axis_size"))
        var axes = List[Float64]()
        for k in range(count):  # small-loop(the program's inputs)
            if mapped[k]:
                axes.append(Float64(0))
            else:
                axes.append(bitcast[DType.float64](SCHEMA_NONE_NAN_BITS))
        var values = List[SchemaValue]()
        values.append(SchemaValue(axes^))
        values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(units), Int64(units), String("")))
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var made = _call(self.program_family, self.program, _Q_VMAP, keys, values, none, no_ranks, none, no_ranks)
        var family = 0
        var program = 0
        try:
            var at = _field(made, String("program"))
            if at >= 0:
                var kept = result_at(made)
                ref field = kept[].arrays[at]
                if field.dtype == MEMBER_I64 and field.count() >= 2:
                    var words = f5_lent[DType.int64](Int(field.data.unsafe_ptr()), 2)
                    family = Int(words[0])
                    program = Int(words[1])
        except problem:
            verify_c_result_free(made)
            raise problem^
        verify_c_result_free(made)
        if program == 0:
            raise Error("RuntimeError: " + self.where + ": the session answered no mapped program")
        verify_c_free(self.program_family, self.program)
        self.program_family = family
        self.program = program
        # the mapped program's own layout: its inputs' extents and words, its answer's
        self.extents.clear()
        self.extents_at.clear()
        self.ranks.clear()
        self.sizes.clear()
        self.output_extents = List[Int64](length=8, fill=Int64(1))
        self._layout()
        self.d_sizes.clear()
        self.d_from.clear()
        self._derive(String("the mapped program"))

    def _over_points(mut self, path: String) raises:
        """The layout of the program replayed over `points` points in one run (module note, MANY POINTS): refused in
        words where the session does not say the program is elementwise, or an input or the output is more than one
        number a point; else every input and the output hold `points` numbers, the captured shape with `points` for its
        first extent (a number without an axis: one axis). Once a session."""
        if not self.elementwise:
            raise Error("ValueError: " + self.where + ": the program saved at '" + path + "' holds an operation, or "
                        + "calls a function of the library, that does not declare that it treats each element of its "
                        + "arrays by itself, so one replay over " + String(self.points) + " points at once is not "
                        + "known to answer each point's own value; the program is replayed one point a call")
        var single = self.outputs == 1
        for k in range(len(self.sizes)):  # small-loop(the program's inputs)
            single = single and self.sizes[k] == 1
        if not single:
            raise Error("ValueError: " + self.where + ": one replay over " + String(self.points) + " points takes a "
                        + "program whose inputs and whose answer are one number a point; the program saved at '" + path
                        + "' holds more, and is replayed one point a call")
        for k in range(len(self.sizes)):  # small-loop(the program's inputs)
            self.sizes[k] = self.points
            self.extents[self.extents_at[k]] = Int64(self.points)  # (a rank of 0 has a word there: `_layout`)
            if Int(self.ranks[k]) == 0:
                self.ranks[k] = Int64(1)
        self.outputs = self.points
        self.output_extents[0] = Int64(self.points)
        if self.output_rank == 0:
            self.output_rank = 1

    def _derive(mut self, path: String) raises:
        """The form's own inputs and output from the saved program's (module note, THE DERIVED FORMS). Once a session.
        A program that is no form is its own: the same inputs in the same order."""
        var count = len(self.sizes)
        self.own_outputs = self.outputs
        if self.form < 0:
            raise Error("ValueError: " + self.where + ": '" + path + "' is named with a form of a saved program that is "
                        + "none of 'rot', 'dot', 'rot+dot', 'adjoint', 'adjoint:y', 'costate' and 'costate:y'")
        if (self.form & FORM_ADJOINT) != 0:
            if count < 2:
                raise Error("ValueError: " + self.where + ": the program has " + String(count) + " inputs; a right-hand "
                            + "side takes the time, the state and then args' numbers")
            var time = 1 if (self.form & FORM_STATE_FIRST) != 0 else 0
            self.state = 1 - time
            self.state_words = self.sizes[self.state]
            if self.sizes[time] != 1 or self.own_outputs != self.state_words:
                raise Error("ValueError: " + self.where + ": the time is one value and a right-hand side answers one "
                            + "value a component of the state; the program saved at '" + path + "' takes "
                            + String(self.sizes[time]) + " and answers " + String(self.own_outputs) + " for a state of "
                            + String(self.state_words))
            var carried = 0
            if (self.form & FORM_COSTATE) == 0:
                for k in range(2, count):  # small-loop(args' inputs)
                    carried += self.sizes[k]
            self.d_from.append(time)
            self.d_sizes.append(1)
            self.d_from.append(-2)
            self.d_sizes.append(2 * self.state_words + carried)
            for k in range(2, count):  # small-loop(args' inputs)
                self.d_from.append(k)
                self.d_sizes.append(self.sizes[k])
            self.outputs = 2 * self.state_words + carried
            return
        var turned = (self.form & FORM_ROT) != 0
        if turned and count < 2:
            raise Error("ValueError: " + self.where + ": the program has " + String(count) + " inputs; it needs the data "
                        + "as its first input and the parameters as the others")
        for j in range(count):  # small-loop(the program's inputs, in the form's order)
            var k = (j + 1) % count if turned else j
            self.d_from.append(k)
            self.d_sizes.append(self.sizes[k])
        if (self.form & FORM_DOT) != 0:
            self.d_from.append(-1)
            self.d_sizes.append(self.own_outputs)
            self.outputs = 1

    def words(self) -> Int:
        """The words of every input together (of a derived form: of the form's inputs)."""
        var total = 0
        for k in range(len(self.d_sizes)):  # small-loop(the program's inputs)
            total += self.d_sizes[k]
        return total

    def _asked(self, k: Int) -> Bool:
        """Whether the gradient in the saved program's input k is asked of the session: a variable (`variables_are`);
        of the adjoint form the state, and args' inputs where their part is carried."""
        if (self.form & FORM_ADJOINT) != 0:
            return k == self.state or (k >= 2 and (self.form & FORM_COSTATE) == 0)
        for j in range(self.data, self.held):  # small-loop(the variables' inputs)
            if self.d_from[j] == k:
                return True
        return False

    def variables_are(mut self, n: Int, data: Int = 0) raises:
        """The solve's `n` variables are the program's inputs behind the first `data` inputs, whole (its args the
        others): which inputs' gradient a gradient ask answers. Makes the records and the blocks of both calls. Once a
        solve, before an evaluation."""
        var count = len(self.sizes)
        var own = len(self.d_sizes)  # (the form's inputs: the program's own where it is no form)
        if data < 0 or data > own:
            raise Error("ValueError: " + self.where + ": the program has " + String(own) + " inputs; " + String(data)
                        + " cannot stand before its variables")
        var left = n
        self.data = data
        self.held = data
        while left > 0 and self.held < own:  # small-loop(the inputs that hold the variables)
            if self.d_sizes[self.held] > left:
                raise Error("ValueError: " + self.where + ": the variables end inside input " + String(self.held)
                            + " of the program; its variables are whole inputs, one behind another, and args the others")
            left -= self.d_sizes[self.held]
            self.held += 1
        if left != 0:
            raise Error("ValueError: " + self.where + ": the solve has " + String(n) + " variables; the program's "
                        + "inputs hold " + String(self.words()) + " values")
        self.variables = n
        self.asks.clear()
        for k in range(count):  # small-loop(the program's inputs: whose gradient the session is asked)
            self.asks.append(self._asked(k))
        var contracted = (self.form & FORM_DOT) != 0
        if contracted:
            for j in range(self.data, self.held):  # small-loop(the variables' inputs)
                if self.d_from[j] == -1:
                    raise Error("ValueError: " + self.where + ": the 'dot' form of a program that calls the library "
                                + "answers its value and its gradient in the program's own inputs; its last input, the "
                                + "weights of the sum, is given in args and is no variable")
        self.records.clear()
        self.records.reserve(DEVICE_ARRAY_WORDS * (2 * count + 3))  # (the records' words do not move after this)
        for k in range(count):  # small-loop(the program's inputs)
            _record(self.records, Int(self.ranks[k]), self.extents, self.extents_at[k])
        _record(self.records, self.output_rank, self.output_extents, 0)  # the seed
        if contracted:
            _record(self.records, 1, self.one_word, 0)  # the value of the 'dot' form: one word
        else:
            _record(self.records, self.output_rank, self.output_extents, 0)  # the value
        for k in range(count):  # small-loop(the program's inputs: each one's gradient, of no element where not asked)
            if self.asks[k]:
                _record(self.records, Int(self.ranks[k]), self.extents, self.extents_at[k])
            else:
                _record(self.records, 1, self.none_asked, 0)
        _record(self.records, 1, self.none_asked, 0)  # (lane w1261: the 'dot' form's value asked without a gradient)
        var lent = Int64(device_lend_word(MEMBER_F32))
        var written = Int64(device_lend_word(MEMBER_F32) | _ARRAY_INOUT)
        var at = Int(self.records.unsafe_ptr())
        var shapes_at = Int(self.extents.unsafe_ptr())
        var out_shape = Int(self.output_extents.unsafe_ptr())
        self.run_datas.clear()
        self.run_ranks.clear()
        self.run_shapes.clear()
        self.run_dtypes.clear()
        self.vjp_datas.clear()
        self.vjp_ranks.clear()
        self.vjp_shapes.clear()
        self.vjp_dtypes.clear()
        for k in range(count):  # small-loop(the program's inputs)
            self.run_datas.append(at + 8 * DEVICE_ARRAY_WORDS * k)
            self.run_ranks.append(self.ranks[k])
            self.run_shapes.append(shapes_at + 8 * self.extents_at[k])
            self.run_dtypes.append(lent)
            self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * k)
            self.vjp_ranks.append(self.ranks[k])
            self.vjp_shapes.append(shapes_at + 8 * self.extents_at[k])
            self.vjp_dtypes.append(lent)
        # the run's one destination: the value
        self.run_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 1))
        self.run_ranks.append(Int64(self.output_rank))
        self.run_shapes.append(out_shape)
        self.run_dtypes.append(written)
        # the VJP's seed, then its destinations: the value and each input's gradient
        self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * count)
        self.vjp_ranks.append(Int64(self.output_rank))
        self.vjp_shapes.append(out_shape)
        self.vjp_dtypes.append(lent)
        self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 1))
        if contracted:
            self.vjp_ranks.append(Int64(1))
            self.vjp_shapes.append(Int(self.one_word.unsafe_ptr()))
        else:
            self.vjp_ranks.append(Int64(self.output_rank))
            self.vjp_shapes.append(out_shape)
        self.vjp_dtypes.append(written)
        for k in range(count):  # small-loop(the program's inputs: their gradients' destinations)
            self.vjp_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (count + 2 + k))
            if self.asks[k]:
                self.vjp_ranks.append(self.ranks[k])
                self.vjp_shapes.append(shapes_at + 8 * self.extents_at[k])
            else:
                self.vjp_ranks.append(Int64(1))
                self.vjp_shapes.append(Int(self.none_asked.unsafe_ptr()))
            self.vjp_dtypes.append(written)
        if contracted:
            # the same call with no gradient asked: the inputs, the seed and the value as above, then one record of no
            # element for every input's gradient
            self.val_datas.clear()
            self.val_ranks.clear()
            self.val_shapes.clear()
            self.val_dtypes.clear()
            for e in range(count + 2):  # small-loop(the inputs, the seed, the value)
                self.val_datas.append(self.vjp_datas[e])
                self.val_ranks.append(self.vjp_ranks[e])
                self.val_shapes.append(self.vjp_shapes[e])
                self.val_dtypes.append(self.vjp_dtypes[e])
            for _ in range(count):  # small-loop(the program's inputs: no gradient)
                self.val_datas.append(at + 8 * DEVICE_ARRAY_WORDS * (2 * count + 2))
                self.val_ranks.append(Int64(1))
                self.val_shapes.append(Int(self.none_asked.unsafe_ptr()))
                self.val_dtypes.append(written)
        if len(self.vjp_keys) == 0:
            self.vjp_keys.append(String("condition"))
            self.vjp_keys.append(String("otherwise"))
            for _ in range(2):  # small-loop(the two programs of the choice: this one, twice)
                var program = List[Int64](length=1, fill=Int64(self.program))
                self.vjp_values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, program^, List[String]()))
            # lane w1382: packed here, once (`_call_packed`); the two values are never written again
            self.vjp_packed = verify_c_packed(self.vjp_keys, self.vjp_values)

    def _place(mut self, record: Int, words: Lent, first: Int):
        """Record `record` is the array that begins `first` words into `words`: its address and the words of its
        lender's buffer before it. Two words written."""
        self.records[DEVICE_ARRAY_WORDS * record] = Int64(words.base + 4 * (words.at + first))
        self.records[DEVICE_ARRAY_WORDS * record + 4] = Int64(words.at + first)

    def evaluate_slots(mut self, point: Lent, args: Lent, value: Lent, gradient: Lent, seed: Lent,
                       want_grad: Bool) raises:
        """The program at the variables lent at `point` and the args lent at `args`: its output's words written at
        `value`; with `want_grad`, its gradient in the variables written at `gradient`, `seed` the output's seed (module
        note, THE CONTRACT). One call of the library; written when it returns."""
        if self.variables < 0:
            raise Error("RuntimeError: " + self.where + ": a program is replayed after `variables_are`")
        self._inputs(point, args)
        if self.form > FORM_ROT:  # (lane w1261: one compare an evaluation; 'rot' alone goes on as the program itself)
            self._formed(value, gradient, want_grad)
            return
        if want_grad:
            self._pull(value, seed, gradient, 1, 0, 0)
            return
        self._place(len(self.sizes) + 1, value, 0)
        var handle = _call_packed(self.program_family, self.program, _Q_RUN, self.run_packed, self.run_datas,
                                  self.run_ranks, self.run_shapes, self.run_dtypes)
        verify_c_result_free(handle)
        self.runs += 1
        if self.run_moves < 0:
            self.run_moves = self._moved()

    def _formed(mut self, value: Lent, gradient: Lent, want_grad: Bool) raises:
        """An evaluation of the 'dot' form or of the adjoint form, the inputs placed already (module note, THE DERIVED
        FORMS): ONE call of the library, the program's own recorded replay with what the form adds to it done by the
        session where the words lie (autograd/program_slots.mojo: the contraction two recorded operations, the sign one
        launch a gradient). The form's seed is 1."""
        var count = len(self.sizes)
        var seed_at = DEVICE_ARRAY_WORDS * count
        self.records[seed_at + _OWN_STRIDE] = Int64(0)
        self.records[seed_at + _OWN_PULLS] = Int64(0)
        self.records[seed_at + _OWN_STEP] = Int64(0)
        self._place(count + 1, value, 0)
        var with_gradients = True
        if (self.form & FORM_ADJOINT) != 0:
            if want_grad:
                raise Error("ValueError: " + self.where + ": the adjoint equations of a right-hand side that calls a "
                            + "function of the library are answered as values (the right-hand side's own pulls); "
                            + "their Jacobian is a second derivative of that function, which an implicit method of "
                            + "the backward integration would need: integrate with an explicit method (RK45, RK23, "
                            + "DOP853)")
            # [ f | -(df/dy)^T a | -(df/dargs)^T a ]: the cotangent a is z's words behind the state's
            var n = self.state_words
            var lent_at_z = self.at_z  # (a copy: `self` is written by the call)
            self._place(count, lent_at_z, n)
            self.records[seed_at + _OWN_FLAGS] = Int64(_OWN_NEGATED)
            var behind = 2 * n
            for k in range(count):  # small-loop(the program's inputs: their gradients' places, two words each)
                if k == self.state:
                    self._place(count + 2 + k, value, n)
                elif self.asks[k]:
                    self._place(count + 2 + k, value, behind)
                    behind += self.sizes[k]
                else:
                    self._place(count + 2 + k, value, 0)  # (not asked: a place the session never writes)
        else:
            # sum(u * output), and its gradient J^T u in the variables
            var lent_at_u = self.at_u  # (a copy: `self` is written by the call)
            self._place(count, lent_at_u, 0)
            self.records[seed_at + _OWN_FLAGS] = Int64(_OWN_CONTRACT)
            with_gradients = want_grad
            if want_grad:
                self._gradients_at(gradient, value)
            else:
                self._place(2 * count + 2, value, 0)  # (the one record of no element: a place the session never writes)
        var handle = 0
        if with_gradients:
            handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.vjp_datas,
                                  self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        else:
            handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.val_datas,
                                  self.val_ranks, self.val_shapes, self.val_dtypes)
        verify_c_result_free(handle)
        self.pulled += 1
        if self.pull_moves < 0:
            self.pull_moves = self._moved()

    def _gradients_at(mut self, gradient: Lent, value: Lent):
        """The places of the gradients: each variable's at `gradient`, one input behind another IN THE VARIABLES' ORDER
        (a form's own); every other input's a place the session never writes. Two words an input."""
        var count = len(self.sizes)
        if self.form == 0:
            var first = 0
            for k in range(count):  # small-loop(the program's inputs: their gradients' places, two words each)
                if k >= self.data and k < self.held:
                    self._place(count + 2 + k, gradient, first)
                    first += self.sizes[k]
                else:
                    self._place(count + 2 + k, value, 0)  # (not asked: no element, a place the session never writes)
            return
        for k in range(count):  # small-loop(the program's inputs)
            self._place(count + 2 + k, value, 0)
        var first = 0
        for j in range(self.data, self.held):  # small-loop(the variables' inputs, in the form's order)
            if self.d_from[j] >= 0:
                self._place(count + 2 + self.d_from[j], gradient, first)
            first += self.d_sizes[j]

    def _inputs(mut self, point: Lent, args: Lent):
        """The places of the program's inputs: the variables' words at `point`, the others' at `args`, each one behind
        another in the program's order (a form's own order, of its own inputs: `_derive`). Two words an input."""
        var own = 0
        var other = 0
        if self.form == 0:
            for k in range(len(self.sizes)):  # small-loop(the program's inputs: two words each)
                if k >= self.data and k < self.held:
                    self._place(k, point, own)
                    own += self.sizes[k]
                else:
                    self._place(k, args, other)
                    other += self.sizes[k]
            return
        for j in range(len(self.d_sizes)):  # small-loop(the form's inputs: two words each)
            var there = Lent(args.base, args.at + other)
            if j >= self.data and j < self.held:
                there = Lent(point.base, point.at + own)
                own += self.d_sizes[j]
            else:
                other += self.d_sizes[j]
            var k = self.d_from[j]
            if k >= 0:
                self._place(k, there, 0)
            elif k == -1:
                self.at_u = there
            else:
                self.at_z = there
                self._place(self.state, there, 0)  # (the state is z's first words)

    def _pull(mut self, value: Lent, cotangent: Lent, gradient: Lent, pulls: Int, step: Int, stride: Int) raises:
        """`pulls` products J^T u, the inputs placed already: pull p reads u at `cotangent` + p * step words and writes
        at `gradient` + p * stride words; the value written once. ONE call of the library (one recorded replay, a
        backward a pull: autograd/program_slots.mojo `program_slots_vjp`): the seed's record says how often it is taken
        (module note, pulls). Four words more than a single gradient's call."""
        var count = len(self.sizes)
        self._place(count + 1, value, 0)
        self._place(count, cotangent, 0)
        var seed_at = DEVICE_ARRAY_WORDS * count
        self.records[seed_at + _OWN_FLAGS] = Int64(_OWN_REPEATS if pulls != 1 else 0)
        self.records[seed_at + _OWN_STRIDE] = Int64(stride if pulls != 1 else 0)
        self.records[seed_at + _OWN_PULLS] = Int64(pulls if pulls != 1 else 0)
        self.records[seed_at + _OWN_STEP] = Int64(step if pulls != 1 else 0)
        self._gradients_at(gradient, value)
        var handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.vjp_datas,
                                  self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        verify_c_result_free(handle)
        self.pulled += 1
        if self.pull_moves < 0:
            self.pull_moves = self._moved()

    def _dot_product(mut self, product: Int, value: Lent, given: Lent, answer: Lent, count_of: Int, step: Int,
                     stride: Int) raises:
        """Lane w1418, WHAT IS SERVED OF 'dot' (module note): `count_of` products of the form's one number
        D = sum(u * output), the inputs placed already (`_inputs`, which also found where u was lent). ONE call of the
        library, one recorded replay. `product`:
          0              pulls: product p reads its cotangent's ONE word at `given` + p * step and writes c J^T u in the
                         variables at `answer` + p * stride
          _OWN_PUSHES    products with D's Jacobian: p reads its direction, the variables' n words, and writes ONE word,
                         u J v, at `answer` + p * stride
          _OWN_SECOND    products with D's second derivative: p reads its direction and writes sum_i u_i H_i v, n words
        The seed's record carries `given`, says the product and names the weights (its words 11 to 13, free where the
        output has 5 axes or fewer: autograd/session_op_admit.mojo OWN_WEIGHTS). The value's one word is written once.
        REFUSED in words: an output of 6 to 8 axes (the record then has no word for the weights), and a direction of
        variables that the form does not hold in the program's own order (the session reads a direction one input of the
        PROGRAM behind another). A second derivative's refusal carries the word that lets a family take the product by
        two gradient asks (`replay_no_second`), as the session's own does."""
        var named = String(NO_SECOND_HERE) if product == _OWN_SECOND else String("")
        if self.output_rank > 5:
            raise Error("ValueError: " + self.where + ": " + named + "a product of the 'dot' form is asked of a program "
                        + "whose output has at most 5 axes; this one has " + String(self.output_rank))
        var count = len(self.sizes)
        if product != 0:
            var last = -1
            for j in range(self.data, self.held):  # small-loop(the variables' inputs, in the form's order)
                if self.d_from[j] <= last:
                    raise Error("ValueError: " + self.where + ": " + named + "a product with a direction in the variables "
                                + "of the 'rot+dot' form is asked where the form holds them in the program's own order")
                last = self.d_from[j]
        self._place(count + 1, value, 0)
        self._place(count, given, 0)
        var seed_at = DEVICE_ARRAY_WORDS * count
        self.records[seed_at + _OWN_FLAGS] = Int64(product | _OWN_WEIGHTS | (_OWN_REPEATS if count_of != 1 else 0))
        self.records[seed_at + _OWN_STRIDE] = Int64(stride if count_of != 1 else 0)
        self.records[seed_at + _OWN_PULLS] = Int64(count_of if count_of != 1 else 0)
        self.records[seed_at + _OWN_STEP] = Int64(step if count_of != 1 else 0)
        var lent_at_u = self.at_u  # (a copy: `self` is written below)
        self.records[seed_at + _OWN_WEIGHTS_AT] = Int64(lent_at_u.base + 4 * lent_at_u.at)
        self.records[seed_at + _OWN_WEIGHTS_AT + 1] = Int64(lent_at_u.at)
        self.records[seed_at + _OWN_WEIGHTS_AT + 2] = Int64(self.own_outputs)
        if product == _OWN_PUSHES:
            # (the session writes the answers from the FIRST variable's place on, one word each: the first variable of
            # the program's order, which is the form's first: the test above; the other records are never written)
            var first = self.d_from[self.data]
            for k in range(count):  # small-loop(the program's inputs: their gradients' places, two words each)
                self._place(count + 2 + k, answer if k == first else value, 0)
        else:
            self._gradients_at(answer, value)
        # (a later pull, push or evaluation writes the seed record's flags and its three words again; the weights' words
        # are read by a call that carries _OWN_WEIGHTS alone)
        var handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.vjp_datas,
                                  self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        verify_c_result_free(handle)
        self.pulled += 1
        if self.pull_moves < 0:
            self.pull_moves = self._moved()

    def pull_slots(mut self, point: Lent, args: Lent, value: Lent, cotangent: Lent, gradient: Lent, step: Int,
                   stride: Int, pulls: Int) raises:
        """`pulls` (>= 1) products with J^T at the variables lent at `point` (module note, THE CONTRACT): the output's
        words written at `value`; pull p reads its cotangent, `outputs` words, from word cotangent.at + p * step on and
        writes J^T of it, n words, from word gradient.at + p * stride on. The cotangents are only read and may overlap
        one another; the value and the gradients overlap nothing. One call of the library where the output's rank is
        5 or less (one recorded replay, `pulls` backwards); a call a pull for an output of rank 6 to 8, whose record
        has no free words: the same words either way."""
        if self.variables < 0:
            raise Error("RuntimeError: " + self.where + ": a program is replayed after `variables_are`")
        if pulls < 1:
            raise Error("ValueError: " + self.where + ": a pull of a program is asked at least once, got "
                        + String(pulls))
        if self.form > FORM_ROT:  # (the one compare a pull of a program itself made before lane w1418)
            if (self.form & FORM_ADJOINT) != 0:
                var words = _adjoint_no_jacobian()
                raise Error("ValueError: " + self.where + ": " + words)
            # lane w1418: the 'dot' form's one number pulled with each cotangent's one word: c J^T u
            self._inputs(point, args)
            self._dot_product(0, value, cotangent, gradient, pulls, step, stride)
            return
        self._inputs(point, args)
        if pulls == 1 or self.output_rank <= 5:
            self._pull(value, cotangent, gradient, pulls, step, stride)
            return
        for p in range(pulls):  # driver-loop: over the pulls of an output of rank 6 to 8 (one call of the library each)
            self._pull(value, Lent(cotangent.base, cotangent.at + p * step), Lent(gradient.base, gradient.at + p * stride),
                       1, 0, 0)

    def _push(mut self, value: Lent, direction: Lent, answer: Lent, pushes: Int, step: Int, stride: Int) raises:
        """`pushes` products J v, the inputs placed already: ONE call of the library (one recorded replay, the pull
        recorded once, a backward a direction: autograd/program_slots_push.mojo). The seed's record carries the first
        direction and says the form; the first variable's gradient record carries the first answer."""
        var count = len(self.sizes)
        self._place(count + 1, value, 0)
        self._place(count, direction, 0)
        var seed_at = DEVICE_ARRAY_WORDS * count
        self.records[seed_at + _OWN_FLAGS] = Int64(_OWN_PUSHES | (_OWN_REPEATS if pushes != 1 else 0))
        self.records[seed_at + _OWN_STRIDE] = Int64(stride if pushes != 1 else 0)
        self.records[seed_at + _OWN_PULLS] = Int64(pushes if pushes != 1 else 0)
        self.records[seed_at + _OWN_STEP] = Int64(step if pushes != 1 else 0)
        for k in range(count):  # small-loop(the program's inputs: their gradients' places, two words each)
            # (the session writes the answers from the FIRST variable's place on, the output's words each; the other
            # records are places it never writes)
            self._place(count + 2 + k, answer if k == self.data else value, 0)
        # (a later pull writes the seed record's four words again: `_pull`)
        var handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.vjp_datas,
                                  self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        verify_c_result_free(handle)
        self.pulled += 1
        if self.pull_moves < 0:
            self.pull_moves = self._moved()

    def push_slots(mut self, point: Lent, args: Lent, value: Lent, direction: Lent, answer: Lent, step: Int,
                   stride: Int, pushes: Int) raises:
        """`pushes` (>= 1) products with J at the variables lent at `point` (lane w1261; module note THE CONTRACT): the
        output's words written at `value`; push p reads its direction, the n words of the variables one input behind
        another, from word direction.at + p * step on and writes J of it, `outputs` words, from word answer.at + p *
        stride on. The directions are only read and may overlap; the value and the answers overlap nothing. One call
        of the library where the output's rank is 5 or less; a call a push for a rank of 6 to 8. REFUSED in the
        session's words where a node of the program, or of a rule of a function it calls, has a first-order rule
        alone: the caller then takes the Jacobian by rows (`pull_slots`)."""
        if self.variables < 0:
            raise Error("RuntimeError: " + self.where + ": a program is replayed after `variables_are`")
        if pushes < 1:
            raise Error("ValueError: " + self.where + ": a product with a program's Jacobian is asked at least once, got "
                        + String(pushes))
        if self.held <= self.data:
            raise Error("ValueError: " + self.where + ": a product with a program's Jacobian needs a variable")
        if self.form != 0:  # (the one compare a product of a program itself made before lane w1418)
            if (self.form & FORM_ADJOINT) != 0:
                var words = _adjoint_no_jacobian()
                raise Error("ValueError: " + self.where + ": " + words)
            if (self.form & FORM_DOT) == 0:
                raise Error("ValueError: " + self.where + ": a product J v is asked of a program as it was saved or of "
                            + "its 'dot' form, not of the 'rot' form alone")
            # lane w1418: J v of the 'dot' form's one number, one word a direction: u J v
            self._inputs(point, args)
            self._dot_product(_OWN_PUSHES, value, direction, answer, pushes, step, stride)
            return
        self._inputs(point, args)
        if pushes == 1 or self.output_rank <= 5:
            self._push(value, direction, answer, pushes, step, stride)
            return
        for p in range(pushes):  # driver-loop: over the pushes of an output of rank 6 to 8 (one call of the library each)
            self._push(value, Lent(direction.base, direction.at + p * step), Lent(answer.base, answer.at + p * stride),
                       1, 0, 0)

    def _second(mut self, value: Lent, direction: Lent, answer: Lent, products: Int, step: Int, stride: Int) raises:
        """`products` products H v, the inputs placed already: ONE call of the library (one recorded replay, the pull
        recorded once and bound to the graph, a backward a direction: autograd/program_slots_second.mojo). The seed's
        record carries the first direction and says the form; the variables' gradient records carry the first answer,
        one input behind another, as a gradient's."""
        var count = len(self.sizes)
        self._place(count + 1, value, 0)
        self._place(count, direction, 0)
        var seed_at = DEVICE_ARRAY_WORDS * count
        self.records[seed_at + _OWN_FLAGS] = Int64(_OWN_SECOND | (_OWN_REPEATS if products != 1 else 0))
        self.records[seed_at + _OWN_STRIDE] = Int64(stride if products != 1 else 0)
        self.records[seed_at + _OWN_PULLS] = Int64(products if products != 1 else 0)
        self.records[seed_at + _OWN_STEP] = Int64(step if products != 1 else 0)
        self._gradients_at(answer, value)
        # (a later pull or push writes the seed record's four words again: `_pull`, `_push`)
        var handle = _call_packed(self.program_family, self.program, _Q_VJP_IF, self.vjp_packed, self.vjp_datas,
                                  self.vjp_ranks, self.vjp_shapes, self.vjp_dtypes)
        verify_c_result_free(handle)
        self.pulled += 1
        if self.pull_moves < 0:
            self.pull_moves = self._moved()

    def second_slots(mut self, point: Lent, args: Lent, value: Lent, direction: Lent, answer: Lent, step: Int,
                     stride: Int, products: Int) raises:
        """`products` (>= 1) products with the SECOND derivative of the program's one number at the variables lent at
        `point` (lane w1401; module note THE CONTRACT): the output's one word written at `value`; product p reads its
        direction, the n words of the variables one input behind another, from word direction.at + p * step on and
        writes H of it, n words in the variables' order, from word answer.at + p * stride on. The directions are only
        read and may overlap; the value and the answers overlap nothing. One call of the library. REFUSED in the
        session's words, which name the function: a program whose output is more than one word, and a node whose rule
        cannot be differentiated in its inputs (autograd/program_slots_second.mojo WHAT IS REFUSED); the caller that
        reads that refusal by its word (`replay_no_second`), and it alone, takes the product by two gradient asks
        (optimize/difference_body.mojo) or says so."""
        if self.variables < 0:
            raise Error("RuntimeError: " + self.where + ": a program is replayed after `variables_are`")
        if products < 1:
            raise Error("ValueError: " + self.where + ": a product with a program's second derivative is asked at least "
                        + "once, got " + String(products))
        if self.held <= self.data:
            raise Error("ValueError: " + self.where + ": a product with a program's second derivative needs a variable")
        if self.form != 0:  # (the one compare a product of a program itself made before lane w1418)
            if (self.form & FORM_ADJOINT) != 0:
                raise Error("ValueError: " + self.where + ": the second derivative of the adjoint equations of a "
                            + "right-hand side that calls a function of the library is a third derivative of that "
                            + "function, which the library does not take through a call")
            if (self.form & FORM_DOT) == 0:
                raise Error("ValueError: " + self.where + ": a product H v is asked of a program as it was saved or of "
                            + "its 'dot' form, not of the 'rot' form alone")
            # lane w1418: H v of the 'dot' form's one number, sum_i u_i H_i v: exact, where two gradient asks apart
            # kept about four digits (the implicit-function rules' question: optimize/rules_solvers.mojo `_ask_hessian`)
            self._inputs(point, args)
            self._dot_product(_OWN_SECOND, value, direction, answer, products, step, stride)
            return
        if self.output_rank > 5 and products != 1:
            raise Error("ValueError: " + self.where + ": several products H v in one call are asked of a program whose "
                        + "one number has at most 5 axes")
        self._inputs(point, args)
        self._second(value, direction, answer, products, step, stride)

    def crossed(self) -> Int:
        """What the function nodes of EVERY replay of the solve moved between the host and the device (module note, THE
        COUNT): what one run moved times the runs, and what one VJP moved times the VJPs. 0: every function of the
        program read its arrays where they lay. Reads nothing: the two reports were read at the first replay of each
        kind."""
        return max(self.run_moves, 0) * self.runs + max(self.pull_moves, 0) * self.pulled

    def _moved(self) raises -> Int:
        """What the function nodes of the program's LAST replay moved: the uploads and the downloads its session
        counted where the bytes moved (Session.function_report), summed over the nodes. Once a kind of replay a
        solve."""
        var none = List[Int]()
        var no_ranks = List[Int64]()
        var handle = _call(self.family, self.session, _Q_FUNCTION_REPORT, List[String](), List[SchemaValue](), none,
                           no_ranks, none, no_ranks)
        var total = 0
        try:
            var at = _field(handle, String("report"))
            if at >= 0:
                var kept = result_at(handle)
                ref field = kept[].arrays[at]
                var raw = List[UInt8](capacity=len(field.data))
                for e in range(len(field.data)):  # small-loop(the report's bytes, once a solve)
                    if field.data[e] == 0:
                        break
                    raw.append(field.data[e])
                var doc = JsonDoc()
                var rows = json_parse(doc, raw)
                for i in range(json_count(doc, rows)):  # small-loop(the program's function nodes)
                    var row = json_item(doc, rows, i)
                    total += json_number_int(doc, json_member(doc, row, "uploads"))
                    total += json_number_int(doc, json_member(doc, row, "downloads"))
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return total

    def close(mut self):
        """The program and its session freed; never raises (a release path)."""
        try:
            if self.program != 0:
                verify_c_free(self.program_family, self.program)
            self.program = 0
            if self.session != 0:
                verify_c_free(self.family, self.session)
            self.session = 0
        except:
            self.program = 0
            self.session = 0
