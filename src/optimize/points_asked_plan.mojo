# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHICH EVALUATOR A PROGRAM TAKES IN A LAUNCH OF MANY POINTS, decided once when a call is admitted (lane w1256, 2026-12-31), and the plan
that stands for a program that calls functions of the library.

  points_asks      whether a UserObjective's program calls the library, so that the family runs its asking launches. A program its
                   construction lowered answers False after the state is looked up and its length words are read; every other state
                   answers False too, and whatever refused it refuses it in its own words. Only where the plan is made later than the
                   column is chosen: one lookup of the state a program, once a call
  points_plan      the plan of a family's admission: the lowered one, or, of a program that calls the library, THE ASKING PLAN

THE ASKING PLAN has a plan's header and inputs' table, so an admission reads its inputs, its values and their shape as it does any
plan's, and NO INSTRUCTION. Its output is the scratch word behind its inputs, and its scratch is a unit's words
(optimize/points_asked_cells.mojo). Its constants say where the program is: [PA_MARK, whether the program is WHOLE, the evaluations a unit
may make, the bytes of the path, the path a byte a word]. Each is a small whole number held as a value, so the widening of a plan
(usermodel/lower.mojo `um_widen_plan`) keeps it.
A WHOLE program was saved over all the points at once (scipy.odr's form); its plan here is of one point (`points_one`), and only a
replay of all of them together can serve it.

Host; once a call and program. No state."""
from autograd.program_literals import ProgramLiterals
from bayes.bayes_schema import BAYES_USER_HEAD
from core.cluster_member_words import member_words_f32_slots
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_state_entry import member_state_find
from core.d64_words import dv
from optimize.fn_shared import opt_objective_packed, opt_objective_plan_wide
from optimize.points_asked_cells import pa_unit_words
from optimize.points_form import ABOUT_CENTRE, ABOUT_NONE, FORM_MARK, PointsForm, points_form, points_form_word
from usermodel.arith import int_word, word_int
from usermodel.lower import UmAsked, um_plan_header, um_record_asked, um_record_file
from usermodel.words import (
    UH_CONST, UH_D, UH_INST, UH_MAGIC, UH_NCONST, UH_NIN, UH_NINST, UH_OUT, UH_OUTN, UH_OUT_COLS, UH_OUT_ROWS, UH_SLOTS, UH_VERSION,
    UH_WORDS, UM_MAGIC, UM_VERSION, uh_in_size, uh_in_slot,
)

comptime PA_MARK = Float32(1256.0)
comptime _C_MARK = 0
comptime _C_WHOLE = 1
comptime _C_EVALUATIONS = 2
comptime _C_BYTES = 3
comptime _C_PATH = 4


def _asked(handle: Int, mut path: String) raises -> UmAsked:
    """What the program of the UserObjective `handle` asks, and the file it was saved to; `asks` False where the point evaluator, or a
    refusal of the lowering, has it."""
    var none = UmAsked()
    if handle == 0:
        return none^
    var entry = member_state_find(handle)
    ref record = entry[].record
    if record.name != "UserObjective":
        return none^
    ref w = record.words
    var count = Int(w[1]) if len(w) > 1 else 0
    if count >= 1 and len(w) >= BAYES_USER_HEAD + member_words_f32_slots(count):
        return none^  # (its plan is packed)
    for k in range(len(record.keys)):  # small-loop(the specification's named values: one or two)
        if record.keys[k] == "program" and record.values[k].kind == SCHEMA_VALUE_TEXT and len(record.values[k].texts) == 2:
            return _formed(record.values[k].texts[0], record.values[k].texts[1], path)
        if record.keys[k] != "program" or record.values[k].kind != SCHEMA_VALUE_TEXT or len(record.values[k].texts) != 0:
            continue
        path = record.values[k].text.copy()
        var saved = um_record_file(path)
        return um_record_asked(saved.ints, saved.what)
    return none^


def _formed(word: String, saved: String, mut path: String) raises -> UmAsked:
    """`_asked` of a form [word, saved] of a program that calls the library (lane w1265; optimize/points_form.mojo): the form's inputs and
    answers, and for `path` the form's place. `asks` False for every other form: the lowering writes it, or refuses it in its words."""
    var none = UmAsked()
    var form = points_form(word)
    if not form.on:
        return none^
    var own = um_record_file(saved)
    var asked = um_record_asked(own.ints, own.what)
    if not asked.asks or asked.outputs < 1 or form.seed >= asked.outputs:
        return none^
    if form.weighed():
        asked.inputs.append(asked.outputs)
    if form.about == ABOUT_CENTRE:
        asked.inputs.append(form.count)
    asked.outputs = form.count
    asked.rows = 1
    asked.cols = form.count
    path = word + String(FORM_MARK) + saved
    return asked^


def points_asks(handle: Int) raises -> Bool:
    """Whether the program of the UserObjective `handle` (0: none) calls functions of the library (module note)."""
    var path = String("")
    return _asked(handle, path).asks


def points_plan(handle: Int, where: String, wrong: String, mut wide: ProgramLiterals, evaluations: Int = 2,
                derived: Bool = False) raises -> List[Float32]:
    """The plan of the UserObjective `handle` for a body that makes at most `evaluations` evaluations a unit (module note). `derived`:
    some launch of the call asks the derivative of its values (optimize/points_asked_cells.mojo `pa_unit_words`). `wrong`: what a state of another class is told (optimize/fn_shared.mojo `opt_objective_plan_wide`)."""
    var packed = List[Float32]()
    if opt_objective_packed(handle, packed, wide):  # (the one lookup and the one plan of every other program)
        return packed^
    var path = String("")
    var asked = _asked(handle, path)
    if not asked.asks:
        return opt_objective_plan_wide(handle, where, wrong, wide)
    if asked.outputs < 1:
        raise Error("ValueError: " + where + ": the program must answer one array of numbers; '" + path + "' answers another count of "
                    + "outputs, or an empty one")
    var rows = asked.rows
    var cols = asked.cols
    if rows < 1:
        rows = 1
        cols = asked.outputs
    return points_plan_of(path, asked.inputs, asked.outputs, rows, cols, evaluations, derived)


def points_plan_of(path: String, inputs: List[Int], outputs: Int, rows: Int, cols: Int, evaluations: Int,
                   derived: Bool = False) -> List[Float32]:
    """The asking plan of the program saved at `path` (or of the derived form whose place it is: usermodel/replay.mojo `replay_place`),
    for a caller that has its inputs' and its output's words already (lane w1264: optimize/many_asked.mojo)."""
    var bytes = List[Float32]()
    var text = path.as_bytes()
    for k in range(len(text)):  # small-loop(a path's bytes)
        bytes.append(Float32(Int(text[k])))
    return _made(inputs, outputs, rows, cols, False, evaluations, bytes, derived)


def _made(sizes: List[Int], outputs: Int, rows: Int, cols: Int, whole: Bool, evaluations: Int, path: List[Float32],
          derived: Bool) -> List[Float32]:
    var head = UH_WORDS + 2 * len(sizes)
    var plan = List[Float32](length=head, fill=Float32(0.0))
    var d = 0
    for k in range(len(sizes)):  # small-loop(the program's inputs)
        plan[uh_in_size(k)] = int_word(sizes[k])
        plan[uh_in_slot(k)] = int_word(d)
        d += sizes[k]
    plan[UH_MAGIC] = int_word(UM_MAGIC)
    plan[UH_VERSION] = int_word(UM_VERSION)
    plan[UH_NINST] = int_word(0)
    plan[UH_SLOTS] = int_word(pa_unit_words(d, outputs, evaluations, derived))
    plan[UH_D] = int_word(d)
    plan[UH_NIN] = int_word(len(sizes))
    plan[UH_INST] = int_word(head)
    plan[UH_CONST] = int_word(head)
    plan[UH_NCONST] = int_word(_C_PATH + len(path))
    plan[UH_OUT] = int_word(d)
    plan[UH_OUTN] = int_word(outputs)
    plan[UH_OUT_ROWS] = int_word(rows)
    plan[UH_OUT_COLS] = int_word(cols)
    plan.append(PA_MARK)
    plan.append(Float32(1.0) if whole else Float32(0.0))
    plan.append(Float32(evaluations))
    plan.append(Float32(len(path)))
    for k in range(len(path)):  # small-loop(a path's bytes)
        plan.append(path[k])
    return plan^


def points_is_asked(plan: List[Float32]) -> Bool:
    """Whether a plan of an admission is an asking one: no instruction, and an output that is the word behind its inputs, which no
    lowered program has (without an instruction its output is an input or a constant)."""
    if len(plan) < UH_WORDS or um_plan_header(plan, UH_NINST) != 0 or um_plan_header(plan, UH_NCONST) < _C_PATH:
        return False
    if um_plan_header(plan, UH_OUT) != um_plan_header(plan, UH_D):
        return False
    return plan[um_plan_header(plan, UH_CONST) + _C_MARK] == PA_MARK


def points_one(plan: List[Float32], n: Int, evaluations: Int, where: String, name: String) raises -> List[Float32]:
    """The asking plan of ONE of the n points of a program saved over all of them: each input of n numbers becomes one of one number, and
    so does the answer. Refused in words where the program has another shape."""
    var consts = um_plan_header(plan, UH_CONST)
    var sizes = List[Int]()
    for k in range(um_plan_header(plan, UH_NIN)):  # small-loop(the program's inputs)
        var size = um_plan_header(plan, uh_in_size(k))
        if size != 1 and size != n:
            raise Error("ValueError: " + where + ": the program of " + name + " calls functions of the library and holds all "
                        + String(n) + " points at once; each of its inputs then holds one number, or one for each point, and input "
                        + String(k) + " holds " + String(size) + ". Give every parameter an input of its own, or save the program "
                        + "over one point")
        sizes.append(1)
    if um_plan_header(plan, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(um_plan_header(plan, UH_OUTN))
                    + " numbers for " + String(n) + " points; it answers one for each")
    var path = List[Float32]()
    for k in range(consts + _C_PATH, len(plan)):  # small-loop(a path's bytes)
        path.append(plan[k])
    return _made(sizes, 1, 1, 1, True, evaluations, path, False)  # (of one value a block's gradient is the derivative)


def points_remade(plan: List[Float32], evaluations: Int, derived: Bool = False) -> List[Float32]:
    """The asking plan with another count of evaluations a unit, or with room for the derivative (`points_plan`): an admission that
    learns either after the program."""
    var consts = um_plan_header(plan, UH_CONST)
    var sizes = List[Int]()
    for k in range(um_plan_header(plan, UH_NIN)):  # small-loop(the program's inputs)
        sizes.append(um_plan_header(plan, uh_in_size(k)))
    var path = List[Float32]()
    for k in range(consts + _C_PATH, len(plan)):  # small-loop(a path's bytes)
        path.append(plan[k])
    return _made(sizes, um_plan_header(plan, UH_OUTN), um_plan_header(plan, UH_OUT_ROWS), um_plan_header(plan, UH_OUT_COLS),
                 plan[consts + _C_WHOLE] != Float32(0.0), evaluations, path, derived)


def points_weighed(plan: List[Float32], evaluations: Int) -> List[Float32]:
    """The asking plan of the program's slopes weighed by a gradient in its values (lane w1265; optimize/points_form.mojo, `slopes -1 0 D 0`):
    its inputs, then the M weights; D answers, sum_e u_e d f_e / d v_j for every number v_j it takes, by one pull."""
    var consts = um_plan_header(plan, UH_CONST)
    var d = um_plan_header(plan, UH_D)
    var sizes = List[Int]()
    for k in range(um_plan_header(plan, UH_NIN)):  # small-loop(the program's inputs)
        sizes.append(um_plan_header(plan, uh_in_size(k)))
    sizes.append(um_plan_header(plan, UH_OUTN))
    var word = points_form_word(-1, 0, d, ABOUT_NONE) + String(FORM_MARK)
    var text = word.as_bytes()
    var path = List[Float32]()
    for k in range(len(text)):  # small-loop(the form's word)
        path.append(Float32(Int(text[k])))
    for k in range(consts + _C_PATH, len(plan)):  # small-loop(a path's bytes)
        path.append(plan[k])
    return _made(sizes, d, 1, d, plan[consts + _C_WHOLE] != Float32(0.0), evaluations, path, False)


struct PointsPlace(Copyable, Movable):
    """An asking plan among a column's 64-bit plans: where it begins, its program's file, its inputs and values in numbers, the evaluations
    of a unit, whether every input is one number, and whether the program is whole (module note)."""

    var at: Int
    var path: String
    var inputs: Int
    var outputs: Int
    var evaluations: Int
    var singles: Bool
    var whole: Bool
    #: lane w1265: of a form of the program (optimize/points_form.mojo): its numbers; `path` is then the program's own file
    var form: PointsForm

    def __init__(out self):
        self.form = PointsForm()
        self.at = -1
        self.path = String("")
        self.inputs = 0
        self.outputs = 0
        self.evaluations = 0
        self.singles = True
        self.whole = False


def points_places(plans: List[UInt64]) raises -> List[PointsPlace]:
    """The asking plans among `plans`, one plan behind another as a column holds them."""
    var places = List[PointsPlace]()
    var at = 0
    while at + UH_WORDS <= len(plans):  # small-loop(a call's programs: at most three, or two a variable)
        var consts = at + word_int(plans[at + UH_CONST])
        var count = word_int(plans[at + UH_NCONST])
        if (word_int(plans[at + UH_NINST]) == 0 and word_int(plans[at + UH_OUT]) == word_int(plans[at + UH_D]) and count >= _C_PATH
                and _number(plans[consts + _C_MARK]) == Int(PA_MARK)):
            places.append(_place(plans, at, consts))
        at = consts + count
    return places^


def _number(word: UInt64) -> Int:
    """A constant that holds a small whole number."""
    var v = dv(word)
    return Int(v) if v >= 0.0 and v <= 1048576.0 else -1


def _place(plans: List[UInt64], at: Int, consts: Int) raises -> PointsPlace:
    var made = PointsPlace()
    made.at = at
    made.inputs = word_int(plans[at + UH_D])
    made.outputs = word_int(plans[at + UH_OUTN])
    made.whole = _number(plans[consts + _C_WHOLE]) != 0
    made.evaluations = _number(plans[consts + _C_EVALUATIONS])
    for k in range(word_int(plans[at + UH_NIN])):  # small-loop(the program's inputs)
        made.singles = made.singles and word_int(plans[at + uh_in_size(k)]) == 1
    var bytes = List[UInt8]()
    for k in range(_number(plans[consts + _C_BYTES])):  # small-loop(a path's bytes)
        bytes.append(UInt8(_number(plans[consts + _C_PATH + k])))
    _named(made, bytes)
    return made^


def _named(mut made: PointsPlace, bytes: List[UInt8]) raises:
    """A place's file, and the form before the mark where it has one."""
    var text = String(from_utf8=Span(bytes))
    var mark = text.find(String(FORM_MARK))
    if mark >= 0:
        made.form = points_form(String(text[byte=0:mark]))
    if made.form.on:
        made.path = String(text[byte=mark + 1:])
    else:
        made.path = text^


def points_place(plan: List[Float32]) raises -> PointsPlace:
    """`points_places` of one float32 plan of an admission."""
    var made = PointsPlace()
    var consts = um_plan_header(plan, UH_CONST)
    made.at = 0
    made.inputs = um_plan_header(plan, UH_D)
    made.outputs = um_plan_header(plan, UH_OUTN)
    made.whole = plan[consts + _C_WHOLE] != Float32(0.0)
    made.evaluations = Int(plan[consts + _C_EVALUATIONS])
    for k in range(um_plan_header(plan, UH_NIN)):  # small-loop(the program's inputs)
        made.singles = made.singles and um_plan_header(plan, uh_in_size(k)) == 1
    var bytes = List[UInt8]()
    for k in range(Int(plan[consts + _C_BYTES])):  # small-loop(a path's bytes)
        bytes.append(UInt8(Int(plan[consts + _C_PATH + k])))
    _named(made, bytes)
    return made^
