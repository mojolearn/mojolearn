# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE INTERFACE (lane w1110, 2026-12-30; AGENTS.md "Where a body lives": "A derivative rule lives with its operation,
in that operation's family, and registers through the rule interface. The engine imports no family's rules"). What the
differentiation engine and a family's rules say to each other, and nothing else: no rule, no table of rules and no family
is imported here.

WHO STANDS ON WHICH SIDE.
  the engine      the session (autograd/ops_api.mojo, through autograd/function_rules.mojo, its one caller of this
                  interface), the member node, estimators over estimators, and the deriver
                  (autograd/function_rule_state.mojo) where a statement names a function of another family. It fills a
                  `RuleAsk`, calls `rule_door_call` and reads a `RuleMade`.
  a family        the modules that hold the rules of ONE family's operations, in that family's directory, compiled into
                  that family's library unit. It answers through its unit's rows (`<family>/rule_rows_<unit>.mojo`: one
                  function, `(operation, ask, made) -> handled`), written with autograd/function_rule_kit.mojo and
                  function_rule_state.mojo.
  between them    autograd/rule_rows.mojo, `rule_rows_door`: in the single library it calls every unit's rows, which are
                  compiled in; in the split library (capi/split/front/autograd/rule_rows.mojo, staged over it) it asks the
                  unit that holds the function (core/split_unit.mojo SPLIT_OP_RULE), so the engine's unit compiles no rule.

THE DOOR IS AN ADDRESS. `RuleAsk.door` is the code address of `rule_rows_door`, which the engine's caller sets and a
family's rule hands on (autograd/function_rule_kit.mojo `RuleCall.door`, `RuleProgram.door`): a statement of one family
that names a function of another (`s.call("linalg.eigh", ..)`) asks for that function's rule through the same address
(RULE_OP_INLINE). So no rule module imports autograd/rule_rows.mojo, the rows import the rules, and there is no cycle.

THE OPERATIONS (each `RuleAsk` field an operation reads and each `RuleMade` field it writes; every other is left as made):
  RULE_OP_FIND        name                          rule (-1: none), traits (RULE_T_*), number (FN_EXTENT_*)
  RULE_OP_BUILD       rule, name, the node's words  ruled, forward, backward, saved, guard; guard.text alone where the
                                                    rule itself says why it has none for these arguments
  RULE_OP_INLINE      name, the call's words, tail  the same for a function a statement calls: its rule's programs,
                                                    unfinished by the session; text: what `ruled` False adds
  RULE_OP_EXTENT      rule, record                  number: what the binding depends on that no shape holds
  RULE_OP_UNMET       rule, record                  text: the condition this call did not meet, "" for none
  RULE_OP_FAILED      rule, text                    text: what an error of the rule's forward program means
  RULE_OP_WORDS       name                          text: what a refusal adds for this name (appended by each unit asked)
  RULE_OP_MEMBER      name, rule, keys, values,     names (the construction parameters the rule reads), number (the net
                      array_keys                    mark, RULE_NET_*), ruled (the call's values leave the rule's map; True
                                                    where no family answers), traits bit RULE_T_MOVES
  RULE_OP_FIT_KEYS    name                          names: the parameters a rule through the class's fit reads
  RULE_OP_STATE       state, text (a key), table    value: what a rule is bound with that the state alone shows
                      (RULE_STATE_*)                (a kernel object's text, its held numbers, its theta's text)
  RULE_OP_COMPOSED    name (a class)                text: the line that says how the class's answers are made of its
                                                    members' (autograd/member_compose.mojo THE LINE), "" for a class
                                                    that is made of none
                      table RULE_COMPOSED_SHARES    instead the numbers by which an explainer's values are made of its
                                                    model's answers (`RULE_COMPOSED_SHARES`)
                      table RULE_COMPOSED_COLUMNS   instead which columns each entry of a state reads
                      table RULE_COMPOSED_PROGRAM   instead a ready model of the family's as a saved program
  RULE_OP_TAPE        name (a function)             value.numbers: what the backward of the SESSION'S OWN operation of that
                                                    name is made of, where the tape runs it itself and its derivative is
                                                    a few numbers of the family (fft.fft: x_fft/fft_rule.mojo)
`record`: four lists of the session's record of the call (the names of its outputs, where each lies in its RESULT, their
numbers, its warnings), by their addresses (`RuleAsk.record_*`), read in place by the family that owns the rule
(`rule_record_*`) and by no one else: a family compiles these four leaf types and nothing of the session's record
(autograd/function_node.mojo `FnRecord`). `state` a C state's handle.

A RULE'S NUMBER is its family's own (the ranges of the modules; a `find` answers numbers of its own range only). The
HANDLE the session keeps (`FnPlan.rule`) is that number plus, in a split library, the unit that answered it
(core/rule_route.mojo `RULE_UNIT_STRIDE`): opaque to the session, which compares it with -1 alone. `rule_door_call` puts it
together after a FIND and parts it before every other question, so a family sees its own number.

THE DOOR'S THREE WORDS are the operation, the address of a `RuleRoute` (core/rule_route.mojo: the question's name, the unit its
handle names, the addresses of the RuleAsk and the RuleMade) and 0. The split library's form of the door reads the route alone:
it compiles nothing of this module.

CARE. FIND runs once per function or method per session, at the first call that a gradient is asked of (autograd/ops_api.mojo
`_function_rule`; for a function given a tensor for a value: at the node's plan); MEMBER once per method node per session
without a rule (`_member_marks`: the layers' family alone has an answer) and once with its rule, after FIND; COMPOSED once per class per session that records, at the first call of the class; BUILD, INLINE,
FIT_KEYS and STATE once per binding (a node, an output and a set of shapes); EXTENT and UNMET once per recorded call of a node whose rule asks for them
(a solver, a determinant, a matrix equation that warned: one test of `traits` for every other); TAPE once per tape, at the first
Fourier transform it records of a value that requires a gradient; FAILED and WORDS on a refusal's path. One indirect call each, at a whole-operation boundary; nothing here runs per element, and a call that
records no gradient reaches none of it. State: none. Unsafe memory operations: `rule_ask_at`, `rule_made_at` and the
four `rule_record_*` (an address as the struct or the list it is, the split library's own form: core/split_unit.mojo
`split_put_plan`, `split_table_at`)."""
from core.column_forward import column_call3
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
# THE OPERATIONS' codes and the route of a question are the floor's (core/rule_route.mojo), imported here for the engine and the
# families, which import them from this module
from core.rule_route import (
    RULE_OP_FIND, RULE_OP_BUILD, RULE_OP_INLINE, RULE_OP_EXTENT, RULE_OP_UNMET, RULE_OP_FAILED, RULE_OP_WORDS, RULE_OP_MEMBER,
    RULE_OP_FIT_KEYS, RULE_OP_STATE, RULE_OP_COMPOSED, RULE_OP_TAPE, RULE_UNIT_STRIDE, RULE_WORDS_NET_MOVED, RuleRoute, rule_number,
    rule_unit,
)
from autograd.function_node_words import FnGuard, FnOut
from autograd.program import OpsProgram
from autograd.rankn import ShapeN

#: what a rule is beside its programs (`RuleMade.traits`, decided once with the rule):
#:   RULE_T_PAIRS    it serves complex arrays held as float pairs (linalg.expm, linalg.solve_sylvester)
#:   RULE_T_PARTS    it reads a sparse argument by its parts (sparse.linalg, sparse, sparse.csgraph)
#:   RULE_T_VALUES   it reads a tensor given for a VALUE of its function as an array of its own, by the value's name
#:   RULE_T_SOLVER   a solver's: it reads such a tensor as an input of its own (SciPy's args), its binding depends on an
#:                   extent of the call (RULE_OP_EXTENT) and it holds for a call that meets its conditions (RULE_OP_UNMET,
#:                   RULE_OP_FAILED)
#:   RULE_T_WARNED   a call that left a warning may not meet it (RULE_OP_UNMET; a matrix equation that moved eigenvalues)
#:   RULE_T_MOVES    (RULE_OP_MEMBER) a forward of the layer class moves what the layer holds
#:   RULE_T_LINES    beside RULE_T_VALUES: a tensor with an axis given for a value is a LINE of numbers even where it holds one
#:                   (the frequencies of a response: a lone number there is a count of them); without it one element is a number
comptime RULE_T_PAIRS = 1
comptime RULE_T_PARTS = 2
comptime RULE_T_VALUES = 4
comptime RULE_T_SOLVER = 8
comptime RULE_T_WARNED = 16
comptime RULE_T_MOVES = 32
comptime RULE_T_LINES = 64
#: lane w1439 (audit w1430, T8): RULE_T_ONCE: the rule's formula is the function's derivative ON A SURFACE OR AT A CHOICE
#: of its arguments alone (a matrix on the rotations, a point on the sphere, the level set of an error): a derivative OF
#: THE RULE is not the function's second derivative off it. The session refuses a second derivative through such a rule
#: in words (autograd/ops_api.mojo `_rule_recorded`, the walk that binds a rule's saved tensors to the graph); its first
#: derivative, and a product with its Jacobian, are served as every rule's. A family says it of a NAME
#: (autograd/rule_family.mojo `RuleFamily.first_alone`), answered with the rule at FIND.
comptime RULE_T_ONCE = 128
#: lane w1456 (2027-01-03; ~/mojolearn-evidence/w1456/design.md section 3): RULE_T_WIDE: the rule serves a FLOAT64 call: one
#: whose answer is a float64 tensor of the session (`RuleAsk.out_wide`). Its backward program is then written in float64
#: by the kit (autograd/function_rule_kit.mojo `RuleProgram.wide`: the rule's own text, one body over the word), its
#: gradients are float64 numbers for the float64 inputs, and every function it calls is called with dtype='float64'.
#: The engine asks no other rule about such a call (autograd/ops_api.mojo `_function_bound`): the backward is refused in
#: words that say the call is float64. At FIND, a family's answer for a rule; in a BUILD's answer (`RuleMade.traits`), set
#: by the family when the programs it made are the float64 ones (autograd/rule_family.mojo `family_build`).
comptime RULE_T_WIDE = 256

#: what a method has to do with a layer's kept values (RULE_OP_MEMBER's `number`; autograd/ops_api.mojo `_function_plan`):
#: the node's gradient reads the state at its backward; the node replaces what a backward reads; the node is a keeping
#: layer's `backward` that reads what a forward of the same graph kept; the node changes a model's weights, layers or mode
comptime RULE_NET_NEEDS = 1
comptime RULE_NET_REPLACES = 2
comptime RULE_NET_AFTER = 4
comptime RULE_NET_MOVES = 8

#: what a state was fitted on, the number of "@fit" among a rule's values (autograd/ops_api.mojo `_member_take`): something
#: no rule serves; rows alone; rows and a target; rows and labels; with sample weights; a series alone; and, added to the
#: kind of the fit's data, settings given as tensors (16 alone: a state made with such settings and not fitted since)
comptime RULE_FIT_OTHER = 0
comptime RULE_FIT_X = 1
comptime RULE_FIT_XY = 2
comptime RULE_FIT_XL = 3
comptime RULE_FIT_XYW = 4
comptime RULE_FIT_XLW = 5
comptime RULE_FIT_Y = 6
#: (audit w1120d) a target y alone among the tensors of a fit that require a gradient, with other arguments beside it (a dosing
#: record's AMT, EVID ..: nlme/rule_rows_nlme.mojo); the node's last input
comptime RULE_FIT_Y_KEYED = 7
#: (lane w1249) rows and a target, with values of the fit's own beside them (OrderedRMSE's permutation); and with sample weights
comptime RULE_FIT_XY_KEYED = 8
comptime RULE_FIT_XYW_KEYED = 9
#: any other fit whose arrays are all plain tensors of the session (a fitter's durations, events and weights; the counts a
#: transformer weighs): EVERY one of them, those that require no gradient too, is one of the node's last inputs, and the rule's
#: values name them: "@fit:<argument>", its place among them, and "@fit=<argument>", the other values the fit was called with
#: (autograd/member_rule_kit.mojo `member_fit_input`, `member_fit_value`)
comptime RULE_FIT_NAMED = 10
comptime RULE_FIT_INPUT = "@fit:"
comptime RULE_FIT_VALUE = "@fit="
comptime RULE_FIT_SETTINGS = 16
#: the name of a kernel's theta among the settings a state was made with as tensors (clone_with_theta)
comptime RULE_FIT_THETA = "@theta"

#: RULE_OP_STATE's `table`: a kernel object's construction as text (`text`: the parameter that holds it); a list of kernel
#: objects' the same way; which numbers of a process' fitted kernel the fit moved; a kernel's construction with every free
#: number as its place in theta
comptime RULE_STATE_KERNEL = 1
comptime RULE_STATE_KERNEL_LIST = 2
comptime RULE_STATE_KERNEL_HELD = 3
comptime RULE_STATE_THETA = 4

#: RULE_OP_COMPOSED's `table` (audit w1249a; ensemble/rules_attributions.mojo `shares_answered`): of explainer `name`, `extent` rows of
#: `output` features, `array_inputs` [the samples or walks asked, the seed, the most numbers of a mask table]: number the coalitions a
#: row, value.numbers their masks (rows, coalitions, features) and then their shares (rows, features, coalitions); text: why none
comptime RULE_COMPOSED_SHARES = 1
#: the same question's `table` (audit w1268a; ensemble/rule_rows_selectors.mojo): of a ColumnTransformer's `state`, over X's `extent` columns:
#: value.numbers holds for each entry, and last for the remainder, [RULE_ENTRY_*, how many columns, the columns]
comptime RULE_COMPOSED_COLUMNS = 2
comptime RULE_ENTRY_DROP = 0
comptime RULE_ENTRY_AS_IT_IS = 1
comptime RULE_ENTRY_FITTED = 2
#: the same (audit w1268a; odr/rules_ready.mojo): of function `name`, which answers a ready model, called with `arguments`, over
#: observations of `extent` numbers: text the program's words as the JSON of a UserObjective's `program`, number its parameters' count;
#: an empty text: `name` makes no such model
comptime RULE_COMPOSED_PROGRAM = 3

#: the named value under which the layouts and shapes of a node's sparse arguments reach a rule that reads them by their
#: parts (lane w1106e; autograd/function_rule_parts.mojo SPARSE_NUMBERS is this word; autograd/ops_api.mojo `_function_parts`)
comptime RULE_SPARSE_NUMBERS = "#sparse"


struct RuleAsk(Movable):
    """One question of the engine (module note, THE OPERATIONS). Every field is the asker's own copy or a word; the family
    reads them and keeps none."""
    var door: Int
    var name: String
    var rule: Int
    var arguments: String
    var keys: List[String]
    var values: List[SchemaValue]
    var array_keys: List[String]
    var array_inputs: List[Int]
    var in_shapes: List[ShapeN]
    var in_ids: List[Bool]
    var needs: List[Bool]
    var output: Int
    var out_dtype: Int
    var out_shape: ShapeN
    var extent: Int
    var tail: String
    #: THE CALL'S RECORD, as the addresses of four lists of the session's own record of the call (0: none): the names of
    #: its outputs, where each is in its RESULT, the outputs' numbers, and the warnings it left. The family reads them in
    #: place while the door is open (`rule_record_*`) and keeps nothing; nothing is copied for the question
    var record_names: Int
    var record_outs: Int
    var record_numbers: Int
    var record_notices: Int
    var state: Int
    var text: String
    var table: Int
    #: lane w1456 (RULE_T_WIDE): the call is float64. `out_wide`: the output asked for is a float64 tensor of the session;
    #: `in_wide`: by input, whether its tensor holds float64 numbers (empty: none does). `in_shapes` and `out_shape` are
    #: then the ARRAYS' shapes, not the tensors' (a float64 tensor's last axis is twice its array's). The engine asks a
    #: BUILD with one of them set only of a rule whose traits hold RULE_T_WIDE
    var in_wide: List[Bool]
    var out_wide: Bool

    def __init__(out self, door: Int, name: String):
        self.in_wide = List[Bool]()
        self.out_wide = False
        self.door = door
        self.name = name.copy()
        self.rule = -1
        self.arguments = String("")
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.array_keys = List[String]()
        self.array_inputs = List[Int]()
        self.in_shapes = List[ShapeN]()
        self.in_ids = List[Bool]()
        self.needs = List[Bool]()
        self.output = 0
        self.out_dtype = 0
        self.out_shape = ShapeN.scalar()
        self.extent = 0
        self.tail = String("")
        self.record_names = 0
        self.record_outs = 0
        self.record_numbers = 0
        self.record_notices = 0
        self.state = 0
        self.text = String("")
        self.table = 0


struct RuleMade(Movable):
    """One answer of a family (module note, THE OPERATIONS)."""
    var rule: Int
    var traits: Int
    var number: Int
    var ruled: Bool
    var forward: OpsProgram
    var backward: OpsProgram
    var saved: List[Int]
    var guard: FnGuard
    var text: String
    var names: List[String]
    var value: SchemaValue

    def __init__(out self):
        self.rule = -1
        self.traits = 0
        self.number = 0
        self.ruled = False
        self.forward = OpsProgram()
        self.backward = OpsProgram()
        self.saved = List[Int]()
        self.guard = FnGuard()
        self.text = String("")
        self.names = List[String]()
        self.value = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))


def rule_ask_at(address: Int) -> MutPointer[RuleAsk, MutUntrackedOrigin]:
    """The asker's `RuleAsk` at `address` (alive until the door returns: the asker holds it)."""
    return MutPointer[RuleAsk, MutUntrackedOrigin](unsafe_from_address=address)


def rule_made_at(address: Int) -> MutPointer[RuleMade, MutUntrackedOrigin]:
    """The asker's `RuleMade` at `address`, which the family fills."""
    return MutPointer[RuleMade, MutUntrackedOrigin](unsafe_from_address=address)


def rule_record_names(ask: RuleAsk) -> MutPointer[List[String], MutUntrackedOrigin]:
    """The names of the outputs of the call an EXTENT or UNMET question is about (the session's list, read in place)."""
    return MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=ask.record_names)


def rule_record_outs(ask: RuleAsk) -> MutPointer[List[FnOut], MutUntrackedOrigin]:
    """Where each of those outputs is in the call's RESULT (core/result_store.mojo `result_at` reads the field)."""
    return MutPointer[List[FnOut], MutUntrackedOrigin](unsafe_from_address=ask.record_outs)


def rule_record_numbers(ask: RuleAsk) -> MutPointer[List[Int], MutUntrackedOrigin]:
    """The numbers of those outputs (autograd/function_node.mojo `fn_outputs` THE NUMBERS)."""
    return MutPointer[List[Int], MutUntrackedOrigin](unsafe_from_address=ask.record_numbers)


def rule_record_notices(ask: RuleAsk) -> MutPointer[List[String], MutUntrackedOrigin]:
    """The warnings the call left."""
    return MutPointer[List[String], MutUntrackedOrigin](unsafe_from_address=ask.record_notices)


def rule_door_call(operation: Int, var ask: RuleAsk) raises -> RuleMade:
    """One question through the door `ask.door` (module note): an indirect call of autograd/rule_rows.mojo
    `rule_rows_door`, which answers into the `RuleMade` returned; what it caught is raised here in its own words. An ask
    without a door (a rule's call whose `RuleCall.door` was not handed on) is an internal error said in words, never a
    silent "no rule"."""
    if ask.door == 0:
        raise Error("RuntimeError: mojolearn: internal error in a derivative rule: the rule of '" + ask.name
            + "' was asked through no door (a RuleCall made from another keeps its `door`)")
    var made = RuleMade()
    made.ruled = operation == RULE_OP_MEMBER  # (a node of no family's rule: no value of its call leaves a rule's map)
    # the handle parts here: its unit goes with the route, the family reads its own number
    var unit = rule_unit(ask.rule)
    ask.rule = rule_number(ask.rule)
    var route = RuleRoute(ask.name, unit, Int(Pointer(to=ask)), Int(Pointer(to=made)))
    var failed = column_call3(ask.door, operation, Int(Pointer(to=route)), 0)
    var problem = route.error.copy()
    var answered = route.answered
    _ = route^  # (the three were read through their addresses during the call: alive to here, AGENTS.md part 6)
    if failed != 0:
        if problem.byte_length() == 0:
            raise Error("RuntimeError: mojolearn: internal error: the rule door failed without words for '" + ask.name + "'")
        raise Error(problem)
    _ = ask^
    if operation == RULE_OP_FIND and made.rule >= 0:
        made.rule += answered * RULE_UNIT_STRIDE
    return made^
