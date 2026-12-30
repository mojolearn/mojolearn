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
`record`: four lists of the session's record of the call (the names of its outputs, where each lies in its RESULT, their
numbers, its warnings), by their addresses (`RuleAsk.record_*`), read in place by the family that owns the rule
(`rule_record_*`) and by no one else: a family compiles these four leaf types and nothing of the session's record
(autograd/function_node.mojo `FnRecord`). `state` a C state's handle.

A RULE'S NUMBER is its family's own (the ranges of the modules; a `find` answers numbers of its own range only). The
HANDLE the session keeps (`FnPlan.rule`) is that number plus, in a split library, the unit that answered it
(`RULE_UNIT_STRIDE`): opaque to the session, which compares it with -1 alone.

CARE. FIND runs once per function path per session, at the first call that a gradient is asked of (autograd/ops_api.mojo
`_function_rule`; an estimator's method, and a function given a tensor for a value: at the node's plan); MEMBER once per
estimator node per session; COMPOSED once per class per session that records, at the first call of the class; BUILD, INLINE, FIT_KEYS and STATE once per binding
(a node, an output and a set of shapes); EXTENT and UNMET once per recorded call of a node whose rule asks for them
(a solver, a determinant, a matrix equation that warned: one test of `traits` for every other); FAILED and WORDS on a
refusal's path. One indirect call each, at a whole-operation boundary; nothing here runs per element, and a call that
records no gradient reaches none of it. State: none. Unsafe memory operations: `rule_ask_at`, `rule_made_at` and the
four `rule_record_*` (an address as the struct or the list it is, the split library's own form: core/split_unit.mojo
`split_put_plan`, `split_table_at`)."""
from core.column_forward import column_call3
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from autograd.function_node_words import FnGuard, FnOut
from autograd.program import OpsProgram
from autograd.rankn import ShapeN

comptime RULE_OP_FIND = 1
comptime RULE_OP_BUILD = 2
comptime RULE_OP_INLINE = 3
comptime RULE_OP_EXTENT = 4
comptime RULE_OP_UNMET = 5
comptime RULE_OP_FAILED = 6
comptime RULE_OP_WORDS = 7
comptime RULE_OP_MEMBER = 8
comptime RULE_OP_FIT_KEYS = 9
comptime RULE_OP_STATE = 10
comptime RULE_OP_COMPOSED = 11

#: what a rule is beside its programs (`RuleMade.traits`, decided once with the rule):
#:   RULE_T_PAIRS    it serves complex arrays held as float pairs (linalg.expm, linalg.solve_sylvester)
#:   RULE_T_PARTS    it reads a sparse argument by its parts (sparse.linalg, sparse, sparse.csgraph)
#:   RULE_T_VALUES   it reads a tensor given for a VALUE of its function as an array of its own, by the value's name
#:   RULE_T_SOLVER   a solver's: it reads such a tensor as an input of its own (SciPy's args), its binding depends on an
#:                   extent of the call (RULE_OP_EXTENT) and it holds for a call that meets its conditions (RULE_OP_UNMET,
#:                   RULE_OP_FAILED)
#:   RULE_T_WARNED   a call that left a warning may not meet it (RULE_OP_UNMET; a matrix equation that moved eigenvalues)
#:   RULE_T_MOVES    (RULE_OP_MEMBER) a forward of the layer class moves what the layer holds
comptime RULE_T_PAIRS = 1
comptime RULE_T_PARTS = 2
comptime RULE_T_VALUES = 4
comptime RULE_T_SOLVER = 8
comptime RULE_T_WARNED = 16
comptime RULE_T_MOVES = 32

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

#: the named value under which the layouts and shapes of a node's sparse arguments reach a rule that reads them by their
#: parts (lane w1106e; autograd/function_rule_parts.mojo SPARSE_NUMBERS is this word; autograd/ops_api.mojo `_function_parts`)
comptime RULE_SPARSE_NUMBERS = "#sparse"
#: a handle is a rule's number plus (the unit that answered it + 1) times this (0: the single library, or no unit)
comptime RULE_UNIT_STRIDE = 4294967296
#: RULE_OP_WORDS' name for why a backward through a layer whose kept values are gone is refused
comptime RULE_WORDS_NET_MOVED = "@net-moved"
#: core/function_call.mojo's answer to the front's inside question (capi/mojolearn_core_capi.mojo `_function_reads_inside`)
#: asked under this name: 1 + the library unit whose rows hold the function's entry table, 0 in a single library
comptime RULE_UNIT_OF = "@unit"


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

    def __init__(out self, door: Int, name: String):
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
    """One answer of a family (module note, THE OPERATIONS). `error`: what `rule_rows_door` caught, raised again by
    `rule_door_call` in the same words."""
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
    var error: String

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
        self.error = String("")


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
    var failed = column_call3(ask.door, operation, Int(Pointer(to=ask)), Int(Pointer(to=made)))
    if failed != 0 or made.error.byte_length() > 0:
        if made.error.byte_length() == 0:
            raise Error("RuntimeError: mojolearn: internal error: the rule door failed without words for '" + ask.name + "'")
        raise Error(made.error.copy())
    _ = ask.rule  # (read through its address during the call: named again after it, AGENTS.md part 6)
    return made^


def rule_number(handle: Int) -> Int:
    """The rule's own number in a handle (-1 for none)."""
    return handle if handle < 0 else handle % RULE_UNIT_STRIDE


def rule_unit(handle: Int) -> Int:
    """The unit that answered a handle, -1 for the single library's or no rule."""
    return -1 if handle < 0 else handle // RULE_UNIT_STRIDE - 1
