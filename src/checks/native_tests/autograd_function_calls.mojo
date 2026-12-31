# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What the planner knows of a call of a public function (lane w1251; autograd/program_optimize.mojo
GRAPH_FUNCTION_STEP, autograd/program_calls.mojo GRAPH_FUNCTION_REPEATS, autograd/op_declared.mojo OPL_LENDS and OPN_*).

Host words alone: descriptions written by hand, no session, no executor, no function called (the front is not asked:
the stamps are handed to the merge as `call_stamps` would hand them). The check holds in the default build and with
each off switch (-D MOJOLEARN_GRAPH_FUNCTION_STEP_OFF=1, -D MOJOLEARN_GRAPH_FUNCTION_REPEATS_OFF=1, and lane w1233's
-D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1, which ends both). A call's words
are `fn_node_words("linalg.norm", {"a": {"@input": 0}})`: no mark, so the call declares OPL_LENDS.

BY HAND:
  0  THE STAMP'S ONE RULE (`call_stamp_of`: reads alone, the front's flags, takes a seed; audit w1251a: R is the
     function's own declaration, its schema row's "repeatable", E its "elementwise"):
       (yes, R, no) = READ + REPEATABLE = 3;   (yes, 0, no) = 1 (a function that declares nothing is never merged);
       (yes, R + E, no) = 1 + 2 + 8 = 11;   (yes, E, no) = 1;   (yes, process state, no) = READ + WORLD = 5;
       (yes, R + process state, no) = 5;   (yes, R, yes) = 1 (a draw is never repeatable);   (no, R, no) = 1;
       LANE w1263, the fourth fact (the CALL names an array its function writes; W = the function's description says
       it writes an array, an optional out= too): (yes, R + E + W, no, no) = 11 (erf(x): the out= left out);
       (yes, R + W, no, yes) = READ + WORLD = 5 (erf(x, out=y)); (no, W, yes, yes) = 5.
     WHICH NAMES A FUNCTION MAY WRITE (`call_names_written`, from its signature): of "@x,>@out;;;" the name "out", so
       {"x": ..} names none, {"x": .., "out": ..} names one with its "@inplace" mark and without it, and "output" is
       another name; of "@a,n,(b:@lo:@hi,-@work,-m,*,>dst;;;" the names lo, hi, work and dst (a, n, m and b are not).
     A PROGRAM IS ELEMENTWISE (`program_elementwise`) when every node is: exp(x) + x is; exp(x) then a sum is not; a
       call is not where no stamp says so (this check asks no front: a call's stamp is READ alone here).
     THE MARKS: {"x": {"@input": 0}, "k": {"@value": 1}} reads alone; {"f": {"@make": "UserObjective"}}, {"@new": {}}
       and {"w": {"@input": 0, "@inplace": true}} do not; {} does.
     THE SEED'S WORDS: "a,b,*,random_state;.." and "x,qrng;.." take one; "a,ord,axis,keepdims;.." takes none.
  1  THE MERGE (`_merge_equal`, the stamps given). D: c1 = f(x), c2 = f(x), t = c1 + c2. Stamps 3, 3: the two calls are
     one, 2 nodes left, in a build with -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1 (lane w1263: the default build keeps the
     two, 3 left, until the rows' declarations are run twice: autograd/program_calls.mojo); stamps 1, 1 (a draw, or nothing known): 3 left. E: a1 = exp(x), g = f(x), a2 = exp(x),
     t = a1 + a2. g stamped 5 (it reads or writes the process's state): nothing behind it is one before it, 4 left; g
     stamped 1: a2 is a1, 3 left. With the repeats' off switch no stamp is read: 3, 3, 3, 3.
  2  A STEP WITH A CALL ON A GRADIENT'S WAY (`step_record`, `program_step_placement`; w trained). A: m = x w,
     c = f(m), r = relu(c), y = sum(r). A gradient flows through m (w is trained), so through c (its operand), r and
     y: the step is PROVABLE. Nothing is handed back: m is the call's operand (held by its lifetime and read by its
     backward: no row, everything), c is read by its own backward and by relu's... relu reads its own value r, the
     sum's backward reads nothing but y is the output. The backward takes the gradient buffers of m and r (tensor
     operations a gradient flows through that are no output); never the call's own: lazy = (yes, no, yes, no).
     With the step's off switch the step is not provable and the plan is of nothing.
  3  A CALL OFF EVERY GRADIENT'S WAY, ITS VALUE HANDED BACK. B: c = f(x), a = c + w, y = sum(a); w trained. c reads the
     batch alone: no gradient flows through it. An addition's backward reads no operand and a sum's none: c goes after
     the addition (node 1) and a after the sum (node 2): dies_at = (0, 0, 1, 2), dies = (node 0, node 1). The backward
     takes a's gradient buffer: lazy = (no, yes, no). With the step's off switch: a plan of nothing.
  4  A CALL'S OPERAND IS HELD TO THE RUN'S END, ITS VALUE TO ITS LAST READER (`program_placement`, an inference run).
     C: e = exp(x), c = f(e), a = c + w, y = sum(a). x goes after exp (node 0); e is the call's operand: never; c goes
     after the addition (node 2), a after the sum (node 3); y is the output. By value reference (x 0, e 1, c 2, a 3):
     dies_at = (0, 1, 1, 2, 3), dies = (0, 2, 3).
  5  A CALL THAT PASSES out= STAYS (lane w1263; `test_call_with_out` states it beside its statements).
The fault arms (tools/identity_lanes/native_faults.checks): w1251-call-operand-handed-back (case 4 fails: e dies at the
call), w1251-draw-stamped-repeatable (case 0), w1251-world-call-bars-nothing (case 1: E is left with 3 nodes).
"""
from autograd.function_node_words import fn_node_words
from autograd.function_rules_build import rule_input, rule_node, rule_output
from autograd.op_declared import OPN_READ, OPN_REPEATABLE, OPN_WORLD, OPN_ELEMENTWISE
from autograd.program import OpsProgram
from autograd.program_calls import GRAPH_FUNCTION_REPEATS, call_reads_alone, call_stamp_of, signature_takes_seed
from autograd.program_calls import program_elementwise
from autograd.program_calls import call_names_written, GRAPH_FUNCTION_MERGE  # lane w1263
from autograd.program_optimize import (
    GRAPH_FUNCTION_DECLARED, GRAPH_FUNCTION_STEP, _merge_equal, program_placement, program_step_placement, step_record,
)
from autograd.rankn import ShapeN
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require

comptime _ADD = 2
comptime _MUL = 4
comptime _RELU = 6
comptime _EXP = 9
comptime _SUM = 15
comptime _FUNCTION = 310
#: core/function_call.mojo FUNCTION_PROCESS_STATE, FUNCTION_WRITES_IN_PLACE (the flags of a function's description)
comptime _PROCESS_STATE = 536870912
comptime _WRITES_IN_PLACE = 1073741824
#: audit w1251a: the two bits a function's schema row sets (autograd/program_calls.mojo `_REPEATABLE`, `_ELEMENTWISE`)
comptime _REPEATABLE = 134217728
comptime _ELEMENTWISE = 67108864


def _same_ints(got: List[Int], want: List[Int], what: String) raises:
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(a plan of a handful of nodes)
            if got[i] != want[i]:
                same = False
    var said = String("")
    for i in range(len(got)):  # small-loop(as above, on the way to the report)
        said += String(got[i]) + " "
    require(same, what + ": got " + said)


def _same_bools(got: List[Bool], want: List[Bool], what: String) raises:
    var same = len(got) == len(want)
    if same:
        for i in range(len(want)):  # small-loop(a plan of a handful of nodes)
            if got[i] != want[i]:
                same = False
    require(same, what + ": " + String(len(got)) + " words, " + String(len(want)) + " by hand, or one differs")


def _call() -> List[Int]:
    return fn_node_words(String("linalg.norm"), String("{\"a\": {\"@input\": 0}}"))


def _with_weight(mut p: OpsProgram):
    """One input x (1, 2) and one parameter w (1, 2) (its reference is -1; the handle is no session's)."""
    rule_input(p, ShapeN.matrix(1, 2), False)
    p.params.append(1)
    p.param_shapes.append(ShapeN.matrix(1, 2))


def test_call_stamp() raises:
    # audit w1251a: the function's own declaration decides (R = its row says repeatable, E = elementwise)
    require(call_stamp_of(True, _REPEATABLE, False, False) == OPN_READ + OPN_REPEATABLE,
            "function calls case 0: a call of a function that declares itself repeatable is not stamped so")
    require(call_stamp_of(True, 0, False, False) == OPN_READ,
            "function calls case 0: a function that declares nothing is stamped repeatable (no fact is not a fact)")
    require(call_stamp_of(True, _REPEATABLE + _ELEMENTWISE, False, False) == OPN_READ + OPN_REPEATABLE + OPN_ELEMENTWISE,
            "function calls case 0: a function that declares itself elementwise is not stamped so")
    require(call_stamp_of(True, _ELEMENTWISE, False, False) == OPN_READ,
            "function calls case 0: elementwise without repeatable is stamped")
    require(call_stamp_of(True, _PROCESS_STATE, False, False) == OPN_READ + OPN_WORLD,
            "function calls case 0: a function of the process's state is not stamped so")
    require(call_stamp_of(True, _REPEATABLE + _PROCESS_STATE, False, False) == OPN_READ + OPN_WORLD,
            "function calls case 0: a function of the process's state is repeatable")
    require(call_stamp_of(True, _REPEATABLE, True, False) == OPN_READ,
            "function calls case 0: a function that takes a seed is repeatable")
    require(call_stamp_of(False, _REPEATABLE, False, False) == OPN_READ,
            "function calls case 0: a call that names an object is repeatable")
    # lane w1263: the function has an out= (its description says it writes an array); the CALL decides
    require(call_stamp_of(True, _REPEATABLE + _ELEMENTWISE + _WRITES_IN_PLACE, False, False)
            == OPN_READ + OPN_REPEATABLE + OPN_ELEMENTWISE,
            "function calls case 0: a call that leaves the function's out= out is not stamped as its row says")
    require(call_stamp_of(True, _REPEATABLE + _WRITES_IN_PLACE, False, True) == OPN_READ + OPN_WORLD,
            "function calls case 0: a call that names an array to write is repeatable, or bars nothing")
    require(call_stamp_of(False, _WRITES_IN_PLACE, True, True) == OPN_READ + OPN_WORLD,
            "function calls case 0: a call that names an array to write, of a function that declares nothing, bars nothing")
    # the signature says which names a function may write: ">@out" (an out=), "-@work" (no argument of the reference's),
    # an item of "(b:@lo:@hi"; a plain "@x" is never one, and a value's C name ("-n") is no array
    var erf = String("@x,>@out;;;")
    require(not call_names_written(String("{\"x\": {\"@input\": 0}}"), erf),
            "function calls case 0: erf(x) names its out=")
    require(call_names_written(String("{\"x\": {\"@input\": 0}, \"out\": {\"@input\": 1, \"@inplace\": true}}"), erf),
            "function calls case 0: erf(x, out=y) does not name its out=")
    require(call_names_written(String("{\"x\": {\"@input\": 0}, \"out\": {\"@input\": 1}}"), erf),
            "function calls case 0: an out= named without its mark is not seen")
    require(not call_names_written(String("{\"x\": {\"@input\": 0}, \"output\": 1}"), erf),
            "function calls case 0: a longer name is read as the out=")
    var hidden = String("@a,n,(b:@lo:@hi,-@work,-m,*,>dst;;;")
    require(not call_names_written(String("{\"a\": {\"@input\": 0}, \"n\": 2, \"m\": 1, \"b\": 0}"), hidden),
            "function calls case 0: a plain array, two values and an argument of items are read as written")
    require(call_names_written(String("{\"a\": {\"@input\": 0}, \"hi\": {\"@input\": 1}}"), hidden),
            "function calls case 0: an item that may be written is not fenced")
    require(call_names_written(String("{\"a\": {\"@input\": 0}, \"work\": {\"@input\": 1}}"), hidden),
            "function calls case 0: an array that is no argument of the reference's is not fenced")
    require(call_names_written(String("{\"a\": {\"@input\": 0}, \"dst\": {\"@input\": 1}}"), hidden),
            "function calls case 0: the dst of an output is not fenced")
    require(not call_names_written(String("{\"a\": {\"@input\": 0}}"), String(";;;")),
            "function calls case 0: a signature of no argument names something written")
    require(call_reads_alone(String("{\"x\": {\"@input\": 0}, \"k\": {\"@value\": 1}}")),
            "function calls case 0: a tensor and a value are not read as marks that read alone")
    require(call_reads_alone(String("{}")), "function calls case 0: a call without a mark")
    require(not call_reads_alone(String("{\"f\": {\"@make\": \"UserObjective\"}}")),
            "function calls case 0: an object made for the call is taken for something read alone")
    require(not call_reads_alone(String("{\"@new\": {}}")), "function calls case 0: a construction reads alone")
    require(not call_reads_alone(String("{\"w\": {\"@input\": 0, \"@inplace\": true}}")),
            "function calls case 0: a tensor to write reads alone")
    require(signature_takes_seed(String("a,b,*,random_state;;;")), "function calls case 0: random_state is no seed")
    require(signature_takes_seed(String("x,qrng;;;")), "function calls case 0: qrng is no generator")
    require(not signature_takes_seed(String("a,ord,axis,keepdims;;;")), "function calls case 0: a norm takes a seed")


def test_program_elementwise() raises:
    var none = List[Int]()
    var no_floats = List[Float32]()
    var every: List[Int] = [-1]
    # exp(x) + x: a map and a pair
    var a = OpsProgram()
    rule_input(a, ShapeN.matrix(1, 2), False)
    var ea = rule_node(a, _EXP, [0], none, no_floats)
    rule_output(a, rule_node(a, _ADD, [ea, 0], none, no_floats), ShapeN.matrix(1, 2))
    require(program_elementwise(a), "function calls case 0: exp(x) + x is not elementwise")
    # sum(exp(x)): a reduction reads every word
    var b = OpsProgram()
    rule_input(b, ShapeN.matrix(1, 2), False)
    var eb = rule_node(b, _EXP, [0], none, no_floats)
    rule_output(b, rule_node(b, _SUM, [eb], every, no_floats), ShapeN.matrix(1, 1))
    require(not program_elementwise(b), "function calls case 0: a sum is elementwise")
    # f(x) with no stamp that says so (no front is asked here: READ alone, or no stamp at all)
    var c = OpsProgram()
    rule_input(c, ShapeN.matrix(1, 2), False)
    rule_output(c, rule_node(c, _FUNCTION, [0], _call(), no_floats), ShapeN.matrix(1, 1))
    require(not program_elementwise(c), "function calls case 0: a call that declares nothing is elementwise")


def _left(p: OpsProgram, calls: List[Int]) -> Int:
    """How many nodes `_merge_equal` leaves of `p` with these stamps (nothing written, no lifetime asked)."""
    var written = List[Bool](length=p.n_values() + len(p.params), fill=False)
    var sources = List[Int]()
    for k in range(p.n_nodes()):  # small-loop(a description of a handful of nodes)
        sources.append(k)
    var refs = List[Int]()
    var origins = List[Int]()
    var q = _merge_equal(p, written, sources, List[Int](), refs, origins, calls)
    return q.n_nodes()


def test_call_merge() raises:
    var none = List[Int]()
    var no_floats = List[Float32]()
    var d = OpsProgram()
    rule_input(d, ShapeN.matrix(1, 2), False)
    var c1 = rule_node(d, _FUNCTION, [0], _call(), no_floats)
    var c2 = rule_node(d, _FUNCTION, [0], _call(), no_floats)
    rule_output(d, rule_node(d, _ADD, [c1, c2], none, no_floats), ShapeN.matrix(1, 1))
    var pure: List[Int] = [OPN_READ + OPN_REPEATABLE, OPN_READ + OPN_REPEATABLE, 0]
    var drawn: List[Int] = [OPN_READ, OPN_READ, 0]
    # (lane w1263: two calls are made one in a build with -D MOJOLEARN_GRAPH_FUNCTION_MERGE=1 alone; the default build
    # makes the stamps and keeps the two: 3)
    var want_pure = 2 if GRAPH_FUNCTION_MERGE else 3
    require(_left(d, pure) == want_pure, "function calls case 1: two equal calls of a pure function leave "
            + String(_left(d, pure)) + " nodes, " + String(want_pure) + " by hand")
    require(_left(d, drawn) == 3, "function calls case 1: two calls that are not stamped repeatable were made one")
    var e = OpsProgram()
    rule_input(e, ShapeN.matrix(1, 2), False)
    var a1 = rule_node(e, _EXP, [0], none, no_floats)
    _ = rule_node(e, _FUNCTION, [0], _call(), no_floats)
    var a2 = rule_node(e, _EXP, [0], none, no_floats)
    rule_output(e, rule_node(e, _ADD, [a1, a2], none, no_floats), ShapeN.matrix(1, 2))
    var world: List[Int] = [0, OPN_READ + OPN_WORLD, 0, 0]
    var plain: List[Int] = [0, OPN_READ, 0, 0]
    # (with -D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1 every call declares nothing and bars every merge behind it: 4, 4)
    var want_world = 4 if (GRAPH_FUNCTION_REPEATS or not GRAPH_FUNCTION_DECLARED) else 3
    var want_plain = 3 if GRAPH_FUNCTION_DECLARED else 4
    require(_left(e, world) == want_world, "function calls case 1: around a call of the process's state "
            + String(_left(e, world)) + " nodes are left, " + String(want_world) + " by hand")
    require(_left(e, plain) == want_plain, "function calls case 1: around a call that bars nothing "
            + String(_left(e, plain)) + " nodes are left, " + String(want_plain) + " by hand")


def _call_with_out() -> List[Int]:
    """erf(x, out=y) as the session's binding writes it: the tensor to write carries "@inplace"."""
    return fn_node_words(String("special.erf"),
                         String("{\"x\": {\"@input\": 0}, \"out\": {\"@input\": 1, \"@inplace\": true}}"))


def test_call_with_out() raises:
    # case 5 (lane w1263): A CALL THAT PASSES out= STAYS, whatever stamp it is handed: its own words say that it writes
    # (OPL_UNDECLARED), and nothing behind it is one before it. F: c1 = erf(x, out=y), c2 = erf(x, out=y), t = c1 + c2:
    # 3 nodes left with the stamps of a repeatable function (3, 3) and with READ alone (1, 1). G: a1 = exp(x),
    # g = erf(x, out=y), a2 = exp(x), t = a1 + a2: 4 left (a2 is not a1: y may be a view of x). The same counts with
    # each off switch (a call that declares nothing bars every merge too).
    var none = List[Int]()
    var no_floats = List[Float32]()
    var f = OpsProgram()
    rule_input(f, ShapeN.matrix(1, 2), False)
    rule_input(f, ShapeN.matrix(1, 2), False)
    var c1 = rule_node(f, _FUNCTION, [0, 1], _call_with_out(), no_floats)
    var c2 = rule_node(f, _FUNCTION, [0, 1], _call_with_out(), no_floats)
    rule_output(f, rule_node(f, _ADD, [c1, c2], none, no_floats), ShapeN.matrix(1, 2))
    var pure: List[Int] = [OPN_READ + OPN_REPEATABLE, OPN_READ + OPN_REPEATABLE, 0]
    var unstamped: List[Int] = [OPN_READ, OPN_READ, 0]
    require(_left(f, pure) == 3, "function calls case 5: two calls that pass out= were made one ("
            + String(_left(f, pure)) + " nodes left, 3 by hand)")
    require(_left(f, unstamped) == 3, "function calls case 5: two calls that pass out= were made one without a stamp")
    var g = OpsProgram()
    rule_input(g, ShapeN.matrix(1, 2), False)
    rule_input(g, ShapeN.matrix(1, 2), False)
    var a1 = rule_node(g, _EXP, [0], none, no_floats)
    _ = rule_node(g, _FUNCTION, [0, 1], _call_with_out(), no_floats)
    var a2 = rule_node(g, _EXP, [0], none, no_floats)
    rule_output(g, rule_node(g, _ADD, [a1, a2], none, no_floats), ShapeN.matrix(1, 2))
    var around: List[Int] = [0, OPN_READ, 0, 0]
    require(_left(g, around) == 4, "function calls case 5: exp(x) on the two sides of a call that writes was made one ("
            + String(_left(g, around)) + " nodes left, 4 by hand)")


def test_call_in_a_step() raises:
    var none = List[Int]()
    var no_floats = List[Float32]()
    var every: List[Int] = [-1]
    var trainable: List[Bool] = [True]
    # case 2: m = x w, c = f(m), r = relu(c), y = sum(r)
    var a = OpsProgram()
    _with_weight(a)
    var m = rule_node(a, _MUL, [0, -1], none, no_floats)
    var c = rule_node(a, _FUNCTION, [m], _call(), no_floats)
    var r = rule_node(a, _RELU, [c], none, no_floats)
    rule_output(a, rule_node(a, _SUM, [r], every, no_floats), ShapeN.matrix(1, 1))
    var record = step_record(a, trainable)
    require(record.provable == GRAPH_FUNCTION_STEP, "function calls case 2: a step that holds a call is "
            + ("" if record.provable else "not ") + "provable")
    var plan = program_step_placement(a, trainable)
    require(len(plan.dies) == 0, "function calls case 2: a value of the step is handed back")
    var lazy_a: List[Bool] = [True, False, True, False]
    var no_plan = List[Bool]()
    if GRAPH_FUNCTION_STEP:
        var all_flow: List[Bool] = [False, True, True, True, True]
        _same_bools(record.flows, all_flow, "function calls case 2: the values a gradient flows through")
        _same_bools(plan.lazy, lazy_a, "function calls case 2: the gradient buffers the backward takes")
    else:
        _same_bools(plan.lazy, no_plan, "function calls case 2: a step that is not planned takes gradient buffers")
    # case 3: c = f(x), s = c + w, y = sum(s)
    var b = OpsProgram()
    _with_weight(b)
    var cb = rule_node(b, _FUNCTION, [0], _call(), no_floats)
    var s = rule_node(b, _ADD, [cb, -1], none, no_floats)
    rule_output(b, rule_node(b, _SUM, [s], every, no_floats), ShapeN.matrix(1, 1))
    var plan_b = program_step_placement(b, trainable)
    if GRAPH_FUNCTION_STEP:
        var flows_b: List[Bool] = [False, False, True, True]
        var record_b = step_record(b, trainable)
        _same_bools(record_b.flows, flows_b, "function calls case 3: a call that reads the batch alone")
        var starts: List[Int] = [0, 0, 1, 2]
        var gone: List[Int] = [0, 1]
        var lazy_b: List[Bool] = [False, True, False]
        _same_ints(plan_b.dies_at, starts, "function calls case 3: the plan's starts by node")
        _same_ints(plan_b.dies, gone, "function calls case 3: the nodes handed back")
        _same_bools(plan_b.lazy, lazy_b, "function calls case 3: the gradient buffers the backward takes")
    else:
        require(len(plan_b.dies) == 0 and len(plan_b.lazy) == 0, "function calls case 3: a step that is not planned")


def test_call_in_a_run() raises:
    var none = List[Int]()
    var no_floats = List[Float32]()
    var every: List[Int] = [-1]
    # case 4: e = exp(x), c = f(e), s = c + w, y = sum(s): an inference run's placement
    var p = OpsProgram()
    _with_weight(p)
    var e = rule_node(p, _EXP, [0], none, no_floats)
    var c = rule_node(p, _FUNCTION, [e], _call(), no_floats)
    var s = rule_node(p, _ADD, [c, -1], none, no_floats)
    rule_output(p, rule_node(p, _SUM, [s], every, no_floats), ShapeN.matrix(1, 1))
    var placed = program_placement(p)
    var starts: List[Int] = [0, 1, 1, 2, 3]
    var gone: List[Int] = [0, 2, 3]
    if not GRAPH_FUNCTION_DECLARED:
        # (-D MOJOLEARN_GRAPH_FUNCTION_DECLARED_OFF=1: the call declares nothing: e and c live to the run's end and
        # nothing is handed back before the call has run: x after the call, node 1; a after the sum)
        starts = [0, 0, 1, 1, 2]
        gone = [0, 3]
    _same_ints(placed.dies_at, starts, "function calls case 4: the placement's starts by node")
    _same_ints(placed.dies, gone, "function calls case 4: the values handed back")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
