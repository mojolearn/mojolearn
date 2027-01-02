# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.coupling INSIDE A RECORDED PROGRAM, with the rows of the family for the rule door (autograd/rule_door.mojo): each is
ONE call of the function's own transpose with the node's own arguments and the gradient that reached its answer.

  solve_coupled     its y and its interface, in y0, args, read0 and the stored numbers of to_first and to_second (solve_coupled_vjp): the
                    transfers' part where one of them asks for it, and likewise the numbers of the participants' linear and mass.
                    An implicit scheme is differentiated at the settled reads, not through its passes
  transfer_matrix   its stored numbers, in points and to_points, for method='linear' (transfer_matrix_vjp)

The times of t and the cells have no gradient: a backward that needs one is refused by its name. coupled_program answers a program: a solution's gradients are
the integrator's.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened

comptime COUPLING_SOLVE_RULE = 23720
comptime COUPLING_TRANSFER_RULE = 23721
comptime _SOLVE = "coupling.solve_coupled"
comptime _TRANSFER = "coupling.transfer_matrix"
#: `data` among a SparseMatrix's outputs (format, shape, nnz, data)
comptime _DATA = 3
comptime _Y = 0
comptime _INTERFACE = 1
#: the first of the participants' matrices among solve_coupled_vjp's answers
comptime _SOLVED = 5
comptime _NOT_FINITE = "a state or a read of the coupled solution is not finite, and has no derivative: shorter windows or more substeps"


def _find(name: String) -> Int:
    if name == _SOLVE:
        return COUPLING_SOLVE_RULE
    if name == _TRANSFER:
        return COUPLING_TRANSFER_RULE
    return -1


def _solve_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """solve_coupled's program. False: none for these arguments."""
    if call.output != _Y and call.output != _INTERFACE:
        return False  # (the passes and the verdicts)
    var allowed: List[String] = [String("y0"), String("t"), String("args"), String("read0")]
    var matrices: List[String] = [String("to_first"), String("to_second")]
    var solved: List[String] = [String("first_linear"), String("first_mass"), String("second_linear"), String("second_mass")]
    allowed.extend(solved.copy())  # (the participants' matrices, dense too)
    matrices.extend(solved.copy())
    for k in range(len(matrices)):  # small-loop(the matrix arguments, by the arrays of a csr matrix)
        allowed.append(matrices[k] + ".data")
        allowed.append(matrices[k] + ".indices")
        allowed.append(matrices[k] + ".indptr")
    if not rule_named_only(call, allowed):
        return False
    # in the order of the transpose's answers, of which y0's alone is always there
    var names: List[String] = [String("y0"), String("args"), String("read0"), String("to_first.data"), String("to_second.data")]
    names.extend(solved.copy())
    var places = List[Int]()
    var wanted = False
    var in_solved = False
    for k in range(len(names)):  # small-loop(the arguments with a gradient)
        var at = call.array(names[k])
        if k >= _SOLVED and at < 0:
            at = call.array(names[k] + ".data")
        places.append(at)
        wanted = wanted or r.wants(at)
        in_solved = in_solved or (k >= _SOLVED and r.wants(at))
    if not wanted:
        return True  # (a time alone asks for a gradient: refused by its name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var kept = List[Int]()
    var members = String("")
    if places[0] < 0 or root < 0 or not rule_handed(call, r, doc, root, List[String](), List[String](), False, kept, members, True):
        return False
    if r.wants(places[3]) or r.wants(places[4]):
        members += "\"transfer_gradients\": true, "
    if in_solved:
        members += "\"matrix_gradients\": true, "
    members += rule_mark(String("grad_y") if call.output == _Y else String("grad_interface"), len(kept))
    kept.append(r.gradient())
    ref p = r.backward
    var called = p.call(String("coupling.solve_coupled_vjp"), kept, members, call.in_shapes[places[0]].dims())
    var bars = List[Int]()
    for k in range(len(names)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        elif k >= _SOLVED:  # (the product answers a matrix' numbers in a line)
            bars.append(p.reshape(p.output(called, k, [call.in_shapes[places[k]].count()]), call.in_shapes[places[k]].dims()))
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(names)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _transfer_rule(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """transfer_matrix' program. False: none for these arguments."""
    if call.output != _DATA or call.text("method", String("linear")) != "linear":
        return False
    var allowed: List[String] = [String("points"), String("cells"), String("to_points")]
    if not rule_named_only(call, allowed):
        return False
    var points = call.array("points")
    var to_points = call.array("to_points")
    if not r.wants(points) and not r.wants(to_points):
        return True  # (the cells are whole numbers: refused by their name)
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var kept = List[Int]()
    var members = String("")
    var left: List[String] = [String("lumped"), String("outside"), String("method")]  # (of the projection; where the call was not refused; the one it has)
    if points < 0 or root < 0 or not rule_handed(call, r, doc, root, left, List[String](), True, kept, members):
        return False
    members += rule_mark(String("grad"), len(kept))
    kept.append(r.gradient())
    ref p = r.backward
    var called = p.call(String("coupling.transfer_matrix_vjp"), kept, members, call.in_shapes[points].dims())
    var to_bar = -1
    if r.wants(to_points):
        to_bar = p.output(called, 1, call.in_shapes[to_points].dims())
    if r.wants(points):
        r.give(points, called)
    if to_bar >= 0:
        r.give(to_points, to_bar)
    return True


struct CouplingRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return _find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule == COUPLING_SOLVE_RULE or rule == COUPLING_TRANSFER_RULE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == _SOLVE:
            return String(". Its rule serves y and interface, with respect to y0, args, read0, the data of to_first and to_second as csr matrices and the "
                          + "numbers of the participants' linear and mass, dense or csr; the times of t have none")
        if name == _TRANSFER:
            return String(". Its rule serves the matrix' data with respect to points and to_points, for method='linear'; cells have none")
        if name == _SOLVE + "_vjp" or name == _TRANSFER + "_vjp":
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _solve_rule(call, r, arguments) if rule == COUPLING_SOLVE_RULE else _transfer_rule(call, r, arguments)


def rule_rows_coupling(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the coupling functions' rules to one question of the rule door."""
    return rule_rows_of[CouplingRules](operation, ask, made)
