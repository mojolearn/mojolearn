# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.mechanics INSIDE A RECORDED PROGRAM: each is ONE call of the function's own transpose with the node's own arguments and
the gradient that reached its answer, and the rows by which the rule door asks for them (autograd/rule_door.mojo THE RULE INTERFACE). The
derivations are in docs/families/mechanics.md.

  solve_hamiltonian             in y0 and args (solve_hamiltonian_vjp): the discrete adjoint, or the reversible one where the node says so; of a
                                float64 solve of float64 tensors in float64
  hamiltonian_nn_solve          in y0 and the weights
  hamiltonian_nn_predict        its field and its energies, in the weights and y
  lagrangian_nn_predict         in the weights and y
  hamiltonian_nn_fit, lagrangian_nn_fit   the last weights, in the first ones, y and the targets

The times have no gradient: a backward that needs one is refused by its name. CARE: once per node and set of shapes. State: none. Unsafe memory
operations: none."""
from core.native_json_value import JsonDoc
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RULE_T_WIDE, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from cde.rules_cde import _first_shape
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened, rule_text_is

comptime MECH_RULE_SOLVE = 23560  # this family's: 23560 .. 23565
comptime MECH_RULE_NET_SOLVE = 23561
comptime MECH_RULE_FIELD = 23562
comptime MECH_RULE_ACCELERATION = 23563
comptime MECH_RULE_FIELD_FIT = 23564
comptime MECH_RULE_ACCELERATION_FIT = 23565

comptime _NOT_FINITE = "a state of the answer is not finite (a trajectory stopped before the last time), and has no derivative: a smaller step_size, or times every trajectory reaches"


def mechanics_rule_find(name: String) -> Int:
    if not name.startswith("mechanics."):
        return -1
    if name == "mechanics.solve_hamiltonian":
        return MECH_RULE_SOLVE
    if name == "mechanics.hamiltonian_nn_solve":
        return MECH_RULE_NET_SOLVE
    if name == "mechanics.hamiltonian_nn_predict":
        return MECH_RULE_FIELD
    if name == "mechanics.lagrangian_nn_predict":
        return MECH_RULE_ACCELERATION
    if name == "mechanics.hamiltonian_nn_fit":
        return MECH_RULE_FIELD_FIT
    if name == "mechanics.lagrangian_nn_fit":
        return MECH_RULE_ACCELERATION_FIT
    return -1


def mechanics_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name.startswith("mechanics.") and name.endswith("_vjp"):
        return String(". It is itself a gradient, which reads the energy's second derivatives: its own gradient would need the third ones, which no "
                      + "sweep of a program answers")
    if name.startswith("mechanics.") and name.endswith("_fit"):
        return String(". Its rule serves the last weights, with respect to the first ones, the states and the targets; the losses it answers have none")
    if name.startswith("mechanics."):
        return String(". Its rule gives gradients with respect to whichever of y0, args, y and weights it takes; the times of t have none. A solve "
                      + "with dtype='float64' has float64 gradients where its tensors are float64 ones: cast them, Session.to(x, 'float64'), or "
                      + "leave dtype to its default")
    return String("")


def mechanics_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """The rule's programs (module note). False: none for these arguments."""
    var fits = rule == MECH_RULE_FIELD_FIT or rule == MECH_RULE_ACCELERATION_FIT
    var solves = rule == MECH_RULE_SOLVE or rule == MECH_RULE_NET_SOLVE
    if call.output != 0 and not (rule == MECH_RULE_FIELD and call.output == 1):  # (a fit's losses)
        return False
    var smooth: List[String]  # in the order of the transpose's answers
    var given: String
    if rule == MECH_RULE_SOLVE:
        smooth = [String("y0"), String("args")]
        given = String("grad_y")
    elif rule == MECH_RULE_NET_SOLVE:
        smooth = [String("y0"), String("weights")]
        given = String("grad_y")
    elif fits:
        smooth = [String("weights"), String("y"), String("dy") if rule == MECH_RULE_FIELD_FIT else String("accelerations")]
        given = String("grad_weights")
    else:
        smooth = [String("weights"), String("y")]
        given = String("grad_accelerations") if rule == MECH_RULE_ACCELERATION else String("grad_dy")
        if call.output == 1:
            given = String("grad_energy")
    var allowed = smooth.copy()
    if solves:
        allowed.append(String("t"))
    if not rule_named_only(call, allowed):
        return False
    var places = List[Int]()
    var wanted = False
    for k in range(len(smooth)):  # small-loop(the arguments with a gradient)
        places.append(call.array(smooth[k]))
        wanted = wanted or r.wants(places[k])
    if not wanted:
        return True  # (a time alone asks for a gradient: refused by its name)
    var kept = List[Int]()
    var members = String("")
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    # (a call with dtype='float64' has a rule where its answer is a float64 tensor of the session: `mechanics_rule_words`)
    if root < 0 or rule_text_is(doc, root, "dtype", String("float64")) != call.wide:
        return False
    if not rule_handed(call, r, doc, root, List[String](), List[String](), False, kept, members):
        return False
    if fits and not r.wants(places[1]) and not r.wants(places[2]):
        members += "\"with_grad_data\": false, "
    members += rule_mark(given, len(kept))
    kept.append(r.gradient())
    ref p = r.backward
    # (the node answers the first gradient, which is always made, wanted or not; the others are its further outputs)
    var called = p.call(call.name + "_vjp", kept, members, _first_shape(call, places[0], smooth[0], arguments))
    var bars = List[Int]()
    for k in range(len(smooth)):  # small-loop(as above)
        if not r.wants(places[k]):
            bars.append(-1)
        elif k == 0:
            bars.append(called)
        else:
            bars.append(p.output(called, k, call.in_shapes[places[k]].dims()))
    for k in range(len(smooth)):  # small-loop(as above)
        if bars[k] >= 0:
            r.give(places[k], bars[k])
    if solves:
        r.refuse_answer(False, String(_NOT_FINITE))
    return True


struct MechanicsRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return mechanics_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= MECH_RULE_SOLVE and rule <= MECH_RULE_ACCELERATION_FIT

    @staticmethod
    def words(name: String) raises -> String:
        return mechanics_rule_words(name)

    @staticmethod
    def traits(rule: Int) -> Int:
        # lane w1465: solve_hamiltonian_vjp computes by the word its dtype names; the networks are float32's
        return RULE_T_WIDE if rule == MECH_RULE_SOLVE else 0

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return mechanics_rule(rule, call, r, arguments)


def rule_rows_mechanics(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of this family's rules to one question of the rule door."""
    return rule_rows_of[MechanicsRules](operation, ask, made)
