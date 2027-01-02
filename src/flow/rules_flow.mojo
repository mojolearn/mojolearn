# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.pde's FLOWS INSIDE A RECORDED PROGRAM (autograd/rule_door.mojo THE RULE INTERFACE), and the door's rows. Each is ONE call
of the function's own transpose with the node's own arguments and the gradient that reached its answer, the exact derivative of the steps taken:

  navier_stokes_2d, navier_stokes_3d   in the start, viscosity, forcing and args, of every answer
  reaction_diffusion                   in u0, diffusivity, args and velocity
  navier_stokes_walls                  in the start, viscosity, forcing and wall_velocity, of both answers
  finite_volume                        in state0, bathymetry, forcing, gamma, gravity and coriolis
  lattice_boltzmann                    in the start, viscosity, forcing and density0, of both answers
  darcy                                in permeability and source, by the implicit function (flow/darcy.mojo)

The derivations stand beside the steps (flow/mode_steps.mojo, incompressible.mojo, reaction.mojo). CARE: once per node, output and set of shapes; a
backward that does not ask for the viscosity's or the diffusivity's gradient does not carry it. A call with dtype='float64' has its gradient in float64, of float64
tensors (autograd/rule_door.mojo RULE_T_WIDE). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RULE_T_WIDE, RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from core.native_json_value import JsonDoc
from optimize.rule_arguments import rule_handed, rule_named_only, rule_opened

comptime FLOW_FLUID_RULE = 23750  # this family's: 23750 .. 23759
comptime FLOW_REACTION_RULE = 23751
comptime FLOW_DARCY_RULE = 23752
comptime FLOW_WALLS_RULE = 23753
comptime FLOW_VOLUME_RULE = 23754
comptime FLOW_LATTICE_RULE = 23755

# what the refusal of a float64 call adds whose answer is not a float64 tensor of the session
comptime _WIDE_WORDS = ". A call with dtype='float64' has float64 gradients where a field it is given is a float64 tensor: cast it, Session.to(x, 'float64'), or leave dtype to its default to differentiate it"


def _pulled(call: RuleCall, mut r: RuleBuild, arguments: String, field: String, given: String, rate: String, others: List[String], like: Bool,
            words: String) raises -> Bool:
    """One call of the transpose: its answers are the gradients in `field`, in `rate` ("": none, whose gradient a call may leave out) and in `others`, in
    that order. `like`: the answer has the field's shape, which then need not be a tensor itself. False: an argument is given in a form it does not
    take, or one of the call and its answer is float64 and the other not. dtype is handed on with the other settings, so the transpose is made in the word of the
    steps."""
    if (call.text("dtype", String("")) == "float64") != call.wide:
        return False
    var start = call.array(field)
    var allowed: List[String] = [field.copy()]
    if rate != "":
        allowed.append(rate.copy())
    allowed.extend(others.copy())
    if (start < 0 and not like) or not rule_named_only(call, allowed):
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var members = String("")
    var kept = List[Int]()
    var none = List[String]()
    if root < 0 or not rule_handed(call, r, doc, root, none, none, False, kept, members):
        return False
    if rate != "":
        var by_rate = call.array(rate)
        if by_rate < 0 or not r.wants(by_rate):
            members += String("\"with_grad_") + rate + "\": false, "
    members += rule_mark(given, len(kept))
    kept.append(r.gradient())
    var dims = call.in_shapes[start].dims() if start >= 0 else call.out_shape.dims()
    ref p = r.backward
    var called = p.call(call.name + "_vjp", kept, members, dims)
    var wanted = List[Int]()
    var bars = List[Int]()
    for k in range(1, len(allowed)):  # small-loop(what may ask for a gradient)
        var at = call.array(allowed[k])
        if at >= 0 and r.wants(at):
            wanted.append(at)
            bars.append(p.output(called, k, call.in_shapes[at].dims()))
    if start >= 0 and r.wants(start):
        r.give(start, called)
    for k in range(len(wanted)):  # small-loop(as above)
        r.give(wanted[k], bars[k])
    r.refuse_answer(False, words)
    return True


struct FlowRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if name == "pde.navier_stokes_2d" or name == "pde.navier_stokes_3d":
            return FLOW_FLUID_RULE
        if name == "pde.reaction_diffusion":
            return FLOW_REACTION_RULE
        if name == "pde.navier_stokes_walls":
            return FLOW_WALLS_RULE
        if name == "pde.finite_volume":
            return FLOW_VOLUME_RULE
        if name == "pde.lattice_boltzmann":
            return FLOW_LATTICE_RULE
        return FLOW_DARCY_RULE if name == "pde.darcy" else -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= FLOW_FLUID_RULE and rule <= FLOW_LATTICE_RULE

    @staticmethod
    def traits(rule: Int) -> Int:
        return RULE_T_WIDE

    @staticmethod
    def words(name: String) raises -> String:
        """What a refusal adds. Error path only."""
        if name == "pde.navier_stokes_2d" or name == "pde.navier_stokes_3d":
            return String(". Its rule serves gradients with respect to the field at the start, viscosity, forcing and args, the start a tensor where the loss "
                          + "reads another answer than the field itself; dt and length are numbers") + _WIDE_WORDS
        if name == "pde.reaction_diffusion":
            return String(". Its rule serves gradients with respect to u0, diffusivity, args and velocity; dt and length are numbers") + _WIDE_WORDS
        if name == "pde.navier_stokes_walls":
            return String(". Its rule serves gradients with respect to velocity0, viscosity, forcing and wall_velocity, velocity0 a tensor where the loss reads the "
                          + "pressure; dt and length are numbers") + _WIDE_WORDS
        if name == "pde.lattice_boltzmann":
            return String(". Its rule serves gradients with respect to velocity0, viscosity, forcing and density0, velocity0 a tensor where the loss reads the "
                          + "density") + _WIDE_WORDS
        if name == "pde.finite_volume":
            return String(". Its rule serves gradients with respect to state0, bathymetry, forcing, gamma, gravity and coriolis; dt and length are numbers") + _WIDE_WORDS
        if name == "pde.darcy":
            return String(". Its rule serves the gradients of the pressure with respect to permeability and source; length and tol are numbers, and the "
                          + "residual has none") + _WIDE_WORDS
        if name.endswith("_vjp") and (name.startswith("pde.navier_stokes") or name.startswith("pde.reaction_d") or name.startswith("pde.darcy")
                                      or name.startswith("pde.finite_volume") or name.startswith("pde.lattice_b")):
            return String(". It is itself a gradient, and a second derivative is not offered")
        return String("")

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        var moving = String("the flow is not finite, and has no derivative there: a shorter dt")
        if rule == FLOW_DARCY_RULE:
            if call.output != 0:  # (the residual is the iteration's own word, not a function of the equation)
                return False
            return _pulled(call, r, arguments, String("permeability"), String("grad_pressure"), String(""), [String("source")], True,
                           String("the pressure is not finite, and has no derivative there: a permeability of 0 around a source"))
        if rule == FLOW_VOLUME_RULE:
            return _pulled(call, r, arguments, String("state0"), String("grad_state"), String(""),
                           [String("bathymetry"), String("forcing"), String("gamma"), String("gravity"), String("coriolis")], True, moving)
        if rule == FLOW_LATTICE_RULE:
            return _pulled(call, r, arguments, String("velocity0"), String("grad_velocity") if call.output == 0 else String("grad_density"),
                           String("viscosity"), [String("forcing"), String("density0")], call.output == 0, moving)
        if rule == FLOW_WALLS_RULE:
            return _pulled(call, r, arguments, String("velocity0"), String("grad_velocity") if call.output == 0 else String("grad_pressure"),
                           String("viscosity"), [String("forcing"), String("wall_velocity")], call.output == 0, moving)
        if rule == FLOW_REACTION_RULE:
            return _pulled(call, r, arguments, String("u0"), String("grad_u"), String("diffusivity"), [String("args"), String("velocity")], True, moving)
        var plane = call.name == "pde.navier_stokes_2d"
        var answers: List[String] = [String("grad_velocity"), String("grad_energy"), String("grad_enstrophy")]
        if plane:
            answers.insert(0, String("grad_vorticity"))
        return _pulled(call, r, arguments, String("vorticity0") if plane else String("velocity0"), answers[call.output], String("viscosity"),
                       [String("forcing"), String("args")], call.output == 0, moving)


def rule_rows_flow(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the family's rules to one question of the rule door (module note)."""
    return rule_rows_of[FlowRules](operation, ask, made)
