# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENTS OF mojolearn.manifoldopt inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE), and the unit's rule rows.

  the operations of a manifold (inner_product .. pair_mean)   ONE call of manifold_vjp with the node's own arrays and the gradient that reached
        its answer: the gradient in every array of the operation, by the tangent sweep of the operation's own tape
        (manifoldopt/tape_cells.mojo). No formula stands here a second time
  riemannian_gradient     problem_vjp(of='gradient'): in point and args, by the cost's exact second derivatives
  riemannian_hessian      problem_vjp(of='hessian'): in tangent_vector, in which it is linear; in point and args it would take the cost's third
        derivatives, and is refused by the argument's name
  the optimizers          the point's in args: problem_vjp(of='optimum'), the implicit-function rule on the manifold. At an isolated minimum x(a) of
        f(., a), grad f(x(a), a) = 0 for every a, so H dx = -(the derivative of grad f in a), H the Riemannian Hessian; with w the tangent
        that the gradient given is, the gradient in a is -(the derivative of the Euclidean gradient in a) along H^-1 w.
        The cost's in args: problem_vjp(of='cost'), the cost's own derivative there (the minimum moves it by nothing).
        initial_point is where a search began: it is refused by its name

A backward through a run that did not end at a minimum is refused by the guard, which reads the call's own stopping_criterion.

CARE: once per node, output and set of shapes. A call that asks no gradient pays nothing. State: none. Unsafe memory operations: none."""
from core.json_schema_value import json_schema_value
from core.native_json_value import (
    JSON_ARRAY, JSON_NUMBER, JSON_OBJECT, JsonDoc, json_count, json_item, json_kind, json_member, json_write,
)
from autograd.function_rule_kit import RULE_NE, RuleBuild, RuleCall, rule_mark
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from manifoldopt.admit import factor_shape
from manifoldopt.manifolds import Factor
from manifoldopt.problem import factors_of, is_problem
from manifoldopt.words import MK_FIXED_RANK, MP_FACTORS, MP_HEAD, MT_WORDS
from optimize.rule_arguments import rule_opened

comptime MANIFOLD_RULE = 22740      # and one number more an operation, in the order of `_operations`
comptime GRADIENT_RULE = 22752
comptime HESSIAN_RULE = 22753
comptime DESCENT_RULE = 22754
comptime SIMPLEX_RULE = 22758

comptime _MODULE = "manifoldopt."
comptime _NOT_FINITE = "a value of the answer is not finite, or is a length of 0: the operation has no derivative there"
comptime _NOT_THERE = "a run did not end at a minimum (its stopping_criterion is 1, 2 or 4): the gradient through an optimum holds at one"
#: the places of an optimizer's outputs (core/schema/functions/manifoldopt.json)
comptime _POINT = 0
comptime _COST = 1
comptime _ENDED = 3


def _operations() -> List[String]:
    """The operations of a manifold, each with its arrays after the point's: the names manifold_vjp calls first, second and third."""
    var rows: List[String] = [
        String("inner_product|point|tangent_vector_a|tangent_vector_b"), String("norm|point|tangent_vector"), String("dist|point_a|point_b"),
        String("projection|point|vector"), String("embedding|point|tangent_vector"),
        String("euclidean_to_riemannian_gradient|point|euclidean_gradient"),
        String("euclidean_to_riemannian_hessian|point|euclidean_gradient|euclidean_hessian|tangent_vector"),
        String("retraction|point|tangent_vector"), String("exp|point|tangent_vector"), String("log|point_a|point_b"),
        String("transport|point_a|point_b|tangent_vector_a"), String("pair_mean|point_a|point_b"),
    ]
    return rows^


def _cut(row: String) -> List[String]:
    var parts = List[String]()
    for part in row.split("|"):  # small-loop(an operation's names)
        parts.append(String(part))
    return parts^


def manifoldopt_rule_find(name: String) -> Int:
    if not name.startswith(_MODULE):
        return -1
    var rows = _operations()
    for k in range(len(rows)):  # small-loop(the operations: twelve)
        if name == String(_MODULE) + _cut(rows[k])[0]:
            return MANIFOLD_RULE + k
    if name == "manifoldopt.riemannian_gradient":
        return GRADIENT_RULE
    if name == "manifoldopt.riemannian_hessian":
        return HESSIAN_RULE
    if name == "manifoldopt.steepest_descent":
        return DESCENT_RULE
    if name == "manifoldopt.conjugate_gradient":
        return DESCENT_RULE + 1
    if name == "manifoldopt.trust_regions":
        return DESCENT_RULE + 2
    if name == "manifoldopt.particle_swarm":
        return DESCENT_RULE + 3
    return SIMPLEX_RULE if name == "manifoldopt.nelder_mead" else -1


def manifoldopt_rule_words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if not name.startswith(_MODULE):
        return String("")
    var rule = manifoldopt_rule_find(name)
    if rule >= DESCENT_RULE:
        return String(". Its rule serves the point and the cost, in args; initial_point is where the search began, on which an optimum does not "
                      + "depend, and the counts jump")
    if rule == HESSIAN_RULE:
        return String(". Its rule serves tangent_vector, in which the answer is linear; in point and args it would be a third derivative of the cost")
    if rule >= 0:
        return String(". Its rule serves the arrays given as tensors; a manifold is whole numbers")
    if name == "manifoldopt.manifold_vjp" or name == "manifoldopt.problem_vjp":
        return String(". It is itself a gradient")
    if name == "manifoldopt.make_problem":
        return String(". It answers a cost and a manifold as whole numbers; give args to the optimizer itself, whose rule serves them")
    if name == "manifoldopt.random_point" or name == "manifoldopt.random_tangent_vector":
        return String(". It answers draws")
    return String("")


# ---------------------------------------------------------------- the node's arguments


def _text(doc: JsonDoc, at: Int) raises -> String:
    var bytes = List[UInt8]()
    json_write(doc, at, bytes)
    return String(from_utf8=Span(bytes))


def _held(doc: JsonDoc, root: Int, name: String) -> Int:
    """An argument that is an array of numbers written in the call, "@array" before it or not; -1: another form."""
    var at = json_member(doc, root, name)
    if at >= 0 and json_kind(doc, at) == JSON_OBJECT:
        at = json_member(doc, at, "@array")
    return at if at >= 0 and json_kind(doc, at) == JSON_ARRAY else -1


def _manifold(doc: JsonDoc, root: Int) raises -> List[Factor]:
    """The factors of the call's manifold, its own argument or its problem's; none where neither is a list in the call."""
    var factors = List[Factor]()
    var whole = _held(doc, root, "problem")
    var at = whole if whole >= 0 else _held(doc, root, "manifold")
    if at < 0:
        return factors^
    var numbers = List[Int64]()
    for i in range(json_count(doc, at)):  # small-loop(the table's rows, or a problem's words, once a binding)
        var row = json_item(doc, at, i)
        if json_kind(doc, row) == JSON_NUMBER:
            numbers.append(Int64(Int(json_schema_value(doc, row, String("Session.function"), String("manifold")).number)))
            continue
        if json_kind(doc, row) != JSON_ARRAY:
            return List[Factor]()
        for j in range(json_count(doc, row)):  # small-loop(a row's numbers)
            numbers.append(Int64(Int(json_schema_value(doc, json_item(doc, row, j), String("Session.function"), String("manifold")).number)))
    if whole >= 0:
        return factors_of(numbers, MP_HEAD, Int(numbers[MP_FACTORS])) if is_problem(numbers) else List[Factor]()
    if len(numbers) == 0 or len(numbers) % MT_WORDS != 0:
        return factors^
    return factors_of(numbers, 0, len(numbers) // MT_WORDS)


def _batch(factors: List[Factor], shape: List[Int], ambient: Bool) -> List[Int]:
    """The batch's axes of an array of the call (manifoldopt/admit.mojo `Asking.take`): what stands before one problem's shape."""
    var own = factor_shape(factors[0]) if len(factors) == 1 else List[Int]()
    if ambient and len(factors) == 1 and factors[0].kind == MK_FIXED_RANK:
        own = [factors[0].n, factors[0].p]
    var lead = len(shape) - len(own)
    var fits = len(own) > 0 and lead >= 0
    for i in range(len(own)):  # small-loop(the axes)
        fits = fits and shape[lead + i] == own[i]
    if not fits:
        lead = len(shape) - 1
    var batch = List[Int]()
    for i in range(lead):  # small-loop(the axes)
        batch.append(shape[i])
    return batch^


def _behind(batch: List[Int], shape: List[Int], own_batch: List[Int]) -> List[Int]:
    """The shape of a gradient: the call's batch, then one problem's axes of the array."""
    var made = batch.copy()
    for i in range(len(own_batch), len(shape)):  # small-loop(the axes)
        made.append(shape[i])
    return made^


struct _Handed(Movable):
    """What a product is called with: its members, and the backward's values its marks name."""

    var members: String
    var kept: List[Int]

    def __init__(out self):
        self.members = String("")
        self.kept = List[Int]()

    def add(mut self, call: RuleCall, mut r: RuleBuild, doc: JsonDoc, root: Int, name: String, given_as: String) raises -> Bool:
        """Argument `name` of the node as `given_as` of the product: its tensor, or its text as it was written. False: a form no text says."""
        var at = json_member(doc, root, name)
        if at < 0:
            return True
        if json_kind(doc, at) == JSON_OBJECT:
            if json_member(doc, at, "@value") >= 0:
                return False
            if json_member(doc, at, "@input") >= 0:
                var which = call.array(name)
                if which < 0 or call.in_ids[which]:
                    return False
                self.members += rule_mark(given_as, len(self.kept)) + ", "
                self.kept.append(r.keep_input(which))
                return True
        self.members += String("\"") + given_as + "\": " + _text(doc, at) + ", "
        return True


# ---------------------------------------------------------------- the rules


def _manifold_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """An operation of a manifold: manifold_vjp."""
    var names = _cut(_operations()[rule - MANIFOLD_RULE])
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0 or call.output != 0:
        return False
    var factors = _manifold(doc, root)
    if len(factors) == 0:
        return False
    var handed = _Handed()
    handed.members = String("\"of\": \"") + names[0] + "\", "
    var given_as: List[String] = [String("point"), String("first"), String("second"), String("third")]
    if not handed.add(call, r, doc, root, "manifold", "manifold"):
        return False
    var batch = List[Int]()
    var batches = List[List[Int]]()
    for k in range(1, len(names)):  # small-loop(the operation's arrays)
        var which = call.array(names[k])
        if which < 0 or not handed.add(call, r, doc, root, names[k], given_as[k - 1]):
            return False
        batches.append(_batch(factors, call.in_shapes[which].dims(), names[k] == "vector"))
        if len(batches[k - 1]) > 0:
            batch = batches[k - 1].copy()
    var grad = r.gradient()
    handed.members += rule_mark(String("grad"), len(handed.kept))
    handed.kept.append(grad)
    var called = -1
    for k in range(1, len(names)):  # small-loop(the operation's arrays)
        var which = call.array(names[k])
        var dims = _behind(batch, call.in_shapes[which].dims(), batches[k - 1])
        if k == 1:
            called = r.backward.call(String("manifoldopt.manifold_vjp"), handed.kept, handed.members, dims)
            r.give(which, called)
        elif r.wants(which):
            r.give(which, r.backward.output(called, k - 1, dims))
    # (a length and a distance have a corner at 0)
    r.refuse_answer(names[0] == "norm" or names[0] == "dist", String(_NOT_FINITE))
    return True


def _problem_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """riemannian_gradient and riemannian_hessian: problem_vjp."""
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0 or call.output != 0:
        return False
    var factors = _manifold(doc, root)
    var x_at = call.array("point")
    var args_at = call.array("args")
    if len(factors) == 0 or x_at < 0:
        return False
    var bends = rule == HESSIAN_RULE
    var u_at = call.array("tangent_vector")
    if bends and (not r.wants(u_at) or u_at == x_at or u_at == args_at):
        return r.wants(x_at) or r.wants(args_at)  # (point or args asks for a gradient: refused by its name)
    var handed = _Handed()
    handed.members = String("\"of\": \"") + ("hessian" if bends else "gradient") + "\", "
    var names: List[String] = [String("cost"), String("manifold"), String("point"), String("args")]
    for k in range(4):  # small-loop(the arguments)
        if not handed.add(call, r, doc, root, names[k], names[k]):
            return False
    var x_batch = _batch(factors, call.in_shapes[x_at].dims(), False)
    var out_batch = _batch(factors, call.out_shape.dims(), False)
    var grad = r.gradient()
    handed.members += rule_mark(String("grad"), len(handed.kept))
    handed.kept.append(grad)
    if bends:
        var u_dims = call.in_shapes[u_at].dims()
        var pulled = r.backward.call(String("manifoldopt.problem_vjp"), handed.kept, handed.members, _behind(out_batch, u_dims, _batch(factors, u_dims, False)))
        r.give(u_at, pulled)
    else:
        var pulled = r.backward.call(String("manifoldopt.problem_vjp"), handed.kept, handed.members,
                                     _behind(out_batch, call.in_shapes[x_at].dims(), x_batch))
        var more = -1
        if r.wants(args_at):
            more = r.backward.output(pulled, 1, _args_dims(call.in_shapes[args_at].dims(), out_batch))
        r.give(x_at, pulled)
        if more >= 0:
            r.give(args_at, more)
    r.refuse_answer(False, String(_NOT_FINITE))
    return True


def _args_dims(args: List[Int], batch: List[Int]) -> List[Int]:
    """The shape of the gradient in args: the batch's axes in front, unless args has them."""
    var has = len(batch) > 0 and len(args) == len(batch) + 1
    for k in range(len(batch)):  # small-loop(the axes)
        has = has and args[k] == batch[k]
    if has:
        return args.copy()
    return _behind(batch, args, List[Int]())


def _optimum_rule(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """An optimizer's point and cost in args."""
    if call.output != _POINT and call.output != _COST:
        return False
    var args_at = call.array("args")
    if not r.wants(args_at):
        return True  # (initial_point alone asks for a gradient: refused by its name)
    if call.array("initial_point") == args_at:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var factors = _manifold(doc, root)
    if len(factors) == 0:
        return False
    var of_cost = call.output == _COST
    if not of_cost:
        for k in range(len(factors)):  # small-loop(the factors)
            if factors[k].kind == MK_FIXED_RANK:
                return False
    var handed = _Handed()
    handed.members = String("\"of\": \"") + ("cost" if of_cost else "optimum") + "\", "
    var names: List[String] = [String("problem"), String("cost"), String("manifold"), String("args")]
    for k in range(4):  # small-loop(the arguments)
        if not handed.add(call, r, doc, root, names[k], names[k]):
            return False
    var out_dims = call.out_shape.dims()
    var batch = out_dims.copy() if of_cost else _batch(factors, out_dims, False)
    var own = factor_shape(factors[0]) if len(factors) == 1 else List[Int]()
    var start = call.array("initial_point")
    if start >= 0 and of_cost:  # (the point has the starting point's own axes behind the batch)
        var start_dims = call.in_shapes[start].dims()
        own = _behind(List[Int](), start_dims, _batch(factors, start_dims, False))
    if len(own) == 0:
        var words = 0
        for k in range(len(factors)):  # small-loop(the factors)
            words += factors[k].copies * factors[k].point()
        own = [words]
    handed.members += rule_mark(String("point"), len(handed.kept)) + ", "
    if of_cost:
        handed.kept.append(r.keep_output(_POINT, _behind(batch, own, List[Int]())))
    else:
        handed.kept.append(r.keep_answer())
    var grad = r.gradient()
    handed.members += rule_mark(String("grad"), len(handed.kept))
    handed.kept.append(grad)
    var args_dims = _args_dims(call.in_shapes[args_at].dims(), batch)
    if of_cost:
        var pulled = r.backward.call(String("manifoldopt.problem_vjp"), handed.kept, handed.members, _behind(batch, own, List[Int]()))
        var slopes = r.backward.output(pulled, 1, args_dims)
        r.give(args_at, slopes)
    else:
        var slopes = r.backward.call(String("manifoldopt.problem_vjp"), handed.kept, handed.members, args_dims)
        r.give(args_at, slopes)
    if rule > DESCENT_RULE + 2:  # (the swarm and the simplex end at their count of iterations)
        r.refuse_answer(False, String(_NOT_FINITE))
        return True
    var ended = r.guard.values(r.guard.output(r.n, _ENDED, batch), True)
    var gradient = r.guard.compare(RULE_NE, ended, r.guard.number(ended, Float32(0)))
    var step = r.guard.compare(RULE_NE, ended, r.guard.number(ended, Float32(3)))
    r.refuse_if(r.guard.mul(gradient, step), String(_NOT_THERE))
    return True


struct ManifoldoptRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        return manifoldopt_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= MANIFOLD_RULE and rule <= SIMPLEX_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return manifoldopt_rule_words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule < GRADIENT_RULE:
            return _manifold_rule(rule, call, r, arguments)
        if rule < DESCENT_RULE:
            return _problem_rule(rule, call, r, arguments)
        return _optimum_rule(rule, call, r, arguments)


def rule_rows_manifoldopt(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of manifold optimization's rules to one question of the rule door (module note)."""
    return rule_rows_of[ManifoldoptRules](operation, ask, made)
