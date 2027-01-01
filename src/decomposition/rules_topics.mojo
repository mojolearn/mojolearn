# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TOPICS OF A FITTED LatentDirichletAllocation, IN THE ROWS IT WAS FITTED ON (lane w1376, 2026-12-31; docs/plans/
SCIENTIFIC_COMPOSITION.md part (f.c)), answered by decomposition/rule_rows_components.mojo for the fitted attribute components_.

THE FIT, READ (x_decomp/lda_fit.mojo `lda_fit_loop`, learning_method='batch'): every pass draws the rows' weights anew, runs each
row's own updates (max_doc_update_iter, mean_change_tol), and sets the topics from them; it ends at max_iter, or, with
evaluate_every, where the perplexity moves by less than perp_tol. So the topics are no function of the passes that a rule could
follow (a draw a pass), and the rule is of where they END: with lambda the topics (k, w), gamma the rows' weights (n, k), X the
counts (n, w), and

    b = exp(digamma(lambda) - digamma(each topic's sum))        e = exp(digamma(gamma) - digamma(each row's sum))
    R = X / (e b)

the passes stand still exactly where both hold:

    lambda = eta + b * (e' R)           (the topics from the rows: `ss` and `C` of the fit)
    gamma  = alpha + e * (R b')         (a row's own update)

THE RULE is the implicit function theorem at that point, by the kit's one piece (autograd/function_rule_implicit.mojo): the two
equations are STATED once, as F(z, X) = 0 over z = (lambda, gamma) as one row of numbers; dF/dz is the deriver's, a row an
unknown (`implicit_hessian`); and the answer is one Newton step from the fitted point with that matrix held,
z - (dF/dz)^-1 F(z, X), which is z where the point is a solution and moves with X as the solution does. gamma is no attribute of
the state: it is the state's own transform of the rows of the fit times each row's total (the rule of transform reads it so too:
decomposition/rules_placed.mojo `_topics`).

THE GUARD refuses in words, before a gradient is written:
  - THE PASSES DID NOT SETTLE: the Newton step moves a topic's or a row's number by more than 2 % of it and 0.01. A default fit
    (max_iter 10, no evaluate_every) ends at its cap and is refused so unless its topics already stand: what converges is a
    larger max_iter (some hundreds) with a small mean_change_tol and enough max_doc_update_iter for the rows' own updates to
    end, or evaluate_every=1 with a small perp_tol. One topic always stands after one pass (its topics are eta plus the
    columns' sums).
  - the system cannot be solved in float32, or holds a value past its range (`implicit_clean`, `implicit_unsolved`).
NO RULE (the statement answers none, and the refusal names what is served): learning_method='online' (its topics are a
running mean of the passes, weighed by their number: no fixed point of these equations); more than 64 unknowns, k w + n k (the
matrix is a deriver's pass an unknown and dense: a model of a handful of topics and words, which is what a derivative of topics
in single counts is read for).

CARE: once per node, output and set of shapes: k w + n k passes of the deriver over the statement, one solve. A call that asks
no gradient through a fit pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_implicit import implicit_clean, implicit_hessian, implicit_solve, implicit_unsolved
from autograd.member_family import ANSWERS_OF_FIT

comptime _MOST_UNKNOWN = 64


def topics_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """What the statement reads of the state: its transform of the rows of the fit (the node's last input), and the two priors.
    False: no rule for these settings or extents."""
    var last = len(call.in_shapes) - 1
    if last < 1 or call.in_shapes[last].ndim != 2 or call.out_shape.ndim != 2:
        return False
    if call.text("learning_method", String("batch")) != "batch":
        return False
    var n = call.in_shapes[last].d[0]
    var w = call.in_shapes[last].d[1]
    var k = call.out_shape.d[0]
    if call.out_shape.d[1] != w or n < 1 or k < 1 or k * w + n * k > _MOST_UNKNOWN:
        return False
    names.append(String(ANSWERS_OF_FIT) + "transform")
    dims.append([n, k])
    names.append(String("doc_topic_prior_"))
    dims.append([1, 1])
    names.append(String("topic_word_prior_"))
    dims.append([1, 1])
    return True


def topics_state(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    """The topics, moving with the rows `x` of the fit (module note); -1 where these arguments have none."""
    if s.p.rank(x) != 2 or call.out_shape.ndim != 2 or len(s.others) != 3:
        return -1
    var n = s.p.dim(x, 0)
    var w = s.p.dim(x, 1)
    var k = call.out_shape.d[0]
    var kw = k * w
    var nk = n * k
    var size = kw + nk
    if call.out_shape.d[1] != w or size > _MOST_UNKNOWN:
        return -1
    var doc_prior = s.others[1]
    var topic_prior = s.others[2]
    # the fitted point as one row of numbers: the topics, then the rows' weights (the transform's shares times a row's total)
    var counts = s.hold(s.p.sum(x, [1]))
    var whole = s.p.add(counts, s.p.scale(doc_prior, Float32(k)))
    var weights_there = s.p.mul(s.others[0], whole)
    var topics_there = s.p.reshape(s.answer, [k, w])
    var z = s.hold(s.p.join([s.p.reshape(topics_there, [1, kw]), s.p.reshape(weights_there, [1, nk])], 1))
    var topics = s.p.reshape(s.p.narrow(z, 1, 0, kw), [k, w])
    var weights = s.p.reshape(s.p.narrow(z, 1, kw, nk), [n, k])
    # F(z, X): what the two updates would still change
    var b = s.formula(String("exp(digamma(g)-digamma(t))"), [String("g"), String("t")], [topics, s.p.sum(topics, [1])])
    var e = s.formula(String("exp(digamma(g)-digamma(t))"), [String("g"), String("t")], [weights, s.p.sum(weights, [1])])
    var mixed = s.p.matmul(e, b)  # (n, w): what the topics expect of each word
    var ratio = s.p.div(x, mixed)
    var topics_step = s.p.add(topic_prior, s.p.mul(b, s.p.matmul(s.p.transpose(e), ratio)))
    var rows_step = s.p.add(doc_prior, s.p.mul(e, s.p.matmul(ratio, s.p.transpose(b))))
    var rest = s.p.join([s.p.reshape(s.p.sub(topics, topics_step), [1, kw]),
                         s.p.reshape(s.p.sub(weights, rows_step), [1, nk])], 1)
    # dF/dz by the deriver, a row an unknown, held; in the guard's program: no value that is no number, the identity where
    # float32 cannot solve it
    var system = s.hold(implicit_hessian(s, rest, z, 1, size, -1, -1))
    if s.side == 1:
        var flags = List[Int]()
        system = implicit_clean(s, system, flags)
        var unsolved = implicit_unsolved(s.p, system, size, size)
        s.refuse(s.p.add(flags[0], unsolved),
                 String("the system of the topics and the rows' weights cannot be solved in float32, or holds a value past its range"))
        system = s.p.pick(s.p.reshape(unsolved, [1, 1]), s.p.pattern(size, RULE_EQ), system)
    var step = s.p.reshape(implicit_solve(s.p, system, s.p.reshape(rest, [size, 1]), size, 1), [1, size])
    s.refuse(s.formula(String("gt(abs(m),0.02*abs(v)+0.01)"), [String("m"), String("v")], [s.hold(step), z]),
             String("the topics did not settle: the fit ended at max_iter while its passes still moved them (a larger max_iter ")
             + "with a small mean_change_tol, or evaluate_every=1 with a small perp_tol)")
    var made = s.p.sub(z, step)
    return s.p.reshape(s.p.narrow(made, 1, 0, kw), [k, w])
