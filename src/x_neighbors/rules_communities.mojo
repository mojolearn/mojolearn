# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE QUALITY OF A PARTITION IN THE WEIGHTS OF THE GRAPH (lane w1250), answered by neighbors/rule_rows_searches.mojo:
Louvain.modularity_ and Leiden.quality_ through the fit's adjacency A, with the groups standing (labels_ is a choice, constant between two
choices). S is A, or for a graph taken as directed (or an asymmetric one) S = A + A' with A's diagonal (x_neighbors/graph_par.mojo module
note "Directed graphs"); m = the sum of S over i <= j; e_c the same inside group c; K = S 1 + diag S, K_c its sum over the group; D the
out-weights less the in-weights; N_c the group's size; g the resolution

  modularity     sum_c e_c / m - g sum_c (K_c / 2m)^2, a directed one + g sum_c (D_c / 2m)^2
  CPM            sum_c e_c / m - r sum_c N_c^2 / 2m, r = g (2 g directed)
  RBER           the same with r = g m / C(n, 2)
  Significance   sum_c P_c KL(e_c / P_c, m / C(n, 2)), P_c = C(N_c, 2); directed: twice that of S / 2
  Surprise       m KL(sum_c e_c / m, sum_c P_c / C(n, 2))

KL(x, y) = x log(x / y) + (1 - x) log((1 - x) / (1 - y)), negated where x < y, each term where its logarithm is finite. A graph taken as
undirected has the gradient of a symmetric matrix: of (A + A') / 2. NO RULE with use_weights=False, where every edge weighs 1.

CARE: once per node, output and set of shapes; two products of an (n, n) matrix by the (n, groups) marks. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_rows import _column, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting
from autograd.member_family import MEMBER_FIT_ROWS


def communities_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The groups; False: no rule for these arguments (a graph that is no dense matrix is no tensor of the fit)."""
    var a = call.array(MEMBER_FIT_ROWS)
    if a < 0 or call.in_shapes[a].ndim != 2 or call.in_shapes[a].d[0] != call.in_shapes[a].d[1]:
        return False
    names.append(String("#labels_"))
    dims.append([call.in_shapes[a].d[0]])
    return _groups(call) > 0


def _groups(call: RuleCall) -> Int:
    var at = call.at("#whole n_communities_")
    return Int(call.values[at].numbers[0]) if at >= 0 and len(call.values[at].numbers) == 1 else 0


def _objective(call: RuleCall) -> String:
    """The quality's name, whichever of its spellings the call used (core/schema/graph.json)."""
    var name = call.text("objective_function", String("modularity")).lower()
    if name == "cpm" or name == "cpmvertexpartition":
        return String("cpm")
    if name.startswith("rber"):
        return String("rber")
    if name.startswith("significance") or name.startswith("surprise"):
        return String("significance") if name.startswith("significance") else String("surprise")
    return String("modularity")


def _divergence(mut s: RuleStatement, x: Int, y: Int) raises -> Int:
    return s.formula(String("where(lt(x,y),0-1,1)*(where(gt(x,0)*gt(y,0),x*log(where(gt(x,0),x,1)/where(gt(y,0),y,1)),0)")
                     + "+where(lt(x,1)*lt(y,1),(1-x)*log(where(lt(x,1),1-x,1)/where(lt(y,1),1-y,1)),0))",
                     [String("x"), String("y")], [x, y])


def communities_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var a = s.arg(String(MEMBER_FIT_ROWS))
    var n = s.p.dim(a, 0)
    var groups = _groups(call)
    if call.at("use_weights") >= 0 and not call.truth("use_weights", True):
        return -1  # (every edge weighs 1: the quality is a step function of the weights, which only say where an edge is)
    var leiden = call.name.startswith("Leiden.")
    var turned = s.p.transpose(a)
    var one = s.p.full([1, 1], Float32(1))
    var none = s.p.full([1, 1], Float32(0))
    # whether the graph is taken with both directions, and whether the directed form of the quality is asked
    var uneven = none
    var directed = none
    if leiden:
        uneven = s.hold(s.p.largest(s.p.compare(RULE_NE, a, turned), [0, 1]))
        var at = call.at("directed")
        directed = uneven
        if at >= 0 and call.truth("directed", False):
            uneven = one
            directed = one
        elif at >= 0:
            directed = none
    var own = s.p.mul(a, s.p.pattern(n, RULE_EQ))  # the diagonal
    var added = s.p.add(a, turned)
    var graph = s.p.pick(uneven, s.p.sub(added, own), s.p.scale(added, Float32(0.5)))
    var marks = s.hold(s.p.compare(RULE_EQ, _column(s, s.others[0]), _row(s, _counting(s.p, groups))))  # (n, groups)
    var loops = s.p.sum(own, [1])  # (n, 1)
    var total = s.p.scale(s.p.add(s.p.sum(graph, [0, 1]), s.p.sum(loops, [0])), Float32(0.5))  # (1, 1)
    var within = s.p.scale(s.p.add(s.p.sum(s.p.mul(s.p.matmul(graph, marks), marks), [0]), s.p.sum(s.p.mul(loops, marks), [0])),
                           Float32(0.5))  # (1, groups)
    var sizes = s.p.sum(marks, [0])
    var inside = s.p.div(s.p.sum(within, [1]), total)
    var g = s.number_or(call, String("resolution"), 1.0)
    var pairs = s.constant(max(Float64(n) * Float64(n - 1) * 0.5, 1.0))
    var kind = _objective(call) if leiden else String("modularity")
    var made: Int
    if kind == "modularity":
        var strength = s.p.matmul(s.p.transpose(s.p.add(s.p.sum(graph, [1]), loops)), marks)
        var share = s.p.div(strength, s.p.scale(total, Float32(2)))
        made = s.p.sub(inside, s.p.mul(g, s.p.sum(s.p.mul(share, share), [1])))
        if leiden:
            var leans = s.p.matmul(s.p.transpose(s.p.sub(s.p.sum(a, [1]), s.p.sum(turned, [1]))), marks)
            var tilt = s.p.div(leans, s.p.scale(total, Float32(2)))
            made = s.p.add(made, s.p.mul(directed, s.p.mul(g, s.p.sum(s.p.mul(tilt, tilt), [1]))))
    elif kind == "cpm" or kind == "rber":
        var squares = s.hold(s.p.sum(s.p.mul(sizes, sizes), [1]))
        var by = s.p.div(squares, s.p.scale(total, Float32(2))) if kind == "cpm" else s.p.div(squares, s.p.scale(pairs, Float32(2)))
        if kind == "cpm":
            by = s.p.mul(by, s.p.add(directed, one))
        made = s.p.sub(inside, s.p.mul(g, by))
    else:
        var held = s.hold(s.formula(String("n*(n-1)/2"), [String("n")], [sizes]))
        if kind == "surprise":
            made = s.p.mul(total, _divergence(s, inside, s.p.div(s.p.sum(held, [1]), pairs)))
        else:
            var twice = s.p.add(directed, one)
            var full = s.hold(s.formula(String("where(gt(p,0),p,1)"), [String("p")], [held]))
            var dense = s.p.div(s.p.div(within, full), twice)
            var each = _divergence(s, dense, s.p.div(s.p.div(total, pairs), twice))
            made = s.p.mul(twice, s.p.sum(s.p.mul(held, each), [1]))
    made = s.p.reshape(made, [1])
    stated_checked(s, made, s.answer)
    return made
