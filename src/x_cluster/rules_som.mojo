# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SELF-ORGANIZING MAP'S CODES IN THE ROWS IT WAS FITTED ON (lane w1250), answered by x_cluster/rule_rows_som.mojo.

With the choices of the training standing (which rows start it, which row is drawn, which code is nearest to a row), every code is a
weighted mean of the rows: C = W X, for each step of either training is one,

  online   c_j += a h(j) (x_i - c_j)                      batch   c_j = sum_i h(j, b_i) x_i / sum_i h(j, b_i)

THE SHARES W ARE ASKED OF THE TRAINING ITSELF: SelfOrganizingMap with the same settings, fitted on the rows with one more column a row,
s times the identity: those columns of its codes are s W. s = 2^-60 is so small that a square of it beside any distance of the rows is
lost to rounding, so every choice is the fit's own. One more fit, of n + d columns, and no second writing of the training.

  codes_         W X
  distances_     |x_i - c_b(i)| by the map's distance, x and c = W X both moving
  mst_lengths_   FlowSOM's: the lengths of the tree's edges, |c_u - c_v|, the tree standing

THE CHECK: where W X is not codes_ to 0.002 the backward is refused in words: so with given codes and with weights of the features
(importance), which the fit above is not told of. REFUSED too: online training that starts from the PCA grid, whose axes are no
weighted means; n (n + d) above 67,108,864.

CARE: once per node, output and set of shapes; a backward runs the one fit more. State: none kept (the program's own map goes with it).
Unsafe memory operations: none."""
from core.member_schema_types import SchemaValue
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _index
from autograd.member_family import MEMBER_FIT_ROWS
from autograd.rankn import ShapeN
from autograd.rule_text import rule_cut, rule_value_text

comptime _MOST = 67108864
#: 2^-60 and its reciprocal, both exact
comptime _SMALL = Float32(8.673617379884035e-19)
comptime _LARGE = Float32(1152921504606846976.0)

#: the settings of the training, SelfOrganizingMap's and FlowSOM's by the same names
comptime _SETTINGS: StaticString = "xdim,ydim,rlen,mst,alpha,radius,distf,neighborhood,training,init,initf,seed,random_state"


def som_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The codes and what the answer is made of beside them; False: no rule for these arguments."""
    var x = call.array(MEMBER_FIT_ROWS)
    if x < 0 or call.in_shapes[x].ndim != 2:
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.whole("xdim", 10) * call.whole("ydim", 10)
    if n * (n + d) > _MOST:
        return False
    var starts = call.text("init", String("")) == "pca" or call.text("initf", String("")).lower() == "pca"
    if starts and call.text("training", String("batch")).lower() == "online":
        return False
    names.append(String("codes_"))
    dims.append([m, d])
    if call.name.endswith(".distances_"):
        names.append(String("#cluster_labels_"))
        dims.append([n])
    elif call.name.endswith(".mst_lengths_"):
        names.append(String("#mst_edges_"))
        dims.append([m - 1, 2])
        return m > 1
    return True


def _shares(call: RuleCall, mut s: RuleStatement, x: Int, m: Int) raises -> Int:
    """(m, n): W (module note)."""
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var text = String("{\"@new\": {\"map\": false")
    var wanted = rule_cut(String(_SETTINGS), ord(","))
    var fine = True
    for k in range(len(wanted)):  # small-loop(the settings of the training)
        var name = wanted[k].copy()
        var at = call.at(name)
        if at >= 0:
            text += String(", \"") + name + "\": " + rule_value_text(call.values[at], fine)
    text += "}}"
    if not fine:
        return -1
    var nothing = List[Float32]()
    var map = s.p.node(OPS_FUNCTION, List[Int](), fn_node_words(String("SelfOrganizingMap"), text), nothing, ShapeN.of([1]))
    var wide = s.p.join([s.hold(x), s.p.scale(s.p.pattern(n, RULE_EQ), _SMALL)], 1)
    var fitted = s.p.node(OPS_FUNCTION, [map, wide],
                          fn_node_words(String("SelfOrganizingMap.fit"), String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}")),
                          nothing, ShapeN.of([1]))
    var codes = s.p.node(OPS_FUNCTION, [fitted],
                         fn_node_words(String("SelfOrganizingMap.codes_"), String("{\"@state\": {\"@input\": 0}}")), nothing,
                         ShapeN.of([m, d + n]))
    return s.hold(s.p.scale(s.p.narrow(codes, 1, d, n), _LARGE))


def som_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String(MEMBER_FIT_ROWS))
    var n = s.p.dim(x, 0)
    var m = s.p.dim(s.others[0], 0)
    var shares = _shares(call, s, x, m)
    if shares < 0:
        return -1
    var codes = s.p.matmul(shares, x)
    stated_checked(s, codes, s.others[0])
    if call.name.endswith(".codes_"):
        return codes
    if call.name.endswith(".mst_lengths_"):
        var from_code = _index(s.p, codes, [s.p.line(s.p.narrow(s.others[1], 1, 0, 1))], [m - 1])
        var to_code = _index(s.p, codes, [s.p.line(s.p.narrow(s.others[1], 1, 1, 1))], [m - 1])
        var made = _root_of_squares(s, s.p.sub(from_code, to_code))
        stated_checked(s, made, s.answer)
        return made
    var near = _index(s.p, codes, [s.others[1]], [n])
    var made = _apart(call, s, x, near)
    stated_checked(s, made, s.answer)
    return made


def _root_of_squares(mut s: RuleStatement, apart: Int) raises -> Int:
    var squares = s.p.line(s.p.sum(s.p.mul(apart, apart), [1]))
    return s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [squares])


def _apart(call: RuleCall, mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """(n): the distance of row i of a from row i of b, by `distf` (FlowSOM's codes, or their names)."""
    var name = call.text("distf", String("")).lower()
    var code = 0 if name.byte_length() > 0 else call.whole("distf", 2)
    var apart = s.p.sub(a, b)
    if name == "manhattan" or code == 1:
        return s.p.line(s.p.sum(s.p.abs(apart), [1]))
    if name == "chebyshev" or code == 3:
        return s.p.line(s.p.largest(s.p.abs(apart), [1]))
    if name == "cosine" or code == 4:
        var lengths = s.p.mul(s.p.sum(s.p.mul(a, a), [1]), s.p.sum(s.p.mul(b, b), [1]))
        return s.p.line(s.formula(String("where(gt(l,0),1-t/sqrt(where(gt(l,0),l,1)),1)"), [String("l"), String("t")],
                                  [lengths, s.p.sum(s.p.mul(a, b), [1])]))
    return _root_of_squares(s, apart)
