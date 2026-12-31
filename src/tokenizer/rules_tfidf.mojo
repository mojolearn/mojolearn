# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TfidfTransformer's WEIGHTS IN THE COUNTS (lane w1250), answered by x_prep/rule_rows_genes.mojo. Of a dense X of counts, the answer's
output 2 (data), an entry each in the places outputs 0 and 1 (indptr, indices) name:

  w = t idf_c / |row|       t = x, or 1 + log x with sublinear_tf; |row| the norm of the row's t idf (l2, l1, or 1 without one)

idf_c = log((1 + n) / (1 + df_c)) + 1, or log(n / df_c) + 1 without smooth_idf, counts the rows that hold the term: constant while no
count reaches 0. transform reads idf_; fit_transform counts X itself. A count of 0 is stored in neither matrix, and takes 0.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _index
from autograd.rule_sparse import sparse_lines


def tfidf_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The places of the answer's entries, and idf_ of a fitted transformer; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 1 or call.out_shape.d[0] < 1:
        return False
    names.append(String("#@output 0"))
    dims.append([call.in_shapes[x].d[0] + 1])
    names.append(String("#@output 1"))
    dims.append([call.out_shape.d[0]])
    if call.truth("use_idf", True) and not call.name.endswith(".fit_transform"):
        names.append(String("idf_"))
        dims.append([1, call.in_shapes[x].d[1]])
    return True


def tfidf_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var n = s.p.dim(x, 0)
    var count = call.out_shape.d[0]
    var weighed = x
    if call.truth("sublinear_tf", False):
        weighed = s.formula(String("where(eq(x,0),0,1+log(where(eq(x,0),1,x)))"), [String("x")], [x])
    if call.truth("use_idf", True):
        var idf: Int
        if len(s.others) > 2:
            idf = s.others[2]
        else:
            var held = s.hold(s.p.sum(s.p.compare(RULE_NE, x, s.p.full([1, 1], Float32(0))), [0]))
            var extra = 1.0 if call.truth("smooth_idf", True) else 0.0
            idf = s.hold(s.formula(String("log((n+e)/where(gt(c+e,0),c+e,1))+1"), [String("n"), String("e"), String("c")],
                                   [s.constant(Float64(n)), s.constant(extra), held]))
        weighed = s.p.mul(weighed, idf)
    # (None divides by nothing: the setting is there and is no text)
    var norm = String("none") if call.named("norm") and not call.is_text("norm") else call.text("norm", String("l2"))
    if norm == "l2":
        weighed = s.p.div(weighed, s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),1)"), [String("q")],
                                             [s.p.sum(s.p.mul(weighed, weighed), [1])]))
    elif norm == "l1":
        weighed = s.p.div(weighed, s.formula(String("where(gt(q,0),q,1)"), [String("q")], [s.p.sum(s.p.abs(weighed), [1])]))
    var rows = s.hold(sparse_lines(s, s.others[0], count))
    var made = _index(s.p, weighed, [rows, s.others[1]], [count])
    stated_checked(s, made, s.answer)
    return made
