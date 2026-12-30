# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MARKER GENES AS THEIR OWN FORMULA (lane w1106e, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T4; beside the function since
lane w1110d, answered by x_prep/rule_rows_utils.mojo), over autograd/function_rule_state.mojo.

  rank_genes_groups       scores, p-values and fold changes of the t-tests against the rest, each at the gene its row names; a p-value
                          moves with Welch's degrees of freedom too

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_parts import STUDIES_FIRST
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _counting, _index, _spread

comptime MARKER_GENES = STUDIES_FIRST + 2

comptime _MOST_VALUES = 67108864


def markers_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    return MARKER_GENES if name == "rank_genes_groups" else -1


def markers_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if name != "rank_genes_groups":
        return String("")
    return String(". Its rule serves the scores, the p-values and the fold changes of method 't-test' and 't-test_overestim_var' against "
                  + "'rest', in a dense X; the ranks of 'wilcoxon' are constant between two values")


def markers_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other outputs of the call its statement reads, and their extents: the groups and the genes of the rows."""
    if call.out_shape.ndim == 2:
        outputs = [STATED_WHOLE, STATED_WHOLE + 1]
        dims.append([call.out_shape.d[0]])
        dims.append(call.out_shape.dims())


def markers_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    var x = s.arg(String("X"))
    var labels = s.arg(String("groupby"))
    var method = call.text("method", String("t-test"))
    if (call.complex or x < 0 or labels < 0 or s.p.rank(x) != 2 or len(s.others) != 2
            or (method != "t-test" and method != "t-test_overestim_var")
            or call.text("reference", String("rest")) != "rest" or (call.at("reference") >= 0 and not call.is_text("reference"))):
        return -1
    if call.output != 2 and call.output != 3 and call.output != 5:
        return -1  # (the corrected p-values are an order's: the p-values themselves have the rule)
    var n = s.p.dim(x, 0)
    var genes = s.p.dim(x, 1)
    var rows = call.out_shape.d[0]
    var shown = call.out_shape.d[1]
    if s.p.shapes[labels].count() != n or rows * max(n, genes) > _MOST_VALUES:
        return -1
    var mine = s.hold(s.p.compare(RULE_EQ, s.p.reshape(s.others[0], [rows, 1]), s.p.reshape(labels, [1, n])))
    var rest = s.p.sub(s.p.full([rows, n], Float32(1)), mine)
    # (a score is of differences alone: each gene less its mean, held, so that the squares keep their digits)
    var table = x if call.output == 5 else s.p.sub(x, s.hold(s.mean(x, [0])))
    var squares = s.p.mul(table, table)
    var sizes = List[Int]()
    var means = List[Int]()
    var spreads = List[Int]()
    for side in range(2):  # small-loop(the group, then the rest)
        var member = mine if side == 0 else rest
        var size = s.p.sum(member, [1])
        var mean = s.p.div(s.p.matmul(member, table), size)
        var second = s.p.div(s.p.matmul(member, squares), size)
        sizes.append(size)
        means.append(mean)
        spreads.append(s.formula(String("(q-m*m)*n/(n-1)"), [String("q"), String("m"), String("n")], [second, mean, size]))
    var line = _spread(s.p, s.p.reshape(_counting(s.p, rows), [rows, 1]), [rows, shown])
    var places = s.p.reshape(s.others[1], [rows, shown])
    if call.output == 5:
        var fold = s.formula(String("1.4426950408889634*log((expm1(a)+1e-9)/(expm1(b)+1e-9))"), [String("a"), String("b")], means)
        return _index(s.p, fold, [line, places], [rows, shown])
    var others = sizes[0] if method == "t-test_overestim_var" else sizes[1]
    var names: List[String] = [String("a"), String("b"), String("v"), String("w"), String("n"), String("k")]
    var values: List[Int] = [means[0], means[1], spreads[0], spreads[1], sizes[0], others]
    # (a gene that varies in neither has the score 0, and one of its values moved a little gives it a score of about 1: a jump)
    var still = s.formula(String("le(v/n+w/k,1e-6*(a*a/n+b*b/k))"), names, values)
    s.refuse(_index(s.p, still, [line, places], [rows, shown]),
             String("a gene shown has one value in the group and one in the rest (to float32's digits), where its score jumps"))
    var score = s.formula(String("Q=v/n+w/k; where(gt(Q,0),(a-b)/sqrt(where(gt(Q,0),Q,1)),0)"), names, values)
    var shown_score = _index(s.p, score, [line, places], [rows, shown])
    if call.output == 2:
        return shown_score
    # Welch's degrees of freedom, 1 for a gene that varies in neither
    var freedom = s.formula(String("A=v/n; B=w/k; D=A*A/(n-1)+B*B/(k-1); where(gt(D,0),(A+B)*(A+B)/where(gt(D,0),D,1),1)"), names, values)
    return _two_sided(s, s.p.reshape(s.answer, [rows, shown]), shown_score, _index(s.p, freedom, [line, places], [rows, shown]))


def _two_sided(mut s: RuleStatement, known: Int, t: Int, freedom: Int) raises -> Int:
    """The p-value `known` = 2 P(T > |t|) of Student's law, moving with t (its density) and with the degrees of freedom d: under the
    integral, d/dd of the density f is f times the derivative of its logarithm, h(u) = (digamma((d + 1) / 2) - digamma(d / 2) - 1 / d
    - log(1 + u^2 / d) + (d + 1) u^2 / (d (d + u^2))) / 2, integrated from |t| on by the trapezoid rule after the substitution
    u = |t| + exp(pi / 2 sinh(z)), 65 places of z from -3.2 to 3.2: exact to float32's digits for a tail that falls."""
    var shape = s.p.dims(known)
    var from_t = s.hold(s.p.reshape(t, [s.p.shapes[t].count(), 1]))
    var d = s.hold(s.p.reshape(freedom, [s.p.shapes[t].count(), 1]))
    var place = s.p.reshape(_counting(s.p, 65), [1, 65])
    var density = s.formula(String("t.pdf(t,d)"), [String("t"), String("d")], [from_t, d])
    var names: List[String] = [String("i"), String("t"), String("d"), String("f")]
    var text = String("Z=0.1*(i-32); E=exp(Z); H=0.5*(E-1/E); C=0.5*(E+1/E); G=exp(1.5707963267948966*H); T=abs(t); U=T+G; R=U*U/d; ")
    text += "L=log1p(R); F=f*exp(0.5*(d+1)*(log1p(T*T/d)-L)); "
    text += "0.1*1.5707963267948966*C*G*F*0.5*(digamma(0.5*(d+1))-digamma(0.5*d)-1/d-L+(d+1)*R/(d*(1+R)))"
    var parts = s.formula(text, names, [place, from_t, d, density])
    var by_freedom = s.p.reshape(s.p.scale(s.p.sum(parts, [1]), Float32(2)), shape)
    var by_t = s.p.reshape(s.formula(String("-2*f*sign(t)"), [String("f"), String("t")], [density, from_t]), shape)
    return s.along(s.along(known, t, by_t), freedom, by_freedom)
