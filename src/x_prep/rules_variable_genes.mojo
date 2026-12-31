# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HighlyVariableGenes' TABLES IN THE COUNTS IT WAS FITTED ON (lane w1250), answered by x_prep/rule_rows_genes.mojo. A gene's column x_g of
n rows; m = mean x_g (1e-12 where it is 0), v = sum (x_g - mean)^2 / (n - 1):

  seurat_v3     means_ = m, variances_ = v
  cell_ranger   means_ = m, dispersions_ = v / m
  seurat        of exp(x) - 1: means_ = log(1 + m), dispersions_ = log(v / m)
  dispersions_norm_ = (dispersion - a_k) / b_k, k the bin of the gene's mean, which bin is a choice:
      seurat        a_k and b_k the mean and the deviation (n - 1) of the bin's dispersions; a bin of one gene has a_k = 0 and b_k its own
      cell_ranger   a_k the median, b_k the median distance from it over 0.6744898

A gene whose dispersion is no number (a column of zeros) takes 0. Which genes are kept is a choice, and so transform is a selection of
columns (the line `matrix`). NO RULE: the tables of several batches, joined over the batches that chose a gene, and variances_norm_, whose
regression goes through a local fit of every gene.

CARE: once per node, output and set of shapes; the bins are a table of (bins, genes). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_LT
from autograd.function_rule_rows import _least, _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index
from autograd.member_family import MEMBER_FIT_ROWS, MEMBER_FIT_TARGET

comptime _MAD_SCALE = 0.6744897501960817
comptime _FAR = 1e30
#: cell_ranger's edges, the percentiles 10, 15, .., 100
comptime _EDGES = 19


def genes_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """Nothing of the state; False: no rule for these arguments."""
    var x = call.array(MEMBER_FIT_ROWS)
    if x < 0 or call.in_shapes[x].ndim != 2 or call.in_shapes[x].d[0] < 2:
        return False
    # (labels of batches move no table of the whole data, seurat_v3's; every other table is joined over them)
    return call.array(MEMBER_FIT_TARGET) < 0 or call.text("flavor", String("seurat")).startswith("seurat_v3")


def genes_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String(MEMBER_FIT_ROWS))
    var n = s.p.dim(x, 0)
    var flavor = call.text("flavor", String("seurat"))
    var of_x = s.formula(String("exp(x)-1"), [String("x")], [x]) if flavor == "seurat" else x
    var mean = s.mean(of_x, [0])  # (1, d)
    var apart = s.p.sub(of_x, mean)
    var spread = s.p.scale(s.p.sum(s.p.mul(apart, apart), [0]), Float32(1.0 / Float64(n - 1)))
    if flavor.startswith("seurat_v3"):  # ('seurat_v3_paper' chooses otherwise, of the same two tables)
        var made = mean if call.name.endswith(".means_") else spread
        stated_checked(s, made, s.answer)
        return s.p.line(made)
    var middle = s.formula(String("where(eq(m,0),1e-12,m)"), [String("m")], [mean])
    var shown = s.formula(String("log(1+m)"), [String("m")], [middle]) if flavor == "seurat" else middle
    if call.name.endswith(".means_"):
        stated_checked(s, shown, s.answer)
        return s.p.line(shown)
    # a dispersion that is no number stands apart: its answer is that, a constant
    s.loose = True
    var answer = _row(s, s.answer)
    var known = s.hold(s.p.compare(RULE_EQ, answer, answer))
    var ratio = s.p.div(spread, middle)
    var is_one = s.hold(s.formula(String("gt(r,0)"), [String("r")], [ratio])) if flavor == "seurat" else s.p.scale(known, Float32(0))
    var dispersion = ratio
    if flavor == "seurat":
        dispersion = s.formula(String("where(o,log(where(o,r,1)),0)"), [String("o"), String("r")], [is_one, ratio])
    else:
        is_one = s.p.full(s.p.dims(ratio), Float32(1))
    var made = dispersion
    if call.name.endswith(".dispersions_norm_"):
        made = _by_bins(call, s, s.hold(shown), dispersion, is_one, flavor == "seurat")
    var none = s.p.full([1, 1], Float32(0))
    stated_checked(s, s.p.pick(known, made, none), s.p.pick(known, answer, none))
    return s.p.line(s.p.pick(known, made, answer))


def _by_bins(call: RuleCall, mut s: RuleStatement, means: Int, dispersion: Int, is_one: Int, seurat: Bool) raises -> Int:
    var d = s.p.dim(means, 1)
    var bins = call.whole("n_bins", 20) if seurat else _EDGES + 1
    var below: Int  # (edges, d): the edges below each gene's mean
    if seurat:
        # equal steps between the least and the greatest mean, the first edge a thousandth of the range lower
        var least = s.hold(_least(s, means, [1]))
        var most = s.hold(s.p.largest(means, [1]))
        var places = s.p.reshape(_counting(s.p, bins), [bins, 1])
        var edges = s.formula(
            String("L=where(eq(a,b),a-where(eq(a,0),1,abs(a))*0.001,a); H=where(eq(a,b),b+where(eq(a,0),1,abs(a))*0.001,b); ")
            + "L+i*(H-L)/n-where(eq(i,0)*lt(a,b),(b-a)*0.001,0)",
            [String("a"), String("b"), String("i"), String("n")], [least, most, places, s.constant(Float64(bins))])
        below = s.hold(s.p.compare(RULE_LT, edges, means))
    else:
        var ordered = s.hold(s.sorted(means))
        var steps = List[Int]()
        for k in range(_EDGES):  # small-loop(the nineteen percentiles)
            var at = Float64(d - 1) * Float64(10 + 5 * k) / 100.0
            var lo = min(Int(at), d - 1)
            var part = at - Float64(lo)
            var a = s.p.narrow(ordered, 1, lo, 1)
            var b = s.p.narrow(ordered, 1, min(lo + 1, d - 1), 1)
            steps.append(s.p.add(a, s.p.scale(s.p.sub(b, a), Float32(part))))
        below = s.hold(s.p.compare(RULE_LT, s.p.join(steps, 0), means))
    var number = s.p.sum(below, [0])  # (1, d)
    if seurat:
        number = s.formula(String("where(gt(b,0),b-1,0)"), [String("b")], [number])
    number = s.hold(number)
    var rows = s.p.reshape(_counting(s.p, bins), [bins, 1])
    var inside = s.hold(s.p.mul(s.p.compare(RULE_EQ, rows, number), is_one))  # (bins, d)
    var count = s.p.sum(inside, [1])  # (bins, 1)
    var middle: Int
    var width: Int
    if seurat:
        var full = s.hold(s.formula(String("where(gt(c,0),c,1)"), [String("c")], [count]))
        middle = s.p.div(s.p.sum(s.p.mul(inside, dispersion), [1]), full)
        var apart = s.p.mul(inside, s.p.sub(dispersion, middle))
        var squares = s.p.sum(s.p.mul(apart, apart), [1])
        width = s.formula(String("where(gt(c,1)*gt(q,0),sqrt(where(gt(q,0),q,1)/where(gt(c,1),c-1,1)),where(gt(c,1),0,m))"),
                          [String("c"), String("q"), String("m")], [count, squares, middle])
        middle = s.formula(String("where(gt(c,1),m,0)"), [String("c"), String("m")], [count, middle])
    else:
        middle = _median(s, inside, dispersion, count)
        width = s.p.scale(_median(s, inside, s.p.abs(s.p.sub(dispersion, middle)), count), Float32(1.0 / _MAD_SCALE))
    var line = s.p.line(number)
    var a = _row(s, _index(s.p, s.p.line(middle), [line], [d]))
    var b = _row(s, _index(s.p, s.p.line(width), [line], [d]))
    return s.formula(String("where(eq(b,0),0,(v-a)/where(eq(b,0),1,b))"), [String("v"), String("a"), String("b")], [dispersion, a, b])


def _median(mut s: RuleStatement, inside: Int, values: Int, count: Int) raises -> Int:
    """(bins, 1): the median of the values (1, d) or (bins, d) of the genes of each bin, 0 for a bin without one."""
    var table = s.p.pick(inside, values, s.p.full([1, 1], Float32(_FAR)))
    var ordered = s.sorted(table)
    var low = s.hold(s.formula(String("where(gt(c,0),floor((c-1)/2),0)"), [String("c")], [count]))
    var high = s.hold(s.formula(String("where(gt(c,0),floor(c/2),0)"), [String("c")], [count]))
    var both = s.p.scale(s.p.add(s.picked(ordered, low), s.picked(ordered, high)), Float32(0.5))
    return s.formula(String("where(gt(c,0),v,0)"), [String("c"), String("v")], [count, both])
