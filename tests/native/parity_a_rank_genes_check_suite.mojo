# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""rank_genes_groups at the public boundary (lane checks-a, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). From the old test python_capi/tests/
test_parity_rank_genes_groups.py (archive/python-tests-disaster-20261209; from e8b04101e1^
bindings/mojolearn/tests/test_rank_genes_groups.py): the rows the parity audit marked MISSING. The statistics against
Scanpy's formulas are checks/native_tests/x_prep_markers_check.mojo's; here every expectation is, as in the old test,
an invariant (an order, equal results of two routes, a refusal) or a literal worked by hand.

The call is the public function "rank_genes_groups" (core/schema/functions/prep.json; x_prep/prep_fn_entry.mojo
operation 7) through mojo_api/functions.mojo. Input: a fixed cells x genes matrix (no generator; `_x`): cell i, gene
j holds log1p(((i * 7 + j * 3) % 5) + 2 [gene j of cell i's group]), so each group has its own marker genes.

    0  layout: groups [0, 1, 2]; names / scores / pvals / pvals_adj / logfoldchanges are (3, 7); each names row
       lists every gene once, by score descending, a tie to the lower gene; reference=1 gives groups [0, 2], (2, 7)
    1  method=None (the default) gives the t-test's values, bit for bit
    2  text labels: groups in sorted order ('b', 'c', 'a' per cell -> ['a', 'b', 'c'])
    3  refusals (ValueError): method 'logistic', corr_method 'holm', reference 7, a short groupby, one label;
       a one-cell group: "fewer than two cells"; outside the tested groups it only joins the rest (groups [0, 1]
       answers groups [0, 1]); groups [0] with that cell as reference refused "fewer than two cells"
    4  t-test_overestim_var: equal two groups give the t-test's values; with groups of 6 / 14 / 20 cells the smallest
       group's |score| is no larger than the t-test's, gene by gene
    5  logreg: scores are LogisticRegression(C=0.5)'s coef_ rows gathered by names (names sorted by coef); groups
       [0, 1, 2]
    6  logreg with groups [1, 3], rankby_abs, n_genes 4: names are the first four of the logreg of the tested cells
       alone (rankby_abs), groups [1]
    7  logreg rows follow the given groups order (duplicates dropped): [3, 0, 1, 3] gives rows [3, 0, 1] of
       [0, 1, 3]; a tested one-cell group refused "fewer than two cells", an untested one admitted
    8  n_genes and groups select rows of the full result (t-test and wilcoxon): n_genes 3, groups [3, 1] are rows
       [3, 1], first 3 columns; groups [3, 2, 1, 0, 3] rows [3, 2, 1, 0]; n_genes 100 the full result; reference 0
       with groups [0, 2] gives groups [2]
    9  rankby_abs orders by |score| and keeps the signed scores (the same score per gene as without it)
    10 parameter refusals: n_genes 0 and 2.5 ("n_genes"), groups [7] ("not a group"), groups 'some' ("groups must
       be"), reference 0 with groups [0] ("no group")
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import has, expect_words, expect_none, call, call_refusal
from mojo_api.member import named_text, named_int, named_float, named_bool, named_array
from mojo_api.functions import FunctionArray, FunctionOutputs
from mojo_api.estimators_generated import LogisticRegression
from mojo_api.values import SchemaValue
from checks.libm_ref import log1p

comptime PARITY_RANK_CASES = 11
comptime _PATH = "rank_genes_groups"


def _x(n: Int, d: Int, k: Int) -> List[Float32]:
    var x = List[Float32](length=n * d, fill=0.0)
    for i in range(n):  # small-loop(fixture cells)
        for j in range(d):  # small-loop(fixture genes)
            var v = Float64((i * 7 + j * 3) % 5)
            if j % k == i % k:
                v += 2.0
            x[i * d + j] = Float32(log1p(v))
    return x^


def _g(n: Int, k: Int) -> List[Float64]:
    var g = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture cells)
        g[i] = Float64(i % k)
    return g^


def _arrays(x: List[Float32], n: Int, d: Int, g: List[Float64]) raises -> List[FunctionArray]:
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), n, d))
    arrays.append(FunctionArray.f64(g.copy(), len(g), 0))
    return arrays^


def _akeys() -> List[String]:
    var k: List[String] = ["X", "groupby"]
    return k^


def _run(x: List[Float32], n: Int, d: Int, g: List[Float64], keys: List[String],
         values: List[SchemaValue]) raises -> FunctionOutputs:
    return call(String(_PATH), keys, values, _akeys(), _arrays(x, n, d, g))


def _refused(x: List[Float32], n: Int, d: Int, g: List[Float64], keys: List[String],
             values: List[SchemaValue]) raises -> String:
    return call_refusal(String(_PATH), keys, values, _akeys(), _arrays(x, n, d, g))


def _kv(key: String, var value: SchemaValue) -> Tuple[List[String], List[SchemaValue]]:
    var keys: List[String] = [key]
    var values = List[SchemaValue]()
    values.append(value^)
    return (keys^, values^)


def _shape(outs: FunctionOutputs, name: String) raises -> Tuple[Int, Int]:
    var k = outs.index(name)
    if k < 0:
        raise Error("rank_genes_groups answered no '" + name + "'")
    return (outs.rows[k], outs.cols[k])


def _stat_keys() -> List[String]:
    var keys: List[String] = ["names", "scores", "pvals", "pvals_adj", "logfoldchanges"]
    return keys^


def _same(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a small output)
        if a[i] != b[i] and not (a[i] != a[i] and b[i] != b[i]):
            return False
    return True


def _rows_of(values: List[Float64], cols: Int, rows: List[Int], take: Int) -> List[Float64]:
    """Rows `rows` of a row-major block, their first `take` columns."""
    var out = List[Float64]()
    for r in range(len(rows)):  # small-loop(the picked rows)
        for c in range(take):  # small-loop(the kept columns)
            out.append(values[rows[r] * cols + c])
    return out^


def _sorted_rows(names: List[Float64], scores: List[Float64], rows: Int, cols: Int, absolute: Bool) -> Bool:
    """Each names row lists every gene once; its scores (given in names order) run descending (|score| when
    `absolute`), a tie to the lower gene index."""
    for r in range(rows):  # small-loop(result rows)
        var seen = List[Bool](length=cols, fill=False)
        for c in range(cols):  # small-loop(genes)
            var gene = Int(names[r * cols + c])
            if gene < 0 or gene >= cols or seen[gene]:
                return False
            seen[gene] = True
            if c > 0:
                var a = scores[r * cols + c - 1]
                var b = scores[r * cols + c]
                if absolute:
                    a = abs(a)
                    b = abs(b)
                if a < b:
                    return False
                if a == b and Int(names[r * cols + c - 1]) > gene:
                    return False
    return True


def _by_gene(outs: FunctionOutputs, key: String, rows: Int, cols: Int) raises -> List[Float64]:
    """A block back in gene order (rows are sorted by score, `names` beside): indexing only."""
    var names = outs.get("names")
    var values = outs.get(key)
    var back = List[Float64](length=rows * cols, fill=0.0)
    for r in range(rows):  # small-loop(result rows)
        for c in range(cols):  # small-loop(genes)
            back[r * cols + Int(names[r * cols + c])] = values[r * cols + c]
    return back^


def _no_keys() -> List[String]:
    return List[String]()


def _no_values() -> List[SchemaValue]:
    return List[SchemaValue]()


def _ints(values: List[Int]) -> SchemaValue:
    var as_f64 = List[Float64]()
    for i in range(len(values)):  # small-loop(a few labels)
        as_f64.append(Float64(values[i]))
    return named_array(as_f64, 0)


def _layout() raises:
    var x = _x(24, 7, 3)
    var g = _g(24, 3)
    var res = _run(x, 24, 7, g, _no_keys(), _no_values())
    var groups = res.get("groups")
    require(len(groups) == 3 and groups[0] == 0.0 and groups[1] == 1.0 and groups[2] == 2.0, "groups is not [0, 1, 2]")
    var keys = _stat_keys()
    for k in range(len(keys)):  # small-loop(the five blocks)
        var s = _shape(res, keys[k])
        require(s[0] == 3 and s[1] == 7, keys[k] + " is not (3, 7)")
    require(_sorted_rows(res.get("names"), res.get("scores"), 3, 7, False), "names rows are not by score descending")
    var kv = _kv("reference", named_int(1))
    var against = _run(x, 24, 7, g, kv[0], kv[1])
    var rg = against.get("groups")
    require(len(rg) == 2 and rg[0] == 0.0 and rg[1] == 2.0, "reference=1 groups are not [0, 2]")
    var rs = _shape(against, "scores")
    require(rs[0] == 2 and rs[1] == 7, "reference=1 scores are not (2, 7)")


def _default_t_test() raises:
    var x = _x(24, 7, 3)
    var g = _g(24, 3)
    var plain = _run(x, 24, 7, g, _no_keys(), _no_values())
    var kv = _kv("method", named_text("t-test"))
    var tt = _run(x, 24, 7, g, kv[0], kv[1])
    var keys = _stat_keys()
    for k in range(len(keys)):  # small-loop(the five blocks)
        require(_same(plain.get(keys[k]), tt.get(keys[k])), "method=None differs from 't-test' in " + keys[k])


def _text_labels() raises:
    var x = _x(24, 7, 3)
    var words: List[String] = ["b", "c", "a"]
    var labels = List[String]()
    for i in range(24):  # small-loop(fixture cells)
        labels.append(words[i % 3])
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 24, 7))
    arrays.append(FunctionArray.text(labels))
    var res = call(String(_PATH), _no_keys(), _no_values(), _akeys(), arrays)
    var groups = res.text("groups")
    require(len(groups) == 3 and groups[0] == "a" and groups[1] == "b" and groups[2] == "c",
            "text labels: groups are not ['a', 'b', 'c']")


def _refusals() raises:
    var x = _x(24, 7, 3)
    var g = _g(24, 3)
    var m = _kv("method", named_text("logistic"))
    # the core's words, which the function conformance pins (core/schema/functions/prep.json enum texts;
    # capi/tests/function_conformance_parity_markers.json); the old door said "must be one of"
    expect_words(_refused(x, 24, 7, g, m[0], m[1]), "method must be 'wilcoxon' or 't-test'", "method='logistic'")
    var c = _kv("corr_method", named_text("holm"))
    expect_words(_refused(x, 24, 7, g, c[0], c[1]), "corr_method must be 'benjamini-hochberg' or 'bonferroni'",
                 "corr_method='holm'")
    var r = _kv("reference", named_int(7))
    expect_words(_refused(x, 24, 7, g, r[0], r[1]), "ValueError", "reference=7")
    var short = g.copy()
    _ = short.pop()
    var arrays = List[FunctionArray]()
    arrays.append(FunctionArray.f32(x.copy(), 24, 7))
    arrays.append(FunctionArray.f64(short^, 23, 0))
    expect_words(call_refusal(String(_PATH), _no_keys(), _no_values(), _akeys(), arrays), "ValueError",
                 "a groupby one cell short")
    var one = List[Float64](length=24, fill=0.0)
    expect_words(_refused(x, 24, 7, one, _no_keys(), _no_values()), "ValueError", "one label")
    var lone = g.copy()
    lone[0] = 9.0
    expect_words(_refused(x, 24, 7, lone, _no_keys(), _no_values()), "fewer than two cells", "a one-cell group")
    var tested: List[Int] = [0, 1]
    var sub = _kv("groups", _ints(tested))
    var res = _run(x, 24, 7, lone, sub[0], sub[1])
    var groups = res.get("groups")
    require(len(groups) == 2 and groups[0] == 0.0 and groups[1] == 1.0,
            "a one-cell group outside the tested groups is not only joined to the rest")
    var only: List[Int] = [0]
    var keys: List[String] = ["groups", "reference"]
    var values = List[SchemaValue]()
    values.append(_ints(only))
    values.append(named_int(9))
    expect_words(_refused(x, 24, 7, lone, keys, values), "fewer than two cells", "a one-cell reference")


def _overestim() raises:
    var n = 40
    var d = 6
    var x = List[Float32](length=n * d, fill=0.0)
    for i in range(n):  # small-loop(fixture cells)
        for j in range(d):  # small-loop(fixture genes)
            x[i * d + j] = Float32(Float64((i * 13 + j * 7 + (i * j) % 3) % 17) / 5.0)
    var even = List[Float64](length=n, fill=0.0)
    for i in range(20, n):  # small-loop(fixture cells)
        even[i] = 1.0
    var t = _kv("method", named_text("t-test"))
    var o = _kv("method", named_text("t-test_overestim_var"))
    var a = _run(x, n, d, even, t[0], t[1])
    var b = _run(x, n, d, even, o[0], o[1])
    var keys: List[String] = ["scores", "pvals", "pvals_adj", "logfoldchanges"]
    for k in range(len(keys)):  # small-loop(the blocks)
        require(_same(_by_gene(a, keys[k], 2, d), _by_gene(b, keys[k], 2, d)),
                "t-test_overestim_var differs from t-test on equal groups in " + keys[k])
    var uneven = List[Float64](length=n, fill=0.0)
    for i in range(n):  # small-loop(fixture cells)
        uneven[i] = 0.0 if i < 6 else (1.0 if i < 20 else 2.0)
    var st = _by_gene(_run(x, n, d, uneven, t[0], t[1]), "scores", 3, d)
    var so = _by_gene(_run(x, n, d, uneven, o[0], o[1]), "scores", 3, d)
    for gene in range(d):  # small-loop(genes)
        require(abs(so[gene]) <= abs(st[gene]) + 1e-6, "the smallest group's |score| grew for gene " + String(gene))


def _coef_rows(x: List[Float32], n: Int, d: Int, g: List[Float64], c: Float64) raises -> List[Float64]:
    """LogisticRegression(C=c) fitted directly: its coef_ rows (float32 widened)."""
    var codes = List[Int32](length=n, fill=0)
    var k = 0
    for i in range(n):  # small-loop(fixture cells)
        codes[i] = Int32(g[i])
        k = max(k, Int(g[i]) + 1)
    var model = LogisticRegression(C=c)
    model.fit(x, codes, n, d, k)
    var coef = model.coef_()
    var out = List[Float64](capacity=len(coef))
    for i in range(len(coef)):  # small-loop(coefficients)
        out.append(Float64(coef[i]))
    return out^


def _logreg_coef() raises:
    var x = _x(24, 7, 3)
    var g = _g(24, 3)
    var lr = LogisticRegression(C=0.5)
    var keys: List[String] = ["method", "estimator"]
    var values = List[SchemaValue]()
    values.append(named_text("logreg"))
    values.append(lr.member.estimator_value())
    var res = _run(x, 24, 7, g, keys, values)
    # the estimator's state lives through the call that names its handle: Mojo frees a local at its last named use
    # (AGENTS.md part 6), which was estimator_value() (box run 0090, rank_genes row 5: "estimator must be a
    # LogisticRegression (got a )", the freed handle resolving to no class)
    _ = lr.member.handle
    var coef = _coef_rows(x, 24, 7, g, 0.5)
    var names = res.get("names")
    var scores = res.get("scores")
    require(len(names) == 21 and len(coef) == 21, "logreg names are not (3, 7)")
    for r in range(3):  # small-loop(result rows)
        for c in range(7):  # small-loop(genes)
            var gene = Int(names[r * 7 + c])
            require(Float64(Float32(scores[r * 7 + c])) == coef[r * 7 + gene],
                    "logreg score row " + String(r) + " is not coef_ gathered by names")
    require(_sorted_rows(names, scores, 3, 7, False), "logreg names are not by coef descending")
    var groups = res.get("groups")
    require(len(groups) == 3 and groups[2] == 2.0, "logreg groups are not [0, 1, 2]")


def _logreg_subset() raises:
    var x = _x(32, 7, 4)
    var g = _g(32, 4)
    var tested: List[Int] = [1, 3]
    var keys: List[String] = ["method", "groups", "rankby_abs", "n_genes"]
    var values = List[SchemaValue]()
    values.append(named_text("logreg"))
    values.append(_ints(tested))
    values.append(named_bool(True))
    values.append(named_int(4))
    var sub = _run(x, 32, 7, g, keys, values)
    # the tested cells alone (rows of groups 1 and 3, in order)
    var kx = List[Float32]()
    var kg = List[Float64]()
    for i in range(32):  # small-loop(fixture cells)
        if i % 4 == 1 or i % 4 == 3:
            for j in range(7):  # small-loop(genes)
                kx.append(x[i * 7 + j])
            kg.append(g[i])
    var keys2: List[String] = ["method", "rankby_abs"]
    var values2 = List[SchemaValue]()
    values2.append(named_text("logreg"))
    values2.append(named_bool(True))
    var full = _run(kx, len(kg), 7, kg, keys2, values2)
    var sub_names = sub.get("names")
    var full_names = full.get("names")
    require(len(sub_names) == 4, "logreg n_genes=4 answers " + String(len(sub_names)) + " names")
    for c in range(4):  # small-loop(the kept genes)
        require(sub_names[c] == full_names[c], "logreg on groups [1, 3] is not the logreg of the tested cells")
    var groups = sub.get("groups")
    require(len(groups) == 1 and groups[0] == 1.0, "logreg groups [1, 3] answers groups other than [1]")


def _logreg_order() raises:
    var x = _x(32, 7, 4)
    var g = _g(32, 4)
    var ordered_groups: List[Int] = [0, 1, 3]
    var given_groups: List[Int] = [3, 0, 1, 3]
    var keys: List[String] = ["method", "groups"]
    var v1 = List[SchemaValue]()
    v1.append(named_text("logreg"))
    v1.append(_ints(ordered_groups))
    var v2 = List[SchemaValue]()
    v2.append(named_text("logreg"))
    v2.append(_ints(given_groups))
    var ordered = _run(x, 32, 7, g, keys, v1)
    var given = _run(x, 32, 7, g, keys, v2)
    var gg = given.get("groups")
    require(len(gg) == 3 and gg[0] == 3.0 and gg[1] == 0.0 and gg[2] == 1.0, "logreg groups are not [3, 0, 1]")
    var pick: List[Int] = [2, 0, 1]
    var names: List[String] = ["names", "scores"]
    for k in range(2):  # small-loop(the two blocks)
        require(_same(given.get(names[k]), _rows_of(ordered.get(names[k]), 7, pick, 7)),
                "logreg rows do not follow the given groups order in " + names[k])
    var g1 = g.copy()
    g1[0] = 5.0
    var fine: List[Int] = [1, 2]
    var v3 = List[SchemaValue]()
    v3.append(named_text("logreg"))
    v3.append(_ints(fine))
    _ = _run(x, 32, 7, g1, keys, v3)
    var lone: List[Int] = [1, 5]
    var v4 = List[SchemaValue]()
    v4.append(named_text("logreg"))
    v4.append(_ints(lone))
    expect_words(_refused(x, 32, 7, g1, keys, v4), "fewer than two cells", "logreg with a tested one-cell group")


def _select_rows_for(method: String) raises:
    var x = _x(32, 9, 4)
    var g = _g(32, 4)
    var m = _kv("method", named_text(method))
    var full = _run(x, 32, 9, g, m[0], m[1])
    var picked: List[Int] = [3, 1]
    var keys: List[String] = ["method", "n_genes", "groups"]
    var values = List[SchemaValue]()
    values.append(named_text(method))
    values.append(named_int(3))
    values.append(_ints(picked))
    var part = _run(x, 32, 9, g, keys, values)
    var pg = part.get("groups")
    require(len(pg) == 2 and pg[0] == 3.0 and pg[1] == 1.0, method + ": groups [3, 1] answer other groups")
    var stats = _stat_keys()
    for k in range(len(stats)):  # small-loop(the five blocks)
        require(_same(part.get(stats[k]), _rows_of(full.get(stats[k]), 9, picked, 3)),
                method + ": n_genes 3, groups [3, 1] are not rows [3, 1] of the full " + stats[k])
    var again: List[Int] = [3, 2, 1, 0, 3]
    var order: List[Int] = [3, 2, 1, 0]
    var k2: List[String] = ["method", "groups"]
    var v2 = List[SchemaValue]()
    v2.append(named_text(method))
    v2.append(_ints(again))
    var same = _run(x, 32, 9, g, k2, v2)
    for k in range(len(stats)):  # small-loop(the five blocks)
        require(_same(same.get(stats[k]), _rows_of(full.get(stats[k]), 9, order, 9)),
                method + ": groups [3, 2, 1, 0, 3] are not rows [3, 2, 1, 0] in " + stats[k])
    var k3: List[String] = ["method", "n_genes"]
    var v3 = List[SchemaValue]()
    v3.append(named_text(method))
    v3.append(named_int(100))
    require(_same(_run(x, 32, 9, g, k3, v3).get("scores"), full.get("scores")), method + ": n_genes 100 is not the full")
    var refs: List[Int] = [0, 2]
    var k4: List[String] = ["method", "reference", "groups"]
    var v4 = List[SchemaValue]()
    v4.append(named_text(method))
    v4.append(named_int(0))
    v4.append(_ints(refs))
    var rg = _run(x, 32, 9, g, k4, v4).get("groups")
    require(len(rg) == 1 and rg[0] == 2.0, method + ": reference 0 with groups [0, 2] answers groups other than [2]")


def _select_rows() raises:
    _select_rows_for(String("t-test"))
    _select_rows_for(String("wilcoxon"))


def _rankby_abs() raises:
    var x = _x(24, 9, 3)
    var g = _g(24, 3)
    var plain = _run(x, 24, 9, g, _no_keys(), _no_values())
    var kv = _kv("rankby_abs", named_bool(True))
    var res = _run(x, 24, 9, g, kv[0], kv[1])
    require(_sorted_rows(res.get("names"), res.get("scores"), 3, 9, True), "rankby_abs rows are not by |score|")
    require(_same(_by_gene(res, "scores", 3, 9), _by_gene(plain, "scores", 3, 9)), "rankby_abs changed the scores")


def _parameter_refusals() raises:
    var x = _x(24, 7, 3)
    var g = _g(24, 3)
    var a = _kv("n_genes", named_int(0))
    expect_words(_refused(x, 24, 7, g, a[0], a[1]), "n_genes", "n_genes=0")
    var b = _kv("n_genes", named_float(2.5))
    expect_words(_refused(x, 24, 7, g, b[0], b[1]), "n_genes", "n_genes=2.5")
    var seven: List[Int] = [7]
    var c = _kv("groups", _ints(seven))
    expect_words(_refused(x, 24, 7, g, c[0], c[1]), "not a group", "groups=[7]")
    var d = _kv("groups", named_text("some"))
    # a text other than 'all' names one label, which is no group here: the core's words (x_prep/prep_fn_entry.mojo
    # :696, pinned by the function conformance), as for groups=[7] above; the old door said "groups must be"
    expect_words(_refused(x, 24, 7, g, d[0], d[1]), "not a group", "groups='some'")
    var zero: List[Int] = [0]
    var keys: List[String] = ["reference", "groups"]
    var values = List[SchemaValue]()
    values.append(named_int(0))
    values.append(_ints(zero))
    expect_words(_refused(x, 24, 7, g, keys, values), "no group", "reference 0 with groups [0]")


def rank_case(unit: Int) raises:
    if unit == 0:
        _layout()
    elif unit == 1:
        _default_t_test()
    elif unit == 2:
        _text_labels()
    elif unit == 3:
        _refusals()
    elif unit == 4:
        _overestim()
    elif unit == 5:
        _logreg_coef()
    elif unit == 6:
        _logreg_subset()
    elif unit == 7:
        _logreg_order()
    elif unit == 8:
        _select_rows()
    elif unit == 9:
        _rankby_abs()
    else:
        _parameter_refusals()


def run_checks() raises:
    check_cases_serial("parity_a rank_genes_groups", PARITY_RANK_CASES, rank_case)


def test_rank_genes_groups() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
