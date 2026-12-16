# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""SPATIAL_AUTOCORR'S GENES IN THE CALLER'S INDEX BASE, THROUGH THE C FUNCTIONS (2026-12-16; Andrew: "R spatial_autocorr:
fix before 0.9.1. This is a silent correctness risk. An R user requesting gene 1 could inadvertently analyze gene 2 and
receive perfectly plausible results ... Accept one-based gene positions in R. Return one-based gene positions. Preserve
zero-based native internals. Test first, last, invalid and omitted gene selections.").

core/schema/functions/graph.json marks spatial_autocorr's `genes` "positions" in and out: a call given the reserved
"__index_base__" 1 (as R, Julia and MATLAB send on every function call) has 1 taken from each given gene once
(core/function_call.mojo `_arrays_from_base`) and 1 added to each answered gene (capi `_function_add_base`); a call
with no base (Python, C) is unchanged. Each case is ONE mojolearn_function_call through the Mojo adapter's linked
library (tests/native/parity_c_common2.mojo `fn_call`).

THE FIXTURE, every number derived here by hand: four cells on the path graph 0 - 1 - 2 - 3 (a dense 0 / 1
connectivity, unit weights, transformation=False: no row normalisation; S0 = 6), three genes (columns of X):
    gene 1 (column 0) = 1, 2, 3, 4   z = -1.5, -0.5, 0.5, 1.5   sum w z z = 2 * (0.75 - 0.25 + 0.75) = 2.5
                                     sum z^2 = 5                Moran's I = 4 / 6 * 2.5 / 5 = 1/3
    gene 2 (column 1) = 1, 3, 2, 4   z = -1.5, 0.5, -0.5, 1.5   sum w z z = 2 * (-0.75 - 0.25 - 0.75) = -3.5
                                     sum z^2 = 5                Moran's I = 4 / 6 * -3.5 / 5 = -7/15
    gene 3 (column 2) = 4, 1, 1, 4   z = 1.5, -1.5, -1.5, 1.5   sum w z z = 2 * (-2.25 + 2.25 - 2.25) = -4.5
                                     sum z^2 = 9                Moran's I = 4 / 6 * -4.5 / 9 = -1/3
Every gene's statistic differs from its neighbours', so a selection shifted by one answers a different number.

  case 0  base 1, genes = [1] (the first): answered genes [1], I = 1/3 (a shift would give -7/15 or a refusal)
  case 1  base 1, genes = [3] (the last, p): answered genes [3], I = -1/3 (a shift would read past X: refused)
  case 2  base 1, genes = [0]: refused in words ("counted from 1", "item number 1 of genes is 0, below 1")
  case 3  base 1, genes = [4] (p + 1): refused in words ("item number 1 of genes ... is not a column of X (X has 3
          columns)")
  case 4  base 1, genes = [-1]: refused in words ("item number 1 of genes is -1, below 1")
  case 5  base 1, genes omitted: every gene, sorted by I descending: [1, 3, 2], I = 1/3, -1/3, -7/15
  case 6  base 0 (no "__index_base__", Python's and C's call), genes = [0]: answered genes [0], I = 1/3 (unchanged)
  case 7  a selection by name, as the single-cell front-ends make it: adapters.single_cell.name_positions of "g3" over
          (g1, g2, g3) at base 1 answers [3]; those positions given back to spatial_autocorr at base 1 answer genes [3]
          and I = -1/3, and the answered gene names "g3" by indexing the names from 1
  case 8  the category reads stay codes: adapters.single_cell.category_codes of "c2" over (c0, c1, c2) at base 1
          answers [2] (a code is a value, never shifted)

Fail-proof: drop the "positions" mark of the input genes (graph.json:206): case 0 reads column 1 (I = -7/15) and case 1
is refused; drop the output's mark (:223): cases 0, 1, 5 and 7 answer genes one lower; mark category_codes' output:
case 8 answers 3. Light: four cells, three genes; the nine cases run at once, each on its own pthread.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import Kw, ResultArray, f64s
from native.parity_c_common import Block, field_at
from native.parity_c_common2 import fn_call, fn_call_refusal, fn_fields

comptime _CASES = 9
comptime _TOL = 1.0e-5


def _x() -> List[Float32]:
    """X, 4 cells x 3 genes, row-major (module note: the genes are its columns)."""
    var x: List[Float32] = [1, 1, 4, 2, 3, 1, 3, 2, 1, 4, 4, 4]
    return x^


def _path() -> List[Float32]:
    """The path graph 0 - 1 - 2 - 3 as a dense 0 / 1 matrix."""
    var g: List[Float32] = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0]
    return g^


def _kw(base: Int) -> Kw:
    var kw = Kw()
    kw.put_bool(String("transformation"), False)
    kw.put_none(String("corr_method"))
    if base != 0:
        kw.put_int(String("__index_base__"), base)
    return kw^


def _block(genes: List[Int], mut keys: List[String]) -> Block:
    var b = Block()
    var xs: List[Int] = [4, 3]
    b.f32(_x(), xs)
    var gs: List[Int] = [4, 4]
    b.f32(_path(), gs)
    keys.append(String("X"))
    keys.append(String("connectivities"))
    if len(genes) > 0:
        var n: List[Int] = [len(genes)]
        b.i64(genes, n)
        keys.append(String("genes"))
    return b^


def _autocorr(genes: List[Int], base: Int) raises -> List[ResultArray]:
    var keys = List[String]()
    var b = _block(genes, keys)
    return fn_call(String("spatial_autocorr"), _kw(base), keys, b)


def _refusal(genes: List[Int], base: Int) raises -> String:
    var keys = List[String]()
    var b = _block(genes, keys)
    return fn_call_refusal(String("spatial_autocorr"), _kw(base), keys, b)


def _values(fields: List[ResultArray], name: String) raises -> List[Float64]:
    var at = field_at(fields, name)
    require(at >= 0, "spatial_autocorr answered no " + name)
    return f64s(fields[at])


def _expect(fields: List[ResultArray], genes: List[Int], stats: List[Float64], what: String) raises:
    """The answered genes exactly and Moran's I of each to _TOL."""
    var got = _values(fields, String("genes"))
    var got_i = _values(fields, String("I"))
    require(len(got) == len(genes) and len(got_i) == len(genes), what + ": " + String(len(got)) + " genes answered, "
            + String(len(genes)) + " expected")
    for k in range(len(genes)):  # small-loop(at most three genes)
        require(got[k] == Float64(genes[k]), what + ": answered gene " + String(k) + " is " + String(got[k])
                + ", expected " + String(genes[k]))
        require(abs(got_i[k] - stats[k]) <= _TOL, what + ": I of gene " + String(genes[k]) + " is " + String(got_i[k])
                + ", expected " + String(stats[k]))


def _refused(text: String, words: List[String], what: String) raises:
    require(text.byte_length() > 0, what + " was not refused")
    for k in range(len(words)):  # small-loop(a few words)
        require(words[k] in text, what + ": the refusal does not say '" + words[k] + "': " + text)


def _one_case(c: Int, context: Int) raises:  # (a file-scope ThreadBody: checks/native_tests/testsuite_base.mojo)
    comptime third = 1.0 / 3.0
    comptime seven_fifteenths = 7.0 / 15.0
    if c == 0:
        var g: List[Int] = [1]
        var want: List[Int] = [1]
        var s: List[Float64] = [third]
        _expect(_autocorr(g, 1), want, s, String("base 1, the first gene"))
    elif c == 1:
        var g: List[Int] = [3]
        var want: List[Int] = [3]
        var s: List[Float64] = [-third]
        _expect(_autocorr(g, 1), want, s, String("base 1, the last gene"))
    elif c == 2:
        var g: List[Int] = [0]
        var words: List[String] = ["genes", "counted from 1", "item number 1 of genes is 0, below 1"]
        _refused(_refusal(g, 1), words, String("base 1, gene 0"))
    elif c == 3:
        var g: List[Int] = [4]
        var words: List[String] = ["item number 1 of genes", "is not a column of X (X has 3 columns)"]
        _refused(_refusal(g, 1), words, String("base 1, gene p + 1"))
    elif c == 4:
        var g: List[Int] = [-1]
        var words: List[String] = ["genes", "counted from 1", "item number 1 of genes is -1, below 1"]
        _refused(_refusal(g, 1), words, String("base 1, gene -1"))
    elif c == 5:
        var g = List[Int]()
        var want: List[Int] = [1, 3, 2]
        var s: List[Float64] = [third, -third, -seven_fifteenths]
        _expect(_autocorr(g, 1), want, s, String("base 1, genes omitted"))
    elif c == 6:
        var g: List[Int] = [0]
        var want: List[Int] = [0]
        var s: List[Float64] = [third]
        _expect(_autocorr(g, 0), want, s, String("base 0, the first gene"))
    elif c == 7:
        var kw = Kw()
        var index: List[String] = ["g1", "g2", "g3"]
        var names: List[String] = ["g3"]
        kw.put_texts(String("index"), index)
        kw.put_texts(String("names"), names)
        kw.put_int(String("__index_base__"), 1)
        var found = fn_fields(String("adapters.single_cell.name_positions"), kw)
        var at = field_at(found, String("positions"))
        require(at >= 0, "name_positions answered no positions")
        var positions = f64s(found[at])
        require(len(positions) == 1 and positions[0] == 3.0, "name_positions of g3 at base 1 is not [3]")
        var g: List[Int] = [Int(positions[0])]
        var want: List[Int] = [3]
        var s: List[Float64] = [-third]
        var fields = _autocorr(g, 1)
        _expect(fields, want, s, String("base 1, gene g3 found by name"))
        var answered = Int(_values(fields, String("genes"))[0])
        require(index[answered - 1] == "g3", "the answered gene, indexed from 1, names " + index[answered - 1])
    else:
        var kw = Kw()
        var index: List[String] = ["c0", "c1", "c2"]
        var names: List[String] = ["c2"]
        kw.put_texts(String("index"), index)
        kw.put_texts(String("names"), names)
        kw.put_int(String("__index_base__"), 1)
        var found = fn_fields(String("adapters.single_cell.category_codes"), kw)
        var at = field_at(found, String("codes"))
        require(at >= 0, "category_codes answered no codes")
        var codes = f64s(found[at])
        require(len(codes) == 1 and codes[0] == 2.0, "category_codes of c2 at base 1 is not [2] (a code is a value)")


def test_spatial_autocorr_genes_in_the_callers_base() raises:
    check_cases_threads(String("spatial_autocorr genes base cases"), _CASES, _one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
