# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""POSITIONS IN THE CALLER'S INDEX BASE: THE AUDIT'S FIXES, THROUGH THE C FUNCTIONS (w408a, 2026-12-16).

Two marks the audit of the gene and position work added, each driven the way a 1-based language (R, Julia, MATLAB)
reaches it: a function call or a construction given the reserved "__index_base__" 1.

REFINE'S CANDIDATES (core/schema/functions/ann.json: "positions" and "positions_none"). The ANN searches answer their
row ids in the caller's base, so refine takes them in it: 1 taken off each given id once (core/function_call.mojo
`_arrays_from_base`), -1 (a pad) kept and skipped, and 1 added to the answered indices. Fixture, by hand: dataset rows
[0], [10], [20], [30]; one query [11]; k = 2.
  case 0  base 1, candidates [2, 3, -1] (rows 1 and 2 counted from 1, a pad): squared distances (11 - 10)^2 = 1 and
          (11 - 20)^2 = 81, so indices [2, 3] and distances [1, 81]. Read 0-based (the mark dropped) they would be rows
          2 and 3, distances 81 and 361, indices [3, 4]
  case 1  base 1, candidates [0, 2]: refused in words ("item number 1 of candidates is 0, below 1", "-1 is no
          position")
  case 2  base 0 (Python's and C's call), candidates [1, 2, -1]: indices [1, 2], distances [1, 81] (unchanged)

GBDT'S INTERACTION_CONSTRAINTS (core/schema/gbdt.json: "positions" and "positions_text"; the orchestrator's decision):
the array form holds feature positions and follows the base; XGBoost's text form counts from 0 by its format, so a
1-based caller's text is refused in words, never read either way (capi `_position_value_from_base`).
  case 3  base 1, the text "[[0, 1], [2, 3]]": refused ("the text form counts features from 0", "counted from 1")
  case 4  base 0, the same text: made (the text form stays Python's and C's)
  case 5  base 1, the array [[1, 2], [3, 4]]: made, and get_params answers [1, 2, 3, 4] (taken from 1 once, given back
          from 1 once: the state holds [0, 1, 2, 3])
  case 6  base 1, the array [[0, 1]]: refused ("counts from 1", "got 0")

GBDT'S MONOTONE_CONSTRAINTS as a map with numeric keys {column: sign} (Julia's Dict, MATLAB's containers.Map;
core/schema/gbdt.json "positions_keys"): the keys alone follow the base (capi `_position_keys_from_base`), the signs
never; the list of signs by place holds no position.
  case 7  base 1, {2: 1, 3: -1}: made, and get_params answers keys 2, 3 and signs 1, -1 (the state holds keys 1, 2)
  case 8  base 1, {0: 1}: refused ("counts from 1", "got 0")

HISTGRADIENTBOOSTING'S INTERACTION_CST AS A WORD ('pairwise', 'no_interactions'): it writes no position, so it is every
caller's (capi `_position_value_from_base`: only a text that opens a bracket is the list form).
  case 9  base 1, 'pairwise': made, and get_params answers 'pairwise'

A POSITION PARAMETER GIVEN UNDER ITS ALIAS (core/schema/gbdt.json "aliases": categorical_feature is cat_features, mc is
monotone_constraints) follows the base as its own name does (capi `_aliased_positions_from_base`).
  case 10 base 1, categorical_feature [2, 3]: made, and get_params answers cat_features [2, 3] (the state holds 1, 2);
          read 0-based it answered [3, 4] and the fit took the next columns
  case 11 base 1, categorical_feature [0]: refused ("counts from 1", "got 0")

INTERACTION_CONSTRAINTS AS LISTS (capi `_position_value_from_base`: a nested value's number nodes are the positions).
  case 12 base 1, the lists [[3, 1], [2]]: made, and get_params answers 3, 1, 2 (the state holds 2, 0, 1); shifted as
          an array, the nodes' own kind words moved and the value could not be read

Fail-proof: refuse every text of a 1-based caller and case 9 is not made; drop candidates' "positions" and case 0 answers [3, 4] and 81, 361; drop "positions_none" and case 0 is
refused at the pad; drop interaction_constraints' "positions_text" and case 3 is made; drop its "positions" and case
5's get_params answers [0, 1, 2, 3] (and the fit would constrain features 2 and 3 of four given as 1 .. 4); drop
monotone_constraints' "positions_keys" and case 7 answers keys 1, 2 and case 8 is made. Light: four rows, one query,
a construction each; the thirteen cases run at once, each on its own pthread.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require, check_cases_threads
from native.parity_b_common import Kw, ResultArray, f64s
from native.parity_c_common import Block, field_at
from native.parity_c_common2 import fn_call, fn_call_refusal
from mojo_api.member import Member
from mojo_api.values import SchemaValue
from mojo_api.capi_extern import SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TREE, TREE_LIST

comptime _CASES = 13


def _refine_block(candidates: List[Int], mut keys: List[String]) -> Block:
    var b = Block()
    var rows: List[Float32] = [0, 10, 20, 30]
    var rs: List[Int] = [4, 1]
    b.f32(rows, rs)
    var query: List[Float32] = [11]
    var qs: List[Int] = [1, 1]
    b.f32(query, qs)
    var cs: List[Int] = [1, len(candidates)]
    b.i64(candidates, cs)
    keys.append(String("dataset"))
    keys.append(String("queries"))
    keys.append(String("candidates"))
    return b^


def _refine_kw(base: Int) -> Kw:
    var kw = Kw()
    kw.put_int(String("k"), 2)
    if base != 0:
        kw.put_int(String("__index_base__"), base)
    return kw^


def _refine(candidates: List[Int], base: Int) raises -> List[ResultArray]:
    var keys = List[String]()
    var b = _refine_block(candidates, keys)
    return fn_call(String("refine"), _refine_kw(base), keys, b)


def _refine_refusal(candidates: List[Int], base: Int) raises -> String:
    var keys = List[String]()
    var b = _refine_block(candidates, keys)
    return fn_call_refusal(String("refine"), _refine_kw(base), keys, b)


def _expect_refined(fields: List[ResultArray], indices: List[Int], what: String) raises:
    var at = field_at(fields, String("indices"))
    var dt = field_at(fields, String("distances"))
    require(at >= 0 and dt >= 0, what + ": refine answered no indices or distances")
    var got = f64s(fields[at])
    var dist = f64s(fields[dt])
    require(len(got) == 2 and len(dist) == 2, what + ": " + String(len(got)) + " indices answered, 2 expected")
    for k in range(2):  # small-loop(k = 2 neighbours)
        require(got[k] == Float64(indices[k]), what + ": index " + String(k) + " is " + String(got[k]) + ", expected "
                + String(indices[k]))
    require(dist[0] == 1.0 and dist[1] == 81.0, what + ": distances " + String(dist[0]) + ", " + String(dist[1])
            + ", expected 1 and 81")


def _refused(text: String, words: List[String], what: String) raises:
    require(text.byte_length() > 0, what + " was not refused")
    for k in range(len(words)):  # small-loop(a few words)
        require(words[k] in text, what + ": the refusal does not say '" + words[k] + "': " + text)


def _gbdt_kw(base: Int) -> Kw:
    var kw = Kw()
    if base != 0:
        kw.put_int(String("__index_base__"), base)
    return kw^


def _made_refusal(kw: Kw) -> String:
    """GradientBoosting made with `kw`: "" when made (the state freed with the Member), else the refusal's words."""
    try:
        var m = Member(String("GradientBoosting"), kw.keys.copy(), kw.values.copy())
        _ = m.family()
    except error:
        return String(error)
    return String("")


def _one_case(c: Int, context: Int) raises:  # (a file-scope ThreadBody: checks/native_tests/testsuite_base.mojo)
    if c == 0:
        var g: List[Int] = [2, 3, -1]
        var want: List[Int] = [2, 3]
        _expect_refined(_refine(g, 1), want, String("refine, base 1"))
    elif c == 1:
        var g: List[Int] = [0, 2]
        var words: List[String] = ["candidates", "counted from 1", "item number 1 of candidates is 0, below 1",
                                   "-1 is no position"]
        _refused(_refine_refusal(g, 1), words, String("refine, base 1, candidate 0"))
    elif c == 2:
        var g: List[Int] = [1, 2, -1]
        var want: List[Int] = [1, 2]
        _expect_refined(_refine(g, 0), want, String("refine, base 0"))
    elif c == 3:
        var kw = _gbdt_kw(1)
        kw.put_text(String("interaction_constraints"), String("[[0, 1], [2, 3]]"))
        var words: List[String] = ["interaction_constraints", "the text form counts features from 0",
                                   "counted from 1"]
        _refused(_made_refusal(kw), words, String("GradientBoosting, base 1, the text form"))
    elif c == 4:
        var kw = _gbdt_kw(0)
        kw.put_text(String("interaction_constraints"), String("[[0, 1], [2, 3]]"))
        var text = _made_refusal(kw)
        require(text.byte_length() == 0, "GradientBoosting, base 0, the text form was refused: " + text)
    elif c == 5:
        var kw = _gbdt_kw(1)
        var groups: List[Float64] = [1, 2, 3, 4]
        kw.put_array(String("interaction_constraints"), groups^, 2)
        var m = Member(String("GradientBoosting"), kw.keys.copy(), kw.values.copy())
        var v = m.get_param(String("interaction_constraints"))
        require(len(v.numbers) == 4, "get_params answered " + String(len(v.numbers)) + " elements, expected 4")
        for k in range(4):  # small-loop(two groups of two)
            require(v.numbers[k] == Float64(k + 1), "get_params element " + String(k) + " is " + String(v.numbers[k])
                    + ", expected " + String(k + 1) + " (given from 1, answered from 1)")
    elif c == 6:
        var kw = _gbdt_kw(1)
        var groups: List[Float64] = [0, 1]
        kw.put_array(String("interaction_constraints"), groups^, 2)
        var words: List[String] = ["interaction_constraints", "counts from 1", "got 0"]
        _refused(_made_refusal(kw), words, String("GradientBoosting, base 1, feature 0"))
    elif c == 7:
        var kw = _gbdt_kw(1)
        var keys_then_signs: List[Float64] = [2, 3, 1, -1]
        kw.put_value(String("monotone_constraints"),
                     SchemaValue(SCHEMA_VALUE_DICT, keys_then_signs^, 0, List[String]()))
        var m = Member(String("GradientBoosting"), kw.keys.copy(), kw.values.copy())
        var v = m.get_param(String("monotone_constraints"))
        # (a map is read back as its tree of nodes: the map's own node, then each key followed by its value)
        var want: List[Float64] = [0, 2, 1, 3, -1]
        require(len(v.numbers) == 5, "get_params answered " + String(len(v.numbers)) + " numbers, expected 5")
        for k in range(5):  # small-loop(the map's node, two keys, two signs)
            require(v.numbers[k] == want[k], "get_params number " + String(k) + " is " + String(v.numbers[k])
                    + ", expected " + String(want[k]) + " (keys from 1 both ways, signs as given)")
    elif c == 9:
        var kw = _gbdt_kw(1)
        kw.put_text(String("interaction_cst"), String("pairwise"))
        var m = Member(String("HistGradientBoostingRegressor"), kw.keys.copy(), kw.values.copy())
        var v = m.get_param(String("interaction_cst"))
        require(v.text == "pairwise", "interaction_cst='pairwise' from a 1-based caller reads back '" + v.text + "'")
    elif c == 10:
        var kw = _gbdt_kw(1)
        var columns: List[Float64] = [2, 3]
        kw.put_array(String("categorical_feature"), columns^, 0)
        var m = Member(String("GradientBoosting"), kw.keys.copy(), kw.values.copy())
        var v = m.get_param(String("cat_features"))
        require(len(v.numbers) == 2, "get_params answered " + String(len(v.numbers)) + " elements, expected 2")
        for k in range(2):  # small-loop(the two columns)
            require(v.numbers[k] == Float64(k + 2), "cat_features element " + String(k) + " is " + String(v.numbers[k])
                    + ", expected " + String(k + 2) + " (given under its alias from 1, answered from 1)")
    elif c == 11:
        var kw = _gbdt_kw(1)
        var columns: List[Float64] = [0]
        kw.put_array(String("categorical_feature"), columns^, 0)
        var words: List[String] = ["categorical_feature", "counts from 1", "got 0"]
        _refused(_made_refusal(kw), words, String("GradientBoosting, base 1, the alias's column 0"))
    elif c == 12:
        # the list [[3, 1], [2]] as a tree of six nodes: per node two words (kind | count << 8, an INT's value)
        var kw = _gbdt_kw(1)
        var v = SchemaValue(SCHEMA_VALUE_TREE, 0.0, String(""))
        var words: List[Int64] = [Int64(TREE_LIST | (2 << 8)), Int64(0), Int64(TREE_LIST | (2 << 8)), Int64(0),
            Int64(SCHEMA_VALUE_INT), Int64(3), Int64(SCHEMA_VALUE_INT), Int64(1), Int64(TREE_LIST | (1 << 8)),
            Int64(0), Int64(SCHEMA_VALUE_INT), Int64(2)]
        v.exact = words^
        v.numbers = List[Float64](length=6, fill=0.0)
        v.texts = List[String](length=6, fill=String(""))
        kw.put_value(String("interaction_constraints"), v^)
        var m = Member(String("GradientBoosting"), kw.keys.copy(), kw.values.copy())
        var back = m.get_param(String("interaction_constraints"))
        var want: List[Int] = [0, 0, 3, 1, 0, 2]
        require(len(back.exact) == 12, "get_params answered " + String(len(back.exact)) + " node words, expected 12")
        for k in range(6):  # small-loop(the six nodes)
            require(back.exact[2 * k + 1] == Int64(want[k]), "node " + String(k) + " of the groups reads "
                    + String(back.exact[2 * k + 1]) + ", expected " + String(want[k]) + " (given from 1, answered from 1)")
    else:
        var kw = _gbdt_kw(1)
        var keys_then_signs: List[Float64] = [0, 1]
        kw.put_value(String("monotone_constraints"),
                     SchemaValue(SCHEMA_VALUE_DICT, keys_then_signs^, 0, List[String]()))
        var words: List[String] = ["monotone_constraints", "counts from 1", "got 0"]
        _refused(_made_refusal(kw), words, String("GradientBoosting, base 1, a map's key 0"))


def test_positions_in_the_callers_base_audit() raises:
    check_cases_threads(String("positions base audit cases"), _CASES, _one_case)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
