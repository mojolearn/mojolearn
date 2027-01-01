# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane core-params' bodies (2026-12-07): the TREE value the core reads (core/member_param_tree.mojo:
the JSON text of a value an adapter used to json.dumps, a whole param_grid's shape and candidates, torch's param
groups), parsnip's arguments as an estimator's parameters (core/member_parsnip.mojo) and the derived params of a
method's block keywords (core/member_call_forms.mojo).

Every expectation is the old code's behaviour, stated by rule: R's `.ml_parsnip_translate` (logistic_reg's C = 1 /
penalty; linear_reg with a penalty is the elastic net; a mixture with no penalty is refused in R's words; a count given
as a whole double is an integer), the Python adapter's `_grids` (its TypeError words for a candidate that is no list),
`_held_groups` (each group's array count, the arrays in group order) and the template's block keywords (`flag = x is not
None`, `count = len(x)`); the JSON text is core/native_json_value.mojo `json_write`'s layout.

Light fixtures (values of a few nodes); the tests run in order, each a few single calls: nothing to split.
The fault arms: core/sabotage/core_params_parsnip_inverse.patch (C = 2 / penalty: test_parsnip_logistic_c fails),
core/sabotage/w1350_parsnip_says_saga.patch (an l1 part's solver is 'saga': test_parsnip_logistic_mixture
fails) and core/sabotage/core_params_block_count.patch (a block keyword counts twice: test_block_keywords fails).
"""
from std.testing import TestSuite
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS,
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_DICT, SCHEMA_DICT_NAMES, SCHEMA_STAGE_FIT,
)
from core.member_schema import schema_check_on, schema_find, schema_words_staged_on
from core.member_schema_cache import schema_estimator_ref
from core.member_param_tree import (
    SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, TREE_ARRAY, tree_json_text, tree_grid_entries,
    tree_param_groups, TreeGroup, tree_grid_value,
)
from core.member_parsnip import parsnip_translate
from core.member_call_forms import member_call_block_keywords
from checks.native_tests.testsuite_cases import require as _require


struct _Tree(Movable):
    var exact: List[Int64]
    var numbers: List[Float64]
    var texts: List[String]

    def __init__(out self):
        self.exact = List[Int64]()
        self.numbers = List[Float64]()
        self.texts = List[String]()

    def node(mut self, kind: Int, count: Int, word: Int, number: Float64, text: String):
        self.exact.append(Int64(kind | (count << 8)))
        self.exact.append(Int64(word))
        self.numbers.append(number)
        self.texts.append(text.copy())

    def value(self) -> SchemaValue:
        var v = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        v.kind = SCHEMA_VALUE_TREE
        v.integer = Int64(len(self.numbers))
        v.exact = self.exact.copy()
        v.numbers = self.numbers.copy()
        v.texts = self.texts.copy()
        return v^


def _float(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, String(""))


def _text(t: String) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, t.copy())


def _find(keys: List[String], key: String) -> Int:
    for k in range(len(keys)):
        if keys[k] == key:
            return k
    return -1


def test_parsnip_logistic_c() raises:
    var keys: List[String] = [String("penalty")]
    var values: List[SchemaValue] = [_float(0.25)]
    var call = parsnip_translate(String("logistic_reg"), String("classification"), keys, values)
    _require(call.name == "LogisticRegression", "logistic_reg makes LogisticRegression: " + call.name)
    var at = _find(call.keys, String("C"))
    _require(at >= 0, "penalty is C")
    _require(call.values[at].number == 4.0, "C = 1 / penalty = 4: " + String(call.values[at].number))
    _require(_find(call.keys, String("penalty")) < 0, "parsnip's penalty is not passed on")


def test_parsnip_logistic_mixture() raises:
    var keys: List[String] = [String("penalty"), String("mixture")]
    var values: List[SchemaValue] = [_float(0.5), _float(1.0)]
    var call = parsnip_translate(String("logistic_reg"), String("classification"), keys, values)
    var at = _find(call.keys, String("penalty"))
    _require(at >= 0 and call.values[at].text == "l1", "mixture 1 is the l1 penalty")
    _require(call.values[_find(call.keys, String("C"))].number == 2.0, "C = 1 / 0.5")
    # the l1 part's solver is None, the library's choice, which a caller may give too: the quasi-Newton solver's code, 0
    # (core/schema/logistic.json solver 'lbfgs'; 'saga' is 1); 'lbfgs' itself takes no l1 penalty
    var solver = _find(call.keys, String("solver"))
    _require(solver >= 0 and call.values[solver].kind == SCHEMA_VALUE_NONE, "parsnip names no solver, so None is given")
    ref e = schema_estimator_ref(schema_find(call.name))[]
    schema_check_on(e, call.keys, call.values, SCHEMA_STAGE_FIT, True)
    var packed = schema_words_staged_on(e, call.keys, call.values)
    _require(len(packed.fit_words) > 2 and packed.fit_words[2] == 0.0, "its code is the quasi-Newton solver's")
    call.values[solver] = _text(String("lbfgs"))
    var refused = String("")
    try:
        schema_check_on(e, call.keys, call.values, SCHEMA_STAGE_FIT, True)
    except error:
        refused = String(error)
    _require(refused.find("Solver lbfgs supports only 'l2' or None penalties, got l1 penalty.") >= 0,
        "'lbfgs' by name takes no l1 penalty: " + refused)


def test_parsnip_linear_reg() raises:
    var keys: List[String] = [String("penalty"), String("mixture")]
    var values: List[SchemaValue] = [_float(0.1), _float(0.3)]
    var call = parsnip_translate(String("linear_reg"), String("regression"), keys, values)
    _require(call.name == "ElasticNet", "a penalty makes the elastic net: " + call.name)
    _require(call.values[_find(call.keys, String("alpha"))].number == 0.1, "alpha = penalty")
    _require(call.values[_find(call.keys, String("l1_ratio"))].number == 0.3, "l1_ratio = mixture")
    var plain = parsnip_translate(String("linear_reg"), String("regression"), List[String](), List[SchemaValue]())
    _require(plain.name == "LinearRegression", "no penalty: ordinary least squares")
    var only_keys: List[String] = [String("mixture")]
    var only_values: List[SchemaValue] = [_float(0.3)]
    var refused = String("")
    try:
        _ = parsnip_translate(String("linear_reg"), String("regression"), only_keys, only_values)
    except error:
        refused = String(error)
    _require(refused.find("needs a penalty") >= 0, "a mixture with no penalty is refused in R's words: " + refused)


def test_parsnip_counts_and_both() raises:
    var keys: List[String] = [String("mtry"), String("trees")]
    var values: List[SchemaValue] = [_float(2.0), _float(50.0)]
    var call = parsnip_translate(String("rand_forest"), String("regression"), keys, values)
    _require(call.name == "RandomForestRegressor", "rand_forest regression")
    var at = _find(call.keys, String("max_features"))
    _require(call.values[at].kind == SCHEMA_VALUE_INT and Int(call.values[at].integer) == 2, "mtry 2.0 is the count 2")
    var both_keys: List[String] = [String("trees"), String("n_estimators")]
    var both_values: List[SchemaValue] = [_float(5.0), _float(7.0)]
    var refused = String("")
    try:
        _ = parsnip_translate(String("rand_forest"), String("regression"), both_keys, both_values)
    except error:
        refused = String(error)
    _require(refused.find("give trees or the engine argument n_estimators, not both") >= 0, "R's both-given words: "
        + refused)
    var mode_refused = String("")
    try:
        _ = parsnip_translate(String("linear_reg"), String("classification"), List[String](), List[SchemaValue]())
    except error:
        mode_refused = String(error)
    _require(mode_refused.find("got the model 'linear_reg' in mode 'classification'") >= 0, "the model table's words")


def test_tree_json_text() raises:
    # ("h", 5000): Worker's address pair; {"a": [1, 2.5], "b": None}
    var pair = _Tree()
    pair.node(TREE_TUPLE, 2, 0, 0.0, String(""))
    pair.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("h"))
    pair.node(SCHEMA_VALUE_INT, 0, 5000, 5000.0, String(""))
    var text = tree_json_text(pair.value())
    _require(text == "[\n  \"h\",\n  5000\n]", "the pair's JSON text: " + text)
    var d = _Tree()
    d.node(TREE_DICT, 2, 0, 0.0, String(""))
    d.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("a"))
    d.node(TREE_LIST, 2, 0, 0.0, String(""))
    d.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    d.node(SCHEMA_VALUE_FLOAT, 0, 0, 2.5, String(""))
    d.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("b"))
    d.node(SCHEMA_VALUE_NONE, 0, 0, 0.0, String(""))
    var dt = tree_json_text(d.value())
    _require(dt == "{\n  \"a\": [\n    1,\n    2.5\n  ],\n  \"b\": null\n}", "the dict's JSON text: " + dt)
    var texts = _text(String("x") + chr(31) + "y")
    texts.texts = [String("x"), String("y")]
    _require(tree_json_text(texts) == "[\n  \"x\",\n  \"y\"\n]", "a TEXTS list's JSON text")
    var short = _Tree()
    short.node(TREE_LIST, 3, 0, 0.0, String(""))
    short.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    var refused = String("")
    try:
        _ = tree_json_text(short.value())
    except error:
        refused = String(error)
    _require(refused.find("more children") >= 0, "a TREE whose children run past its nodes is refused: " + refused)


def test_grid_entries() raises:
    # [{"C": [1, 2.5]}, {"penalty": ("l1", "l2")}]
    var g = _Tree()
    g.node(TREE_LIST, 2, 0, 0.0, String(""))
    g.node(TREE_DICT, 1, 0, 0.0, String(""))
    g.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("C"))
    g.node(TREE_LIST, 2, 0, 0.0, String(""))
    g.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    g.node(SCHEMA_VALUE_FLOAT, 0, 0, 2.5, String(""))
    g.node(TREE_DICT, 1, 0, 0.0, String(""))
    g.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("penalty"))
    g.node(TREE_TUPLE, 2, 0, 0.0, String(""))
    g.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("l1"))
    g.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("l2"))
    var entries = tree_grid_entries(g.value(), String("param_grid"))
    _require(len(entries) == 2, "two entries")
    _require(entries[0].grid == 0 and entries[0].key == "C" and len(entries[0].candidates) == 2, "dict 0's C")
    _require(entries[0].candidates[1].number == 2.5, "C's second candidate")
    _require(entries[1].grid == 1 and entries[1].candidates[0].text == "l1", "dict 1's penalty")
    # the kept grid answers as the TREE it was given (a list of two dicts)
    var dicts: List[Int] = [0, 1]
    var keys: List[String] = [String("C"), String("penalty")]
    var counts: List[Int] = [2, 2]
    var values = List[SchemaValue]()
    for e in range(2):
        for c in range(len(entries[e].candidates)):
            values.append(entries[e].candidates[c].copy())
    var again = tree_grid_value(dicts, keys, counts, values)
    _require(len(again.numbers) == 11, "the kept grid's TREE has the given 11 nodes: " + String(len(again.numbers)))
    # lane w80a-r (audit of lane w80-r-adapter): an R grid {"class_weight": [{"0": 1.0}]}, every dict node marked as
    # R's NAMES (word 2 = 1, capi/mojolearn_core.h "A DICT NODE'S KEYS"): the candidate dict is marked
    # SCHEMA_DICT_NAMES (`tree_node_value`), and the kept grid answers it marked again (`_value_nodes`), so
    # get_params()[param_grid] given back reads the same names. Fail-proof: drop either mark (the candidate's word or
    # the answered node's word 2 is then 0)
    var r = _Tree()
    r.node(TREE_DICT, 1, 1, 0.0, String(""))
    r.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("class_weight"))
    r.node(TREE_LIST, 1, 0, 0.0, String(""))
    r.node(TREE_DICT, 1, 1, 0.0, String(""))
    r.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("0"))
    r.node(SCHEMA_VALUE_FLOAT, 0, 0, 1.0, String(""))
    var named = tree_grid_entries(r.value(), String("param_grid"))
    _require(len(named) == 1 and len(named[0].candidates) == 1 and named[0].candidates[0].kind == SCHEMA_VALUE_DICT
             and named[0].candidates[0].integer == SCHEMA_DICT_NAMES, "an R grid's candidate dict is marked")
    var one_dict: List[Int] = [0]
    var one_key: List[String] = [String("class_weight")]
    var one_count: List[Int] = [1]
    var kept = tree_grid_value(one_dict, one_key, one_count, named[0].candidates)
    _require(len(kept.exact) == 12 and kept.exact[7] == 1, "the kept grid answers the candidate dict marked")
    # {"C": 1.0}: the candidates are no list
    var bad = _Tree()
    bad.node(TREE_DICT, 1, 0, 0.0, String(""))
    bad.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("C"))
    bad.node(SCHEMA_VALUE_FLOAT, 0, 0, 1.0, String(""))
    var refused = String("")
    try:
        _ = tree_grid_entries(bad.value(), String("param_grid"))
    except error:
        refused = String(error)
    _require(refused == "TypeError: param_grid: the candidates of C are a list or a tuple", "the adapter's words: "
        + refused)
    var scalar = _Tree()
    scalar.node(SCHEMA_VALUE_INT, 0, 3, 3.0, String(""))
    var not_dict = String("")
    try:
        _ = tree_grid_entries(scalar.value(), String("param_grid"))
    except error:
        not_dict = String(error)
    _require(not_dict == "TypeError: param_grid: a grid is a dict of candidate lists, or a list of them", not_dict)


def test_param_groups() raises:
    # [{"params": [a0, a1], "lr": 0.1}, {"params": [a2]}]
    var t = _Tree()
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(TREE_DICT, 2, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("params"))
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(TREE_ARRAY, 0, 0, 0.0, String(""))
    t.node(TREE_ARRAY, 0, 1, 0.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("lr"))
    t.node(SCHEMA_VALUE_FLOAT, 0, 0, 0.1, String(""))
    t.node(TREE_DICT, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("params"))
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(TREE_ARRAY, 0, 2, 0.0, String(""))
    var groups = List[TreeGroup]()
    _require(tree_param_groups(t.value(), String("params"), groups), "a list of dicts is groups")
    _require(len(groups) == 2 and groups[0].arrays == 2 and groups[1].arrays == 1, "array counts 2 and 1")
    _require(Int(groups[0].values[_find(groups[0].keys, String("params"))].integer) == 2, "params = its count")
    _require(groups[0].values[_find(groups[0].keys, String("lr"))].number == 0.1, "an option as given")


def test_block_keywords() raises:
    var items: List[String] = [String("seeds"), String("targets")]
    var flags: List[String] = [String(""), String("targets_given")]
    var counts: List[String] = [String("n_seeds"), String("")]
    var block: List[String] = [String("x"), String("seeds"), String("seeds"), String("seeds")]
    var keys = List[String]()
    var values = List[SchemaValue]()
    member_call_block_keywords(items, flags, counts, block, keys, values)
    var n = _find(keys, String("n_seeds"))
    _require(n >= 0 and Int(values[n].integer) == 3, "seeds counted: 3")
    var f = _find(keys, String("targets_given"))
    _require(f >= 0 and values[f].kind == SCHEMA_VALUE_BOOL and values[f].number == 0.0, "targets not given")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
