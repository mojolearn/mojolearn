# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a function node declares to the planner (lane w1233; autograd/op_declared.mojo `op_function_lifetime`, read by
autograd/program_optimize.mojo `_life` and by the catalog's reader, tools/ops/capability_facts.py `node_declares`).

Host words alone: no session, no executor, no device (the declaration is a function of a node's recorded words). BY
HAND, from the words `fn_node_words` makes of a path and the JSON object of a call's arguments:

  0  "pde.heat" called with {"steps": 3}: no mark: it writes no operand and holds its operands to the run's end; its
     value is storage of its own: OPL_LENDS (4; lane w1251: lane w1233 answered OPL_KEEPS, 3, which held the value too).
  1  the same path with {"u0": {"@inplace": {"@input": 0}}}: a tensor written in place: OPL_UNDECLARED (0).
  2  "PCA.fit" with {"@state": {"@input": 0}, "X": {"@input": 1}}: an estimator's state taken: OPL_UNDECLARED (0).
  3  "PCA" with {"n_components": 2}: a class's constructor writes no operand: OPL_LENDS (4).
  4  a record of four words (no function node's): OPL_UNDECLARED (0); and a string VALUE that spells the mark,
     {"note": "@state"}: read as the mark, the safe side: OPL_UNDECLARED (0).
  5  (lane w1267) "linalg.norm" with {"a": {"@input": 0}}: a tensor READ: OPL_LENDS (4). The mark test read "@inp",
     which "@input" begins with, so this call answered 0 and no call that names a tensor was ever a reader that writes
     nothing; cases 0 and 3 name no tensor and did not see it. And "special.erf" with the saved form of an out=,
     {"x": {"@input": 0}, "out": {"@input": 1, "@inplace": true}}: OPL_UNDECLARED (0).
The fault arms: autograd/sabotage/w1233_function_state_mark_unread.patch (the "@state" mark is not looked for: case 2
answers 4); autograd/sabotage/w1267_inplace_mark_unread.patch (the "@inplace" mark is not seen: cases 1 and 5 answer 4).
"""
from autograd.function_node_words import fn_node_words
from autograd.op_declared import op_function_lifetime, OPL_UNDECLARED, OPL_LENDS
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def _declared(name: String, arguments: String) -> Int:
    var words = fn_node_words(name, arguments)
    return op_function_lifetime(words, 0, len(words))


def test_function_declared() raises:
    require(_declared(String("pde.heat"), String("{\"steps\": 3}")) == OPL_LENDS,
            "function declared case 0: a call without a mark is not declared a reader that writes nothing and holds its operands")
    require(_declared(String("pde.heat"), String("{\"u0\": {\"@inplace\": {\"@input\": 0}}}")) == OPL_UNDECLARED,
            "function declared case 1: a call that writes a tensor in place is declared")
    require(_declared(String("PCA.fit"), String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}")) == OPL_UNDECLARED,
            "function declared case 2: a method that takes an estimator's state is declared")
    require(_declared(String("PCA"), String("{\"n_components\": 2}")) == OPL_LENDS,
            "function declared case 3: a constructor is not declared a reader that writes nothing")
    var short: List[Int] = [1, 0, 0, 0]
    require(op_function_lifetime(short, 0, len(short)) == OPL_UNDECLARED,
            "function declared case 4: four words are taken for a function node")
    require(_declared(String("pde.heat"), String("{\"note\": \"@state\"}")) == OPL_UNDECLARED,
            "function declared case 4: a value that spells the mark is not read as the mark")
    require(_declared(String("linalg.norm"), String("{\"a\": {\"@input\": 0}}")) == OPL_LENDS,
            "function declared case 5: a call that reads a tensor is declared one that may write it (\"@input\" read as \"@inplace\")")
    require(_declared(String("special.erf"),
                      String("{\"x\": {\"@input\": 0}, \"out\": {\"@input\": 1, \"@inplace\": true}}")) == OPL_UNDECLARED,
            "function declared case 5: a call that passes out= is declared a reader that writes nothing")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
