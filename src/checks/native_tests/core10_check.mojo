# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE10 NATIVE CHECK (lane core10, 2026-12-09): the core mechanisms that take the last decisions out of the
adapters' runtimes (core-audit-RESULT.md "FOR the next core lane"), one test per mechanism:

  2. an import refusal carries each refused construct as a field line "@problem: <name>\\t<op>\\t<why>" (graph order,
     op empty for a value), before its "@source" field; the message before the fields is the old words unchanged.
  5. a list / tuple param with item words reads a TREE of numbers as NUMBERS and refuses a bool or str item.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.refusal_fields import refusal_message, refusal_field_value
from autograd.import_refusal import import_problems_text, import_problem_fields
from core.member_schema_types import (SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
                                      SCHEMA_VALUE_TEXT)
from core.member_schema import _tree_numbers


def test_import_problems_are_field_lines() raises:
    var names: List[String] = ["n1", "w"]
    var ops: List[String] = ["Foo", ""]
    var has_op: List[Bool] = [True, False]
    var whys: List[String] = ["no rule", "no shape"]
    var message = import_problems_text(names, ops, has_op, whys, String("/m/net.onnx"))
    var full = message + import_problem_fields(names, ops, has_op, whys)
    require(refusal_message(full) == message, "the message before the field lines is unchanged")
    require(message == "ValueError: 2 items of net.onnx cannot be imported:\n  n1 (Foo): no rule\n  w: no shape",
            "the old words: " + message)
    require(refusal_field_value(full, "problem") == "n1\tFoo\tno rule", "the first problem field, graph order")
    var second = full.find("\n@problem: ", full.find("\n@problem: ") + 1)
    require(second > 0 and String(full[byte=second:]) == "\n@problem: w\t\tno shape",
            "the second problem field, op empty for a value: " + full)


def _tree_of(kinds: List[Int], ints: List[Int64], floats: List[Float64]) -> SchemaValue:
    """A TREE tuple of leaves as core/member_param_tree.mojo lays it out: node 0 the root (count << 8 | TREE_TUPLE),
    node j the j-th leaf (kind word, its int), `numbers[j]` its float."""
    var exact: List[Int64] = [Int64((len(kinds) << 8) | 21), Int64(0)]
    var numbers: List[Float64] = [0.0]
    for k in range(len(kinds)):  # small-loop(the leaves of one check value)
        exact.append(Int64(kinds[k]))
        exact.append(ints[k])
        numbers.append(floats[k])
    var value = SchemaValue(numbers^)
    value.kind = 16  # MOJOLEARN_VALUE_TREE
    value.exact = exact^
    return value^


def test_item_numbers_read_from_a_tree() raises:
    # mechanism 5: (1, 2.5) read as NUMBERS; (1, True) and (1, 'a') refused (the caller uses the param's item_text)
    var good = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT], [Int64(1), Int64(0)], [1.0, 2.5]))
    require(good.ok and len(good.value.numbers) == 2 and good.value.numbers[1] == 2.5, "a tuple of numbers is NUMBERS")
    var with_bool = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_BOOL], [Int64(1), Int64(1)], [1.0, 1.0]))
    require(not with_bool.ok, "a bool item is no number")
    var with_text = _tree_numbers(_tree_of([SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT], [Int64(1), Int64(0)], [1.0, 0.0]))
    require(not with_text.ok, "a str item is no number")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
