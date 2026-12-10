# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE CORE10 NATIVE CHECK (lane core10, 2026-12-09): the core mechanisms that take the last decisions out of the
adapters' runtimes (core-audit-RESULT.md "FOR the next core lane"), one test per mechanism:

  2. an import refusal carries each refused construct as a field line "@problem: <name>\\t<op>\\t<why>" (graph order,
     op empty for a value), before its "@source" field; the message before the fields is the old words unchanged.

Cost: no fit, no device: a few words in memory. Independent units, run by TestSuite.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.refusal_fields import refusal_message, refusal_field_value
from autograd.import_refusal import import_problems_text, import_problem_fields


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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
