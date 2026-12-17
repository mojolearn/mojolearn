# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of Session.load_weights' names given as ONE TREE (autograd/session_op_admit.mojo `_tree_tuple_texts`):
the Julia, R, MATLAB and Lean adapters send Python's list of (handle, name[, 'transpose']) tuples as a TREE list of
tuples, the others as TEXTS (each tuple one text, its fields joined by "\\x1f"); the core reads both as the same names.
Before, a TREE was read as no names, in silence.

  test_tree_of_tuples      [(3, 'w'), (4, 'b', 'transpose'), 'plain'] (nodes in pre-order, worked by hand: LIST(3)
                           TUPLE(2) INT 3 TEXT w TUPLE(3) INT 4 TEXT b TEXT transpose TEXT plain) reads as
                           '3\\x1fw', '4\\x1fb\\x1ftranspose', 'plain': the TEXTS form's items.
  test_unreadable_tree     PLANTED FAULTS: a FLOAT field, a list that claims more items than its nodes hold, a root
                           that is no list: no names (the caller refuses them), never names made up.

Light fixture: nine nodes. Nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.member_schema_types import SchemaValue
from autograd.session_op_admit import _tree_tuple_texts

comptime _INT = 0
comptime _FLOAT = 1
comptime _TEXT = 3
comptime _LIST = 20
comptime _TUPLE = 21


def _tree(kinds: List[Int], counts: List[Int], values: List[Int], texts: List[String]) -> SchemaValue:
    """A TREE value as the C library decodes one: per node two words (kind | count << 8, an INT's value), a number and
    a text."""
    var v = SchemaValue(16, 0.0, String(""))
    var words = List[Int64]()
    for j in range(len(kinds)):  # small-loop(the nine nodes)
        words.append(Int64(kinds[j] | (counts[j] << 8)))
        words.append(Int64(values[j]))
    v.exact = words^
    v.numbers = List[Float64](length=len(kinds), fill=0.0)
    v.texts = texts.copy()
    return v^


def _names() -> SchemaValue:
    var kinds: List[Int] = [_LIST, _TUPLE, _INT, _TEXT, _TUPLE, _INT, _TEXT, _TEXT, _TEXT]
    var counts: List[Int] = [3, 2, 0, 0, 3, 0, 0, 0, 0]
    var values: List[Int] = [0, 0, 3, 2, 0, 4, 2, 10, 6]
    var texts: List[String] = [String(""), String(""), String(""), String("w"), String(""), String(""), String("b"),
                               String("transpose"), String("plain")]
    return _tree(kinds, counts, values, texts)


def test_tree_of_tuples() raises:
    var got = _tree_tuple_texts(_names())
    var sep = chr(31)
    var want: List[String] = [String("3") + sep + "w", String("4") + sep + "b" + sep + "transpose", String("plain")]
    require(len(got) == len(want), "names read: " + String(len(got)) + ", want 3")
    for k in range(len(want)):  # small-loop(three names)
        require(got[k] == want[k], "name " + String(k) + " read as " + repr(got[k]) + ", want " + repr(want[k]))


def test_unreadable_tree() raises:
    var float_field = _names()
    float_field.exact[4] = Int64(_FLOAT)  # node 2, the first tuple's handle, a FLOAT
    require(len(_tree_tuple_texts(float_field)) == 0, "a FLOAT field gave names")
    var short = _names()
    short.exact[0] = Int64(_LIST | (4 << 8))  # four items claimed, three held
    require(len(_tree_tuple_texts(short)) == 0, "a list claiming more items than its nodes gave names")
    var not_list = _names()
    not_list.exact[0] = Int64(_TUPLE | (3 << 8))
    require(len(_tree_tuple_texts(not_list)) == 0, "a root that is no list gave names")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
