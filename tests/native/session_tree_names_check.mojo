# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""Native check of Session.load_weights' names given as ONE TREE of several tuples (autograd/session_weights_load.mojo
`weights_names_parse`): every adapter sends Python's list of (handle, name[, 'transpose']) tuples as a TREE list of
tuples, whose fields the core reads from their nodes. Loading through the names (one tuple at a time) is
checks/native_tests/session_weights_check.mojo's.

  test_tree_of_tuples      [(3, 'w'), (4, 'b', 'transpose'), (5, 'plain')] (nodes in pre-order, worked by hand: LIST(3)
                           TUPLE(2) INT 3 TEXT w TUPLE(3) INT 4 TEXT b TEXT transpose TUPLE(2) INT 5 TEXT plain) reads
                           as handles 3, 4, 5, names 'w', 'b', 'plain', the second alone transposed.
  test_unreadable_tree     PLANTED FAULTS: a FLOAT handle, a list that claims more tuples than its nodes hold, a list
                           item that is a bare text, a root that is no list: refused in words, never names made up.

Light fixture: eleven nodes. Nothing to split.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.member_schema_types import SchemaValue
from autograd.session_weights_load import weights_names_parse
from autograd.weight_import import WI_LAYOUT_AS_IS, WI_LAYOUT_TRANSPOSE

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
    for j in range(len(kinds)):  # small-loop(the eleven nodes)
        words.append(Int64(kinds[j] | (counts[j] << 8)))
        words.append(Int64(values[j]))
    v.exact = words^
    v.numbers = List[Float64](length=len(kinds), fill=0.0)
    v.texts = texts.copy()
    return v^


def _names() -> SchemaValue:
    var kinds: List[Int] = [_LIST, _TUPLE, _INT, _TEXT, _TUPLE, _INT, _TEXT, _TEXT, _TUPLE, _INT, _TEXT]
    var counts: List[Int] = [3, 2, 0, 0, 3, 0, 0, 0, 2, 0, 0]
    var values: List[Int] = [0, 0, 3, 0, 0, 4, 0, 0, 0, 5, 0]
    var texts: List[String] = [String(""), String(""), String(""), String("w"), String(""), String(""), String("b"),
                               String("transpose"), String(""), String(""), String("plain")]
    return _tree(kinds, counts, values, texts)


def test_tree_of_tuples() raises:
    var got = weights_names_parse(_names())
    var handles: List[Int] = [3, 4, 5]
    var names: List[String] = [String("w"), String("b"), String("plain")]
    var layouts: List[Int] = [WI_LAYOUT_AS_IS, WI_LAYOUT_TRANSPOSE, WI_LAYOUT_AS_IS]
    require(len(got.handles) == 3 and len(got.names) == 3 and len(got.layouts) == 3,
            "names read: " + String(len(got.names)) + ", want 3")
    for k in range(3):  # small-loop(three names)
        require(got.handles[k] == handles[k], "handle " + String(k) + " read as " + String(got.handles[k]))
        require(got.names[k] == names[k], "name " + String(k) + " read as " + got.names[k] + ", want " + names[k])
        require(got.layouts[k] == layouts[k], "layout " + String(k) + " read as " + String(got.layouts[k]))


def _refused(v: SchemaValue, words: String, what: String) raises:
    """`v` is refused with `words`."""
    var said = String("")
    try:
        _ = weights_names_parse(v)
    except e:
        said = String(e)
    require(said == words, what + ": want the refusal '" + words + "', got '" + said + "'")


def test_unreadable_tree() raises:
    var form = String("ValueError: names takes (handle, name) or (handle, name, 'transpose') pairs")
    var float_field = _names()
    float_field.exact[4] = Int64(_FLOAT)  # node 2, the first tuple's handle, a FLOAT
    _refused(float_field, String("TypeError: handle must be an integer"), String("a FLOAT handle"))
    var short = _names()
    short.exact[0] = Int64(_LIST | (4 << 8))  # four tuples claimed, three held
    _refused(short, form, String("a list claiming more tuples than its nodes"))
    var bare = _names()
    bare.exact[0] = Int64(_LIST | (1 << 8))
    bare.exact[2] = Int64(_TEXT)  # node 1, the first tuple, a bare text
    _refused(bare, form, String("a bare text in the list"))
    var not_list = _names()
    not_list.exact[0] = Int64(_INT)
    _refused(not_list, form, String("a root that is no list"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
