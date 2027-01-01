# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ADAPTERS-THIN NATIVE CHECK (lane adapters-thin, 2026-12-09; Andrew: "things that can be in core to reduce the
thin adapters should be in core"): the decisions the nine language adapters each made by hand, now made once by the
core, checked on the host column through the core bodies the C library calls:

  the RESULT's form (capi mojolearn_result_form, mojolearn_result_count / _name: core/result_store.mojo
  FunctionResult.public / .form / .nested): reserved '@' and notice fields are not public, one public field is the VALUE
  form, "@form" stands, "@nesting" marks a nested RESULT;
  the digest's TREE (core/member_param_tree.mojo `tree_digest_structure`): a TREE of every leaf kind writes the
  structure text the adapters' encoders wrote, node for node;
  explicit folds as a TREE (`tree_fold_words`): the folds words, the 1-based shift, a non-fold TREE left alone, a fold
  of three sides refused in scikit-learn's words;
  the untyped double (core/member_untyped.mojo): R's and MATLAB's int-or-float rule by the parameter's value type;
  the container's rows (core/member_container_result.mojo): the width rule (stated, a matrix's columns, pairs) and an
  item in its stated type.

Fault arms (tools/identity_lanes/native_faults.checks, "adapters-thin"): adapters-thin-public (the '@' fields public),
adapters-thin-digest-tree (a bool written as its opposite), adapters-thin-folds-base1 (no 1-based shift),
adapters-thin-untyped (|v| >= 1 an int), adapters-thin-rows-width (a matrix read in pairs). Each test below fails under
its arm.
Cost: no state, no fit: values built in memory. The tests are independent units, run by TestSuite (each its own case).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from core.member_dtypes import MEMBER_F64, MEMBER_I64, MEMBER_I32
from core.array_contiguous import array_contiguous, array_contiguous_bytes  # thin-core audit (remainder 4)
from core.result_store import ResultArray, FunctionResult, RESULT_ANSWER_VALUE, RESULT_ANSWER_FIELDS
from core.member_schema_types import (
    SchemaValue, SchemaParam, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT,
    SCHEMA_VALUE_NONE, SCHEMA_ITEM_INT, SCHEMA_ITEM_BOOL,
)
from core.member_param_tree import (
    tree_digest_structure, tree_fold_words, SCHEMA_VALUE_TREE, TREE_LIST, TREE_TUPLE, TREE_DICT, TREE_ARRAY,
    TREE_BYTES, TREE_BIGINT, TREE_RECORD, TREE_OTHER,
)
from core.member_untyped import untyped_resolve, UNTYPED_MARK
from core.member_container_result import container_row_width, container_item


def _word(n: Int) -> List[UInt8]:
    var bytes = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))[] = Int64(n)
    return bytes^


def _field(name: String) -> ResultArray:
    return ResultArray(name.copy(), MEMBER_I64, 0, 1, 0, _word(1))


struct _Tree:
    """A TREE value built node by node (the layout every adapter's tree packer writes)."""
    var words: List[Int64]
    var numbers: List[Float64]
    var texts: List[String]

    def __init__(out self):
        self.words = List[Int64]()
        self.numbers = List[Float64]()
        self.texts = List[String]()

    def node(mut self, kind: Int, count: Int, word: Int64, number: Float64, text: String):
        self.words.append(Int64(kind | (count << 8)))
        self.words.append(word)
        self.numbers.append(number)
        self.texts.append(text.copy())

    def value(self) -> SchemaValue:
        var n = len(self.numbers)
        var tree = SchemaValue(SCHEMA_VALUE_TREE, Float64(n), Int64(n), String(""))
        tree.exact = self.words.copy()
        tree.numbers = self.numbers.copy()
        tree.texts = self.texts.copy()
        return tree^


def test_result_form_hides_reserved_fields() raises:
    var fields = List[ResultArray]()
    fields.append(_field(String("a")))
    fields.append(_field(String("@handles")))
    fields.append(_field(String("notices")))
    fields.append(_field(String("b")))
    fields.append(_field(String("notice_categories")))
    var two = FunctionResult(-1, fields^)
    require(len(two.public) == 2 and two.public[0] == 0 and two.public[1] == 3,
            "the public fields are not a and b (got " + String(len(two.public)) + ")")
    require(two.form == RESULT_ANSWER_FIELDS and not two.nested, "two public fields are not the FIELDS form")
    var single = List[ResultArray]()
    single.append(_field(String("@names")))
    single.append(_field(String("score")))
    var one = FunctionResult(-1, single^)
    require(one.form == RESULT_ANSWER_VALUE and len(one.public) == 1 and one.public[0] == 1,
            "one public field is not the VALUE form")
    var params = List[ResultArray]()
    params.append(_field(String("device")))
    var mapping = FunctionResult(-1, params^, RESULT_ANSWER_FIELDS)
    require(mapping.form == RESULT_ANSWER_FIELDS and len(mapping.public) == 1,
            "a single named parameter lost its mapping")
    var stated = List[ResultArray]()
    stated.append(_field(String("estimators_")))
    stated.append(ResultArray(String("@form"), MEMBER_I64, 0, 1, 0, _word(3)))
    stated.append(ResultArray(String("@nesting"), 5, 1, 1, 0, List[UInt8](length=1, fill=UInt8(0))))
    var states = FunctionResult(-1, stated^)
    require(states.form == 3 and states.nested and len(states.public) == 1, "\"@form\" or \"@nesting\" was not read")
    # thin-core audit: a container of ONE item (field "0" and "@nesting") is a structure: FIELDS, never the bare item
    var one_item = List[ResultArray]()
    one_item.append(_field(String("0")))
    one_item.append(ResultArray(String("@nesting"), 5, 1, 1, 0, List[UInt8](length=1, fill=UInt8(0))))
    var contained = FunctionResult(-1, one_item^)
    require(contained.form == RESULT_ANSWER_FIELDS and contained.nested and len(contained.public) == 1,
            "a nested RESULT of one field is not the FIELDS form")


def test_digest_tree_writes_the_structure_text() raises:
    # [1, 'A', 0.5, None, True, b'\x00\xff', {'k': <array 0>}, 2**70, <record P {x: 1, _y: 2}>, <a complex>]
    var t = _Tree()
    t.node(TREE_LIST, 10, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("A"))
    t.node(SCHEMA_VALUE_FLOAT, 0, 0, 0.5, String(""))
    t.node(SCHEMA_VALUE_NONE, 0, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_BOOL, 0, 0, 1.0, String(""))
    t.node(TREE_BYTES, 0, 0, 0.0, String("00ff"))
    t.node(TREE_DICT, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("k"))
    t.node(TREE_ARRAY, 0, 0, 0.0, String(""))
    t.node(TREE_BIGINT, 0, 0, 0.0, String("1180591620717411303424"))
    t.node(TREE_RECORD, 2, 0, 0.0, String("P"))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("x"))
    t.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("_y"))
    t.node(SCHEMA_VALUE_INT, 0, 2, 2.0, String(""))
    t.node(TREE_OTHER, 0, 0, 0.0, String("complex"))
    var text = tree_digest_structure(t.value())
    var want = String("l10;i1;s41;f3fe0000000000000NTb00ff;d1;s6b;a0;i1180591620717411303424;r50;2;s78;i1;s5f79;i2;")
    want += "o636f6d706c6578;"
    require(text == want, "the TREE's structure text is " + text + ", not " + want)


def test_digest_tree_text_with_nul() raises:
    # thin-core audit: ['a\x00b', 'ab'] (a TEXT leaf sent with its length keeps its NUL; capi reads it whole): every
    # byte hex-encoded, the old encoders' text
    var raw: List[UInt8] = [97, 0, 98]
    var with_nul = String(StringSlice(unsafe_from_utf8=Span(raw)))
    var t = _Tree()
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_TEXT, 0, 4, 0.0, with_nul)
    t.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("ab"))
    var text = tree_digest_structure(t.value())
    var want = String("l2;s610062;s6162;")
    require(text == want, "the TREE's structure text is " + text + ", not " + want)


def test_function_tree_is_not_folds_shaped_data() raises:
    # thin-core audit: a TREE shaped as folds ([[[0], [1]]]) is data for digest: the structure writer takes it node for
    # node, while the folds reader would take it as one fold (the C entry keeps a function's "tree_structure" TREE away
    # from the folds reader: capi `_function_keeps_tree`; the C smoke's digest part calls it through the library)
    var t = _Tree()
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 0, 0.0, String(""))
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    var text = tree_digest_structure(t.value())
    var want = String("l1;l2;l1;i0;l1;i1;")
    require(text == want, "the folds-shaped TREE's structure text is " + text + ", not " + want)
    require(len(tree_fold_words(t.value(), False)) == 5, "the same TREE given to a cv param is not read as one fold")


def test_folds_as_a_tree() raises:
    # [([0, 1], [2]), ([2], [0, 1])]
    var t = _Tree()
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(TREE_TUPLE, 2, 0, 0.0, String(""))
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 2, 2.0, String(""))
    t.node(TREE_TUPLE, 2, 0, 0.0, String(""))
    t.node(TREE_LIST, 1, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 2, 2.0, String(""))
    t.node(TREE_LIST, 2, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 0, 0.0, String(""))
    t.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    var words = tree_fold_words(t.value(), False)
    var want: List[Float64] = [2.0, 2.0, 1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0]
    require(len(words) == len(want), "the folds words are " + String(len(words)) + " long, not " + String(len(want)))
    for i in range(len(want)):  # small-loop(the fixture's eleven words)
        require(words[i] == want[i], "folds word " + String(i) + " is " + String(words[i]))
    var shifted = tree_fold_words(t.value(), True)
    require(shifted[0] == 2.0 and shifted[5] == -1.0 and shifted[7] == 1.0, "the 1-based rows were not shifted once")
    var plain = _Tree()  # {'a': [1, 2]}: no folds
    plain.node(TREE_DICT, 1, 0, 0.0, String(""))
    plain.node(SCHEMA_VALUE_TEXT, 0, 0, 0.0, String("a"))
    plain.node(TREE_LIST, 2, 0, 0.0, String(""))
    plain.node(SCHEMA_VALUE_INT, 0, 1, 1.0, String(""))
    plain.node(SCHEMA_VALUE_INT, 0, 2, 2.0, String(""))
    require(len(tree_fold_words(plain.value(), False)) == 0, "a dict was read as folds")
    var three = _Tree()  # [([0], [1], [2])]
    three.node(TREE_LIST, 1, 0, 0.0, String(""))
    three.node(TREE_TUPLE, 3, 0, 0.0, String(""))
    for k in range(3):  # small-loop(three sides)
        three.node(TREE_LIST, 1, 0, 0.0, String(""))
        three.node(SCHEMA_VALUE_INT, 0, Int64(k), Float64(k), String(""))
    var refused = False
    try:
        _ = tree_fold_words(three.value(), False)
    except error:
        refused = String(error).find("exactly train and test") >= 0
    require(refused, "a fold of three sides was not refused in scikit-learn's words")
    # a fold of ONE side, [([0, 1, 2],)]: what the Mojo adapter's FoldPairs hands over for a trains / tests length
    # mismatch (its forms test checks the TREE it sends); the refusal is the core's, here
    var one = _Tree()
    one.node(TREE_LIST, 1, 0, 0.0, String(""))
    one.node(TREE_TUPLE, 1, 0, 0.0, String(""))
    one.node(TREE_LIST, 3, 0, 0.0, String(""))
    for k in range(3):  # small-loop(one side's three rows)
        one.node(SCHEMA_VALUE_INT, 0, Int64(k), Float64(k), String(""))
    var one_refused = False
    try:
        _ = tree_fold_words(one.value(), False)
    except error:
        one_refused = String(error).find("exactly train and test") >= 0
    require(one_refused, "a fold of one side was not refused in scikit-learn's words")


def _param(int_text: String, float_text: String) -> SchemaParam:
    var p = SchemaParam(String("p"), 0)
    p.kind_texts = [int_text.copy(), float_text.copy(), String(""), String(""), String("")]
    return p^


def _untyped(x: Float64) -> SchemaValue:
    return SchemaValue(SCHEMA_VALUE_FLOAT, x, UNTYPED_MARK, String(""))


def test_untyped_whole_float_resolves_by_param() raises:
    var both = _param(String(""), String(""))  # int|float: max_features
    var three = untyped_resolve(both, _untyped(3.0))
    require(three.kind == SCHEMA_VALUE_INT and three.integer == 3, "3.0 for an int|float param is not the int 3")
    var one = untyped_resolve(both, _untyped(1.0))
    require(one.kind == SCHEMA_VALUE_FLOAT and one.number == 1.0 and one.integer == 0,
            "1.0 for an int|float param is not the fraction 1.0")
    var half = untyped_resolve(both, _untyped(2.5))
    require(half.kind == SCHEMA_VALUE_FLOAT, "2.5 was made an int")
    var ints = _param(String(""), String("TypeError: an int"))  # int only: n_neighbors
    var one_int = untyped_resolve(ints, _untyped(1.0))
    require(one_int.kind == SCHEMA_VALUE_INT and one_int.integer == 1, "1.0 for an int-only param is not the int 1")
    var floats = _param(String("TypeError: a float"), String(""))  # float only: alpha
    var two = untyped_resolve(floats, _untyped(2.0))
    require(two.kind == SCHEMA_VALUE_FLOAT and two.number == 2.0, "2.0 for a float-only param is not a float")


def test_container_rows_width_and_items() raises:
    require(container_row_width(0, 1, 0) == 2, "a flat read is not read in pairs")
    require(container_row_width(0, 2, 4) == 4, "a matrix read is not read by its rows")
    require(container_row_width(3, 1, 0) == 3, "a stated width was not taken")
    var as_int = container_item(String("0"), 7.0, 0, False, SCHEMA_ITEM_INT)
    require(as_int.dtype == MEMBER_I64 and as_int.rank == 0, "an int item is not a rank-0 int64")
    var word = as_int.data.unsafe_ptr().unsafe_bitcast[Int64]()[]
    _ = as_int^  # (lane cxc-checks, 2026-12-11) the load above goes through its data's address
    require(word == 7, "the int item is " + String(word))
    var as_bool = container_item(String("1"), 0.0, 0, True, SCHEMA_ITEM_BOOL)
    require(as_bool.dtype == 16 and as_bool.data[0] == 0, "a zero is not the bool False")
    var as_read = container_item(String("2"), 0.25, 0, False, -1)
    var x = as_read.data.unsafe_ptr().unsafe_bitcast[Float64]()[]
    require(as_read.dtype == MEMBER_F64 and x == 0.25, "a float read as read is not its float64")


def test_array_contiguous_copies_any_layout() raises:
    # thin-core audit (adapters-thin remainder 4): a column-major 2 x 3 int32 matrix [[1, 2, 3], [4, 5, 6]] stored
    # [1, 4, 2, 5, 3, 6] (strides 4, 8) and a reversed vector (stride -4) copied into C order by the core
    var stored: List[Int32] = [1, 4, 2, 5, 3, 6]
    var desc = List[Int64](length=22, fill=Int64(0))
    desc[0] = Int64(Int(stored.unsafe_ptr()))
    desc[1] = Int64(MEMBER_I32)
    desc[2] = 2
    desc[6] = 2
    desc[7] = 3
    desc[14] = 4
    desc[15] = 8
    var need = array_contiguous_bytes(Int(desc.unsafe_ptr()))
    require(need == 24, "a 2 x 3 int32 copy needs " + String(need) + " bytes, not 24")
    var out = List[Int32](length=6, fill=Int32(0))
    array_contiguous(Int(desc.unsafe_ptr()), Int(out.unsafe_ptr()), 24)
    for i in range(6):  # small-loop(the fixture's six elements)
        require(out[i] == Int32(i + 1), "C-order element " + String(i) + " is " + String(out[i]))
    var back = List[Int64](length=22, fill=Int64(0))  # [6, 5, 4] read from the last element with stride -4
    back[0] = Int64(Int(stored.unsafe_ptr()) + 5 * 4)
    back[1] = Int64(MEMBER_I32)
    back[2] = 1
    back[6] = 3
    back[14] = -4
    var rev = List[Int32](length=3, fill=Int32(0))
    array_contiguous(Int(back.unsafe_ptr()), Int(rev.unsafe_ptr()), 12)
    require(rev[0] == 6 and rev[1] == 3 and rev[2] == 5, "the reversed vector copied as " + String(rev[0]) + ", "
            + String(rev[1]) + ", " + String(rev[2]))
    var refused = False
    try:
        array_contiguous(Int(desc.unsafe_ptr()), Int(out.unsafe_ptr()), 20)
    except error:
        refused = String(error).find("needs 24 bytes") >= 0
    _ = out^
    require(refused, "a short dst was not refused in words")
    _ = len(stored)  # read through the descriptors above
    _ = len(desc)
    _ = len(back)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
