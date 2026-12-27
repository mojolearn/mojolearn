# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NESTED VALUE OF THE CALLER'S LANGUAGE, READ BY THE CORE (lane core-params, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md
rows 11, 12, 18). The adapters wrote three formats of their own for values the C wire had no kind for: the Python
adapter JSON-encoded a Worker's (host, port) pair, expected_commits, a checkpoint dict, a check's data / fit_params /
parameters and the non-array part of a state dict (`_json.dumps`, _runtime.py:1847, 2645, 2917, 4660, 5042); it checked
a param_grid's shape in its own words and sent it entry by entry (`_grids`, _runtime.py:2688); it lifted torch's param
groups ({'params': [arrays], **options}) into ParamGroup objects with their array counts (`_held_groups`, `_lift_dicts`,
_runtime.py:1656-1679). Now the adapter LAYS ITS VALUE OUT as one TREE value (the walk of its own value, as the digest
walk) and the core decides everything else here:

  SCHEMA_VALUE_TREE 16 (C MOJOLEARN_VALUE_TREE 16, ABI 14; WIRING of core-params-RESULT.md): n NODES pre-order. `exact`
  2n int64 words (node j: exact[2j] = its kind | (its child count << 8); exact[2j+1] an INT's exact value, an
  ESTIMATOR's handle, an ARRAY's position in the call's array block, else 0), `numbers` n doubles (a FLOAT's or BOOL's
  value), `texts` n texts (a TEXT node's text; "" for any other), `integer` n. Node kinds: SCHEMA_VALUE_INT 0, _FLOAT 1,
  _BOOL 2, _TEXT 3, _NONE 4, _ESTIMATOR 8, TREE_LIST 20, TREE_TUPLE 21, TREE_DICT 22 (its child count ENTRIES follow,
  each a key node then its value node), TREE_ARRAY 23 (an array of the call's block, by position).

  tree_check(value)                      the layout is whole (lengths, every subtree inside the n nodes), once per value
  tree_json_text(value)                  THE JSON TEXT of a TREE, TEXTS, DICT, NUMBERS, INTEGERS or scalar value (row 11:
                                         the JSON writer is the core's, core/native_json_value.mojo's JsonDoc and
                                         `json_write`: one writer)
  member_param_json_texts(e, keys, values)
                                         every value given to a param the schema marks "json_text" made its JSON text,
                                         before the construct stage (row 11; a TEXT value is the JSON text or a path, as
                                         given)
  tree_grid_entries(value, param, ...)   a whole param_grid / param_distributions (a dict of candidate lists or a list of
                                         them): its shape checked in the old package's words, each candidate a named value
                                         (row 18)
  tree_param_groups(value, ...)          torch's param groups: each dict's options, its 'params' array count (row 12)

Cost: once per construction, set_params, grid or call that GIVES such a value, over its nodes; a construction with no
such value pays one compare per given value (`member_param_json_texts`: one flag read per param of a json_text value
only). Nothing per row or per step. Serial by nature: one small value, its nodes in order.
"""
from core.member_schema_types import (
    SchemaValue, SchemaEstimator, SchemaNested, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE, SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT,
    SCHEMA_VALUE_ESTIMATOR, SCHEMA_DICT_NAMES,
)
from core.native_json_value import (
    JsonDoc, json_add_null, json_add_bool, json_add_int, json_add_float, json_add_string, json_add_array,
    json_add_object, json_push, json_put, json_write, json_add_number,
)
from core.member_schema_text import schema_float_repr
from core.member_untyped import UNTYPED_MARK  # lane core8: an untyped FLOAT leaf (thin6-g2 FOR 4)
from core.member_untyped import UNTYPED_WIDE_INT_NUMBER, wide_int_low_word  # an integer outside int64 in a TREE
from std.math import nan
from std.memory import bitcast
from core.member_state_table import member_state_find, member_state_find_held, MEMBER_STATE_LIBRARY
from core.member_host_make import member_host_nested  # (2026-12-27: the construction half of the host door)

#: the wire and core kind of a nested value (C MOJOLEARN_VALUE_TREE; WIRING: decoded by capi `_c_named`)
comptime SCHEMA_VALUE_TREE = 16
#: the container node kinds of a TREE (its scalar nodes are SCHEMA_VALUE_INT .. _NONE and _ESTIMATOR)
comptime TREE_LIST = 20
comptime TREE_TUPLE = 21
comptime TREE_DICT = 22
comptime TREE_ARRAY = 23
#: lane adapters-thin (row 6, capi MOJOLEARN_TREE_BYTES .. _OTHER): the leaves any value needs (digest's TREE): bytes (its
#: text the lower-case hex of the bytes), an int outside int64 (its decimal text), an OBJECT (its text the class name; a
#: DICT's entries follow), any other value (its text the type's name). The digest's structure writer reads them
#: (core/runtime_digest_value.mojo `digest_structure_of_tree`); a BIGINT is also read as a setting value
#: (`tree_node_value`: the one wide-integer rule); every other TREE reader refuses them in its words
comptime TREE_BYTES = 24
comptime TREE_BIGINT = 25
comptime TREE_RECORD = 26
comptime TREE_OTHER = 27
#: lane w885 (capi MOJOLEARN_TREE_TENSOR): a tensor of an ops Session inside a nested value, word 2 its handle: told from
#: a number where a call takes either (a session's function: autograd/function_bind.mojo; load_weights' names). Every
#: other TREE reader refuses it in its words
comptime TREE_TENSOR = 28
#: the deepest nesting a TREE may have (the JSON writer's own bound, core/native_json_value.mojo _JSON_DEPTH)
comptime _TREE_DEPTH = 128


def tree_kind(value: SchemaValue, j: Int) -> Int:
    """Node j's kind (its word's low byte)."""
    return Int(value.exact[2 * j]) & 255


def tree_count(value: SchemaValue, j: Int) -> Int:
    """Node j's child count (a DICT's: its entries)."""
    return Int(value.exact[2 * j]) >> 8


def tree_word(value: SchemaValue, j: Int) -> Int64:
    """Node j's second word (an INT's exact value, an ESTIMATOR's handle, an ARRAY's block position)."""
    return value.exact[2 * j + 1]


def _container(kind: Int) -> Bool:
    return kind == TREE_LIST or kind == TREE_TUPLE or kind == TREE_DICT


def tree_end(value: SchemaValue, j: Int) raises -> Int:
    """The node after node j's whole subtree (a count of the children still owed, no recursion). Refused when the
    subtree runs past the n nodes."""
    var n = len(value.numbers)
    var owed = 1
    var at = j
    while owed > 0:  # small-loop(the nodes of one subtree of a caller's value)
        if at >= n:
            raise Error("ValueError: mojolearn core C API: a TREE value's node " + String(j) + " has more children "
                + "than its " + String(n) + " nodes hold")
        owed -= 1
        var kind = tree_kind(value, at)
        var count = tree_count(value, at)
        if count < 0:
            raise Error("ValueError: mojolearn core C API: a TREE value's node " + String(at) + " has a negative count")
        if kind == TREE_DICT or kind == TREE_RECORD:  # (lane adapters-thin: a RECORD's entries as a DICT's)
            owed += 2 * count
        elif kind == TREE_LIST or kind == TREE_TUPLE:
            owed += count
        if owed > n:  # (a count near 2^55 a node: refused before the sum can wrap past the test above)
            raise Error("ValueError: mojolearn core C API: a TREE value's node " + String(at) + " says more children "
                + "than its " + String(n) + " nodes hold")
        at += 1
    return at


def tree_check(value: SchemaValue) raises:
    """A TREE's layout is whole: 2n words, n numbers, n texts, and the root's subtree is exactly the n nodes. Once per
    value."""
    var n = len(value.numbers)
    if n == 0 or len(value.exact) != 2 * n or len(value.texts) != n:
        raise Error("ValueError: mojolearn core C API: a TREE value holds " + String(n) + " nodes, "
            + String(len(value.exact)) + " node words and " + String(len(value.texts)) + " texts (2n words, n texts)")
    if tree_end(value, 0) != n:
        raise Error("ValueError: mojolearn core C API: a TREE value's root holds fewer nodes than the value gives")


def _number_text(x: Float64) -> String:
    """A number as JSON writes a Python key: an integral float as Python's int would be if it was one (DICT keys travel as
    float64), else Python's float repr."""
    if x == x and x - x == 0.0 and x > -9.0e15 and x < 9.0e15 and Float64(Int(x)) == x:
        return String(Int(x))
    return schema_float_repr(x)


def _key_text(value: SchemaValue, j: Int) raises -> String:
    """A dict key as json.dumps writes it: a text as it is; an int, a float, a bool or None as Python's json turns them
    into texts; anything else refused in Python's json words."""
    var kind = tree_kind(value, j)
    if kind == SCHEMA_VALUE_TEXT:
        return value.texts[j].copy()
    if kind == SCHEMA_VALUE_INT:
        return String(Int(tree_word(value, j)))
    if kind == SCHEMA_VALUE_FLOAT and _row_node(value, j):
        return String(Int(value.numbers[j]))  # lane core9: an untyped whole double, as Python's int key
    if kind == SCHEMA_VALUE_FLOAT:
        return schema_float_repr(value.numbers[j])
    if kind == SCHEMA_VALUE_BOOL:
        return String("true") if value.numbers[j] != 0.0 else String("false")
    if kind == SCHEMA_VALUE_NONE:
        return String("null")
    raise Error("TypeError: keys must be str, int, float, bool or None, not " + _kind_name(kind))


def _kind_name(kind: Int) -> String:
    """The Python type name of a node kind, for Python's json refusal words."""
    if kind == TREE_LIST:
        return String("list")
    if kind == TREE_TUPLE:
        return String("tuple")
    if kind == TREE_DICT:
        return String("dict")
    if kind == TREE_ARRAY:
        return String("ndarray")
    if kind == TREE_TENSOR:
        return String("Tensor")
    if kind == SCHEMA_VALUE_ESTIMATOR:
        return String("estimator")
    return String("object")


def _tree_doc(value: SchemaValue, mut doc: JsonDoc) raises -> Int:
    """The TREE as a JsonDoc (its root node). One pass over the nodes with a stack of open containers: no
    recursion."""
    var n = len(value.numbers)
    var open_node = List[Int]()
    var open_left = List[Int]()      # children still owed (a DICT: 2 per entry, its key first)
    var open_dict = List[Bool]()
    var open_key = List[String]()    # a DICT's key waiting for its value
    var root = -1
    for j in range(n):  # small-loop(the nodes of one caller's value, once per construction or call)
        var kind = tree_kind(value, j)
        var top = len(open_node) - 1
        if top >= 0 and open_dict[top] and open_left[top] % 2 == 0:
            # a DICT entry's key (json.dumps' key rule)
            open_key[top] = _key_text(value, j)
            open_left[top] -= 1
            continue
        var node: Int
        if kind == SCHEMA_VALUE_INT:
            node = json_add_int(doc, Int(tree_word(value, j)))
        elif kind == SCHEMA_VALUE_FLOAT and _row_node(value, j):
            # lane core9 (thin8-g2 FOR core9 5): an untyped whole double (R / MATLAB) is written as Python's int
            node = json_add_int(doc, Int(value.numbers[j]))
        elif kind == SCHEMA_VALUE_FLOAT:
            node = json_add_float(doc, value.numbers[j])
        elif kind == SCHEMA_VALUE_BOOL:
            node = json_add_bool(doc, value.numbers[j] != 0.0)
        elif kind == SCHEMA_VALUE_TEXT:
            node = json_add_string(doc, value.texts[j])
        elif kind == TREE_BIGINT:
            # an integer outside int64 (the one wide-integer form): json.dumps writes its digits; the spelling is
            # checked once (`wide_int_low_word` refuses one that is not decimal digits)
            _ = wide_int_low_word(value.texts[j], String("a JSON value"))
            node = json_add_number(doc, value.texts[j])
        elif kind == SCHEMA_VALUE_NONE:
            node = json_add_null(doc)
        elif kind == TREE_LIST or kind == TREE_TUPLE:
            node = json_add_array(doc)
        elif kind == TREE_DICT:
            node = json_add_object(doc)
        else:
            # Python's json.dumps of an array or an estimator object
            raise Error("TypeError: Object of type " + _kind_name(kind) + " is not JSON serializable")
        if top < 0:
            root = node
        elif open_dict[top]:
            json_put(doc, open_node[top], open_key[top], node)
            open_left[top] -= 1
        else:
            json_push(doc, open_node[top], node)
            open_left[top] -= 1
        if _container(kind):
            if len(open_node) >= _TREE_DEPTH:
                raise Error("ValueError: mojolearn core C API: a TREE value nests deeper than " + String(_TREE_DEPTH))
            open_node.append(node)
            open_left.append(2 * tree_count(value, j) if kind == TREE_DICT else tree_count(value, j))
            open_dict.append(kind == TREE_DICT)
            open_key.append(String(""))
        while len(open_node) > 0 and open_left[len(open_node) - 1] == 0:  # small-loop(the containers closed here)
            _ = open_node.pop()
            _ = open_left.pop()
            _ = open_dict.pop()
            _ = open_key.pop()
    return root


def _flat_doc(value: SchemaValue, mut doc: JsonDoc) raises -> Int:
    """The JsonDoc of a flat value the C wire already carries: TEXTS (a list of texts), INTEGERS (a list of ints),
    NUMBERS / ARRAY (a list of floats; a matrix as a list of rows), DICT (text or numeric keys; numbers or, ABI 13,
    texts as values), INT / FLOAT / BOOL / NONE."""
    var kind = value.kind
    if kind == SCHEMA_VALUE_TEXT and len(value.texts) > 0:
        var root = json_add_array(doc)
        for k in range(len(value.texts)):  # small-loop(the items of one value)
            json_push(doc, root, json_add_string(doc, value.texts[k]))
        return root
    if len(value.exact) > 0 and (kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY):
        return _rows_doc(value, doc, True)
    if kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY:
        return _rows_doc(value, doc, False)
    if kind == SCHEMA_VALUE_DICT:
        var root = json_add_object(doc)
        var text_keys = len(value.keys) > 0
        var count = len(value.keys) if text_keys else len(value.numbers) // 2
        for k in range(count):  # small-loop(the entries of one dict value)
            var key = value.keys[k].copy() if text_keys else _number_text(value.numbers[k])
            var at = k if text_keys else count + k
            var node: Int
            if len(value.texts) == count and value.texts[k].byte_length() > 0:
                node = json_add_string(doc, value.texts[k])  # ABI 13: a text value
            else:
                node = json_add_float(doc, value.numbers[at])
            json_put(doc, root, key, node)
        return root
    if kind == SCHEMA_VALUE_INT:
        return json_add_int(doc, Int(value.integer))
    if kind == SCHEMA_VALUE_FLOAT:
        return json_add_float(doc, value.number)
    if kind == SCHEMA_VALUE_BOOL:
        return json_add_bool(doc, value.number != 0.0)
    if kind == SCHEMA_VALUE_NONE:
        return json_add_null(doc)
    raise Error("TypeError: Object of type " + _kind_name(kind) + " is not JSON serializable")


def _rows_doc(value: SchemaValue, mut doc: JsonDoc, exact: Bool) raises -> Int:
    """A NUMBERS / ARRAY / INTEGERS value as a JSON list (a matrix: a list of rows), its elements as given."""
    var count = len(value.exact) if exact else len(value.numbers)
    var root = json_add_array(doc)
    var cols = value.cols
    var row = root
    for k in range(count):  # small-loop(the elements of one setting-sized value)
        if cols > 0 and k % cols == 0:
            row = json_add_array(doc)
            json_push(doc, root, row)
        var node = json_add_int(doc, Int(value.exact[k])) if exact else json_add_float(doc, value.numbers[k])
        json_push(doc, row, node)
    return root


def tree_json_text(value: SchemaValue) raises -> String:
    """THE JSON TEXT of a value given where the core reads JSON text (row 11; the adapters' `json.dumps` moved here): a
    TREE through its nodes, a flat value as above. Written by core/native_json_value.mojo `json_write` (the one JSON
    writer). Once per such value."""
    var doc = JsonDoc()
    var root: Int
    if value.kind == SCHEMA_VALUE_TREE:
        tree_check(value)
        root = _tree_doc(value, doc)
    else:
        root = _flat_doc(value, doc)
    var bytes = List[UInt8]()
    json_write(doc, root, bytes)
    return String(from_utf8=bytes)


comptime _HEX_DIGITS = "0123456789abcdef"


def _put_hex(mut out: List[UInt8], bytes: Span[UInt8, _]):
    """Each byte as two lower-case hex digits (the structure grammar's hex)."""
    var digits = _HEX_DIGITS.as_bytes()
    for b in range(len(bytes)):  # small-loop(the bytes of one text node)
        var v = Int(bytes[b])
        out.append(digits[v >> 4])
        out.append(digits[v & 15])


def _put_text(mut out: List[UInt8], text: String):
    var bytes = text.as_bytes()
    for b in range(len(bytes)):  # small-loop(the bytes of one token)
        out.append(bytes[b])


def tree_digest_structure(value: SchemaValue) raises -> String:
    """THE STRUCTURE TEXT OF A TREE (lane adapters-thin, row 6; capi MOJOLEARN_TREE_BYTES .. _OTHER): digest(value)'s
    value as the one grammar core/runtime_digest_value.mojo reads (N, T / F, i<digits>;, f<16 hex>, s<hex>;, b<hex>;,
    l<n>;, d<n>;, r<hex>;<n>;, a<k>;, o<hex>;), written here from the adapter's TREE instead of by nine adapter encoders.
    The TREE is pre-order with child counts, as the grammar is, so one pass over the nodes writes it: the same text the
    adapters wrote, so the same digest bits. A LIST and a TUPLE are both `l` (the walk hashes them alike); a BYTES node's
    text is its bytes' hex already; an ARRAY node's word is its item index in the digest's array list; an ESTIMATOR node
    (a state handle) is an object with no canonical bytes (`o`, refused by the walk in Python's words). Once per
    digest() call, over its nodes."""
    tree_check(value)
    var n = len(value.numbers)
    var out = List[UInt8](capacity=8 * n)
    for j in range(n):  # small-loop(the nodes of one caller's value, once per digest call)
        var kind = tree_kind(value, j)
        if kind == SCHEMA_VALUE_NONE:
            out.append(UInt8(78))  # N
        elif kind == SCHEMA_VALUE_BOOL:
            out.append(UInt8(84) if value.numbers[j] != 0.0 else UInt8(70))  # T / F
        elif kind == SCHEMA_VALUE_INT:
            _put_text(out, "i" + String(Int(tree_word(value, j))) + ";")
        elif kind == TREE_BIGINT:
            _put_text(out, "i" + value.texts[j] + ";")
        elif kind == SCHEMA_VALUE_FLOAT:
            var bits = bitcast[DType.uint64](value.numbers[j])
            out.append(UInt8(102))  # f, then the 16 hex digits, most significant first
            var digits = _HEX_DIGITS.as_bytes()
            for s in range(15, -1, -1):  # small-loop(the 16 hex digits of one float)
                out.append(digits[Int((bits >> UInt64(4 * s)) & UInt64(15))])
        elif kind == SCHEMA_VALUE_TEXT:
            out.append(UInt8(115))  # s
            # (thin-core audit: every byte, a NUL included: a text with its stated length keeps them, the old bits)
            _put_hex(out, value.texts[j].as_bytes())
            out.append(UInt8(59))
        elif kind == TREE_BYTES:
            if tree_word(value, j) > 0:
                # lane thin3-core (thin3-g3 NEEDS FROM CORE 1): a BYTES leaf with its length holds the RAW bytes; the
                # core writes their lower-case hex (no adapter writes hex text). The same text, so the same bits
                out.append(UInt8(98))  # b
                _put_hex(out, value.texts[j].as_bytes())
                out.append(UInt8(59))
            else:
                _put_text(out, "b" + value.texts[j] + ";")  # the old form: the hex given
        elif kind == TREE_LIST or kind == TREE_TUPLE:
            _put_text(out, "l" + String(tree_count(value, j)) + ";")
        elif kind == TREE_DICT:
            _put_text(out, "d" + String(tree_count(value, j)) + ";")
        elif kind == TREE_RECORD:
            out.append(UInt8(114))  # r
            _put_hex(out, value.texts[j].as_bytes())
            _put_text(out, ";" + String(tree_count(value, j)) + ";")
        elif kind == TREE_ARRAY:
            _put_text(out, "a" + String(Int(tree_word(value, j))) + ";")
        else:
            # TREE_OTHER (its type's name) or an ESTIMATOR node: no canonical bytes; the walk refuses it when it
            # reaches it, in Python's words
            out.append(UInt8(111))  # o
            var other = value.texts[j].copy() if kind == TREE_OTHER else String("estimator")
            _put_hex(out, other.as_bytes())
            out.append(UInt8(59))
            _ = other.byte_length()  # read through the span above
    return String(from_utf8=out)


def _row_node(value: SchemaValue, j: Int) -> Bool:
    """Lane core9 (thin8-g2 FOR core9 5): node j is a fold ROW: an INT, or an untyped FLOAT (R's / MATLAB's double, the
    mark in its second word: `_c_named_into`) whose number is whole, so no adapter tells a whole double from an int."""
    var kind = tree_kind(value, j)
    if kind == SCHEMA_VALUE_INT:
        return True
    if kind != SCHEMA_VALUE_FLOAT or tree_word(value, j) != UNTYPED_MARK:
        return False
    var number = value.numbers[j]
    return number == number and abs(number) < 9.0e15 and Float64(Int64(number)) == number


def _row_of(value: SchemaValue, j: Int) -> Float64:
    """A `_row_node`'s row: an INT's exact word, an untyped FLOAT's whole number."""
    if tree_kind(value, j) == SCHEMA_VALUE_INT:
        return Float64(Int(tree_word(value, j)))
    return value.numbers[j]


def tree_fold_words(value: SchemaValue, base1: Bool) raises -> List[Float64]:
    """EXPLICIT FOLDS GIVEN AS A TREE (lane adapters-thin, rows 7, 8; capi `_c_named_into`'s TREE branch): THE FOLDS
    WORDS [P, n_train..., n_test..., train rows..., test rows...] (core/msel_split_spec_run.mojo
    `msel_listed_sides_of_words` reads them) when the TREE is a non-empty LIST / TUPLE of pairs, each a LIST / TUPLE
    whose items are LISTS / TUPLES of INT nodes (scikit-learn's cv given as [(train, test), ...]); empty when it is any
    other value (the TREE stays a TREE). A pair of other than two sides is refused in origin/main's words. `base1`: the
    rows count from 1 (1 taken off each). Was every adapter's folds detection (Julia _is_fold_pairs, R .ml_is_fold_pairs,
    MATLAB is_fold_pairs, Python _is_fold_pairs) and folds words (C++ / Rust / Go / Lean / Mojo / Python). Once per TREE
    value given by name; a TREE of another shape pays the root's and its first items' kind compares."""
    var out = List[Float64]()
    var n = len(value.numbers)
    if n < 2 or len(value.exact) != 2 * n:
        return out^
    var root = tree_kind(value, 0)
    if root != TREE_LIST and root != TREE_TUPLE:
        return out^
    var pairs = tree_count(value, 0)
    if pairs <= 0:
        return out^
    # a first pass: the shape (pairs of sides of INT nodes) and each side's node range; nothing written yet
    var side_at = List[Int]()      # each side's first INT node, in pair order (train, test per pair)
    var side_len = List[Int]()
    var j = 1
    for _ in range(pairs):  # small-loop(the folds of one cv value)
        if j >= n:
            return List[Float64]()
        var pk = tree_kind(value, j)
        if pk != TREE_LIST and pk != TREE_TUPLE:
            return List[Float64]()
        var sides = tree_count(value, j)
        if sides <= 0:
            return List[Float64]()
        var pair_sides = List[Int]()
        var pair_lens = List[Int]()
        var listed_side = False
        j += 1
        for _ in range(sides):  # small-loop(the sides of one fold)
            if j >= n:
                return List[Float64]()
            var sk = tree_kind(value, j)
            if _row_node(value, j):
                # one row (R's 4L, MATLAB's 4: a language whose one-element vector is a scalar): a side of one row,
                # beside a side that is a list (a pair of two ints is no fold: a nested list of numbers)
                pair_sides.append(j)
                pair_lens.append(1)
                j += 1
                continue
            if sk != TREE_LIST and sk != TREE_TUPLE:
                return List[Float64]()
            listed_side = True
            var items = tree_count(value, j)
            for k in range(items):  # small-loop(one side's rows: shape check only)
                if j + 1 + k >= n or not _row_node(value, j + 1 + k):
                    return List[Float64]()
            pair_sides.append(j + 1)
            pair_lens.append(items)
            j += 1 + items
        if not listed_side:
            return List[Float64]()  # sides of single ints only: a nested list of numbers, no fold
        if sides != 2:
            raise Error("ValueError: each explicit fold must contain exactly train and test indices")
        side_at.append(pair_sides[0])
        side_len.append(pair_lens[0])
        side_at.append(pair_sides[1])
        side_len.append(pair_lens[1])
    if j != n:
        return List[Float64]()
    var shift = Float64(1) if base1 else Float64(0)
    out.append(Float64(pairs))
    for p in range(pairs):  # small-loop(the folds' train counts)
        out.append(Float64(side_len[2 * p]))
    for p in range(pairs):  # small-loop(the folds' test counts)
        out.append(Float64(side_len[2 * p + 1]))
    for which in range(2):  # small-loop(train rows, then test rows)
        for p in range(pairs):  # small-loop(the folds)
            var at = side_at[2 * p + which]
            for k in range(side_len[2 * p + which]):  # native data loop (one side's rows, copied once)
                out.append(_row_of(value, at + k) - shift)
    return out^


def _param_json_text(e: SchemaEstimator, key: String) -> Bool:
    """Whether `key` is a param the schema marks "json_text" (WIRING: SchemaParam.json_text). One pass over the params,
    only for a key whose value is not already a text."""
    for j in range(len(e.params)):  # small-loop(the estimator's parameters)
        if e.params[j].name == key:
            return e.params[j].json_text
    return False


def member_param_json_texts(e: SchemaEstimator, keys: List[String], mut values: List[SchemaValue]) raises:
    """Every value given to a param the schema marks "json_text" made the JSON text the core reads (row 11: a TREE, a
    TEXTS list, a DICT, a NUMBERS / INTEGERS list, an INT / FLOAT / BOOL, as Python's json.dumps writes them). A TEXT
    value (the JSON text itself, a 'host:port' text or a file's path) and None stay as given. In place; the construction
    by name and set_params call it before the construct stage (core/member_host_params.mojo), a function call before its
    reader (WIRING). Once per construction; a value of another kind pays one compare."""
    for k in range(len(values)):  # small-loop(the given values, once per construction)
        var kind = values[k].kind
        if kind == SCHEMA_VALUE_NONE or (kind == SCHEMA_VALUE_TEXT and len(values[k].texts) == 0):
            continue
        if (kind != SCHEMA_VALUE_TREE and kind != SCHEMA_VALUE_DICT and kind != SCHEMA_VALUE_NUMBERS
                and kind != SCHEMA_VALUE_TEXT and kind != SCHEMA_VALUE_INT and kind != SCHEMA_VALUE_FLOAT
                and kind != SCHEMA_VALUE_BOOL and not (kind == SCHEMA_VALUE_ARRAY and len(values[k].exact) > 0)):
            continue
        if not _param_json_text(e, keys[k]):
            continue
        var text = tree_json_text(values[k])
        values[k] = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, text^)


def tree_nested_of(handle: Int64) -> SchemaNested:
    """What an ESTIMATOR node's handle is (the C library's resolver's rule, core/member_state_ops.mojo
    `member_state_nested_of`, which this module cannot import: it imports core/member_host_params.mojo, which imports
    this one): a live state of THIS library, else `SchemaNested()` (refused by the reader in its words). Once per
    ESTIMATOR node."""
    if handle <= 0:
        return SchemaNested()
    try:
        var entry = member_state_find(Int(handle))
        if entry[].library != MEMBER_STATE_LIBRARY:
            return SchemaNested()
        return member_host_nested(entry[].plan, entry[].state, entry[].record, Int(handle))
    except:
        return SchemaNested()


def tree_nested_of_held(handle: Int64) -> SchemaNested:
    """`tree_nested_of`, and also a state whose free was DEFERRED because a holder holds it (lane rt2: a conformal
    class's caller-freed estimator, core/member_state_table.mojo `member_state_find_held`). ONLY for a handle the
    holder's own record already names (its set_params sends that value again, core/member_host_params.mojo
    `_refreshed`): a handle a caller gives anew stays `tree_nested_of`'s strict rule. Once per nested state of a
    value sent again by set_params."""
    if handle <= 0:
        return SchemaNested()
    try:
        var entry = member_state_find_held(Int(handle))
        # (lane capi-root2, item 5: a held state the caller then moved to another library of the process by
        # set_params(device=...) / numeric_mode (capi `_set_params_moved` / `_home`: the same handle, another library's
        # state) is still the holder's: described through ITS plan, so that library's member code reads its state words.
        # Only for a handle the holder already names, as before)
        return member_host_nested(entry[].plan, entry[].state, entry[].record, Int(handle))
    except:
        return SchemaNested()


def tree_node_value(value: SchemaValue, j: Int, what: String) raises -> SchemaValue:
    """Node j as a named value (a grid candidate, a group's option): a scalar as itself, an ESTIMATOR with its nested
    description resolved, a list / tuple of numbers as NUMBERS (INTEGERS when every item is an int: Python's tuple of
    ints), of texts as TEXTS, a dict of numbers or texts as a DICT (text keys) or of numbers by numbers (numeric keys).
    Anything deeper is refused in words naming `what`."""
    var kind = tree_kind(value, j)
    if kind == SCHEMA_VALUE_INT:
        return SchemaValue(SCHEMA_VALUE_INT, 0.0, tree_word(value, j), String(""))
    if kind == SCHEMA_VALUE_FLOAT and tree_word(value, j) == UNTYPED_MARK:
        # lane core8 (thin6-g2 FOR 4): an R / MATLAB double marked untyped (capi `_c_named_into`): a FLOAT still
        # marked, resolved by the nested parameter's value type where it meets it (core/member_untyped.mojo)
        return SchemaValue(SCHEMA_VALUE_FLOAT, value.numbers[j], UNTYPED_MARK, String(""))
    if kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        return SchemaValue(kind, value.numbers[j], String(""))
    if kind == SCHEMA_VALUE_TEXT:
        return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.texts[j].copy())
    if kind == TREE_BIGINT:
        # THE ONE WIDE-INTEGER RULE inside a TREE (a grid candidate, a group's option): the same marked value an
        # integer outside int64 is at the top level (capi `_c_named_into`): its spelling, its low word taken by the
        # core (core/member_untyped.mojo `wide_int_low_word`), resolved by the nested parameter where it meets it.
        # Was: Python sent a TEXT node here and a BIGINT for digest only, C++ / Go / Rust / Julia a TEXT, MATLAB's
        # digest a saturated INT
        var wide = SchemaValue(SCHEMA_VALUE_TEXT, UNTYPED_WIDE_INT_NUMBER, UNTYPED_MARK, value.texts[j].copy())
        wide.cols = Int(wide_int_low_word(value.texts[j], what))
        return wide^
    if kind == SCHEMA_VALUE_NONE:
        return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    if kind == SCHEMA_VALUE_ESTIMATOR:
        var handles: List[Int64] = [tree_word(value, j)]
        var est = SchemaValue(SCHEMA_VALUE_ESTIMATOR, handles^, List[String]())
        est.nested.append(tree_nested_of(tree_word(value, j)))
        return est^
    var count = tree_count(value, j)
    if kind == TREE_LIST or kind == TREE_TUPLE:
        var numbers = List[Float64](capacity=count)
        var ints = List[Int64](capacity=count)
        var texts = List[String]()
        var all_int = True
        var all_text = count > 0
        var all_number = True
        for c in range(count):  # small-loop(the items of one candidate)
            var at = j + 1 + c
            var ck = tree_kind(value, at)
            if ck == SCHEMA_VALUE_TEXT:
                texts.append(value.texts[at].copy())
                all_number = False
                all_int = False
                continue
            all_text = False
            if ck == SCHEMA_VALUE_INT:
                numbers.append(Float64(Int(tree_word(value, at))))
                ints.append(tree_word(value, at))
            elif ck == SCHEMA_VALUE_FLOAT:
                numbers.append(value.numbers[at])
                all_int = False
            else:
                all_number = False
                all_int = False
        if all_text:
            var joined = String("")
            for t in range(len(texts)):  # small-loop(the texts of one candidate)
                if t > 0:
                    joined += chr(31)
                joined += texts[t]
            var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
            listed.texts = texts^
            return listed^
        if not all_number:
            raise Error("TypeError: mojolearn core C API: " + what + " holds a list that is neither numbers nor texts")
        var tuple_value = SchemaValue(numbers^)
        if all_int and count > 0:
            tuple_value.exact = ints^  # Python's tuple of ints, exact (the INTEGERS form)
        return tuple_value^
    if kind == TREE_DICT:
        var keys = List[String]()
        var nums = List[Float64]()
        var key_nums = List[Float64]()
        var vals = List[Float64]()
        var texts = List[String]()
        var any_text = False
        var text_keys = True
        var at = j + 1
        for c in range(count):  # small-loop(the entries of one candidate dict)
            var kk = tree_kind(value, at)
            var vk = tree_kind(value, at + 1)
            if kk == SCHEMA_VALUE_TEXT:
                keys.append(value.texts[at].copy())
            elif kk == SCHEMA_VALUE_INT or kk == SCHEMA_VALUE_FLOAT:
                text_keys = False
                key_nums.append(Float64(Int(tree_word(value, at))) if kk == SCHEMA_VALUE_INT else value.numbers[at])
            else:
                raise Error("TypeError: mojolearn core C API: " + what + " holds a dict whose keys are neither texts "
                    + "nor numbers")
            if vk == SCHEMA_VALUE_TEXT:
                any_text = True
                texts.append(value.texts[at + 1].copy())
                vals.append(nan[DType.float64]())  # NaN for a text value (ABI 13's DICT form)
            elif vk == SCHEMA_VALUE_INT:
                texts.append(String(""))
                vals.append(Float64(Int(tree_word(value, at + 1))))
            elif vk == SCHEMA_VALUE_FLOAT or vk == SCHEMA_VALUE_BOOL:
                texts.append(String(""))
                vals.append(value.numbers[at + 1])
            else:
                raise Error("TypeError: mojolearn core C API: " + what + " holds a dict whose values are neither "
                    + "numbers nor texts")
            at = tree_end(value, at + 1)
        if text_keys and len(key_nums) == 0:
            var d = SchemaValue(SCHEMA_VALUE_DICT, vals^, 0, keys^)
            if any_text:
                d.texts = texts^
            # lane w80-r-adapter: a candidate dict of an R grid keeps its NAMES mark (the DICT node's word 2 = 1,
            # core/member_schema.mojo `_tree_dict`'s rule; core/member_schema_types.mojo SCHEMA_DICT_NAMES)
            if count > 0 and tree_word(value, j) == 1:
                d.integer = SCHEMA_DICT_NAMES
            return d^
        if len(keys) > 0 or any_text:
            raise Error("TypeError: mojolearn core C API: " + what + " holds a dict mixing text and number keys, "
                + "or numeric keys with text values")
        for v in range(len(vals)):  # small-loop(numeric keys: n keys then n values)
            key_nums.append(vals[v])
        return SchemaValue(SCHEMA_VALUE_DICT, key_nums^, 0, List[String]())
    raise Error("TypeError: mojolearn core C API: " + what + " is a " + _kind_name(kind) + ", which is no setting value")


struct TreeGridEntry(Copyable, Movable):
    """One (dict, key) entry of a whole grid: its dict's index, the key and its candidate values."""
    var grid: Int
    var key: String
    var candidates: List[SchemaValue]

    def __init__(out self, grid: Int, var key: String, var candidates: List[SchemaValue]):
        self.grid = grid
        self.key = key^
        self.candidates = candidates^


def tree_grid_entries(value: SchemaValue, param: String) raises -> List[TreeGridEntry]:
    """A WHOLE param_grid / param_distributions (row 18; was the Python adapter's `_grids` and the Julia / R / MATLAB
    copies): one dict of candidate lists, or a list (or tuple) of them; each entry's candidates a list or a tuple (a dict
    gives its keys, as Python iterates it). Refused in the old package's words: "<param>: a grid is a dict of candidate
    lists, or a list of them" and "<param>: the candidates of <key> are a list or a tuple" (TypeError). The candidates
    are named values (`tree_node_value`); the nested estimator's schema checks them (core/member_host_door.mojo
    `member_host_grid`). Once per grid."""
    tree_check(value)
    var out = List[TreeGridEntry]()
    var dicts = List[Int]()  # the DICT nodes, in order
    var root = tree_kind(value, 0)
    if root == TREE_DICT:
        dicts.append(0)
    elif root == TREE_LIST or root == TREE_TUPLE:
        var at = 1
        for _ in range(tree_count(value, 0)):  # small-loop(the dicts of one grid)
            if tree_kind(value, at) != TREE_DICT:
                raise Error("TypeError: " + param + ": a grid is a dict of candidate lists, or a list of them")
            dicts.append(at)
            at = tree_end(value, at)
    else:
        raise Error("TypeError: " + param + ": a grid is a dict of candidate lists, or a list of them")
    for d in range(len(dicts)):  # small-loop(the dicts of one grid)
        var at = dicts[d] + 1
        for _ in range(tree_count(value, dicts[d])):  # small-loop(the keys of one dict)
            if tree_kind(value, at) != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: " + param + ": a grid is a dict of candidate lists, or a list of them")
            var key = value.texts[at].copy()
            var cands = at + 1
            var ck = tree_kind(value, cands)
            var candidates = List[SchemaValue]()
            if ck == TREE_LIST or ck == TREE_TUPLE:
                var c = cands + 1
                for _ in range(tree_count(value, cands)):  # small-loop(the candidates of one key)
                    candidates.append(tree_node_value(value, c, param + "'s candidate of " + key))
                    c = tree_end(value, c)
            elif ck == TREE_DICT:
                var c = cands + 1
                for _ in range(tree_count(value, cands)):  # small-loop(a dict's keys, as Python iterates it)
                    candidates.append(tree_node_value(value, c, param + "'s candidate of " + key))
                    c = tree_end(value, tree_end(value, c))
            else:
                raise Error("TypeError: " + param + ": the candidates of " + key + " are a list or a tuple")
            out.append(TreeGridEntry(d, key^, candidates^))
            at = tree_end(value, cands)
    return out^


def tree_grid_listed(value: SchemaValue) -> Bool:
    """Whether a whole grid was given as a LIST (or tuple) of dicts, even of one (lane audit-move-a, core-params' doubt
    (c): the old package's get_params answered the caller's own object, so a list of one dict reads back as a list,
    not as its dict). The record keeps it beside grid_dicts (WIRING) for `tree_grid_value`. One word read per grid."""
    if value.kind != SCHEMA_VALUE_TREE or len(value.exact) < 2:
        return False
    var root = tree_kind(value, 0)
    return root == TREE_LIST or root == TREE_TUPLE


def tree_grid_value(dicts: List[Int], keys: List[String], counts: List[Int], values: List[SchemaValue],
                    given_listed: Bool = False) raises -> SchemaValue:
    """The grid a record keeps (core/member_schema_state.mojo grid_dicts / _keys / _counts / _values) as the TREE the
    caller gave: one dict when it gave one dict, else a list of dicts (get_params()[param_grid], row 17; `given_listed`
    the record's `tree_grid_listed` of the given grid: a list of one dict stays a list). Candidates of the scalar
    kinds, ESTIMATOR, NUMBERS / INTEGERS (a tuple) and TEXTS; a DICT candidate is answered as its entries. Once per
    read."""
    var exact = List[Int64]()
    var numbers = List[Float64]()
    var texts = List[String]()
    var n_dicts = 0
    for i in range(len(dicts)):  # small-loop(the kept entries)
        if dicts[i] + 1 > n_dicts:
            n_dicts = dicts[i] + 1
    var listed = given_listed or n_dicts != 1
    if listed:
        _node(exact, numbers, texts, TREE_LIST, n_dicts, 0, 0.0, String(""))
    var at_value = 0
    for d in range(n_dicts):  # small-loop(the dicts)
        var in_dict = 0
        for i in range(len(dicts)):  # small-loop(the kept entries)
            if dicts[i] == d:
                in_dict += 1
        _node(exact, numbers, texts, TREE_DICT, in_dict, 0, 0.0, String(""))
        at_value = 0
        for i in range(len(dicts)):  # small-loop(the kept entries, in the order given)
            var first = at_value
            at_value += counts[i]
            if dicts[i] != d:
                continue
            _node(exact, numbers, texts, SCHEMA_VALUE_TEXT, 0, 0, 0.0, keys[i].copy())
            _node(exact, numbers, texts, TREE_LIST, counts[i], 0, 0.0, String(""))
            for c in range(first, first + counts[i]):  # small-loop(the candidates of one key)
                _value_nodes(exact, numbers, texts, values[c])
    var tree = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    tree.kind = SCHEMA_VALUE_TREE
    tree.integer = Int64(len(numbers))
    tree.exact = exact^
    tree.numbers = numbers^
    tree.texts = texts^
    return tree^


def _node(mut exact: List[Int64], mut numbers: List[Float64], mut texts: List[String], kind: Int, count: Int,
          word: Int64, number: Float64, var text: String):
    exact.append(Int64(kind | (count << 8)))
    exact.append(word)
    numbers.append(number)
    texts.append(text^)


def _value_nodes(mut exact: List[Int64], mut numbers: List[Float64], mut texts: List[String], v: SchemaValue) raises:
    """One named value as TREE nodes (the inverse of `tree_node_value`)."""
    if v.kind == SCHEMA_VALUE_INT and len(v.handles) > 0:
        # a RandomStream given as a seed (core/seed_stream.mojo `seed_marked`): answered as it was given
        _node(exact, numbers, texts, SCHEMA_VALUE_ESTIMATOR, 0, v.handles[0], 0.0, String(""))
    elif v.kind == SCHEMA_VALUE_INT:
        _node(exact, numbers, texts, SCHEMA_VALUE_INT, 0, v.integer, v.number, String(""))
    elif v.kind == SCHEMA_VALUE_FLOAT or v.kind == SCHEMA_VALUE_BOOL:
        _node(exact, numbers, texts, v.kind, 0, 0, v.number, String(""))
    elif v.kind == SCHEMA_VALUE_TEXT and len(v.texts) > 0:
        _node(exact, numbers, texts, TREE_LIST, len(v.texts), 0, 0.0, String(""))
        for t in range(len(v.texts)):  # small-loop(the texts of one candidate)
            _node(exact, numbers, texts, SCHEMA_VALUE_TEXT, 0, 0, 0.0, v.texts[t].copy())
    elif v.kind == SCHEMA_VALUE_TEXT:
        _node(exact, numbers, texts, SCHEMA_VALUE_TEXT, 0, 0, 0.0, v.text.copy())
    elif v.kind == SCHEMA_VALUE_NONE:
        _node(exact, numbers, texts, SCHEMA_VALUE_NONE, 0, 0, 0.0, String(""))
    elif v.kind == SCHEMA_VALUE_ESTIMATOR:
        _node(exact, numbers, texts, SCHEMA_VALUE_ESTIMATOR, 0, v.integer, 0.0, String(""))
    elif v.kind == SCHEMA_VALUE_NUMBERS:
        _node(exact, numbers, texts, TREE_TUPLE, len(v.numbers), 0, 0.0, String(""))
        for k in range(len(v.numbers)):  # small-loop(the items of one tuple candidate)
            if len(v.exact) == len(v.numbers):
                _node(exact, numbers, texts, SCHEMA_VALUE_INT, 0, v.exact[k], v.numbers[k], String(""))
            else:
                _node(exact, numbers, texts, SCHEMA_VALUE_FLOAT, 0, 0, v.numbers[k], String(""))
    elif v.kind == SCHEMA_VALUE_DICT:
        var text_keys = len(v.keys) > 0
        var count = len(v.keys) if text_keys else len(v.numbers) // 2
        # lane w80a-r: an R grid's candidate dict answers its NAMES mark as it was given (word 2 = 1,
        # `tree_node_value`'s rule), so get_params()[param_grid] given back reads the same names. One compare a dict
        var names_word = Int64(1) if text_keys and v.integer == SCHEMA_DICT_NAMES else Int64(0)
        _node(exact, numbers, texts, TREE_DICT, count, names_word, 0.0, String(""))
        for k in range(count):  # small-loop(the entries of one dict candidate)
            if text_keys:
                _node(exact, numbers, texts, SCHEMA_VALUE_TEXT, 0, 0, 0.0, v.keys[k].copy())
            else:
                _node(exact, numbers, texts, SCHEMA_VALUE_FLOAT, 0, 0, v.numbers[k], String(""))
            var at = k if text_keys else count + k
            if len(v.texts) == count and v.texts[k].byte_length() > 0:
                _node(exact, numbers, texts, SCHEMA_VALUE_TEXT, 0, 0, 0.0, v.texts[k].copy())
            else:
                _node(exact, numbers, texts, SCHEMA_VALUE_FLOAT, 0, 0, v.numbers[at], String(""))
    else:
        raise Error("TypeError: mojolearn core C API: a kept grid candidate of kind " + String(v.kind)
            + " has no TREE form")


struct TreeGroup(Copyable, Movable):
    """One of torch's param groups: its options (every key but 'params') and how many arrays its 'params' names."""
    var keys: List[String]
    var values: List[SchemaValue]
    var arrays: Int

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.arrays = 0


def tree_param_groups(value: SchemaValue, what: String, mut groups: List[TreeGroup]) raises -> Bool:
    """torch's param groups (row 12; was the Python adapter's `_held_groups` / `_lift_dicts`): a TREE that is a list (or
    tuple) of dicts is one group per dict, its 'params' (a list of arrays, or one array: TREE_ARRAY nodes, which must
    name the call's array block in order 0, 1, ...; or an int / a list of tensor ids, kept as given) counted, every other
    key an option (`tree_node_value`). Answers False (nothing read) for any other value (the param reads it as given).
    Once per such value."""
    if value.kind != SCHEMA_VALUE_TREE:
        return False
    tree_check(value)
    var root = tree_kind(value, 0)
    if root != TREE_LIST and root != TREE_TUPLE:
        return False
    var at = 1
    var next_array = 0
    for _ in range(tree_count(value, 0)):  # small-loop(the groups of one optimizer)
        if tree_kind(value, at) != TREE_DICT:
            if len(groups) == 0:
                return False  # a plain list (of arrays or tensor ids): read as given
            raise Error("TypeError: mojolearn core C API: " + what + ": a list of param groups holds dicts only")
        var group = TreeGroup()
        var e_at = at + 1
        for _ in range(tree_count(value, at)):  # small-loop(the keys of one group)
            if tree_kind(value, e_at) != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: mojolearn core C API: " + what + ": a param group's keys are texts")
            var key = value.texts[e_at].copy()
            var v_at = e_at + 1
            var vk = tree_kind(value, v_at)
            if key == "params" and (vk == TREE_ARRAY or ((vk == TREE_LIST or vk == TREE_TUPLE)
                                                         and tree_count(value, v_at) > 0
                                                         and tree_kind(value, v_at + 1) == TREE_ARRAY)):
                var c = v_at if vk == TREE_ARRAY else v_at + 1
                var n = 1 if vk == TREE_ARRAY else tree_count(value, v_at)
                for _ in range(n):  # small-loop(the arrays of one group)
                    if tree_kind(value, c) != TREE_ARRAY or Int(tree_word(value, c)) != next_array:
                        raise Error("ValueError: mojolearn core C API: " + what + ": a param group's arrays are the "
                            + "call's array block in group order (array " + String(next_array) + " expected)")
                    next_array += 1
                    group.arrays += 1
                    c += 1
                group.keys.append(key^)
                group.values.append(SchemaValue(SCHEMA_VALUE_INT, 0.0, Int64(group.arrays), String("")))
            else:
                group.values.append(tree_node_value(value, v_at, what + "'s group option " + key))
                group.keys.append(key^)
            e_at = tree_end(value, v_at)
        groups.append(group^)
        at = tree_end(value, at)
    return True
