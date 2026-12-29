# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN UNTYPED DOUBLE, READ BY THE PARAMETER'S VALUE TYPE (lane adapters-thin, 2026-12-09; adapters-dedup-INVENTORY rows
25-26; capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED 1024). R and MATLAB have no int literal (8 is a double), so each
adapter decided by hand whether a whole double given to a parameter is an int or a float (r/mojolearn/R/model.R
`.ml_values`, matlab/mojolearn/+mojolearn/private/mojolearn_mex.c `ml_value_of`), from the manifest's value type:

    a WHOLE finite double given to a parameter whose value type takes an int is an INT when the type takes no float or
    |v| > 1, else it stays a FLOAT (max_features = 1 is the fraction 1.0, max_features = 3 the count 3)

That rule now lives here, verbatim, once. The adapter ors MOJOLEARN_VALUE_UNTYPED into the FLOAT kind of a top-level
named value; capi `_c_named_into` decodes it as a FLOAT marked untyped (`integer` = UNTYPED_MARK, a word no FLOAT
carries otherwise: a FLOAT reads `number`); the schema reader resolves it where every given value meets its parameter
(core/member_schema.mojo `_finals`), and get_param answers the resolved kind. The int / float words of the type: the
param's `untyped_rule` (GEN writes it where the stated value type differs from what kind_texts imply), else derived
from kind_texts (INT / FLOAT taken: their text is ""). Inside a TREE each adapter keeps its own reading (open decision 3).

Lane core-asks (2026-12-11, items 2 and 4): the same mark on the four forms Python's adapter chose by reading the
parameter's value type (a byte string, a function's / a type's name, a listed container or a dict, a tuple holding
None: `_untyped_python_forms`), and a FUNCTION's named values resolved by the function's own params once at decode
(capi `_c_named_into` with `untyped_resolve_given`), so every language's untyped value is read by ONE rule here.

Cost: one compare per given value (`untyped_marked`); the rule only for a marked value, once per construction or call.
"""
from core.member_schema_types import SchemaValue, SchemaParam, SchemaEstimator, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.member_schema_types import SCHEMA_VALUE_NUMBERS  # lane core10 (J2: an untyped scalar as a list of one)
from core.member_schema_types import SCHEMA_HOOK  # lane w22-core (JM4: a hook's untyped numeric array)
# lane core-forms (B5): an untyped CONTAINER (a numeric array, a text) read by the parameter's stated value type
from core.member_schema_types import (
    SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_OBJECT, SCHEMA_INTEGERS_BOOLS, SCHEMA_UNTYPED_ARRAY,
    SCHEMA_UNTYPED_LIST, SCHEMA_UNTYPED_TUPLE, SCHEMA_UNTYPED_INTEGERS, SCHEMA_UNTYPED_BOOLS_MASK, SCHEMA_UNTYPED_TEXTS,
    SCHEMA_UNTYPED_STR,
)
# lane core-asks (item 2): a byte string, a dict, a listed container and a function's / type's name, read by the
# parameter's stated value type
from core.member_schema_types import (
    SCHEMA_VALUE_BYTES, SCHEMA_VALUE_CALLABLE, SCHEMA_VALUE_DICT, SCHEMA_VALUE_INT, SCHEMA_VALUE_NONE,
    SCHEMA_UNTYPED_BYTES, SCHEMA_UNTYPED_FUNCTION_NAME, SCHEMA_UNTYPED_TYPE_NAME, SCHEMA_UNTYPED_DICT,
)
# lane w783: a (name, *parameters) tuple given to a parameter that takes a name (`named_tuples_given`)
from core.member_schema_types import SCHEMA_ACCEPT_TEXT, SCHEMA_UNION, SCHEMA_VALUE_BOOL
from core.float_text import schema_float_repr
from std.memory import bitcast

#: the `integer` word of a FLOAT decoded from MOJOLEARN_VALUE_UNTYPED ("uTypedNo" read as bytes; no FLOAT carries it).
#: Lane core-forms (B5): also the word of an untyped NUMBERS / ARRAY / TEXT value (capi `_c_named_into`)
comptime UNTYPED_MARK = Int64(0x7554797065644E6F)
#: The `number` of a marked TEXT that carries an integer outside int64 (capi `_c_named_into`: its decimal spelling in
#: `text`, its low 64 bits in `cols`); every other marked TEXT carries 0.0. Read by `_untyped_container`.
comptime UNTYPED_WIDE_INT_NUMBER = Float64(1.0)
#: lane core-forms (B5): the word of an untyped numeric array given with a BOOL element dtype (a logical vector)
comptime UNTYPED_BOOLS_MARK = Int64(0x7554797065644E62)
#: lane core-asks (item 2): the `integer` word of an untyped CALLABLE that is a FUNCTION given with its name, and of an
#: untyped CALLABLE / OBJECT that is a TYPE (a class, a dtype) given with its name; the name is `keys[0]`
comptime UNTYPED_FUNCTION_MARK = Int64(0x7554797065644E66)
comptime UNTYPED_TYPE_MARK = Int64(0x7554797065644E74)
comptime UNTYPED_BYTEARRAY_MARK = Int64(0x7554797065644E61)
#: lane core-asks (item 2): the TREE words an untyped TREE is read by (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE and
#: MOJOLEARN_TREE_*; core/member_param_tree.mojo names them too, and imports this module, so they are restated here)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22
comptime _TREE_RECORD = 26
#: capi/mojolearn_core.h MOJOLEARN_NONE_NAN_BITS: Python's None inside a NUMBERS value
comptime _NONE_NAN_BITS = UInt64(0x7FF800004E4F4E45)


def wide_int_low_word(spelling: String, what: String) raises -> Int64:
    """THE ONE READING OF AN INTEGER OUTSIDE int64 (capi/mojolearn_core.h MOJOLEARN_VALUE_UNTYPED | INT at the top level,
    MOJOLEARN_TREE_BIGINT inside a TREE): every language sends only its decimal spelling (an optional '-', then the
    digits), and the core takes the low 64 bits from it here, two's complement, the word a `low_bits` parameter
    consumes. Was: each adapter computed the low word itself (Python), sent a TEXT (C++, Go, Rust, Julia, MATLAB),
    saturated it (MATLAB's digest tree), wrapped it silently (Lean) or refused it (R). A spelling that is not one is
    refused in words naming `what`. Once per such value: at most a few dozen digits."""
    var bytes = spelling.as_bytes()
    var start = 1 if len(bytes) > 0 and bytes[0] == 45 else 0
    if len(bytes) <= start:
        raise Error("TypeError: " + what + " holds an integer outside int64 given with no digits")
    var low = UInt64(0)
    for i in range(start, len(bytes)):  # small-loop(the digits of one integer's spelling)
        var d = Int(bytes[i]) - 48
        if d < 0 or d > 9:
            raise Error("TypeError: " + what + " holds an integer outside int64 whose spelling '" + spelling
                + "' is not decimal digits")
        low = low * UInt64(10) + UInt64(d)  # (modulo 2^64: the low word)
    if start == 1:
        low = ~low + UInt64(1)
    return Int64(low)


@always_inline
def untyped_marked(value: SchemaValue) -> Bool:
    """A value decoded from MOJOLEARN_VALUE_UNTYPED, not yet resolved: a FLOAT, or (lane core-forms, B5) a numeric
    container (NUMBERS / ARRAY: a described array of any real, integer or bool dtype) or a TEXT."""
    if value.kind == SCHEMA_VALUE_BYTES:
        return value.integer == UNTYPED_MARK or value.integer == UNTYPED_BYTEARRAY_MARK
    if value.integer == UNTYPED_MARK:
        # (lane core-asks, item 2: a byte string, a dict, a TREE: a listed container or a tuple holding None)
        return (value.kind == SCHEMA_VALUE_FLOAT or value.kind == SCHEMA_VALUE_NUMBERS
                or value.kind == SCHEMA_VALUE_ARRAY or value.kind == SCHEMA_VALUE_TEXT
                or value.kind == SCHEMA_VALUE_DICT or value.kind == _VALUE_TREE)
    if value.integer == UNTYPED_FUNCTION_MARK or value.integer == UNTYPED_TYPE_MARK:
        # (lane core-asks, item 2: a function / a type given with its name)
        return value.kind == SCHEMA_VALUE_CALLABLE or value.kind == SCHEMA_VALUE_OBJECT
    return value.integer == UNTYPED_BOOLS_MARK and (value.kind == SCHEMA_VALUE_NUMBERS
                                                   or value.kind == SCHEMA_VALUE_ARRAY)


def _untyped_container(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """An untyped CONTAINER read by `p`'s stated value type (lane core-forms, B5; the rule R's `.ml_values` and MATLAB's
    `ml_value_of` each kept, merged: where they disagreed R's is taken, see below). Parts: `p.untyped_parts`.
      a TEXT                       a TEXTS list of one where the type takes "texts" and not "str" (MATLAB's rule; R
                                   sends several texts as TEXTS itself), else the TEXT
      a bool array                 INTEGERS marked BOOLS (a mask) where the type takes "integers" / "bools_mask"
      an integer array             INTEGERS (exact) where the type takes an array, list, tuple, integers or a mask
      a real array                 for a mask the float ARRAY it is (the old Python package refused a float array
                                   there in its words, "... got dtype <f8": MATLAB's reading, not R's; audit
                                   core-forms); INTEGERS (each a whole number, else refused) for "integers" /
                                   positions without an array / list / tuple form; else ARRAY where the type takes
                                   "array", NUMBERS where it takes "tuple" / "list"
      anything else                an OBJECT value: the parameter's own kind refusal (in its words) at its stage
    Once per marked value."""
    var parts = p.untyped_parts
    # lane core-asks (item 2): the four forms python_capi `_pack` chose by reading the parameter's value type
    # (`_untyped_python_forms`); one compare each for every other marked value
    if (value.kind == _VALUE_TREE or value.kind == SCHEMA_VALUE_DICT or value.kind == SCHEMA_VALUE_BYTES
            or value.kind == SCHEMA_VALUE_CALLABLE or value.kind == SCHEMA_VALUE_OBJECT):
        return _untyped_python_forms(p, value)
    if value.kind == SCHEMA_VALUE_TEXT:
        # Only the boundary's wide INT carrier sets number to one on a marked TEXT.
        if value.number == UNTYPED_WIDE_INT_NUMBER:
            if p.low_bits > 0:
                var low = Int64(value.cols)
                return SchemaValue(SCHEMA_VALUE_INT, Float64(low), low, value.text.copy())
            # (its spelling, which a seed reader takes exactly; `number` keeps the wide mark so a parameter that takes
            # no such value refuses it in the core's words for an integer outside int64, core/member_schema.mojo
            # `_wide_int_text`, never in a str's)
            return SchemaValue(SCHEMA_VALUE_TEXT, UNTYPED_WIDE_INT_NUMBER, Int64(0), value.text.copy())
        var out = value.copy()
        out.integer = Int64(0)
        if (parts & SCHEMA_UNTYPED_TEXTS) != 0 and (parts & SCHEMA_UNTYPED_STR) == 0:
            var items: List[String] = [value.text.copy()]
            out.texts = items^
        return out^
    var bools = value.integer == UNTYPED_BOOLS_MARK
    var exact = len(value.exact) > 0
    var listy = (parts & (SCHEMA_UNTYPED_ARRAY | SCHEMA_UNTYPED_LIST | SCHEMA_UNTYPED_TUPLE)) != 0
    var mask = (parts & SCHEMA_UNTYPED_BOOLS_MASK) != 0
    var integers = (parts & SCHEMA_UNTYPED_INTEGERS) != 0 or p.positions
    var out = value.copy()
    out.integer = Int64(0)
    if bools and (integers or mask):
        out.integer = Int64(SCHEMA_INTEGERS_BOOLS)
        return out^
    if exact and (listy or integers or mask):
        return out^  # (the INTEGERS form: NUMBERS / ARRAY with its exact elements)
    if not exact and mask:
        # audit core-forms (R and MATLAB disagreed; the old Python package decides: bindings/prep_scprep_native_door.mojo
        # `_column_indices` at 216b2387dc took '|b1' or '<i8' / '<i4' only and refused a float array "TypeError: columns
        # must be a boolean mask or integer column indices, got dtype <f8"): a REAL array given to a mask parameter is the
        # float array it is, refused by the parameter's own reading in those words (x_prep/prep_schema_hooks.mojo
        # `rowtotal_columns_hook`), never turned into indices (the lane had taken R's reading)
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    if not exact and integers and not listy:
        var whole = List[Int64](capacity=len(value.numbers))
        for k in range(len(value.numbers)):  # small-loop(the value's elements, once per marked value)
            var x = value.numbers[k]
            if not (x == x and x >= -9223372036854775808.0 and x < 9223372036854775808.0 and Float64(Int64(x)) == x):
                return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, String("numeric array holding a value that is not a "
                    + "whole number"))
            whole.append(Int64(x))
        out.exact = whole^
        return out^
    var vector = value.cols == 0 or value.cols == len(value.numbers)
    if vector and (parts & (SCHEMA_UNTYPED_TUPLE | SCHEMA_UNTYPED_LIST)) != 0 and (parts & SCHEMA_UNTYPED_ARRAY) != 0 and (
            value.kind == SCHEMA_VALUE_ARRAY):
        # lane w22-core (JM3 of wave23-core-causes-w23-jm: causal.trim_propensity's bounds, "tuple|list|array|str|None",
        # from R / MATLAB came back (None, None), where Julia's NUMBERS tuple was read): a numeric VECTOR given untyped
        # to a parameter that takes a tuple / list as well as an array is the tuple of its numbers, the form Python's
        # (lower, upper) and Julia's Tuple send; a 2-D array stays the ARRAY below. Once per marked value
        out.kind = SCHEMA_VALUE_NUMBERS
        out.cols = 0
        out.exact = List[Int64]()
        return out^
    if (parts & SCHEMA_UNTYPED_ARRAY) != 0:
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    if (parts & (SCHEMA_UNTYPED_TUPLE | SCHEMA_UNTYPED_LIST)) != 0:
        out.kind = SCHEMA_VALUE_NUMBERS
        out.cols = 0
        out.exact = List[Int64]()
        return out^
    # lane w19-core (item 1; w17-jrm cause 1, R / MATLAB adaptive_conformal_interval, linprog x0, ARIMA trend, FastICA
    # fun_args, minmax_clip): a container the stated type takes in no form is the list it is (B5), so the parameter's
    # OWN tuple kind words refuse it, as Python refuses [0.8, 0.9] there (was the generic object refusal, which also
    # read "takes no a numeric array"); its ARRAY words when it states none for a list; the object only when it states
    # neither. Refusal path only, once per marked value
    if len(p.kind_texts) > SCHEMA_VALUE_NUMBERS and p.kind_texts[SCHEMA_VALUE_NUMBERS].byte_length() > 0:
        out.kind = SCHEMA_VALUE_NUMBERS
        out.cols = 0
        out.exact = List[Int64]()
        return out^
    if len(p.kind_texts) > SCHEMA_VALUE_ARRAY and p.kind_texts[SCHEMA_VALUE_ARRAY].byte_length() > 0:
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    if len(p.kind_texts) > SCHEMA_VALUE_ARRAY and p.reads == SCHEMA_HOOK:
        # lane w22-core (JM4 of wave23-core-causes-w23-jm; wave 17 item 1): a parameter read by its own hook, whose kind
        # texts refuse no kind (FastICA's fun_args: the hook reads a dict and fails `.get` on anything else, in Python's
        # words), takes the numeric array as the ARRAY it is, so its hook answers as for Python's ndarray ("'numpy.
        # ndarray' object has no attribute 'get'"); was the generic object refusal. Refusal path only
        out.kind = SCHEMA_VALUE_ARRAY
        out.exact = List[Int64]()
        return out^
    return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, String("numeric array"))


def _subtree_end(value: SchemaValue, j: Int) -> Int:
    """The node after node j's whole subtree of an untyped TREE (core/member_param_tree.mojo `tree_end`'s count of the
    children owed, restated: that module imports this one); -1 when the subtree runs past the nodes (the reader then
    refuses the TREE in its words). Once per root item."""
    var n = len(value.exact) // 2
    var owed = 1
    var at = j
    while owed > 0:  # small-loop(the nodes of one subtree of a caller's value)
        if at >= n or at >= len(value.numbers) or at >= len(value.texts):
            return -1
        owed -= 1
        var word = Int(value.exact[2 * at])
        var kind = word & 255
        var count = word >> 8
        if count < 0:
            return -1
        if kind == _TREE_DICT or kind == _TREE_RECORD:
            owed += 2 * count
        elif kind == _TREE_LIST or kind == _TREE_TUPLE:
            owed += count
        at += 1
    return at


def _root_items(value: SchemaValue, keys_only: Bool, mut items: List[Int]) -> Bool:
    """The nodes of an untyped TREE root's items into `items` (a LIST / TUPLE's children; a DICT's keys with
    `keys_only`), in order. False when the nodes end early (the TREE is then kept for the reader's refusal)."""
    if len(value.exact) < 2:
        return False
    var count = Int(value.exact[0]) >> 8
    var at = 1
    for _ in range(count):  # small-loop(the root's items, once per untyped TREE)
        if at < 0:
            return False
        items.append(at)
        at = _subtree_end(value, at)
        if keys_only and at >= 0:
            at = _subtree_end(value, at)  # (the entry's value)
    return at >= 0


def _listed(value: SchemaValue, items: List[Int]) -> SchemaValue:
    """A list of the untyped TREE's nodes `items` as python_capi `_pack` packed a list (it listed the container first):
    every item an INT or FLOAT leaf, NUMBERS of their float64 values (an empty list too); every item a TEXT leaf, TEXTS
    (their texts joined by chr(31) in `text`, as the C TEXTS decode writes them); else a TREE whose root is a LIST of
    the items' subtrees, as `_pack_tree` laid out a mixed list. Once per such value, over its items."""
    var numbers = List[Float64](capacity=len(items))
    var texts = List[String]()
    var all_numbers = True
    var all_texts = len(items) > 0
    for k in range(len(items)):  # small-loop(the listed items, once per value)
        var j = items[k]
        var kind = Int(value.exact[2 * j]) & 255
        if kind == SCHEMA_VALUE_INT:
            numbers.append(Float64(value.exact[2 * j + 1]))
        elif kind == SCHEMA_VALUE_FLOAT:
            numbers.append(value.numbers[j])
        else:
            all_numbers = False
        if kind == SCHEMA_VALUE_TEXT:
            texts.append(value.texts[j].copy())
        else:
            all_texts = False
    if all_numbers:
        return SchemaValue(numbers^)
    if all_texts:
        var joined = String("")
        for k in range(len(texts)):  # small-loop(the listed texts)
            if k > 0:
                joined += chr(31)
            joined += texts[k]
        var out = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
        out.texts = texts^
        return out^
    var words: List[Int64] = [Int64(_TREE_LIST | (len(items) << 8)), Int64(0)]
    var doubles: List[Float64] = [0.0]
    var node_texts: List[String] = [String("")]
    for k in range(len(items)):  # small-loop(the listed items' subtrees)
        var end = _subtree_end(value, items[k])
        for j in range(items[k], end):  # small-loop(one item's nodes)
            words.append(value.exact[2 * j])
            words.append(value.exact[2 * j + 1])
            doubles.append(value.numbers[j])
            node_texts.append(value.texts[j].copy())
    var n = len(doubles)
    var tree = SchemaValue(_VALUE_TREE, Float64(n), Int64(n), String(""))
    tree.exact = words^
    tree.numbers = doubles^
    tree.texts = node_texts^
    return tree^


def _unmarked(value: SchemaValue) -> SchemaValue:
    """`value` as given, its mark taken off: a TREE's `integer` its node count again, a byte string's its item count,
    any other 0."""
    var out = value.copy()
    if value.kind == _VALUE_TREE:
        out.integer = Int64(len(value.numbers))
    elif value.kind == SCHEMA_VALUE_BYTES:
        out.integer = Int64(len(value.texts))
    else:
        out.integer = Int64(0)
    if value.kind == SCHEMA_VALUE_CALLABLE or value.kind == SCHEMA_VALUE_OBJECT:
        out.keys = List[String]()  # (the name rode in `keys`; the CALLABLE / OBJECT reads its text only)
    return out^


def _untyped_python_forms(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """THE FOUR FORMS python_capi `_pack` chose by reading the parameter's value type (lane core-asks, item 2;
    behind-c-CORE-ENTRIES.md "audit adopt-py" 2 a-d), read here by `p.untyped_parts`. The adapter sends each value as
    its language holds it, marked MOJOLEARN_VALUE_UNTYPED (capi/mojolearn_core.h states the encodings):
      a BYTE STRING (BYTES of one item)  one BYTES item where the type takes "bytes" (from_checkpoint_bytes' encoded);
                                         else the NUMBERS of its byte values where it takes "array" (Python listed
                                         bytes there); else the object "<bytes object>", refused at the parameter's stage
      a FUNCTION or a TYPE given with    the TEXT of its name where the parameter is "callable_by_name" (a function) /
        its name (CALLABLE / OBJECT)     "type_as_name" (a type); else the CALLABLE / OBJECT it is (its repr /
                                         description, refused in the parameter's words)
      a LISTED CONTAINER (a TREE whose   where the type takes "array": its items as a list is packed (all numbers
        root is a LIST, the root's text  NUMBERS, all texts TEXTS, else a TREE list); else the object it was,
        the container's description:     refused at the parameter's stage in its description's words
        a range, an iterator)
      a DICT (a TREE whose root is a     where the type takes "array" and not "dict": the list of its KEYS (packed as
        DICT; the C library decodes a    above); else the dict as given
        flat one as the DICT value)
      a TUPLE holding None among         where the type takes "tuple": NUMBERS, each None the NONE NaN
        numbers (a TREE whose root is a  (MOJOLEARN_NONE_NAN_BITS: the parameter's hook reads it as None); else the
        TUPLE of INT / FLOAT / NONE)     TREE with a LIST root, as before (its item words refuse the None)
    Once per marked value; a handful of items."""
    var parts = p.untyped_parts
    if value.kind == SCHEMA_VALUE_CALLABLE or value.kind == SCHEMA_VALUE_OBJECT:
        var wants = SCHEMA_UNTYPED_FUNCTION_NAME if value.integer == UNTYPED_FUNCTION_MARK else SCHEMA_UNTYPED_TYPE_NAME
        if (parts & wants) != 0 and len(value.keys) > 0:
            return SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.keys[0].copy())
        return _unmarked(value)
    if value.kind == SCHEMA_VALUE_BYTES:
        if (parts & SCHEMA_UNTYPED_BYTES) != 0:
            return _unmarked(value)
        if (parts & SCHEMA_UNTYPED_ARRAY) != 0 and len(value.texts) == 1:
            var raw = value.texts[0].as_bytes()
            var numbers = List[Float64](capacity=len(raw))
            for b in range(len(raw)):  # small-loop(the bytes of one byte string given where an array is taken)
                numbers.append(Float64(Int(raw[b])))
            return SchemaValue(numbers^)
        return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0,
                           String("<bytearray object>") if value.integer == UNTYPED_BYTEARRAY_MARK else String("<bytes object>"))
    var listing = (parts & SCHEMA_UNTYPED_ARRAY) != 0 and (parts & SCHEMA_UNTYPED_DICT) == 0
    if value.kind == SCHEMA_VALUE_DICT:
        if not listing:
            return _unmarked(value)
        if len(value.keys) > 0:
            var joined = String("")
            for k in range(len(value.keys)):  # small-loop(the dict's text keys)
                if k > 0:
                    joined += chr(31)
                joined += value.keys[k]
            var keyed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, joined^)
            keyed.texts = value.keys.copy()
            return keyed^
        var n_keys = len(value.numbers) // 2
        var key_numbers = List[Float64](capacity=n_keys)
        for k in range(n_keys):  # small-loop(the dict's numeric keys)
            key_numbers.append(value.numbers[k])
        return SchemaValue(key_numbers^)
    # a TREE
    var root = Int(value.exact[0]) & 255 if len(value.exact) >= 2 else -1
    if root == _TREE_DICT and not listing:
        return _unmarked(value)
    var items = List[Int]()
    if not _root_items(value, root == _TREE_DICT, items):
        return _unmarked(value)
    if root == _TREE_DICT:
        return _listed(value, items)
    if root == _TREE_TUPLE:
        if (parts & SCHEMA_UNTYPED_TUPLE) != 0:
            var numbers = List[Float64](capacity=len(items))
            var numeric = True
            for k in range(len(items)):  # small-loop(the tuple's items)
                var j = items[k]
                var kind = Int(value.exact[2 * j]) & 255
                if kind == SCHEMA_VALUE_INT:
                    numbers.append(Float64(value.exact[2 * j + 1]))
                elif kind == SCHEMA_VALUE_FLOAT:
                    numbers.append(value.numbers[j])
                elif kind == SCHEMA_VALUE_NONE:
                    numbers.append(bitcast[DType.float64](_NONE_NAN_BITS))
                else:
                    numeric = False
            if numeric:
                return SchemaValue(numbers^)
        var as_list = _unmarked(value)
        as_list.exact[0] = Int64((Int(value.exact[0]) & ~255) | _TREE_LIST)
        return as_list^
    if root == _TREE_LIST:
        if (parts & SCHEMA_UNTYPED_ARRAY) != 0:
            return _listed(value, items)
        var described = String("<object>")
        if len(value.texts) > 0 and value.texts[0].byte_length() > 0:
            described = value.texts[0].copy()
        return SchemaValue(SCHEMA_VALUE_OBJECT, 0.0, described^)
    return _unmarked(value)


def untyped_rule(p: SchemaParam) -> Int:
    """The int / float words of `p`'s value type: 1 an int and no float, 2 both, 0 no int."""
    if p.untyped_rule >= 0:
        return p.untyped_rule
    if len(p.kind_texts) <= SCHEMA_VALUE_FLOAT:
        return 0
    if p.kind_texts[SCHEMA_VALUE_INT].byte_length() > 0:
        return 0
    return 2 if p.kind_texts[SCHEMA_VALUE_FLOAT].byte_length() == 0 else 1


def untyped_resolve(p: SchemaParam, value: SchemaValue) -> SchemaValue:
    """`value` (marked untyped) as the R / MATLAB rule reads it for `p` (module note): an INT of its exact value, or the
    FLOAT unmarked; an untyped container by `_untyped_container` (lane core-forms, B5). Once per marked value."""
    if value.kind != SCHEMA_VALUE_FLOAT:
        return _untyped_container(p, value)
    var x = value.number
    var rule = untyped_rule(p)
    # lane w19-core (w17-jrm cause 5, R signal.filtfilt padlen = -2^63): the whole doubles are those of int64's whole
    # range, its exact minimum -2^63 included (was |x| < 9.2e18, which read -2^63 as a float); 2^63 is outside it
    var whole = (x == x and x >= -9223372036854775808.0 and x < 9223372036854775808.0
                 and Float64(Int(x)) == x)
    if (len(p.kind_texts) > SCHEMA_VALUE_NUMBERS and p.kind_texts[SCHEMA_VALUE_NUMBERS].byte_length() == 0
            and p.kind_texts[SCHEMA_VALUE_INT].byte_length() > 0 and p.kind_texts[SCHEMA_VALUE_FLOAT].byte_length() > 0
            and p.length <= 1):
        # lane core10 (item 2, J2: R's / MATLAB's scalar is a vector of length one): a parameter that takes only a LIST
        # of numbers (no scalar) reads the untyped double as the list of it, its exact int too when whole (an INT_LIST);
        # Python never sends an untyped value, so its own refusal of a scalar there is unchanged.
        # (wave 64, box job cpc1-0006 member case proof.minmax_range_scalar: R's feature_range = 0.5 was refused "must
        # contain two numeric endpoints", Python's 0.5 "must be a reusable tuple, list or 1D array"): only where a list
        # of ONE may be given (`length` -1 any, 1, or 0 for a parameter that states none) is the scalar that list; a
        # parameter of a fixed length of two or more (feature_range, quantile_range: `length` 2) can never take a list
        # of one, so the double stays the scalar it is and is refused in the parameter's own scalar words, as Python's.
        # Only refusals change (a list of one was refused there by its length). One compare more, for a marked value
        var one: List[Float64] = [x]
        var listed = SchemaValue(one^)
        if whole:
            listed.exact = [Int64(Int(x))]
        listed.text = value.text.copy()
        return listed^
    if rule != 0 and whole and (rule == 1 or x > 1.0 or x < -1.0):
        return SchemaValue(SCHEMA_VALUE_INT, x, Int64(Int(x)), value.text.copy())
    var out = value.copy()
    out.integer = Int64(0)
    return out^


def _takes_named_tuple(p: SchemaParam) -> Bool:
    """Whether `p` takes a (name, *parameters) tuple as well as a name (scipy.signal's window, "str|tuple|..."): a union
    with a text form whose value type states a str and a tuple and no list."""
    comptime wants = SCHEMA_UNTYPED_STR | SCHEMA_UNTYPED_TUPLE
    if p.reads != SCHEMA_UNION or (p.untyped_parts & (wants | SCHEMA_UNTYPED_LIST)) != wants:
        return False
    for i in range(len(p.forms)):  # small-loop(the forms of one union parameter)
        if p.forms[i].accept == SCHEMA_ACCEPT_TEXT:
            return True
    return False


def _leaf_text(value: SchemaValue, j: Int, mut text: String) -> Bool:
    """Node j's text as Python prints it ("8.6", "4", "None", "True", a str itself); False for any other node."""
    var kind = Int(value.exact[2 * j]) & 255
    if kind == SCHEMA_VALUE_TEXT:
        text += value.texts[j]
    elif kind == SCHEMA_VALUE_INT:
        text += String(value.exact[2 * j + 1])
    elif kind == SCHEMA_VALUE_FLOAT:
        text += schema_float_repr(value.numbers[j])
    elif kind == SCHEMA_VALUE_BOOL:
        text += "True" if value.numbers[j] != 0.0 else "False"
    elif kind == SCHEMA_VALUE_NONE:
        text += "None"
    else:
        return False
    return True


def named_tuples_given(e: SchemaEstimator, keys: List[String], mut values: List[SchemaValue]):
    """A function's (name, *parameters) tuples in their one form, IN PLACE (lane w783). Every adapter lays a tuple out as its
    language holds it: names alone are TEXTS, but ('kaiser', 8.6) and ('general_cosine', [0.5, 0.5]) hold a number or a
    list, so they come as a TREE (Python and R a LIST root, Julia a TUPLE), which no reading of the parameter took. The
    core writes it as the TEXTS value it is: the name, each parameter's text, a list of numbers as one item in brackets.
    A TREE whose first item is no text, or that holds anything else, stays as given, and the parameter refuses it. Once
    per call that is given a TREE."""
    for k in range(len(values)):  # small-loop(the call's named values)
        if values[k].kind != _VALUE_TREE or k >= len(keys):
            continue
        for j in range(len(e.params)):  # small-loop(the function's parameters, for a TREE only)
            if e.params[j].name == keys[k]:
                if _takes_named_tuple(e.params[j]):
                    _name_tuple(values[k])
                break


def _names_first(value: SchemaValue, at: Int) -> Bool:
    """Whether node `at` is itself a (name, *parameters) tuple: a list whose first item is a text."""
    var word = Int(value.exact[2 * at])
    var kind = word & 255
    return ((kind == _TREE_LIST or kind == _TREE_TUPLE) and (word >> 8) > 0 and at + 1 < len(value.numbers)
            and (Int(value.exact[2 * (at + 1)]) & 255) == SCHEMA_VALUE_TEXT)


def _joined(texts: List[String], mark: Int) -> String:
    var whole = String("")
    for i in range(len(texts)):  # small-loop(one tuple's items)
        if i > 0:
            whole += chr(mark)
        whole += texts[i]
    return whole^


def _name_tuple(mut value: SchemaValue):
    """One (name, *parameters) tuple as its items joined by chr(31); a tuple that holds such tuples (firwin_2d's window, one
    a dimension; lane w1091) as those texts joined by chr(30)."""
    var items = List[Int]()
    if not _root_items(value, False, items) or len(items) == 0:
        return
    var root = Int(value.exact[0]) & 255
    if root != _TREE_LIST and root != _TREE_TUPLE:
        return
    var several = False
    for i in range(len(items)):  # small-loop(the tuple's items)
        several = several or _names_first(value, items[i])
    var texts = List[String](capacity=len(items))
    if not several:
        if (Int(value.exact[2 * items[0]]) & 255) != SCHEMA_VALUE_TEXT or not _tuple_texts(value, items, texts):
            return
    else:
        for i in range(len(items)):  # small-loop(the tuples of one tuple)
            var inner = List[Int]()
            if _names_first(value, items[i]):
                var at = items[i] + 1
                for _ in range(Int(value.exact[2 * items[i]]) >> 8):  # small-loop(one tuple's items)
                    if at < 0:
                        return
                    inner.append(at)
                    at = _subtree_end(value, at)
            elif (Int(value.exact[2 * items[i]]) & 255) == SCHEMA_VALUE_TEXT:
                inner.append(items[i])
            else:
                return
            var one = List[String](capacity=len(inner))
            if not _tuple_texts(value, inner, one):
                return
            texts.append(_joined(one, 31))
    var listed = SchemaValue(SCHEMA_VALUE_TEXT, 0.0, _joined(texts, 30 if several else 31))
    listed.texts = texts^
    value = listed^


def _tuple_texts(value: SchemaValue, items: List[Int], mut texts: List[String]) -> Bool:
    """The items of one tuple as texts; False where one is neither a plain value nor a list of numbers."""
    for i in range(len(items)):  # small-loop(the tuple's items)
        var at = items[i]
        var word = Int(value.exact[2 * at])
        var text = String("")
        if (word & 255) == _TREE_LIST or (word & 255) == _TREE_TUPLE:
            text += "["
            for c in range(word >> 8):  # small-loop(the numbers of one parameter)
                var leaf = Int(value.exact[2 * (at + 1 + c)]) & 255
                if leaf != SCHEMA_VALUE_INT and leaf != SCHEMA_VALUE_FLOAT:
                    return False
                if c > 0:
                    text += ", "
                _ = _leaf_text(value, at + 1 + c, text)
            text += "]"
        elif not _leaf_text(value, at, text):
            return False
        texts.append(text^)
    return True


def untyped_resolve_given(e: SchemaEstimator, keys: List[String], mut values: List[SchemaValue]):
    """Every marked value of a state's named values resolved by its parameter, IN PLACE, where the record keeps them
    (thin-core audit: core/member_host_door.mojo `_made_record`, so every later reader of the record's values, the model
    save, get_params, clone and set_params' rebuild, sees the resolved INT / FLOAT, never the mark; was resolved only
    in `_finals` and get_param). One compare per value; a name scan only for a marked one; once per construction."""
    for k in range(len(values)):  # small-loop(the state's named values, once per construction)
        if not untyped_marked(values[k]):
            continue
        for j in range(len(e.params)):  # small-loop(the estimator's parameters, for a marked value only)
            if k < len(keys) and e.params[j].name == keys[k]:
                values[k] = untyped_resolve(e.params[j], values[k])
                break
