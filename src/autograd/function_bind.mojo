# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALL WRITTEN AS THE REFERENCE WRITES IT, BOUND TO A FUNCTION NODE'S ARGUMENTS (lane w885, 2026-12-25; Andrew: "i think
we should make user facing syntax cleaner"; docs/plans/SCIENTIFIC_COMPOSITION.md part (d), T12). `s.fft.rfft(x, n=8)`,
`s.signal.find_peaks(power, height=0.5)`: a language gives the function's path, its positional arguments as one list and
its named ones as one mapping, each a TREE value (core/member_param_tree.mojo) in which a tensor is a TREE_TENSOR leaf and
an object of the library its handle. This module is the ONE place where a position becomes a parameter, for every function
and every language: the schema's signature says it, and no function has code here.

THE SIGNATURE (FunctionLayout.signature, written by tools/ops/gen_function_schema.py `signature_text`): four parts, ";"
between them, "," between the entries of one.
  arguments  in the reference's order; "*": the rest by name only
               n            a value                    @x   an array           @+x  a list of arrays
               @|x          one array, or a tuple of them                      @&x  arrays by name (a mapping)
               @*x          every array left by position (*arrays)             >x   an array written in place (out=)
               (b:@lo:@hi   one argument whose items are the C names after it; (?c:.. it may be its first item alone;
                            (!w:.. one value given alone is every item; %p:n a list of lists of arrays, n their counts
               -x, -@x      a C name that is no argument of the reference's, taken by name
               ~p:Class     any other keyword is one of a Class made for parameter p
  answer     the outputs the answer unpacks into, when they are not all of them (a tuple-bunch result)
  dropped    the outputs the reference's answer leaves out
  given      name=param: an object given as argument `name` goes as `param`; name~param: a text does; name^array: an
             object that stands for the array it holds does (minimize's hess=BFGS(): hess_strategy)

WHAT IT WRITES: the node's arguments in their saved form (autograd/function_args.mojo's markers under C names, one JSON
object, in the signature's order, so one call has one text however it was written), as the bytes the node's words hold.
  a tensor given for an array {"@input": i}; for a value {"@value": i}; the same tensor given twice is one input
  numbers given for an array  {"@array": ...}, read as numpy reads them
  an object                   {"@make": "<Class>", its construction's arguments}, so that a saved program holds it
AN OBJECT THAT STANDS FOR AN ARRAY IT HOLDS (BFGS(), a frozen distribution: the schema's "stands_for") is a record of the
language's, no object of the core: it is given as {"@held": its array, name: value, ..}, the values the call takes with it
beside the array (CensoredData's censored), and is that array here, as in the single call.
AN ESTIMATOR'S NODE (lane w888; autograd/member_node.mojo THE FOUR NODES) is bound here too, by a signature made from what
the method reads (`fn_member_signature`): X, then y, by position or by name, whatever the class's reference calls them;
sample_weight, "@new" (the construction's arguments, one mapping) and "@state" (the state's tensor, or a saved state's
words) by name; any other argument by its own name, an array where a tensor, a mapping of parts or a list of tensors is
given and a value otherwise. So s.PCA(n_components=3).fit(x) is, from every language, two calls:
  function("PCA", arguments={"@new": {"n_components": 3}})            -> state
  function("PCA.fit", positional=[x], arguments={"@state": state})    -> state (the one to use from there on)
A caller of the C function may name its tensors as {"@input": i} over the `inputs` list instead of TREE_TENSOR leaves
(where the function takes a value, {"@value": i} too: the saved form's own mark), and give either value as its JSON text.

CARE: once per call of a function in a session: one walk of its arguments, one signature a function a session (`FnNodes`).
Nothing per element. State: none."""
from core.json_schema_value import json_tree_value
from core.member_schema_types import (
    SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_INPUT_X, SCHEMA_INPUT_Y, SCHEMA_INPUT_Y_CODES,
    SCHEMA_INPUT_Y_LABELS, SCHEMA_INPUT_Y_RAW, SCHEMA_INPUT_NO_X, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT,
    SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_state_entry import member_state_find
from core.member_untyped import UNTYPED_MARK
from core.native_json_value import JsonDoc, json_escape_into, json_parse
from autograd.function_args import (
    FN_INPUT_MARK, FN_VALUE_MARK, FN_ARRAY_MARK, FN_SPARSE_MARK, FN_TEXT_MARK, FN_MAKE_MARK, FN_TABLE_MARK, FN_NEW_MARK,
    FN_STATE_MARK, fn_marker_refusal,
)

#: core/member_param_tree.mojo SCHEMA_VALUE_TREE and its nodes (restated, as autograd/session_weights_load.mojo does: that
#: module imports the host door, which the session's unit does not take)
comptime _VALUE_TREE = 16
comptime _TREE_LIST = 20
comptime _TREE_TUPLE = 21
comptime _TREE_DICT = 22
comptime _TREE_BIGINT = 25
comptime _TREE_TENSOR = 28
#: an object given as the array it holds (module note); never in a node's words
comptime _HELD_MARK = "@held"
comptime _BY_NAME = "arguments must be a mapping of the function's argument names to their values, or None"
#: the deepest nesting of one argument (core/native_json_value.mojo's own bound)
comptime _DEPTH = 64

#: what one C name takes (FnTaken.forms)
comptime SIG_VALUE = 0
comptime SIG_ARRAY = 1
comptime SIG_LIST = 2
comptime SIG_LIST_OR_ONE = 3
comptime SIG_NAMED = 4
#: how one argument of the signature is given (FnTaken.how)
comptime TAKE_ONE = 0
comptime TAKE_REST = 1
comptime TAKE_ITEMS = 2
comptime TAKE_ITEMS_ALONE = 3
comptime TAKE_ITEMS_EACH = 4
comptime TAKE_SHARDS = 5
comptime TAKE_DST = 6
comptime TAKE_C_NAME = 7
#: an estimator node's "@state": a tensor, or a saved state's words
comptime TAKE_STATE = 8
#: what stands for an argument (FnSignature.given_by): an object of the library, a text, an object for the array it holds
comptime GIVEN_OBJECT = 0
comptime GIVEN_TEXT = 1
comptime GIVEN_HELD = 2


struct FnTaken(Copyable, Movable):
    """One argument of a signature: its name, how it is given, and the C names it stands for with what each takes."""
    var name: String
    var how: Int
    var names: List[String]
    var forms: List[Int]

    def __init__(out self, var name: String, how: Int):
        self.name = name^
        self.how = how
        self.names = List[String]()
        self.forms = List[Int]()


struct FnSignature(Copyable, Movable):
    """A function's signature, read once per function per session: the arguments in order, how many of them may be given
    by position, and the answer's words (module note)."""
    var taken: List[FnTaken]
    var positional: Int
    #: the parameter whose object the other keywords make, and that object's class ("" none)
    var kwds_param: String
    var kwds_class: String
    var leading: List[String]
    var dropped: List[String]
    #: the arguments an object or a text may stand for: the argument, by what (GIVEN_*), and the C name it goes as
    var given: List[String]
    var given_by: List[Int]
    var given_as: List[String]
    #: an estimator's member: an argument of any other name is taken as it is given (`_put_open`)
    var open: Bool

    def __init__(out self):
        self.open = False
        self.taken = List[FnTaken]()
        self.positional = -1
        self.kwds_param = String("")
        self.kwds_class = String("")
        self.leading = List[String]()
        self.dropped = List[String]()
        self.given = List[String]()
        self.given_by = List[Int]()
        self.given_as = List[String]()

    def words(self) -> String:
        """The arguments a refusal lists: every one the reference has, a "*" before those given by name only."""
        var text = String("")
        for k in range(len(self.taken)):  # small-loop(a refusal's words)
            if self.taken[k].how == TAKE_C_NAME or self.taken[k].how == TAKE_STATE:
                continue
            if text.byte_length() > 0:
                text += ", "
            if k == self.positional:
                text += "*, "
            text += self.taken[k].name
        return text^


def _cut(text: String, mark: Int) -> List[String]:
    """The parts of `text` between the bytes `mark`; none for an empty text."""
    var parts = List[String]()
    var bytes = text.as_bytes()
    var n = len(bytes)
    if n == 0:
        return parts^
    var start = 0
    for i in range(n + 1):  # small-loop(one signature's bytes, once per function per session)
        if i == n or Int(bytes[i]) == mark:
            parts.append(String(text[byte=start:i]))
            start = i + 1
    return parts^


def _after(text: String, n: Int) -> String:
    return String(text[byte=n:])


def _c_name(mut one: FnTaken, text: String):
    """A C name with its mark, into the argument it belongs to."""
    if text.startswith("@+"):
        one.names.append(_after(text, 2))
        one.forms.append(SIG_LIST)
    elif text.startswith("@|"):
        one.names.append(_after(text, 2))
        one.forms.append(SIG_LIST_OR_ONE)
    elif text.startswith("@&"):
        one.names.append(_after(text, 2))
        one.forms.append(SIG_NAMED)
    elif text.startswith("@"):
        one.names.append(_after(text, 1))
        one.forms.append(SIG_ARRAY)
    else:
        one.names.append(text.copy())
        one.forms.append(SIG_VALUE)


def fn_signature(text: String) raises -> FnSignature:
    """The signature `text` (module note) read once."""
    var sig = FnSignature()
    var parts = _cut(text, 59)  # ";"
    if len(parts) != 4:
        raise Error("RuntimeError: mojolearn core: a function's signature is not in four parts: " + text)
    var entries = _cut(parts[0], 44)  # ","
    for k in range(len(entries)):  # small-loop(the function's arguments)
        var entry = entries[k].copy()
        if entry == "*":
            sig.positional = len(sig.taken)
            continue
        if entry.startswith("~"):
            var made = _cut(_after(entry, 1), 58)  # ":"
            sig.kwds_param = made[0].copy()
            sig.kwds_class = made[1].copy()
            continue
        if entry.startswith("(") or entry.startswith("%"):
            var names = _cut(_after(entry, 1), 58)
            var how = TAKE_SHARDS if entry.startswith("%") else TAKE_ITEMS
            var name = names[0].copy()
            if name.startswith("?") or name.startswith("!"):
                how = TAKE_ITEMS_ALONE if name.startswith("?") else TAKE_ITEMS_EACH
                name = _after(names[0], 1)
            var several = FnTaken(name^, how)
            for j in range(1, len(names)):  # small-loop(the argument's items)
                _c_name(several, names[j])
            sig.taken.append(several^)
            continue
        var how = TAKE_ONE
        var name = entry.copy()
        if entry.startswith("@*"):
            how = TAKE_REST
            name = String("@+") + _after(entry, 2)
        elif entry.startswith(">"):
            how = TAKE_DST
            name = _after(entry, 1)
        elif entry.startswith("-"):
            how = TAKE_C_NAME
            name = _after(entry, 1)
        var one = FnTaken(String(""), how)
        _c_name(one, name)
        one.name = one.names[0].copy()
        sig.taken.append(one^)
    if sig.positional < 0:
        sig.positional = len(sig.taken)
        for k in range(len(sig.taken)):  # small-loop(the arguments: the C names come last)
            if sig.taken[k].how == TAKE_C_NAME:
                sig.positional = k
                break
    sig.leading = _cut(parts[1], 44)
    sig.dropped = _cut(parts[2], 44)
    var rules = _cut(parts[3], 44)
    for k in range(len(rules)):  # small-loop(the arguments an object or a text may stand for)
        var by = GIVEN_TEXT
        if rules[k].find("=") >= 0:
            by = GIVEN_OBJECT
        elif rules[k].find("^") >= 0:
            by = GIVEN_HELD
        var sides = _cut(rules[k], 61 if by == GIVEN_OBJECT else (94 if by == GIVEN_HELD else 126))  # "=", "^", "~"
        sig.given.append(sides[0].copy())
        sig.given_by.append(by)
        sig.given_as.append(sides[1].copy())
    return sig^


def fn_member_signature(inputs: Int) -> FnSignature:
    """The signature of an estimator's member whose method reads `inputs` (SCHEMA_INPUT_* bits, 0 for a class or an
    attribute): module note, AN ESTIMATOR'S NODE. Once per path per session."""
    var sig = FnSignature()
    if (inputs & SCHEMA_INPUT_X) != 0 and (inputs & SCHEMA_INPUT_NO_X) == 0:
        sig.taken.append(FnTaken(String("X"), TAKE_ONE))
    if (inputs & (SCHEMA_INPUT_Y | SCHEMA_INPUT_Y_CODES | SCHEMA_INPUT_Y_LABELS | SCHEMA_INPUT_Y_RAW)) != 0:
        sig.taken.append(FnTaken(String("y"), TAKE_ONE))
    sig.positional = len(sig.taken)
    var named: List[String] = [String("X"), String("y"), String("sample_weight")]
    for k in range(len(named)):  # small-loop(the three arrays every method calls by these names)
        var held = False
        for j in range(sig.positional):  # small-loop(as above)
            held = held or sig.taken[j].name == named[k]
        if not held:
            sig.taken.append(FnTaken(named[k].copy(), TAKE_C_NAME))
    for k in range(len(sig.taken)):  # small-loop(as above)
        sig.taken[k].names.append(sig.taken[k].name.copy())
        sig.taken[k].forms.append(SIG_ARRAY)
    var made = FnTaken(String(FN_NEW_MARK), TAKE_C_NAME)
    made.names.append(String(FN_NEW_MARK))
    made.forms.append(SIG_VALUE)
    sig.taken.append(made^)
    var state = FnTaken(String(FN_STATE_MARK), TAKE_STATE)
    state.names.append(String(FN_STATE_MARK))
    state.forms.append(SIG_VALUE)
    sig.taken.append(state^)
    sig.open = True
    return sig^


# ---- a TREE's nodes


@always_inline
def _kind(v: SchemaValue, j: Int) -> Int:
    return Int(v.exact[2 * j]) & 255


@always_inline
def _count(v: SchemaValue, j: Int) -> Int:
    return Int(v.exact[2 * j]) >> 8


@always_inline
def _listed(v: SchemaValue, j: Int) -> Bool:
    var kind = _kind(v, j)
    return kind == _TREE_LIST or kind == _TREE_TUPLE


def _next(v: SchemaValue, j: Int) raises -> Int:
    """The node after node j and everything in it."""
    var owed = 1
    var at = j
    while owed > 0:  # small-loop(one argument's nodes)
        if at >= len(v.numbers):
            raise Error("ValueError: Session.function: an argument's nodes end before its value does")
        owed -= 1
        var kind = _kind(v, at)
        if kind == _TREE_DICT:
            owed += 2 * _count(v, at)
        elif kind == _TREE_LIST or kind == _TREE_TUPLE:
            owed += _count(v, at)
        at += 1
    return at


def _items(v: SchemaValue, j: Int) raises -> List[Int]:
    """The nodes of a list's items."""
    var nodes = List[Int](capacity=max(_count(v, j), 1))
    var at = j + 1
    for _ in range(_count(v, j)):  # small-loop(one list argument's items)
        nodes.append(at)
        at = _next(v, at)
    return nodes^


def _member(v: SchemaValue, j: Int, name: String) raises -> Int:
    """The node of member `name` of a mapping, -1 none (and for a node that is no mapping)."""
    if j < 0 or _kind(v, j) != _TREE_DICT:
        return -1
    var at = j + 1
    for _ in range(_count(v, j)):  # small-loop(one mapping's members)
        if _kind(v, at) == SCHEMA_VALUE_TEXT and v.texts[at] == name:
            return at + 1
        at = _next(v, at + 1)
    return -1


struct FnBinding(Movable):
    """One call's arguments as they are written: the JSON object so far, the tensors it names (each once), the tensors a C
    caller listed, and which of those some argument named."""
    var who: String
    var body: List[UInt8]
    var inputs: List[Int]
    var listed: List[Int]
    var named: List[Bool]
    #: the values an object given as its array brought with it (`_put_beside`), each written once
    var beside: List[String]

    def __init__(out self, var who: String, var listed: List[Int]):
        self.beside = List[String]()
        self.who = who^
        self.body = List[UInt8]()
        self.inputs = List[Int]()
        self.named = List[Bool](length=max(len(listed), 1), fill=False)
        self.listed = listed^

    def put(mut self, text: String):
        self.body.extend(text.as_bytes())

    def key(mut self, name: String):
        """The next argument's name."""
        self.put(String("{") if len(self.body) == 0 else String(", "))
        json_escape_into(self.body, name)
        self.put(String(": "))

    def input_of(mut self, handle: Int) -> Int:
        """Which input of the node the tensor `handle` is."""
        for k in range(len(self.inputs)):  # small-loop(the call's tensors)
            if self.inputs[k] == handle:
                return k
        self.inputs.append(handle)
        return len(self.inputs) - 1

    def tensor(mut self, v: SchemaValue, j: Int, key: String) raises -> Int:
        """The input node j names, -1 when it is no tensor: a TREE_TENSOR leaf, or {"@input": i} of the listed ones."""
        if _kind(v, j) == _TREE_TENSOR:
            return self.input_of(Int(v.exact[2 * j + 1]))
        if _count(v, j) != 1:
            return -1
        var mark = _member(v, j, FN_INPUT_MARK)
        if mark < 0 or _listed(v, mark):
            return -1
        return self.of_list(v, mark, key)

    def of_list(mut self, v: SchemaValue, mark: Int, key: String) raises -> Int:
        """The input the number at node `mark` names in the tensors a C caller listed."""
        if _kind(v, mark) != SCHEMA_VALUE_INT:
            raise Error("TypeError: Session.function: " + self.who + ": argument '" + key + "': \"@input\" is the number "
                + "of an input, or a list of them")
        var which = Int(v.exact[2 * mark + 1])
        if which < 0:
            raise Error("ValueError: Session.function: " + self.who + ": argument '" + key + "' names input "
                + String(which) + "; inputs are numbered from 0")
        if which >= len(self.listed):
            raise Error("ValueError: Session.function: " + self.who + " was given " + String(len(self.listed))
                + " inputs; its arguments name " + String(which + 1))
        self.named[which] = True
        return self.input_of(self.listed[which])

    def value_tensor(mut self, v: SchemaValue, j: Int, key: String) raises -> Int:
        """The input node j names where the function takes a VALUE, -1 when it is no tensor: `tensor`, or the saved
        form's own {"@value": i} of the listed ones (lane w888: what a C caller wrote before the binding, lane w883's
        args of optimize.root; one more member test, only for a mapping of one member given for a value)."""
        var which = self.tensor(v, j, key)
        if which >= 0 or _kind(v, j) != _TREE_DICT or _count(v, j) != 1:
            return which
        var mark = _member(v, j, FN_VALUE_MARK)
        if mark < 0:
            return -1
        return self.of_list(v, mark, key)


# ---- an argument written


def _number(x: Float64) -> String:
    """A float64 as the saved form holds one (core/native_json_value.mojo `json_add_float`'s spelling)."""
    if x != x:
        return String("NaN")
    if x - x != 0.0:
        return String("Infinity") if x > 0.0 else String("-Infinity")
    return String(x)


def _flat(v: SchemaValue, key: String, mut b: FnBinding) raises:
    """A construction's value that is no TREE and no object (`_plain`): a number, a text, a list or a matrix of numbers, a
    list of texts or a mapping of numbers."""
    if v.kind == SCHEMA_VALUE_NONE:
        b.put(String("null"))
    elif v.kind == SCHEMA_VALUE_BOOL:
        b.put(String("true") if v.number != 0.0 else String("false"))
    elif v.kind == SCHEMA_VALUE_INT:
        b.put(String(Int(v.integer)))
    elif v.kind == SCHEMA_VALUE_FLOAT:
        b.put(_number(v.number))
    elif v.kind == SCHEMA_VALUE_TEXT and len(v.texts) == 0:
        json_escape_into(b.body, v.text)
    elif v.kind == SCHEMA_VALUE_TEXT:
        for k in range(len(v.texts)):  # small-loop(one setting's texts)
            b.put(String("[") if k == 0 else String(", "))
            json_escape_into(b.body, v.texts[k])
        b.put(String("]"))
    elif (v.kind == SCHEMA_VALUE_NUMBERS or v.kind == SCHEMA_VALUE_ARRAY) and v.lent_count == 0 and len(v.shape) == 0:
        var whole = len(v.exact) == len(v.numbers)
        var cols = v.cols
        b.put(String("["))
        for k in range(len(v.numbers)):  # small-loop(one setting's numbers)
            if k > 0:
                b.put(String(", "))
            if cols > 0 and k % cols == 0:
                b.put(String("["))
            b.put(String(Int(v.exact[k])) if whole else _number(v.numbers[k]))
            if cols > 0 and k % cols == cols - 1:
                b.put(String("]"))
        b.put(String("]"))
    elif v.kind == SCHEMA_VALUE_DICT and len(v.keys) == len(v.numbers) and len(v.texts) == 0:
        b.put(String("{"))
        for k in range(len(v.keys)):  # small-loop(one setting's entries)
            if k > 0:
                b.put(String(", "))
            json_escape_into(b.body, v.keys[k])
            b.put(String(": ") + _number(v.numbers[k]))
        b.put(String("}"))
    else:
        raise Error("TypeError: " + b.who + ": argument '" + key + "': an object made with a value of this kind is not "
            + "taken in a session's function; make it with numbers, texts, lists or another object")


def _object(handle: Int) -> SchemaValue:
    """An object's handle as a TREE of one node (`_plain` reads it as any other)."""
    var v = SchemaValue(_VALUE_TREE, 1.0, String(""))
    v.exact.append(Int64(SCHEMA_VALUE_ESTIMATOR))
    v.exact.append(Int64(handle))
    v.numbers.append(0.0)
    v.texts.append(String(""))
    return v^


def _plain(v: SchemaValue, j: Int, key: String, mut b: FnBinding, depth: Int) raises -> Int:
    """Node j as the saved form writes it, and the node after it: a number, a text, None, a list, a mapping, or an object
    of the library by its construction ({"@make": ...}, its own objects within). A tensor here is refused: it stands
    where an array or a whole argument does."""
    if depth > _DEPTH:
        raise Error("ValueError: " + b.who + ": argument '" + key + "' nests too deeply")
    var kind = _kind(v, j)
    if kind == SCHEMA_VALUE_NONE:
        b.put(String("null"))
    elif kind == SCHEMA_VALUE_BOOL:
        b.put(String("true") if v.numbers[j] != 0.0 else String("false"))
    elif kind == SCHEMA_VALUE_INT:
        b.put(String(Int(v.exact[2 * j + 1])))
    elif kind == SCHEMA_VALUE_FLOAT:
        # a language with one number type marks its doubles: a whole one is the integer it spells
        var x = v.numbers[j]
        if v.exact[2 * j + 1] == UNTYPED_MARK and abs(x) < 9.0e15 and Float64(Int64(x)) == x:
            b.put(String(Int(x)))
        else:
            b.put(_number(x))
    elif kind == _TREE_BIGINT:
        b.put(v.texts[j])
    elif kind == SCHEMA_VALUE_TEXT:
        json_escape_into(b.body, v.texts[j])
    elif kind == _TREE_LIST or kind == _TREE_TUPLE:
        b.put(String("["))
        var at = j + 1
        for k in range(_count(v, j)):  # small-loop(one list's items)
            if k > 0:
                b.put(String(", "))
            at = _plain(v, at, key, b, depth + 1)
        b.put(String("]"))
        return at
    elif kind == _TREE_DICT:
        b.put(String("{"))
        var at = j + 1
        for k in range(_count(v, j)):  # small-loop(one mapping's members)
            if k > 0:
                b.put(String(", "))
            if _kind(v, at) == SCHEMA_VALUE_TEXT:
                json_escape_into(b.body, v.texts[at])
            elif _kind(v, at) == SCHEMA_VALUE_INT:
                json_escape_into(b.body, String(Int(v.exact[2 * at + 1])))
            else:
                raise Error("TypeError: " + b.who + ": argument '" + key + "' is a mapping whose keys are not texts")
            b.put(String(": "))
            at = _plain(v, at + 1, key, b, depth + 1)
        b.put(String("}"))
        return at
    elif kind == SCHEMA_VALUE_ESTIMATOR:
        var entry = member_state_find(Int(v.exact[2 * j + 1]))
        var made_name = entry[].record.name.copy()
        var made_keys = entry[].record.keys.copy()
        var made_values = entry[].record.values.copy()
        b.put(String("{"))
        json_escape_into(b.body, FN_MAKE_MARK)
        b.put(String(": "))
        json_escape_into(b.body, made_name)
        for k in range(len(made_keys)):  # small-loop(the object's settings)
            b.put(String(", "))
            json_escape_into(b.body, made_keys[k])
            b.put(String(": "))
            ref one = made_values[k]
            if one.kind == _VALUE_TREE:
                _ = _plain(one, 0, key, b, depth + 1)
            elif one.kind == SCHEMA_VALUE_ESTIMATOR and len(one.handles) > 0:
                _ = _plain(_object(Int(one.handles[0])), 0, key, b, depth + 1)
            elif one.kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                # (named ones, a Pipeline's steps, as [name, step] pairs, a step "drop" or "passthrough" by its word)
                var named = len(one.keys) == len(one.handles)
                b.put(String("["))
                for h in range(len(one.handles)):  # small-loop(a setting that is a list of objects)
                    if h > 0:
                        b.put(String(", "))
                    if named:
                        b.put(String("["))
                        json_escape_into(b.body, one.keys[h])
                        b.put(String(", "))
                    var handle = Int(one.handles[h])
                    if handle == Int(SCHEMA_HANDLE_DROP):
                        json_escape_into(b.body, String("drop"))
                    elif handle == Int(SCHEMA_HANDLE_PASSTHROUGH):
                        json_escape_into(b.body, String("passthrough"))
                    else:
                        _ = _plain(_object(handle), 0, key, b, depth + 1)
                    if named:
                        b.put(String("]"))
                b.put(String("]"))
            else:
                _flat(one, key, b)
        b.put(String("}"))
    elif kind == _TREE_TENSOR:
        raise Error("TypeError: " + b.who + ": argument '" + key + "' holds a tensor inside a list or a mapping; give the "
            + "tensor itself, or the numbers")
    else:
        raise Error("TypeError: " + b.who + ": argument '" + key + "' holds a value a session's function does not take; "
            + "give an array as a tensor of the session (Session.tensor)")
    return j + 1


def _mark(name: String, mut b: FnBinding):
    b.put(String("{"))
    json_escape_into(b.body, name)
    b.put(String(": "))


def _put_input(which: Int, mut b: FnBinding):
    _mark(FN_INPUT_MARK, b)
    b.put(String(which) + "}")


def _table(v: SchemaValue, j: Int, columns: Int, key: String, mut b: FnBinding) raises:
    """A table: its columns by name, each a tensor ({"@table": {"a": tensor, ..}}), or a matrix with its columns' names
    ({"@table": ["a", ..], "@input": tensor})."""
    _mark(FN_TABLE_MARK, b)
    if _kind(v, columns) == _TREE_DICT:
        b.put(String("{"))
        var at = columns + 1
        for k in range(_count(v, columns)):  # small-loop(the table's columns)
            if k > 0:
                b.put(String(", "))
            var which = b.tensor(v, at + 1, key)
            if _kind(v, at) != SCHEMA_VALUE_TEXT or which < 0:
                raise Error("TypeError: " + b.who + ": argument '" + key + "': a table is a mapping of its columns' names to "
                    + "tensors of the session (Session.tensor)")
            json_escape_into(b.body, v.texts[at])
            b.put(String(": "))
            _put_input(which, b)
            at = _next(v, at + 1)
        b.put(String("}}"))
        return
    _ = _plain(v, columns, key, b, 0)
    var matrix = _member(v, j, FN_INPUT_MARK)
    if matrix >= 0:  # (without one the node's reader refuses the table, in its words)
        var which = b.tensor(v, matrix, key)
        if which < 0:
            which = b.of_list(v, matrix, key)
        b.put(String(", "))
        json_escape_into(b.body, FN_INPUT_MARK)
        b.put(String(": ") + String(which))
    b.put(String("}"))


def _marked(v: SchemaValue, j: Int, key: String, mut b: FnBinding) raises:
    """An array given as a mapping: a sparse matrix by its parts, texts, a text output of an earlier call, or a list of the
    tensors a C caller listed; the parts that are tensors by their place among the node's inputs."""
    var mark = _member(v, j, FN_INPUT_MARK)
    if mark >= 0 and _count(v, j) == 1:
        _mark(FN_INPUT_MARK, b)
        b.put(String("["))
        var nodes = _items(v, mark)
        for k in range(len(nodes)):  # small-loop(the list's tensors)
            if k > 0:
                b.put(String(", "))
            b.put(String(b.of_list(v, nodes[k], key)))
        b.put(String("]}"))
        return
    if _member(v, j, FN_TABLE_MARK) >= 0:
        _table(v, j, _member(v, j, FN_TABLE_MARK), key, b)
        return
    if _member(v, j, FN_SPARSE_MARK) < 0 and _member(v, j, FN_TEXT_MARK) < 0 and _member(v, j, FN_ARRAY_MARK) < 0:
        raise Error(fn_marker_refusal(b.who, key))
    var at = j + 1
    for k in range(_count(v, j)):  # small-loop(the mapping's members)
        b.put(String("{") if k == 0 else String(", "))
        json_escape_into(b.body, v.texts[at])
        b.put(String(": "))
        var which = b.tensor(v, at + 1, key)
        if which >= 0 and v.texts[at] == FN_INPUT_MARK:
            b.put(String(which))
            at = _next(v, at + 1)
        elif which >= 0:
            _put_input(which, b)
            at = _next(v, at + 1)
        elif v.texts[at] == FN_INPUT_MARK:
            b.put(String(b.of_list(v, at + 1, key)))
            at += 2
        else:
            at = _plain(v, at + 1, key, b, 0)
    b.put(String("}"))


def _one_array(v: SchemaValue, j: Int, key: String, mut b: FnBinding) raises:
    """One array: a tensor, a mapping of parts, texts, numbers, or an object that stands for the array it holds."""
    var held = _member(v, j, _HELD_MARK)
    if held >= 0 and _member(v, held, _HELD_MARK) < 0:
        _one_array(v, held, key, b)
        return
    var which = b.tensor(v, j, key)
    if which >= 0:
        _put_input(which, b)
        return
    var kind = _kind(v, j)
    if kind == _TREE_DICT:
        _marked(v, j, key, b)
        return
    if kind == SCHEMA_VALUE_NONE:
        raise Error("TypeError: " + b.who + ": argument '" + key + "': an array of the list is None")
    if kind == SCHEMA_VALUE_ESTIMATOR:
        raise Error("TypeError: " + b.who + ": argument '" + key + "' is an array; an object of the library was given")
    var texts = kind == SCHEMA_VALUE_TEXT
    if _listed(v, j) and _count(v, j) > 0:
        texts = _kind(v, j + 1) == SCHEMA_VALUE_TEXT
    _mark(FN_TEXT_MARK if texts else FN_ARRAY_MARK, b)
    _ = _plain(v, j, key, b, 0)
    b.put(String("}"))


def _holds_arrays(v: SchemaValue, j: Int) raises -> Bool:
    """Whether a list's first item is a tensor or a mapping of parts."""
    if not _listed(v, j) or _count(v, j) == 0:
        return False
    var kind = _kind(v, j + 1)
    return kind == _TREE_TENSOR or kind == _TREE_DICT


def _by_mark(v: SchemaValue, j: Int) -> Bool:
    """Whether a mapping says what it is by a mark ({"@input": ..}, {"@sparse": ..}) and is no mapping of names."""
    return _count(v, j) > 0 and v.texts[j + 1].startswith("@")


def _several(form: Int, v: SchemaValue, j: Int) raises -> Bool:
    """Whether node j, given for a C name that takes `form`, is a list of arrays."""
    if not _listed(v, j):
        return False
    if form == SIG_LIST or form == SIG_NAMED:
        return True
    return _holds_arrays(v, j) or (form == SIG_LIST_OR_ONE and _kind(v, j) == _TREE_TUPLE)


def _put_arrays(v: SchemaValue, nodes: List[Int], key: String, mut b: FnBinding) raises:
    """The arrays at `nodes` as the list argument `key`."""
    b.key(key)
    b.put(String("["))
    for k in range(len(nodes)):  # small-loop(the list's arrays)
        if k > 0:
            b.put(String(", "))
        _one_array(v, nodes[k], key, b)
    b.put(String("]"))


def _put(v: SchemaValue, j: Int, key: String, form: Int, mut b: FnBinding) raises:
    """Node j given for the C name `key`, which takes `form`. None for an array is an array not given."""
    if form == SIG_VALUE:
        b.key(key)
        var which = b.value_tensor(v, j, key)
        if which >= 0:
            _mark(FN_VALUE_MARK, b)
            b.put(String(which) + "}")
        else:
            _ = _plain(v, j, key, b, 0)
        return
    if _kind(v, j) == SCHEMA_VALUE_NONE:
        return
    if form == SIG_NAMED and _kind(v, j) == _TREE_DICT and not _by_mark(v, j):
        var at = j + 1
        for _ in range(_count(v, j)):  # small-loop(the arrays by name)
            b.key(key + "." + v.texts[at])
            _one_array(v, at + 1, key + "." + v.texts[at], b)
            at = _next(v, at + 1)
        return
    if _several(form, v, j):
        _put_arrays(v, _items(v, j), key, b)
        return
    b.key(key)
    _one_array(v, j, key, b)


def _put_items(v: SchemaValue, j: Int, one: FnTaken, mut b: FnBinding) raises:
    """An argument whose items are C names of their own (bounds=(lower, upper), tck=(t, c, k)): item k under name k."""
    if _kind(v, j) == SCHEMA_VALUE_NONE:
        return
    if not _listed(v, j) or (one.how != TAKE_ITEMS and _kind(v, j) != _TREE_TUPLE and not _holds_arrays(v, j)):
        if one.how == TAKE_ITEMS and _kind(v, j) != SCHEMA_VALUE_ESTIMATOR:
            raise Error("TypeError: " + b.who + ": argument '" + one.name + "' is a tuple of " + String(len(one.names))
                + " items")
        for k in range(len(one.names) if one.how == TAKE_ITEMS_EACH else 1):  # small-loop(the argument's C names)
            _put(v, j, one.names[k], one.forms[k], b)
        return
    var nodes = _items(v, j)
    if len(nodes) > len(one.names) and one.forms[0] != SIG_LIST:
        raise Error("ValueError: " + b.who + ": argument '" + one.name + "' has " + String(len(one.names)) + " items, got "
            + String(len(nodes)))
    # an argument whose items are lists of arrays (constraints) is one tuple, or a sequence of such tuples
    var tuples = len(nodes) > 0 and one.forms[0] == SIG_LIST
    for k in range(len(nodes)):  # small-loop(the argument's items)
        tuples = tuples and _kind(v, nodes[k]) == _TREE_TUPLE
    if one.forms[0] != SIG_LIST:
        for k in range(len(nodes)):  # small-loop(as above)
            _put(v, nodes[k], one.names[k], one.forms[k], b)
        return
    for k in range(len(one.names)):  # small-loop(the argument's C names)
        var picked = List[Int]()
        if not tuples and k < len(nodes) and _kind(v, nodes[k]) != SCHEMA_VALUE_NONE:
            picked.append(nodes[k])
        for t in range(len(nodes) if tuples else 0):  # small-loop(the sequence's tuples)
            var inner = _items(v, nodes[t])
            if k < len(inner) and _kind(v, inner[k]) != SCHEMA_VALUE_NONE:
                picked.append(inner[k])
        if len(picked) > 0:
            _put_arrays(v, picked, one.names[k], b)


def _put_shards(v: SchemaValue, j: Int, one: FnTaken, mut b: FnBinding) raises:
    """A list of lists of arrays as one list, shard after shard, and each shard's count."""
    var nodes = List[Int]()
    var counts = String("[")
    if not _listed(v, j):
        raise Error("TypeError: " + b.who + ": argument '" + one.name + "' is a list of lists of arrays")
    var shards = _items(v, j)
    for s in range(len(shards)):  # small-loop(the shards)
        if not _listed(v, shards[s]):
            raise Error("TypeError: " + b.who + ": argument '" + one.name + "' is a list of lists of arrays")
        nodes.extend(_items(v, shards[s]))
        counts += (", " if s > 0 else "") + String(_count(v, shards[s]))
    _put_arrays(v, nodes, one.name, b)
    b.key(one.names[0])
    b.put(counts + "]")


def _stands_for(sig: FnSignature, name: String, v: SchemaValue, j: Int) raises -> String:
    """The parameter an object or a text given as argument `name` goes as ("" the argument itself)."""
    var kind = _kind(v, j)
    for k in range(len(sig.given)):  # small-loop(the function's rules: none or one)
        if sig.given[k] != name:
            continue
        if ((sig.given_by[k] == GIVEN_OBJECT and kind == SCHEMA_VALUE_ESTIMATOR)
                or (sig.given_by[k] == GIVEN_TEXT and kind == SCHEMA_VALUE_TEXT)
                or (sig.given_by[k] == GIVEN_HELD and _member(v, j, _HELD_MARK) >= 0)):
            return sig.given_as[k].copy()
    return String("")


def _form_of(sig: FnSignature, name: String) -> Int:
    """What the C name `name` takes (SIG_*)."""
    for t in range(len(sig.taken)):  # small-loop(the function's arguments)
        for c in range(len(sig.taken[t].names)):  # small-loop(one argument's C names)
            if sig.taken[t].names[c] == name:
                return sig.taken[t].forms[c]
    return SIG_VALUE


def _put_beside(sig: FnSignature, v: SchemaValue, j: Int, placed: List[Int], named: List[Int], mut b: FnBinding) raises:
    """The values an object given as its array brings with it (module note), each an argument the call did not give."""
    if _kind(v, j) != _TREE_DICT or _member(v, j, _HELD_MARK) < 0:
        return
    var at = j + 1
    for _ in range(_count(v, j)):  # small-loop(the object's array and its values: at most two)
        var given = v.texts[at] == _HELD_MARK
        for k in range(len(sig.taken)):  # small-loop(the function's arguments)
            if sig.taken[k].name == v.texts[at] and (placed[k] >= 0 or named[k] >= 0):
                given = True
        for k in range(len(b.beside)):  # small-loop(as above)
            given = given or b.beside[k] == v.texts[at]
        if not given:
            b.beside.append(v.texts[at].copy())
            _put(v, at + 1, v.texts[at], _form_of(sig, v.texts[at]), b)
        at = _next(v, at + 1)


def fn_tree(var value: SchemaValue, what: String) raises -> SchemaValue:
    """One of a call's two values as a TREE: as it was given, or read from its JSON text."""
    if value.kind == _VALUE_TREE and len(value.numbers) > 0 and len(value.exact) == 2 * len(value.numbers):
        return value^
    if value.kind == SCHEMA_VALUE_TEXT and len(value.texts) == 0:
        var doc = JsonDoc()
        var raw = List[UInt8](capacity=value.text.byte_length())
        raw.extend(value.text.as_bytes())
        var root = json_parse(doc, raw)
        return json_tree_value(doc, root)
    raise Error("TypeError: Session.function: " + what)


def fn_named_values(var arguments: SchemaValue) raises -> SchemaValue:
    """A call's named values as a TREE, None as it is."""
    if arguments.kind == SCHEMA_VALUE_NONE:
        return arguments^
    return fn_tree(arguments^, String(_BY_NAME))


def fn_of_estimator(named: SchemaValue) raises -> Bool:
    """Whether a call's named values make its node an estimator's: they hold "@new" or "@state"."""
    if named.kind == SCHEMA_VALUE_NONE:
        return False
    return _member(named, 0, FN_NEW_MARK) >= 0 or _member(named, 0, FN_STATE_MARK) >= 0


def fn_bind(who: String, sig: FnSignature, var positional: SchemaValue, var arguments: SchemaValue,
            mut b: FnBinding) raises:
    """THE BINDING of one call of function `who`: `positional` its values by position (a list, or None) and `arguments` its
    values by name (a mapping, or None), into `b` (module note). A name the function does not take, a name given twice and a
    position past the last are refused in Python's words, which name the function and the argument."""
    var by_place = positional.kind != SCHEMA_VALUE_NONE
    var by_name = arguments.kind != SCHEMA_VALUE_NONE
    var v = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var w = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var by_place_text = String("positional must be a list of the function's positional arguments, or None")
    var by_name_text = String(_BY_NAME)
    if by_place:
        v = fn_tree(positional^, by_place_text)
        if not _listed(v, 0):
            raise Error("TypeError: Session.function: " + by_place_text)
    if by_name:
        w = fn_named_values(arguments^)
        # (a language whose empty mapping is its empty list sends that)
        if _kind(w, 0) != _TREE_DICT and not (_listed(w, 0) and _count(w, 0) == 0):
            raise Error("TypeError: Session.function: " + by_name_text)
    var n = len(sig.taken)
    # where each argument's value is: its node among the positional values, or among the named ones
    var placed = List[Int](length=max(n, 1), fill=-1)
    var named = List[Int](length=max(n, 1), fill=-1)
    var rest = List[Int]()
    if by_place:
        var nodes = _items(v, 0)
        for k in range(len(nodes)):  # small-loop(the call's positional values)
            var at = k
            if sig.positional > 0 and sig.taken[sig.positional - 1].how == TAKE_REST and k >= sig.positional - 1:
                rest.append(nodes[k])
                at = sig.positional - 1
            if at >= sig.positional:
                raise Error("TypeError: " + who + "() takes " + String(sig.positional) + " positional arguments but "
                    + String(len(nodes)) + " were given; " + (String("every other argument goes by name")
                    if sig.open else "its arguments are " + sig.words()))
            placed[at] = nodes[k]
    var others = List[Int]()  # the keywords of an object made for the call, and names written "array.item"
    if by_name:
        var at = 1
        for _ in range(_count(w, 0)):  # small-loop(the call's named values)
            if _kind(w, at) != SCHEMA_VALUE_TEXT:
                raise Error("TypeError: Session.function: " + by_name_text)
            var found = -1
            for k in range(n):  # small-loop(the function's arguments)
                if sig.taken[k].name == w.texts[at]:
                    found = k
            if found < 0:
                others.append(at)
            elif placed[found] >= 0 or named[found] >= 0:
                raise Error("TypeError: " + who + "() got multiple values for argument '" + w.texts[at] + "'")
            else:
                named[found] = at + 1
            at = _next(w, at + 1)
    for k in range(n):  # small-loop(the function's arguments, in the signature's order)
        if placed[k] < 0 and named[k] < 0:
            continue
        ref one = sig.taken[k]
        if one.how == TAKE_REST and named[k] < 0:
            _put_arrays(v, rest, one.name, b)
        elif placed[k] >= 0:
            _put_beside(sig, v, placed[k], placed, named, b)
            _put_taken(who, sig, one, v, placed[k], b)
        else:
            _put_beside(sig, w, named[k], placed, named, b)
            _put_taken(who, sig, one, w, named[k], b)
    _put_others(who, sig, w, others, b)
    if len(b.body) == 0:
        b.put(String("{"))
    b.put(String("}"))
    var count = 0
    for k in range(len(b.listed)):  # small-loop(the tensors a C caller listed)
        count += 1 if b.named[k] else 0
    if count < len(b.listed):
        raise Error("ValueError: Session.function: " + who + " was given " + String(len(b.listed)) + " inputs; its "
            + "arguments name " + String(count))


def _put_taken(who: String, sig: FnSignature, one: FnTaken, v: SchemaValue, j: Int, mut b: FnBinding) raises:
    """Node j given as argument `one` of the signature."""
    var other = _stands_for(sig, one.name, v, j)
    if other.byte_length() > 0:
        _put(v, j, other, _form_of(sig, other), b)
    elif one.how == TAKE_DST:
        if _kind(v, j) != SCHEMA_VALUE_NONE:
            # (a tensor's words lent to be written would change every operation that reads them)
            raise Error("TypeError: " + who + ": " + one.name + " names an array to write in place, which a tensor of a "
                + "session is not: leave it out, or call the function on the array itself")
    elif one.how == TAKE_ITEMS or one.how == TAKE_ITEMS_ALONE or one.how == TAKE_ITEMS_EACH:
        _put_items(v, j, one, b)
    elif one.how == TAKE_SHARDS:
        _put_shards(v, j, one, b)
    elif one.how == TAKE_REST:
        _put_arrays(v, _items(v, j), one.name, b)
    elif one.how == TAKE_STATE:
        b.key(one.name)
        var which = b.tensor(v, j, one.name)
        if which >= 0:
            _put_input(which, b)
        else:
            _ = _plain(v, j, one.name, b, 0)
    else:
        _put(v, j, one.names[0], one.forms[0], b)


def _put_open(v: SchemaValue, j: Int, key: String, mut b: FnBinding) raises:
    """An argument of an estimator's method that no signature lists, as what it is: an array for a tensor, a mapping of parts
    or a list of either, else a value ({"@make": ...} and lists of objects are values)."""
    var at = j
    if _listed(v, j) and _count(v, j) > 0:
        at = j + 1
    var array = _kind(v, at) == _TREE_TENSOR
    if _kind(v, at) == _TREE_DICT:
        array = (_member(v, at, FN_INPUT_MARK) >= 0 or _member(v, at, FN_SPARSE_MARK) >= 0
                 or _member(v, at, FN_TEXT_MARK) >= 0 or _member(v, at, FN_ARRAY_MARK) >= 0
                 or _member(v, at, FN_TABLE_MARK) >= 0)
    _put(v, j, key, SIG_ARRAY if array else SIG_VALUE, b)


def _put_others(who: String, sig: FnSignature, w: SchemaValue, others: List[Int], mut b: FnBinding) raises:
    """The keywords that name no argument: a C name that is an item of one (bounds_lower), one array of a named list
    ("graph.atom_ptr"), the settings of the object the function's other keywords make, else the refusal."""
    var settings = List[Int]()
    for k in range(len(others)):  # small-loop(the call's named values that name no argument)
        var at = others[k]
        var name = w.texts[at].copy()
        var form = -1
        var dot = name.find(".")
        for t in range(len(sig.taken)):  # small-loop(the function's arguments)
            for c in range(len(sig.taken[t].names)):  # small-loop(one argument's C names)
                if sig.taken[t].names[c] == name:
                    form = sig.taken[t].forms[c]
                elif (dot > 0 and sig.taken[t].forms[c] == SIG_NAMED and name.startswith(sig.taken[t].names[c] + ".")):
                    form = SIG_ARRAY
        if form >= 0:
            _put(w, at + 1, name, form, b)
        elif sig.open:
            _put_open(w, at + 1, name, b)
        elif sig.kwds_param.byte_length() == 0:
            raise Error("TypeError: " + who + "() got an unexpected keyword argument '" + name + "'; its arguments are "
                + sig.words())
        else:
            settings.append(at)
    if len(settings) == 0:
        return
    b.key(sig.kwds_param)
    _mark(FN_MAKE_MARK, b)
    json_escape_into(b.body, sig.kwds_class)
    for k in range(len(settings)):  # small-loop(the object's settings)
        var at = settings[k]
        b.put(String(", "))
        json_escape_into(b.body, w.texts[at])
        b.put(String(": "))
        _ = _plain(w, at + 1, w.texts[at], b, 0)
    b.put(String("}"))
