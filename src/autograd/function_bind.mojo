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
               @*x          every array left by position (*arrays)             >x   the dst of an output (out=)
               >@x, >@+x    an array, or a list of them, that the function writes in place (lane w998: torch.nn.init's
                            tensor, clip_grad_norm_'s gradients, an out= that is an array of the call): a tensor given
                            there is written, `_put_written`
               (b:@lo:@hi   one argument whose items are the C names after it; (?c:.. it may be its first item alone;
                            (!w:.. one value given alone is every item; %p:n a list of lists of arrays, n their counts
               -x, -@x      a C name that is no argument of the reference's, taken by name
               ~p:Class     any other keyword is one of a Class made for parameter p
  answer     the outputs the answer unpacks into, when they are not all of them (a tuple-bunch result)
  dropped    the outputs the reference's answer leaves out
  given      name=param: an object given as argument `name` goes as `param`; name~param: a text does; name^array: an
             object that stands for the array it holds does (minimize's hess=BFGS(): hess_strategy)
  states     (a fifth part, lane w998; a signature without one has four) the outputs that are a STATE answered as a
             number (the schema's "handle_of"): a function node answers each as a state of the session

WHAT IT WRITES: the node's arguments in their saved form (autograd/function_args.mojo's markers under C names, one JSON
object, in the signature's order, so one call has one text however it was written), as the bytes the node's words hold.
  a tensor given for an array {"@input": i}; for a value {"@value": i}; the same tensor given twice is one input
  numbers given for an array  {"@array": ...}, read as numpy reads them
  an object                   {"@make": "<Class>", its construction's arguments}, so that a saved program holds it
AN OBJECT THAT STANDS FOR AN ARRAY IT HOLDS (BFGS(), a frozen distribution: the schema's "stands_for") is a record of the
language's, no object of the core: it is given as {"@held": its array, name: value, ..}, the values the call takes with it
beside the array (CensoredData's censored), and is that array here, as in the single call.
AN ARRAY OF THE CALLER'S OWN (lane w897), anywhere in the two values, is an entry of the call's array block, named by its
place (a TREE_ARRAY leaf), admitted as every method's arrays are (core/member_array_block.mojo): for an array it is written
with its element type and extents ({"@array": .., "@dtype": .., "@shape": ..}), so the function reads it in its own width;
for a value as the numbers it holds.
AN ESTIMATOR'S CALL (lanes w888, w897; autograd/member_node.mojo THE FOUR NODES) is bound here too, by the signature its class
and its method publish (`fn_member_signature`). So s.PCA(n_components=3).fit(x) is, from every language, two calls:
  function("PCA", arguments={"n_components": 3})        -> the estimator, a tensor
  function("PCA.fit", positional=[estimator, x])        -> the estimator to use from there on
and `fn_member_call` makes of them the marks the node holds, "@new" (the construction's arguments, one mapping) and "@state"
(the state's tensor, or a saved state's words), which a caller may also give by name itself. The method's arguments go by
position in its reference's order or by name, the reference's or the core's (raw_documents, X); any other argument by its own
name, an array where a tensor, a mapping of parts or a list of tensors is given and a value otherwise.
THE SIGNATURE of a member (tools/ops/gen_member_schema.py `member_signature_text`): the arguments it takes by position, in
order, "," between them:
               @X   an array            n   an array or a value, as it is given            -y   taken and not used
               X=raw_documents=X        the core's name, then the names a caller may give it by
and of a class the settings it takes by position.
A caller of the C function may name its tensors as {"@input": i} over the `inputs` list instead of TREE_TENSOR leaves
(where the function takes a value, {"@value": i} too: the saved form's own mark), and give either value as its JSON text.

CARE: once per call of a function in a session: one walk of its arguments, one signature a function a session (`FnNodes`).
Per element only of an array of the caller's own, which the node's words hold as text: a large one is a tensor of the session
(Session.tensor). State: none."""
from core.json_schema_value import json_tree_value
from core.member_schema_types import (
    SCHEMA_HANDLE_DROP, SCHEMA_HANDLE_PASSTHROUGH, SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL,
    SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST,
)
from core.member_state_entry import member_state_find
from core.member_untyped import UNTYPED_MARK
from core.native_json_value import JsonDoc, json_escape_into, json_float_text, json_parse
from core.c_array_block import C_LAYOUT_SPARSE, C_SPARSE_CSR, C_SPARSE_COO
from core.fn_entry_kit import fn_lent
from core.member_dtypes import (
    MEMBER_DTYPE_MASK, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_F16, MEMBER_BF16, MEMBER_U32,
    MEMBER_I8, MEMBER_C64, MEMBER_C128, MEMBER_BOOL,
)
from core.result_array import RESULT_DTYPE_TEXT
from core.text_utf8 import text_admitted
from autograd.function_args import (
    FN_INPUT_MARK, FN_VALUE_MARK, FN_ARRAY_MARK, FN_SPARSE_MARK, FN_TEXT_MARK, FN_MAKE_MARK, FN_TABLE_MARK, FN_NEW_MARK,
    FN_STATE_MARK, FN_DTYPE_MARK, FN_SHAPE_MARK, fn_marker_refusal, FN_INPLACE_MARK, FN_COMPLEX_MARK,
)
# lane w907a: a fitted estimator of the caller's own as a node's text holds it
from autograd.member_node import MemberTexts, member_fitted_text
# lane w1009: an estimator of the caller's own that the method called on it changes goes as the object itself
from autograd.member_node import member_changes_object, member_own_text
# lane w927: a TREE's kinds and the readers and writers of its nodes are autograd/function_tree.mojo's (the one place this
# module and autograd/session_member.mojo read), under the short names the bodies below use
from autograd.function_tree import ARG_TREE as _VALUE_TREE
from autograd.function_tree import ARG_TREE_LIST as _TREE_LIST
from autograd.function_tree import ARG_TREE_TUPLE as _TREE_TUPLE
from autograd.function_tree import ARG_TREE_DICT as _TREE_DICT
from autograd.function_tree import ARG_TREE_ARRAY as _TREE_ARRAY
from autograd.function_tree import ARG_TREE_BIGINT as _TREE_BIGINT
from autograd.function_tree import ARG_TREE_TENSOR as _TREE_TENSOR
from autograd.function_tree import ARG_BY_PLACE as _BY_PLACE
from autograd.function_tree import arg_text_cut as _cut
from autograd.function_tree import arg_tree_kind as _kind
from autograd.function_tree import arg_tree_count as _count
from autograd.function_tree import arg_tree_listed as _listed
from autograd.function_tree import arg_tree_next as _next
from autograd.function_tree import arg_tree_items as _items
from autograd.function_tree import arg_tree_member as _member
from autograd.function_tree import arg_tree_root as _root
from autograd.function_tree import arg_tree_named as _named
from autograd.function_tree import arg_tree_copied as _copied

#: an array's layout bit in its dtype word (core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR; restated as above)
comptime _COLUMN_MAJOR = 256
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
#: a member's argument, an array or a value as it is given (`_put_open`)
comptime SIG_OPEN = 5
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
#: an argument a member's reference takes and does not use (PCA.fit's y)
comptime TAKE_UNUSED = 9
#: what stands for an argument (FnSignature.given_by): an object of the library, a text, an object for the array it holds
comptime GIVEN_OBJECT = 0
comptime GIVEN_TEXT = 1
comptime GIVEN_HELD = 2
#: what a path names (core/verify_c.mojo `verify_c_member_signature`): a function, a class, a member of one
comptime PATH_FUNCTION = 0
comptime PATH_CLASS = 1
comptime PATH_MEMBER = 2
#: what is known of `FnSignature.composed` (audit w1106j)
comptime COMPOSED_NOT = 0
comptime COMPOSED_YES = 1
comptime COMPOSED_UNASKED = 2
#: the functions over an estimator that a recording session also runs as its nodes (lane w1250; autograd/member_compose.mojo `shuffled`
#: and `crossed`)
comptime FN_SHUFFLED: StaticString = "inspection.permutation_importance"
comptime FN_CROSSED: StaticString = "model_selection.permutation_test_score"
comptime FN_PARTIAL: StaticString = "inspection.partial_dependence"  # lane w1268: `partial`
comptime FN_PACKED: StaticString = "odr.run_odr"  # lane w1268: `packed`, a fit of data that an earlier call packed
comptime FN_PACKED_AGAIN: StaticString = "odr.restart_odr"


def fn_composed_word(name: String) -> Int:
    """`FnSignature.composed` of function `name`: decided once, when its signature is read."""
    var composed = name == FN_SHUFFLED or name == FN_CROSSED or name == FN_PARTIAL
    if name.startswith("odr."):  # (and the weights of such data)
        composed = name == FN_PACKED or name == FN_PACKED_AGAIN or name == "odr.data_x_weights" or name == "odr.data_y_weights"
    return COMPOSED_YES if composed else COMPOSED_NOT


struct FnTaken(Copyable, Movable):
    """One argument of a signature: its name, how it is given, and the C names it stands for with what each takes."""
    var name: String
    #: the other names it may be given by (a member's argument: the core's X, its reference's raw_documents)
    var also: List[String]
    var how: Int
    var names: List[String]
    var forms: List[Int]

    def __init__(out self, var name: String, how: Int):
        self.name = name^
        self.also = List[String]()
        self.how = how
        self.names = List[String]()
        self.forms = List[Int]()

    def takes(self, name: String) -> Bool:
        """Whether `name` is this argument's."""
        if self.name == name:
            return True
        for k in range(len(self.also)):  # small-loop(the argument's other names: none for a function's)
            if self.also[k] == name:
                return True
        return False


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
    #: what the path names (PATH_*), and a class's settings that go by position, in order
    var path: Int
    var settings: List[String]
    #: audit w1106a: the path is a method of an estimator over other estimators that a recording session also runs as its
    #: members' nodes (autograd/member_compose.mojo THE LINE). Decided once, at the path's first call in a session that RECORDS
    #: (autograd/session_member.mojo `_signed`), so that no call asks the table and an inference session asks no family (audit
    #: w1106j): COMPOSED_UNASKED until then; a function's is `fn_composed_word`, read with its signature, COMPOSED_NOT for nearly all
    var composed: Int

    def __init__(out self):
        self.composed = COMPOSED_NOT
        self.open = False
        self.path = PATH_FUNCTION
        self.settings = List[String]()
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
            if self.taken[k].how == TAKE_C_NAME or self.taken[k].how == TAKE_STATE or self.taken[k].how == TAKE_UNUSED:
                continue
            if text.byte_length() > 0:
                text += ", "
            if k == self.positional:
                text += "*, "
            text += self.taken[k].name
        return text^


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
    if len(parts) != 4 and len(parts) != 5:  # (the fifth, lane w998: `fn_signature_states`, which the node's plan reads)
        raise Error("RuntimeError: mojolearn core: a function's signature is not in four or five parts: " + text)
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


def fn_signature_states(text: String) -> List[String]:
    """Lane w998: the outputs of a function's signature `text` that are STATES answered as a number, its fifth part (module
    note; the schema's "handle_of": lm_corpus.prepare's corpus, check_cv's cv). None for a signature of four parts. A
    function node answers each as a state of the session (autograd/function_node.mojo `fn_plan_build`). Once per node
    per session, for a function that answers a number."""
    var parts = _cut(text, 59)  # ";"
    if len(parts) != 5:
        return List[String]()
    return _cut(parts[4], 44)  # ","


def fn_member_signature(path: Int, text: String) -> FnSignature:
    """The signature of an estimator's class or member (PATH_*) from what the library publishes for it, `text` (module
    note, AN ESTIMATOR'S CALL). Once per path per session."""
    var sig = FnSignature()
    sig.path = path
    var entries = _cut(text, 44)  # ","
    if path == PATH_CLASS:
        sig.settings = entries^
        entries = List[String]()
    for k in range(len(entries)):  # small-loop(the method's arguments by position)
        var array = entries[k].startswith("@")
        var unused = entries[k].startswith("-")
        var said = _cut(_after(entries[k], 1) if array or unused else entries[k].copy(), 61)  # "="
        var one = FnTaken(said[1].copy() if len(said) > 1 else said[0].copy(), TAKE_UNUSED if unused else TAKE_ONE)
        for a in range(2, len(said)):  # small-loop(the argument's other names)
            one.also.append(said[a].copy())
        one.names.append(said[0].copy())
        one.forms.append(SIG_ARRAY if array else SIG_OPEN)
        sig.taken.append(one^)
    sig.positional = len(sig.taken)
    var named: List[String] = [String("X"), String("y"), String("sample_weight")]
    for k in range(len(named)):  # small-loop(the three arrays every method calls by these names)
        var held = False
        for j in range(sig.positional):  # small-loop(as above)
            held = held or sig.taken[j].takes(named[k])
        if not held:
            var one = FnTaken(named[k].copy(), TAKE_C_NAME)
            one.names.append(named[k].copy())
            one.forms.append(SIG_ARRAY)
            sig.taken.append(one^)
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


# ---- a TREE's nodes: `_kind`, `_count`, `_listed`, `_next`, `_items`, `_member`, `_root`, `_named`, `_copied` are
# autograd/function_tree.mojo's (the imports above)


struct FnBlock(ImplicitlyCopyable, Movable):
    """The arrays a call gave beside its arguments, the method's array block as the member reads it, borrowed for the call:
    the addresses, ranks, extents' addresses and dtype words, by address, and how many."""
    var arrays: Int
    var count: Int
    var ranks: Int
    var shapes: Int
    var dtypes: Int

    def __init__(out self, arrays: Int = 0, count: Int = 0, ranks: Int = 0, shapes: Int = 0, dtypes: Int = 0):
        self.arrays = arrays
        self.count = count if arrays != 0 else 0
        self.ranks = ranks
        self.shapes = shapes
        self.dtypes = dtypes


struct FnBinding(Movable):
    """One call's arguments as they are written: the JSON object so far, the tensors it names (each once), the tensors a C
    caller listed, and which of those some argument named, and the arrays of the caller's own."""
    var who: String
    var body: List[UInt8]
    var inputs: List[Int]
    var listed: List[Int]
    var named: List[Bool]
    var block: FnBlock
    #: inside an object's own settings, whose arrays are no entries of this call's block
    var settings: Bool
    #: the values an object given as its array brought with it (`_put_beside`), each written once
    var beside: List[String]
    #: the session's saved forms of the caller's own estimators (autograd/member_node.mojo MemberTexts), lent for the call:
    #: `FnNodes.bind` puts them in and takes them back
    var saved: MemberTexts

    def __init__(out self, var who: String, var listed: List[Int], block: FnBlock):
        self.saved = MemberTexts()
        self.beside = List[String]()
        self.block = block
        self.settings = False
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
        b.put(json_float_text(v.number))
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
            b.put(String(Int(v.exact[k])) if whole else json_float_text(v.numbers[k]))
            if cols > 0 and k % cols == cols - 1:
                b.put(String("]"))
        b.put(String("]"))
    elif v.kind == SCHEMA_VALUE_DICT and len(v.keys) == len(v.numbers) and len(v.texts) == 0:
        b.put(String("{"))
        for k in range(len(v.keys)):  # small-loop(one setting's entries)
            if k > 0:
                b.put(String(", "))
            json_escape_into(b.body, v.keys[k])
            b.put(String(": ") + json_float_text(v.numbers[k]))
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


def _word(address: Int, k: Int) -> Int:
    """Word `k` of the block's words at `address`."""
    return Int(fn_lent[DType.int64](address, k + 1)[k])


def _element(address: Int, dtype: Int, at: Int, flag: Bool, mut b: FnBinding):
    """Element `at` of an array as a number of the saved form; a bool as one (`flag`) or as 0 and 1, a float16 or bfloat16
    one as its 16 bits, a complex one as two numbers."""
    if dtype == MEMBER_F32:
        b.put(json_float_text(Float64(fn_lent[DType.float32](address, at + 1)[at])))
    elif dtype == MEMBER_F64:
        b.put(json_float_text(fn_lent[DType.float64](address, at + 1)[at]))
    elif dtype == MEMBER_I64:
        b.put(String(Int(fn_lent[DType.int64](address, at + 1)[at])))
    elif dtype == MEMBER_I32:
        b.put(String(Int(fn_lent[DType.int32](address, at + 1)[at])))
    elif dtype == MEMBER_U32:
        b.put(String(Int(fn_lent[DType.uint32](address, at + 1)[at])))
    elif dtype == MEMBER_U8:
        b.put(String(Int(fn_lent[DType.uint8](address, at + 1)[at])))
    elif dtype == MEMBER_I8:
        b.put(String(Int(fn_lent[DType.int8](address, at + 1)[at])))
    elif dtype == MEMBER_BOOL:
        var held = fn_lent[DType.uint8](address, at + 1)[at] != UInt8(0)
        if flag:
            b.put(String("true") if held else String("false"))
        else:
            b.put(String("1") if held else String("0"))
    elif dtype == MEMBER_C64:
        _element(address, MEMBER_F32, 2 * at, flag, b)
        b.put(String(", "))
        _element(address, MEMBER_F32, 2 * at + 1, flag, b)
    elif dtype == MEMBER_C128:
        _element(address, MEMBER_F64, 2 * at, flag, b)
        b.put(String(", "))
        _element(address, MEMBER_F64, 2 * at + 1, flag, b)
    else:  # (float16, bfloat16: `_literal` and `_nested` take no other)
        b.put(String(Int(fn_lent[DType.uint16](address, at + 1)[at])))


def _dense(address: Int, dtype: Int, dims: List[Int], by_column: Bool, mut b: FnBinding):
    """{"@array": the elements in row-major order, "@dtype": .., "@shape": ..}: one pass over an array of the caller's own."""
    var n = 1
    for a in range(len(dims)):  # small-loop(the array's axes)
        n *= dims[a]
    _mark(FN_ARRAY_MARK, b)
    b.put(String("["))
    for i in range(n):  # small-loop(the array's elements, once per call: module note, CARE)
        if i > 0:
            b.put(String(", "))
        _element(address, dtype, (i % dims[1]) * dims[0] + i // dims[1] if by_column else i, False, b)
    b.put(String("], "))
    json_escape_into(b.body, FN_DTYPE_MARK)
    b.put(String(": ") + String(dtype) + ", ")
    json_escape_into(b.body, FN_SHAPE_MARK)
    b.put(String(": ["))
    for a in range(len(dims)):  # small-loop(the array's axes)
        b.put((String(", ") if a > 0 else String("")) + String(dims[a]))
    b.put(String("]}"))


def _sparse(address: Int, key: String, mut b: FnBinding) raises:
    """A sparse matrix of the caller's own (the plain descriptor the array block holds, core/c_array_block.mojo
    `c_sparse_words`) by its three parts and its shape."""
    var layout = _word(address, 0)
    var stored = _word(address, 3)
    _mark(FN_SPARSE_MARK, b)
    json_escape_into(b.body, String("csr") if layout == C_SPARSE_CSR else (
        String("coo") if layout == C_SPARSE_COO else String("csc")))
    var major = stored
    if layout != C_SPARSE_COO:
        major = _word(address, 1 if layout == C_SPARSE_CSR else 2) + 1
    b.put(String(", \"data\": "))
    if _word(address, 4) == 0 and stored > 0:  # (no values: every stored one is 1)
        _mark(FN_ARRAY_MARK, b)
        for i in range(stored):  # small-loop(the matrix's stored values)
            b.put(String("[1.0") if i == 0 else String(", 1.0"))
        b.put(String("]}"))
    else:
        _dense(_word(address, 4), _word(address, 5) & MEMBER_DTYPE_MASK, [stored], False, b)
    b.put(String(", \"col\": ") if layout == C_SPARSE_COO else String(", \"indices\": "))
    _dense(_word(address, 6), _word(address, 7) & MEMBER_DTYPE_MASK, [stored], False, b)
    b.put(String(", \"row\": ") if layout == C_SPARSE_COO else String(", \"indptr\": "))
    _dense(_word(address, 8), _word(address, 9) & MEMBER_DTYPE_MASK, [major], False, b)
    b.put(String(", \"shape\": [") + String(_word(address, 1)) + ", " + String(_word(address, 2)) + "]}")


def _texts(address: Int, count: Int, mut b: FnBinding):
    """{"@text": [..]} of a text array of the caller's own (each text NUL-ended, back to back)."""
    _mark(FN_TEXT_MARK, b)
    b.put(String("["))
    var at = address
    for i in range(count):  # small-loop(the array's texts)
        var bytes = List[UInt8]()
        while fn_lent[DType.uint8](at, 1)[0] != UInt8(0):  # small-loop(one text's bytes)
            bytes.append(fn_lent[DType.uint8](at, 1)[0])
            at += 1
        at += 1
        if i > 0:
            b.put(String(", "))
        json_escape_into(b.body, text_admitted(bytes^))
    b.put(String("]}"))


def _own(v: SchemaValue, j: Int, key: String, value: Bool, mut b: FnBinding) raises:
    """Node j, an array of the caller's own (module note), written for an array, or (`value`) as the numbers it holds: a
    number, or a list nested as its axes are."""
    var k = Int(v.exact[2 * j + 1])
    if b.settings or k < 0 or k >= b.block.count:
        raise Error("ValueError: " + b.who + ": argument '" + key + "' names an array the call was not given")
    var address = _word(b.block.arrays, k)
    var word = _word(b.block.dtypes, k) if b.block.dtypes != 0 else MEMBER_F32
    var rank = _word(b.block.ranks, k) if b.block.ranks != 0 else 0
    var dims = List[Int]()
    var n = 1
    for a in range(rank):  # small-loop(the array's axes)
        dims.append(_word(_word(b.block.shapes, k), a))
        n *= dims[a]
    if address == 0 and n > 0:
        raise Error("TypeError: " + b.who + ": argument '" + key + "': an array of the call is None")
    var sparse = (word & C_LAYOUT_SPARSE) != 0
    var dtype = word & MEMBER_DTYPE_MASK
    if not value:
        if sparse:
            _sparse(address, key, b)
        elif dtype == RESULT_DTYPE_TEXT:
            _texts(address, n, b)
        else:
            _dense(address, dtype, dims, (word & _COLUMN_MAJOR) != 0 and rank == 2, b)
        return
    if (sparse or dtype == MEMBER_C64 or dtype == MEMBER_C128 or dtype == MEMBER_F16 or dtype == MEMBER_BF16
            or dtype == RESULT_DTYPE_TEXT):
        raise Error("TypeError: " + b.who + ": argument '" + key + "' takes a number or a list of them: an array of float32, "
            + "float64, whole numbers or bools")
    var by_column = (word & _COLUMN_MAJOR) != 0 and rank == 2
    if n == 0:
        b.put(String("[]"))
    for i in range(n):  # small-loop(the array's elements, once per call: module note, CARE)
        if i > 0:
            b.put(String(", "))
        var step = 1
        for a in range(rank - 1, -1, -1):  # small-loop(the axes that start here)
            step *= dims[a]
            if i % step == 0:
                b.put(String("["))
        _element(address, dtype, (i % dims[1]) * dims[0] + i // dims[1] if by_column else i, True, b)
        step = 1
        for a in range(rank - 1, -1, -1):  # small-loop(the axes that end here)
            step *= dims[a]
            if (i + 1) % step == 0:
                b.put(String("]"))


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
            b.put(json_float_text(x))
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
            elif _kind(v, at) == SCHEMA_VALUE_FLOAT and Float64(Int64(v.numbers[at])) == v.numbers[at]:
                # (a language whose numbers are doubles: class_weight's labels)
                json_escape_into(b.body, String(Int(v.numbers[at])))
            else:
                raise Error("TypeError: " + b.who + ": argument '" + key + "' is a mapping whose keys are not texts")
            b.put(String(": "))
            at = _plain(v, at + 1, key, b, depth + 1)
        b.put(String("}"))
        return at
    elif kind == _TREE_ARRAY:
        _own(v, j, key, True, b)
    elif kind == SCHEMA_VALUE_ESTIMATOR and _count(v, j) > 0:
        # (lane w907a: an estimator of the session as it is now, its fit with it: the leaf's count is the tensor that stands
        # for it, autograd/session_member.mojo `_estimators_put`; its state is lent to each call)
        _mark(FN_STATE_MARK, b)
        _put_input(b.input_of(_count(v, j)), b)
        b.put(String("}"))
    elif kind == SCHEMA_VALUE_ESTIMATOR:
        var entry = member_state_find(Int(v.exact[2 * j + 1]))
        # (lane w1164: its record read in place: the settings, arrays among them, were copied for every call that gives the
        # object, a fitted one's too, which goes by its saved words)
        ref made = entry[].record
        # (lane w907a: a fitted one goes by its saved words, which hold its settings too)
        var fitted = member_fitted_text(Int(v.exact[2 * j + 1]), b.saved)
        var within = b.settings
        b.settings = True
        b.put(String("{"))
        json_escape_into(b.body, FN_MAKE_MARK)
        b.put(String(": "))
        json_escape_into(b.body, made.name)
        if fitted.byte_length() > 0:
            b.put(String(", "))
            json_escape_into(b.body, FN_STATE_MARK)
            b.put(String(": "))
            b.put(fitted)
        for k in range(len(made.keys) if fitted.byte_length() == 0 else 0):  # small-loop(the object's settings)
            b.put(String(", "))
            json_escape_into(b.body, made.keys[k])
            b.put(String(": "))
            ref one = made.values[k]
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
        b.settings = within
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


def _column(v: SchemaValue, name: Int, at: Int, key: String, mut b: FnBinding) raises:
    """One column of a table, its name at node `name`: a tensor, an array, or a list of cells (lane w907: a data frame's
    column of texts, a missing one None), "@text" when any is a text or None and "@array" otherwise."""
    var which = b.tensor(v, at, key)
    var cells = which < 0 and _listed(v, at)
    if _kind(v, name) != SCHEMA_VALUE_TEXT or (which < 0 and not cells and _kind(v, at) != _TREE_ARRAY):
        raise Error("TypeError: " + b.who + ": argument '" + key + "': a table is a mapping of its columns' names to "
            + "arrays, lists or tensors of the session (Session.tensor)")
    json_escape_into(b.body, v.texts[name])
    b.put(String(": "))
    if cells:
        var numbers = True
        var items = _items(v, at)
        for i in range(len(items)):  # small-loop(one column's cells, once per call: module note, CARE)
            var kind = _kind(v, items[i])
            numbers = numbers and kind != SCHEMA_VALUE_TEXT and kind != SCHEMA_VALUE_NONE
        _mark(FN_ARRAY_MARK if numbers else FN_TEXT_MARK, b)
        _ = _plain(v, at, key, b, 0)
        b.put(String("}"))
    elif which < 0:
        _own(v, at, key, False, b)
    else:
        _put_input(which, b)


def _table(v: SchemaValue, j: Int, columns: Int, key: String, mut b: FnBinding) raises:
    """A table: its columns by name, each a tensor, an array or a list of cells ({"@table": {"a": tensor, "b": ["x", None]}}),
    or a matrix with its columns' names ({"@table": ["a", ..], "@input": tensor})."""
    _mark(FN_TABLE_MARK, b)
    if _kind(v, columns) == _TREE_DICT:
        b.put(String("{"))
        var at = columns + 1
        for k in range(_count(v, columns)):  # small-loop(the table's columns)
            if k > 0:
                b.put(String(", "))
            _column(v, at, at + 1, key, b)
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
    if mark >= 0 and _count(v, j) == 2 and _member(v, j, FN_COMPLEX_MARK) >= 0:
        # lane w998: {"@input": tensor, "@complex": true}, a tensor of float32 pairs read as complex64
        # (autograd/function_args.mojo). The mark's value is the node reader's to judge
        var which = b.tensor(v, mark, key)
        if which < 0:
            which = b.of_list(v, mark, key)
        var flag = _member(v, j, FN_COMPLEX_MARK)
        var on = ((_kind(v, flag) == SCHEMA_VALUE_BOOL or _kind(v, flag) == SCHEMA_VALUE_FLOAT) and v.numbers[flag] != 0.0) or (
            _kind(v, flag) == SCHEMA_VALUE_INT and v.exact[2 * flag + 1] != Int64(0))
        if not on:  # ("@complex": false is the plain tensor)
            _put_input(which, b)
            return
        _mark(FN_INPUT_MARK, b)
        b.put(String(which) + ", ")
        json_escape_into(b.body, FN_COMPLEX_MARK)
        b.put(String(": true}"))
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
        elif _kind(v, at + 1) == _TREE_ARRAY and v.texts[at] != "shape":
            _own(v, at + 1, key, False, b)
            at += 2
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
    if kind == _TREE_ARRAY:
        _own(v, j, key, False, b)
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
    """Whether a list's first item is a tensor, an array or a mapping of parts."""
    if not _listed(v, j) or _count(v, j) == 0:
        return False
    var kind = _kind(v, j + 1)
    return kind == _TREE_TENSOR or kind == _TREE_ARRAY or kind == _TREE_DICT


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
    if form == SIG_OPEN:
        _put_open(v, j, key, b)
        return
    if form == SIG_VALUE:
        b.key(key)
        if key == FN_NEW_MARK and _kind(v, j) == _TREE_DICT:
            _put_settings(v, j, b)
            return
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


def _put_settings(v: SchemaValue, j: Int, mut b: FnBinding) raises:
    """The settings of an estimator the node makes ("@new"), each as `_plain` writes a value, but for A TENSOR GIVEN AS A
    SETTING (lane w1097; before, refused: "holds a tensor inside a list or a mapping"): {"@value": i}, whose numbers are the
    setting at each call (autograd/member_node.mojo A SETTING THAT IS A TENSOR). A C caller writes that mark itself, of the
    tensors it listed. One kind test more a setting, once per construction the caller writes."""
    b.put(String("{"))
    var at = j + 1
    for k in range(_count(v, j)):  # small-loop(one construction's settings)
        if k > 0:
            b.put(String(", "))
        if _kind(v, at) != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: " + b.who + ": the settings are a mapping whose keys are not texts")
        var name = v.texts[at].copy()
        json_escape_into(b.body, name)
        b.put(String(": "))
        var one = at + 1
        var which = -1
        if _kind(v, one) == _TREE_TENSOR:
            which = b.tensor(v, one, name)
        elif _kind(v, one) == _TREE_DICT and _count(v, one) == 1:
            var mark = _member(v, one, FN_VALUE_MARK)
            if mark >= 0:
                which = b.of_list(v, mark, name)
        if which >= 0:
            _mark(FN_VALUE_MARK, b)
            b.put(String(which) + "}")
        else:
            _ = _plain(v, one, name, b, 1)
        at = _next(v, one)
    b.put(String("}"))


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
    if value.kind == SCHEMA_VALUE_ESTIMATOR_LIST or value.kind == SCHEMA_VALUE_ESTIMATOR:
        # lane w1009: a C caller's values given as objects of its own, by their handles (MOJOLEARN_VALUE_ESTIMATOR_LIST,
        # or one MOJOLEARN_VALUE_ESTIMATOR): the list of them, each the leaf an adapter's TREE holds for an object
        # (`_object`). The estimator a method is called on is given so: s.function("PCA.fit", [pca], {"X": ..})
        var listed = _root(_TREE_LIST, len(value.handles))
        for h in range(len(value.handles)):  # small-loop(the objects given: one or a few)
            var one = _object(Int(value.handles[h]))
            _copied(one, 0, 1, listed)
        return listed^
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


def fn_member_call(who: String, sig: FnSignature, mut positional: SchemaValue, mut arguments: SchemaValue) raises:
    """A call of a class or of an estimator's member (`sig.path`) as its node holds it (module note): the settings given
    under "@new", those by position under their names; the estimator, the first value by position, under "@state". A call
    that names either mark itself is left as it is. Once per call of an estimator node; nothing per element."""
    var by_place = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    swap(by_place, positional)
    var by_name = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    swap(by_name, arguments)
    by_name = fn_named_values(by_name^)
    if fn_of_estimator(by_name):
        swap(by_place, positional)
        swap(by_name, arguments)
        return
    var places = List[Int]()
    if by_place.kind != SCHEMA_VALUE_NONE:
        by_place = fn_tree(by_place^, String(_BY_PLACE))
        if not _listed(by_place, 0):
            raise Error("TypeError: Session.function: " + String(_BY_PLACE))
        places = _items(by_place, 0)
    var named = 0
    if by_name.kind != SCHEMA_VALUE_NONE:
        named = _count(by_name, 0)
        # (a language whose empty mapping is its empty list sends that)
        if _kind(by_name, 0) != _TREE_DICT and not (_listed(by_name, 0) and named == 0):
            raise Error("TypeError: Session.function: " + String(_BY_NAME))
    if sig.path == PATH_CLASS:
        if len(places) > len(sig.settings):
            raise Error("TypeError: " + who + "() takes " + String(len(sig.settings)) + " positional arguments but "
                + String(len(places)) + " were given; every other argument goes by name")
        var made = _root(_TREE_DICT, 1)
        _named(String(FN_NEW_MARK), made)
        var inner = _root(_TREE_DICT, len(places) + named)
        _copied(inner, 0, 1, made)
        for k in range(len(places)):  # small-loop(the settings by position)
            if named > 0 and _member(by_name, 0, sig.settings[k]) >= 0:
                raise Error("TypeError: " + who + "() got multiple values for argument '" + sig.settings[k] + "'")
            _named(sig.settings[k], made)
            _copied(by_place, places[k], _next(by_place, places[k]), made)
        if named > 0:
            _copied(by_name, 1, _next(by_name, 0), made)
        swap(made, arguments)
        return
    if len(places) == 0:
        raise Error("TypeError: " + who + "() is called on an estimator of the session, its first value by position (the "
            + "tensor its class, or its last fit, answered)")
    var given = _root(_TREE_DICT, 1 + named)
    _named(String(FN_STATE_MARK), given)
    var after = _next(by_place, places[0])
    _copied(by_place, places[0], after, given)
    if named > 0:
        _copied(by_name, 1, _next(by_name, 0), given)
    swap(given, arguments)
    if len(places) > 1:
        var rest = _root(_TREE_LIST, len(places) - 1)
        _copied(by_place, after, _next(by_place, 0), rest)
        swap(rest, positional)


def fn_bind(who: String, sig: FnSignature, var positional: SchemaValue, var arguments: SchemaValue,
            mut b: FnBinding) raises:
    """THE BINDING of one call of function `who`: `positional` its values by position (a list, or None) and `arguments` its
    values by name (a mapping, or None), into `b` (module note). A name the function does not take, a name given twice and a
    position past the last are refused in Python's words, which name the function and the argument."""
    var by_place = positional.kind != SCHEMA_VALUE_NONE
    var by_name = arguments.kind != SCHEMA_VALUE_NONE
    var v = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var w = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var by_place_text = String(_BY_PLACE)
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
                if sig.taken[k].takes(w.texts[at]):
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
    if one.how == TAKE_UNUSED:
        return
    var other = _stands_for(sig, one.name, v, j)
    if other.byte_length() > 0:
        _put(v, j, other, _form_of(sig, other), b)
    elif one.how == TAKE_DST:
        if _kind(v, j) != SCHEMA_VALUE_NONE:
            if one.forms[0] == SIG_VALUE and not _says_written(v, j):
                # (an out= that is the dst of an output, no array of the call: a node's answer is its own tensor. The
                # words are the ones every ">" argument had before lane w998, which serves the arrays among them. A C
                # caller may say itself that the argument is an array written in place, by the saved form's own mark)
                raise Error("TypeError: " + who + ": " + one.name + " names an array to write in place, which a tensor of a "
                    + "session is not: leave it out, or call the function on the array itself")
            _put_written(who, v, j, one, b)
    elif one.how == TAKE_ITEMS or one.how == TAKE_ITEMS_ALONE or one.how == TAKE_ITEMS_EACH:
        _put_items(v, j, one, b)
    elif one.how == TAKE_SHARDS:
        _put_shards(v, j, one, b)
    elif one.how == TAKE_STATE:
        b.key(one.name)
        var which = b.tensor(v, j, one.name)
        if which >= 0:
            _put_input(which, b)
        elif _kind(v, j) == SCHEMA_VALUE_ESTIMATOR and _count(v, j) == 0 and member_changes_object(who):
            # lane w1009 (autograd/member_node.mojo THE CALLER'S OWN OBJECT): an estimator of the caller's own that this
            # method CHANGES (fit, partial_fit, step) goes as the object itself, by its handle, so the method changes
            # the caller's object, as the reference's does. One question of the front per such call; every other
            # object, and every method that changes nothing, goes by its description below, as before
            b.put(member_own_text(Int(v.exact[2 * j + 1])))
        else:
            _ = _plain(v, j, one.name, b, 0)
    else:
        # (the rest of the arrays given by name too, lanes w933 and w933a: {"arrs": {"@input": [0, 1]}}, {"xi": {"@input": 1}},
        # a tensor or an array itself, a list of any of them: the one reader of a list argument. It was read as a list of
        # its items whatever it was, so a tensor was lost: "was given 2 inputs; its arguments name 1", interpolate.ndbspline)
        _put(v, j, one.names[0], one.forms[0], b)


def _put_written(who: String, v: SchemaValue, j: Int, one: FnTaken, mut b: FnBinding) raises:
    """Lane w998: node j given for an array the function WRITES IN PLACE (the signature's ">@x", ">@+x": torch.nn.init's
    tensor, clip_grad_norm_'s gradients, an out=): each tensor as {"@input": i, "@inplace": true}, a list's in their order.
    The tensor itself is written, as the reference writes its argument (torch.nn.init.eye_(w) fills w and returns it), so
    what is given is a tensor of the session. An array of the caller's own is held by a node as its numbers, which nothing
    writes back: refused in words that say what to give."""
    var nodes = List[Int]()
    var several = one.forms[0] != SIG_ARRAY and _listed(v, j)
    if several:
        nodes = _items(v, j)
    else:
        nodes.append(j)
    several = several or one.forms[0] == SIG_LIST  # (one tensor given for a list is a list of one)
    b.key(one.names[0])
    if several:
        b.put(String("["))
    for k in range(len(nodes)):  # small-loop(the tensors written in place: one, or a list's)
        var which = b.tensor(v, nodes[k], one.name)
        if which < 0 and _kind(v, nodes[k]) == _TREE_DICT and _member(v, nodes[k], FN_INPLACE_MARK) >= 0:
            # ({"@input": i, "@inplace": true}, the saved form's own mark, as a C caller writes it)
            var mark = _member(v, nodes[k], FN_INPUT_MARK)
            if mark >= 0:
                which = b.tensor(v, mark, one.name)
                if which < 0:
                    which = b.of_list(v, mark, one.name)
        if which < 0:
            raise Error("TypeError: " + who + ": " + one.name + " is written in place: give a tensor of the session "
                + "(Session.tensor), which the call then changes, or call the function itself on the array")
        if k > 0:
            b.put(String(", "))
        _mark(FN_INPUT_MARK, b)
        b.put(String(which) + ", ")
        json_escape_into(b.body, FN_INPLACE_MARK)
        b.put(String(": true}"))
    if several:
        b.put(String("]"))


def _says_written(v: SchemaValue, j: Int) raises -> Bool:
    """Whether node j, or the first item of the list it is, is {"@input": i, "@inplace": true}: a caller of the C
    function saying itself that the argument is an array the function writes in place (lane w998)."""
    var at = j
    if _listed(v, j) and _count(v, j) > 0:
        at = j + 1
    return _kind(v, at) == _TREE_DICT and _member(v, at, FN_INPLACE_MARK) >= 0 and _member(v, at, FN_INPUT_MARK) >= 0


def _put_open(v: SchemaValue, j: Int, key: String, mut b: FnBinding) raises:
    """An argument of an estimator's method that no signature lists, as what it is: an array for a tensor, a mapping of parts
    or a list of either, else a value ({"@make": ...} and lists of objects are values)."""
    var at = j
    if _listed(v, j) and _count(v, j) > 0:
        at = j + 1
    var array = _kind(v, at) == _TREE_TENSOR or _kind(v, at) == _TREE_ARRAY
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
