# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NODES OF A CALL'S ARGUMENT TREE, READ AND WRITTEN IN ONE PLACE (lane w927, 2026-12-25). A call in a session gives
its positional arguments as one list and its named ones as one mapping, each a TREE value (core/member_param_tree.mojo):
`exact` holds two words a node (the kind in the low byte of the first, the count of a list's items or a mapping's members
above it; the second a leaf's own word), `numbers` and `texts` one entry a node, the nodes in the order a reader meets
them (a mapping's members as name, value, name, value).

Two modules read and rebuild such trees: autograd/function_bind.mojo (a call's arguments become a node's saved text) and
autograd/session_member.mojo (an estimator's call, a data frame, the estimators among the values, laid out before the
binder). Before this module the second imported the first's private helpers by their underscored names; these are the
same bodies, moved here unchanged under public names, each with what it promises. Both modules import them under the
short names their bodies already use.

The kinds are restated from core/member_param_tree.mojo (SCHEMA_VALUE_TREE, TREE_*), as autograd/session_weights_load.mojo
restates them: that module imports the host door, which the session's unit does not take.

CARE: every function here is called once per call of a function in a session, over that call's argument nodes (a handful);
none is reached by a replay of a recorded node, by a standalone function call or by an estimator called outside a session.
The three one-line readers inline. State: none."""
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_TEXT

#: a TREE value's own kind, and the kinds of its nodes that are no scalar leaf (core/member_param_tree.mojo)
comptime ARG_TREE = 16
comptime ARG_TREE_LIST = 20
comptime ARG_TREE_TUPLE = 21
comptime ARG_TREE_DICT = 22
comptime ARG_TREE_ARRAY = 23
comptime ARG_TREE_BIGINT = 25
comptime ARG_TREE_TENSOR = 28
#: the refusal of a `positional` value that is no list
comptime ARG_BY_PLACE = "positional must be a list of the function's positional arguments, or None"


def arg_text_cut(text: String, mark: Int) -> List[String]:
    """The parts of `text` between the bytes `mark`, in order; none for an empty text. A part may be empty."""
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


@always_inline
def arg_tree_kind(v: SchemaValue, j: Int) -> Int:
    """The kind of node j: a SCHEMA_VALUE_* leaf kind or one of ARG_TREE_*."""
    return Int(v.exact[2 * j]) & 255


@always_inline
def arg_tree_count(v: SchemaValue, j: Int) -> Int:
    """The count node j carries: a list's items, a mapping's members; for a leaf whatever its writer put there (an
    estimator leaf: the tensor that stands for it)."""
    return Int(v.exact[2 * j]) >> 8


@always_inline
def arg_tree_listed(v: SchemaValue, j: Int) -> Bool:
    """Whether node j is a list or a tuple."""
    var kind = arg_tree_kind(v, j)
    return kind == ARG_TREE_LIST or kind == ARG_TREE_TUPLE


def arg_tree_next(v: SchemaValue, j: Int) raises -> Int:
    """The node after node j and everything in it. Refused in words when the tree ends before node j's value does."""
    var owed = 1
    var at = j
    while owed > 0:  # small-loop(one argument's nodes)
        if at >= len(v.numbers):
            raise Error("ValueError: Session.function: an argument's nodes end before its value does")
        owed -= 1
        var kind = arg_tree_kind(v, at)
        if kind == ARG_TREE_DICT:
            owed += 2 * arg_tree_count(v, at)
        elif kind == ARG_TREE_LIST or kind == ARG_TREE_TUPLE:
            owed += arg_tree_count(v, at)
        at += 1
    return at


def arg_tree_items(v: SchemaValue, j: Int) raises -> List[Int]:
    """The nodes of the items of list j, in order."""
    var nodes = List[Int](capacity=max(arg_tree_count(v, j), 1))
    var at = j + 1
    for _ in range(arg_tree_count(v, j)):  # small-loop(one list argument's items)
        nodes.append(at)
        at = arg_tree_next(v, at)
    return nodes^


def arg_tree_member(v: SchemaValue, j: Int, name: String) raises -> Int:
    """The node of the value of member `name` of mapping j; -1 when it has none, and for a node that is no mapping
    (j < 0 included)."""
    if j < 0 or arg_tree_kind(v, j) != ARG_TREE_DICT:
        return -1
    var at = j + 1
    for _ in range(arg_tree_count(v, j)):  # small-loop(one mapping's members)
        if arg_tree_kind(v, at) == SCHEMA_VALUE_TEXT and v.texts[at] == name:
            return at + 1
        at = arg_tree_next(v, at + 1)
    return -1


def arg_tree_root(kind: Int, count: Int) -> SchemaValue:
    """A TREE of one list or mapping (`kind`) whose `count` items come next: the writer appends them with
    `arg_tree_copied` and, for a mapping, each member's name first with `arg_tree_named`."""
    var v = SchemaValue(ARG_TREE, 1.0, String(""))
    v.exact.append(Int64(kind | (count << 8)))
    v.exact.append(Int64(0))
    v.numbers.append(0.0)
    v.texts.append(String(""))
    return v^


def arg_tree_named(name: String, mut into: SchemaValue):
    """Appends the next member's name to the mapping being written in `into`."""
    into.exact.append(Int64(SCHEMA_VALUE_TEXT))
    into.exact.append(Int64(name.byte_length() + 1))
    into.numbers.append(0.0)
    into.texts.append(name.copy())


def arg_tree_copied(v: SchemaValue, first: Int, end: Int, mut into: SchemaValue):
    """Appends nodes `first` up to `end` of `v` to `into` as they are."""
    for k in range(first, end):  # small-loop(one call's argument nodes)
        into.exact.append(v.exact[2 * k])
        into.exact.append(v.exact[2 * k + 1])
        into.numbers.append(v.numbers[k])
        into.texts.append(v.texts[k].copy())
