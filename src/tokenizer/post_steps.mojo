# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The post-processor: TemplateProcessing, BertProcessing,
RobertaProcessing, ByteLevel (offsets only: no id) and any Sequence of them,
resolved once per load into what encode answers: a list of `PostItem`, each
one special token's id or the text's ids, with its type id.

The steps run over a list of encodings, as the library's do. A template turns
one encoding into one per template item, so the template after it is applied
to that list: to one encoding its `single` form, to two its `pair` form (the
first encoding is A, the second B); to three or more the library stops, and
the file is refused. Bert and Roberta keep the list and wrap each encoding."""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_ARRAY, JSON_STRING, json_count, json_item, json_number_int,
)
from tokenizer.pipeline_json import step_int, step_member, step_name


struct PostItem(Copyable, Movable):
    """One special token's id, or (-1) the text's ids; with its type id."""

    var id: Int
    var type_id: Int

    def __init__(out self, id: Int, type_id: Int):
        self.id = id
        self.type_id = type_id


comptime _Encodings = List[List[PostItem]]


def _template(doc: JsonDoc, step: Int, encodings: _Encodings, special: Bool) raises -> _Encodings:
    if len(encodings) > 2:
        raise Error("tokenizer: post_processor TemplateProcessing after one that left " + String(len(encodings))
                    + " encodings is not supported (the format's templates take one or two)")
    var pair = len(encodings) == 2
    var items = step_member(doc, step, String("pair") if pair else String("single"))
    var tokens = step_member(doc, step, String("special_tokens"))
    if items < 0 or doc.kind[items] != JSON_ARRAY:
        raise Error("tokenizer: post_processor TemplateProcessing has no template")
    var made = _Encodings()
    for i in range(json_count(doc, items)):  # small-loop(one template's items)
        var item = json_item(doc, items, i)
        var sequence = step_member(doc, item, String("Sequence"))
        var token = step_member(doc, item, String("SpecialToken"))
        if sequence >= 0:
            var name = step_member(doc, sequence, String("id"))
            var which_one = 1 if name >= 0 and doc.text[name] == "B" else 0
            if which_one >= len(encodings):
                raise Error("tokenizer: post_processor TemplateProcessing names $B in its single template")
            var type_id = step_int(doc, sequence, String("type_id"), 0)
            var whole = List[PostItem]()
            for k in range(len(encodings[which_one])):  # small-loop(one encoding's items)
                whole.append(PostItem(encodings[which_one][k].id, type_id))
            made.append(whole^)
        elif token >= 0:
            if not special:
                continue
            var type_id = step_int(doc, token, String("type_id"), 0)
            var name = step_member(doc, token, String("id"))
            var entry = step_member(doc, tokens, doc.text[name]) if name >= 0 else -1
            var ids = step_member(doc, entry, String("ids"))
            if ids < 0 or doc.kind[ids] != JSON_ARRAY:
                raise Error("tokenizer: post_processor special token has no ids")
            var whole = List[PostItem]()
            for k in range(json_count(doc, ids)):  # small-loop(one special token's ids)
                whole.append(PostItem(json_number_int(doc, json_item(doc, ids, k)), type_id))
            made.append(whole^)
        else:
            raise Error("tokenizer: post_processor template must contain Sequence or SpecialToken")
    return made^


def _wrapped(doc: JsonDoc, step: Int, encodings: _Encodings, roberta: Bool) raises -> _Encodings:
    """BertProcessing / RobertaProcessing: `cls` A `sep`, and a further
    encoding B `sep` (Bert, its `sep` of type 1) or `sep` B `sep` (Roberta, all of type 0)."""
    var ids = List[Int]()
    for k in range(2):  # small-loop(cls, sep)
        var token = step_member(doc, step, String("cls") if k == 0 else String("sep"))
        if token < 0 or doc.kind[token] != JSON_ARRAY or json_count(doc, token) != 2:
            raise Error("tokenizer: post_processor " + step_name(doc, step) + " lacks its cls / sep [token, id] pair")
        ids.append(json_number_int(doc, json_item(doc, token, 1)))
    var made = _Encodings()
    for e in range(len(encodings)):  # small-loop(a few encodings)
        var type_id = 0 if roberta or e == 0 else 1  # the special tokens'
        var whole = List[PostItem]()
        if e == 0:
            whole.append(PostItem(ids[0], type_id))
        elif roberta:
            whole.append(PostItem(ids[1], type_id))
        for k in range(len(encodings[e])):  # small-loop(one encoding's items)
            whole.append(PostItem(encodings[e][k].id, 0 if roberta else encodings[e][k].type_id))
        whole.append(PostItem(ids[1], type_id))
        made.append(whole^)
    return made^


def _apply(doc: JsonDoc, step: Int, var encodings: _Encodings, special: Bool) raises -> _Encodings:
    var kind = step_name(doc, step)
    if kind == "Sequence":
        var items = step_member(doc, step, String("processors"))
        if items < 0 or doc.kind[items] != JSON_ARRAY:
            raise Error("tokenizer: post_processor Sequence has no list of processors")
        for i in range(json_count(doc, items)):  # small-loop(the file's steps)
            encodings = _apply(doc, json_item(doc, items, i), encodings^, special)
        return encodings^
    if kind == "ByteLevel":
        return encodings^
    if kind == "TemplateProcessing":
        return _template(doc, step, encodings, special)
    if kind == "BertProcessing" or kind == "RobertaProcessing":
        if not special:
            return encodings^
        return _wrapped(doc, step, encodings, kind == "RobertaProcessing")
    raise Error("tokenizer: post_processor " + kind + " is not a step of the format")


def post_from_json(doc: JsonDoc, node: Int, special: Bool) raises -> List[PostItem]:
    """The post_processor object (null: the text alone) as encode's answer
    with (`special`) or without its special tokens."""
    var text = List[PostItem]()
    text.append(PostItem(-1, 0))
    if node < 0 or doc.kind[node] == JSON_NULL:
        return text^
    var encodings = _Encodings()
    encodings.append(text^)
    encodings = _apply(doc, node, encodings^, special)
    var flat = List[PostItem]()
    for e in range(len(encodings)):  # small-loop(a few encodings)
        for k in range(len(encodings[e])):  # small-loop(one encoding's items)
            flat.append(encodings[e][k].copy())
    return flat^


def post_ids(items: List[PostItem], ids: List[Int]) -> List[Int]:
    """The text's ids with the special tokens around them."""
    var made = List[Int](capacity=len(ids) + len(items))
    for k in range(len(items)):  # small-loop(the special tokens of one encode)
        if items[k].id < 0:
            made.extend(Span(ids))
        else:
            made.append(items[k].id)
    return made^


def post_type_ids(items: List[PostItem], count: Int) -> List[Int]:
    """The type id of every id of `post_ids` over a text of `count` ids."""
    var made = List[Int](capacity=count + len(items))
    for k in range(len(items)):  # small-loop(the special tokens of one encode)
        for _ in range(count if items[k].id < 0 else 1):  # small-loop(the ids of one encode)
            made.append(items[k].type_id)
    return made^
