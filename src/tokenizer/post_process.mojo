# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The post-processor of a tokenizer.json, with the type ids, and the file's truncation and padding around it
(Hugging Face tokenizers 0.22.2: src/processors/{template,bert,roberta,sequence,byte_level}.rs,
src/utils/{truncation,padding}.rs and `TokenizerImpl::post_process`).

ENCODE WITH SPECIAL TOKENS (`post_encode`), for one text or a pair:

  1. truncation (the file's `truncation`, null: none). Its max_length is lowered by the ids the post-processor adds
     when special tokens are added (`post_added`); a max_length below that is refused. One text keeps its first
     max_length ids (direction Right) or its last (Left); a pair is cut by the strategy: LongestFirst (the longer
     first, as truncation.rs divides it), OnlyFirst, OnlySecond (a sequence too short to lose what it must is
     refused, as the format refuses it).
  2. the post-processor, over the list of sequences (one or two), each with its type ids (0 for the first text,
     1 for the second, as the format's encode gives them):
       TemplateProcessing  the `single` or `pair` template (by the number of sequences in the list: a list of other
                           length is refused): a Sequence item is that sequence with every type id set to the item's;
                           a SpecialToken item is its ids with the item's type id, only when special tokens are added
       BertProcessing      cls + first + sep (type 0), then each further sequence + sep (its own type ids, sep 1)
       RobertaProcessing   cls + first + sep, then each further sequence as sep + it + sep, every type id 0
       ByteLevel           nothing (offsets only)
       Sequence            each step in turn over the list the step before left (so a second template meets the
                           first one's pieces, as the format's does)
     and the list is joined in order.
  3. padding (the file's `padding`, null: none): to Fixed n, or to the encoding's own length (BatchLongest, one
     encoding), raised to a multiple of pad_to_multiple_of; pad_id / pad_type_id after (Right) or before (Left).

Truncation and padding apply with or without special tokens, as the format's encode applies them.

Cost (AGENTS.md "Care"): the templates are read once per load; per encode one pass over the ids of each step.
Serial by nature per encoding; documents are encoded in parallel by the callers.
"""
from core.native_json_value import (
    JsonDoc, JSON_NULL, JSON_NUMBER, JSON_STRING, JSON_ARRAY, JSON_OBJECT, json_member, json_count, json_item,
    json_number_int,
)

comptime POST_TEMPLATE = 0
comptime POST_BERT = 1
comptime POST_ROBERTA = 2
comptime POST_BYTE_LEVEL = 3

comptime ITEM_A = 0
comptime ITEM_B = 1
comptime ITEM_SPECIAL = 2

comptime TRUNC_LONGEST_FIRST = 0
comptime TRUNC_ONLY_FIRST = 1
comptime TRUNC_ONLY_SECOND = 2


struct PostStep(Copyable, Movable):
    """One post-processor step. A template's items are three parallel lists per template (ITEM_*, the type id, the
    special token's index into `special_ids`)."""

    var kind: Int
    var single_kind: List[Int]
    var single_type: List[Int]
    var single_special: List[Int]
    var pair_kind: List[Int]
    var pair_type: List[Int]
    var pair_special: List[Int]
    var special_ids: List[List[Int]]
    var cls_id: Int
    var sep_id: Int

    def __init__(out self, kind: Int):
        self.kind = kind
        self.single_kind = List[Int]()
        self.single_type = List[Int]()
        self.single_special = List[Int]()
        self.pair_kind = List[Int]()
        self.pair_type = List[Int]()
        self.pair_special = List[Int]()
        self.special_ids = List[List[Int]]()
        self.cls_id = 0
        self.sep_id = 0


struct PostProcessor(Copyable, Movable):
    """The post-processor steps in order, the truncation and the padding."""

    var steps: List[PostStep]
    var truncate: Bool
    var max_length: Int
    var strategy: Int
    var trunc_left: Bool
    var pad: Bool
    var pad_fixed: Int
    """-1: BatchLongest."""
    var pad_multiple: Int
    var pad_id: Int
    var pad_type_id: Int
    var pad_left: Bool

    def __init__(out self):
        self.steps = List[PostStep]()
        self.truncate = False
        self.max_length = 0
        self.strategy = TRUNC_LONGEST_FIRST
        self.trunc_left = False
        self.pad = False
        self.pad_fixed = -1
        self.pad_multiple = 0
        self.pad_id = 0
        self.pad_type_id = 0
        self.pad_left = False


struct Encoded(Copyable, Movable):
    """What encode answers: the ids and their type ids."""

    var ids: List[Int]
    var type_ids: List[Int]

    def __init__(out self):
        self.ids = List[Int]()
        self.type_ids = List[Int]()


# ---------------------------------------------------------------- reading


def _name(doc: JsonDoc, node: Int) -> String:
    var t = json_member(doc, node, "type")
    if t >= 0 and doc.kind[t] == JSON_STRING:
        return doc.text[t].copy()
    return String("None")


def _int(doc: JsonDoc, node: Int, what: String) raises -> Int:
    if node < 0 or doc.kind[node] != JSON_NUMBER:
        raise Error("TypeError: tokenizer: " + what + " must be an integer")
    return json_number_int(doc, node)


def _template(doc: JsonDoc, items: Int, specials: Int, mut names: List[String], mut step: PostStep, pair: Bool) raises:
    """One template's items; a SpecialToken's name resolved against `special_tokens` (a name the map lacks is
    refused, as the format's builder refuses it)."""
    var label = String("pair") if pair else String("single")
    if items < 0 or doc.kind[items] != JSON_ARRAY:
        raise Error("tokenizer: post_processor TemplateProcessing " + label + " is not a list of items")
    for i in range(json_count(doc, items)):  # driver-loop: over template items (configuration, read once)
        var item = json_item(doc, items, i)
        var seq = json_member(doc, item, "Sequence")
        var sp = json_member(doc, item, "SpecialToken")
        var kind: Int
        var type_id: Int
        var special = -1
        if seq >= 0:
            var which = json_member(doc, seq, "id")
            var w = doc.text[which].copy() if which >= 0 and doc.kind[which] == JSON_STRING else String("")
            if w == "A":
                kind = ITEM_A
            elif w == "B":
                kind = ITEM_B
                if not pair:
                    raise Error("tokenizer: post_processor TemplateProcessing single names the sequence B")
            else:
                raise Error("tokenizer: post_processor TemplateProcessing sequence id must be A or B")
            type_id = _int(doc, json_member(doc, seq, "type_id"), "post_processor template type_id")
        elif sp >= 0:
            kind = ITEM_SPECIAL
            var nm = json_member(doc, sp, "id")
            if nm < 0 or doc.kind[nm] != JSON_STRING:
                raise Error("tokenizer: post_processor TemplateProcessing special token id must be a string")
            for k in range(len(names)):  # small-loop(the template's special tokens)
                if names[k] == doc.text[nm]:
                    special = k
            if special < 0:
                var entry = json_member(doc, specials, doc.text[nm])
                var ids = json_member(doc, entry, "ids")
                if entry < 0 or ids < 0 or doc.kind[ids] != JSON_ARRAY:
                    raise Error("tokenizer: post_processor TemplateProcessing special token " + doc.text[nm]
                                + " is missing from special_tokens")
                var got = List[Int]()
                for j in range(json_count(doc, ids)):  # small-loop(one special token's ids)
                    got.append(_int(doc, json_item(doc, ids, j), "post_processor special token id"))
                special = len(names)
                names.append(doc.text[nm].copy())
                step.special_ids.append(got^)
            type_id = _int(doc, json_member(doc, sp, "type_id"), "post_processor template type_id")
        else:
            raise Error("tokenizer: post_processor template item must be a Sequence or a SpecialToken")
        if pair:
            step.pair_kind.append(kind)
            step.pair_type.append(type_id)
            step.pair_special.append(special)
        else:
            step.single_kind.append(kind)
            step.single_type.append(type_id)
            step.single_special.append(special)


def _token_pair_id(doc: JsonDoc, step: Int, key: String, kind: String) raises -> Int:
    """`cls` / `sep`: ["token", id]."""
    var pair = json_member(doc, step, key)
    if pair < 0 or doc.kind[pair] != JSON_ARRAY or json_count(doc, pair) != 2:
        raise Error("tokenizer: post_processor " + kind + " " + key + " is not a [token, id] pair")
    return _int(doc, json_item(doc, pair, 1), "post_processor " + kind + " " + key + " id")


def _post_step(doc: JsonDoc, node: Int, mut steps: List[PostStep]) raises:
    var kind = _name(doc, node)
    if kind == "Sequence":
        var items = json_member(doc, node, "processors")
        if items < 0 or doc.kind[items] != JSON_ARRAY:
            raise Error("tokenizer: post_processor Sequence has no processors list")
        for i in range(json_count(doc, items)):  # small-loop(the file's steps)
            _post_step(doc, json_item(doc, items, i), steps)
        return
    if kind == "TemplateProcessing":
        var step = PostStep(POST_TEMPLATE)
        var names = List[String]()
        var specials = json_member(doc, node, "special_tokens")
        _template(doc, json_member(doc, node, "single"), specials, names, step, False)
        var pair = json_member(doc, node, "pair")
        if pair >= 0 and doc.kind[pair] != JSON_NULL:
            _template(doc, pair, specials, names, step, True)
        steps.append(step^)
    elif kind == "BertProcessing" or kind == "RobertaProcessing":
        var step = PostStep(POST_BERT if kind == "BertProcessing" else POST_ROBERTA)
        step.cls_id = _token_pair_id(doc, node, String("cls"), kind)
        step.sep_id = _token_pair_id(doc, node, String("sep"), kind)
        steps.append(step^)
    elif kind == "ByteLevel":
        steps.append(PostStep(POST_BYTE_LEVEL))
    else:
        raise Error("tokenizer: post_processor " + kind + " is not a step of the format")


def post_processor_from_json(doc: JsonDoc, root: Int) raises -> PostProcessor:
    """The file's post_processor, truncation and padding (each null: none)."""
    var pp = PostProcessor()
    var node = json_member(doc, root, "post_processor")
    if node >= 0 and doc.kind[node] != JSON_NULL:
        _post_step(doc, node, pp.steps)
    var tr = json_member(doc, root, "truncation")
    if tr >= 0 and doc.kind[tr] != JSON_NULL:
        pp.truncate = True
        pp.max_length = _int(doc, json_member(doc, tr, "max_length"), "truncation max_length")
        if pp.max_length < 0:
            raise Error("ValueError: tokenizer: truncation max_length is negative")
        var st = json_member(doc, tr, "strategy")
        var s = doc.text[st].copy() if st >= 0 and doc.kind[st] == JSON_STRING else String("LongestFirst")
        if s == "LongestFirst":
            pp.strategy = TRUNC_LONGEST_FIRST
        elif s == "OnlyFirst":
            pp.strategy = TRUNC_ONLY_FIRST
        elif s == "OnlySecond":
            pp.strategy = TRUNC_ONLY_SECOND
        else:
            raise Error("tokenizer: truncation strategy " + s + " is not one of the format")
        var dr = json_member(doc, tr, "direction")
        var d = doc.text[dr].copy() if dr >= 0 and doc.kind[dr] == JSON_STRING else String("Right")
        if d != "Right" and d != "Left":
            raise Error("tokenizer: truncation direction " + d + " is not Right or Left")
        pp.trunc_left = d == "Left"
    var pd = json_member(doc, root, "padding")
    if pd >= 0 and doc.kind[pd] != JSON_NULL:
        pp.pad = True
        var st = json_member(doc, pd, "strategy")
        if st >= 0 and doc.kind[st] == JSON_OBJECT:
            pp.pad_fixed = _int(doc, json_member(doc, st, "Fixed"), "padding strategy Fixed")
        elif st >= 0 and doc.kind[st] == JSON_STRING and doc.text[st] == "BatchLongest":
            pp.pad_fixed = -1
        elif st >= 0 and doc.kind[st] != JSON_NULL:
            raise Error("tokenizer: padding strategy is not BatchLongest or Fixed")
        var dr = json_member(doc, pd, "direction")
        var d = doc.text[dr].copy() if dr >= 0 and doc.kind[dr] == JSON_STRING else String("Right")
        if d != "Right" and d != "Left":
            raise Error("tokenizer: padding direction " + d + " is not Right or Left")
        pp.pad_left = d == "Left"
        var mult = json_member(doc, pd, "pad_to_multiple_of")
        if mult >= 0 and doc.kind[mult] != JSON_NULL:
            pp.pad_multiple = _int(doc, mult, "padding pad_to_multiple_of")
        var pid = json_member(doc, pd, "pad_id")
        if pid >= 0 and doc.kind[pid] != JSON_NULL:
            pp.pad_id = _int(doc, pid, "padding pad_id")
        var ptid = json_member(doc, pd, "pad_type_id")
        if ptid >= 0 and doc.kind[ptid] != JSON_NULL:
            pp.pad_type_id = _int(doc, ptid, "padding pad_type_id")
    return pp^


# ---------------------------------------------------------------- encoding


def post_added(pp: PostProcessor, is_pair: Bool) -> Int:
    """The ids the post-processor adds with special tokens (`added_tokens(is_pair)`, summed over the steps)."""
    var total = 0
    for s in range(len(pp.steps)):  # small-loop(the post-processor steps)
        ref step = pp.steps[s]
        if step.kind == POST_TEMPLATE:
            var kinds = step.pair_kind.copy() if is_pair else step.single_kind.copy()
            var sp = step.pair_special.copy() if is_pair else step.single_special.copy()
            for i in range(len(kinds)):  # small-loop(the template's items)
                if kinds[i] == ITEM_SPECIAL:
                    total += len(step.special_ids[sp[i]])
        elif step.kind == POST_BERT:
            total += 3 if is_pair else 2
        elif step.kind == POST_ROBERTA:
            total += 4 if is_pair else 2
    return total


def _cut(mut ids: List[Int], keep: Int, left: Bool):
    """Keep `keep` ids: the first (Right) or the last (Left)."""
    if len(ids) <= keep:
        return
    if left:
        var kept = List[Int](capacity=keep)
        for i in range(len(ids) - keep, len(ids)):  # small-loop(the kept ids)
            kept.append(ids[i])
        ids = kept^
    else:
        ids.resize(keep, 0)


def truncate_ids(pp: PostProcessor, mut a: List[Int], mut b: List[Int], has_b: Bool, add_special: Bool) raises:
    """Step 1 (truncation.rs `truncate_encodings`, the max_length lowered by the added ids)."""
    if not pp.truncate:
        return
    var limit = pp.max_length
    var added = post_added(pp, has_b)
    if add_special and added > 0:
        if limit < added:
            raise Error("ValueError: tokenizer: truncation max_length " + String(limit) + " is below the "
                        + String(added) + " ids the post_processor adds")
        limit -= added
    if limit == 0:
        # every sequence emptied, whatever the strategy (truncation.rs: max_length 0)
        a.clear()
        b.clear()
        return
    var total = len(a) + (len(b) if has_b else 0)
    if total <= limit:
        return
    var to_remove = total - limit
    if pp.strategy == TRUNC_LONGEST_FIRST:
        if not has_b:
            _cut(a, total - to_remove, pp.trunc_left)
            return
        var n1 = len(a)
        var n2 = len(b)
        var swap = False
        if n1 > n2:
            swap = True
            var t = n1
            n1 = n2
            n2 = t
        if n1 > limit:
            n2 = n1
        else:
            n2 = max(n1, limit - n1)
        if n1 + n2 > limit:
            n1 = limit // 2
            n2 = n1 + limit % 2
        if swap:
            var t = n1
            n1 = n2
            n2 = t
        _cut(a, n1, pp.trunc_left)
        _cut(b, n2, pp.trunc_left)
        return
    if pp.strategy == TRUNC_ONLY_SECOND and not has_b:
        raise Error("ValueError: tokenizer: truncation OnlySecond needs a second sequence")
    var first = pp.strategy == TRUNC_ONLY_FIRST
    var n = len(a) if first else len(b)
    if n <= to_remove:
        raise Error("ValueError: tokenizer: truncation: the sequence is too short to remove " + String(to_remove)
                    + " ids")
    if first:
        _cut(a, n - to_remove, pp.trunc_left)
    else:
        _cut(b, n - to_remove, pp.trunc_left)


def _fill(n: Int, value: Int) -> List[Int]:
    return List[Int](length=n, fill=value)


def _apply_step(step: PostStep, seqs: List[List[Int]], types: List[List[Int]], add_special: Bool,
                mut out_seqs: List[List[Int]], mut out_types: List[List[Int]]) raises:
    """One step over the list of sequences (processors' `process_encodings`)."""
    if step.kind == POST_BYTE_LEVEL:
        for i in range(len(seqs)):  # small-loop(the sequences of one encode)
            out_seqs.append(seqs[i].copy())
            out_types.append(types[i].copy())
        return
    if step.kind == POST_TEMPLATE:
        if len(seqs) != 1 and len(seqs) != 2:
            raise Error("tokenizer: post_processor TemplateProcessing is given " + String(len(seqs))
                        + " sequences (one template takes one or two)")
        var pair = len(seqs) == 2
        if pair and len(step.pair_kind) == 0:
            raise Error("tokenizer: post_processor TemplateProcessing has no pair template")
        # the template's few items, copied once per encode
        var kinds = step.pair_kind.copy() if pair else step.single_kind.copy()
        var tids = step.pair_type.copy() if pair else step.single_type.copy()
        var sp = step.pair_special.copy() if pair else step.single_special.copy()
        for i in range(len(kinds)):  # small-loop(the template's items)
            if kinds[i] == ITEM_SPECIAL:
                if add_special:
                    ref ids = step.special_ids[sp[i]]
                    out_seqs.append(ids.copy())
                    out_types.append(_fill(len(ids), tids[i]))
            else:
                var which = 0 if kinds[i] == ITEM_A else 1
                out_seqs.append(seqs[which].copy())
                out_types.append(_fill(len(seqs[which]), tids[i]))
        return
    # BertProcessing / RobertaProcessing (RobertaProcessing sets every type id to 0 first, with or without special
    # tokens: roberta.rs)
    if not add_special:
        for i in range(len(seqs)):  # small-loop(the sequences of one encode)
            out_seqs.append(seqs[i].copy())
            out_types.append(_fill(len(seqs[i]), 0) if step.kind == POST_ROBERTA else types[i].copy())
        return
    for i in range(len(seqs)):  # small-loop(the sequences of one encode)
        var ids = List[Int](capacity=len(seqs[i]) + 2)
        var ty = List[Int](capacity=len(seqs[i]) + 2)
        if i == 0:
            ids.append(step.cls_id)
            ty.append(0)
            ids.extend(seqs[i].copy())
            if step.kind == POST_BERT:
                ty.extend(types[i].copy())
            else:
                ty.extend(_fill(len(seqs[i]), 0))
            ids.append(step.sep_id)
            ty.append(0)
        elif step.kind == POST_BERT:
            ids.extend(seqs[i].copy())
            ty.extend(types[i].copy())
            ids.append(step.sep_id)
            ty.append(1)
        else:
            ids.append(step.sep_id)
            ids.extend(seqs[i].copy())
            ids.append(step.sep_id)
            ty.extend(_fill(len(seqs[i]) + 2, 0))
        out_seqs.append(ids^)
        out_types.append(ty^)


def post_encode(pp: PostProcessor, var a: List[Int], var b: List[Int], has_b: Bool, add_special: Bool) raises -> Encoded:
    """Truncation, the post-processor and padding over the model's ids of one text (`a`) or a pair (`a`, `b`)."""
    truncate_ids(pp, a, b, has_b, add_special)
    var seqs = List[List[Int]]()
    var types = List[List[Int]]()
    types.append(_fill(len(a), 0))
    seqs.append(a^)
    if has_b:
        types.append(_fill(len(b), 1))
        seqs.append(b^)
    for s in range(len(pp.steps)):  # small-loop(the post-processor steps)
        var next_seqs = List[List[Int]]()
        var next_types = List[List[Int]]()
        _apply_step(pp.steps[s], seqs, types, add_special, next_seqs, next_types)
        seqs = next_seqs^
        types = next_types^
    var enc = Encoded()
    for i in range(len(seqs)):  # small-loop(the joined sequences)
        enc.ids.extend(seqs[i].copy())
        enc.type_ids.extend(types[i].copy())
    if pp.pad:
        var target = pp.pad_fixed if pp.pad_fixed >= 0 else len(enc.ids)
        if pp.pad_multiple > 0 and target % pp.pad_multiple != 0:
            target += pp.pad_multiple - target % pp.pad_multiple
        if len(enc.ids) < target:
            var n = target - len(enc.ids)
            if pp.pad_left:
                var ids = _fill(n, pp.pad_id)
                var ty = _fill(n, pp.pad_type_id)
                ids.extend(enc.ids.copy())
                ty.extend(enc.type_ids.copy())
                enc.ids = ids^
                enc.type_ids = ty^
            else:
                enc.ids.extend(_fill(n, pp.pad_id))
                enc.type_ids.extend(_fill(n, pp.pad_type_id))
    return enc^
